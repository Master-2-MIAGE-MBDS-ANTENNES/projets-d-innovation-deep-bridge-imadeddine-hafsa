from __future__ import annotations

import math

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contracts import CarotidQcResult, MaskProperties, SecondModelGate


CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)


def _mask_properties(mask: np.ndarray, affine: np.ndarray) -> MaskProperties:
    binary = mask.astype(bool)
    voxel_count = int(binary.sum())
    labels, components = ndimage.label(binary, structure=CONNECTIVITY_26)
    if components:
        counts = np.bincount(labels.ravel())[1:]
        largest_fraction = float(counts.max() / voxel_count)
    else:
        largest_fraction = 0.0
    if voxel_count:
        points = nib.affines.apply_affine(affine, np.argwhere(binary))
        extent = points.max(axis=0) - points.min(axis=0)
    else:
        extent = np.zeros(3, dtype=float)
    edge = bool(
        binary[0].any()
        or binary[-1].any()
        or binary[:, 0].any()
        or binary[:, -1].any()
        or binary[:, :, 0].any()
        or binary[:, :, -1].any()
    )
    voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))
    return MaskProperties(
        voxel_count=voxel_count,
        connected_components=int(components),
        largest_component_fraction=round(largest_fraction, 6),
        physical_volume_mm3=round(voxel_count * voxel_volume, 6),
        extent_mm=tuple(round(float(value), 3) for value in extent),
        boundary_edge_contact=edge,
    )


def _coverage(mask: np.ndarray, prior: np.ndarray) -> float:
    denominator = int(prior.sum())
    if denominator == 0:
        return 0.0
    return float(np.logical_and(mask, prior).sum() / denominator)


def _surface_distance_mm(
    mask: np.ndarray, prior: np.ndarray, affine: np.ndarray
) -> float | None:
    if not mask.any() or not prior.any():
        return None
    mask_surface = mask & ~ndimage.binary_erosion(mask, structure=CONNECTIVITY_26)
    prior_surface = prior & ~ndimage.binary_erosion(prior, structure=CONNECTIVITY_26)
    mask_points = nib.affines.apply_affine(affine, np.argwhere(mask_surface))
    prior_points = nib.affines.apply_affine(affine, np.argwhere(prior_surface))
    distance = float(cKDTree(mask_points).query(prior_points, k=1)[0].min())
    return round(distance, 3)


def _same_component_connects(
    lumen: np.ndarray, cca_prior: np.ndarray, ica_prior: np.ndarray
) -> bool:
    labels, _ = ndimage.label(lumen, structure=CONNECTIVITY_26)
    cca_labels = set(int(value) for value in np.unique(labels[cca_prior])) - {0}
    ica_labels = set(int(value) for value in np.unique(labels[ica_prior])) - {0}
    return bool(cca_labels & ica_labels)


def _gap_path_coverage(
    lumen: np.ndarray,
    affine: np.ndarray,
    cca_endpoint_ras_mm: tuple[float, float, float],
    ica_endpoint_ras_mm: tuple[float, float, float],
) -> float:
    start = np.asarray(cca_endpoint_ras_mm, dtype=float)
    stop = np.asarray(ica_endpoint_ras_mm, dtype=float)
    length = float(np.linalg.norm(stop - start))
    sample_count = max(2, int(math.ceil(length / 0.5)) + 1)
    samples = np.linspace(start, stop, sample_count)
    voxels = nib.affines.apply_affine(np.linalg.inv(affine), samples)
    distance_to_lumen = ndimage.distance_transform_edt(
        ~lumen,
        sampling=[float(np.linalg.norm(affine[:3, axis])) for axis in range(3)],
    )
    coordinates = [voxels[:, axis] for axis in range(3)]
    distances = ndimage.map_coordinates(
        distance_to_lumen,
        coordinates,
        order=1,
        mode="constant",
        cval=np.inf,
    )
    return round(float(np.mean(distances <= 1.5)), 6)


def evaluate_carotid_specific_qc(
    *,
    side: str,
    source_hu: np.ndarray,
    source_affine: np.ndarray,
    lumen_mask: np.ndarray,
    plaque_mask: np.ndarray,
    cca_prior: np.ndarray,
    ica_prior: np.ndarray,
    cca_endpoint_ras_mm: tuple[float, float, float],
    ica_endpoint_ras_mm: tuple[float, float, float],
    contralateral_priors: np.ndarray | None = None,
) -> CarotidQcResult:
    expected_shape = tuple(source_hu.shape)
    geometry_matches = all(
        tuple(array.shape) == expected_shape
        for array in (lumen_mask, plaque_mask, cca_prior, ica_prior)
    )
    if not geometry_matches:
        empty = MaskProperties(0, 0, 0.0, 0.0, (0.0, 0.0, 0.0), False)
        return CarotidQcResult(
            side=side,
            status="CAROTID_SPECIFIC_FAIL",
            lumen=empty,
            plaque=empty,
            geometry_matches_source=False,
            cca_prior_coverage=0.0,
            ica_prior_coverage=0.0,
            gap_path_coverage=0.0,
            distance_to_cca_mm=None,
            distance_to_ica_mm=None,
            one_component_connects_cca_to_ica=False,
            laterality_coherent=False,
            contralateral_prior_leakage_fraction=None,
            high_density_leakage_fraction=None,
            jugular_leakage_status="NOT_MEASURABLE_NO_JUGULAR_PRIOR",
            critical_failures=["source_geometry_mismatch"],
        )

    lumen = lumen_mask.astype(bool)
    plaque = plaque_mask.astype(bool)
    cca = cca_prior.astype(bool)
    ica = ica_prior.astype(bool)
    lumen_properties = _mask_properties(lumen, source_affine)
    plaque_properties = _mask_properties(plaque, source_affine)
    cca_coverage = _coverage(lumen, cca)
    ica_coverage = _coverage(lumen, ica)
    connects = _same_component_connects(lumen, cca, ica)
    gap_coverage = _gap_path_coverage(
        lumen, source_affine, cca_endpoint_ras_mm, ica_endpoint_ras_mm
    )

    source_center = nib.affines.apply_affine(
        source_affine, (np.asarray(expected_shape, dtype=float) - 1.0) / 2.0
    )
    if lumen.any():
        lumen_centroid = nib.affines.apply_affine(
            source_affine, np.argwhere(lumen).mean(axis=0)
        )
        laterality = (
            lumen_centroid[0] < source_center[0]
            if side == "left"
            else lumen_centroid[0] > source_center[0]
        )
        high_density = float(np.mean(source_hu[lumen] > 650.0))
    else:
        laterality = False
        high_density = None

    if contralateral_priors is not None and lumen.any():
        contra_leakage = float(
            np.logical_and(lumen, contralateral_priors.astype(bool)).sum()
            / lumen.sum()
        )
    else:
        contra_leakage = None

    failures: list[str] = []
    warnings: list[str] = []
    if lumen_properties.voxel_count == 0:
        failures.append("lumen_empty")
    if cca_coverage == 0.0:
        failures.append("no_cca_prior_coverage")
    if ica_coverage == 0.0:
        failures.append("no_ica_prior_coverage")
    if not connects:
        failures.append("no_single_lumen_component_connects_cca_to_ica")
    if not laterality:
        failures.append("lumen_laterality_incoherent")
    if contra_leakage is not None and contra_leakage > 0.01:
        failures.append("critical_contralateral_prior_leakage")
    if high_density is not None and high_density > 0.5:
        failures.append("critical_high_density_leakage")

    if lumen_properties.connected_components > 1:
        warnings.append("lumen_fragmented_outside_connecting_component")
    if lumen_properties.largest_component_fraction < 0.9 and lumen.any():
        warnings.append("lumen_largest_component_fraction_below_0_9")
    if lumen_properties.boundary_edge_contact:
        warnings.append("lumen_touches_roi_or_volume_boundary")
    if gap_coverage < 0.75:
        warnings.append("former_gap_path_coverage_below_0_75")
    if high_density is not None and high_density > 0.2:
        warnings.append("high_density_overlap_requires_review")
    if contra_leakage is not None and 0.0 < contra_leakage <= 0.01:
        warnings.append("minor_contralateral_prior_overlap")

    status = (
        "CAROTID_SPECIFIC_FAIL"
        if failures
        else "CAROTID_SPECIFIC_WARN"
        if warnings
        else "CAROTID_SPECIFIC_PASS"
    )
    return CarotidQcResult(
        side=side,
        status=status,
        lumen=lumen_properties,
        plaque=plaque_properties,
        geometry_matches_source=True,
        cca_prior_coverage=round(cca_coverage, 6),
        ica_prior_coverage=round(ica_coverage, 6),
        gap_path_coverage=gap_coverage,
        distance_to_cca_mm=_surface_distance_mm(lumen, cca, source_affine),
        distance_to_ica_mm=_surface_distance_mm(lumen, ica, source_affine),
        one_component_connects_cca_to_ica=connects,
        laterality_coherent=bool(laterality),
        contralateral_prior_leakage_fraction=(
            round(contra_leakage, 6) if contra_leakage is not None else None
        ),
        high_density_leakage_fraction=(
            round(high_density, 6) if high_density is not None else None
        ),
        jugular_leakage_status="NOT_MEASURABLE_NO_JUGULAR_PRIOR",
        critical_failures=failures,
        warnings=warnings,
    )


def second_model_geometry_gate(qc: CarotidQcResult) -> SecondModelGate:
    go_status = f"GO_VMTK_{qc.side.upper()}"
    stop_status = f"SECOND_MODEL_INSUFFICIENT_{qc.side.upper()}"
    reasons: list[str] = []
    if qc.status == "CAROTID_SPECIFIC_FAIL":
        reasons.extend(qc.critical_failures)
    if not qc.geometry_matches_source:
        reasons.append("source_geometry_mismatch")
    if not qc.one_component_connects_cca_to_ica:
        reasons.append("lumen_not_continuous_through_cca_ica")
    if qc.cca_prior_coverage <= 0.0:
        reasons.append("cca_not_covered")
    if qc.ica_prior_coverage <= 0.0:
        reasons.append("ica_not_covered")
    if qc.gap_path_coverage < 0.75:
        reasons.append("gap_path_coverage_insufficient")
    if qc.contralateral_prior_leakage_fraction is not None and qc.contralateral_prior_leakage_fraction > 0.01:
        reasons.append("critical_contralateral_leakage")
    if reasons:
        return SecondModelGate(qc.side, stop_status, list(dict.fromkeys(reasons)))
    return SecondModelGate(
        qc.side,
        go_status,
        ["one_native_space_lumen_component_covers_cca_gap_and_ica"],
    )
