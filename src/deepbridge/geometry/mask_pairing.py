from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..config import ensure_private_directory, make_private
from ..manifest import sha256_file
from .contracts import GeometryGate, MaskPairMetrics, SegmentMetrics


CONNECTIVITY_26 = ndimage.generate_binary_structure(rank=3, connectivity=3)


class GeometryDataError(RuntimeError):
    """Post-CUDA mask data cannot support a trustworthy geometry decision."""


def verify_declared_sha256(path: Path, expected_sha256: str) -> str:
    if not path.is_file():
        raise GeometryDataError(f"mask_missing:{path.name}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise GeometryDataError(f"mask_checksum_mismatch:{path.name}")
    return actual


def _validate_pair_names(cca_structure: str, ica_structure: str, side: str) -> None:
    if side not in {"left", "right"}:
        raise GeometryDataError(f"invalid_side:{side}")
    expected_cca = f"common_carotid_artery_{side}"
    expected_ica = f"internal_carotid_artery_{side}"
    if cca_structure != expected_cca or ica_structure != expected_ica:
        raise GeometryDataError(
            f"left_right_pairing_mismatch:{side}:{cca_structure}:{ica_structure}"
        )


def _load_mask_coordinates(
    path: Path,
    *,
    source_shape: tuple[int, int, int],
    source_affine: np.ndarray,
) -> np.ndarray:
    if not path.is_file():
        raise GeometryDataError(f"mask_missing:{path.name}")
    try:
        image = nib.load(str(path))
        raw = np.asanyarray(image.dataobj)
    except Exception as exc:
        raise GeometryDataError(
            f"mask_unreadable:{path.name}:{type(exc).__name__}"
        ) from exc
    if image.shape[:3] != source_shape or not np.allclose(
        image.affine, source_affine, atol=1e-3
    ):
        raise GeometryDataError(f"geometry_mismatch:{path.name}")
    finite = bool(np.isfinite(raw).all())
    binary = bool(finite and np.logical_or(raw == 0, raw == 1).all())
    if not binary:
        raise GeometryDataError(f"mask_not_finite_binary:{path.name}")
    coordinates = np.argwhere(raw == 1).astype(np.int32)
    if coordinates.size == 0:
        raise GeometryDataError(f"mask_empty:{path.name}")
    return coordinates


def _local_mask(
    coordinates: np.ndarray, origin: np.ndarray, shape: np.ndarray
) -> np.ndarray:
    mask = np.zeros(tuple(int(value) for value in shape), dtype=bool)
    local = coordinates - origin
    mask[tuple(local.T)] = True
    return mask


def _world(coordinates: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return nib.affines.apply_affine(affine, coordinates)


def _boundary_coordinates(mask: np.ndarray, origin: np.ndarray) -> np.ndarray:
    boundary = mask & ~ndimage.binary_erosion(mask, structure=CONNECTIVITY_26)
    return np.argwhere(boundary).astype(np.int32) + origin


def _minimum_voxel_surface_gap(
    cca: np.ndarray,
    ica: np.ndarray,
    origin: np.ndarray,
    affine: np.ndarray,
) -> float:
    cca_boundary = _boundary_coordinates(cca, origin)
    ica_boundary = _boundary_coordinates(ica, origin)
    cca_world = _world(cca_boundary, affine)
    ica_world = _world(ica_boundary, affine)
    distances, nearest = cKDTree(ica_world).query(cca_world, k=1)
    closest_index = int(np.argmin(distances))
    center_distance = float(distances[closest_index])
    if center_distance == 0:
        return 0.0
    delta = ica_world[int(nearest[closest_index])] - cca_world[closest_index]
    direction = delta / np.linalg.norm(delta)
    voxel_axis_vectors = affine[:3, :3]
    combined_half_extent = float(
        np.abs(voxel_axis_vectors.T @ direction).sum()
    )
    return max(0.0, center_distance - combined_half_extent)


def _segment_metrics(coordinates: np.ndarray, affine: np.ndarray) -> SegmentMetrics:
    points = _world(coordinates, affine)
    centered = points - points.mean(axis=0)
    principal = np.linalg.eigh(np.cov(centered, rowvar=False))[1][:, -1]
    projected = centered @ principal
    approximate_length = float(projected.max() - projected.min())
    superior_inferior_extent = float(points[:, 2].max() - points[:, 2].min())

    slices, counts = np.unique(coordinates[:, 2], return_counts=True)
    lower = float(np.quantile(slices, 0.05))
    upper = float(np.quantile(slices, 0.95))
    interior = counts[(slices >= lower) & (slices <= upper)]
    median = float(np.median(interior)) if interior.size else 0.0
    thin = interior < 0.25 * median if median else np.zeros(interior.shape, bool)
    persistent_thin = bool(
        thin.size >= 3
        and np.convolve(thin.astype(int), np.ones(3, dtype=int), mode="valid").max(
            initial=0
        )
        >= 3
    )
    return SegmentMetrics(
        approximate_length_mm=round(approximate_length, 3),
        superior_inferior_extent_mm=round(superior_inferior_extent, 3),
        interior_axial_voxels_median=round(median, 3),
        persistent_thin_portion=persistent_thin,
    )


def _endpoint_distance_mm(
    cca_coordinates: np.ndarray,
    ica_coordinates: np.ndarray,
    affine: np.ndarray,
) -> float:
    cca_world = _world(cca_coordinates, affine)
    ica_world = _world(ica_coordinates, affine)
    cap_thickness = 2.0 * max(
        float(np.linalg.norm(affine[:3, axis])) for axis in range(3)
    )
    cca_cap = cca_world[cca_world[:, 2] >= cca_world[:, 2].max() - cap_thickness]
    ica_cap = ica_world[ica_world[:, 2] <= ica_world[:, 2].min() + cap_thickness]
    return float(np.linalg.norm(cca_cap.mean(axis=0) - ica_cap.mean(axis=0)))


def analyze_mask_pair(
    *,
    source_path: Path,
    cca_path: Path,
    ica_path: Path,
    cca_structure: str,
    ica_structure: str,
    side: str,
) -> MaskPairMetrics:
    _validate_pair_names(cca_structure, ica_structure, side)
    if not source_path.is_file():
        raise GeometryDataError("source_nifti_missing")
    source = nib.load(str(source_path))
    source_shape = tuple(int(value) for value in source.shape[:3])
    source_affine = source.affine.copy()
    cca_coordinates = _load_mask_coordinates(
        cca_path, source_shape=source_shape, source_affine=source_affine
    )
    ica_coordinates = _load_mask_coordinates(
        ica_path, source_shape=source_shape, source_affine=source_affine
    )

    all_coordinates = np.vstack((cca_coordinates, ica_coordinates))
    origin = all_coordinates.min(axis=0)
    stop = all_coordinates.max(axis=0) + 1
    local_shape = stop - origin
    cca = _local_mask(cca_coordinates, origin, local_shape)
    ica = _local_mask(ica_coordinates, origin, local_shape)
    overlap = cca & ica
    union = cca | ica
    _, union_components = ndimage.label(union, structure=CONNECTIVITY_26)
    cca_contact = ndimage.binary_dilation(cca, structure=CONNECTIVITY_26) & ica & ~overlap
    ica_contact = ndimage.binary_dilation(ica, structure=CONNECTIVITY_26) & cca & ~overlap
    cca_contact_voxels = int(cca_contact.sum())
    ica_contact_voxels = int(ica_contact.sum())
    neighboring_contact_voxels = cca_contact_voxels + ica_contact_voxels
    overlap_voxels = int(overlap.sum())
    min_gap_mm = (
        0.0
        if overlap_voxels
        else _minimum_voxel_surface_gap(cca, ica, origin, source_affine)
    )
    voxel_axis_lengths = np.array(
        [np.linalg.norm(source_affine[:3, axis]) for axis in range(3)]
    )
    review_threshold = 2.0 * float(np.linalg.norm(voxel_axis_lengths))
    if overlap_voxels:
        connection_status = "CONNECTED_OVERLAP"
    elif union_components == 1 and neighboring_contact_voxels > 0:
        connection_status = "CONNECTED_TOUCHING"
    elif min_gap_mm <= review_threshold:
        connection_status = "SMALL_GAP_REQUIRES_REVIEW"
    else:
        connection_status = "DISCONNECTED"

    all_world = _world(all_coordinates, source_affine)
    bbox_extent = all_world.max(axis=0) - all_world.min(axis=0)
    source_midpoint = (np.array(source_shape, dtype=float) - 1.0) / 2.0
    source_mid_world_x = float(
        nib.affines.apply_affine(source_affine, source_midpoint)[0]
    )
    cca_world_x = float(_world(cca_coordinates, source_affine)[:, 0].mean())
    ica_world_x = float(_world(ica_coordinates, source_affine)[:, 0].mean())
    if side == "left":
        laterality_coherent = cca_world_x < source_mid_world_x and ica_world_x < source_mid_world_x
    else:
        laterality_coherent = cca_world_x > source_mid_world_x and ica_world_x > source_mid_world_x

    cca_metrics = _segment_metrics(cca_coordinates, source_affine)
    ica_metrics = _segment_metrics(ica_coordinates, source_affine)
    warnings: list[str] = []
    if cca_metrics.persistent_thin_portion:
        warnings.append("cca_persistent_thin_portion_candidate")
    if ica_metrics.persistent_thin_portion:
        warnings.append("ica_persistent_thin_portion_candidate")
    if not laterality_coherent:
        warnings.append("pair_laterality_incoherent")

    voxel_volume = float(abs(np.linalg.det(source_affine[:3, :3])))
    return MaskPairMetrics(
        side=side,
        cca_structure=cca_structure,
        ica_structure=ica_structure,
        overlap_voxels=overlap_voxels,
        overlap_mm3=round(overlap_voxels * voxel_volume, 6),
        cca_contact_voxels=cca_contact_voxels,
        ica_contact_voxels=ica_contact_voxels,
        neighboring_contact_voxels=neighboring_contact_voxels,
        min_gap_mm=round(min_gap_mm, 3),
        endpoint_distance_mm=round(
            _endpoint_distance_mm(cca_coordinates, ica_coordinates, source_affine), 3
        ),
        union_components=int(union_components),
        longitudinally_continuous=bool(union_components == 1),
        common_bbox_voxels=";".join(
            f"{int(start)}:{int(end)}"
            for start, end in zip(origin, stop, strict=True)
        ),
        common_bbox_extent_mm=[round(float(value), 3) for value in bbox_extent],
        laterality_coherent=bool(laterality_coherent),
        small_gap_review_threshold_mm=round(review_threshold, 3),
        connection_status=connection_status,
        cca=cca_metrics,
        ica=ica_metrics,
        warnings=warnings,
    )


def geometry_gate(
    pairing: MaskPairMetrics,
    cca_qc: Mapping[str, Any],
    ica_qc: Mapping[str, Any],
) -> GeometryGate:
    critical_data_reasons: list[str] = []
    for label, qc in (("cca", cca_qc), ("ica", ica_qc)):
        if not qc.get("geometry_matches_source", False):
            critical_data_reasons.append(f"{label}_geometry_mismatch")
        if qc.get("provenance_status") != "VERIFIED":
            critical_data_reasons.append(f"{label}_provenance_not_verified")
        if not qc.get("mask_exists", False) or not qc.get("non_empty", False):
            critical_data_reasons.append(f"{label}_mask_missing_or_empty")
    if critical_data_reasons or not pairing.laterality_coherent:
        if not pairing.laterality_coherent:
            critical_data_reasons.append("pair_laterality_incoherent")
        return GeometryGate(pairing.side, "BLOCKED_DATA", critical_data_reasons)

    technical_reasons: list[str] = []
    for label, qc in (("cca", cca_qc), ("ica", ica_qc)):
        if qc.get("technical_qc") != "PASS" or not qc.get(
            "geometry_eligible", False
        ):
            technical_reasons.append(f"{label}_technical_geometry_gate_failed")
        if int(qc.get("connected_components", 0)) != 1:
            technical_reasons.append(f"{label}_fragmented")
    if pairing.connection_status not in {
        "CONNECTED_OVERLAP",
        "CONNECTED_TOUCHING",
    }:
        technical_reasons.append(
            f"cca_ica_connection_{pairing.connection_status.lower()}"
        )
    if technical_reasons:
        return GeometryGate(pairing.side, "NEED_SECOND_MODEL", technical_reasons)
    return GeometryGate(
        pairing.side,
        "GO_GEOMETRY",
        ["native_verified_masks_physically_connected_without_bridging"],
    )


def write_combined_mask_after_gate(
    *,
    source_path: Path,
    cca_path: Path,
    ica_path: Path,
    output_path: Path,
    gate: GeometryGate,
) -> Path:
    if gate.status != "GO_GEOMETRY":
        raise GeometryDataError(f"combined_mask_forbidden_gate:{gate.status}")
    source = nib.load(str(source_path))
    cca = nib.load(str(cca_path))
    ica = nib.load(str(ica_path))
    if (
        source.shape[:3] != cca.shape[:3]
        or source.shape[:3] != ica.shape[:3]
        or not np.allclose(source.affine, cca.affine, atol=1e-3)
        or not np.allclose(source.affine, ica.affine, atol=1e-3)
    ):
        raise GeometryDataError("combined_mask_geometry_mismatch")
    combined = np.logical_or(
        np.asanyarray(cca.dataobj) == 1, np.asanyarray(ica.dataobj) == 1
    ).astype(np.uint8)
    ensure_private_directory(output_path.parent)
    derived = nib.Nifti1Image(combined, source.affine, source.header.copy())
    derived.set_data_dtype(np.uint8)
    nib.save(derived, str(output_path))
    make_private(output_path)
    return output_path
