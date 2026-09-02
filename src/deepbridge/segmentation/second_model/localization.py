from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contracts import CAROTID_ANALYZER_PROVENANCE, CarotidRoi


CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)


class CarotidLocalizationError(RuntimeError):
    """Verified source/masks cannot define the model's physical ROI safely."""


def _load_binary_prior(path: Path, source: nib.Nifti1Image) -> np.ndarray:
    if not path.is_file():
        raise CarotidLocalizationError(f"localization_prior_missing:{path.name}")
    image = nib.load(str(path))
    if image.shape[:3] != source.shape[:3] or not np.allclose(
        image.affine, source.affine, atol=1e-3
    ):
        raise CarotidLocalizationError(f"localization_prior_geometry_mismatch:{path.name}")
    data = np.asanyarray(image.dataobj)
    if not np.isfinite(data).all() or not np.logical_or(data == 0, data == 1).all():
        raise CarotidLocalizationError(f"localization_prior_not_binary:{path.name}")
    mask = data == 1
    if not mask.any():
        raise CarotidLocalizationError(f"localization_prior_empty:{path.name}")
    return mask


def _surface_points_ras(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    surface = mask & ~ndimage.binary_erosion(mask, structure=CONNECTIVITY_26)
    coordinates = np.argwhere(surface)
    return nib.affines.apply_affine(affine, coordinates)


def closest_surface_points_ras(
    cca_mask: np.ndarray,
    ica_mask: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cca_points = _surface_points_ras(cca_mask, affine)
    ica_points = _surface_points_ras(ica_mask, affine)
    distances, indices = cKDTree(ica_points).query(cca_points, k=1)
    closest = int(np.argmin(distances))
    return cca_points[closest], ica_points[int(indices[closest])]


def _target_affine(
    source_affine: np.ndarray,
    center_ras_mm: np.ndarray,
    output_shape: tuple[int, int, int],
    fov_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    source_axes = source_affine[:3, :3]
    axis_lengths = np.linalg.norm(source_axes, axis=0)
    if np.any(axis_lengths <= 0):
        raise CarotidLocalizationError("source_affine_has_degenerate_axis")
    unit_axes = source_axes / axis_lengths
    spacing = np.asarray(fov_mm, dtype=float) / np.asarray(output_shape, dtype=float)
    affine = np.eye(4, dtype=float)
    affine[:3, :3] = unit_axes * spacing
    center_index = (np.asarray(output_shape, dtype=float) - 1.0) / 2.0
    affine[:3, 3] = center_ras_mm - affine[:3, :3] @ center_index
    return affine, spacing


def _assert_roi_inside_source(
    source_shape: tuple[int, int, int],
    source_affine: np.ndarray,
    output_shape: tuple[int, int, int],
    output_affine: np.ndarray,
) -> None:
    corners = np.array(
        [
            [i, j, k]
            for i in (0, output_shape[0] - 1)
            for j in (0, output_shape[1] - 1)
            for k in (0, output_shape[2] - 1)
        ],
        dtype=float,
    )
    world = nib.affines.apply_affine(output_affine, corners)
    source_voxels = nib.affines.apply_affine(np.linalg.inv(source_affine), world)
    lower_ok = np.all(source_voxels >= -0.5)
    upper_ok = np.all(source_voxels <= np.asarray(source_shape, dtype=float) - 0.5)
    if not (lower_ok and upper_ok):
        raise CarotidLocalizationError("carotid_roi_exits_source_volume")


def derive_carotid_roi(
    *,
    case_uid: str,
    side: str,
    source_path: Path,
    cca_prior_path: Path,
    ica_prior_path: Path,
) -> CarotidRoi:
    if side not in {"left", "right"}:
        raise CarotidLocalizationError(f"invalid_side:{side}")
    source = nib.load(str(source_path))
    source_shape = tuple(int(value) for value in source.shape[:3])
    cca = _load_binary_prior(cca_prior_path, source)
    ica = _load_binary_prior(ica_prior_path, source)
    cca_endpoint, ica_endpoint = closest_surface_points_ras(cca, ica, source.affine)
    center = (cca_endpoint + ica_endpoint) / 2.0

    volume_center = nib.affines.apply_affine(
        source.affine, (np.asarray(source_shape, dtype=float) - 1.0) / 2.0
    )
    coherent = center[0] < volume_center[0] if side == "left" else center[0] > volume_center[0]
    if not coherent:
        raise CarotidLocalizationError(f"localization_prior_laterality_mismatch:{side}")

    output_shape = CAROTID_ANALYZER_PROVENANCE.input_shape
    fov_mm = CAROTID_ANALYZER_PROVENANCE.nominal_fov_mm
    output_affine, spacing = _target_affine(
        source.affine, center, output_shape, fov_mm
    )
    _assert_roi_inside_source(
        source_shape, source.affine, output_shape, output_affine
    )
    return CarotidRoi(
        case_uid=case_uid,
        side=side,
        center_ras_mm=tuple(float(value) for value in center),
        cca_endpoint_ras_mm=tuple(float(value) for value in cca_endpoint),
        ica_endpoint_ras_mm=tuple(float(value) for value in ica_endpoint),
        source_shape=source_shape,
        source_affine=tuple(tuple(float(value) for value in row) for row in source.affine),
        output_shape=output_shape,
        nominal_fov_mm=fov_mm,
        output_spacing_mm=tuple(float(value) for value in spacing),
        output_affine=tuple(tuple(float(value) for value in row) for row in output_affine),
        localization_prior_names=(
            f"common_carotid_artery_{side}",
            f"internal_carotid_artery_{side}",
        ),
    )


def resample_source_to_roi(source_path: Path, roi: CarotidRoi) -> np.ndarray:
    """Cubic resampling used by the executable upstream CropModule."""
    source = nib.load(str(source_path))
    source_data = np.asarray(source.dataobj, dtype=np.float32)
    output_affine = np.asarray(roi.output_affine, dtype=float)
    output_to_input = np.linalg.inv(source.affine) @ output_affine
    crop = ndimage.affine_transform(
        source_data,
        matrix=output_to_input[:3, :3],
        offset=output_to_input[:3, 3],
        output_shape=roi.output_shape,
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )
    return crop.astype(np.float32, copy=False)


def project_roi_mask_to_source(
    roi_mask: np.ndarray,
    roi: CarotidRoi,
) -> np.ndarray:
    if tuple(roi_mask.shape) != roi.output_shape:
        raise CarotidLocalizationError(
            f"roi_mask_shape_mismatch:{tuple(roi_mask.shape)}:{roi.output_shape}"
        )
    source_affine = np.asarray(roi.source_affine, dtype=float)
    output_affine = np.asarray(roi.output_affine, dtype=float)
    source_to_roi = np.linalg.inv(output_affine) @ source_affine
    projected = ndimage.affine_transform(
        roi_mask.astype(np.uint8),
        matrix=source_to_roi[:3, :3],
        offset=source_to_roi[:3, 3],
        output_shape=roi.source_shape,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    return (projected > 0).astype(np.uint8)
