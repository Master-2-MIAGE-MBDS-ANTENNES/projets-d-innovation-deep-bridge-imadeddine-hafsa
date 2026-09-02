from __future__ import annotations

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .contracts import InferenceResult, MaskQCResult


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bbox(mask: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    axes = []
    for axis in range(3):
        reduce_axes = tuple(index for index in range(3) if index != axis)
        occupied = np.flatnonzero(mask.any(axis=reduce_axes))
        if occupied.size == 0:
            return None
        axes.append((int(occupied[0]), int(occupied[-1]) + 1))
    return axes[0], axes[1], axes[2]


def _failure(
    case_uid: str,
    structure: str,
    reason: str | list[str],
    *,
    mask_exists: bool,
    provenance_status: str,
) -> MaskQCResult:
    return MaskQCResult(
        case_uid=case_uid,
        structure=structure,
        technical_qc="FAIL",
        mask_exists=mask_exists,
        non_empty=False,
        voxel_count=0,
        volume_mm3=0.0,
        connected_components=0,
        largest_component_fraction=0.0,
        bounding_box="",
        geometry_matches_source=False,
        mask_values_finite=False,
        data_is_binary=False,
        source_values_finite=False,
        laterality_plausible=False,
        provenance_status=provenance_status,
        warnings=[],
        critical_failures=[reason] if isinstance(reason, str) else reason,
    )


def evaluate_mask(
    case_uid: str,
    structure: str,
    source_path: Path,
    mask_path: Path,
    largest_component_warn_fraction: float = 0.50,
    max_components_warn: int = 5,
    *,
    inference: InferenceResult | None = None,
    source_sha256: str | None = None,
) -> MaskQCResult:
    provenance_status = (
        inference.provenance_status if inference is not None else "STALE_UNVERIFIED"
    )
    if not mask_path.is_file():
        missing_failures = ["mask_missing"]
        if inference is not None and inference.provenance_status == "VERIFIED":
            provenance_status = "CHECKSUM_MISMATCH"
            missing_failures.append("mask_checksum_mismatch")
            if source_sha256 is not None and inference.source_nifti_sha256 != source_sha256:
                missing_failures.append("source_checksum_mismatch")
        return _failure(
            case_uid,
            structure,
            missing_failures,
            mask_exists=False,
            provenance_status=provenance_status,
        )
    try:
        source = nib.load(str(source_path))
        mask_img = nib.load(str(mask_path))
        raw_mask = np.asanyarray(mask_img.dataobj)
    except Exception as exc:
        return _failure(
            case_uid,
            structure,
            f"mask_or_source_unreadable:{type(exc).__name__}",
            mask_exists=True,
            provenance_status=provenance_status,
        )

    geometry_matches = source.shape[:3] == mask_img.shape[:3] and np.allclose(
        source.affine, mask_img.affine, atol=1e-3
    )
    mask_values_finite = bool(np.isfinite(raw_mask).all())
    data_is_binary = bool(
        mask_values_finite and np.logical_or(raw_mask == 0, raw_mask == 1).all()
    )
    mask = np.asarray(raw_mask == 1, dtype=bool) if data_is_binary else np.zeros(raw_mask.shape, bool)
    voxel_count = int(mask.sum())
    critical: list[str] = []
    warnings: list[str] = []
    if inference is not None and provenance_status == "VERIFIED":
        if source_sha256 is not None and inference.source_nifti_sha256 != source_sha256:
            provenance_status = "CHECKSUM_MISMATCH"
            critical.append("source_checksum_mismatch")
        expected_mask_sha = inference.mask_sha256.get(structure)
        if not expected_mask_sha or expected_mask_sha != _sha256_file(mask_path):
            provenance_status = "CHECKSUM_MISMATCH"
            critical.append("mask_checksum_mismatch")
    if not geometry_matches:
        critical.append("geometry_mismatch")
    if not mask_values_finite:
        critical.append("mask_values_nonfinite")
    if not data_is_binary:
        critical.append("mask_not_binary")
    if voxel_count == 0:
        critical.append("mask_empty")

    if critical:
        return MaskQCResult(
            case_uid=case_uid,
            structure=structure,
            technical_qc="FAIL",
            mask_exists=True,
            non_empty=voxel_count > 0,
            voxel_count=voxel_count,
            volume_mm3=0.0,
            connected_components=0,
            largest_component_fraction=0.0,
            bounding_box="",
            geometry_matches_source=geometry_matches,
            mask_values_finite=mask_values_finite,
            data_is_binary=data_is_binary,
            source_values_finite=False,
            laterality_plausible=False,
            provenance_status=provenance_status,
            warnings=warnings,
            critical_failures=critical,
        )

    bounds = _bbox(mask)
    assert bounds is not None
    slices = tuple(slice(start, end) for start, end in bounds)
    cropped = mask[slices]
    connectivity_26 = ndimage.generate_binary_structure(rank=3, connectivity=3)
    labels, component_count = ndimage.label(cropped, structure=connectivity_26)
    component_sizes = np.bincount(labels.ravel())[1:]
    largest_fraction = (
        float(component_sizes.max() / voxel_count) if component_sizes.size else 0.0
    )
    voxel_volume = float(abs(np.linalg.det(mask_img.affine[:3, :3])))
    volume_mm3 = voxel_count * voxel_volume
    source_crop = np.asanyarray(source.dataobj[slices])
    source_values_finite = bool(np.isfinite(source_crop[cropped]).all())
    if not source_values_finite:
        critical.append("source_values_nonfinite_under_mask")

    local_centroid = np.argwhere(cropped).mean(axis=0)
    voxel_centroid = local_centroid + np.array([bound[0] for bound in bounds])
    world_centroid = nib.affines.apply_affine(source.affine, voxel_centroid)
    source_mid_voxel = (np.array(source.shape[:3]) - 1) / 2.0
    source_mid_world = nib.affines.apply_affine(source.affine, source_mid_voxel)
    expected_left = structure.endswith("_left")
    expected_right = structure.endswith("_right")
    if expected_left:
        laterality_plausible = bool(world_centroid[0] < source_mid_world[0])
    elif expected_right:
        laterality_plausible = bool(world_centroid[0] > source_mid_world[0])
    else:
        laterality_plausible = False
    if not laterality_plausible:
        critical.append("laterality_implausible")
    if component_count > max_components_warn:
        warnings.append(f"many_components:{component_count}")
    if largest_fraction < largest_component_warn_fraction:
        warnings.append(f"fragmented:{largest_fraction:.3f}")
    if any(
        start == 0 or end == shape
        for (start, end), shape in zip(bounds, mask.shape, strict=True)
    ):
        warnings.append("bounding_box_touches_volume_edge")

    technical_qc = "FAIL" if critical else "WARN" if warnings else "PASS"
    localization_eligible = bool(
        inference is not None
        and inference.localization_eligible
        and provenance_status == "VERIFIED"
        and technical_qc != "FAIL"
    )
    geometry_eligible = bool(
        inference is not None
        and inference.geometry_eligible
        and provenance_status == "VERIFIED"
        and technical_qc == "PASS"
        and largest_fraction >= largest_component_warn_fraction
        and component_count <= max_components_warn
        and not critical
    )
    bbox_text = ";".join(f"{start}:{end}" for start, end in bounds)
    return MaskQCResult(
        case_uid=case_uid,
        structure=structure,
        technical_qc=technical_qc,
        mask_exists=True,
        non_empty=True,
        voxel_count=voxel_count,
        volume_mm3=round(volume_mm3, 3),
        connected_components=int(component_count),
        largest_component_fraction=round(largest_fraction, 6),
        bounding_box=bbox_text,
        geometry_matches_source=geometry_matches,
        mask_values_finite=mask_values_finite,
        data_is_binary=data_is_binary,
        source_values_finite=source_values_finite,
        laterality_plausible=laterality_plausible,
        provenance_status=provenance_status,
        localization_eligible=localization_eligible,
        geometry_eligible=geometry_eligible,
        warnings=warnings,
        critical_failures=critical,
    )
