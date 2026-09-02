from __future__ import annotations

import hashlib
import csv
import json
import math
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import vtk
from scipy import ndimage
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

from .nascet import nascet_percentage


CENTERLINE_VALIDATOR_VERSION = "physical-centerline-validator-1"
SECTION_ENGINE_VERSION = "native-orthogonal-voxel-sections-1"
COMPLETION_PIPELINE_VERSION = "existing-vmtk-evidence-completion-1"


class CenterlineCompletionError(RuntimeError):
    """Existing geometry evidence is absent, inconsistent, or invalid."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not rows:
        raise CenterlineCompletionError(f"cannot_write_empty_csv:{path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o600)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_binary(
    path: Path, *, require_nonempty: bool = True
) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3:
        raise CenterlineCompletionError(f"mask_not_3d:{path.name}")
    mask = np.asarray(data > 0, dtype=bool)
    if require_nonempty and not mask.any():
        raise CenterlineCompletionError(f"mask_empty:{path.name}")
    return image, mask


def _same_geometry(
    first: nib.spatialimages.SpatialImage,
    second: nib.spatialimages.SpatialImage,
) -> bool:
    return first.shape == second.shape and np.allclose(
        first.affine, second.affine, atol=1e-6
    )


def _spacing(image: nib.spatialimages.SpatialImage) -> np.ndarray:
    return np.asarray(
        [np.linalg.norm(image.affine[:3, axis]) for axis in range(3)],
        dtype=float,
    )


def _mask_bbox(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = []
    for axis in range(3):
        other = tuple(index for index in range(3) if index != axis)
        occupied = np.flatnonzero(mask.any(axis=other))
        if not len(occupied):
            raise CenterlineCompletionError("mask_bbox_empty")
        axes.append((int(occupied[0]), int(occupied[-1]) + 1))
    return (
        np.asarray([item[0] for item in axes], dtype=int),
        np.asarray([item[1] for item in axes], dtype=int),
    )


def _crop_masks(
    affine: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    padding_voxels: int = 4,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    boxes = [_mask_bbox(mask) for mask in masks.values() if mask.any()]
    if not boxes:
        raise CenterlineCompletionError("all_masks_empty")
    start = np.min(np.stack([box[0] for box in boxes]), axis=0)
    stop = np.max(np.stack([box[1] for box in boxes]), axis=0)
    shape = np.asarray(next(iter(masks.values())).shape, dtype=int)
    start = np.maximum(0, start - padding_voxels)
    stop = np.minimum(shape, stop + padding_voxels)
    slices = tuple(slice(int(start[axis]), int(stop[axis])) for axis in range(3))
    translation = np.eye(4)
    translation[:3, 3] = start
    cropped_affine = affine @ translation
    return cropped_affine, {
        name: np.ascontiguousarray(mask[slices]) for name, mask in masks.items()
    }


def _sample_volume(
    volume: np.ndarray,
    points_ras_mm: np.ndarray,
    affine: np.ndarray,
    *,
    order: int,
    cval: float,
) -> np.ndarray:
    voxels = nib.affines.apply_affine(np.linalg.inv(affine), points_ras_mm)
    return ndimage.map_coordinates(
        volume,
        [voxels[:, axis] for axis in range(3)],
        order=order,
        mode="constant",
        cval=cval,
        prefilter=False,
    )


def _read_centerline(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfPoints() < 2:
        raise CenterlineCompletionError("vtp_has_too_few_points")
    if poly.GetNumberOfLines() != 1:
        raise CenterlineCompletionError(
            f"vtp_requires_single_polyline:{poly.GetNumberOfLines()}"
        )
    lines = poly.GetLines()
    lines.InitTraversal()
    ids = vtk.vtkIdList()
    if not lines.GetNextCell(ids) or ids.GetNumberOfIds() < 2:
        raise CenterlineCompletionError("vtp_polyline_missing")
    point_ids = np.asarray(
        [ids.GetId(index) for index in range(ids.GetNumberOfIds())], dtype=int
    )
    points = np.asarray([poly.GetPoint(int(index)) for index in point_ids], dtype=float)
    radius_data = poly.GetPointData().GetArray("MaximumInscribedSphereRadius")
    if radius_data is None:
        raise CenterlineCompletionError("maximum_inscribed_sphere_radius_missing")
    radius = np.asarray(vtk_to_numpy(radius_data)[point_ids], dtype=float)
    if len(radius) != len(points) or not np.all(np.isfinite(radius)) or np.any(radius <= 0):
        raise CenterlineCompletionError("maximum_inscribed_sphere_radius_invalid")
    structure = {
        "vtk_class": poly.GetClassName(),
        "number_of_points": int(poly.GetNumberOfPoints()),
        "number_of_lines": int(poly.GetNumberOfLines()),
        "number_of_polys": int(poly.GetNumberOfPolys()),
        "point_data_arrays": [
            str(poly.GetPointData().GetArrayName(index))
            for index in range(poly.GetPointData().GetNumberOfArrays())
        ],
    }
    return points, radius, structure


def _warning_codes(text: str) -> list[str]:
    codes: list[str] = []
    folded = text.casefold()
    if "unable to factor linear system" in folded:
        codes.append("VTK_LINEAR_SYSTEM_FACTOR_WARNING")
    if "degenerate triangles" in folded or "degenerate triangle" in folded:
        codes.append("VTK_DELAUNAY_DEGENERATE_TRIANGLES")
    if text.strip() and not codes:
        codes.append("VTK_UNCLASSIFIED_STDERR_WARNING")
    return codes


@dataclass
class CenterlineValidation:
    status: str
    reason: str | None
    centerline_sha256: str
    validator_version: str
    vtk_structure: dict[str, Any]
    native_spacing_mm: list[float]
    physical_tolerance_mm: float
    original_point_count: int
    derived_point_count: int
    duplicate_points_removed: int
    length_mm: float | None
    median_step_mm: float | None
    maximum_step_mm: float | None
    abnormal_step_detected: bool
    self_loop_detected: bool
    ica_to_cca_return_detected: bool
    lumen_containment_fraction: float
    maximum_outside_lumen_mm: float
    endpoint_evidence: dict[str, Any]
    edt_agreement: dict[str, Any]
    branch_transition_index: int | None
    branch_transition_distance_mm: float | None
    warnings: list[str]
    points_ras_mm: np.ndarray = field(repr=False)
    mis_radius_mm: np.ndarray = field(repr=False)
    edt_radius_mm: np.ndarray = field(repr=False)
    arclength_mm: np.ndarray = field(repr=False)
    branch_assignment: list[str] = field(repr=False)
    plaque_adjacent: np.ndarray = field(repr=False)

    def to_dict(self, *, include_profile: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "points_ras_mm",
            "mis_radius_mm",
            "edt_radius_mm",
            "arclength_mm",
            "branch_assignment",
            "plaque_adjacent",
        ):
            payload.pop(key, None)
        if include_profile:
            payload["profile"] = self.profile_rows()
        return payload

    def profile_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, point in enumerate(self.points_ras_mm):
            mis = float(self.mis_radius_mm[index])
            edt = float(self.edt_radius_mm[index])
            rows.append(
                {
                    "index": index,
                    "arclength_mm": round(float(self.arclength_mm[index]), 6),
                    "ras_x_mm": round(float(point[0]), 6),
                    "ras_y_mm": round(float(point[1]), 6),
                    "ras_z_mm": round(float(point[2]), 6),
                    "mis_radius_mm": round(mis, 6),
                    "mis_diameter_mm": round(2.0 * mis, 6),
                    "edt_radius_mm": round(edt, 6),
                    "mis_edt_error_mm": round(mis - edt, 6),
                    "branch_assignment": self.branch_assignment[index],
                    "plaque_adjacent": bool(self.plaque_adjacent[index]),
                }
            )
        return rows


def validate_centerline_candidate(
    *,
    centerline_path: Path,
    lumen_path: Path,
    cca_prior_path: Path,
    ica_prior_path: Path,
    plaque_path: Path | None = None,
    warning_text: str = "",
) -> CenterlineValidation:
    points, radius, structure = _read_centerline(centerline_path)
    lumen_image, lumen = _load_binary(lumen_path)
    cca_image, cca = _load_binary(cca_prior_path)
    ica_image, ica = _load_binary(ica_prior_path)
    for image in (cca_image, ica_image):
        if not _same_geometry(lumen_image, image):
            raise CenterlineCompletionError("prior_geometry_mismatch")
    spacing = _spacing(lumen_image)
    voxel_diagonal = float(np.linalg.norm(spacing))
    tolerance = 0.5 * voxel_diagonal

    plaque = None
    plaque_image = None
    if plaque_path is not None and plaque_path.is_file():
        plaque_image, plaque = _load_binary(plaque_path, require_nonempty=False)
        if not _same_geometry(lumen_image, plaque_image):
            raise CenterlineCompletionError("plaque_geometry_mismatch")
    crop_inputs = {"lumen": lumen, "cca": cca, "ica": ica}
    if plaque is not None:
        crop_inputs["plaque"] = plaque
    cropped_affine, cropped = _crop_masks(lumen_image.affine, crop_inputs)
    lumen = cropped["lumen"]
    cca = cropped["cca"]
    ica = cropped["ica"]
    if plaque is not None:
        plaque = cropped["plaque"]

    cca_outside = ndimage.distance_transform_edt(~cca, sampling=spacing)
    ica_outside = ndimage.distance_transform_edt(~ica, sampling=spacing)
    cca_distance_original = _sample_volume(
        cca_outside, points, cropped_affine, order=1, cval=np.inf
    )
    ica_distance_original = _sample_volume(
        ica_outside, points, cropped_affine, order=1, cval=np.inf
    )
    if cca_distance_original[-1] + tolerance < cca_distance_original[0] and (
        ica_distance_original[0] + tolerance < ica_distance_original[-1]
    ):
        points = points[::-1].copy()
        radius = radius[::-1].copy()

    increments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], increments > max(1e-8, tolerance * 1e-5)))
    duplicate_count = int((~keep).sum())
    points = points[keep]
    radius = radius[keep]
    if len(points) < 10:
        raise CenterlineCompletionError("centerline_too_short_after_duplicate_removal")
    increments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arclength = np.concatenate(([0.0], np.cumsum(increments)))
    median_step = float(np.median(increments))
    mad = float(np.median(np.abs(increments - median_step)))
    step_limit = max(3.0 * voxel_diagonal, median_step + 10.0 * max(mad, 1e-6))
    abnormal_step = bool(np.any(increments <= 0) or np.max(increments) > step_limit)

    exclusion_span = max(3, int(math.ceil(2.0 / max(median_step, 1e-6))))
    close_pairs = cKDTree(points).query_pairs(r=max(tolerance, median_step * 0.75))
    self_loop = any(abs(first - second) > exclusion_span for first, second in close_pairs)

    lumen_outside = ndimage.distance_transform_edt(~lumen, sampling=spacing)
    outside_distance = _sample_volume(
        lumen_outside, points, cropped_affine, order=1, cval=np.inf
    )
    contained = np.isfinite(outside_distance) & (outside_distance <= tolerance)
    containment_fraction = float(np.mean(contained))
    maximum_outside = float(np.max(outside_distance[np.isfinite(outside_distance)]))

    cca_distance = _sample_volume(
        cca_outside, points, cropped_affine, order=1, cval=np.inf
    )
    ica_distance = _sample_volume(
        ica_outside, points, cropped_affine, order=1, cval=np.inf
    )
    endpoint_tolerance = max(voxel_diagonal, 2.0 * tolerance)
    endpoint = {
        "first_to_cca_prior_mm": round(float(cca_distance[0]), 6),
        "first_to_ica_prior_mm": round(float(ica_distance[0]), 6),
        "last_to_cca_prior_mm": round(float(cca_distance[-1]), 6),
        "last_to_ica_prior_mm": round(float(ica_distance[-1]), 6),
        "tolerance_mm": round(endpoint_tolerance, 6),
        "cca_source_valid": bool(
            cca_distance[0] <= endpoint_tolerance
            and cca_distance[0] + tolerance < ica_distance[0]
        ),
        "ica_target_valid": bool(
            ica_distance[-1] <= endpoint_tolerance
            and ica_distance[-1] + tolerance < cca_distance[-1]
        ),
    }
    raw_ica = ica_distance <= cca_distance
    transition_candidates = np.flatnonzero(raw_ica)
    transition = int(transition_candidates[0]) if len(transition_candidates) else None
    ica_return = bool(
        transition is None
        or np.any(
            cca_distance[transition + 1 :] + tolerance
            < ica_distance[transition + 1 :]
        )
    )
    branch: list[str] = []
    transition_distance = float(arclength[transition]) if transition is not None else None
    band = max(2.0 * voxel_diagonal, 2.0)
    for distance in arclength:
        if transition_distance is not None and abs(distance - transition_distance) <= band:
            branch.append("BIFURCATION")
        elif transition_distance is not None and distance > transition_distance:
            branch.append("ICA")
        else:
            branch.append("CCA")

    lumen_inside = ndimage.distance_transform_edt(lumen, sampling=spacing)
    edt_radius = _sample_volume(
        lumen_inside, points, cropped_affine, order=1, cval=0.0
    )
    error = np.abs(radius - edt_radius)
    radius_std = float(np.std(radius))
    edt_std = float(np.std(edt_radius))
    if radius_std < 1e-8 and edt_std < 1e-8:
        correlation = 1.0 if float(np.median(error)) <= tolerance else 0.0
    elif radius_std < 1e-8 or edt_std < 1e-8:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(radius, edt_radius)[0, 1])
    agreement = {
        "independent_method": "SCIPY_PHYSICAL_EUCLIDEAN_DISTANCE_TRANSFORM",
        "correlation": round(correlation, 6),
        "median_absolute_error_mm": round(float(np.median(error)), 6),
        "p95_absolute_error_mm": round(float(np.percentile(error, 95)), 6),
        "maximum_absolute_error_mm": round(float(np.max(error)), 6),
        "fraction_within_physical_tolerance": round(float(np.mean(error <= tolerance)), 6),
        "tolerance_mm": round(tolerance, 6),
    }

    plaque_adjacent = np.zeros(len(points), dtype=bool)
    if plaque is not None:
        if plaque.any():
            plaque_distance = ndimage.distance_transform_edt(~plaque, sampling=spacing)
            distance = _sample_volume(
                plaque_distance, points, cropped_affine, order=1, cval=np.inf
            )
            plaque_adjacent = distance <= (radius + voxel_diagonal)

    failures: list[str] = []
    if not endpoint["cca_source_valid"] or not endpoint["ica_target_valid"]:
        failures.append("CCA_ICA_ENDPOINT_EVIDENCE_FAILED")
    if containment_fraction < 0.98 or maximum_outside > voxel_diagonal:
        failures.append("LUMEN_CONTAINMENT_FAILED")
    if self_loop:
        failures.append("NONLOCAL_SELF_LOOP_DETECTED")
    if abnormal_step:
        failures.append("ABNORMAL_CENTERLINE_STEP_DETECTED")
    if ica_return:
        failures.append("ICA_TO_CCA_RETURN_DETECTED")
    if (
        not math.isfinite(correlation)
        or correlation < 0.95
        or agreement["fraction_within_physical_tolerance"] < 0.95
    ):
        failures.append("MIS_EDT_AGREEMENT_FAILED")

    return CenterlineValidation(
        status="CENTERLINE_VALIDATED" if not failures else "CENTERLINE_VALIDATION_FAILED",
        reason=",".join(failures) if failures else None,
        centerline_sha256=_sha256(centerline_path),
        validator_version=CENTERLINE_VALIDATOR_VERSION,
        vtk_structure=structure,
        native_spacing_mm=[round(float(value), 6) for value in spacing],
        physical_tolerance_mm=round(tolerance, 6),
        original_point_count=int(structure["number_of_points"]),
        derived_point_count=len(points),
        duplicate_points_removed=duplicate_count,
        length_mm=round(float(arclength[-1]), 6),
        median_step_mm=round(median_step, 6),
        maximum_step_mm=round(float(np.max(increments)), 6),
        abnormal_step_detected=abnormal_step,
        self_loop_detected=self_loop,
        ica_to_cca_return_detected=ica_return,
        lumen_containment_fraction=round(containment_fraction, 6),
        maximum_outside_lumen_mm=round(maximum_outside, 6),
        endpoint_evidence=endpoint,
        edt_agreement=agreement,
        branch_transition_index=transition,
        branch_transition_distance_mm=(
            round(transition_distance, 6) if transition_distance is not None else None
        ),
        warnings=_warning_codes(warning_text),
        points_ras_mm=points,
        mis_radius_mm=radius,
        edt_radius_mm=edt_radius,
        arclength_mm=arclength,
        branch_assignment=branch,
        plaque_adjacent=plaque_adjacent,
    )


def _orthonormal_plane(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = tangent / np.linalg.norm(tangent)
    helper = np.asarray([1.0, 0.0, 0.0])
    if abs(float(np.dot(tangent, helper))) > 0.85:
        helper = np.asarray([0.0, 1.0, 0.0])
    first = np.cross(tangent, helper)
    first /= np.linalg.norm(first)
    second = np.cross(tangent, first)
    second /= np.linalg.norm(second)
    return first, second


def _local_tangent(points: np.ndarray, index: int, support: int) -> np.ndarray:
    start = max(0, index - support)
    end = min(len(points) - 1, index + support)
    tangent = points[end] - points[start]
    if np.linalg.norm(tangent) <= 1e-8:
        raise CenterlineCompletionError("local_tangent_degenerate")
    return tangent / np.linalg.norm(tangent)


def _component_at_center(sample: np.ndarray) -> tuple[np.ndarray, bool]:
    labels, count = ndimage.label(sample, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return np.zeros_like(sample, dtype=bool), False
    center = np.asarray(sample.shape) // 2
    label = int(labels[tuple(center)])
    center_supported = label > 0
    if label == 0:
        foreground = np.argwhere(labels > 0)
        if not len(foreground):
            return np.zeros_like(sample, dtype=bool), False
        nearest = foreground[np.argmin(np.linalg.norm(foreground - center, axis=1))]
        label = int(labels[tuple(nearest)])
    return labels == label, center_supported


def _feret_widths(component: np.ndarray, grid_step_mm: float) -> tuple[float, float]:
    coords = np.argwhere(component).astype(float)
    if len(coords) < 3:
        return 0.0, 0.0
    coords = (coords - np.mean(coords, axis=0)) * grid_step_mm
    widths = []
    for angle in np.linspace(0.0, math.pi, 180, endpoint=False):
        axis = np.asarray([math.cos(angle), math.sin(angle)])
        projection = coords @ axis
        widths.append(float(np.max(projection) - np.min(projection) + grid_step_mm))
    return min(widths), max(widths)


@dataclass
class OrthogonalSections:
    status: str
    reason: str | None
    rows: list[dict[str, Any]]
    valid_count: int
    qc: dict[str, Any]

    def to_dict(self, *, include_rows: bool = False) -> dict[str, Any]:
        payload = {
            "status": self.status,
            "reason": self.reason,
            "valid_count": self.valid_count,
            "qc": self.qc,
        }
        if include_rows:
            payload["rows"] = self.rows
        return payload


def measure_orthogonal_sections(
    centerline: CenterlineValidation,
    lumen_path: Path,
    plaque_path: Path | None = None,
) -> OrthogonalSections:
    if centerline.status != "CENTERLINE_VALIDATED":
        return OrthogonalSections(
            status="CROSS_SECTIONS_NOT_VALIDATED",
            reason="CENTERLINE_NOT_VALIDATED",
            rows=[],
            valid_count=0,
            qc={"vmtk_centerline_sections_used": False},
        )
    image, lumen = _load_binary(lumen_path)
    spacing = _spacing(image)
    cropped_affine, cropped = _crop_masks(image.affine, {"lumen": lumen})
    lumen = cropped["lumen"]
    voxel_diagonal = float(np.linalg.norm(spacing))
    grid_step = float(np.min(spacing) / 2.0)
    tangent_support = max(
        1,
        int(math.ceil(1.5 * voxel_diagonal / max(centerline.median_step_mm or 1.0, 1e-6))),
    )
    rows: list[dict[str, Any]] = []
    for index, point in enumerate(centerline.points_ras_mm):
        tangent = _local_tangent(centerline.points_ras_mm, index, tangent_support)
        basis_u, basis_v = _orthonormal_plane(tangent)
        radius = float(centerline.mis_radius_mm[index])
        half_extent = max(6.0, 2.5 * radius + 2.0 * voxel_diagonal)
        axis = np.arange(-half_extent, half_extent + grid_step * 0.5, grid_step)
        grid_u, grid_v = np.meshgrid(axis, axis, indexing="ij")
        world = (
            point[None, None, :]
            + grid_u[..., None] * basis_u[None, None, :]
            + grid_v[..., None] * basis_v[None, None, :]
        )
        voxels = nib.affines.apply_affine(np.linalg.inv(cropped_affine), world.reshape(-1, 3))
        sampled = ndimage.map_coordinates(
            lumen.astype(np.uint8),
            [voxels[:, dim] for dim in range(3)],
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).reshape(grid_u.shape) > 0
        component, center_supported = _component_at_center(sampled)
        touches_border = bool(
            component[0, :].any()
            or component[-1, :].any()
            or component[:, 0].any()
            or component[:, -1].any()
        )
        pixel_count = int(component.sum())
        area = float(pixel_count * grid_step * grid_step)
        equivalent = 2.0 * math.sqrt(area / math.pi) if area > 0 else 0.0
        minimum, maximum = _feret_widths(component, grid_step)
        perimeter_pixels = int(np.logical_xor(component, ndimage.binary_erosion(component)).sum())
        area_error = float(max(grid_step * grid_step, perimeter_pixels * grid_step * grid_step))
        diameter_error = float(2.0 * voxel_diagonal + math.sqrt(2.0) * grid_step)
        valid = bool(
            center_supported
            and not touches_border
            and pixel_count >= 3
            and all(math.isfinite(value) and value > 0 for value in (area, equivalent, minimum, maximum))
        )
        rows.append(
            {
                **centerline.profile_rows()[index],
                "section_area_mm2": round(area, 6) if valid else None,
                "equivalent_diameter_mm": round(equivalent, 6) if valid else None,
                "minimum_caliper_mm": round(minimum, 6) if valid else None,
                "maximum_caliper_mm": round(maximum, 6) if valid else None,
                "section_closed": bool(not touches_border and pixel_count > 0),
                "centerline_component_selected": center_supported,
                "section_valid": valid,
                "area_uncertainty_upper_bound_mm2": round(area_error, 6),
                "diameter_uncertainty_upper_bound_mm": round(diameter_error, 6),
            }
        )
    valid_rows = [row for row in rows if row["section_valid"]]
    valid_fraction = len(valid_rows) / len(rows) if rows else 0.0
    if valid_rows:
        differences = np.asarray(
            [
                abs(float(row["minimum_caliper_mm"]) - float(row["mis_diameter_mm"]))
                for row in valid_rows
            ]
        )
        bounds = np.asarray(
            [float(row["diameter_uncertainty_upper_bound_mm"]) for row in valid_rows]
        )
        agreement_fraction = float(np.mean(differences <= bounds))
        median_difference = float(np.median(differences))
    else:
        agreement_fraction = 0.0
        median_difference = math.inf
    failures: list[str] = []
    if valid_fraction < 0.9:
        failures.append("INSUFFICIENT_VALID_NATIVE_SECTIONS")
    if agreement_fraction < 0.9:
        failures.append("SECTION_MIS_RESOLUTION_AGREEMENT_FAILED")
    qc = {
        "engine_version": SECTION_ENGINE_VERSION,
        "vmtk_centerline_sections_used": False,
        "measurement_plane": "ORTHOGONAL_TO_PHYSICAL_CENTERLINE",
        "native_spacing_mm": [round(float(value), 6) for value in spacing],
        "plane_grid_step_mm": round(grid_step, 6),
        "physical_voxel_diagonal_mm": round(voxel_diagonal, 6),
        "valid_fraction": round(valid_fraction, 6),
        "closed_section_fraction": round(
            float(np.mean([row["section_closed"] for row in rows])), 6
        ),
        "mis_min_caliper_agreement_fraction_within_resolution_bound": round(
            agreement_fraction, 6
        ),
        "median_mis_min_caliper_difference_mm": (
            round(median_difference, 6) if math.isfinite(median_difference) else None
        ),
        "acceptance_model": (
            "section must contain the centerline component, remain closed inside the "
            "sampling plane, be finite/positive, and agree with MIS minimum caliber "
            "within a bound derived from the native voxel diagonal and plane grid"
        ),
    }
    return OrthogonalSections(
        status="CROSS_SECTIONS_VALIDATED" if not failures else "CROSS_SECTIONS_NOT_VALIDATED",
        reason=",".join(failures) if failures else None,
        rows=rows,
        valid_count=len(valid_rows),
        qc=qc,
    )


def _stable_reference_windows(
    rows: list[dict[str, Any]],
    *,
    start_after_mm: float,
    support_mm: float = 10.0,
) -> list[dict[str, Any]]:
    distance = np.asarray([float(row["arclength_mm"]) for row in rows])
    diameter = np.asarray(
        [
            float(row["equivalent_diameter_mm"])
            if row["section_valid"] and row["equivalent_diameter_mm"] is not None
            else np.nan
            for row in rows
        ]
    )
    plaque = np.asarray([bool(row["plaque_adjacent"]) for row in rows])
    branch = np.asarray([str(row["branch_assignment"]) for row in rows])
    uncertainty = np.asarray(
        [float(row["diameter_uncertainty_upper_bound_mm"]) for row in rows]
    )
    windows: list[dict[str, Any]] = []
    for start in distance[(distance >= start_after_mm) & (branch == "ICA")]:
        selected = (
            (distance >= start)
            & (distance <= start + support_mm)
            & (branch == "ICA")
            & np.isfinite(diameter)
        )
        if selected.sum() < 5 or distance[selected][-1] - distance[selected][0] < support_mm * 0.9:
            continue
        x = distance[selected]
        y = diameter[selected]
        median = float(np.median(y))
        slope = float(np.polyfit(x, y, 1)[0])
        robust_spread = float(np.percentile(y, 75) - np.percentile(y, 25))
        resolution_bound = float(np.median(uncertainty[selected]))
        stable = bool(
            robust_spread <= resolution_bound
            and abs(slope) * support_mm <= resolution_bound
            and not plaque[selected].any()
        )
        windows.append(
            {
                "start_index": int(np.flatnonzero(selected)[0]),
                "end_index": int(np.flatnonzero(selected)[-1]),
                "start_mm": round(float(x[0]), 6),
                "end_mm": round(float(x[-1]), 6),
                "support_length_mm": round(float(x[-1] - x[0]), 6),
                "median_diameter_mm": round(median, 6),
                "iqr_mm": round(robust_spread, 6),
                "slope_mm_per_mm": round(slope, 6),
                "resolution_uncertainty_bound_mm": round(resolution_bound, 6),
                "plaque_adjacent": bool(plaque[selected].any()),
                "stable": stable,
            }
        )
    return windows


def evaluate_nascet_from_sections(
    centerline: CenterlineValidation,
    sections: OrthogonalSections,
) -> dict[str, Any]:
    base = {
        "classification": "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
        "method": (
            "NASCET formula using independently validated native orthogonal lumen "
            "sections and a stable distal ICA reference"
        ),
        "measurements_emitted": False,
        "limitations": ["RESEARCH_ONLY", "NOT_CLINICALLY_VALIDATED"],
    }
    if sections.status != "CROSS_SECTIONS_VALIDATED":
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "UNDETERMINED",
            "reason": "CROSS_SECTIONS_NOT_VALIDATED",
        }
    rows = sections.rows
    distance = np.asarray([float(row["arclength_mm"]) for row in rows])
    diameter = np.asarray(
        [
            float(row["equivalent_diameter_mm"])
            if row["section_valid"] and row["equivalent_diameter_mm"] is not None
            else np.nan
            for row in rows
        ]
    )
    uncertainty = np.asarray(
        [float(row["diameter_uncertainty_upper_bound_mm"]) for row in rows]
    )
    branch = np.asarray([str(row["branch_assignment"]) for row in rows])
    plaque = np.asarray([bool(row["plaque_adjacent"]) for row in rows])
    valid = np.isfinite(diameter)
    if valid.sum() < 10:
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "UNDETERMINED",
            "reason": "INSUFFICIENT_VALID_SECTION_PROFILE",
        }
    interpolated = np.interp(distance, distance[valid], diameter[valid])
    median_step = float(np.median(np.diff(distance)))
    persistence_mm = max(3.0 * centerline.physical_tolerance_mm, 3.0)
    filter_size = max(3, int(round(persistence_mm / max(median_step, 1e-6))) | 1)
    smoothed = ndimage.median_filter(interpolated, size=filter_size, mode="nearest")
    bifurcation = float(centerline.branch_transition_distance_mm or 0.0)
    endpoint_margin = max(5.0, 3.0 * centerline.physical_tolerance_mm)
    eligible = np.flatnonzero(
        (branch == "ICA")
        & (distance >= bifurcation + endpoint_margin)
        & (distance <= distance[-1] - endpoint_margin)
        & valid
    )
    candidates: list[dict[str, Any]] = []
    for index in eligible:
        local = np.abs(distance - distance[index]) <= persistence_mm / 2.0
        if smoothed[index] > np.min(smoothed[local]) + 1e-9:
            continue
        windows = [
            item
            for item in _stable_reference_windows(
                rows,
                start_after_mm=float(distance[index] + endpoint_margin),
            )
            if item["stable"]
        ]
        if not windows:
            continue
        reference = max(windows, key=lambda item: item["median_diameter_mm"])
        lesion = eligible[
            np.abs(distance[eligible] - distance[index]) <= persistence_mm / 2.0
        ]
        d_min = float(np.median(smoothed[lesion]))
        d_ref = float(reference["median_diameter_mm"])
        reduction = d_ref - d_min
        combined_uncertainty = float(
            np.median(uncertainty[lesion])
            + reference["resolution_uncertainty_bound_mm"]
        )
        candidates.append(
            {
                "index": int(index),
                "d_min_mm": d_min,
                "d_reference_mm": d_ref,
                "reduction_mm": reduction,
                "combined_uncertainty_mm": combined_uncertainty,
                "plaque_support": bool(plaque[lesion].any()),
                "reference": reference,
                "persistent_support_mm": persistence_mm,
            }
        )
    if not candidates:
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "NO_DEFENSIBLE_STENOSIS_DETECTED",
            "reason": "NO_PERSISTENT_FOCAL_ICA_REDUCTION_WITH_STABLE_DISTAL_REFERENCE",
            "qc": [
                "global_minimum_not_used",
                "endpoints_and_bifurcation_excluded",
                "distal_reference_must_be_stable_and_plaque_free",
            ],
        }
    strongest = max(candidates, key=lambda item: item["reduction_mm"])
    if strongest["reduction_mm"] <= strongest["combined_uncertainty_mm"]:
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "UNDETERMINED",
            "reason": "CANDIDATE_REDUCTION_DOES_NOT_EXCEED_NATIVE_RESOLUTION_UNCERTAINTY",
            "qc": [
                "persistent_reduction_candidate_present",
                "stable_distal_reference_present",
                "measurement_uncertainty_blocks_nascet",
            ],
        }
    if not strongest["plaque_support"]:
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "UNDETERMINED",
            "reason": "FOCAL_REDUCTION_LACKS_LOCAL_PLAQUE_SUPPORT",
            "qc": [
                "persistent_reduction_candidate_present",
                "stable_distal_reference_present",
                "plaque_support_absent_at_candidate",
            ],
        }
    index = int(strongest["index"])
    d_min = float(strongest["d_min_mm"])
    d_ref = float(strongest["d_reference_mm"])
    try:
        value = nascet_percentage(d_min, d_ref)
    except ValueError:
        return {
            **base,
            "status": "NOT_COMPUTABLE",
            "stenosis_detection_status": "UNDETERMINED",
            "reason": "NASCET_FORMULA_OUTSIDE_NON_OCCLUSION_DOMAIN",
        }
    reference = strongest["reference"]
    return {
        **base,
        "status": "NASCET_RESEARCH_CANDIDATE",
        "measurements_emitted": True,
        "stenosis_detection_status": "NARROWING_DETECTED",
        "stenosis_pct": round(value, 6),
        "d_min_mm": round(d_min, 6),
        "d_reference_mm": round(d_ref, 6),
        "lesion_location_world_mm": [
            round(float(value), 6) for value in centerline.points_ras_mm[index]
        ],
        "reference_segment_world_mm": {
            "start": [
                round(float(value), 6)
                for value in centerline.points_ras_mm[int(reference["start_index"])]
            ],
            "end": [
                round(float(value), 6)
                for value in centerline.points_ras_mm[int(reference["end_index"])]
            ],
        },
        "profile_support": {
            "reference_length_mm": reference["support_length_mm"],
            "reference_slope_mm_per_mm": reference["slope_mm_per_mm"],
            "persistent_lesion_support_mm": strongest["persistent_support_mm"],
        },
        "qc": [
            "stable_distal_reference",
            "persistent_reduction",
            "local_plaque_support",
            "reduction_exceeds_native_resolution_uncertainty",
            "formula_independently_recomputed",
        ],
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CenterlineCompletionError(f"invalid_json:{path.name}") from exc
    if not isinstance(payload, dict):
        raise CenterlineCompletionError(f"json_not_object:{path.name}")
    return payload


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or _sha256(path) != expected:
        raise CenterlineCompletionError(f"sha256_mismatch:{label}")


def complete_imported_geometry(
    *,
    project_root: Path,
    case_uid: str,
    imported_version: str,
    total_masks_root: Path,
) -> Path:
    project_root = project_root.resolve()
    imported_root = (
        project_root
        / "artifacts_private/imported_geometry"
        / case_uid
        / imported_version
    )
    private_root = imported_root / "private"
    receipt = _read_json(imported_root / "import_receipt.json")
    manifest = _read_json(private_root / "provenance_manifest.json")
    if (
        receipt.get("case_uid") != case_uid
        or manifest.get("case_uid") != case_uid
        or receipt.get("import_contract") != "VERIFIED_VERSIONED_NO_OVERWRITE"
    ):
        raise CenterlineCompletionError("import_provenance_mismatch")
    active_path = imported_root.parent / "active_version.json"
    if active_path.exists():
        active = _read_json(active_path)
        if active.get("version") != imported_version:
            raise CenterlineCompletionError("requested_version_is_not_active")
    else:
        _write_json(
            active_path,
            {
                "case_uid": case_uid,
                "version": imported_version,
                "activation_policy": "EXPLICIT_LOCAL_IMMUTABLE_RESULT_VERSION",
                "sanitized_bundle_sha256": receipt.get("sanitized_bundle_sha256"),
                "private_bundle_sha256": receipt.get("private_bundle_sha256"),
            },
        )

    output_root = (
        project_root
        / "artifacts_private/derived_geometry"
        / case_uid
        / imported_version
    )
    result_path = output_root / "derived_geometry_result.json"
    if output_root.exists():
        if result_path.is_file():
            existing = _read_json(result_path)
            if (
                existing.get("pipeline_version") == COMPLETION_PIPELINE_VERSION
                and existing.get("case_uid") == case_uid
                and existing.get("imported_version") == imported_version
            ):
                return result_path
        raise CenterlineCompletionError("derived_output_exists_with_incompatible_state")
    output_root.mkdir(parents=True, mode=0o700)
    marker = output_root / "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"
    marker.write_text(
        "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE\n", encoding="utf-8"
    )
    marker.chmod(0o600)

    side_results: dict[str, Any] = {}
    for side in ("left", "right"):
        source_side = private_root / side
        side_manifest = manifest.get("sides", {}).get(side, {})
        declared = side_manifest.get("private_artifact_checksums", {})
        for name in ("lumen.nii.gz", "plaque.nii.gz"):
            _verify_hash(source_side / name, str(declared.get(name)), f"{side}/{name}")
        cca_path = total_masks_root / f"common_carotid_artery_{side}.nii.gz"
        ica_path = total_masks_root / f"internal_carotid_artery_{side}.nii.gz"
        expected_inputs = side_manifest.get("input_mask_sha256", {})
        _verify_hash(cca_path, str(expected_inputs.get("cca_prior")), f"{side}/cca_prior")
        _verify_hash(ica_path, str(expected_inputs.get("ica_prior")), f"{side}/ica_prior")
        validations: list[tuple[int, CenterlineValidation]] = []
        evidence: list[dict[str, Any]] = []
        for attempt in (1, 2, 3):
            centerline_path = source_side / f"centerline_attempt_{attempt}.vtp"
            expected = declared.get(centerline_path.name)
            if not centerline_path.is_file() or not isinstance(expected, str):
                continue
            _verify_hash(centerline_path, expected, f"{side}/{centerline_path.name}")
            warning_path = source_side / f"logs/centerline_attempt_{attempt}.stderr.txt"
            warning_text = warning_path.read_text(encoding="utf-8") if warning_path.is_file() else ""
            validation = validate_centerline_candidate(
                centerline_path=centerline_path,
                lumen_path=source_side / "lumen.nii.gz",
                cca_prior_path=cca_path,
                ica_prior_path=ica_path,
                plaque_path=source_side / "plaque.nii.gz",
                warning_text=warning_text,
            )
            validations.append((attempt, validation))
            evidence.append({"attempt": attempt, **validation.to_dict()})
        accepted = [item for item in validations if item[1].status == "CENTERLINE_VALIDATED"]
        if not accepted:
            side_results[side] = {
                "side": side,
                "centerline_produced": bool(validations),
                "centerline_status": "CENTERLINE_VALIDATION_FAILED",
                "centerline_attempts": evidence,
                "cross_sections_status": "CROSS_SECTIONS_NOT_VALIDATED",
                "nascet_candidate": {
                    "status": "NOT_COMPUTABLE",
                    "measurements_emitted": False,
                    "reason": "NO_EXISTING_CENTERLINE_PASSED_REPRODUCIBLE_VALIDATION",
                },
            }
            continue
        selected_attempt, selected = sorted(
            accepted,
            key=lambda item: (
                -item[1].derived_point_count,
                -float(item[1].edt_agreement["fraction_within_physical_tolerance"]),
                item[0],
            ),
        )[0]
        selected_path = source_side / f"centerline_attempt_{selected_attempt}.vtp"
        side_output = output_root / side
        side_output.mkdir(mode=0o700)
        validation_path = side_output / "centerline_validation.json"
        profile_path = side_output / "diameter_profile_centerline.csv"
        sections_path = side_output / "orthogonal_sections.csv"
        _write_json(validation_path, selected.to_dict())
        _write_csv(profile_path, selected.profile_rows())
        sections = measure_orthogonal_sections(
            selected,
            source_side / "lumen.nii.gz",
            source_side / "plaque.nii.gz",
        )
        _write_csv(sections_path, sections.rows)
        section_qc_path = side_output / "orthogonal_sections_qc.json"
        _write_json(section_qc_path, sections.to_dict())
        nascet = evaluate_nascet_from_sections(selected, sections)
        side_results[side] = {
            "side": side,
            "surface_status": "PASS",
            "centerline_produced": True,
            "centerline_status": selected.status,
            "centerline_attempt_used": selected_attempt,
            "centerline_source_relative_path": str(
                selected_path.relative_to(project_root)
            ),
            "centerline_source_sha256": selected.centerline_sha256,
            "centerline_length_mm": selected.length_mm,
            "centerline_validation": selected.to_dict(),
            "centerline_attempts": evidence,
            "diameter_profile_status": "REAL_PHYSICAL_PROFILE_AVAILABLE",
            "diameter_profile_relative_path": str(profile_path.relative_to(project_root)),
            "diameter_profile_sha256": _sha256(profile_path),
            "cross_sections_status": sections.status,
            "number_of_valid_sections": sections.valid_count,
            "cross_sections_qc": sections.qc,
            "cross_sections_relative_path": str(sections_path.relative_to(project_root)),
            "cross_sections_sha256": _sha256(sections_path),
            "nascet_candidate": nascet,
            "ecst": {
                "status": "NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE",
                "value_pct": None,
                "method": "NO_NASCET_TO_ECST_CONVERSION",
                "reason": (
                    "current lumen and plaque labels do not establish a validated "
                    "original outer bulb diameter at the lesion"
                ),
                "conversion_from_nascet_used": False,
            },
            "artifact_checksums": {
                "centerline_validation.json": _sha256(validation_path),
                "diameter_profile_centerline.csv": _sha256(profile_path),
                "orthogonal_sections.csv": _sha256(sections_path),
                "orthogonal_sections_qc.json": _sha256(section_qc_path),
            },
        }
    result = {
        "schema_version": 1,
        "classification": "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE",
        "case_uid": case_uid,
        "source_sha256": receipt.get("source_sha256"),
        "imported_version": imported_version,
        "pipeline_version": COMPLETION_PIPELINE_VERSION,
        "original_geometry_immutable": True,
        "vmtk_rerun": False,
        "model_inference_run": False,
        "sides": side_results,
    }
    _write_json(result_path, result)
    for path in output_root.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)
    return result_path
