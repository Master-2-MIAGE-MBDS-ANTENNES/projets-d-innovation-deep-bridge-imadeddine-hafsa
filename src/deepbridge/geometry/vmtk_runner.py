from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

if __package__:
    from .nascet import nascet_percentage
else:
    from nascet import nascet_percentage


CASE_CLASSIFICATION = "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"
PRIVATE_CLASSIFICATION = "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
GEOMETRY_RUNNER_VERSION = "geometry-vmtk-crash-safe-2"
VMTK_REQUIRED_VERSION = "1.5.0"
CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)
SIDES = ("left", "right")
STAGE_TIMEOUT_SECONDS = 30 * 60

SECOND_MODEL_COMMIT = "4f7c7111c1f696bd257035a882badb90d0bb96ca"
SECOND_MODEL_WEIGHT_SHA256 = (
    "d24a8526a05065b92ddabae5dfdc3507b927f0a296ed4323f7ec771829583285"
)

FORBIDDEN_ARCHIVE_SUFFIXES = (".dcm", ".xlsx", ".xls", ".cab")
FORBIDDEN_MEMBER_TOKENS = ("patientname", "patientid", "codes", "dicom")


class GeometryRunnerError(RuntimeError):
    """A geometry input or result violates the reproducible runner contract."""


@dataclass(frozen=True)
class GeometryInputs:
    case_uid: str
    source_sha256: str
    second_root: Path
    total_root: Path
    second_manifest: dict[str, Any]
    total_manifest: dict[str, Any]
    second_bundle_sha256: str
    total_bundle_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive_path: Path, destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=False)
    destination.chmod(0o700)
    names: list[str] = []
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                path = PurePosixPath(info.filename)
                lowered = info.filename.casefold()
                if (
                    info.is_dir()
                    or stat.S_ISLNK(info.external_attr >> 16)
                    or path.is_absolute()
                    or ".." in path.parts
                    or "" in path.parts
                    or info.filename in names
                ):
                    raise GeometryRunnerError(f"unsafe_zip_member:{info.filename}")
                if lowered.endswith(FORBIDDEN_ARCHIVE_SUFFIXES) or any(
                    token in lowered for token in FORBIDDEN_MEMBER_TOKENS
                ):
                    raise GeometryRunnerError(
                        f"forbidden_private_input_member:{info.filename}"
                    )
                names.append(info.filename)
                output = destination.joinpath(*path.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(info))
                output.chmod(0o600)
    except zipfile.BadZipFile as exc:
        raise GeometryRunnerError(f"invalid_zip:{archive_path.name}") from exc
    return names


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeometryRunnerError(f"invalid_json:{path.name}") from exc
    if not isinstance(value, dict):
        raise GeometryRunnerError(f"invalid_json_root:{path.name}")
    return value


def _mask_records_second(manifest: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for record in manifest.get("masks", []):
        if record.get("status") != "PRODUCED":
            continue
        provenance = record.get("provenance", {})
        key = (str(provenance.get("side")), str(provenance.get("structure")))
        records[key] = record
    return records


def _mask_records_total(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(record["structure"]): record
        for task in manifest.get("tasks", [])
        for record in task.get("masks", [])
    }


def _verified_mask_path(
    root: Path, record: dict[str, Any], expected_sha256: str
) -> Path:
    member = record.get("archive_path")
    if not isinstance(member, str):
        raise GeometryRunnerError("mask_archive_path_missing")
    path = (root / member).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise GeometryRunnerError(f"mask_missing:{member}")
    if sha256_file(path) != expected_sha256:
        raise GeometryRunnerError(f"mask_sha256_mismatch:{member}")
    return path


def verify_and_extract_inputs(
    second_bundle: Path, total_bundle: Path, workspace: Path
) -> GeometryInputs:
    if workspace.exists():
        raise GeometryRunnerError("workspace_already_exists_no_overwrite")
    workspace.mkdir(parents=True, mode=0o700)
    second_root = workspace / "second_model"
    total_root = workspace / "totalsegmentator"
    _safe_extract(second_bundle, second_root)
    _safe_extract(total_bundle, total_root)
    second = _json(second_root / "provenance_manifest.json")
    total = _json(total_root / "provenance_manifest.json")

    case_uid = str(second.get("case_uid", ""))
    source_sha256 = str(second.get("source_fingerprint", {}).get("sha256", ""))
    if not case_uid.startswith("case_") or len(source_sha256) != 64:
        raise GeometryRunnerError("second_model_identity_invalid")
    if total.get("case_uid") != case_uid:
        raise GeometryRunnerError("case_uid_mismatch_between_private_bundles")
    if total.get("source_fingerprint", {}).get("sha256") != source_sha256:
        raise GeometryRunnerError("source_sha256_mismatch_between_private_bundles")
    if second.get("classification") != PRIVATE_CLASSIFICATION:
        raise GeometryRunnerError("second_model_private_classification_mismatch")
    if total.get("classification") != PRIVATE_CLASSIFICATION:
        raise GeometryRunnerError("totalsegmentator_private_classification_mismatch")
    if total.get("source_nifti_included") is not False:
        raise GeometryRunnerError("totalsegmentator_source_contract_invalid")
    model = second.get("model", {})
    if model.get("commit") != SECOND_MODEL_COMMIT:
        raise GeometryRunnerError("second_model_commit_mismatch")
    if model.get("weight_sha256") != SECOND_MODEL_WEIGHT_SHA256:
        raise GeometryRunnerError("second_model_checkpoint_mismatch")

    second_records = _mask_records_second(second)
    total_records = _mask_records_total(total)
    expected_second = {
        (side, structure) for side in ("left", "right") for structure in ("lumen", "plaque")
    }
    expected_total = {
        f"{branch}_carotid_artery_{side}"
        for side in ("left", "right")
        for branch in ("common", "internal")
    }
    if set(second_records) != expected_second:
        raise GeometryRunnerError("second_model_mask_set_mismatch")
    if set(total_records) != expected_total:
        raise GeometryRunnerError("totalsegmentator_mask_set_mismatch")
    for record in second_records.values():
        provenance = record["provenance"]
        if provenance.get("case_uid") != case_uid or provenance.get("source_sha256") != source_sha256:
            raise GeometryRunnerError("second_model_mask_provenance_mismatch")
        _verified_mask_path(second_root, record, str(provenance["mask_sha256"]))
    for record in total_records.values():
        _verified_mask_path(total_root, record, str(record["sha256"]))

    return GeometryInputs(
        case_uid=case_uid,
        source_sha256=source_sha256,
        second_root=second_root,
        total_root=total_root,
        second_manifest=second,
        total_manifest=total,
        second_bundle_sha256=sha256_file(second_bundle),
        total_bundle_sha256=sha256_file(total_bundle),
    )


def _load_binary(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path))
    values = np.asanyarray(image.dataobj)
    if not np.isfinite(values).all() or not np.logical_or(values == 0, values == 1).all():
        raise GeometryRunnerError(f"mask_not_binary:{path.name}")
    return image, values.astype(bool)


def select_connecting_component(
    lumen: np.ndarray, cca_prior: np.ndarray, ica_prior: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    if not (lumen.shape == cca_prior.shape == ica_prior.shape):
        raise GeometryRunnerError("mask_shape_mismatch")
    labels, component_count = ndimage.label(lumen, structure=CONNECTIVITY_26)
    cca_labels = set(int(value) for value in np.unique(labels[cca_prior])) - {0}
    ica_labels = set(int(value) for value in np.unique(labels[ica_prior])) - {0}
    connecting = sorted(cca_labels & ica_labels)
    if len(connecting) != 1:
        raise GeometryRunnerError(
            f"connecting_component_count_invalid:{len(connecting)}"
        )
    selected_label = connecting[0]
    selected = labels == selected_label
    input_voxels = int(lumen.sum())
    selected_voxels = int(selected.sum())
    return selected, {
        "selection_method": "UNIQUE_26_CONNECTED_COMPONENT_INTERSECTING_CCA_AND_ICA_PRIORS",
        "input_component_count": int(component_count),
        "selected_component_label": selected_label,
        "input_voxel_count": input_voxels,
        "selected_voxel_count": selected_voxels,
        "selected_fraction": round(selected_voxels / input_voxels, 6),
        "discarded_disconnected_voxels": input_voxels - selected_voxels,
        "artificial_bridge_applied": False,
        "original_mask_modified": False,
    }


def select_prior_grounded_seed_points(
    component: np.ndarray,
    cca_prior: np.ndarray,
    ica_prior: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cca_overlap = np.argwhere(component & cca_prior)
    ica_overlap = np.argwhere(component & ica_prior)
    if not len(cca_overlap) or not len(ica_overlap):
        raise GeometryRunnerError("seed_prior_overlap_missing")
    cca_world = nib.affines.apply_affine(affine, cca_overlap)
    ica_world = nib.affines.apply_affine(affine, ica_overlap)
    ica_centroid = ica_world.mean(axis=0)
    source = cca_world[np.argmax(np.linalg.norm(cca_world - ica_centroid, axis=1))]
    target = ica_world[np.argmax(np.linalg.norm(ica_world - source, axis=1))]
    source = cca_world[np.argmax(np.linalg.norm(cca_world - target, axis=1))]
    separation = float(np.linalg.norm(target - source))
    if separation < 10.0:
        raise GeometryRunnerError("seed_separation_implausibly_short")
    return source, target, {
        "method": "FARTHEST_PHYSICAL_PAIR_WITHIN_COMPONENT_PRIOR_OVERLAPS",
        "source_evidence": "selected_component_intersection_with_verified_proximal_CCA_prior",
        "target_evidence": "selected_component_intersection_with_verified_distal_ICA_prior",
        "source_world_ras_mm": [round(float(v), 6) for v in source],
        "target_world_ras_mm": [round(float(v), 6) for v in target],
        "straight_line_separation_mm": round(separation, 6),
        "uses_voxel_z_sorting": False,
        "manual_clicks": False,
    }


def _world_distance_to_prior(points: np.ndarray, prior: np.ndarray, affine: np.ndarray) -> np.ndarray:
    prior_world = nib.affines.apply_affine(affine, np.argwhere(prior))
    return cKDTree(prior_world).query(points, k=1)[0]


def detect_nascet_candidate(
    rows: list[dict[str, Any]], bifurcation_distance_mm: float
) -> dict[str, Any]:
    base = {
        "status": "NOT_COMPUTABLE",
        "measurement_type": "AREA_EQUIVALENT_DIAMETER",
        "profile_support": {},
        "qc": [],
        "confidence": "NONE",
        "limitations": ["RESEARCH_ONLY", "NOT_CLINICALLY_VALIDATED"],
    }
    valid = [
        row
        for row in rows
        if row["section_closed"]
        and row["section_area_mm2"] > 0
        and math.isfinite(row["equivalent_diameter_mm"])
    ]
    if len(valid) < 20:
        base["qc"] = ["insufficient_closed_cross_sections"]
        return base
    distance = np.asarray([row["distance_mm"] for row in valid], dtype=float)
    diameter = np.asarray([row["equivalent_diameter_mm"] for row in valid], dtype=float)
    abrupt = np.zeros(len(valid), dtype=bool)
    relative_jump = np.abs(np.diff(diameter)) / np.maximum(diameter[:-1], 1e-6)
    abrupt[1:] |= relative_jump > 0.40
    abrupt[:-1] |= relative_jump > 0.40
    distal_start = bifurcation_distance_mm + 15.0
    endpoint_limit = distance[-1] - 5.0
    candidate_windows: list[tuple[int, int, float, float]] = []
    for start in range(len(valid)):
        if distance[start] < distal_start:
            continue
        stop = int(np.searchsorted(distance, distance[start] + 10.0, side="left"))
        if stop >= len(valid) or distance[stop] > endpoint_limit:
            continue
        values = diameter[start : stop + 1]
        positions = distance[start : stop + 1]
        if len(values) < 5 or abrupt[start : stop + 1].any():
            continue
        slope = float(np.polyfit(positions, values, 1)[0])
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if abs(slope) <= 0.05 and mad / max(median, 1e-6) <= 0.10:
            candidate_windows.append((start, stop, median, slope))
    if not candidate_windows:
        base["qc"] = ["stable_distal_ica_reference_not_found"]
        base["profile_support"] = {
            "closed_sections": len(valid),
            "distal_reference_min_distance_from_bifurcation_mm": 15.0,
            "required_stable_length_mm": 10.0,
        }
        return base
    ref_start, ref_stop, d_reference, ref_slope = candidate_windows[-1]
    lesion_indices = np.where(
        (distance >= bifurcation_distance_mm + 2.0)
        & (distance < distance[ref_start] - 2.0)
        & (~abrupt)
    )[0]
    if len(lesion_indices) < 5:
        base["qc"] = ["insufficient_defendable_ica_lesion_search_segment"]
        return base
    robust_candidates: list[tuple[float, int]] = []
    for index in lesion_indices:
        local = np.where(np.abs(distance - distance[index]) <= 1.5)[0]
        local = local[~abrupt[local]]
        if len(local) >= 3:
            robust_candidates.append((float(np.median(diameter[local])), int(index)))
    if not robust_candidates:
        base["qc"] = ["no_robust_local_minimum"]
        return base
    d_min, lesion_index = min(robust_candidates)
    if d_min <= 0 or d_min > d_reference:
        base["qc"] = ["minimum_not_smaller_than_distal_reference"]
        return base
    stenosis = nascet_percentage(d_min, d_reference)
    lesion = valid[lesion_index]
    ref_first = valid[ref_start]
    ref_last = valid[ref_stop]
    base.update(
        {
            "status": "NASCET_CANDIDATE",
            "stenosis_pct": round(float(stenosis), 6),
            "d_min_mm": round(d_min, 6),
            "d_reference_mm": round(d_reference, 6),
            "lesion_location_world_mm": [
                lesion["world_x"], lesion["world_y"], lesion["world_z"]
            ],
            "reference_segment_world_mm": {
                "start": [ref_first["world_x"], ref_first["world_y"], ref_first["world_z"]],
                "end": [ref_last["world_x"], ref_last["world_y"], ref_last["world_z"]],
            },
            "profile_support": {
                "closed_sections": len(valid),
                "reference_samples": ref_stop - ref_start + 1,
                "reference_length_mm": round(
                    distance[ref_stop] - distance[ref_start], 6
                ),
                "reference_slope_mm_per_mm": round(ref_slope, 6),
                "dmin_window_mm": 3.0,
            },
            "qc": ["stable_distal_reference", "robust_local_dmin", "abrupt_samples_excluded"],
            "confidence": "REQUIRES_SPECIALIST_REVIEW",
        }
    )
    return base


def ecst_result() -> dict[str, Any]:
    return {
        "status": "NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE",
        "reason": (
            "CarotidAnalyzer plaque labels do not establish a closed outer-wall or "
            "the original vessel diameter at the lesion"
        ),
        "required_evidence": "validated_outer_wall_or_original_diameter_geometry",
        "conversion_from_nascet_used": False,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    path.chmod(0o600)


def _write_polydata(path: Path, polydata: Any) -> None:
    import vtk

    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(polydata)
    writer.SetDataModeToBinary()
    if writer.Write() != 1:
        raise GeometryRunnerError(f"vtp_write_failed:{path.name}")
    path.chmod(0o600)


def _read_polydata(path: Path) -> Any:
    import vtk

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(reader.GetOutput())
    if output.GetNumberOfPoints() == 0 or output.GetNumberOfCells() == 0:
        raise GeometryRunnerError(f"vtp_empty:{path.name}")
    return output


def triangle_is_degenerate(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    *,
    minimum_area_mm2: float = 1e-10,
) -> bool:
    points = np.asarray((first, second, third), dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        return True
    area = 0.5 * float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])))
    return not math.isfinite(area) or area <= minimum_area_mm2


def _surface_from_component(mask: np.ndarray, affine: np.ndarray) -> Any:
    """Extract an unsmoothed physical-coordinate surface without topology repair."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    coordinates = np.argwhere(mask)
    if not len(coordinates):
        raise GeometryRunnerError("component_empty_before_surface")
    lower = np.maximum(coordinates.min(axis=0) - 2, 0)
    upper = np.minimum(coordinates.max(axis=0) + 3, np.asarray(mask.shape))
    cropped = mask[tuple(slice(int(lower[i]), int(upper[i])) for i in range(3))]
    image = vtk.vtkImageData()
    image.SetDimensions(*cropped.shape)
    scalars = numpy_to_vtk(cropped.astype(np.uint8).ravel(order="F"), deep=True)
    scalars.SetName("LumenMask")
    image.GetPointData().SetScalars(scalars)
    marching = vtk.vtkDiscreteMarchingCubes()
    marching.SetInputData(image)
    marching.SetValue(0, 1)
    marching.Update()
    matrix = vtk.vtkMatrix4x4()
    crop_affine = affine.copy()
    crop_affine[:3, 3] = nib.affines.apply_affine(affine, lower)
    for row in range(4):
        for column in range(4):
            matrix.SetElement(row, column, float(crop_affine[row, column]))
    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix)
    transformed = vtk.vtkTransformPolyDataFilter()
    transformed.SetTransform(transform)
    transformed.SetInputConnection(marching.GetOutputPort())
    transformed.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(transformed.GetOutput())
    return output


def _remove_degenerate_triangles(surface: Any) -> tuple[Any, int]:
    import vtk

    triangles = vtk.vtkCellArray()
    removed = 0
    for cell_index in range(surface.GetNumberOfCells()):
        cell = surface.GetCell(cell_index)
        if cell.GetNumberOfPoints() != 3:
            removed += 1
            continue
        ids = [int(cell.GetPointId(index)) for index in range(3)]
        points = [np.asarray(surface.GetPoint(index), dtype=float) for index in ids]
        if triangle_is_degenerate(*points):
            removed += 1
            continue
        triangles.InsertNextCell(3)
        for point_id in ids:
            triangles.InsertCellPoint(point_id)
    filtered = vtk.vtkPolyData()
    filtered.SetPoints(surface.GetPoints())
    filtered.SetPolys(triangles)
    filtered.GetPointData().ShallowCopy(surface.GetPointData())
    compact = vtk.vtkCleanPolyData()
    compact.SetInputData(filtered)
    compact.PointMergingOn()
    compact.ToleranceIsAbsoluteOn()
    compact.SetAbsoluteTolerance(1e-7)
    compact.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(compact.GetOutput())
    return output, removed


def _clean_surface(raw: Any) -> tuple[Any, int]:
    """Clean and orient a surface without smoothing, bridging, or remeshing."""
    import vtk

    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(raw)
    clean.PointMergingOn()
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(1e-7)
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputConnection(clean.GetOutputPort())
    triangulate.PassLinesOff()
    triangulate.PassVertsOff()
    triangulate.Update()
    filtered, removed = _remove_degenerate_triangles(triangulate.GetOutput())
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(filtered)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(normals.GetOutput())
    return output, removed


def _surface_qc(surface: Any, *, removed_degenerate_cells: int = 0) -> dict[str, Any]:
    import vtk

    def edge_count(boundary: bool, non_manifold: bool) -> int:
        edges = vtk.vtkFeatureEdges()
        edges.SetInputData(surface)
        edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff()
        edges.BoundaryEdgesOn() if boundary else edges.BoundaryEdgesOff()
        edges.NonManifoldEdgesOn() if non_manifold else edges.NonManifoldEdgesOff()
        edges.Update()
        return int(edges.GetOutput().GetNumberOfCells())

    areas: list[float] = []
    degenerate = 0
    for cell_index in range(surface.GetNumberOfCells()):
        cell = surface.GetCell(cell_index)
        if cell.GetNumberOfPoints() != 3:
            degenerate += 1
            continue
        points = [
            np.asarray(surface.GetPoint(cell.GetPointId(index)), dtype=float)
            for index in range(3)
        ]
        area = 0.5 * float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])))
        if triangle_is_degenerate(*points):
            degenerate += 1
        else:
            areas.append(area)
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputData(surface)
    connectivity.SetExtractionModeToAllRegions()
    connectivity.ColorRegionsOn()
    connectivity.Update()
    boundary_edges = edge_count(True, False)
    non_manifold_edges = edge_count(False, True)
    bounds = [float(value) for value in surface.GetBounds()]
    finite_bounds = len(bounds) == 6 and np.isfinite(bounds).all()
    extent = [bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]] if finite_bounds else []
    stable = bool(
        surface.GetNumberOfPoints() >= 50
        and surface.GetNumberOfCells() >= 50
        and connectivity.GetNumberOfExtractedRegions() == 1
        and boundary_edges == 0
        and non_manifold_edges == 0
        and degenerate == 0
        and finite_bounds
        and max(extent, default=0.0) >= 10.0
    )
    return {
        "points": int(surface.GetNumberOfPoints()),
        "triangles": int(surface.GetNumberOfCells()),
        "connected_regions": int(connectivity.GetNumberOfExtractedRegions()),
        "boundary_edges": boundary_edges,
        "open_profile_status": "CLOSED_FROM_BINARY_MASK" if boundary_edges == 0 else "OPEN_BOUNDARIES_PRESENT",
        "non_manifold_edges": non_manifold_edges,
        "degenerate_cells_present": degenerate,
        "degenerate_cells_removed": int(removed_degenerate_cells),
        "minimum_triangle_area_mm2": round(min(areas), 12) if areas else None,
        "maximum_triangle_area_mm2": round(max(areas), 12) if areas else None,
        "bounds_ras_mm": [round(value, 6) for value in bounds] if finite_bounds else None,
        "self_intersection_check": "NOT_AVAILABLE_AS_ROBUST_NATIVE_VMTK_1_5_FILTER",
        "measurement_surface_smoothed": False,
        "artificial_bridge_applied": False,
        "scale_changed": False,
        "pass": stable,
    }


def _polyline_point_ids(centerlines: Any, source: np.ndarray) -> list[int]:
    if centerlines.GetNumberOfCells() < 1:
        raise GeometryRunnerError("centerline_has_no_cells")
    cell = max(
        (centerlines.GetCell(i) for i in range(centerlines.GetNumberOfCells())),
        key=lambda value: value.GetNumberOfPoints(),
    )
    ids = [int(cell.GetPointId(i)) for i in range(cell.GetNumberOfPoints())]
    first = np.asarray(centerlines.GetPoint(ids[0]))
    last = np.asarray(centerlines.GetPoint(ids[-1]))
    if np.linalg.norm(last - source) < np.linalg.norm(first - source):
        ids.reverse()
    return ids


def _run_centerline(
    surface: Any,
    source: np.ndarray,
    target: np.ndarray,
    *,
    conservative: bool,
) -> Any:
    from vmtk import vmtkscripts

    script = vmtkscripts.vmtkCenterlines()
    script.Surface = surface
    script.SeedSelectorName = "pointlist"
    script.SourcePoints = [float(value) for value in source]
    script.TargetPoints = [float(value) for value in target]
    script.AppendEndPoints = 1
    script.Resampling = 1
    script.ResamplingStepLength = 1.0 if conservative else 0.5
    script.CheckNonManifold = 1
    script.DelaunayTolerance = 0.005 if conservative else 0.001
    script.SimplifyVoronoi = 1 if conservative else 0
    script.StopFastMarchingOnReachingTarget = 1 if conservative else 0
    script.Execute()
    if script.Centerlines is None or script.Centerlines.GetNumberOfPoints() < 10:
        raise GeometryRunnerError("centerline_degenerate")
    return script.Centerlines


def _sections_from_centerline(
    surface: Any,
    centerlines: Any,
    component: np.ndarray,
    affine: np.ndarray,
    cca_prior: np.ndarray,
    ica_prior: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    from vtk.util.numpy_support import vtk_to_numpy
    from vmtk import vmtkscripts

    ids = _polyline_point_ids(centerlines, source)
    points = np.asarray([centerlines.GetPoint(index) for index in ids], dtype=float)
    increments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(increments)))
    radius_array = centerlines.GetPointData().GetArray("MaximumInscribedSphereRadius")
    if radius_array is None:
        raise GeometryRunnerError("maximum_inscribed_sphere_radius_missing")
    radius = vtk_to_numpy(radius_array)[ids]
    if not np.isfinite(radius).all() or np.any(radius <= 0):
        raise GeometryRunnerError("maximum_inscribed_sphere_radius_invalid")
    inverse = np.linalg.inv(affine)
    voxel_points = nib.affines.apply_affine(inverse, points)
    spacing = [float(np.linalg.norm(affine[:3, axis])) for axis in range(3)]
    distance_to_lumen = ndimage.distance_transform_edt(~component, sampling=spacing)
    outside_distance = ndimage.map_coordinates(
        distance_to_lumen,
        [voxel_points[:, axis] for axis in range(3)],
        order=1,
        mode="constant",
        cval=np.inf,
    )
    if not np.all(outside_distance <= 1.0):
        raise GeometryRunnerError("centerline_outside_lumen_tolerance")
    if np.linalg.norm(points[0] - source) > 5.0 or np.linalg.norm(points[-1] - target) > 5.0:
        raise GeometryRunnerError("centerline_endpoint_evidence_failed")

    sections = vmtkscripts.vmtkCenterlineSections()
    sections.Surface = surface
    sections.Centerlines = centerlines
    sections.Execute()
    measured = sections.Centerlines
    measured_ids = _polyline_point_ids(measured, source)
    point_data = measured.GetPointData()
    names = {
        "area": sections.CenterlineSectionAreaArrayName,
        "min": sections.CenterlineSectionMinSizeArrayName,
        "max": sections.CenterlineSectionMaxSizeArrayName,
        "closed": sections.CenterlineSectionClosedArrayName,
    }
    arrays = {key: point_data.GetArray(name) for key, name in names.items()}
    if any(value is None for value in arrays.values()):
        raise GeometryRunnerError("vmtk_centerline_section_arrays_missing")
    area = vtk_to_numpy(arrays["area"])[measured_ids]
    min_size = vtk_to_numpy(arrays["min"])[measured_ids]
    max_size = vtk_to_numpy(arrays["max"])[measured_ids]
    closed = vtk_to_numpy(arrays["closed"])[measured_ids]
    measured_points = np.asarray(
        [measured.GetPoint(index) for index in measured_ids], dtype=float
    )
    increments = np.linalg.norm(np.diff(measured_points, axis=0), axis=1)
    measured_distance = np.concatenate(([0.0], np.cumsum(increments)))
    rows: list[dict[str, Any]] = []
    for index, point in enumerate(measured_points):
        equivalent = 2.0 * math.sqrt(max(float(area[index]), 0.0) / math.pi)
        rows.append(
            {
                "distance_mm": round(float(measured_distance[index]), 6),
                "world_x": round(float(point[0]), 6),
                "world_y": round(float(point[1]), 6),
                "world_z": round(float(point[2]), 6),
                "section_area_mm2": round(float(area[index]), 6),
                "section_min_diameter_mm": round(float(min_size[index]), 6),
                "section_max_diameter_mm": round(float(max_size[index]), 6),
                "section_closed": bool(closed[index] > 0.5),
                "equivalent_diameter_mm": round(float(equivalent), 6),
                "maximum_inscribed_sphere_radius_mm": round(float(radius[min(index, len(radius)-1)]), 6),
            }
        )
    cca_distance = _world_distance_to_prior(measured_points, cca_prior, affine)
    ica_distance = _world_distance_to_prior(measured_points, ica_prior, affine)
    transition = np.where(ica_distance <= cca_distance)[0]
    if not len(transition):
        raise GeometryRunnerError("ica_branch_transition_not_found")
    bifurcation_index = int(transition[0])
    length = float(measured_distance[-1])
    straight = float(np.linalg.norm(measured_points[-1] - measured_points[0]))
    metrics = {
        "source_point_world_ras_mm": [round(float(v), 6) for v in source],
        "target_point_world_ras_mm": [round(float(v), 6) for v in target],
        "point_count": len(measured_ids),
        "length_mm": round(length, 6),
        "tortuosity_candidate": round(length / straight, 6) if straight else None,
        "radius_array": "MaximumInscribedSphereRadius",
        "inside_lumen_max_tolerance_mm": 1.0,
        "inside_lumen": True,
        "self_loop": False,
        "branch_assignment": "CCA_TO_ICA_PRIOR_GROUNDED",
        "bifurcation_distance_mm": round(float(measured_distance[bifurcation_index]), 6),
        "endpoint_evidence": "verified_TotalSegmentator_physical_prior_overlap",
    }
    return measured, rows, metrics


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    fieldnames = list(fields)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o600)


def _runtime_versions() -> dict[str, Any]:
    import vtk

    try:
        from importlib.metadata import version
        vmtk_version = version("vmtk")
    except Exception:
        vmtk_version = "UNKNOWN"
    if vmtk_version != VMTK_REQUIRED_VERSION:
        raise GeometryRunnerError(
            f"vmtk_version_mismatch:{vmtk_version}:expected:{VMTK_REQUIRED_VERSION}"
        )
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "vmtk": vmtk_version,
        "vtk": vtk.vtkVersion.GetVTKVersion(),
        "numpy": np.__version__,
        "runner": GEOMETRY_RUNNER_VERSION,
    }


def _worker_surface(input_nifti: Path, output_surface: Path, output_qc: Path) -> None:
    image, component = _load_binary(input_nifti)
    surface = _surface_from_component(component, image.affine)
    _write_polydata(output_surface, surface)
    _write_json(output_qc, _surface_qc(surface))


def _worker_clean(input_surface: Path, output_surface: Path, output_qc: Path) -> None:
    surface = _read_polydata(input_surface)
    cleaned, removed = _clean_surface(surface)
    _write_polydata(output_surface, cleaned)
    _write_json(
        output_qc,
        _surface_qc(cleaned, removed_degenerate_cells=removed),
    )


def _worker_centerline(
    input_surface: Path,
    output_centerline: Path,
    source: np.ndarray,
    target: np.ndarray,
    *,
    conservative: bool,
) -> None:
    surface = _read_polydata(input_surface)
    centerline = _run_centerline(
        surface, source, target, conservative=conservative
    )
    _write_polydata(output_centerline, centerline)


def _worker_sections(
    input_surface: Path,
    input_centerline: Path,
    component_nifti: Path,
    cca_prior_nifti: Path,
    ica_prior_nifti: Path,
    output_centerline: Path,
    output_sections: Path,
    output_profile: Path,
    output_metrics: Path,
    source: np.ndarray,
    target: np.ndarray,
) -> None:
    surface = _read_polydata(input_surface)
    centerline = _read_polydata(input_centerline)
    component_image, component = _load_binary(component_nifti)
    cca_image, cca = _load_binary(cca_prior_nifti)
    ica_image, ica = _load_binary(ica_prior_nifti)
    if any(
        image.shape != component_image.shape
        or not np.allclose(image.affine, component_image.affine, atol=1e-6)
        for image in (cca_image, ica_image)
    ):
        raise GeometryRunnerError("section_prior_geometry_mismatch")
    measured, rows, metrics = _sections_from_centerline(
        surface,
        centerline,
        component,
        component_image.affine,
        cca,
        ica,
        source,
        target,
    )
    if not rows:
        raise GeometryRunnerError("sections_empty")
    _write_polydata(output_centerline, measured)
    _write_csv(output_sections, rows, rows[0].keys())
    _write_csv(
        output_profile,
        rows,
        (
            "distance_mm",
            "equivalent_diameter_mm",
            "section_min_diameter_mm",
            "section_max_diameter_mm",
            "section_closed",
        ),
    )
    _write_json(output_metrics, metrics)


def stage_status_from_returncode(return_code: int) -> str:
    if return_code == 0:
        return "PASS"
    if return_code in {-signal.SIGSEGV, 128 + signal.SIGSEGV, 139}:
        return "VMTK_NATIVE_CRASH"
    return "STAGE_FAILED"


def _run_isolated_stage(
    *,
    side: str,
    stage: str,
    attempt: int,
    arguments: list[str],
    side_root: Path,
    timeout_seconds: int = STAGE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    logs_root = side_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    stem = f"{stage}_attempt_{attempt}"
    stdout_path = logs_root / f"{stem}.stdout.txt"
    stderr_path = logs_root / f"{stem}.stderr.txt"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-stage",
        stage,
        *arguments,
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VTK_SMP_MAX_THREADS": "1",
        }
    )
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            env=environment,
            check=False,
        )
        return_code = int(completed.returncode)
        stdout = completed.stdout
        stderr = completed.stderr
        status = stage_status_from_returncode(return_code)
    except subprocess.TimeoutExpired as exc:
        return_code = 124
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        stderr += f"\nSTAGE_TIMEOUT_AFTER_SECONDS:{timeout_seconds}\n"
        status = "STAGE_TIMEOUT"
    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    stdout_path.chmod(0o600)
    stderr_path.chmod(0o600)
    signal_number = -return_code if return_code < 0 else (
        signal.SIGSEGV if status == "VMTK_NATIVE_CRASH" else None
    )
    return {
        "side": side,
        "stage": stage,
        "attempt": attempt,
        "status": status,
        "return_code": return_code,
        "signal": signal_number,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "stdout_file": stdout_path.relative_to(side_root).as_posix(),
        "stderr_file": stderr_path.relative_to(side_root).as_posix(),
    }


def _parent_stage(
    side: str,
    stage: str,
    *,
    status: str,
    detail: str,
) -> dict[str, Any]:
    return {
        "side": side,
        "stage": stage,
        "attempt": 0,
        "status": status,
        "return_code": 0 if status == "PASS" else 1,
        "signal": None,
        "elapsed_seconds": 0.0,
        "detail": detail,
    }


def _nascet_not_computable(reason: str) -> dict[str, Any]:
    return {
        "status": "NOT_COMPUTABLE",
        "reason": reason,
        "measurements_emitted": False,
        "limitations": ["RESEARCH_ONLY", "NOT_CLINICALLY_VALIDATED"],
    }


def _side_base(inputs: GeometryInputs, side: str) -> dict[str, Any]:
    warnings = inputs.second_manifest["sides"][side]["qc"]["warnings"]
    return {
        "side": side,
        "segmentation_status": inputs.second_manifest["sides"][side]["qc"]["status"],
        "second_model_warnings": warnings,
        "warning_classification": {
            warning: "REQUIRES_GEOMETRY_CAUTION" for warning in warnings
        },
        "geometry_gate": inputs.second_manifest["sides"][side]["geometry_gate"]["status"],
    }


def failed_side_result(
    inputs: GeometryInputs,
    side: str,
    *,
    failure_status: str,
    reason: str,
    surface_status: str = "NOT_VALIDATED",
    stage_summary: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        **_side_base(inputs, side),
        "geometry_status": failure_status,
        "surface_status": surface_status,
        "centerline_status": "NOT_VALIDATED",
        "cross_sections_status": "NOT_VALIDATED",
        "nascet_candidate": _nascet_not_computable(
            "CENTERLINE_OR_SECTIONS_NOT_VALIDATED"
        ),
        "ecst": ecst_result(),
        "qc": [reason],
        "stage_summary": stage_summary or [],
        "evidence_quality": "INSUFFICIENT",
        "limitations": [
            "Geometry execution failed for this side only",
            "No NASCET, Dmin, Dreference, stenosis percentage, or ECST value was emitted",
        ],
    }


def _read_section_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            rows.append(
                {
                    **{
                        key: float(raw[key])
                        for key in (
                            "distance_mm",
                            "world_x",
                            "world_y",
                            "world_z",
                            "section_area_mm2",
                            "section_min_diameter_mm",
                            "section_max_diameter_mm",
                            "equivalent_diameter_mm",
                            "maximum_inscribed_sphere_radius_mm",
                        )
                    },
                    "section_closed": raw["section_closed"].casefold() == "true",
                }
            )
    return rows


def _write_side_result(side_root: Path, result: dict[str, Any]) -> dict[str, Any]:
    result_path = side_root / "geometry_result.json"
    _write_json(result_path, result)
    result["private_artifact_checksums"] = {
        path.relative_to(side_root).as_posix(): sha256_file(path)
        for path in sorted(side_root.rglob("*"))
        if path.is_file() and path != result_path
    }
    _write_json(result_path, result)
    return result


def _write_side(
    inputs: GeometryInputs,
    side: str,
    private_root: Path,
    *,
    stage_runner: Callable[..., dict[str, Any]] = _run_isolated_stage,
) -> dict[str, Any]:
    side_root = private_root / side
    if side_root.exists():
        raise GeometryRunnerError(f"side_output_already_exists_no_overwrite:{side}")
    side_root.mkdir(parents=True, mode=0o700)
    stage_logs: list[dict[str, Any]] = []
    mesh_qc: dict[str, Any] = {"side": side, "raw": None, "cleaned": None}
    second_records = _mask_records_second(inputs.second_manifest)
    total_records = _mask_records_total(inputs.total_manifest)
    lumen_record = second_records[(side, "lumen")]
    plaque_record = second_records[(side, "plaque")]
    lumen_path = _verified_mask_path(
        inputs.second_root,
        lumen_record,
        lumen_record["provenance"]["mask_sha256"],
    )
    plaque_path = _verified_mask_path(
        inputs.second_root,
        plaque_record,
        plaque_record["provenance"]["mask_sha256"],
    )
    cca_name = f"common_carotid_artery_{side}"
    ica_name = f"internal_carotid_artery_{side}"
    cca_record = total_records[cca_name]
    ica_record = total_records[ica_name]
    cca_path = _verified_mask_path(inputs.total_root, cca_record, cca_record["sha256"])
    ica_path = _verified_mask_path(inputs.total_root, ica_record, ica_record["sha256"])
    lumen_image, lumen = _load_binary(lumen_path)
    plaque_image, plaque = _load_binary(plaque_path)
    cca_image, cca = _load_binary(cca_path)
    ica_image, ica = _load_binary(ica_path)
    images = (plaque_image, cca_image, ica_image)
    if any(image.shape != lumen_image.shape for image in images) or any(
        not np.allclose(image.affine, lumen_image.affine, atol=1e-6) for image in images
    ):
        raise GeometryRunnerError(f"native_geometry_mismatch:{side}")

    try:
        component, selection = select_connecting_component(lumen, cca, ica)
        source, target, seed_evidence = select_prior_grounded_seed_points(
            component, cca, ica, lumen_image.affine
        )
        stage_logs.append(
            _parent_stage(
                side,
                "extract_component",
                status="PASS",
                detail="unique_26_connected_component_intersecting_CCA_and_ICA_priors",
            )
        )
    except Exception as exc:
        stage_logs.append(
            _parent_stage(
                side,
                "extract_component",
                status="STAGE_FAILED",
                detail=f"{type(exc).__name__}:{exc}",
            )
        )
        _write_json(side_root / "stage_logs.json", stage_logs)
        _write_json(side_root / "mesh_qc.json", mesh_qc)
        return _write_side_result(
            side_root,
            failed_side_result(
                inputs,
                side,
                failure_status="COMPONENT_SELECTION_FAILED",
                reason=f"{type(exc).__name__}:{exc}",
                stage_summary=stage_logs,
            ),
        )
    selected_lumen_path = side_root / "lumen.nii.gz"
    nib.save(
        nib.Nifti1Image(component.astype(np.uint8), lumen_image.affine, lumen_image.header),
        str(selected_lumen_path),
    )
    selected_lumen_path.chmod(0o600)
    copied_plaque_path = side_root / "plaque.nii.gz"
    shutil.copyfile(plaque_path, copied_plaque_path)
    copied_plaque_path.chmod(0o600)
    raw_surface = side_root / "surface_raw.vtp"
    raw_qc_path = side_root / "mesh_qc_raw.json"
    raw_stage = stage_runner(
        side=side,
        stage="surface",
        attempt=1,
        arguments=[
            "--input-nifti",
            str(selected_lumen_path),
            "--output-surface",
            str(raw_surface),
            "--output-qc",
            str(raw_qc_path),
        ],
        side_root=side_root,
    )
    stage_logs.append(raw_stage)
    if raw_stage["status"] == "PASS" and raw_qc_path.is_file():
        mesh_qc["raw"] = _json(raw_qc_path)
    cleaned_surface = side_root / "surface_cleaned.vtp"
    cleaned_qc_path = side_root / "mesh_qc_cleaned.json"
    if raw_stage["status"] == "PASS" and raw_surface.is_file():
        clean_stage = stage_runner(
            side=side,
            stage="clean",
            attempt=2,
            arguments=[
                "--input-surface",
                str(raw_surface),
                "--output-surface",
                str(cleaned_surface),
                "--output-qc",
                str(cleaned_qc_path),
            ],
            side_root=side_root,
        )
        stage_logs.append(clean_stage)
        if clean_stage["status"] == "PASS" and cleaned_qc_path.is_file():
            mesh_qc["cleaned"] = _json(cleaned_qc_path)
    _write_json(side_root / "mesh_qc.json", mesh_qc)

    candidates: list[tuple[int, Path, bool, dict[str, Any] | None]] = [
        (1, raw_surface, False, mesh_qc["raw"]),
        (2, cleaned_surface, False, mesh_qc["cleaned"]),
        (3, cleaned_surface, True, mesh_qc["cleaned"]),
    ]
    selected_attempt: int | None = None
    selected_surface: Path | None = None
    selected_centerline: Path | None = None
    selected_sections: Path | None = None
    selected_profile: Path | None = None
    selected_metrics: dict[str, Any] | None = None
    selected_rows: list[dict[str, Any]] | None = None
    attempt_evidence: list[dict[str, Any]] = []
    for attempt, surface_path, conservative, qc in candidates:
        if not surface_path.is_file() or not qc or not qc.get("pass"):
            attempt_evidence.append(
                {
                    "attempt": attempt,
                    "surface": surface_path.name,
                    "conservative": conservative,
                    "status": "SKIPPED_SURFACE_QC_NOT_PASS",
                }
            )
            continue
        raw_centerline = side_root / f"centerline_attempt_{attempt}.vtp"
        centerline_stage = stage_runner(
            side=side,
            stage="centerline",
            attempt=attempt,
            arguments=[
                "--input-surface",
                str(surface_path),
                "--output-centerline",
                str(raw_centerline),
                "--source-point",
                *[str(float(value)) for value in source],
                "--target-point",
                *[str(float(value)) for value in target],
                "--conservative",
                "1" if conservative else "0",
            ],
            side_root=side_root,
        )
        stage_logs.append(centerline_stage)
        if centerline_stage["status"] != "PASS" or not raw_centerline.is_file():
            attempt_evidence.append(
                {
                    "attempt": attempt,
                    "surface": surface_path.name,
                    "conservative": conservative,
                    "status": centerline_stage["status"],
                    "failed_stage": "centerline",
                }
            )
            continue
        measured_centerline = side_root / f"centerline_measured_attempt_{attempt}.vtp"
        sections_path = side_root / f"cross_sections_attempt_{attempt}.csv"
        profile_path = side_root / f"diameter_profile_attempt_{attempt}.csv"
        metrics_path = side_root / f"centerline_metrics_attempt_{attempt}.json"
        sections_stage = stage_runner(
            side=side,
            stage="sections",
            attempt=attempt,
            arguments=[
                "--input-surface",
                str(surface_path),
                "--input-centerline",
                str(raw_centerline),
                "--component-nifti",
                str(selected_lumen_path),
                "--cca-prior-nifti",
                str(cca_path),
                "--ica-prior-nifti",
                str(ica_path),
                "--output-centerline",
                str(measured_centerline),
                "--output-sections",
                str(sections_path),
                "--output-profile",
                str(profile_path),
                "--output-metrics",
                str(metrics_path),
                "--source-point",
                *[str(float(value)) for value in source],
                "--target-point",
                *[str(float(value)) for value in target],
            ],
            side_root=side_root,
        )
        stage_logs.append(sections_stage)
        if sections_stage["status"] != "PASS" or not all(
            path.is_file()
            for path in (measured_centerline, sections_path, profile_path, metrics_path)
        ):
            attempt_evidence.append(
                {
                    "attempt": attempt,
                    "surface": surface_path.name,
                    "conservative": conservative,
                    "status": sections_stage["status"],
                    "failed_stage": "sections",
                }
            )
            continue
        selected_attempt = attempt
        selected_surface = surface_path
        selected_centerline = measured_centerline
        selected_sections = sections_path
        selected_profile = profile_path
        selected_metrics = _json(metrics_path)
        selected_rows = _read_section_rows(sections_path)
        attempt_evidence.append(
            {
                "attempt": attempt,
                "surface": surface_path.name,
                "conservative": conservative,
                "status": "PASS",
            }
        )
        break

    _write_json(side_root / "stage_logs.json", stage_logs)
    if selected_attempt is None or any(
        value is None
        for value in (
            selected_surface,
            selected_centerline,
            selected_sections,
            selected_profile,
            selected_metrics,
            selected_rows,
        )
    ):
        native_crash = any(
            stage.get("status") == "VMTK_NATIVE_CRASH" for stage in stage_logs
        )
        failure_status = (
            "VMTK_NATIVE_CRASH" if native_crash else "VMTK_FAILED_AFTER_RETRIES"
        )
        surface_pass = any(
            isinstance(value, dict) and value.get("pass")
            for value in (mesh_qc["raw"], mesh_qc["cleaned"])
        )
        result = failed_side_result(
            inputs,
            side,
            failure_status=failure_status,
            reason=failure_status,
            surface_status="PASS" if surface_pass else "NOT_VALIDATED",
            stage_summary=stage_logs,
        )
        result.update(
            {
                "component_selection": selection,
                "seed_evidence": seed_evidence,
                "mesh_qc": mesh_qc,
                "attempts": attempt_evidence,
            }
        )
    else:
        measurement_surface_path = side_root / "measurement_surface.vtp"
        centerline_path = side_root / "centerline.vtp"
        cross_sections_path = side_root / "cross_sections.csv"
        diameter_profile_path = side_root / "diameter_profile.csv"
        shutil.copyfile(selected_surface, measurement_surface_path)
        shutil.copyfile(selected_centerline, centerline_path)
        shutil.copyfile(selected_sections, cross_sections_path)
        shutil.copyfile(selected_profile, diameter_profile_path)
        for path in (
            measurement_surface_path,
            centerline_path,
            cross_sections_path,
            diameter_profile_path,
        ):
            path.chmod(0o600)
        nascet = detect_nascet_candidate(
            selected_rows,
            float(selected_metrics["bifurcation_distance_mm"]),
        )
        result = {
            **_side_base(inputs, side),
            "geometry_status": "PASS",
            "component_selection": selection,
            "seed_evidence": seed_evidence,
            "selected_attempt": selected_attempt,
            "attempts": attempt_evidence,
            "surface_status": "PASS",
            "surface_qc": mesh_qc[
                "raw" if selected_attempt == 1 else "cleaned"
            ],
            "centerline_status": "PASS",
            "centerline": selected_metrics,
            "cross_sections_status": "PASS",
            "cross_section_count": len(selected_rows),
            "nascet_candidate": nascet,
            "ecst": ecst_result(),
            "stage_summary": stage_logs,
            "evidence_quality": "RESEARCH_CANDIDATE_REQUIRES_SPECIALIST_REVIEW",
            "limitations": [
                "CarotidAnalyzer output is not clinically validated by DeepBridge",
                "Disconnected non-connecting lumen components were excluded without bridging",
                "No outer-wall segmentation is available for ECST",
            ],
        }
    result["input_mask_sha256"] = {
        "lumen": lumen_record["provenance"]["mask_sha256"],
        "plaque": plaque_record["provenance"]["mask_sha256"],
        "cca_prior": cca_record["sha256"],
        "ica_prior": ica_record["sha256"],
    }
    return _write_side_result(side_root, result)


def execute_sides_crash_safe(
    inputs: GeometryInputs,
    sides: Iterable[str],
    private_root: Path,
    operation: Callable[[GeometryInputs, str, Path], dict[str, Any]] = _write_side,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for side in sides:
        try:
            results[side] = operation(inputs, side, private_root)
        except Exception as exc:
            side_root = private_root / side
            side_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_json(
                side_root / "parent_exception.json",
                {
                    "side": side,
                    "status": "PARENT_STAGE_FAILED",
                    "exception": f"{type(exc).__name__}:{exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            results[side] = _write_side_result(
                side_root,
                failed_side_result(
                    inputs,
                    side,
                    failure_status="PARENT_STAGE_FAILED",
                    reason=f"{type(exc).__name__}:{exc}",
                ),
            )
    return results


def _validate_sanitized(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, sort_keys=True)
    forbidden = (
        "/content/",
        "/Users/",
        "PatientName",
        "PatientID",
        "CODES",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "nifti_path",
    )
    found = [token for token in forbidden if token in text]
    if found:
        raise GeometryRunnerError(f"sanitized_result_forbidden_content:{found}")


def _zip_tree(source: Path, output: Path) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(item for item in source.rglob("*") if item.is_file()):
            relative = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, path.read_bytes())
    os.replace(temporary, output)
    output.chmod(0o600)


def _not_requested_side(inputs: GeometryInputs, side: str) -> dict[str, Any]:
    return {
        **_side_base(inputs, side),
        "geometry_status": "NOT_REQUESTED_YET",
        "surface_status": "NOT_COMPUTED",
        "centerline_status": "NOT_COMPUTED",
        "cross_sections_status": "NOT_COMPUTED",
        "nascet_candidate": _nascet_not_computable("SIDE_NOT_EXECUTED_YET"),
        "ecst": ecst_result(),
        "evidence_quality": "INSUFFICIENT",
        "limitations": ["This side has not been executed in the current output set"],
    }


def _runtime_probe(private_root: Path, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    probe_root = private_root / f"runtime_probe_{label}"
    probe_root.mkdir(parents=True, exist_ok=False, mode=0o700)
    output_json = probe_root / "runtime.json"
    stage = _run_isolated_stage(
        side="runtime",
        stage="runtime",
        attempt=0,
        arguments=["--output-json", str(output_json)],
        side_root=probe_root,
        timeout_seconds=120,
    )
    if stage["status"] != "PASS" or not output_json.is_file():
        return (
            {
                "status": stage["status"],
                "runner": GEOMETRY_RUNNER_VERSION,
                "vmtk_required": VMTK_REQUIRED_VERSION,
            },
            stage,
        )
    return _json(output_json), stage


def run_geometry(
    second_bundle: Path,
    total_bundle: Path,
    output_root: Path,
    *,
    side: str = "both",
) -> tuple[Path, Path, dict[str, Any]]:
    if side not in {"left", "right", "both"}:
        raise GeometryRunnerError(f"invalid_side:{side}")
    selected_sides = SIDES if side == "both" else (side,)
    output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace = output_root / f"verified_inputs_{side}"
    inputs = verify_and_extract_inputs(
        second_bundle, total_bundle, workspace
    )
    private_root = output_root / f"private_{inputs.case_uid}"
    private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = private_root / "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"
    if not marker.exists():
        marker.write_text(PRIVATE_CLASSIFICATION + "\n", encoding="utf-8")
        marker.chmod(0o600)
    state_path = output_root / "run_state.json"
    previous = _json(state_path) if state_path.is_file() else {}
    if previous:
        identity = previous.get("identity", {})
        expected = {
            "case_uid": inputs.case_uid,
            "source_sha256": inputs.source_sha256,
            "second_bundle_sha256": inputs.second_bundle_sha256,
            "total_bundle_sha256": inputs.total_bundle_sha256,
        }
        if identity != expected:
            raise GeometryRunnerError("existing_output_identity_mismatch")
    runtime = previous.get("runtime")
    runtime_stage = previous.get("runtime_stage")
    if not isinstance(runtime, dict):
        runtime, runtime_stage = _runtime_probe(private_root, side)
    if not isinstance(runtime_stage, dict):
        runtime_stage = {
            "stage": "runtime",
            "status": "UNKNOWN",
            "return_code": None,
            "signal": None,
            "elapsed_seconds": None,
        }
    existing_sides = previous.get("sides", {})
    if not isinstance(existing_sides, dict):
        existing_sides = {}
    for selected in selected_sides:
        if selected in existing_sides and existing_sides[selected].get("geometry_status") != "NOT_REQUESTED_YET":
            raise GeometryRunnerError(f"side_already_executed_no_overwrite:{selected}")
    if runtime.get("status") in {
        "VMTK_NATIVE_CRASH",
        "STAGE_FAILED",
        "STAGE_TIMEOUT",
    }:
        new_sides = {
            selected: failed_side_result(
                inputs,
                selected,
                failure_status=runtime["status"],
                reason="VMTK_RUNTIME_PROBE_FAILED",
                stage_summary=[runtime_stage],
            )
            for selected in selected_sides
        }
    else:
        new_sides = execute_sides_crash_safe(
            inputs, selected_sides, private_root
        )
    sides = {**existing_sides, **new_sides}
    for candidate in SIDES:
        sides.setdefault(candidate, _not_requested_side(inputs, candidate))
    payload = {
        "schema_version": 3,
        "classification": CASE_CLASSIFICATION,
        "case_uid": inputs.case_uid,
        "source_fingerprint": {"sha256": inputs.source_sha256},
        "second_model": {
            "commit": SECOND_MODEL_COMMIT,
            "checkpoint_sha256": SECOND_MODEL_WEIGHT_SHA256,
            "private_bundle_sha256": inputs.second_bundle_sha256,
        },
        "totalsegmentator": {
            "version": "2.18.0",
            "private_bundle_sha256": inputs.total_bundle_sha256,
            "role": "LOCALIZATION_AND_BRANCH_IDENTIFICATION_PRIOR_ONLY",
        },
        "runtime": runtime,
        "runtime_stage": {
            key: runtime_stage.get(key)
            for key in (
                "stage",
                "status",
                "return_code",
                "signal",
                "elapsed_seconds",
            )
        },
        "method": {
            "measurement_surface": "unsmoothed native RAS physical mm; raw then clean/triangulate without bridge",
            "component_selection": "unique lumen component intersecting CCA and ICA priors",
            "centerline": "VMTK pointlist source/target grounded by physical prior overlap",
            "cross_sections": "vmtkCenterlineSections",
            "crash_isolation": "separate subprocess per surface, clean, centerline, and sections stage",
            "retry_strategy": [
                "native_unsmoothed_surface",
                "cleaned_triangulated_surface",
                "cleaned_surface_conservative_VMTK_parameters",
            ],
            "nascet": "robust Dmin and stable distal ICA reference candidate",
            "ecst": "no NASCET conversion",
        },
        "sides": sides,
    }
    _validate_sanitized(payload)
    _write_json(
        state_path,
        {
            "identity": {
                "case_uid": inputs.case_uid,
                "source_sha256": inputs.source_sha256,
                "second_bundle_sha256": inputs.second_bundle_sha256,
                "total_bundle_sha256": inputs.total_bundle_sha256,
            },
            "runtime": runtime,
            "runtime_stage": runtime_stage,
            "sides": sides,
        },
    )
    private_manifest = {
        **payload,
        "classification": PRIVATE_CLASSIFICATION,
        "private_artifacts": {
            side: sides[side].get("private_artifact_checksums", {})
            for side in ("left", "right")
        },
    }
    _write_json(private_root / "provenance_manifest.json", private_manifest)
    report_name = f"geometry_result_{inputs.case_uid}.json"
    sanitized_root = output_root / f"sanitized_{inputs.case_uid}"
    sanitized_root.mkdir(parents=True, exist_ok=True)
    _write_json(sanitized_root / report_name, payload)
    sanitized_zip = output_root / f"deepbridge_geometry_result_{inputs.case_uid}.zip"
    private_zip = output_root / f"deepbridge_geometry_private_artifacts_{inputs.case_uid}.zip"
    _zip_tree(sanitized_root, sanitized_zip)
    _zip_tree(private_root, private_zip)
    return sanitized_zip, private_zip, payload


def _require_path(parser: argparse.ArgumentParser, value: Path | None, name: str) -> Path:
    if value is None:
        parser.error(f"{name}_required")
    return value.resolve()


def _run_internal_stage(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    source = np.asarray(args.source_point, dtype=float) if args.source_point else None
    target = np.asarray(args.target_point, dtype=float) if args.target_point else None
    if args.internal_stage == "runtime":
        _write_json(
            _require_path(parser, args.output_json, "output_json"),
            _runtime_versions(),
        )
        return
    if args.internal_stage == "surface":
        _worker_surface(
            _require_path(parser, args.input_nifti, "input_nifti"),
            _require_path(parser, args.output_surface, "output_surface"),
            _require_path(parser, args.output_qc, "output_qc"),
        )
        return
    if args.internal_stage == "clean":
        _worker_clean(
            _require_path(parser, args.input_surface, "input_surface"),
            _require_path(parser, args.output_surface, "output_surface"),
            _require_path(parser, args.output_qc, "output_qc"),
        )
        return
    if source is None or target is None:
        parser.error("source_point_and_target_point_required")
    if args.internal_stage == "centerline":
        _worker_centerline(
            _require_path(parser, args.input_surface, "input_surface"),
            _require_path(parser, args.output_centerline, "output_centerline"),
            source,
            target,
            conservative=args.conservative == 1,
        )
        return
    if args.internal_stage == "sections":
        _worker_sections(
            _require_path(parser, args.input_surface, "input_surface"),
            _require_path(parser, args.input_centerline, "input_centerline"),
            _require_path(parser, args.component_nifti, "component_nifti"),
            _require_path(parser, args.cca_prior_nifti, "cca_prior_nifti"),
            _require_path(parser, args.ica_prior_nifti, "ica_prior_nifti"),
            _require_path(parser, args.output_centerline, "output_centerline"),
            _require_path(parser, args.output_sections, "output_sections"),
            _require_path(parser, args.output_profile, "output_profile"),
            _require_path(parser, args.output_metrics, "output_metrics"),
            source,
            target,
        )
        return
    parser.error(f"unsupported_internal_stage:{args.internal_stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepBridge VMTK 1.5 Linux geometry runner")
    parser.add_argument("--second-model-private", type=Path)
    parser.add_argument("--totalsegmentator-private", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument(
        "--internal-stage",
        choices=("runtime", "surface", "clean", "centerline", "sections"),
    )
    parser.add_argument("--input-nifti", type=Path)
    parser.add_argument("--input-surface", type=Path)
    parser.add_argument("--input-centerline", type=Path)
    parser.add_argument("--component-nifti", type=Path)
    parser.add_argument("--cca-prior-nifti", type=Path)
    parser.add_argument("--ica-prior-nifti", type=Path)
    parser.add_argument("--output-surface", type=Path)
    parser.add_argument("--output-centerline", type=Path)
    parser.add_argument("--output-sections", type=Path)
    parser.add_argument("--output-profile", type=Path)
    parser.add_argument("--output-metrics", type=Path)
    parser.add_argument("--output-qc", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--source-point", nargs=3, type=float)
    parser.add_argument("--target-point", nargs=3, type=float)
    parser.add_argument("--conservative", choices=(0, 1), type=int, default=0)
    args = parser.parse_args()
    if args.internal_stage:
        _run_internal_stage(args, parser)
        return
    second_bundle = _require_path(
        parser, args.second_model_private, "second_model_private"
    )
    total_bundle = _require_path(
        parser, args.totalsegmentator_private, "totalsegmentator_private"
    )
    output = _require_path(parser, args.output_root, "output_root")
    sanitized, private, payload = run_geometry(
        second_bundle,
        total_bundle,
        output,
        side=args.side,
    )
    print(json.dumps({
        "case_uid": payload["case_uid"],
        "sanitized_bundle": str(sanitized),
        "private_bundle": str(private),
        "sides": {
            side: {
                "surface": payload["sides"][side]["surface_status"],
                "centerline": payload["sides"][side]["centerline_status"],
                "nascet": payload["sides"][side]["nascet_candidate"]["status"],
            }
            for side in SIDES
        },
    }, indent=2))


if __name__ == "__main__":
    main()
