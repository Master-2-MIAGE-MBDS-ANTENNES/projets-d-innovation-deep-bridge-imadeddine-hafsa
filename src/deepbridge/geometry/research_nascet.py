from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .nascet import nascet_category, nascet_percentage


INTERPRETATION_VERSION = "uncertainty-aware-native-sections-1"


class ResearchNascetError(RuntimeError):
    """Persisted physical sections cannot support a research interpretation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value else math.nan


def _world(row: dict[str, str]) -> list[float]:
    return [round(_float(row, key), 3) for key in ("ras_x_mm", "ras_y_mm", "ras_z_mm")]


def _threshold(lower: float, upper: float, threshold: float) -> str:
    if lower >= threshold:
        return "SUPPORTED"
    if upper < threshold:
        return "EXCLUDED"
    return "INDETERMINATE"


def _diameter_bounds(
    area: np.ndarray,
    area_uncertainty: np.ndarray,
    indices: np.ndarray,
) -> tuple[float, float]:
    lower = 2.0 * np.sqrt(np.maximum(0.0, area[indices] - area_uncertainty[indices]) / math.pi)
    upper = 2.0 * np.sqrt((area[indices] + area_uncertainty[indices]) / math.pi)
    return float(np.median(lower)), float(np.median(upper))


def interpret_persisted_sections(
    *,
    profile_path: Path,
    expected_sha256: str,
    centerline_validation: dict[str, Any],
    sections_qc: dict[str, Any],
) -> dict[str, Any]:
    """Interpret immutable native sections without rerunning segmentation or VMTK.

    A distal reference is accepted only when a plaque-free window spans at least
    9 mm, its IQR is no larger than one physical voxel diagonal, and its fitted
    caliber change is no larger than one native in-plane pixel. The earliest
    qualifying downstream window is used, rather than the largest diameter.
    Uncertainty is propagated from the already persisted section-area boundary
    error; it is not a statistical confidence interval.
    """

    if not profile_path.is_file() or _sha256(profile_path) != expected_sha256:
        raise ResearchNascetError("section_profile_sha256_mismatch")
    with profile_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 10:
        raise ResearchNascetError("insufficient_persisted_sections")

    distance = np.asarray([_float(row, "arclength_mm") for row in rows])
    diameter = np.asarray(
        [
            _float(row, "equivalent_diameter_mm")
            if row.get("section_valid") == "True"
            else math.nan
            for row in rows
        ]
    )
    area = np.asarray([_float(row, "section_area_mm2") for row in rows])
    area_uncertainty = np.asarray(
        [_float(row, "area_uncertainty_upper_bound_mm2") for row in rows]
    )
    branch = np.asarray([row.get("branch_assignment", "") for row in rows])
    plaque = np.asarray([row.get("plaque_adjacent") == "True" for row in rows])
    valid = np.isfinite(diameter) & np.isfinite(area) & np.isfinite(area_uncertainty)
    if int(valid.sum()) < 10 or not np.all(np.diff(distance) >= 0):
        raise ResearchNascetError("invalid_persisted_section_profile")

    spacing = np.asarray(sections_qc.get("native_spacing_mm", []), dtype=float)
    voxel_diagonal = float(sections_qc.get("physical_voxel_diagonal_mm", math.nan))
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or not math.isfinite(voxel_diagonal):
        raise ResearchNascetError("native_resolution_metadata_missing")
    in_plane_resolution = float(max(spacing[0], spacing[1]))
    physical_tolerance = float(centerline_validation.get("physical_tolerance_mm", math.nan))
    bifurcation = float(centerline_validation.get("branch_transition_distance_mm", math.nan))
    if not all(math.isfinite(value) for value in (physical_tolerance, bifurcation)):
        raise ResearchNascetError("centerline_physical_metadata_missing")

    median_step = float(np.median(np.diff(distance)))
    persistence_mm = max(3.0 * physical_tolerance, 3.0)
    filter_size = max(3, int(round(persistence_mm / max(median_step, 1e-6))) | 1)
    interpolated = np.interp(distance, distance[valid], diameter[valid])
    smoothed = ndimage.median_filter(interpolated, size=filter_size, mode="nearest")
    endpoint_margin = max(5.0, 3.0 * physical_tolerance)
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
        references: list[dict[str, Any]] = []
        for start in distance[(distance >= distance[index] + endpoint_margin) & (branch == "ICA")]:
            selected = (
                (distance >= start)
                & (distance <= start + 10.0)
                & (branch == "ICA")
                & valid
            )
            selected_indices = np.flatnonzero(selected)
            if len(selected_indices) < 5:
                continue
            x = distance[selected]
            y = diameter[selected]
            support_length = float(x[-1] - x[0])
            if support_length < 9.0:
                continue
            slope = float(np.polyfit(x, y, 1)[0])
            iqr = float(np.percentile(y, 75) - np.percentile(y, 25))
            if (
                iqr <= voxel_diagonal
                and abs(slope) * support_length <= in_plane_resolution
                and not plaque[selected].any()
            ):
                references.append(
                    {
                        "indices": selected_indices,
                        "start_mm": float(x[0]),
                        "end_mm": float(x[-1]),
                        "support_length_mm": support_length,
                        "median_diameter_mm": float(np.median(y)),
                        "iqr_mm": iqr,
                        "slope_mm_per_mm": slope,
                    }
                )
        if not references:
            continue
        reference = min(references, key=lambda item: item["start_mm"])
        lesion = eligible[
            np.abs(distance[eligible] - distance[index]) <= persistence_mm / 2.0
        ]
        d_min = float(np.median(smoothed[lesion]))
        d_ref = float(reference["median_diameter_mm"])
        if d_min <= d_ref:
            candidates.append(
                {
                    "index": int(index),
                    "lesion_indices": lesion,
                    "reference": reference,
                    "d_min_mm": d_min,
                    "d_reference_mm": d_ref,
                    "reduction_mm": d_ref - d_min,
                    "plaque_support": bool(plaque[lesion].any()),
                }
            )

    if not candidates:
        return {
            "classification": "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
            "interpretation_version": INTERPRETATION_VERSION,
            "status": "NOT_COMPUTABLE",
            "measurements_emitted": False,
            "stenosis_detection_status": "INSUFFICIENT_MEASUREMENT_EVIDENCE",
            "reason": "NO_STABLE_NON_TAPERING_DISTAL_ICA_REFERENCE",
            "qc": ["global_minimum_not_used", "arbitrary_maximum_reference_not_used"],
            "limitations": ["RESEARCH_ONLY", "NOT_CLINICALLY_VALIDATED"],
        }

    strongest = max(candidates, key=lambda item: item["reduction_mm"])
    lesion = strongest["lesion_indices"]
    reference = strongest["reference"]
    reference_indices = reference["indices"]
    d_min = float(strongest["d_min_mm"])
    d_ref = float(strongest["d_reference_mm"])
    point = nascet_percentage(d_min, d_ref)
    d_min_lower, d_min_upper = _diameter_bounds(area, area_uncertainty, lesion)
    d_ref_lower, d_ref_upper = _diameter_bounds(area, area_uncertainty, reference_indices)
    lower = max(0.0, 100.0 * (1.0 - d_min_upper / d_ref_lower))
    upper = min(100.0, 100.0 * (1.0 - d_min_lower / d_ref_upper))
    threshold_50 = _threshold(lower, upper, 50.0)
    threshold_70 = _threshold(lower, upper, 70.0)
    if threshold_50 == "SUPPORTED":
        detection_status = "SIGNIFICANT_STENOSIS_SUPPORTED"
    elif threshold_50 == "EXCLUDED":
        detection_status = "NO_SIGNIFICANT_STENOSIS_SUPPORTED"
    else:
        detection_status = "CATEGORY_INDETERMINATE"
    index = int(strongest["index"])
    start_index = int(reference_indices[0])
    end_index = int(reference_indices[-1])
    limitations = [
        "RESEARCH_ONLY",
        "NOT_CLINICALLY_VALIDATED",
        "The interval is a deterministic physical-resolution bound, not a statistical confidence interval.",
    ]
    if not strongest["plaque_support"]:
        limitations.append("No local plaque-adjacent section supports the candidate minimum.")
    return {
        "classification": "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
        "interpretation_version": INTERPRETATION_VERSION,
        "status": "NASCET_RESEARCH_ESTIMATE",
        "method": "NASCET_DIAMETER_RATIO_FROM_VALIDATED_NATIVE_ORTHOGONAL_SECTIONS",
        "measurements_emitted": True,
        "stenosis_detection_status": detection_status,
        "stenosis_pct": round(point, 1),
        "lower_bound_pct": round(lower, 1),
        "upper_bound_pct": round(upper, 1),
        "category": nascet_category(point),
        "category_status": detection_status,
        "threshold_50_status": threshold_50,
        "threshold_70_status": threshold_70,
        "d_min_mm": round(d_min, 2),
        "d_min_lower_mm": round(d_min_lower, 2),
        "d_min_upper_mm": round(d_min_upper, 2),
        "d_reference_mm": round(d_ref, 2),
        "d_reference_lower_mm": round(d_ref_lower, 2),
        "d_reference_upper_mm": round(d_ref_upper, 2),
        "lesion_location_world_mm": _world(rows[index]),
        "reference_segment_world_mm": {
            "start": _world(rows[start_index]),
            "end": _world(rows[end_index]),
        },
        "profile_support": {
            "reference_length_mm": round(float(reference["support_length_mm"]), 2),
            "reference_iqr_mm": round(float(reference["iqr_mm"]), 2),
            "reference_slope_mm_per_mm": round(float(reference["slope_mm_per_mm"]), 4),
            "persistent_lesion_support_mm": round(persistence_mm, 2),
            "plaque_support": bool(strongest["plaque_support"]),
        },
        "uncertainty_method": "PERSISTED_SECTION_AREA_BOUNDARY_ERROR_PROPAGATION",
        "qc": [
            "validated_native_orthogonal_sections",
            "persistent_candidate_minimum",
            "earliest_stable_non_tapering_distal_ica_reference",
            "arbitrary_maximum_reference_not_used",
            "formula_independently_recomputed",
        ],
        "limitations": limitations,
    }
