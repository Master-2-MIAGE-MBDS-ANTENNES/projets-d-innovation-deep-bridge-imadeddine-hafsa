from __future__ import annotations

import math

from .contracts import CrossSectionMeasurement


def equivalent_diameter_mm(area_mm2: float) -> float:
    if not math.isfinite(area_mm2) or area_mm2 < 0:
        raise ValueError("area_mm2_must_be_finite_and_nonnegative")
    return 2.0 * math.sqrt(area_mm2 / math.pi)


def cross_section_measurement(
    *,
    distance_mm: float,
    area_mm2: float,
    min_diameter_mm: float | None = None,
    max_diameter_mm: float | None = None,
    local_radius_mm: float | None = None,
    qc: str = "PASS",
) -> CrossSectionMeasurement:
    if not math.isfinite(distance_mm) or distance_mm < 0:
        raise ValueError("distance_mm_must_be_finite_and_nonnegative")
    return CrossSectionMeasurement(
        distance_mm=round(float(distance_mm), 6),
        area_mm2=round(float(area_mm2), 6),
        equivalent_diameter_mm=round(equivalent_diameter_mm(area_mm2), 6),
        min_diameter_mm=min_diameter_mm,
        max_diameter_mm=max_diameter_mm,
        local_radius_mm=local_radius_mm,
        qc=qc,
    )
