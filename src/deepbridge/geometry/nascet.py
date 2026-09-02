from __future__ import annotations

import math


def nascet_percentage(d_min_mm: float, d_reference_mm: float) -> float:
    """Return the NASCET percentage in the non-occlusion measurement domain."""
    if not math.isfinite(d_reference_mm) or d_reference_mm <= 0:
        raise ValueError("d_reference_mm_must_be_finite_and_positive")
    if not math.isfinite(d_min_mm) or d_min_mm < 0:
        raise ValueError("d_min_mm_must_be_finite_and_nonnegative")
    if d_min_mm > d_reference_mm:
        raise ValueError("d_min_mm_must_not_exceed_reference")
    percentage = 100.0 * (1.0 - d_min_mm / d_reference_mm)
    if not math.isfinite(percentage) or percentage < 0 or percentage >= 100:
        raise ValueError("nascet_percentage_outside_non_occlusion_domain")
    return percentage


def nascet_category(value_pct: float) -> str:
    """Classify a validated non-occlusion NASCET percentage."""
    if not math.isfinite(value_pct) or value_pct < 0:
        raise ValueError("nascet_percentage_must_be_finite_and_nonnegative")
    if value_pct < 50.0:
        return "<50"
    if value_pct < 70.0:
        return "50-69"
    if value_pct < 100.0:
        return "70-99"
    raise ValueError("nascet_category_requires_occlusion_evidence")
