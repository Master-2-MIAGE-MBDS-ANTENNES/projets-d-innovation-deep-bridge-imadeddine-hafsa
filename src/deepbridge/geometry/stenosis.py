from __future__ import annotations

import math

from .contracts import NascetCandidate
from .nascet import nascet_percentage


RESEARCH_CLASSIFICATION = "RESEARCH_ONLY_EXPERIMENTAL_NOT_CLINICALLY_VALIDATED"
ECST_NOT_COMPUTABLE = "NOT_COMPUTABLE_WITH_CURRENT_MASKS"


def nascet_candidate(
    d_min_mm: float | None,
    d_reference_distal_ica_mm: float | None,
    *,
    distal_reference_reliable: bool,
) -> NascetCandidate:
    if d_reference_distal_ica_mm is None or not distal_reference_reliable:
        return NascetCandidate(
            status="NOT_COMPUTABLE",
            candidate_pct=None,
            d_min_mm=d_min_mm,
            d_reference_distal_ica_mm=d_reference_distal_ica_mm,
            confidence="NONE",
            reason="reliable_distal_ica_reference_unavailable",
        )
    if not math.isfinite(d_reference_distal_ica_mm) or d_reference_distal_ica_mm <= 0:
        raise ValueError("d_reference_distal_ica_mm_must_be_positive")
    if d_min_mm is None or not math.isfinite(d_min_mm) or d_min_mm < 0:
        raise ValueError("d_min_mm_must_be_finite_and_nonnegative")
    if d_min_mm > d_reference_distal_ica_mm:
        return NascetCandidate(
            status="NOT_COMPUTABLE_DMIN_EXCEEDS_REFERENCE",
            candidate_pct=None,
            d_min_mm=d_min_mm,
            d_reference_distal_ica_mm=d_reference_distal_ica_mm,
            confidence="NONE",
            reason="minimum_candidate_diameter_exceeds_distal_reference",
        )
    percentage = nascet_percentage(d_min_mm, d_reference_distal_ica_mm)
    return NascetCandidate(
        status="COMPUTED_EXPERIMENTAL",
        candidate_pct=round(percentage, 6),
        d_min_mm=d_min_mm,
        d_reference_distal_ica_mm=d_reference_distal_ica_mm,
        confidence="REQUIRES_EXPERT_REVIEW",
        reason="formula_applied_to_explicit_reliable_distal_ica_reference",
    )


def ecst_status() -> str:
    return ECST_NOT_COMPUTABLE
