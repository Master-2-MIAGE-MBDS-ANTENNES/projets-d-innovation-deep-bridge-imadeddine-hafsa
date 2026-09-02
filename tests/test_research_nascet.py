from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from deepbridge.geometry.research_nascet import interpret_persisted_sections


ROOT = Path(__file__).resolve().parents[1]
_derived_candidates = sorted(
    ROOT.glob("artifacts_private/derived_geometry/case_*/*/derived_geometry_result.json")
)
DERIVED = (
    _derived_candidates[0].parent
    if _derived_candidates
    else ROOT / "artifacts_private/derived_geometry/no_authorized_case"
)
pytestmark = pytest.mark.skipif(
    not DERIVED.is_dir(),
    reason="authorized local derived geometry is intentionally absent from a public clone",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_native_sections_publish_research_estimates_without_mutation() -> None:
    source = json.loads((DERIVED / "derived_geometry_result.json").read_text())
    expected = {
        "left": (0.8, 0.0, 26.0, "EXCLUDED", "EXCLUDED", 3.77, 3.80),
        "right": (50.8, 31.7, 68.3, "INDETERMINATE", "EXCLUDED", 2.19, 4.44),
    }
    for side in ("left", "right"):
        profile = DERIVED / side / "orthogonal_sections.csv"
        before = _sha256(profile)
        side_source = source["sides"][side]
        result = interpret_persisted_sections(
            profile_path=profile,
            expected_sha256=side_source["cross_sections_sha256"],
            centerline_validation=side_source["centerline_validation"],
            sections_qc=side_source["cross_sections_qc"],
        )
        values = expected[side]
        assert result["stenosis_pct"] == values[0]
        assert result["lower_bound_pct"] == values[1]
        assert result["upper_bound_pct"] == values[2]
        assert result["threshold_50_status"] == values[3]
        assert result["threshold_70_status"] == values[4]
        assert result["d_min_mm"] == values[5]
        assert result["d_reference_mm"] == values[6]
        assert result["measurements_emitted"] is True
        assert result["profile_support"]["reference_length_mm"] >= 9.0
        assert abs(result["profile_support"]["reference_slope_mm_per_mm"]) <= 0.05
        assert "arbitrary_maximum_reference_not_used" in result["qc"]
        assert _sha256(profile) == before


def test_real_result_keeps_nonclinical_and_no_local_plaque_limitations() -> None:
    source = json.loads((DERIVED / "derived_geometry_result.json").read_text())
    for side in ("left", "right"):
        side_source = source["sides"][side]
        result = interpret_persisted_sections(
            profile_path=DERIVED / side / "orthogonal_sections.csv",
            expected_sha256=side_source["cross_sections_sha256"],
            centerline_validation=side_source["centerline_validation"],
            sections_qc=side_source["cross_sections_qc"],
        )
        assert "RESEARCH_ONLY" in result["limitations"]
        assert "NOT_CLINICALLY_VALIDATED" in result["limitations"]
        assert result["profile_support"]["plaque_support"] is False
        assert any("No local plaque-adjacent" in item for item in result["limitations"])
