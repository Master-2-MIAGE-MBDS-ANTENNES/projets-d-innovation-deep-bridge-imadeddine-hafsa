from __future__ import annotations

import math
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from deepbridge.geometry.cross_sections import (
    cross_section_measurement,
    equivalent_diameter_mm,
)
from deepbridge.geometry.mask_pairing import (
    GeometryDataError,
    analyze_mask_pair,
    geometry_gate,
    verify_declared_sha256,
    write_combined_mask_after_gate,
)
from deepbridge.geometry.reporting import validate_sanitized_geometry_report
from deepbridge.geometry.nascet import (
    nascet_category,
    nascet_percentage,
)
from deepbridge.geometry.stenosis import ecst_status, nascet_candidate
from deepbridge.manifest import sha256_file


SHAPE = (12, 12, 12)
AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])


def _write_mask(path: Path, mask: np.ndarray, affine: np.ndarray = AFFINE) -> Path:
    image = nib.Nifti1Image(mask.astype(np.uint8), affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))
    return path


def _fixture(
    tmp_path: Path,
    *,
    side: str = "left",
    relation: str = "disconnected",
) -> tuple[Path, Path, Path, str, str]:
    source = np.zeros(SHAPE, dtype=np.int16)
    source_path = _write_mask(tmp_path / "source.nii.gz", source)
    x_slice = slice(2, 4) if side == "left" else slice(8, 10)
    cca = np.zeros(SHAPE, dtype=np.uint8)
    ica = np.zeros(SHAPE, dtype=np.uint8)
    cca[x_slice, 4:6, 1:4] = 1
    starts = {
        "overlap": 3,
        "touching": 4,
        "small_gap": 6,
        "disconnected": 8,
    }
    start = starts[relation]
    ica[x_slice, 4:6, start : start + 3] = 1
    cca_name = f"common_carotid_artery_{side}"
    ica_name = f"internal_carotid_artery_{side}"
    cca_path = _write_mask(tmp_path / f"{cca_name}.nii.gz", cca)
    ica_path = _write_mask(tmp_path / f"{ica_name}.nii.gz", ica)
    return source_path, cca_path, ica_path, cca_name, ica_name


def _analyze(
    tmp_path: Path, *, side: str = "left", relation: str = "disconnected"
):
    source, cca, ica, cca_name, ica_name = _fixture(
        tmp_path, side=side, relation=relation
    )
    return analyze_mask_pair(
        source_path=source,
        cca_path=cca,
        ica_path=ica,
        cca_structure=cca_name,
        ica_structure=ica_name,
        side=side,
    )


def _passing_qc() -> dict:
    return {
        "mask_exists": True,
        "non_empty": True,
        "geometry_matches_source": True,
        "provenance_status": "VERIFIED",
        "technical_qc": "PASS",
        "geometry_eligible": True,
        "connected_components": 1,
    }


def test_private_mask_sha256_is_verified(tmp_path: Path) -> None:
    source, _, _, _, _ = _fixture(tmp_path)
    expected = sha256_file(source)
    assert verify_declared_sha256(source, expected) == expected
    with pytest.raises(GeometryDataError, match="mask_checksum_mismatch"):
        verify_declared_sha256(source, "0" * 64)


def test_affine_mismatch_is_rejected(tmp_path: Path) -> None:
    source, cca, ica, cca_name, ica_name = _fixture(tmp_path)
    mask = np.asanyarray(nib.load(str(ica)).dataobj)
    shifted = AFFINE.copy()
    shifted[0, 3] = 3.0
    _write_mask(ica, mask, shifted)
    with pytest.raises(GeometryDataError, match="geometry_mismatch"):
        analyze_mask_pair(
            source_path=source,
            cca_path=cca,
            ica_path=ica,
            cca_structure=cca_name,
            ica_structure=ica_name,
            side="left",
        )


def test_missing_mask_is_rejected(tmp_path: Path) -> None:
    source, cca, ica, cca_name, ica_name = _fixture(tmp_path)
    ica.unlink()
    with pytest.raises(GeometryDataError, match="mask_missing"):
        analyze_mask_pair(
            source_path=source,
            cca_path=cca,
            ica_path=ica,
            cca_structure=cca_name,
            ica_structure=ica_name,
            side="left",
        )


def test_overlap_is_detected_correctly(tmp_path: Path) -> None:
    result = _analyze(tmp_path, relation="overlap")
    assert result.connection_status == "CONNECTED_OVERLAP"
    assert result.overlap_voxels == 4
    assert result.overlap_mm3 == pytest.approx(8.0)
    assert result.union_components == 1


def test_touching_is_detected_correctly(tmp_path: Path) -> None:
    result = _analyze(tmp_path, relation="touching")
    assert result.connection_status == "CONNECTED_TOUCHING"
    assert result.overlap_voxels == 0
    assert result.neighboring_contact_voxels > 0
    assert result.min_gap_mm == pytest.approx(0.0)


def test_physical_gap_is_measured_in_mm(tmp_path: Path) -> None:
    result = _analyze(tmp_path, relation="small_gap")
    assert result.connection_status == "SMALL_GAP_REQUIRES_REVIEW"
    assert result.min_gap_mm == pytest.approx(4.0)


def test_left_and_right_structures_cannot_be_mixed(tmp_path: Path) -> None:
    source, cca, ica, _, _ = _fixture(tmp_path, side="left")
    with pytest.raises(GeometryDataError, match="left_right_pairing_mismatch"):
        analyze_mask_pair(
            source_path=source,
            cca_path=cca,
            ica_path=ica,
            cca_structure="common_carotid_artery_left",
            ica_structure="internal_carotid_artery_right",
            side="left",
        )


def test_disconnected_pair_is_never_automatically_bridged(tmp_path: Path) -> None:
    source, cca, ica, _, _ = _fixture(tmp_path, relation="disconnected")
    result = _analyze(tmp_path, relation="disconnected")
    gate = geometry_gate(result, _passing_qc(), _passing_qc())
    output = tmp_path / "combined_mask.nii.gz"
    assert result.connection_status == "DISCONNECTED"
    assert result.union_components == 2
    assert gate.status == "NEED_SECOND_MODEL"
    with pytest.raises(GeometryDataError, match="combined_mask_forbidden_gate"):
        write_combined_mask_after_gate(
            source_path=source,
            cca_path=cca,
            ica_path=ica,
            output_path=output,
            gate=gate,
        )
    assert not output.exists()


def test_union_is_written_only_after_green_geometry_gate(tmp_path: Path) -> None:
    source, cca, ica, _, _ = _fixture(tmp_path, relation="touching")
    result = _analyze(tmp_path, relation="touching")
    gate = geometry_gate(result, _passing_qc(), _passing_qc())
    output = tmp_path / "private" / "combined_mask.nii.gz"
    assert gate.status == "GO_GEOMETRY"
    write_combined_mask_after_gate(
        source_path=source,
        cca_path=cca,
        ica_path=ica,
        output_path=output,
        gate=gate,
    )
    assert output.is_file()
    assert int((np.asanyarray(nib.load(str(output)).dataobj) == 1).sum()) == 24


def test_cross_section_uses_physical_mm_units() -> None:
    measurement = cross_section_measurement(distance_mm=12.5, area_mm2=math.pi * 4)
    assert measurement.distance_mm == 12.5
    assert measurement.area_mm2 == pytest.approx(math.pi * 4, abs=1e-6)
    assert measurement.equivalent_diameter_mm == pytest.approx(4.0, abs=1e-6)


def test_equivalent_diameter_formula() -> None:
    assert equivalent_diameter_mm(math.pi * 9) == pytest.approx(6.0)


def test_nascet_candidate_formula() -> None:
    result = nascet_candidate(2.0, 4.0, distal_reference_reliable=True)
    assert result.status == "COMPUTED_EXPERIMENTAL"
    assert result.candidate_pct == pytest.approx(50.0)
    assert "NOT_CLINICALLY_VALIDATED" in result.classification


@pytest.mark.parametrize(
    ("d_min_mm", "d_reference_mm", "expected"),
    [(3.0, 4.0, 25.0), (2.0, 4.0, 50.0), (1.0, 4.0, 75.0)],
)
def test_authoritative_nascet_percentage(
    d_min_mm: float, d_reference_mm: float, expected: float
) -> None:
    assert nascet_percentage(d_min_mm, d_reference_mm) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value_pct", "expected"),
    [(0.0, "<50"), (49.999, "<50"), (50.0, "50-69"), (70.0, "70-99")],
)
def test_authoritative_nascet_category(value_pct: float, expected: str) -> None:
    assert nascet_category(value_pct) == expected


def test_authoritative_nascet_helpers_do_not_classify_occlusion() -> None:
    with pytest.raises(ValueError, match="non_occlusion_domain"):
        nascet_percentage(0.0, 4.0)
    with pytest.raises(ValueError, match="requires_occlusion_evidence"):
        nascet_category(100.0)


def test_nascet_rejects_nonpositive_reference() -> None:
    with pytest.raises(ValueError, match="must_be_positive"):
        nascet_candidate(1.0, 0.0, distal_reference_reliable=True)


def test_nascet_handles_dmin_above_reference_explicitly() -> None:
    result = nascet_candidate(5.0, 4.0, distal_reference_reliable=True)
    assert result.status == "NOT_COMPUTABLE_DMIN_EXCEEDS_REFERENCE"
    assert result.candidate_pct is None


def test_nascet_without_distal_reference_is_not_computable() -> None:
    result = nascet_candidate(None, None, distal_reference_reliable=False)
    assert result.status == "NOT_COMPUTABLE"
    assert result.candidate_pct is None


def test_ecst_is_not_falsely_computed() -> None:
    assert ecst_status() == "NOT_COMPUTABLE_WITH_CURRENT_MASKS"


def test_sanitized_geometry_report_rejects_private_identifiers_and_paths() -> None:
    validate_sanitized_geometry_report(
        {"case_uid": "case_test", "status": "NEED_SECOND_MODEL"}
    )
    with pytest.raises(ValueError, match="forbidden_fields"):
        validate_sanitized_geometry_report({"PatientID": "forbidden"})
    with pytest.raises(ValueError, match="absolute_path"):
        validate_sanitized_geometry_report({"path": "/Users/example/private.nii.gz"})


def test_derived_medical_artifacts_and_cuda_results_are_git_ignored() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "artifacts_private/geometry/case_test/left/combined_mask.nii.gz",
        "deepbridge_cuda_private_artifacts_case_test/masks/private.nii.gz",
        "deepbridge_cuda_result_case_test/case_result.json",
    ):
        completed = subprocess.run(
            ["git", "check-ignore", "-q", relative], cwd=root, check=False
        )
        assert completed.returncode == 0, relative
