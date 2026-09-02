from pathlib import Path

import nibabel as nib
import numpy as np

from deepbridge.segmentation.contracts import InferenceResult, MaskQCResult
from deepbridge.segmentation.qc import evaluate_mask


def _save(path: Path, data: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


def test_mask_contract_rejects_invalid_status() -> None:
    try:
        MaskQCResult(
            "case_x", "artery_left", "UNKNOWN", False, False, 0, 0, 0, 0,
            "", False, False, False, False, False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("invalid status accepted")


def test_qc_empty_mask_fails(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    _save(source, np.zeros((20, 20, 20), dtype=np.int16))
    _save(mask, np.zeros((20, 20, 20), dtype=np.uint8))
    result = evaluate_mask("case_x", "common_carotid_artery_left", source, mask)
    assert result.status == "FAIL"
    assert result.mask_exists
    assert not result.non_empty


def test_qc_connected_left_mask_passes(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    source_data = np.zeros((20, 20, 20), dtype=np.int16)
    mask_data = np.zeros_like(source_data, dtype=np.uint8)
    mask_data[3:7, 8:12, 4:16] = 1
    _save(source, source_data)
    _save(mask, mask_data)
    result = evaluate_mask("case_x", "common_carotid_artery_left", source, mask)
    assert result.status == "PASS"
    assert result.connected_components == 1
    assert result.largest_component_fraction == 1.0
    assert result.laterality_plausible


def test_qc_uses_26_connectivity(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    source_data = np.zeros((10, 10, 10), dtype=np.int16)
    mask_data = np.zeros_like(source_data, dtype=np.uint8)
    mask_data[2, 4, 4] = 1
    mask_data[3, 5, 5] = 1
    _save(source, source_data)
    _save(mask, mask_data)
    result = evaluate_mask("case_x", "common_carotid_artery_left", source, mask)
    assert result.connected_components == 1


def test_qc_rejects_non_binary_mask_without_coercion(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    _save(source, np.zeros((10, 10, 10), dtype=np.int16))
    invalid = np.zeros((10, 10, 10), dtype=np.float32)
    invalid[2:4, 4:6, 4:6] = 0.5
    _save(mask, invalid)
    result = evaluate_mask("case_x", "common_carotid_artery_left", source, mask)
    assert result.technical_qc == "FAIL"
    assert not result.data_is_binary
    assert "mask_not_binary" in result.critical_failures


def test_qc_detects_mask_checksum_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    source_data = np.zeros((10, 10, 10), dtype=np.int16)
    mask_data = np.zeros_like(source_data, dtype=np.uint8)
    mask_data[2:4, 4:6, 3:7] = 1
    _save(source, source_data)
    _save(mask, mask_data)
    structure = "common_carotid_artery_left"
    inference = InferenceResult(
        case_uid="case_x",
        task="total",
        requested_classes=[structure],
        device_requested="cpu",
        device_used="cpu",
        duration_seconds=1.0,
        return_code=0,
        output_dir="out",
        log_path="log",
        resolution_mode="native",
        native_report_path="report.json",
        source_nifti_sha256="a" * 64,
        totalsegmentator_version="2.18.0",
        command=["TotalSegmentator"],
        run_config={"task": "total"},
        started_at_utc="2026-01-01T00:00:00+00:00",
        completed_at_utc="2026-01-01T00:01:00+00:00",
        mask_sha256={structure: "b" * 64},
        provenance_status="VERIFIED",
    )
    result = evaluate_mask(
        "case_x",
        structure,
        source,
        mask,
        inference=inference,
        source_sha256="a" * 64,
    )
    assert result.provenance_status == "CHECKSUM_MISMATCH"
    assert "mask_checksum_mismatch" in result.critical_failures
    assert not result.geometry_eligible
