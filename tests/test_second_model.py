from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from deepbridge.segmentation.second_model.carotid_analyzer import (
    CarotidAnalyzerError,
    decode_prediction,
    preprocess_cta_crop,
)
from deepbridge.segmentation.second_model.contracts import (
    CAROTID_ANALYZER_PROVENANCE,
    WEIGHT_SHA256,
)
from deepbridge.segmentation.second_model.fusion import (
    FusionGuardError,
    authorize_transition_fusion,
)
from deepbridge.segmentation.second_model.localization import derive_carotid_roi
from deepbridge.segmentation.second_model.qc import (
    evaluate_carotid_specific_qc,
    second_model_geometry_gate,
)
from deepbridge.segmentation.second_model.reporting import (
    validate_sanitized_second_model_payload,
)


def _write(path: Path, data: np.ndarray, affine: np.ndarray) -> Path:
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return path


def test_carotid_analyzer_preprocessing_matches_upstream_window_contract() -> None:
    shape = CAROTID_ANALYZER_PROVENANCE.input_shape
    crop = np.full(shape, 415.0, dtype=np.float32)
    crop[0, 0, 0] = -1000.0
    crop[-1, -1, -1] = 1000.0
    normalized = preprocess_cta_crop(crop)
    assert normalized.dtype == np.float32
    assert normalized.min() == pytest.approx(0.0)
    assert normalized.max() == pytest.approx(1.0)
    assert normalized[1, 1, 1] == pytest.approx(0.5)


def test_preprocessing_rejects_wrong_shape_without_implicit_crop() -> None:
    with pytest.raises(CarotidAnalyzerError, match="invalid_crop_shape"):
        preprocess_cta_crop(np.zeros((120, 144, 247), dtype=np.float32))


def test_label_mapping_is_background_plaque_lumen() -> None:
    prediction = np.zeros(CAROTID_ANALYZER_PROVENANCE.input_shape, dtype=np.uint8)
    prediction[1, 1, 1] = 1
    prediction[2, 2, 2] = 2
    lumen, plaque = decode_prediction(prediction)
    assert plaque[1, 1, 1] == 1
    assert lumen[2, 2, 2] == 1
    assert not np.logical_and(lumen, plaque).any()


def test_model_provenance_is_pinned_and_no_morphological_bridge() -> None:
    provenance = CAROTID_ANALYZER_PROVENANCE
    assert provenance.commit == "4f7c7111c1f696bd257035a882badb90d0bb96ca"
    assert provenance.license == "BSD-3-Clause"
    assert provenance.weight_sha256 == WEIGHT_SHA256
    assert provenance.labels == {0: "background", 1: "plaque", 2: "lumen"}
    assert "raw_argmax_only" in provenance.executable_postprocessing
    assert "closing" in provenance.executable_postprocessing


def test_physical_crop_is_side_specific_and_checkpoint_sized(tmp_path: Path) -> None:
    shape = (64, 64, 100)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    source = _write(tmp_path / "source.nii.gz", np.zeros(shape, np.int16), affine)
    cca = np.zeros(shape, np.uint8)
    ica = np.zeros(shape, np.uint8)
    cca[18:21, 30:33, 35:42] = 1
    ica[18:21, 30:33, 47:54] = 1
    cca_path = _write(tmp_path / "cca.nii.gz", cca, affine)
    ica_path = _write(tmp_path / "ica.nii.gz", ica, affine)
    roi = derive_carotid_roi(
        case_uid="case_test",
        side="left",
        source_path=source,
        cca_prior_path=cca_path,
        ica_prior_path=ica_path,
    )
    assert roi.output_shape == (120, 144, 248)
    assert roi.nominal_fov_mm == (35.0, 45.0, 80.0)
    assert roi.output_spacing_mm == pytest.approx((35 / 120, 45 / 144, 80 / 248))
    assert roi.center_ras_mm == pytest.approx(
        tuple((np.asarray(roi.cca_endpoint_ras_mm) + roi.ica_endpoint_ras_mm) / 2)
    )
    assert roi.center_ras_mm[0] < 63.0
    assert roi.localization_only is True


def _qc_fixture(connected: bool = True):
    shape = (32, 32, 32)
    affine = np.eye(4)
    source = np.full(shape, 300.0, dtype=np.float32)
    cca = np.zeros(shape, dtype=bool)
    ica = np.zeros(shape, dtype=bool)
    cca[5:8, 14:17, 5:12] = True
    ica[5:8, 14:17, 20:27] = True
    lumen = np.zeros(shape, dtype=bool)
    lumen[5:8, 14:17, 5:27] = True
    if not connected:
        lumen[:, :, 14:18] = False
    plaque = np.zeros(shape, dtype=bool)
    plaque[4:5, 14:17, 15:18] = True
    return source, affine, lumen, plaque, cca, ica


def test_second_model_qc_passes_only_one_component_covering_cca_gap_ica() -> None:
    source, affine, lumen, plaque, cca, ica = _qc_fixture()
    result = evaluate_carotid_specific_qc(
        side="left",
        source_hu=source,
        source_affine=affine,
        lumen_mask=lumen,
        plaque_mask=plaque,
        cca_prior=cca,
        ica_prior=ica,
        cca_endpoint_ras_mm=(6.0, 15.0, 11.0),
        ica_endpoint_ras_mm=(6.0, 15.0, 20.0),
        contralateral_priors=np.zeros_like(lumen),
    )
    assert result.status == "CAROTID_SPECIFIC_PASS"
    assert result.one_component_connects_cca_to_ica is True
    assert result.cca_prior_coverage == pytest.approx(1.0)
    assert result.ica_prior_coverage == pytest.approx(1.0)
    assert result.gap_path_coverage == pytest.approx(1.0)
    assert second_model_geometry_gate(result).status == "GO_VMTK_LEFT"


def test_second_model_qc_rejects_disconnected_nonempty_lumen() -> None:
    source, affine, lumen, plaque, cca, ica = _qc_fixture(connected=False)
    result = evaluate_carotid_specific_qc(
        side="left",
        source_hu=source,
        source_affine=affine,
        lumen_mask=lumen,
        plaque_mask=plaque,
        cca_prior=cca,
        ica_prior=ica,
        cca_endpoint_ras_mm=(6.0, 15.0, 11.0),
        ica_endpoint_ras_mm=(6.0, 15.0, 20.0),
    )
    assert result.status == "CAROTID_SPECIFIC_FAIL"
    assert result.one_component_connects_cca_to_ica is False
    assert second_model_geometry_gate(result).status == "SECOND_MODEL_INSUFFICIENT_LEFT"


def test_fusion_guard_forbids_union_without_measured_transition() -> None:
    with pytest.raises(FusionGuardError, match="no_verified_lumen_connection"):
        authorize_transition_fusion(
            carotid_specific_qc_status="CAROTID_SPECIFIC_PASS",
            one_component_connects_cca_to_ica=False,
            transition_overlap_voxels=100,
            transition_distance_mm=0.0,
        )
    with pytest.raises(FusionGuardError, match="unverified_transition"):
        authorize_transition_fusion(
            carotid_specific_qc_status="CAROTID_SPECIFIC_PASS",
            one_component_connects_cca_to_ica=True,
            transition_overlap_voxels=0,
            transition_distance_mm=2.0,
        )


def test_sanitized_second_model_report_rejects_identifiers_paths_and_dates() -> None:
    validate_sanitized_second_model_payload(
        {"case_uid": "case_test", "status": "SECOND_MODEL_NOT_RUN"}
    )
    with pytest.raises(ValueError, match="forbidden_fields"):
        validate_sanitized_second_model_payload({"PatientID": "x"})
    with pytest.raises(ValueError, match="absolute_path"):
        validate_sanitized_second_model_payload({"path": "/content/private.nii.gz"})
    with pytest.raises(ValueError, match="date"):
        validate_sanitized_second_model_payload({"date": "2026-09-01"})


def test_headless_adapter_source_has_no_gui_or_vmtk_dependency() -> None:
    source_path = (
        Path(__file__).resolve().parents[1]
        / "src/deepbridge/segmentation/second_model/carotid_analyzer.py"
    )
    source = source_path.read_text(encoding="utf-8")
    assert "PyQt" not in source
    assert "vmtk" not in source.casefold()
    assert "vtk" not in source.casefold()
