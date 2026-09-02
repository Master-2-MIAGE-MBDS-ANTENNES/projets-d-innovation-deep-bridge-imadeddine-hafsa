from __future__ import annotations

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from deepbridge.api.app import create_app
from deepbridge.api.imaging import _cached_visualization_bounds


ROOT = Path(__file__).resolve().parents[1]
_local_reports = sorted(ROOT.glob("reports/post_cuda_geometry_case_*.json"))
CASE_UID = (
    str(json.loads(_local_reports[0].read_text(encoding="utf-8"))["case_uid"])
    if _local_reports
    else "case_00000000000000000000"
)
pytestmark = pytest.mark.skipif(
    not (ROOT / "reports/case_manifest.json").is_file(),
    reason="authorized local medical evidence is intentionally absent from a public clone",
)
FORBIDDEN = (
    "PatientName",
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "CODES",
    "source_folder",
    "nifti_path",
)


def _client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(project_root=ROOT, database_path=tmp_path / "state.sqlite3")
    )


def test_health_and_case_contract_expose_verified_current_truth(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/health").json() == {
        "status": "ok",
        "service": "deepbridge-local-api",
        "storage": "local-sqlite",
        "case_count": 3,
    }
    cases = client.get("/api/cases").json()
    assert len(cases) == 3
    detail = client.get(f"/api/cases/{CASE_UID}").json()
    assert detail["workflow_state"] == "PARTIAL_RESULT"
    assert re.fullmatch(r"[0-9a-f]{16}-[0-9a-f]{16}", detail["evidence_version"])
    assert detail["active_version"] is True
    assert detail["left_gap_mm"] == 6.866
    assert detail["right_gap_mm"] == 8.867
    assert [side["pairing"] for side in detail["sides"]] == [
        "DISCONNECTED",
        "DISCONNECTED",
    ]
    assert [side["nascet_candidate_pct"] for side in detail["sides"]] == [0.8, 50.8]
    assert [side["second_model"] for side in detail["sides"]] == [
        "CAROTID_SPECIFIC_WARN",
        "CAROTID_SPECIFIC_WARN",
    ]
    assert [side["geometry"] for side in detail["sides"]] == [
        "GEOMETRY_EVIDENCE_COMPLETED",
        "GEOMETRY_EVIDENCE_COMPLETED",
    ]
    assert detail["sides"][0]["second_model_warnings"] == [
        "lumen_fragmented_outside_connecting_component",
        "lumen_largest_component_fraction_below_0_9",
    ]
    assert detail["sides"][1]["second_model_warnings"] == [
        "lumen_fragmented_outside_connecting_component"
    ]
    assert all(side["nascet_status"] == "NASCET_RESEARCH_ESTIMATE" for side in detail["sides"])
    assert all(side["geometry_evidence"]["surface_status"] == "PASS" for side in detail["sides"])
    assert all(side["geometry_evidence"]["centerline_status"] == "CENTERLINE_VALIDATED" for side in detail["sides"])
    assert all(side["geometry_evidence"]["sections_status"] == "CROSS_SECTIONS_VALIDATED" for side in detail["sides"])
    assert all(side["geometry_evidence"]["failure_classification"] == "NONE" for side in detail["sides"])
    assert all(side["geometry_evidence"]["centerline_attempt_used"] == 1 for side in detail["sides"])
    assert [side["geometry_evidence"]["centerline_length_mm"] for side in detail["sides"]] == [98.378739, 95.739451]
    assert [side["geometry_evidence"]["number_of_valid_sections"] for side in detail["sides"]] == [253, 245]
    assert all(side["geometry_evidence"]["diameter_profile_status"] == "REAL_PHYSICAL_PROFILE_AVAILABLE" for side in detail["sides"])
    plaque = {side["side"]: side["plaque_evidence"] for side in detail["sides"]}
    assert plaque["left"]["volume_mm3"] == 1195.650388
    assert plaque["right"]["volume_mm3"] == 44.664666
    assert plaque["left"]["longitudinal_extent_mm"] == 7.843643
    assert plaque["right"]["longitudinal_extent_mm"] == 4.949573
    assert all(item["composition_claimed"] is False for item in plaque.values())
    assert all(item["relation_to_bifurcation"] == "ADJACENT_TO_BIFURCATION_SECTIONS" for item in plaque.values())


def test_unanalyzed_real_cases_remain_isolated_cta_only_states(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_uids = {
        item["case_uid"]: item for item in client.get("/api/cases").json()
    }
    for case_uid in sorted(set(case_uids) - {CASE_UID}):
        summary = case_uids[case_uid]
        assert summary["workflow_state"] == "GPU_REQUIRED"
        assert summary["evidence_version"] is None
        assert summary["available_evidence"] == ["SOURCE_CTA"]
        assert summary["left_gap_mm"] is None
        assert summary["right_gap_mm"] is None

        detail = client.get(f"/api/cases/{case_uid}").json()
        assert all(side["cca"] is None and side["ica"] is None for side in detail["sides"])
        assert all(side["pairing"] == "NOT_AVAILABLE" for side in detail["sides"])
        assert all(side["geometry_evidence"] is None for side in detail["sides"])
        assert detail["provenance"]["totalsegmentator_version"] is None
        assert detail["provenance"]["device"] is None

        geometry = client.get(f"/api/cases/{case_uid}/geometry").json()
        assert geometry == {
            "case_uid": case_uid,
            "status": "NOT_AVAILABLE",
            "reason": "CASE_SPECIFIC_GEOMETRY_NOT_IMPORTED",
            "sides": [],
            "surfaces": [],
            "centerlines": [],
            "private_paths_exposed": False,
            "classification": "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
        }
        bilateral = client.get(f"/api/cases/{case_uid}/carotid-result").json()
        assert bilateral["left"]["stenosis_pct"] is None
        assert bilateral["right"]["stenosis_pct"] is None
        assert bilateral["left"]["nascet"]["reason"] == "CASE_SPECIFIC_GEOMETRY_NOT_AVAILABLE"
        decision = client.get(f"/api/cases/{case_uid}/decision-support").json()
        assert decision["imaging_confidence"] == "NONE"
        assert "SEGMENTATION_NOT_AVAILABLE" in decision["blocking_evidence"]

        serialized = json.dumps([detail, geometry, bilateral, decision], sort_keys=True)
        assert not any(token in serialized for token in FORBIDDEN)
        assert "/Users/" not in serialized


def test_clinical_contract_is_readiness_only_without_fabricated_target(tmp_path: Path) -> None:
    payload = _client(tmp_path).get(f"/api/cases/{CASE_UID}/clinical").json()
    assert payload["real_rows"] == 651
    assert payload["rows_with_codes"] == 150
    assert payload["invalid_duration_formulas"] == 57
    assert payload["split_policy"] == "PATIENT_GROUPED"
    assert payload["target_readiness"] == "DEFERRED_MEDICAL_DEFINITION_REQUIRED"
    assert payload["model_status"] == "NOT_TRAINED_TARGET_NOT_ESTABLISHED"


def test_clinical_targets_and_decision_support_preserve_unknown_semantics(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)
    dictionary = client.get(f"/api/cases/{CASE_UID}/clinical-targets").json()
    assert dictionary["semantic_review_status"] == "UNRESOLVED_NO_MODEL_TRAINED"
    assert dictionary["version"] == "deepbridge-clinical-targets-v3"
    assert {item["target"] for item in dictionary["targets"]} == {
        "complication_j30",
        "complication_n",
        "complication_c",
        "ait_avc",
        "s_plus",
        "arterio",
        "patch_eversion",
        "shunt",
    }
    patch = next(item for item in dictionary["targets"] if item["target"] == "patch_eversion")
    assert patch["definition"] == "Categorical encoding only: 1 = patch; 2 = eversion."
    assert patch["timing_relative_to_procedure"] == "INTRA_OPERATIVE"
    assert all(
        item["definition"] is None
        for item in dictionary["targets"]
        if item["target"] != "patch_eversion"
    )
    assert all(item["temporal_window"] is None for item in dictionary["targets"])
    assert all(item["usable_for_training"] is False for item in dictionary["targets"])
    assert all(item["evidence_source"] for item in dictionary["targets"])

    decision = client.get(f"/api/cases/{CASE_UID}/decision-support").json()
    assert decision["recommendation_status"] == "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE"
    assert decision["complication_risk_pct"] is None
    assert decision["success_without_complication_pct"] is None
    assert decision["clinical_model_confidence"] == "NONE"
    assert decision["imaging_confidence"] == "MODERATE"
    assert decision["overall_evidence_quality"] == "LOW"
    assert "SECOND_MODEL_AWAITING_VERIFIED_IMPORT" not in decision["blocking_evidence"]


def test_analysis_result_and_sse_report_real_lifecycle_only(tmp_path: Path) -> None:
    client = _client(tmp_path)
    created = client.post(
        f"/api/cases/{CASE_UID}/analyses",
        json={"mode": "REVIEW_EXISTING_STATE"},
    )
    assert created.status_code == 201
    analysis = created.json()
    analysis_id = analysis["analysis_id"]
    assert analysis["status"] == "READY_FOR_REVIEW"

    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    assert result["second_model"] == {
        "left": "CAROTID_SPECIFIC_WARN",
        "right": "CAROTID_SPECIFIC_WARN",
    }
    assert result["geometry"] == {
        "left": "GEOMETRY_EVIDENCE_COMPLETED",
        "right": "GEOMETRY_EVIDENCE_COMPLETED",
    }
    assert result["stenosis"]["nascet"] == {"left": 0.8, "right": 50.8}
    assert result["stenosis"]["status"] == "RESEARCH_NASCET_WITH_PHYSICAL_BOUNDS"
    assert result["decision_support"] == "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE"

    response = client.get(f"/api/analyses/{analysis_id}/events")
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: analysis.created" in response.text
    assert "event: analysis.truth_loaded" in response.text
    assert "event: analysis.ready" in response.text
    assert "inference" in response.text.casefold()
    assert "no inference requested" in response.text.casefold()
    assert "unavailable values remain null" in response.text.casefold()


def test_analysis_modes_do_not_fake_local_or_external_work(tmp_path: Path) -> None:
    client = _client(tmp_path)
    local = client.post(
        f"/api/cases/{CASE_UID}/analyses",
        json={"mode": "LOCAL_ANALYSIS"},
    )
    assert local.status_code == 201
    assert local.json()["status"] == "GPU_REQUIRED"
    events = client.get(
        f"/api/analyses/{local.json()['analysis_id']}/events"
    ).text
    assert "event: source.verified" in events
    assert "event: gpu.required" in events
    assert "did not start inference" in events

    verified_import = client.post(
        f"/api/cases/{CASE_UID}/analyses",
        json={"mode": "IMPORT_VERIFIED_EXTERNAL_RESULT"},
    )
    assert verified_import.status_code == 201
    assert verified_import.json()["status"] == "IMPORTED_VERIFIED"
    imported_events = client.get(
        f"/api/analyses/{verified_import.json()['analysis_id']}/events"
    ).text
    assert "external_result.verified" in imported_events
    assert "without overwrite" in imported_events

    geometry_import = client.post(
        f"/api/cases/{CASE_UID}/analyses",
        json={"mode": "IMPORT_VERIFIED_GEOMETRY_RESULT"},
    )
    assert geometry_import.status_code == 201
    assert geometry_import.json()["status"] == "IMPORTED_VERIFIED"
    geometry_events = client.get(
        f"/api/analyses/{geometry_import.json()['analysis_id']}/events"
    ).text
    assert "event: geometry_result.verified" in geometry_events
    assert "without overwrite" in geometry_events


def test_private_artifacts_are_never_served(tmp_path: Path) -> None:
    client = _client(tmp_path)
    analysis_id = client.post(
        f"/api/cases/{CASE_UID}/analyses", json={}
    ).json()["analysis_id"]
    payload = client.get(f"/api/analyses/{analysis_id}/artifacts").json()
    assert all(item["served_by_api"] is False for item in payload["artifacts"])
    private = next(
        item
        for item in payload["artifacts"]
        if item["classification"] == "PRIVATE_DERIVED_MEDICAL_DATA"
    )
    assert private["availability"] == "AVAILABLE_LOCAL"
    assert private["served_by_api"] is False


def test_api_payloads_are_sanitized(tmp_path: Path) -> None:
    client = _client(tmp_path)
    payloads = [
        client.get("/api/cases").json(),
        client.get(f"/api/cases/{CASE_UID}").json(),
        client.get(f"/api/cases/{CASE_UID}/clinical").json(),
    ]
    serialized = json.dumps(payloads, sort_keys=True)
    assert not any(token in serialized for token in FORBIDDEN)
    assert "/Users/" not in serialized
    assert "/content/" not in serialized
    assert not re.search(r"(?<![\w.])\d+(?:\.\d+){3,}(?![\w.])", serialized)


def test_unknown_case_and_analysis_return_404(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/cases/case_unknown").status_code == 404
    assert client.get("/api/analyses/analysis_unknown").status_code == 404


def test_imaging_manifest_exposes_only_whitelisted_urls_and_hashes(tmp_path: Path) -> None:
    payload = _client(tmp_path).get(f"/api/cases/{CASE_UID}/imaging").json()
    assert payload["case_uid"] == CASE_UID
    manifest = json.loads((ROOT / "reports/case_manifest.json").read_text())
    source = next(case for case in manifest if case["case_uid"] == CASE_UID)
    assert payload["source"]["sha256"] == source["nifti_sha256"]
    assert payload["source"]["content_url"].endswith("/imaging/source")
    assert payload["viewer_source"]["content_url"].endswith("/imaging/viewer-source")
    assert payload["viewer_source"]["media_type"] == "application/octet-stream"
    assert payload["viewer_source"]["visualization_contract"] == (
        "LOSSLESS_INTENSITY_PRESERVING_INT16_FOR_LOCAL_VIEWING"
    )
    assert len(payload["segmentations"]) == 8
    assert [item["technical_qc"] for item in payload["segmentations"][:4]] == [
        "PASS",
        "PASS",
        "PASS",
        "PASS",
    ]
    assert [item["technical_qc"] for item in payload["segmentations"][4:]] == [
        "WARN",
        "WARN",
        "WARN",
        "WARN",
    ]
    assert {item["structure"] for item in payload["segmentations"]} == {
        "common_carotid_artery_left",
        "common_carotid_artery_right",
        "internal_carotid_artery_left",
        "internal_carotid_artery_right",
        "carotid_lumen_left",
        "carotid_plaque_left",
        "carotid_lumen_right",
        "carotid_plaque_right",
    }
    labelmap = payload["viewer_labelmap"]
    assert labelmap["visualization_contract"] == (
        "VISUALIZATION_ONLY_SEGMENTATION_LABELMAP"
    )
    assert labelmap["segments"] == {
        "1": "common_carotid_artery_left",
        "2": "internal_carotid_artery_left",
        "3": "common_carotid_artery_right",
        "4": "internal_carotid_artery_right",
    }
    assert labelmap["content_url"].endswith(
        "/segmentations/carotid_visualization_labelmap"
    )
    assert len(labelmap["visualization_bounds_ras_mm"]) == 6
    second_labelmap = payload["second_model_labelmap"]
    assert second_labelmap["visualization_contract"] == (
        "VISUALIZATION_ONLY_SECOND_MODEL_LABELMAP"
    )
    assert second_labelmap["segments"] == {
        "1": "carotid_lumen_left",
        "2": "carotid_plaque_left",
        "3": "carotid_lumen_right",
        "4": "carotid_plaque_right",
    }
    assert second_labelmap["content_url"].endswith(
        "/segmentations/carotid_specific_visualization_labelmap"
    )
    assert len(second_labelmap["visualization_bounds_ras_mm"]) == 6
    for lower, upper in zip(
        labelmap["visualization_bounds_ras_mm"][::2],
        labelmap["visualization_bounds_ras_mm"][1::2],
        strict=True,
    ):
        assert lower < upper
    serialized = json.dumps(payload)
    assert "/Users/" not in serialized
    assert "patient_example" not in serialized
    assert "nifti_sample" not in serialized
    assert "deepbridge_cuda_private_artifacts" not in serialized


def test_geometry_and_bilateral_contract_expose_only_validated_real_state(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)
    case = client.get(f"/api/cases/{CASE_UID}").json()
    assert not any(
        "Geometry execution failed" in limitation
        for limitation in case["limitations"]
    )
    assert any(
        "independent native orthogonal sections were used" in limitation
        for limitation in case["limitations"]
    )
    geometry = client.get(f"/api/cases/{CASE_UID}/geometry").json()
    assert geometry["case_uid"] == CASE_UID
    assert geometry["classification"] == "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"
    assert geometry["private_paths_exposed"] is False
    assert {item["side"] for item in geometry["centerlines"]} == {"left", "right"}
    assert all(item["kind"] == "VALIDATED_CENTERLINE" for item in geometry["centerlines"])
    assert {item["side"] for item in geometry["surfaces"]} == {"left", "right"}
    assert all(item["kind"] == "QC_PASSED_CLEANED_SURFACE" for item in geometry["surfaces"])
    assert all(item["coordinate_system"] == "RAS_PHYSICAL_MM" for item in geometry["surfaces"])
    assert all(item["validation_status"] == "PASS" for item in geometry["surfaces"])
    sides = {side["side"]: side for side in geometry["sides"]}
    assert sides["left"]["nascet"]["value_pct"] == 0.8
    assert sides["left"]["nascet"]["lower_bound_pct"] == 0.0
    assert sides["left"]["nascet"]["upper_bound_pct"] == 26.0
    assert sides["left"]["nascet"]["threshold_50_status"] == "EXCLUDED"
    assert sides["left"]["nascet"]["threshold_70_status"] == "EXCLUDED"
    assert sides["right"]["nascet"]["value_pct"] == 50.8
    assert sides["right"]["nascet"]["lower_bound_pct"] == 31.7
    assert sides["right"]["nascet"]["upper_bound_pct"] == 68.3
    assert sides["right"]["nascet"]["threshold_50_status"] == "INDETERMINATE"
    assert sides["right"]["nascet"]["threshold_70_status"] == "EXCLUDED"
    assert sides["left"]["nascet"]["d_min_mm"] == 3.77
    assert sides["left"]["nascet"]["d_reference_mm"] == 3.8
    assert sides["right"]["nascet"]["d_min_mm"] == 2.19
    assert sides["right"]["nascet"]["d_reference_mm"] == 4.44
    assert all(side["ecst"]["value_pct"] is None for side in geometry["sides"])

    for side in ("left", "right"):
        response = client.get(f"/api/cases/{CASE_UID}/geometry/{side}/surface")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/vnd.vtk"
        assert response.content.startswith(b'<?xml version="1.0"?>')
        assert "sha256-" in response.headers["etag"]

        centerline = client.get(f"/api/cases/{CASE_UID}/geometry/{side}/centerline")
        assert centerline.status_code == 200
        assert centerline.headers["content-type"] == "application/vnd.vtk"
        assert b"MaximumInscribedSphereRadius" in centerline.content
        profile = client.get(f"/api/cases/{CASE_UID}/geometry/{side}/profile")
        assert profile.status_code == 200
        profile_payload = profile.json()
        assert profile_payload["status"] == "REAL_PHYSICAL_PROFILE_AVAILABLE"
        assert profile_payload["cross_sections_status"] == "CROSS_SECTIONS_VALIDATED"
        assert profile_payload["nascet"]["value_pct"] is not None
        assert profile_payload["nascet"]["d_min_mm"] is not None
        assert profile_payload["nascet"]["d_reference_mm"] is not None
        assert len(profile_payload["points"]) in {255, 258}

    bilateral = client.get(f"/api/cases/{CASE_UID}/carotid-result").json()
    assert bilateral["right"]["narrowing_detected"] is True
    assert bilateral["left"]["narrowing_detected"] is False
    assert bilateral["right"]["stenosis_pct"] == 50.8
    assert bilateral["left"]["stenosis_pct"] == 0.8
    assert bilateral["right"]["plaque_volume_mm3"] == 44.664666
    assert bilateral["left"]["plaque_volume_mm3"] == 1195.650388
    assert bilateral["bilateral"]["both_sides_affected"] is False
    assert bilateral["bilateral"]["significant_stenosis_supported"] is None
    assert bilateral["bilateral"]["more_severe_side"] == "right"
    assert bilateral["bilateral"]["max_valid_stenosis_pct"] == 50.8
    assert "No bilateral average is computed." in bilateral["bilateral"]["limitations"]

    serialized = json.dumps([geometry, bilateral], sort_keys=True)
    assert not any(token in serialized for token in FORBIDDEN)
    assert "/Users/" not in serialized
    assert "/content/" not in serialized


def test_medical_stream_supports_head_range_etag_and_no_path_leak(tmp_path: Path) -> None:
    client = _client(tmp_path)
    url = f"/api/cases/{CASE_UID}/imaging/source"
    head = client.head(url)
    assert head.status_code == 200
    assert head.headers["accept-ranges"] == "bytes"
    assert head.headers["content-length"] == "144097814"
    assert head.headers["content-type"].startswith("application/gzip")
    assert "/Users/" not in str(dict(head.headers))

    partial = client.get(url, headers={"Range": "bytes=0-511"})
    assert partial.status_code == 206
    assert len(partial.content) == 512
    assert partial.headers["content-range"] == "bytes 0-511/144097814"
    source_record = next(
        item
        for item in json.loads((ROOT / "reports/case_manifest.json").read_text())
        if item["case_uid"] == CASE_UID
    )
    with (ROOT / source_record["nifti_path"]).open("rb") as source:
        expected = source.read(512)
    assert partial.content == expected

    unchanged = client.get(url, headers={"If-None-Match": head.headers["etag"]})
    assert unchanged.status_code == 304
    assert unchanged.content == b""


def test_segmentation_stream_is_whitelisted_and_rejects_unknown_structure(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)
    structure = "common_carotid_artery_left"
    response = client.get(
        f"/api/cases/{CASE_UID}/segmentations/{structure}",
        headers={"Range": "bytes=-64"},
    )
    assert response.status_code == 206
    assert len(response.content) == 64
    assert response.headers["etag"] == (
        '"sha256-1db64a44b89141caf1d7474793a727ab1f7590e417509ca96c678eaf2d7ea8a7"'
    )
    assert client.get(
        f"/api/cases/{CASE_UID}/segmentations/not_a_structure"
    ).status_code == 404
    assert client.get(
        f"/api/cases/{CASE_UID}/segmentations/..%2F..%2Freports%2Fcase_manifest.json"
    ).status_code == 404


def test_viewer_source_is_lossless_int16_without_resampling(tmp_path: Path) -> None:
    client = _client(tmp_path)
    manifest = client.get(f"/api/cases/{CASE_UID}/imaging").json()
    viewer_root = (
        ROOT
        / "artifacts_private"
        / "viewer"
        / CASE_UID
        / "cornerstone-source-v2"
    )
    viewer = nib.load(str(viewer_root / "source_cta_lossless_int16.nii"), mmap=True)
    provenance = json.loads(
        (viewer_root / "source_cta_lossless_int16.provenance.json").read_text(
            encoding="utf-8"
        )
    )
    source_record = next(
        item
        for item in json.loads((ROOT / "reports/case_manifest.json").read_text())
        if item["case_uid"] == CASE_UID
    )
    source = nib.load(str(ROOT / source_record["nifti_path"]), mmap=True)

    assert viewer.get_data_dtype() == np.dtype(np.int16)
    assert viewer.shape == source.shape
    assert np.array_equal(viewer.affine, source.affine)
    for z_index in (0, source.shape[2] // 2, source.shape[2] - 1):
        assert np.array_equal(
            np.asanyarray(viewer.dataobj[:, :, z_index]),
            np.asanyarray(source.dataobj[:, :, z_index]),
        )
    assert provenance["compressed_source_sha256"] == manifest["source"]["sha256"]
    assert provenance["intensity_values_preserved_exactly"] is True
    assert provenance["resampling_applied"] is False
    assert provenance["affine_preserved"] is True
    assert provenance["scientific_measurement_eligible"] is False


def test_labelmap_bounds_cache_reuses_immutable_file_evidence(tmp_path: Path) -> None:
    client = _client(tmp_path)
    labelmap = client.get(f"/api/cases/{CASE_UID}/imaging").json()["viewer_labelmap"]
    path = (
        ROOT
        / "artifacts_private"
        / "viewer"
        / CASE_UID
        / "cornerstone-v1"
        / "carotid_visualization_labelmap.nii"
    )
    _cached_visualization_bounds.cache_clear()
    first = _cached_visualization_bounds(
        str(path), labelmap["sha256"], path.stat().st_mtime_ns
    )
    second = _cached_visualization_bounds(
        str(path), labelmap["sha256"], path.stat().st_mtime_ns
    )
    assert second == first
    assert _cached_visualization_bounds.cache_info().hits == 1


def test_visualization_labelmap_is_exact_and_never_measurement_eligible(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)
    manifest = client.get(f"/api/cases/{CASE_UID}/imaging").json()
    labelmap = manifest["viewer_labelmap"]
    response = client.head(labelmap["content_url"])
    assert response.status_code == 200
    assert response.headers["etag"] == labelmap["etag"]

    provenance_path = (
        ROOT
        / "artifacts_private"
        / "viewer"
        / CASE_UID
        / "cornerstone-v1"
        / "provenance_manifest.json"
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["visualization_contract"] == (
        "VISUALIZATION_ONLY_SEGMENTATION_LABELMAP"
    )
    assert provenance["scientific_measurement_eligible"] is False
    assert provenance["smoothing_applied"] is False
    assert provenance["morphology_applied"] is False
    assert set(provenance["input_mask_sha256"]) == {
        "common_carotid_artery_left",
        "common_carotid_artery_right",
        "internal_carotid_artery_left",
        "internal_carotid_artery_right",
    }

    second_labelmap = manifest["second_model_labelmap"]
    second_response = client.head(second_labelmap["content_url"])
    assert second_response.status_code == 200
    assert second_response.headers["etag"] == second_labelmap["etag"]
    second_provenance = json.loads(
        (
            ROOT
            / "artifacts_private"
            / "viewer"
            / CASE_UID
            / "cornerstone-v2"
            / "provenance_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert second_provenance["visualization_contract"] == (
        "VISUALIZATION_ONLY_SECOND_MODEL_LABELMAP"
    )
    assert second_provenance["source_model"] == "CarotidAnalyzer"
    assert second_provenance["scientific_measurement_eligible"] is False
    assert second_provenance["smoothing_applied"] is False
    assert second_provenance["morphology_applied"] is False
    assert set(second_provenance["input_mask_sha256"]) == {
        "carotid_lumen_left",
        "carotid_plaque_left",
        "carotid_lumen_right",
        "carotid_plaque_right",
    }


def test_invalid_or_multiple_byte_ranges_are_rejected(tmp_path: Path) -> None:
    client = _client(tmp_path)
    url = f"/api/cases/{CASE_UID}/imaging/source"
    for value in ("bytes=999999999-", "bytes=0-1,4-5", "items=0-1"):
        response = client.get(url, headers={"Range": value})
        assert response.status_code == 416
        assert response.headers["content-range"] == "bytes */144097814"
