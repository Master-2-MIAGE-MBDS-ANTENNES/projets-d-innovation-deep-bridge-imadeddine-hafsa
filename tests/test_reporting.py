from __future__ import annotations

import pytest

from deepbridge.segmentation.contracts import InferenceResult, MaskQCResult
from deepbridge.segmentation.reporting import (
    TASK_CONTRACT,
    choose_global_verdict,
    exact_coverage_errors,
)


CASE = "case_x"


def _manifest(status: str = "PASS") -> list[dict]:
    return [
        {
            "case_uid": CASE,
            "qc_status": status,
            "mapping_status": "MATCHED_UNIQUE",
            "conversion_provenance_status": "VERIFIED",
        }
    ]


def _inference(
    task: str,
    *,
    resolution: str = "native",
    return_code: int = 0,
    provenance: str = "VERIFIED",
    failure_category: str = "",
    device_used: str = "cpu",
) -> InferenceResult:
    classes = list(TASK_CONTRACT[task])
    provenance_fields = {
        "source_nifti_sha256": "a" * 64,
        "totalsegmentator_version": "2.18.0",
        "command": ["TotalSegmentator", "--task", task],
        "run_config": {"task": task},
        "started_at_utc": "2026-01-01T00:00:00+00:00",
        "completed_at_utc": "2026-01-01T00:01:00+00:00",
        "mask_sha256": {name: "b" * 64 for name in classes},
        "native_report_path": "report.json",
    } if provenance == "VERIFIED" else {}
    return InferenceResult(
        case_uid=CASE,
        task=task,
        requested_classes=classes,
        device_requested="auto",
        device_used=device_used,
        duration_seconds=1.0,
        return_code=return_code,
        output_dir="out",
        log_path="log",
        resolution_mode=resolution,
        failure_category=failure_category,
        provenance_status=provenance,
        **provenance_fields,
    )


def _all_inference(**overrides) -> list[InferenceResult]:
    return [_inference(task, **overrides) for task in TASK_CONTRACT]


def _qc(
    structure: str,
    *,
    technical: str = "PASS",
    provenance: str = "VERIFIED",
    geometry_eligible: bool = True,
    critical: list[str] | None = None,
) -> MaskQCResult:
    return MaskQCResult(
        case_uid=CASE,
        structure=structure,
        technical_qc=technical,
        mask_exists=True,
        non_empty=True,
        voxel_count=10,
        volume_mm3=10.0,
        connected_components=1,
        largest_component_fraction=1.0,
        bounding_box="1:2;1:2;1:2",
        geometry_matches_source=True,
        mask_values_finite=True,
        data_is_binary=True,
        source_values_finite=True,
        laterality_plausible=True,
        provenance_status=provenance,
        localization_eligible=provenance == "VERIFIED" and technical != "FAIL",
        geometry_eligible=geometry_eligible,
        critical_failures=critical or [],
    )


def _all_qc() -> list[MaskQCResult]:
    return [_qc(structure) for classes in TASK_CONTRACT.values() for structure in classes]


def test_data_gate_failure_has_priority() -> None:
    decision = choose_global_verdict(_manifest("FAIL"), [], [])
    assert decision.global_verdict == "BLOCKED_DATA"


@pytest.mark.parametrize("resolution", ["fast", "fastest"])
def test_localization_resolution_cannot_authorize_geometry(resolution: str) -> None:
    inference = _all_inference()
    inference[0] = _inference("total", resolution=resolution)
    decision = choose_global_verdict(_manifest(), inference, _all_qc())
    assert decision.global_verdict == "RETRY_TOTALSEG_CAPABLE_DEVICE"
    assert inference[0].localization_eligible
    assert not inference[0].geometry_eligible


def test_resource_failure_requires_retry_not_second_model() -> None:
    inference = _all_inference()
    inference[0] = _inference(
        "total",
        return_code=75,
        provenance="INCOMPLETE",
        failure_category="resources",
    )
    decision = choose_global_verdict(_manifest(), inference, _all_qc())
    assert decision.global_verdict == "RETRY_TOTALSEG_CAPABLE_DEVICE"


def test_preflight_only_resource_failure_is_blocked_resources() -> None:
    inference = [
        _inference(
            task,
            return_code=75,
            provenance="INCOMPLETE",
            failure_category="resources",
            device_used="not_run",
        )
        for task in TASK_CONTRACT
    ]
    decision = choose_global_verdict(_manifest(), inference, _all_qc())
    assert decision.global_verdict == "BLOCKED_RESOURCES"


def test_native_complete_with_bad_mask_requires_second_model() -> None:
    qc = _all_qc()
    qc[0] = _qc(
        qc[0].structure,
        technical="FAIL",
        geometry_eligible=False,
        critical=["laterality_implausible"],
    )
    decision = choose_global_verdict(_manifest(), _all_inference(), qc)
    assert decision.global_verdict == "NEED_SECOND_MODEL"


def test_complete_native_verified_contract_can_go_geometry() -> None:
    decision = choose_global_verdict(_manifest(), _all_inference(), _all_qc())
    assert decision.global_verdict == "GO_GEOMETRY"


def test_source_checksum_mismatch_blocks_data() -> None:
    qc = _all_qc()
    qc[0] = _qc(
        qc[0].structure,
        technical="FAIL",
        provenance="CHECKSUM_MISMATCH",
        geometry_eligible=False,
        critical=["source_checksum_mismatch"],
    )
    decision = choose_global_verdict(_manifest(), _all_inference(), qc)
    assert decision.global_verdict == "BLOCKED_DATA"


def test_four_duplicate_cca_left_rows_are_rejected() -> None:
    duplicate = [_qc("common_carotid_artery_left") for _ in range(4)]
    errors = exact_coverage_errors(_manifest(), _all_inference(), duplicate)
    assert errors["duplicate_qc"] == [f"{CASE}/common_carotid_artery_left"]
    assert choose_global_verdict(
        _manifest(), _all_inference(), duplicate
    ).global_verdict == "BLOCKED_DATA"


def test_unknown_case_and_missing_task_are_rejected() -> None:
    inference = [_inference("total")]
    unknown = _inference("headneck_bones_vessels")
    unknown.case_uid = "case_other"
    errors = exact_coverage_errors(_manifest(), inference + [unknown], _all_qc())
    assert errors["missing_inference"]
    assert errors["unexpected_inference"]
    assert choose_global_verdict(
        _manifest(), inference + [unknown], _all_qc()
    ).global_verdict == "BLOCKED_DATA"


def test_historical_result_without_provenance_is_stale() -> None:
    old = InferenceResult.from_dict(
        {
            "case_uid": CASE,
            "task": "total",
            "requested_classes": list(TASK_CONTRACT["total"]),
            "device_requested": "cpu",
            "device_used": "cpu",
            "duration_seconds": 1.0,
            "return_code": 0,
            "output_dir": "out",
            "log_path": "log",
            "resolution_mode": "native",
        }
    )
    assert old.provenance_status == "STALE_UNVERIFIED"
    assert not old.geometry_eligible
