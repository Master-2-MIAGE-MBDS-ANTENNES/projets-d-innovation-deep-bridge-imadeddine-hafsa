from __future__ import annotations

import json

from deepbridge.sanitized import FORBIDDEN_EXPORT_TOKENS, build_sanitized_review
from deepbridge.segmentation.reporting import VerdictDecision


def test_sanitized_review_excludes_uids_codes_dates_and_paths() -> None:
    manifest = [
        {
            "case_uid": "case_abcdef",
            "dimensions": [10, 11, 12],
            "spacing": [0.5, 0.5, 0.6],
            "qc_status": "PASS",
            "mapping_status": "MATCHED_UNIQUE",
            "conversion_provenance_status": "VERIFIED",
            "StudyInstanceUID": "1.2.840.1.2.3.4",
            "SeriesInstanceUID": "1.2.840.5.6.7.8",
            "clinical_code": "SECRET-CODES",
            "scan_date": "2026-01-01",
            "source_folder": "/sensitive/source",
            "nifti_path": "/sensitive/volume.nii.gz",
        }
    ]
    fingerprint = {
        "python": {"version": "3.12.13"},
        "deepbridge_version": "0.1.0",
        "totalsegmentator": {"package_version": "2.18.0"},
        "torch": {"version": "2.13.0"},
        "platform": {"system": "Darwin", "machine": "arm64"},
        "device_policy": {"requested": "auto", "selected": "cpu"},
    }
    payload = build_sanitized_review(
        manifest,
        fingerprint,
        [],
        [],
        VerdictDecision("BLOCKED_RESOURCES", ["resource_gate"], "retry later"),
    )
    serialized = json.dumps(payload, sort_keys=True)
    for token in FORBIDDEN_EXPORT_TOKENS:
        assert token not in serialized
    assert "1.2.840" not in serialized
    assert "2026-01-01" not in serialized
    assert "/sensitive" not in serialized
    assert payload["cases"][0]["case_uid"] == "case_abcdef"
