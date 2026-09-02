from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import Settings, ensure_private_directory, make_private
from .segmentation.contracts import InferenceResult, MaskQCResult
from .segmentation.reporting import VerdictDecision


FORBIDDEN_EXPORT_TOKENS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "PatientName",
    "PatientID",
    "clinical_code",
    "scan_date",
    "intervention_date",
    "source_folder",
    "nifti_path",
    "CODES",
)
DICOM_UID_PATTERN = re.compile(r'(?<![\w.])\d+(?:\.\d+){3,}(?![\w.])')


def build_sanitized_review(
    manifest: list[dict[str, Any]],
    fingerprint: dict[str, Any],
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
    decision: VerdictDecision,
) -> dict[str, Any]:
    tasks_by_case: dict[str, dict[str, Any]] = defaultdict(dict)
    for item in inference:
        tasks_by_case[item.case_uid][item.task] = {
            "return_code": item.return_code,
            "failure_category": item.failure_category,
            "resolution_mode": item.resolution_mode,
            "device_used": item.device_used,
            "provenance_status": item.provenance_status,
            "localization_eligible": item.localization_eligible,
            "geometry_eligible": item.geometry_eligible,
        }
    structures_by_case: dict[str, dict[str, Any]] = defaultdict(dict)
    for item in qc:
        structures_by_case[item.case_uid][item.structure] = {
            "technical_qc": item.technical_qc,
            "provenance_status": item.provenance_status,
            "localization_eligible": item.localization_eligible,
            "geometry_eligible": item.geometry_eligible,
            "connected_components": item.connected_components,
            "largest_component_fraction": item.largest_component_fraction,
            "warnings": item.warnings,
            "critical_failures": item.critical_failures,
        }
    cases = []
    for record in sorted(manifest, key=lambda item: str(item["case_uid"])):
        case_uid = str(record["case_uid"])
        cases.append(
            {
                "case_uid": case_uid,
                "dimensions": list(record["dimensions"]),
                "spacing": list(record["spacing"]),
                "data_qc_status": record.get("qc_status"),
                "mapping_status": record.get("mapping_status"),
                "conversion_provenance_status": record.get(
                    "conversion_provenance_status", "UNRECORDED"
                ),
                "tasks": tasks_by_case.get(case_uid, {}),
                "structures": structures_by_case.get(case_uid, {}),
            }
        )
    package = fingerprint["totalsegmentator"]
    payload = {
        "schema_version": 1,
        "global_verdict": decision.global_verdict,
        "verdict_basis": decision.verdict_basis,
        "runtime": {
            "python": fingerprint["python"]["version"],
            "deepbridge": fingerprint["deepbridge_version"],
            "totalsegmentator": package["package_version"],
            "torch": fingerprint["torch"]["version"],
            "platform": {
                "system": fingerprint["platform"]["system"],
                "machine": fingerprint["platform"]["machine"],
            },
            "device_policy": fingerprint["device_policy"],
        },
        "cases": cases,
    }
    validate_sanitized_review(payload)
    return payload


def validate_sanitized_review(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    found = [token for token in FORBIDDEN_EXPORT_TOKENS if token in serialized]
    if found:
        raise ValueError(f"Forbidden sensitive fields in sanitized export: {found}")
    if DICOM_UID_PATTERN.search(serialized):
        raise ValueError("DICOM-like UID found in sanitized export")


def write_sanitized_review(settings: Settings, payload: dict[str, Any]) -> Path:
    validate_sanitized_review(payload)
    path = settings.path("sanitized_review_json")
    ensure_private_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    make_private(path)
    return path
