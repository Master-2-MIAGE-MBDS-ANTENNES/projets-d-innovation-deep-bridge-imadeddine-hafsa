from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ...config import ensure_private_directory, make_private
ABSOLUTE_PATH = re.compile(
    "(?:"
    + "|".join(
        (
            "/" + "Users/",
            "/" + "home/",
            "/" + "content/",
            "/" + "mnt/",
            r"[A-Za-z]:\\",
        )
    )
    + ")"
)
DATE_LIKE = re.compile(r"\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")
DICOM_UID_PATTERN = re.compile(r"(?<![\w.])\d+(?:\.\d+){3,}(?![\w.])")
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


def validate_sanitized_second_model_payload(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    forbidden = [token for token in FORBIDDEN_EXPORT_TOKENS if token in serialized]
    if forbidden:
        raise ValueError(f"second_model_sanitized_forbidden_fields:{forbidden}")
    if DICOM_UID_PATTERN.search(serialized):
        raise ValueError("second_model_sanitized_contains_dicom_uid")
    if ABSOLUTE_PATH.search(serialized):
        raise ValueError("second_model_sanitized_contains_absolute_path")
    if DATE_LIKE.search(serialized):
        raise ValueError("second_model_sanitized_contains_date")


def write_json_private(path: Path, payload: dict[str, Any]) -> Path:
    ensure_private_directory(path.parent)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    make_private(path)
    return path


def write_json_sanitized(path: Path, payload: dict[str, Any]) -> Path:
    validate_sanitized_second_model_payload(payload)
    return write_json_private(path, payload)
