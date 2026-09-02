from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import ensure_private_directory, make_private
from ..sanitized import DICOM_UID_PATTERN, FORBIDDEN_EXPORT_TOKENS


ABSOLUTE_PATH_PATTERN = re.compile(
    r"(?:^|[\s\"'])(?:/Users/|/home/|/content/|/mnt/|[A-Za-z]:\\)"
)
DATE_LIKE_PATTERN = re.compile(r"\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")
PATIENT_ALIAS_PATTERN = re.compile(r"\bpatient[_ -]?\d+\b", re.I)


def validate_sanitized_geometry_text(text: str) -> None:
    found = [token for token in FORBIDDEN_EXPORT_TOKENS if token in text]
    if found:
        raise ValueError(f"sanitized_geometry_forbidden_fields:{found}")
    if DICOM_UID_PATTERN.search(text):
        raise ValueError("sanitized_geometry_contains_dicom_uid")
    if DATE_LIKE_PATTERN.search(text):
        raise ValueError("sanitized_geometry_contains_date")
    if PATIENT_ALIAS_PATTERN.search(text):
        raise ValueError("sanitized_geometry_contains_patient_alias")
    if ABSOLUTE_PATH_PATTERN.search(text):
        raise ValueError("sanitized_geometry_contains_absolute_path")


def validate_sanitized_geometry_report(payload: dict[str, Any]) -> None:
    validate_sanitized_geometry_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def render_sanitized_geometry_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# DeepBridge post-CUDA carotid geometry review",
        "",
        "RESEARCH_ONLY — EXPERIMENTAL — NOT_CLINICALLY_VALIDATED",
        "",
        f"- Case: `{payload['case_uid']}`",
        f"- Original CUDA verdict: `{payload['original_cuda_case_verdict']}`",
        f"- VMTK: `{payload['vmtk']['status']}`",
        "",
        "## Recalculated mask QC",
        "",
        "| structure | task | voxels | components | largest fraction | technical QC | geometry eligible |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["recalculated_qc"]:
        lines.append(
            "| {structure} | {task} | {voxel_count} | {connected_components} | "
            "{largest_component_fraction:.6f} | {technical_qc} | {geometry_eligible} |".format(
                **item
            )
        )
    lines.extend(
        [
            "",
            "## CCA/ICA junction gates",
            "",
            "| side | overlap voxels | min gap mm | union components | connection | geometry status |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for junction in payload["junctions"]:
        gate = next(
            item for item in payload["geometry_gates"] if item["side"] == junction["side"]
        )
        lines.append(
            f"| {junction['side']} | {junction['overlap_voxels']} | "
            f"{junction['min_gap_mm']:.3f} | {junction['union_components']} | "
            f"{junction['connection_status']} | {gate['status']} |"
        )
    lines.extend(["", "## Derived geometry", ""])
    for side in ("left", "right"):
        result = payload["derived_geometry"][side]
        lines.append(
            f"- {side}: centerline `{result['centerline_status']}`, "
            f"NASCET `{result['nascet']['status']}`, ECST `{result['ecst_status']}`."
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.extend(["", "## Next action", "", payload["next_action"], ""])
    markdown = "\n".join(lines)
    validate_sanitized_geometry_text(markdown)
    return markdown


def write_sanitized_geometry_reports(
    payload: dict[str, Any], json_path: Path, markdown_path: Path
) -> tuple[Path, Path]:
    validate_sanitized_geometry_report(payload)
    markdown = render_sanitized_geometry_markdown(payload)
    ensure_private_directory(json_path.parent)
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    make_private(json_path)
    make_private(markdown_path)
    return json_path, markdown_path
