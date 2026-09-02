from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl

from .config import ensure_private_directory, make_private


SCHEMA_VERSION = 1
TEXT_COLUMNS = ("Anomalie", "Anomalie comm", "commentaires")
CONTEXT_COLUMNS = (
    "Arterio",
    "AIT/AVC",
    "S+",
    "cplction N (stroke + periph)",
    "cplction C",
    "cplication J30",
)
DIRECT_PATTERNS = {
    "stenose": r"\bstenose\b",
    "restenose": r"\brestenose\b",
    "occlusion": r"\bocclusion\b",
    "thrombose": r"\bthrombose\b",
    "carotide": r"\bcarot(?:ide)?\b",
    "aci": r"\baci\b",
    "ica": r"\bica\b",
    "acc": r"\bacc\b",
    "cca": r"\bcca\b",
    "bifurcation": r"\bbifurcation\b",
    "plaque": r"\bplaque\b",
    "calcification": r"\bcalcification\b",
    "dissection": r"\b(?:dissection|disscetion)\b",
}
INDIRECT_TERMS = ("ait", "avc", "confusion")


class DataTruthError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(value: Any, namespace: str) -> str | None:
    if value is None or not str(value).strip():
        return None
    return hashlib.sha256(
        f"deepbridge2026:{namespace}:{str(value).strip()}".encode("utf-8")
    ).hexdigest()


def _fold(value: Any) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKD", str(value))
    return "".join(char for char in normalized if not unicodedata.combining(char)).casefold()


def _json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _load_workbook_rows(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workbook = openpyxl.load_workbook(path, data_only=False, read_only=False)
    if "TOUT" not in workbook.sheetnames:
        workbook.close()
        raise DataTruthError("required_sheet_missing:TOUT")
    sheet = workbook["TOUT"]
    headers = [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]
    rows: list[dict[str, Any]] = []
    formula_count = 0
    comment_count = 0
    for excel_row, cells in enumerate(sheet.iter_rows(min_row=2), start=2):
        values = [cell.value for cell in cells[: len(headers)]]
        formula_count += sum(
            isinstance(cell.value, str) and cell.value.startswith("=") for cell in cells
        )
        comment_count += sum(cell.comment is not None for cell in cells)
        if not any(value is not None and str(value).strip() for value in values):
            continue
        rows.append(
            {
                "excel_row": excel_row,
                **{
                    header: _json_value(value)
                    for header, value in zip(headers, values, strict=True)
                },
            }
        )
    metadata = {
        "workbook_sha256": _sha256(path),
        "sheet": "TOUT",
        "sheet_names": workbook.sheetnames,
        "hidden_sheets": [
            name for name in workbook.sheetnames if workbook[name].sheet_state != "visible"
        ],
        "real_rows": len(rows),
        "columns": len(headers),
        "headers": headers,
        "formula_cells": formula_count,
        "comment_cells": comment_count,
        "defined_names": sorted(str(item) for item in workbook.defined_names),
        "merged_ranges": [str(item) for item in sheet.merged_cells.ranges],
        "data_validations": len(sheet.data_validations.dataValidation),
    }
    workbook.close()
    return metadata, rows


def _clinical_text(row: dict[str, Any]) -> str:
    return " | ".join(
        str(row[column]).strip()
        for column in TEXT_COLUMNS
        if row.get(column) is not None and str(row[column]).strip()
    )


def classify_signal(row: dict[str, Any]) -> dict[str, Any] | None:
    text = _clinical_text(row)
    folded = _fold(text)
    direct = sorted(
        term for term, pattern in DIRECT_PATTERNS.items() if re.search(pattern, folded)
    )
    indirect = sorted(
        term for term in INDIRECT_TERMS if re.search(rf"\b{re.escape(term)}\b", folded)
    )
    context = {
        column: _json_value(row.get(column))
        for column in CONTEXT_COLUMNS
        if row.get(column) is not None and str(row.get(column)).strip()
    }
    if not direct and not indirect and not context:
        return None
    if direct:
        evidence_class = "EXPLICIT_CLINICAL_STATEMENT"
    elif indirect:
        evidence_class = "WEAK_INDIRECT_SIGNAL"
    else:
        evidence_class = "SEMANTICALLY_UNRESOLVED"
    percentages = [
        float(raw.replace(",", "."))
        for raw in re.findall(r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*%", text)
    ]
    timing = "UNRESOLVED"
    if any(term in folded for term in ("h+", "post op", "post-op", "postoper")):
        timing = "POST_OPERATIVE_EXPLICIT_TEXT"
    elif "post tea" in folded:
        timing = "POST_PRIOR_PROCEDURE_EXPLICIT_TEXT"
    target = "UNRESOLVED"
    if re.search(r"\b(?:ce|externe)\b", folded) and not re.search(
        r"\b(?:interne|int|aci|ica|cid)\b", folded
    ):
        target = "EXTERNAL_CAROTID_CANDIDATE"
    elif re.search(r"\b(?:interne|int|aci|ica|cid)\b", folded):
        target = "INTERNAL_CAROTID_CANDIDATE"
    elif re.search(r"\b(?:primitive|acc|cca)\b", folded):
        target = "COMMON_CAROTID_CANDIDATE"
    return {
        "evidence_class": evidence_class,
        "direct_terms": direct,
        "indirect_terms": indirect,
        "text": text or None,
        "context_values": context,
        "percentage_values": percentages,
        "anatomical_target": target,
        "timing_interpretation": timing,
        "severity_interpretation": (
            "EXPLICIT_PERCENTAGE_REQUIRES_SOURCE_REVIEW"
            if percentages
            else "NOT_ESTABLISHED"
        ),
        "label_eligible": False,
        "limitation": (
            "A workbook statement is a retrieval signal, not an adjudicated stenosis label; side, timing, target vessel, and grade remain unresolved unless explicitly stated."
        ),
    }


def _historical_cabs(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "archive/full_dataset_artifacts/full_dataset_audit.csv"
    if not path.is_file():
        return {}
    result: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("type") != "cab_file":
                continue
            name = str(row["name"])
            result[Path(name).stem.casefold()] = {
                "cab_filename": name,
                "historical_size_bytes": int(row["size_bytes"]),
                "historical_inventory_only": True,
            }
    return result


def _candidate_score(signal: dict[str, Any], inventory_available: bool) -> int:
    terms = set(signal["direct_terms"])
    score = 0
    if terms.intersection({"stenose", "restenose"}):
        score += 10
    if terms.intersection({"occlusion", "thrombose"}):
        score += 7
    if terms.intersection({"carotide", "aci", "ica", "acc", "cca", "dissection"}):
        score += 4
    if signal["anatomical_target"] == "EXTERNAL_CAROTID_CANDIDATE":
        score -= 15
    if signal["timing_interpretation"] == "POST_OPERATIVE_EXPLICIT_TEXT":
        score -= 4
    if inventory_available:
        score += 2
    return score


def build_data_truth(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    excel_files = sorted((root / "excel").glob("*.xlsx"))
    if len(excel_files) != 1:
        raise DataTruthError(f"expected_one_workbook:found_{len(excel_files)}")
    metadata, rows = _load_workbook_rows(excel_files[0])
    coded_rows = [row for row in rows if row.get("CODES") is not None and str(row["CODES"]).strip()]
    by_code: dict[str, list[dict[str, Any]]] = {}
    for row in coded_rows:
        by_code.setdefault(str(row["CODES"]).strip().casefold(), []).append(row)

    manifest = json.loads((root / "reports/case_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise DataTruthError("case_manifest_not_list")
    mappings: list[dict[str, Any]] = []
    for case in manifest:
        code = str(case.get("clinical_code", "")).strip()
        matches = by_code.get(code.casefold(), [])
        mapping_status = "MATCHED_UNIQUE" if len(matches) == 1 else "UNRESOLVED"
        match = matches[0] if len(matches) == 1 else None
        signal = classify_signal(match) if match else None
        mappings.append(
            {
                "case_uid": case["case_uid"],
                "display_alias": case.get("display_alias"),
                "study_uid_fingerprint": _fingerprint(case.get("StudyInstanceUID"), "study"),
                "series_uid_fingerprint": _fingerprint(case.get("SeriesInstanceUID"), "series"),
                "source_sha256": case.get("nifti_sha256"),
                "codes": code or None,
                "excel_rows": [item["excel_row"] for item in matches],
                "patient_group_fingerprint": (
                    _fingerprint(match.get("Numéro"), "patient-group") if match else None
                ),
                "mapping_evidence": [
                    "manifest_clinical_code_exact_case_insensitive_excel_match",
                    "manifest_source_sha256",
                    "manifest_dicom_study_series_identity",
                    "local_cab_basename_matches_codes",
                ] if mapping_status == "MATCHED_UNIQUE" else [],
                "mapping_confidence": "HIGH" if mapping_status == "MATCHED_UNIQUE" else "UNRESOLVED",
                "mapping_status": mapping_status,
                "dataset_stenosis_class": "UNKNOWN",
                "stenosis_evidence": signal,
                "stenosis_conclusion": (
                    "No independent workbook evidence establishes no/low/moderate/severe stenosis or occlusion for this local case."
                    if not signal or signal["evidence_class"] != "EXPLICIT_CLINICAL_STATEMENT"
                    else "Workbook text contains a direct vascular statement, but it is not an adjudicated severity label."
                ),
            }
        )

    inventory = _historical_cabs(root)
    signals: list[dict[str, Any]] = []
    for row in coded_rows:
        signal = classify_signal(row)
        if signal is None:
            continue
        code = str(row["CODES"]).strip()
        historical = inventory.get(code.casefold())
        signals.append(
            {
                "excel_row": row["excel_row"],
                "codes": code,
                "patient_group_fingerprint": _fingerprint(row.get("Numéro"), "patient-group"),
                **signal,
                "historical_cab": historical,
            }
        )

    candidates = [
        signal
        for signal in signals
        if signal["evidence_class"] == "EXPLICIT_CLINICAL_STATEMENT"
        and set(signal["direct_terms"]).intersection(
            {"stenose", "restenose", "occlusion", "thrombose", "dissection"}
        )
    ]
    candidates.sort(
        key=lambda item: (
            -_candidate_score(item, item["historical_cab"] is not None),
            item["excel_row"],
        )
    )
    selected = []
    for candidate in candidates[:7]:
        score = _candidate_score(candidate, candidate["historical_cab"] is not None)
        selected.append(
            {
                "priority": "P1" if score >= 12 else ("P2" if score >= 6 else "P3"),
                "codes": candidate["codes"],
                "required_cab_filename": (
                    candidate["historical_cab"]["cab_filename"]
                    if candidate["historical_cab"]
                    else f"{candidate['codes']}.cab"
                ),
                "historical_inventory_status": (
                    "PRESENT_IN_2026_06_28_INVENTORY"
                    if candidate["historical_cab"]
                    else "NOT_FOUND_IN_RETAINED_HISTORICAL_INVENTORY"
                ),
                "reason_selected": candidate["text"],
                "expected_evidence_class": candidate["evidence_class"],
                "expected_severity_class": "UNKNOWN_REQUIRES_IMAGE_AND_SOURCE_ADJUDICATION",
                "anatomical_target": candidate["anatomical_target"],
                "timing_interpretation": candidate["timing_interpretation"],
                "clinical_evidence_source": f"Workbook TOUT row {candidate['excel_row']} free text",
                "limitations": [candidate["limitation"]],
            }
        )

    truth = {
        "schema_version": SCHEMA_VERSION,
        "classification": "SENSITIVE_LOCAL_DATA_TRUTH_DO_NOT_SHARE",
        "workbook": metadata,
        "coded_rows": len(coded_rows),
        "case_mappings": mappings,
        "clinical_signals": signals,
        "scientific_answer_current_case": {
            "case_uid": mappings[0]["case_uid"] if mappings else None,
            "answer": "UNKNOWN",
            "reason": (
                "Available independent dataset evidence does not establish that the technical pipeline case should have clinically meaningful stenosis."
            ),
            "algorithm_output_used_as_ground_truth": False,
        },
    }
    validation = {
        "schema_version": SCHEMA_VERSION,
        "classification": "SENSITIVE_MINIMAL_RETRIEVAL_PLAN_DO_NOT_SHARE",
        "selection_policy": (
            "Exact CODES with direct vascular free-text signals; target-vessel relevance, temporal ambiguity, and retained historical CAB inventory are reported separately. Keyword matches are not labels."
        ),
        "candidate_count": len(selected),
        "candidates": selected,
        "cohort_limitation": (
            "The workbook does not provide adjudicated bilateral NASCET/ECST severity labels. These examinations are retrieval candidates for expert review, not validated positive labels."
        ),
        "automatic_download_performed": False,
    }
    return truth, validation


def write_data_truth(root: Path) -> tuple[Path, Path]:
    truth, validation = build_data_truth(root)
    output_root = root / "artifacts_private/data_truth" / truth["workbook"]["workbook_sha256"]
    ensure_private_directory(output_root)
    truth_path = output_root / "data_truth_report.json"
    validation_path = output_root / "validation_candidates.json"
    truth_path.write_text(
        json.dumps(truth, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    make_private(truth_path)
    make_private(validation_path)
    return truth_path, validation_path
