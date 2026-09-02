from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Iterable

import openpyxl

from .config import Settings, ensure_private_directory, make_private


def is_present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def load_real_rows(excel_path: Path) -> tuple[list[str], list[dict[str, Any]], int]:
    workbook = openpyxl.load_workbook(excel_path, data_only=True, read_only=True)
    sheet = workbook.active
    raw_headers = next(sheet.iter_rows(max_row=1, values_only=True))
    headers = [str(value).strip() if value is not None else "" for value in raw_headers]
    rows: list[dict[str, Any]] = []
    formatted_empty_rows = 0
    for values in sheet.iter_rows(min_row=2, values_only=True):
        padded = list(values) + [None] * max(0, len(headers) - len(values))
        if not any(is_present(value) for value in padded[: len(headers)]):
            formatted_empty_rows += 1
            continue
        rows.append(dict(zip(headers, padded[: len(headers)], strict=True)))
    workbook.close()
    return headers, rows, formatted_empty_rows


def _find_header(headers: Iterable[str], *needles: str) -> str | None:
    folded = [(header, header.casefold()) for header in headers]
    for needle in needles:
        for header, value in folded:
            if needle.casefold() in value:
                return header
    return None


def _norm_category(value: Any) -> str:
    if not is_present(value):
        return "missing"
    text = str(value).strip().casefold()
    if text in {"0", "0.0", "non", "no", "n", "false", "faux"}:
        return "0"
    if text in {"1", "1.0", "oui", "yes", "y", "o", "true", "vrai"}:
        return "1"
    return "other"


def _patch_category(value: Any) -> str:
    if not is_present(value):
        return "missing"
    text = str(value).strip().casefold()
    if text in {"1", "1.0"}:
        return "patch_1"
    if text in {"2", "2.0"}:
        return "eversion_2"
    return "other"


def _count(values: Iterable[Any], normalizer) -> dict[str, int]:
    counts = Counter(normalizer(value) for value in values)
    return {key: counts[key] for key in sorted(counts)}


def _duplicate_group_count(values: Iterable[Any]) -> tuple[int, int]:
    normalized = [str(value).strip().casefold() for value in values if is_present(value)]
    counts = Counter(normalized)
    duplicate_groups = sum(1 for count in counts.values() if count > 1)
    duplicate_rows = sum(count - 1 for count in counts.values() if count > 1)
    return duplicate_groups, duplicate_rows


def build_clinical_summary(excel_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    headers, rows, formatted_empty = load_real_rows(excel_path)
    codes_col = _find_header(headers, "codes")
    duration_col = _find_header(headers, "durée kop", "duree kop")
    patch_col = _find_header(headers, "patch = 1")
    patient_col = _find_header(headers, "numéro", "numero")

    coded_rows = [row for row in rows if codes_col and is_present(row.get(codes_col))]
    duration_errors = sum(
        1
        for row in rows
        if duration_col
        and isinstance(row.get(duration_col), str)
        and str(row.get(duration_col)).strip().startswith("#")
    )

    code_groups, code_extra_rows = _duplicate_group_count(
        row.get(codes_col) for row in rows if codes_col
    )
    patient_groups, patient_extra_rows = _duplicate_group_count(
        row.get(patient_col) for row in rows if patient_col
    )

    candidate_needles = {
        "s_plus": ("s+",),
        "shunt": ("shunt",),
        "arterio": ("arterio",),
        "anomalie": ("anomalie",),
        "complication_n": ("cplction n", "complication n"),
        "ait_avc": ("ait/avc",),
        "complication_j30": ("cplication j30", "complication j30"),
        "hematomas": ("hématomes", "hematomes"),
    }
    cohort_counts: dict[str, Any] = {}
    for label, needles in candidate_needles.items():
        header = _find_header(headers, *needles)
        if header:
            cohort_counts[label] = {
                "column": header,
                "global": _count((row.get(header) for row in rows), _norm_category),
                "with_codes": _count((row.get(header) for row in coded_rows), _norm_category),
            }

    patch_counts = None
    if patch_col:
        patch_counts = {
            "column": patch_col,
            "encoding": {"1": "patch", "2": "eversion"},
            "global": _count((row.get(patch_col) for row in rows), _patch_category),
            "with_codes": _count((row.get(patch_col) for row in coded_rows), _patch_category),
        }

    summary = {
        "real_data_rows": len(rows),
        "formatted_empty_rows_excluded": formatted_empty,
        "rows_with_codes": len(coded_rows),
        "duration_kop_error_cells": duration_errors,
        "patch_eversion": patch_counts,
        "candidate_counts_by_cohort": cohort_counts,
        "duplicate_detection": {
            "clinical_code_duplicate_groups": code_groups,
            "clinical_code_extra_rows": code_extra_rows,
            "patient_number_candidate_duplicate_groups": patient_groups,
            "patient_number_candidate_extra_rows": patient_extra_rows,
            "split_policy": "patient-grouped; never split line by line",
        },
        "target_decision": "DEFERRED_MEDICAL_DEFINITION_REQUIRED",
    }
    return summary, rows


def write_clinical_summary(settings: Settings) -> dict[str, Any]:
    excel_files = sorted(settings.path("excel_dir").glob("*.xlsx"))
    if len(excel_files) != 1:
        raise RuntimeError(f"Expected exactly one clinical workbook, found {len(excel_files)}")
    summary, _rows = build_clinical_summary(excel_files[0])
    json_path = settings.path("clinical_json")
    md_path = settings.path("clinical_md")
    ensure_private_directory(json_path.parent)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    make_private(json_path)
    duplicate = summary["duplicate_detection"]
    patch = summary["patch_eversion"] or {}
    lines = [
        "# Vérité clinique minimale",
        "",
        f"- Lignes réelles : **{summary['real_data_rows']}**",
        f"- Lignes formatées mais vides exclues : **{summary['formatted_empty_rows_excluded']}**",
        f"- Lignes avec CODES : **{summary['rows_with_codes']}**",
        f"- Erreurs dans Durée KOP : **{summary['duration_kop_error_cells']}**",
        f"- Groupes CODES répétés : **{duplicate['clinical_code_duplicate_groups']}**",
        f"- Groupes patients potentiellement répétés : **{duplicate['patient_number_candidate_duplicate_groups']}**",
        "",
        "Patch/Eversion est traité comme une variable catégorielle (`1 = patch`, `2 = eversion`), jamais comme une cible binaire 0/1.",
        "",
        f"Comptages Patch/Eversion cohorte globale : `{patch.get('global', {})}`",
        f"Comptages Patch/Eversion cohorte CODES : `{patch.get('with_codes', {})}`",
        "",
        "Les statistiques globales et celles de la cohorte CODES restent séparées. La cible clinique est différée jusqu'à clarification médicale. Tout futur split doit être groupé par patient.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_private(md_path)
    return summary


def to_iso_date(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not is_present(value):
        return None
    text = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def delta_days(scan_date: str | None, intervention_date: str | None) -> int | None:
    if not scan_date or not intervention_date:
        return None
    return (date.fromisoformat(intervention_date) - date.fromisoformat(scan_date)).days

