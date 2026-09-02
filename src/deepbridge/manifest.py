from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import pydicom

from .clinical import delta_days, is_present, load_real_rows, to_iso_date
from .config import Settings, ensure_private_directory, make_private


def stable_case_uid(study_uid: str, series_uid: str) -> str:
    if not study_uid or not series_uid:
        raise ValueError("StudyInstanceUID and SeriesInstanceUID are required")
    digest = hashlib.sha256(f"{study_uid}|{series_uid}".encode("utf-8")).hexdigest()
    return f"case_{digest[:20]}"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_code(value: Any) -> str:
    if not is_present(value):
        return ""
    text = str(value).strip()
    if text.casefold().endswith(".cab"):
        text = text[:-4]
    return text.casefold()


def _read_conversion_mapping(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _source_series_fingerprint(study_dir: Path, files: list[Path]) -> str:
    """Hash the exact selected source files and their relative ordering."""
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(study_dir)).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _parse_dimensions(text: str) -> list[int]:
    values = [value.strip() for value in text.lower().split("x")]
    try:
        return [int(value) for value in values if value]
    except ValueError:
        return []


def _parse_spacing(text: str) -> list[float]:
    values = [value.strip() for value in text.lower().split("x")]
    try:
        return [float(value) for value in values if value]
    except ValueError:
        return []


def _series_truth(
    study_dir: Path,
    *,
    expected_slices: int = 0,
    expected_dimensions: list[int] | None = None,
) -> dict[str, Any]:
    series_files: dict[tuple[str, str], list[Path]] = defaultdict(list)
    study_dates: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    matrix_sizes: dict[tuple[str, str], Counter[tuple[int, int]]] = defaultdict(Counter)
    sop_uids: dict[tuple[str, str], set[str]] = defaultdict(set)
    unreadable = 0
    tags = [
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "StudyDate",
        "Rows",
        "Columns",
    ]
    for path in sorted(study_dir.rglob("*.dcm")):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags, force=True)
            study_uid = str(getattr(ds, "StudyInstanceUID", "") or "")
            series_uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
            if not study_uid or not series_uid:
                unreadable += 1
                continue
            key = (study_uid, series_uid)
            series_files[key].append(path)
            rows = int(getattr(ds, "Rows", 0) or 0)
            columns = int(getattr(ds, "Columns", 0) or 0)
            if rows and columns:
                matrix_sizes[key][(columns, rows)] += 1
            sop_uid = str(getattr(ds, "SOPInstanceUID", "") or "")
            if sop_uid:
                sop_uids[key].add(sop_uid)
            scan_date = str(getattr(ds, "StudyDate", "") or "")
            if scan_date:
                study_dates[key][scan_date] += 1
        except Exception:
            unreadable += 1
    if not series_files:
        raise RuntimeError(f"No readable DICOM series in {study_dir}")
    expected_xy = tuple((expected_dimensions or [])[:2])
    candidates: list[tuple[tuple[str, str], list[Path]]] = []
    for key, files in series_files.items():
        count_matches = not expected_slices or len(files) == expected_slices
        common_matrix = matrix_sizes[key].most_common(1)
        matrix_matches = (
            not expected_xy
            or (common_matrix and common_matrix[0][0] == expected_xy)
        )
        if count_matches and matrix_matches:
            candidates.append((key, files))
    if len(candidates) != 1:
        return {
            "conversion_provenance_status": "AMBIGUOUS",
            "provenance_error": f"conversion_series_candidates:{len(candidates)}",
            "series_count": len(series_files),
            "unreadable_dicom_count": unreadable,
        }
    selected_key, selected_files = candidates[0]
    if len(sop_uids[selected_key]) != len(selected_files):
        return {
            "conversion_provenance_status": "AMBIGUOUS",
            "provenance_error": "selected_series_sop_instance_coverage_invalid",
            "series_count": len(series_files),
            "unreadable_dicom_count": unreadable,
        }
    raw_date = study_dates[selected_key].most_common(1)[0][0] if study_dates[selected_key] else ""
    return {
        "conversion_provenance_status": "VERIFIED",
        "provenance_error": "",
        "study_uid": selected_key[0],
        "series_uid": selected_key[1],
        "scan_date": to_iso_date(raw_date),
        "selected_dicom_count": len(selected_files),
        "selected_series_source_sha256": _source_series_fingerprint(study_dir, selected_files),
        "unique_sop_instance_count": len(sop_uids[selected_key]),
        "series_count": len(series_files),
        "unreadable_dicom_count": unreadable,
    }


def _clinical_index(excel_path: Path) -> tuple[dict[str, list[dict[str, Any]]], str | None]:
    headers, rows, _formatted_empty = load_real_rows(excel_path)
    codes_col = next((header for header in headers if "codes" in header.casefold()), None)
    intervention_col = next((header for header in headers if header.strip().casefold() == "di"), None)
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if codes_col:
        for row in rows:
            code = normalize_code(row.get(codes_col))
            if code:
                index[code].append(row)
    return index, intervention_col


def build_manifest(settings: Settings) -> list[dict[str, Any]]:
    conversion_rows = _read_conversion_mapping(settings.path("conversion_report"))
    excel_files = sorted(settings.path("excel_dir").glob("*.xlsx"))
    if len(excel_files) != 1:
        raise RuntimeError(f"Expected exactly one clinical workbook, found {len(excel_files)}")
    clinical_index, intervention_col = _clinical_index(excel_files[0])
    records: list[dict[str, Any]] = []
    for conversion in conversion_rows:
        alias = conversion["patient_id"]
        source_folder = conversion["extracted_folder"]
        nifti_path = settings.root / conversion["nifti_path"]
        study_dir = settings.path("dicom_dir") / source_folder
        warnings: list[str] = []
        if not study_dir.is_dir():
            raise RuntimeError(f"Missing source DICOM folder for {alias}")
        if not nifti_path.is_file():
            raise RuntimeError(f"Missing NIfTI for {alias}")
        expected_slices = int(conversion.get("series_slices") or 0)
        expected_dimensions = _parse_dimensions(conversion.get("image_size", ""))
        expected_spacing = _parse_spacing(conversion.get("image_spacing", ""))
        truth = _series_truth(
            study_dir,
            expected_slices=expected_slices,
            expected_dimensions=expected_dimensions,
        )
        image = nib.load(str(nifti_path))
        dimensions = [int(value) for value in image.shape[:3]]
        spacing = [round(float(value), 6) for value in image.header.get_zooms()[:3]]
        conversion_provenance_status = truth["conversion_provenance_status"]
        if conversion.get("conversion_status") != "SUCCESS":
            conversion_provenance_status = "AMBIGUOUS"
            warnings.append("conversion_report_not_success")
        if conversion_provenance_status != "VERIFIED":
            warnings.append(truth.get("provenance_error", "conversion_provenance_ambiguous"))
        if any(value <= 0 for value in dimensions) or any(value <= 0 for value in spacing):
            qc_status = "FAIL"
            warnings.append("invalid_nifti_geometry")
        else:
            qc_status = "PASS"
        if expected_dimensions and dimensions != expected_dimensions:
            qc_status = "FAIL"
            conversion_provenance_status = "AMBIGUOUS"
            warnings.append("nifti_dimensions_do_not_match_conversion_report")
        if len(expected_spacing) == 3 and not all(
            abs(actual - expected) <= 1e-3
            for actual, expected in zip(spacing, expected_spacing, strict=True)
        ):
            qc_status = "FAIL"
            conversion_provenance_status = "AMBIGUOUS"
            warnings.append("nifti_spacing_does_not_match_conversion_report")
        if truth["series_count"] > 1:
            warnings.append(f"multiple_dicom_series:{truth['series_count']}")
        if truth["unreadable_dicom_count"]:
            warnings.append(f"unreadable_dicom:{truth['unreadable_dicom_count']}")
        if (
            expected_slices
            and truth.get("selected_dicom_count", 0) != expected_slices
        ):
            qc_status = "FAIL"
            conversion_provenance_status = "AMBIGUOUS"
            warnings.append(
                f"series_count_mismatch:{truth.get('selected_dicom_count', 0)}!={expected_slices}"
            )
        if expected_slices and dimensions[2] != expected_slices:
            qc_status = "FAIL"
            conversion_provenance_status = "AMBIGUOUS"
            warnings.append(f"nifti_slice_count_mismatch:{dimensions[2]}!={expected_slices}")
        if conversion_provenance_status != "VERIFIED":
            qc_status = "FAIL"

        matches = clinical_index.get(normalize_code(source_folder), [])
        if len(matches) == 1:
            mapping_status = "MATCHED_UNIQUE"
            clinical_code = source_folder
            intervention_date = to_iso_date(matches[0].get(intervention_col)) if intervention_col else None
        elif not matches:
            mapping_status = "NOT_FOUND"
            clinical_code = None
            intervention_date = None
            warnings.append("clinical_mapping_not_found")
        else:
            mapping_status = "AMBIGUOUS"
            clinical_code = source_folder
            intervention_date = None
            warnings.append(f"clinical_mapping_ambiguous:{len(matches)}")

        if conversion_provenance_status == "VERIFIED":
            case_uid = stable_case_uid(truth["study_uid"], truth["series_uid"])
        else:
            digest = hashlib.sha256(source_folder.encode("utf-8")).hexdigest()
            case_uid = f"case_unverified_{digest[:20]}"
        nifti_sha256 = sha256_file(nifti_path)
        records.append(
            {
                "case_uid": case_uid,
                "display_alias": alias,
                "clinical_code": clinical_code,
                "StudyInstanceUID": truth.get("study_uid", ""),
                "SeriesInstanceUID": truth.get("series_uid", ""),
                "source_folder": str(study_dir.relative_to(settings.root)),
                "nifti_path": str(nifti_path.relative_to(settings.root)),
                "nifti_sha256": nifti_sha256,
                "dimensions": dimensions,
                "spacing": spacing,
                "scan_date": truth.get("scan_date"),
                "intervention_date": intervention_date,
                "delta_days": delta_days(truth.get("scan_date"), intervention_date),
                "mapping_status": mapping_status,
                "qc_status": qc_status,
                "conversion_provenance_status": conversion_provenance_status,
                "conversion_provenance": {
                    "selected_study_uid": truth.get("study_uid", ""),
                    "selected_series_uid": truth.get("series_uid", ""),
                    "selected_dicom_count": truth.get("selected_dicom_count", 0),
                    "selected_series_source_sha256": truth.get(
                        "selected_series_source_sha256", ""
                    ),
                    "nifti_sha256": nifti_sha256,
                    "selection_evidence": "legacy_report_unique_series_count_matrix_match",
                },
                "warnings": sorted(warnings),
            }
        )
    case_uids = [record["case_uid"] for record in records]
    if len(case_uids) != len(set(case_uids)):
        raise RuntimeError("case_uid collision detected")
    return sorted(records, key=lambda record: record["case_uid"])


def write_manifest(settings: Settings, records: list[dict[str, Any]]) -> None:
    json_path = settings.path("manifest_json")
    csv_path = settings.path("manifest_csv")
    ensure_private_directory(json_path.parent)
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    make_private(json_path)
    flat_records = []
    for record in records:
        row = dict(record)
        row["dimensions"] = "x".join(map(str, record["dimensions"]))
        row["spacing"] = "x".join(map(str, record["spacing"]))
        row["conversion_provenance"] = json.dumps(
            record.get("conversion_provenance", {}), sort_keys=True
        )
        row["warnings"] = "|".join(record["warnings"])
        flat_records.append(row)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_records[0]))
        writer.writeheader()
        writer.writerows(flat_records)
    make_private(csv_path)


def load_manifest(settings: Settings) -> list[dict[str, Any]]:
    return json.loads(settings.path("manifest_json").read_text(encoding="utf-8"))
