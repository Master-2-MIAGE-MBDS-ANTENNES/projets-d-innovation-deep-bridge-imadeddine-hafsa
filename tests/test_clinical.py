from pathlib import Path

import openpyxl
import pytest

from deepbridge.clinical import build_clinical_summary, load_real_rows
from deepbridge.config import load_settings


def test_real_row_count_excludes_formatted_empty_rows(tmp_path: Path) -> None:
    path = tmp_path / "clinical.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Numéro", "Durée KOP", "patch = 1, eversion = 2", "CODES"])
    sheet.append([1, "2:00", 1, "case-a"])
    sheet.append([2, "#VALUE!", 2, None])
    sheet.append([None, None, None, None])
    sheet["A5"].number_format = "0"
    workbook.save(path)
    headers, rows, formatted_empty = load_real_rows(path)
    assert len(headers) == 4
    assert len(rows) == 2
    assert formatted_empty >= 1
    summary, _ = build_clinical_summary(path)
    assert summary["real_data_rows"] == 2
    assert summary["rows_with_codes"] == 1
    assert summary["duration_kop_error_cells"] == 1
    assert summary["patch_eversion"]["global"] == {"eversion_2": 1, "patch_1": 1}


def test_project_clinical_truth_regression() -> None:
    settings = load_settings()
    workbook = next(settings.path("excel_dir").glob("*.xlsx"), None)
    if workbook is None:
        pytest.skip("authorized clinical workbook is intentionally absent from a public clone")
    summary, _ = build_clinical_summary(workbook)
    assert summary["real_data_rows"] == 651
    assert summary["rows_with_codes"] == 150
    assert summary["duration_kop_error_cells"] == 57
    assert summary["patch_eversion"]["global"].get("other", 0) == 0
