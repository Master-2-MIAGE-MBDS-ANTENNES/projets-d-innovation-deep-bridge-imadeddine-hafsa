from __future__ import annotations

import csv
import json
from pathlib import Path

import openpyxl

from deepbridge.data_truth import build_data_truth, classify_signal


def _fixture(root: Path) -> None:
    (root / "excel").mkdir()
    (root / "reports").mkdir()
    (root / "archive/full_dataset_artifacts").mkdir(parents=True)
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "TOUT"
    sheet.append(
        [
            "Numéro",
            "Anomalie",
            "Anomalie comm",
            "commentaires",
            "Arterio",
            "AIT/AVC",
            "S+",
            "cplction N (stroke + periph)",
            "cplction C",
            "cplication J30",
            "CODES",
        ]
    )
    sheet.append([11, None, None, "AIT", None, 0, 1, None, None, None, "CASE_A"])
    sheet.append([12, None, None, "sténose ACI droite 80 %", 1, None, None, None, None, None, "CASE_B"])
    workbook.save(root / "excel/clinical.xlsx")

    manifest = [
        {
            "case_uid": "case_one",
            "display_alias": "temporary_alias",
            "clinical_code": "case_a",
            "StudyInstanceUID": "1.2.3.4",
            "SeriesInstanceUID": "1.2.3.4.5",
            "nifti_sha256": "a" * 64,
        }
    ]
    (root / "reports/case_manifest.json").write_text(json.dumps(manifest))
    with (root / "archive/full_dataset_artifacts/full_dataset_audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["name", "type", "size_bytes", "size_human", "dcm_count", "extracted"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "name": "CASE_B.cab",
                "type": "cab_file",
                "size_bytes": 123,
                "size_human": "123 B",
                "dcm_count": 0,
                "extracted": "Non",
            }
        )


def test_data_truth_maps_by_code_and_never_uses_algorithm_as_ground_truth(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path)
    truth, validation = build_data_truth(tmp_path)
    mapping = truth["case_mappings"][0]
    assert mapping["mapping_status"] == "MATCHED_UNIQUE"
    assert mapping["mapping_confidence"] == "HIGH"
    assert mapping["excel_rows"] == [2]
    assert mapping["dataset_stenosis_class"] == "UNKNOWN"
    assert mapping["stenosis_evidence"]["evidence_class"] == "WEAK_INDIRECT_SIGNAL"
    assert truth["scientific_answer_current_case"]["answer"] == "UNKNOWN"
    assert truth["scientific_answer_current_case"]["algorithm_output_used_as_ground_truth"] is False
    serialized = json.dumps(truth)
    assert "1.2.3.4" not in serialized
    assert mapping["study_uid_fingerprint"]
    assert mapping["series_uid_fingerprint"]

    candidate = validation["candidates"][0]
    assert candidate["codes"] == "CASE_B"
    assert candidate["required_cab_filename"] == "CASE_B.cab"
    assert candidate["expected_evidence_class"] == "EXPLICIT_CLINICAL_STATEMENT"
    assert candidate["expected_severity_class"] == "UNKNOWN_REQUIRES_IMAGE_AND_SOURCE_ADJUDICATION"
    assert validation["automatic_download_performed"] is False


def test_signal_classification_distinguishes_direct_from_ambiguous() -> None:
    direct = classify_signal(
        {"Anomalie": None, "Anomalie comm": None, "commentaires": "sténose ACI gauche 72 %"}
    )
    assert direct is not None
    assert direct["evidence_class"] == "EXPLICIT_CLINICAL_STATEMENT"
    assert direct["percentage_values"] == [72.0]
    assert direct["label_eligible"] is False

    ambiguous = classify_signal(
        {"Anomalie": None, "Anomalie comm": None, "commentaires": "AIT"}
    )
    assert ambiguous is not None
    assert ambiguous["evidence_class"] == "WEAK_INDIRECT_SIGNAL"
    assert ambiguous["severity_interpretation"] == "NOT_ESTABLISHED"
