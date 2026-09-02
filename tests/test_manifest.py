from pathlib import Path
from types import SimpleNamespace

from deepbridge import manifest as manifest_module
from deepbridge.manifest import _series_truth, sha256_file, stable_case_uid


def test_stable_case_uid_is_deterministic_and_pseudonymous() -> None:
    first = stable_case_uid("1.2.3", "4.5.6")
    second = stable_case_uid("1.2.3", "4.5.6")
    assert first == second
    assert first.startswith("case_")
    assert "1.2.3" not in first
    assert first != stable_case_uid("1.2.3", "4.5.7")


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"deepbridge")
    assert sha256_file(path) == "a09429c183702a129f7f65cd031d313be44c78022bee2c6d4ab5c8b039c8e4df"


def _fake_dicom_reader(path: Path, **_kwargs):
    series = path.parent.name
    return SimpleNamespace(
        StudyInstanceUID="1.2.3",
        SeriesInstanceUID=f"4.5.{series[-1]}",
        SOPInstanceUID=f"9.8.{series[-1]}.{path.stem[-1]}",
        StudyDate="20260101",
        Rows=512,
        Columns=512,
    )


def test_conversion_provenance_selects_unique_report_matching_series(
    tmp_path: Path, monkeypatch
) -> None:
    for series, count in (("series1", 3), ("series2", 4)):
        directory = tmp_path / series
        directory.mkdir()
        for index in range(count):
            (directory / f"slice{index}.dcm").write_bytes(f"{series}-{index}".encode())
    monkeypatch.setattr(manifest_module.pydicom, "dcmread", _fake_dicom_reader)
    truth = _series_truth(
        tmp_path, expected_slices=4, expected_dimensions=[512, 512, 4]
    )
    assert truth["conversion_provenance_status"] == "VERIFIED"
    assert truth["selected_dicom_count"] == 4
    assert truth["selected_series_source_sha256"]


def test_conversion_provenance_rejects_ambiguous_series(tmp_path: Path, monkeypatch) -> None:
    for series in ("series1", "series2"):
        directory = tmp_path / series
        directory.mkdir()
        for index in range(4):
            (directory / f"slice{index}.dcm").write_bytes(f"{series}-{index}".encode())
    monkeypatch.setattr(manifest_module.pydicom, "dcmread", _fake_dicom_reader)
    truth = _series_truth(
        tmp_path, expected_slices=4, expected_dimensions=[512, 512, 4]
    )
    assert truth["conversion_provenance_status"] == "AMBIGUOUS"
    assert truth["provenance_error"] == "conversion_series_candidates:2"
