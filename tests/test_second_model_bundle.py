from __future__ import annotations

import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest

from deepbridge.second_model_bundle import (
    create_second_model_runner_bundle,
    second_model_runner_files,
    validate_second_model_notebook,
    validate_second_model_runner_files,
    validate_second_model_runner_zip,
)


ROOT = Path(__file__).resolve().parents[1]


def test_second_model_notebook_is_linear_unexecuted_and_protected() -> None:
    notebook = ROOT / "colab/deepbridge_carotid_second_model.ipynb"
    validate_second_model_notebook(notebook)
    text = notebook.read_text(encoding="utf-8")
    assert "protected_constraints_text(PREINSTALL_STACK)" in text
    assert "require_non_mutating_pip_plan" in text
    assert "require_unchanged_stack" in text
    assert "load_batch_manifest" in text
    assert "match_source_files" in text
    assert "match_private_bundles" in text
    assert "BatchCheckpoint" in text
    assert "CAROTID_BATCH_FINISHED" in text
    assert "python -m venv" not in text
    assert "drive.mount" not in text


def test_second_model_extra_uses_modern_monai_without_torch_pin() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = pyproject["project"]["optional-dependencies"]["second-model"]
    assert "monai==1.6.0" in requirements
    assert not any(item.casefold().startswith("torch") for item in requirements)


def test_runner_file_list_contains_only_reviewed_code_and_text() -> None:
    members = validate_second_model_runner_files(
        ROOT, second_model_runner_files(ROOT)
    )
    assert "colab/deepbridge_carotid_second_model.ipynb" in members
    assert "src/deepbridge/segmentation/second_model/runner.py" in members
    assert "config/batch_cases.json" in members
    assert "src/deepbridge/batch.py" in members
    assert not any(
        name.casefold().endswith(
            (".nii", ".nii.gz", ".dcm", ".xlsx", ".cab", ".pth", ".png")
        )
        for name in members
    )


def test_runner_bundle_is_reproducible_and_contains_no_medical_payload(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    first_members = create_second_model_runner_bundle(ROOT, first)
    second_members = create_second_model_runner_bundle(ROOT, second)
    validate_second_model_runner_zip(first, first_members)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == first_members
        assert all(not info.is_dir() for info in archive.infolist())


def test_medical_extension_is_rejected_before_bundle_creation(tmp_path: Path) -> None:
    forbidden = tmp_path / "source.nii.gz"
    forbidden.write_bytes(b"not-medical")
    with pytest.raises(ValueError, match="forbidden_extension"):
        validate_second_model_runner_files(tmp_path, [forbidden])


def test_new_second_model_outputs_remain_ignored_by_default() -> None:
    for relative in (
        "deepbridge_second_model_runner.zip",
        "deepbridge_carotid_result_case_test.zip",
        "deepbridge_carotid_private_artifacts_case_test.zip",
        "second_model_results/private_case_test/masks/lumen.nii.gz",
    ):
        completed = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", relative],
            cwd=ROOT,
            check=False,
        )
        assert completed.returncode == 0, relative


def test_distributed_runner_uses_git_lfs() -> None:
    completed = subprocess.run(
        ["git", "check-attr", "filter", "--", "deepbridge_second_model_runner.zip"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "deepbridge_second_model_runner.zip: filter: lfs"
