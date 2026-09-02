from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from deepbridge.geometry_bundle import (
    create_geometry_runner_bundle,
    validate_geometry_notebook,
    validate_geometry_runner_zip,
)


def test_geometry_notebook_is_linear_unexecuted_and_batch_isolated() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "colab/deepbridge_geometry_vmtk.ipynb"
    validate_geometry_notebook(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 7
    assert all(cell["execution_count"] is None for cell in notebook["cells"])
    assert all(not cell["outputs"] for cell in notebook["cells"])
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "drive.mount" not in code
    assert "Processeur (CPU)" in code
    assert "TPU is not supported" in code
    assert "UPLOAD_CONTRACT_FAILED" in code
    assert "load_batch_manifest" in code
    assert "match_private_bundles" in code
    assert "BatchCheckpoint" in code
    assert "for case in BATCH_CASES" in code
    assert "VMTK_IMPORT_OK" in code
    assert "for side in ('left', 'right')" in code
    assert "'--side', side" in code
    assert "check=False" in code
    assert "stage_logs.json" in code
    assert "check=True" not in "".join(notebook["cells"][5]["source"])
    assert "deepbridge_carotid_private_artifacts_case_" in code
    assert "deepbridge_cuda_private_artifacts_case_" in code
    assert "GEOMETRY_BATCH_FINISHED_WITH_HONEST_STATUS" in code
    assert "case_root = OUTPUT_ROOT / case.case_uid" in code


def test_geometry_runner_zip_contains_only_reviewed_code(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "deepbridge_geometry_runner.zip"
    members = create_geometry_runner_bundle(root, output)
    validate_geometry_runner_zip(output, members)
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == members
        assert "config/batch_cases.json" in members
        assert "src/deepbridge/batch.py" in members
        assert not any(
            name.casefold().endswith((".nii", ".nii.gz", ".dcm", ".xlsx", ".vtp"))
            for name in archive.namelist()
        )


def test_geometry_runner_remains_directly_executable(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "deepbridge_geometry_runner.zip"
    create_geometry_runner_bundle(root, output)
    extracted = tmp_path / "runner"
    with zipfile.ZipFile(output) as archive:
        archive.extractall(extracted)
    completed = subprocess.run(
        [
            sys.executable,
            str(extracted / "src/deepbridge/geometry/vmtk_runner.py"),
            "--help",
        ],
        cwd=extracted,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--side {left,right,both}" in completed.stdout


def test_geometry_zip_validator_rejects_member_different_from_source(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "deepbridge_geometry_runner.zip"
    members = create_geometry_runner_bundle(root, output)
    payloads: dict[str, bytes] = {}
    with zipfile.ZipFile(output) as archive:
        payloads = {name: archive.read(name) for name in archive.namelist()}
    payloads[members[0]] = b"tampered"
    with zipfile.ZipFile(output, "w") as archive:
        for name in members:
            archive.writestr(name, payloads[name])
    with pytest.raises(ValueError, match="differs_from_source"):
        validate_geometry_runner_zip(output, members)
