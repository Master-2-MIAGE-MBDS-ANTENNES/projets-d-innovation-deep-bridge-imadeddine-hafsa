from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from deepbridge.batch import (
    BatchCheckpoint,
    BatchContractError,
    load_batch_manifest,
    match_private_bundles,
    match_source_files,
    preserve_incomplete_paths,
    safe_extract_zip,
    sha256_file,
)
from deepbridge.batch_ingest import BatchIngestError, _ensure_exact_zip_tree


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config/batch_cases.json"


def test_tracked_batch_manifest_is_an_unlinkable_synthetic_template() -> None:
    cases = load_batch_manifest(MANIFEST)
    assert [case.case_uid for case in cases] == ["case_00000000000000000000"]
    assert cases[0].source_sha256 == "0" * 64
    assert all(case.status == "PENDING" for case in cases)
    assert all("patient" not in case.display_alias.casefold() for case in cases)


def test_sources_are_matched_by_sha_not_upload_order(tmp_path: Path) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for index, item in enumerate(payload["cases"]):
        path = tmp_path / f"upload_{index}.nii.gz"
        path.write_bytes(f"source-{index}".encode())
        digest = sha256_file(path)
        item["source_sha256"] = digest
        item["expected_provenance_identity"]["source_sha256"] = digest
    manifest = tmp_path / "batch.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    cases = load_batch_manifest(manifest)
    paths = list(reversed(sorted(tmp_path.glob("upload_*.nii.gz"))))
    matched = match_source_files(paths, cases)
    assert matched[cases[0].case_uid].name == "upload_0.nii.gz"


def test_source_mismatch_blocks_entire_association(tmp_path: Path) -> None:
    cases = load_batch_manifest(MANIFEST)
    files = []
    for index in range(len(cases)):
        path = tmp_path / f"wrong_{index}.nii.gz"
        path.write_bytes(f"wrong-{index}".encode())
        files.append(path)
    with pytest.raises(BatchContractError, match="batch_source_identity_mismatch"):
        match_source_files(files, cases)


def _private_bundle(path: Path, case_uid: str, source_sha256: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "provenance_manifest.json",
            json.dumps(
                {
                    "case_uid": case_uid,
                    "source_fingerprint": {"sha256": source_sha256},
                }
            ),
        )


def test_private_bundles_are_associated_by_internal_provenance(tmp_path: Path) -> None:
    cases = load_batch_manifest(MANIFEST)
    paths = []
    for case in reversed(cases):
        path = tmp_path / f"deepbridge_cuda_private_artifacts_{case.case_uid}.zip"
        _private_bundle(path, case.case_uid, case.source_sha256)
        paths.append(path)
    matched = match_private_bundles(
        paths,
        cases,
        filename_prefix="deepbridge_cuda_private_artifacts_",
    )
    assert set(matched) == {case.case_uid for case in cases}


def test_cross_case_private_bundle_is_rejected(tmp_path: Path) -> None:
    cases = load_batch_manifest(MANIFEST)
    paths = []
    for case in cases:
        path = tmp_path / f"deepbridge_cuda_private_artifacts_{case.case_uid}.zip"
        _private_bundle(path, case.case_uid, "f" * 64)
        paths.append(path)
    with pytest.raises(BatchContractError, match="batch_private_case_source_mismatch"):
        match_private_bundles(
            paths,
            cases,
            filename_prefix="deepbridge_cuda_private_artifacts_",
        )


def test_checkpoint_skips_only_unchanged_validated_artifacts(tmp_path: Path) -> None:
    cases = load_batch_manifest(MANIFEST)
    checkpoint = BatchCheckpoint(tmp_path / "checkpoint.json", "totalseg", cases)
    artifact = tmp_path / "result.zip"
    artifact.write_bytes(b"verified")
    checkpoint.mark(cases[0].case_uid, "PASS", artifacts=[artifact])
    assert checkpoint.can_skip(cases[0].case_uid) is True
    artifact.write_bytes(b"changed")
    assert checkpoint.can_skip(cases[0].case_uid) is False


def test_checkpoint_refuses_pass_with_missing_artifact(tmp_path: Path) -> None:
    cases = load_batch_manifest(MANIFEST)
    checkpoint = BatchCheckpoint(tmp_path / "checkpoint.json", "totalseg", cases)
    present = tmp_path / "present.zip"
    present.write_bytes(b"present")
    with pytest.raises(BatchContractError, match="pass_artifact_missing"):
        checkpoint.mark(
            cases[0].case_uid,
            "PASS",
            artifacts=[present, tmp_path / "missing.zip"],
        )


def test_safe_extract_rejects_normalized_member_collision(tmp_path: Path) -> None:
    bundle = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("same/file.txt", "first")
        archive.writestr("same/./file.txt", "second")
    with pytest.raises(BatchContractError, match="batch_zip_member_unsafe"):
        safe_extract_zip(bundle, tmp_path / "output")


def test_incomplete_outputs_are_preserved_without_overwrite(tmp_path: Path) -> None:
    case = load_batch_manifest(MANIFEST)[0]
    partial = tmp_path / "partial.zip"
    partial.write_bytes(b"partial")
    preserved = preserve_incomplete_paths(
        [partial], quarantine_root=tmp_path / "preserved", case_uid=case.case_uid
    )
    assert not partial.exists()
    assert len(preserved) == 1 and preserved[0].read_bytes() == b"partial"


def test_exact_zip_tree_is_idempotent_and_refuses_conflict(tmp_path: Path) -> None:
    bundle = tmp_path / "reviewed.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("result.json", '{"status":"PASS"}\n')
    destination = tmp_path / "immutable"
    _ensure_exact_zip_tree(bundle, destination)
    _ensure_exact_zip_tree(bundle, destination)
    (destination / "result.json").write_text("changed\n", encoding="utf-8")
    with pytest.raises(BatchIngestError, match="existing_extracted_result_conflict"):
        _ensure_exact_zip_tree(bundle, destination)


def test_batch_ingest_cli_is_explicitly_without_inference() -> None:
    source = (ROOT / "src/deepbridge/batch_ingest.py").read_text(encoding="utf-8")
    assert "run_cuda_case_benchmark" not in source
    assert "run_second_model(" not in source
    assert "run_geometry(" not in source
    assert "complete_imported_geometry(" in source


@pytest.mark.parametrize(
    "notebook_name,finish_marker",
    [
        ("deepbridge_totalseg_cuda.ipynb", "TOTALSEG_BATCH_FINISHED"),
        ("deepbridge_carotid_second_model.ipynb", "CAROTID_BATCH_FINISHED"),
        (
            "deepbridge_geometry_vmtk.ipynb",
            "GEOMETRY_BATCH_FINISHED_WITH_HONEST_STATUS",
        ),
    ],
)
def test_batch_notebooks_are_unexecuted_and_do_not_embed_first_case(
    notebook_name: str, finish_marker: str
) -> None:
    notebook = json.loads((ROOT / "colab" / notebook_name).read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 7
    assert all(cell["execution_count"] is None for cell in notebook["cells"])
    assert all(not cell["outputs"] for cell in notebook["cells"])
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert finish_marker in code
    assert "case_11111111111111111111" not in code
    assert "drive.mount" not in code
    assert "python -m venv" not in code


@pytest.mark.parametrize(
    "path",
    [
        "deepbridge_carotid_private_artifacts_case_test/masks/lumen.nii.gz",
        "deepbridge_geometry_private_artifacts_case_test/left/surface_raw.vtp",
        "checkpoint.pth",
        "deepbridge_geometry_batch_checkpoint.json",
    ],
)
def test_private_batch_artifacts_are_git_ignored(path: str) -> None:
    completed = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=ROOT, check=False
    )
    assert completed.returncode == 0, path
