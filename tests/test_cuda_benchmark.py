from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import zipfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from packaging.requirements import Requirement
from packaging.version import Version

import deepbridge.cuda_benchmark as cuda_benchmark
import deepbridge.cuda_artifacts as cuda_artifacts
from deepbridge.colab_compat import (
    ColabCompatibilityError,
    build_constrained_pip_commands,
    protected_constraints_text,
    require_non_mutating_pip_plan,
    require_unchanged_stack,
    validate_colab_stack,
)
from deepbridge.cuda_artifacts import (
    EXPECTED_STRUCTURES,
    PRIVATE_CLASSIFICATION,
    verify_private_artifact_bundle,
    verify_sanitized_result_bundle,
    write_private_artifact_bundle,
)
from deepbridge.cuda_benchmark import (
    CudaBenchmarkRefused,
    build_sanitized_case_result,
    choose_case_verdict,
    validate_cuda_result_payload,
    write_cuda_result_bundle,
    _validate_source,
)
from deepbridge.cuda_bundle import (
    cuda_runner_files,
    validate_cuda_runner_files,
    validate_notebook_structure,
)
from deepbridge.segmentation.contracts import InferenceResult, MaskQCResult
from deepbridge.segmentation.reporting import TASK_CONTRACT


SYNTHETIC_CASE_UID = "case_00000000000000000000"


def _inference(
    task: str,
    *,
    return_code: int = 0,
    provenance: str = "VERIFIED",
    failure_category: str = "",
    resolution_mode: str = "native",
) -> InferenceResult:
    classes = list(TASK_CONTRACT[task])
    provenance_fields = {
        "source_nifti_sha256": "a" * 64,
        "totalsegmentator_version": "2.18.0",
        "command": ["TotalSegmentator", "--task", task],
        "run_config": {
            "task": task,
            "classes": classes,
            "device_policy": "auto",
            "device": "gpu",
            "resolution_mode": resolution_mode,
            "nr_thr_saving": 1,
            "resampling_order": 1,
            "higher_order_resampling": True,
            "robust_crop": True,
            "force_split": False,
        },
        "started_at_utc": "start",
        "completed_at_utc": "complete",
        "mask_sha256": {name: "b" * 64 for name in classes},
        "native_report_path": "private-report",
    } if provenance == "VERIFIED" else {}
    return InferenceResult(
        case_uid=SYNTHETIC_CASE_UID,
        task=task,
        requested_classes=classes,
        device_requested="auto",
        device_used="gpu",
        duration_seconds=1.0,
        return_code=return_code,
        output_dir="private-output",
        log_path="private-log",
        resolution_mode=resolution_mode,
        provenance_status=provenance,
        failure_category=failure_category,
        **provenance_fields,
    )


def _all_inference() -> list[InferenceResult]:
    return [_inference(task) for task in TASK_CONTRACT]


def _qc(structure: str, *, geometry_eligible: bool = True) -> MaskQCResult:
    technical = "PASS" if geometry_eligible else "WARN"
    return MaskQCResult(
        case_uid=SYNTHETIC_CASE_UID,
        structure=structure,
        technical_qc=technical,
        mask_exists=True,
        non_empty=True,
        voxel_count=10,
        volume_mm3=10.0,
        connected_components=1,
        largest_component_fraction=1.0,
        bounding_box="1:2;1:2;1:2",
        geometry_matches_source=True,
        mask_values_finite=True,
        data_is_binary=True,
        source_values_finite=True,
        laterality_plausible=True,
        provenance_status="VERIFIED",
        localization_eligible=True,
        geometry_eligible=geometry_eligible,
        warnings=[] if geometry_eligible else ["fragmented"],
    )


def _all_qc() -> list[MaskQCResult]:
    return [_qc(structure) for classes in TASK_CONTRACT.values() for structure in classes]


def _fingerprint() -> dict:
    return {
        "python": {"version": "3.12.13"},
        "deepbridge_version": "0.1.0",
        "totalsegmentator": {
            "package_version": "2.18.0",
            "cli_version": "2.18.0",
            "capabilities": {
                "flags": {
                    "roi_subset": True,
                    "robust_crop": True,
                    "report": True,
                    "nr_thr_saving": True,
                    "higher_order_resampling": True,
                },
                "class_contract": {
                    task: list(classes) for task, classes in TASK_CONTRACT.items()
                },
            },
        },
        "torch": {
            "version": "2.13.0",
            "cuda_runtime_version": "13.0",
            "cuda_available": True,
            "cuda_device_count": 1,
            "cuda_devices": [
                {
                    "index": 0,
                    "name": "Synthetic NVIDIA GPU",
                    "total_memory_bytes": 24 * 1024**3,
                    "runtime_free_memory_bytes": 23 * 1024**3,
                    "runtime_total_memory_bytes": 24 * 1024**3,
                    "compute_capability": [9, 0],
                }
            ],
        },
        "platform": {
            "system": "Linux",
            "machine": "x86_64",
            "cpu_count": 8,
            "ram_bytes": 32 * 1024**3,
        },
        "disk": {"total_bytes": 100 * 1024**3, "free_bytes": 80 * 1024**3},
    }


def _private_fixture(tmp_path: Path) -> tuple[SimpleNamespace, Path, list[InferenceResult]]:
    source_path = tmp_path / "authorized_input.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4)),
        source_path,
    )
    inference = _all_inference()
    for result in inference:
        output_dir = tmp_path / "artifacts" / result.task
        output_dir.mkdir(parents=True)
        hashes = {}
        for structure in TASK_CONTRACT[result.task]:
            mask = np.zeros((8, 8, 8), dtype=np.uint8)
            mask[2:5, 3:5, 1:7] = 1
            mask_path = output_dir / f"{structure}.nii.gz"
            nib.save(nib.Nifti1Image(mask, np.eye(4)), mask_path)
            hashes[structure] = sha256(mask_path.read_bytes()).hexdigest()
        report_path = tmp_path / "native" / f"{result.task}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "task": result.task,
                    "input": str(source_path),
                    "output": str(output_dir),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result.output_dir = str(output_dir.relative_to(tmp_path))
        result.native_report_path = str(report_path.relative_to(tmp_path))
        result.mask_sha256 = hashes
    return SimpleNamespace(root=tmp_path), source_path, inference


def test_case_go_requires_all_four_geometry_eligible() -> None:
    decision = choose_case_verdict(
        SYNTHETIC_CASE_UID, _all_inference(), _all_qc()
    )
    assert decision.case_verdict == "GO_GEOMETRY_CASE"


def test_case_needs_second_model_only_after_complete_native_inference() -> None:
    qc = _all_qc()
    qc[0] = _qc(qc[0].structure, geometry_eligible=False)
    decision = choose_case_verdict(SYNTHETIC_CASE_UID, _all_inference(), qc)
    assert decision.case_verdict == "NEED_SECOND_MODEL"


def test_case_resource_failure_stays_retry() -> None:
    inference = _all_inference()
    inference[0] = _inference(
        "total",
        return_code=75,
        provenance="INCOMPLETE",
        failure_category="resources",
    )
    decision = choose_case_verdict(SYNTHETIC_CASE_UID, inference, _all_qc())
    assert decision.case_verdict == "RETRY_TOTALSEG_CAPABLE_DEVICE"


def test_case_non_native_result_stays_retry() -> None:
    inference = _all_inference()
    inference[0] = _inference("total", resolution_mode="fast")
    decision = choose_case_verdict(SYNTHETIC_CASE_UID, inference, _all_qc())
    assert decision.case_verdict == "RETRY_TOTALSEG_CAPABLE_DEVICE"


def test_sanitized_cuda_result_contains_no_private_paths() -> None:
    decision = choose_case_verdict(
        SYNTHETIC_CASE_UID, _all_inference(), _all_qc()
    )
    runtime, result = build_sanitized_case_result(
        case_uid=SYNTHETIC_CASE_UID,
        source_sha256="a" * 64,
        dimensions=[10, 11, 12],
        spacing=[0.5, 0.5, 0.6],
        fingerprint=_fingerprint(),
        inference=_all_inference(),
        qc=_all_qc(),
        decision=decision,
    )
    validate_cuda_result_payload(runtime)
    validate_cuda_result_payload(result)
    serialized = json.dumps(result)
    assert "private-output" not in serialized
    assert "private-log" not in serialized
    assert "private-report" not in serialized
    assert result["global_three_case_verdict_changed"] is False


def test_source_checksum_mismatch_refuses_before_nifti_load(tmp_path: Path) -> None:
    source = tmp_path / "input.nii.gz"
    source.write_bytes(b"not a medical payload")
    with pytest.raises(CudaBenchmarkRefused, match="source_sha256_mismatch"):
        _validate_source(source, "b" * 64)


def test_cuda_runtime_refuses_when_auto_cannot_select_gpu(monkeypatch) -> None:
    fingerprint = _fingerprint()
    fingerprint["torch"]["cuda_available"] = False
    fingerprint["torch"]["cuda_device_count"] = 0
    fingerprint["torch"]["cuda_devices"] = []
    monkeypatch.setattr(
        cuda_benchmark, "collect_runtime_fingerprint", lambda _settings: fingerprint
    )
    settings = SimpleNamespace(segmentation={"resolution_mode": "native"})
    with pytest.raises(CudaBenchmarkRefused, match="cuda_gpu_required"):
        cuda_benchmark._assert_cuda_runtime(settings)


def test_cuda_runtime_refuses_non_native_configuration(monkeypatch) -> None:
    fingerprint = _fingerprint()
    monkeypatch.setattr(
        cuda_benchmark, "collect_runtime_fingerprint", lambda _settings: fingerprint
    )
    settings = SimpleNamespace(segmentation={"resolution_mode": "fast"})
    with pytest.raises(CudaBenchmarkRefused, match="requires_native_resolution"):
        cuda_benchmark._assert_cuda_runtime(settings)


def test_notebook_and_code_bundle_structure_are_sanitized() -> None:
    root = Path(__file__).resolve().parents[1]
    notebook = root / "colab/deepbridge_totalseg_cuda.ipynb"
    validate_notebook_structure(notebook)
    notebook_text = notebook.read_text(encoding="utf-8")
    assert "load_batch_manifest" in notebook_text
    assert "match_source_files" in notebook_text
    assert "BatchCheckpoint" in notebook_text
    assert "TOTALSEG_BATCH_FINISHED" in notebook_text
    members = validate_cuda_runner_files(root, cuda_runner_files(root))
    assert "pyproject.toml" in members
    assert "colab/deepbridge_totalseg_cuda.ipynb" in members
    assert "scripts/run_cuda_benchmark.sh" in members
    assert not any(
        member.lower().endswith((".nii", ".nii.gz", ".dcm", ".xlsx", ".cab"))
        for member in members
    )


def test_segmentation_extra_does_not_pin_or_replace_torch() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    segmentation = pyproject["project"]["optional-dependencies"]["segmentation"]
    dependencies = pyproject["project"]["dependencies"]
    assert "TotalSegmentator==2.18.0" in segmentation
    assert not any(item.lower().startswith("torch") for item in segmentation)
    assert "numpy>=1.26,<3" in dependencies
    assert "scipy>=1.13,<2" in dependencies
    assert not any(item.startswith("numpy==") for item in dependencies)
    assert not any(item.startswith("scipy==") for item in dependencies)
    requirements = {
        Requirement(item).name.lower(): Requirement(item) for item in dependencies
    }
    assert Version("2.0.2") in requirements["numpy"].specifier
    assert Version("1.16.3") in requirements["scipy"].specifier
    notebook = (root / "colab/deepbridge_totalseg_cuda.ipynb").read_text(
        encoding="utf-8"
    )
    assert "PREINSTALL_STACK" in notebook
    assert "POSTINSTALL_STACK" in notebook
    assert "require_non_mutating_pip_plan" in notebook
    assert "require_unchanged_stack" in notebook


def _observed_colab_stack() -> dict:
    return {
        "python": "3.12.13",
        "numpy": "2.0.2",
        "scipy": "1.16.3",
        "torch": "2.11.0+cu128",
        "cuda_runtime": "12.8",
        "cuda_available": True,
        "cuda_device_count": 1,
        "devices": [
            {
                "index": 0,
                "name": "Tesla T4",
                "total_memory_bytes": 15 * 1024**3,
            }
        ],
    }


def test_observed_colab_stack_is_compatible_without_replacement() -> None:
    stack = _observed_colab_stack()
    validate_colab_stack(stack)
    assert protected_constraints_text(stack) == (
        "numpy==2.0.2\n"
        "scipy==1.16.3\n"
        "torch==2.11.0+cu128\n"
    )
    require_non_mutating_pip_plan(
        {
            "install": [
                {"metadata": {"name": "deepbridge", "version": "0.1.0"}},
                {"metadata": {"name": "TotalSegmentator", "version": "2.18.0"}},
            ]
        }
    )
    require_unchanged_stack(stack, dict(stack))


def test_dry_run_and_install_share_protected_constraints() -> None:
    install, dry_run = build_constrained_pip_commands(
        "/usr/bin/python3",
        "/content/deepbridge_cuda_runner[segmentation]",
        "/content/deepbridge_colab_constraints.txt",
        "/content/deepbridge_pip_dry_run.json",
    )
    assert install == [
        "/usr/bin/python3",
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--constraint",
        "/content/deepbridge_colab_constraints.txt",
        "-e",
        "/content/deepbridge_cuda_runner[segmentation]",
    ]
    assert dry_run == [
        *install[:4],
        "--dry-run",
        "--report",
        "/content/deepbridge_pip_dry_run.json",
        *install[4:],
    ]
    for forbidden in ("--upgrade", "--force-reinstall", "--upgrade-strategy"):
        assert forbidden not in install
        assert forbidden not in dry_run


@pytest.mark.parametrize("package", ["numpy", "scipy", "torch"])
def test_dry_run_refuses_protected_stack_replacement(package: str) -> None:
    plan = {"install": [{"metadata": {"name": package, "version": "99.0.0"}}]}
    with pytest.raises(ColabCompatibilityError, match=package):
        require_non_mutating_pip_plan(plan)


@pytest.mark.parametrize("package", ["numpy", "scipy", "torch"])
def test_post_install_refuses_protected_version_change(package: str) -> None:
    before = _observed_colab_stack()
    after = dict(before)
    after[package] = "99.0.0"
    with pytest.raises(ColabCompatibilityError, match=package):
        require_unchanged_stack(before, after)


def test_notebook_uses_deterministic_src_import_without_separate_environment() -> None:
    root = Path(__file__).resolve().parents[1]
    notebook_path = root / "colab/deepbridge_totalseg_cuda.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 7
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    cell_3 = "".join(notebook["cells"][2]["source"])
    cell_4 = "".join(notebook["cells"][3]["source"])
    assert "protected_constraints_text(PREINSTALL_STACK)" in cell_3
    assert "deepbridge_colab_constraints.txt" in cell_3
    assert "build_constrained_pip_commands" in cell_3
    assert "str(constraints_path)" in cell_3
    assert "subprocess.run(PIP_INSTALL_COMMAND, check=True)" in cell_4
    assert "sys.path.insert(0, src_path)" in code
    assert code.index("sys.path.insert(0, src_path)") < code.index("import deepbridge")
    assert "venv" not in code.lower()
    assert "--upgrade" not in code
    assert "--force-reinstall" not in code
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pathlib,sys;"
                f"sys.path.insert(0,{str(root / 'src')!r});"
                "import deepbridge;"
                "print(pathlib.Path(deepbridge.__file__).resolve())"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip().startswith(str((root / "src").resolve()))


def test_private_bundle_excludes_source_and_verifies_mask_checksums(tmp_path: Path) -> None:
    settings, source_path, inference = _private_fixture(tmp_path)
    bundle = write_private_artifact_bundle(
        settings,
        tmp_path / "results",
        case_uid=SYNTHETIC_CASE_UID,
        source_path=source_path,
        source_sha256="a" * 64,
        dimensions=[8, 8, 8],
        spacing=[1.0, 1.0, 1.0],
        inference=inference,
        include_previews=False,
    )
    manifest = verify_private_artifact_bundle(bundle)
    assert manifest["classification"] == PRIVATE_CLASSIFICATION
    assert manifest["source_nifti_included"] is False
    assert manifest["present_structures"] == sorted(EXPECTED_STRUCTURES)
    assert manifest["missing_structures"] == []
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        assert source_path.name not in names
        assert not any(name.startswith("source") for name in names)
        for task in manifest["tasks"]:
            for mask in task["masks"]:
                assert sha256(archive.read(mask["archive_path"])).hexdigest() == mask["sha256"]
            report = task["native_report"]
            assert report["removed_private_fields"] == ["input", "output"]
            report_payload = json.loads(archive.read(report["archive_path"]))
            assert "input" not in report_payload
            assert "output" not in report_payload


def test_sanitized_bundle_cannot_contain_private_artifacts(tmp_path: Path) -> None:
    bundle = write_cuda_result_bundle(
        SimpleNamespace(),
        tmp_path,
        {"schema_version": 1},
        {"schema_version": 1, "case_uid": SYNTHETIC_CASE_UID},
    )
    verify_sanitized_result_bundle(bundle)
    with zipfile.ZipFile(bundle) as archive:
        assert set(archive.namelist()) == {
            "README.md",
            "case_result.json",
            "runtime_fingerprint_gpu.json",
        }
        assert not any(
            name.endswith((".nii", ".nii.gz", ".png"))
            for name in archive.namelist()
        )


def test_cuda_result_bundle_uses_requested_case_uid(tmp_path: Path) -> None:
    requested = "case_11111111111111111111"
    bundle = write_cuda_result_bundle(
        SimpleNamespace(),
        tmp_path,
        {"schema_version": 1},
        {"schema_version": 1, "case_uid": requested},
    )
    assert bundle.name == f"deepbridge_cuda_result_{requested}.zip"


def test_private_bundle_reports_missing_mask_without_fabricating_file(tmp_path: Path) -> None:
    settings, source_path, inference = _private_fixture(tmp_path)
    missing_structure = EXPECTED_STRUCTURES[-1]
    missing_task = next(
        result for result in inference if missing_structure in result.requested_classes
    )
    missing_path = (
        tmp_path / missing_task.output_dir / f"{missing_structure}.nii.gz"
    )
    missing_path.unlink()
    missing_task.mask_sha256.pop(missing_structure)
    bundle = write_private_artifact_bundle(
        settings,
        tmp_path / "results",
        case_uid=SYNTHETIC_CASE_UID,
        source_path=source_path,
        source_sha256="a" * 64,
        dimensions=[8, 8, 8],
        spacing=[1.0, 1.0, 1.0],
        inference=inference,
        include_previews=False,
    )
    manifest = verify_private_artifact_bundle(bundle)
    assert manifest["missing_structures"] == [missing_structure]
    with zipfile.ZipFile(bundle) as archive:
        assert f"masks/{missing_structure}.nii.gz" not in archive.namelist()


def test_optional_preview_failure_does_not_block_private_bundle(
    tmp_path: Path, monkeypatch
) -> None:
    settings, source_path, inference = _private_fixture(tmp_path)
    decision_before = choose_case_verdict(
        SYNTHETIC_CASE_UID, inference, _all_qc()
    )
    monkeypatch.setattr(
        cuda_artifacts,
        "create_overlay",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("preview failed")),
    )
    bundle = write_private_artifact_bundle(
        settings,
        tmp_path / "results",
        case_uid=SYNTHETIC_CASE_UID,
        source_path=source_path,
        source_sha256="a" * 64,
        dimensions=[8, 8, 8],
        spacing=[1.0, 1.0, 1.0],
        inference=inference,
        include_previews=True,
    )
    manifest = verify_private_artifact_bundle(bundle)
    decision_after = choose_case_verdict(
        SYNTHETIC_CASE_UID, inference, _all_qc()
    )
    assert decision_after == decision_before
    assert all(item["status"] == "NOT_CREATED_PREVIEW_ERROR" for item in manifest["previews"])


def test_private_artifact_bundle_is_git_ignored() -> None:
    root = Path(__file__).resolve().parents[1]
    candidate = root / f"deepbridge_cuda_private_artifacts_{SYNTHETIC_CASE_UID}.zip"
    completed = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", str(candidate)],
        cwd=root,
        check=False,
    )
    assert completed.returncode == 0


def test_notebook_is_committed_without_execution_outputs() -> None:
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads(
        (root / "colab/deepbridge_totalseg_cuda.ipynb").read_text(encoding="utf-8")
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
