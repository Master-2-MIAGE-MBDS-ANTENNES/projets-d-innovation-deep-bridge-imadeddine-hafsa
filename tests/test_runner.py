import importlib.metadata
from pathlib import Path
import sys

import pytest

from deepbridge.segmentation import runner
from deepbridge.config import make_tree_private


def test_runner_resolves_totalsegmentator_next_to_python() -> None:
    try:
        importlib.metadata.version("TotalSegmentator")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("TotalSegmentator is installed only in the segmentation runtime")
    executable = runner.resolve_totalsegmentator_executable()
    assert executable is not None
    assert Path(executable).is_file()
    assert Path(executable).parent == Path(sys.executable).parent


def test_make_tree_private_removes_group_and_other_access(tmp_path) -> None:
    directory = tmp_path / "output"
    directory.mkdir(mode=0o755)
    artifact = directory / "mask.nii.gz"
    artifact.write_bytes(b"mask")
    artifact.chmod(0o644)

    make_tree_private(directory)

    assert directory.stat().st_mode & 0o777 == 0o700
    assert artifact.stat().st_mode & 0o777 == 0o600


def test_roi_subset_is_only_used_for_total_task(tmp_path) -> None:
    total = runner._build_command(
        "TotalSegmentator", tmp_path / "ct.nii.gz", tmp_path / "total",
        "total", ["common_carotid_artery_left"], "cpu", "fastest",
    )
    headneck = runner._build_command(
        "TotalSegmentator", tmp_path / "ct.nii.gz", tmp_path / "headneck",
        "headneck_bones_vessels", ["internal_carotid_artery_left"], "cpu", "native",
    )

    assert "--roi_subset" in total
    assert "--fastest" in total
    assert "--roi_subset" not in headneck
    assert "--fastest" not in headneck
    assert "--resampling_order" in total


def test_native_command_uses_supported_provenance_and_memory_flags(tmp_path) -> None:
    report = tmp_path / "run.json"
    command = runner._build_command(
        "TotalSegmentator",
        tmp_path / "ct.nii.gz",
        tmp_path / "output",
        "total",
        ["common_carotid_artery_left"],
        "gpu",
        "native",
        report_path=report,
        robust_crop=True,
        force_split=True,
    )
    assert "--roi_subset" in command
    assert "--robust_crop" in command
    assert "--force_split" in command
    assert "--fast" not in command
    assert "--fastest" not in command


def test_current_command_adds_native_report_and_low_memory_resampling(tmp_path) -> None:
    report = tmp_path / "run.json"
    command = runner._build_command(
        "TotalSegmentator", tmp_path / "ct.nii.gz", tmp_path / "output",
        "total", ["common_carotid_artery_left"], "cpu", "fast",
        report_path=report, resampling_order=1, higher_order_resampling=True,
    )

    assert command[command.index("--report") + 1] == str(report)
    assert command[command.index("--resampling_order") + 1] == "1"
    assert "--higher_order_resampling" in command
    assert "--fast" in command


def test_memory_pressure_parser() -> None:
    assert runner._parse_memory_free_percent(
        "System-wide memory free percentage: 37%\n"
    ) == 37
    assert runner._parse_memory_free_percent("unknown") is None


def test_cuda_oom_log_is_classified_as_resource_failure(tmp_path) -> None:
    log = tmp_path / "cuda.log"
    log.write_text("RuntimeError: CUDA out of memory", encoding="utf-8")
    assert runner._cuda_resource_failure(log) == "cuda_out_of_memory"
