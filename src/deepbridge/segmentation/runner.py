from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings, ensure_private_directory, make_private, make_tree_private
from ..runtime import (
    resolve_device,
    resolve_totalsegmentator_executable,
    ram_bytes,
    totalsegmentator_capabilities,
)
from .contracts import InferenceResult


class ResourceGateError(RuntimeError):
    """Preflight refused a run before TotalSegmentator was launched."""


CUDA_RESOURCE_PATTERNS = {
    "cuda_out_of_memory": re.compile(r"cuda out of memory|torch\.outofmemoryerror", re.I),
    "cuda_allocation_failed": re.compile(
        r"cublas_status_alloc_failed|cudnn_status_alloc_failed", re.I
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_device() -> str:
    """Compatibility probe using the same AUTO policy as the runner."""
    from ..runtime import select_device, torch_capabilities

    return select_device("auto", "total", torch_capabilities())


def configure_totalsegmentator(settings: Settings) -> Path:
    home = settings.path("totalseg_home")
    ensure_private_directory(home)
    config_path = home / "config.json"
    current = {}
    if config_path.exists():
        try:
            current = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    current["send_usage_stats"] = False
    current.setdefault("prediction_counter", 0)
    config_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    make_private(config_path)
    return home


def _build_command(
    executable: str,
    source_path: Path,
    output_dir: Path,
    task: str,
    classes: list[str],
    device: str,
    resolution_mode: str,
    report_path: Path | None = None,
    resampling_order: int = 1,
    higher_order_resampling: bool = False,
    robust_crop: bool = False,
    force_split: bool = False,
) -> list[str]:
    if resolution_mode not in {"native", "standard", "fast", "fastest"}:
        raise ValueError(f"Unsupported resolution mode: {resolution_mode}")
    command = [
        executable,
        "-i", str(source_path),
        "-o", str(output_dir),
        "--task", task,
        "--device", device,
        "--nr_thr_saving", "1",
        "--no_derived_masks",
        "--resampling_order", str(resampling_order),
    ]
    if report_path is not None:
        command.extend(["--report", str(report_path)])
    if higher_order_resampling:
        command.append("--higher_order_resampling")
    if robust_crop:
        command.append("--robust_crop")
    if force_split:
        command.append("--force_split")
    # The installed runtime only permits roi_subset for total/total_mr.
    if task in {"total", "total_mr"}:
        command.extend(["--roi_subset", *classes])
        if resolution_mode == "fastest":
            command.append("--fastest")
        elif resolution_mode == "fast":
            command.append("--fast")
    elif resolution_mode in {"fast", "fastest"}:
        raise ValueError(f"{resolution_mode} is not supported for specialized task {task}")
    return command


def _parse_memory_free_percent(output: str) -> int | None:
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    return int(match.group(1)) if match else None


def _system_memory_free_percent() -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        completed = subprocess.run(
            ["/usr/bin/memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_memory_free_percent(completed.stdout + completed.stderr)


def _cuda_resource_failure(log_path: Path) -> str:
    """Return a stable resource code for explicit CUDA allocation failures."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for code, pattern in CUDA_RESOURCE_PATTERNS.items():
        if pattern.search(text):
            return code
    return ""


def _stop_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _run_once(
    executable: str,
    source_path: Path,
    output_dir: Path,
    task: str,
    classes: list[str],
    device: str,
    log_path: Path,
    totalseg_home: Path,
    resolution_mode: str,
    min_runtime_free_gb: float,
    min_memory_free_percent: int,
    memory_check_interval_seconds: float,
    report_path: Path | None,
    resampling_order: int,
    higher_order_resampling: bool,
    robust_crop: bool,
    force_split: bool,
) -> tuple[int, float, str, list[str]]:
    command = _build_command(
        executable,
        source_path,
        output_dir,
        task,
        classes,
        device,
        resolution_mode,
        report_path,
        resampling_order,
        higher_order_resampling,
        robust_crop,
        force_split,
    )
    env = os.environ.copy()
    env["TOTALSEG_HOME_DIR"] = str(totalseg_home)
    env["PYTHONUNBUFFERED"] = "1"
    start = time.monotonic()
    process: subprocess.Popen[str] | None = None
    resource_error = ""
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("Command: " + " ".join(command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
                text=True,
            )
            last_update = 0.0
            last_memory_check = -memory_check_interval_seconds
            while process.poll() is None:
                elapsed = time.monotonic() - start
                free_gb = shutil.disk_usage(output_dir).free / (1024 ** 3)
                if free_gb < min_runtime_free_gb:
                    resource_error = (
                        f"stopped_low_disk:{free_gb:.2f}GiB<{min_runtime_free_gb:.2f}GiB"
                    )
                    log.write(f"\nRESOURCE_GUARD: {resource_error}\n")
                    log.flush()
                    _stop_process_group(process)
                    break
                memory_free_percent: int | None = None
                if elapsed - last_memory_check >= memory_check_interval_seconds:
                    memory_free_percent = _system_memory_free_percent()
                    last_memory_check = elapsed
                    if (
                        memory_free_percent is not None
                        and memory_free_percent < min_memory_free_percent
                    ):
                        resource_error = (
                            f"stopped_memory_pressure:{memory_free_percent}%<"
                            f"{min_memory_free_percent}%"
                        )
                        log.write(f"\nRESOURCE_GUARD: {resource_error}\n")
                        log.flush()
                        _stop_process_group(process)
                        break
                if elapsed - last_update >= 30:
                    memory_text = (
                        f"; memory free={memory_free_percent}%"
                        if memory_free_percent is not None
                        else ""
                    )
                    print(
                        f"  {task} on {device}: {elapsed:.0f}s elapsed; "
                        f"disk free={free_gb:.2f} GiB{memory_text}",
                        flush=True,
                    )
                    last_update = elapsed
                time.sleep(2)
        assert process is not None
        return (
            75 if resource_error else int(process.returncode),
            time.monotonic() - start,
            resource_error,
            command,
        )
    except KeyboardInterrupt:
        if process is not None:
            _stop_process_group(process)
        raise
    except OSError as exc:
        if process is not None:
            _stop_process_group(process)
        return (
            74,
            time.monotonic() - start,
            f"runner_io_error:{type(exc).__name__}:{exc}",
            command,
        )


def _existing_result(
    settings: Settings,
    result_path: Path,
    output_dir: Path,
    expected_masks: list[Path],
    *,
    case_uid: str,
    task: str,
    classes: list[str],
    source_sha256: str,
    version: str,
) -> InferenceResult | None:
    previous: InferenceResult | None = None
    if result_path.is_file():
        try:
            previous = InferenceResult.from_dict(
                json.loads(result_path.read_text(encoding="utf-8"))
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            previous = None
    masks_exist = all(path.is_file() for path in expected_masks)
    if previous is None and not masks_exist:
        return None
    actual_hashes = {
        path.name.removesuffix(".nii.gz"): _sha256_file(path)
        for path in expected_masks
        if path.is_file()
    }
    if previous is None:
        return InferenceResult(
            case_uid=case_uid,
            task=task,
            requested_classes=classes,
            device_requested="resume",
            device_used="existing",
            duration_seconds=0.0,
            return_code=0,
            output_dir=str(output_dir.relative_to(settings.root)),
            log_path="",
            resolution_mode="existing",
            error="existing_masks_without_provenance",
        )
    report_exists = bool(
        previous.native_report_path
        and (settings.root / previous.native_report_path).is_file()
    )
    if masks_exist and previous.provenance_matches(
        case_uid=case_uid,
        source_nifti_sha256=source_sha256,
        task=task,
        requested_classes=classes,
        totalsegmentator_version=version,
        actual_mask_sha256=actual_hashes,
        native_report_exists=report_exists,
    ):
        make_tree_private(output_dir)
        return previous
    if previous.return_code in {74, 75}:
        previous.failure_category = "resources"
    return previous.mark_stale("existing_result_provenance_not_verified")


def _preflight(settings: Settings, device: str, resolution_mode: str) -> None:
    free_gb = shutil.disk_usage(settings.root).free / (1024 ** 3)
    min_start_free_gb = float(settings.segmentation.get("min_start_free_gb", 8.0))
    if free_gb < min_start_free_gb:
        raise ResourceGateError(
            f"insufficient_disk:{free_gb:.2f}GiB<{min_start_free_gb:.2f}GiB"
        )
    if resolution_mode in {"native", "standard"} and device != "gpu":
        total_ram = ram_bytes()
        minimum_ram_gb = float(settings.segmentation.get("local_native_min_ram_gb", 16.0))
        if total_ram is not None and total_ram / (1024 ** 3) < minimum_ram_gb:
            raise ResourceGateError(
                f"insufficient_ram_for_local_native:{total_ram / (1024 ** 3):.2f}GiB<"
                f"{minimum_ram_gb:.2f}GiB"
            )


def run_task(
    settings: Settings,
    case_uid: str,
    source_path: Path,
    task: str,
    classes: list[str],
    force: bool = False,
    device_override: str | None = None,
) -> InferenceResult:
    executable = resolve_totalsegmentator_executable()
    if executable is None:
        raise RuntimeError("TotalSegmentator executable not found in the active environment")
    version = importlib.metadata.version("TotalSegmentator")
    source_sha256 = _sha256_file(source_path)
    artifacts_dir = settings.path("artifacts_dir")
    ensure_private_directory(artifacts_dir)
    case_dir = artifacts_dir / case_uid
    ensure_private_directory(case_dir)
    output_dir = case_dir / task
    ensure_private_directory(output_dir)
    expected_masks = [output_dir / f"{name}.nii.gz" for name in classes]
    result_path = case_dir / f"{task}.inference.json"
    if not force:
        existing = _existing_result(
            settings,
            result_path,
            output_dir,
            expected_masks,
            case_uid=case_uid,
            task=task,
            classes=classes,
            source_sha256=source_sha256,
            version=version,
        )
        if existing is not None:
            return existing

    requested_device, device, _device_capabilities = resolve_device(
        settings, task, device_override
    )
    resolution_mode = str(settings.segmentation.get("resolution_mode", "native"))
    _preflight(settings, device, resolution_mode)
    runtime_capabilities = totalsegmentator_capabilities(executable)
    flags = runtime_capabilities.get("flags", {})
    if not flags.get("report"):
        raise RuntimeError("Installed TotalSegmentator lacks mandatory --report provenance")

    totalseg_home = configure_totalsegmentator(settings)
    started_at = _utc_now()
    attempt_id = (
        f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_"
        f"{time.time_ns()}_{task}_{resolution_mode}"
    )
    attempt_root = case_dir / "attempts" / attempt_id
    attempt_output_dir = attempt_root / "output"
    ensure_private_directory(attempt_output_dir)
    log_path = attempt_root / f"{task}.log"
    native_report_path = attempt_root / f"{task}.totalsegmentator.json"
    run_config = {
        "task": task,
        "classes": classes,
        "device_policy": requested_device,
        "device": device,
        "resolution_mode": resolution_mode,
        "nr_thr_saving": 1,
        "resampling_order": int(settings.segmentation.get("resampling_order", 1)),
        "higher_order_resampling": bool(
            settings.segmentation.get("higher_order_resampling", False)
        ),
        "robust_crop": bool(settings.segmentation.get("robust_crop", False))
        and bool(flags.get("robust_crop")),
        "force_split": bool(settings.segmentation.get("force_split", False))
        and bool(flags.get("force_split")),
    }
    print(f"Starting {case_uid} / {task} on {device}", flush=True)
    return_code, duration, run_error, command = _run_once(
        executable=executable,
        source_path=source_path,
        output_dir=attempt_output_dir,
        task=task,
        classes=classes,
        device=device,
        log_path=log_path,
        totalseg_home=totalseg_home,
        resolution_mode=resolution_mode,
        min_runtime_free_gb=float(settings.segmentation.get("min_runtime_free_gb", 4.0)),
        min_memory_free_percent=int(
            settings.segmentation.get("min_memory_free_percent", 5)
        ),
        memory_check_interval_seconds=float(
            settings.segmentation.get("memory_check_interval_seconds", 10)
        ),
        report_path=native_report_path,
        resampling_order=run_config["resampling_order"],
        higher_order_resampling=run_config["higher_order_resampling"],
        robust_crop=run_config["robust_crop"],
        force_split=run_config["force_split"],
    )
    if return_code != 0 and device == "gpu" and not run_error:
        cuda_resource_code = _cuda_resource_failure(log_path)
        if cuda_resource_code:
            return_code = 75
            run_error = f"cuda_resource_exhausted:{cuda_resource_code}"
    completed_at = _utc_now()
    attempt_masks = [attempt_output_dir / f"{name}.nii.gz" for name in classes]
    missing_masks = [path.name for path in attempt_masks if not path.is_file()]
    if return_code == 0 and missing_masks:
        return_code = 66
        run_error = "expected_masks_missing:" + ",".join(missing_masks)
    if return_code == 0 and not native_report_path.is_file():
        return_code = 66
        run_error = "mandatory_native_report_missing"
    mask_hashes = {
        path.name.removesuffix(".nii.gz"): _sha256_file(path)
        for path in attempt_masks
        if path.is_file()
    }
    provenance_status = "VERIFIED" if return_code == 0 else "INCOMPLETE"
    failure_category = (
        "" if return_code == 0
        else "resources" if return_code in {74, 75}
        else "model_output" if return_code == 66
        else "runtime"
    )
    final_output_dir = attempt_output_dir
    final_result_path = attempt_root / "inference.json"
    if return_code == 0:
        if any(output_dir.iterdir()):
            history_root = case_dir / "history" / attempt_id
            ensure_private_directory(history_root)
            shutil.move(str(output_dir), str(history_root / "output"))
            if result_path.is_file():
                shutil.copy2(result_path, history_root / "inference.json")
                make_private(history_root / "inference.json")
        else:
            output_dir.rmdir()
        shutil.move(str(attempt_output_dir), str(output_dir))
        final_output_dir = output_dir
        final_result_path = result_path
    error = run_error or (
        "" if return_code == 0 else "TotalSegmentator returned a non-zero exit status"
    )
    result = InferenceResult(
        case_uid=case_uid,
        task=task,
        requested_classes=classes,
        device_requested=requested_device,
        device_used=device,
        duration_seconds=round(duration, 3),
        return_code=return_code,
        output_dir=str(final_output_dir.relative_to(settings.root)),
        log_path=str(log_path.relative_to(settings.root)),
        resolution_mode=resolution_mode,
        native_report_path=(
            str(native_report_path.relative_to(settings.root))
            if native_report_path.is_file()
            else ""
        ),
        fallback_used=False,
        error=error,
        failure_category=failure_category,
        source_nifti_sha256=source_sha256,
        totalsegmentator_version=version,
        command=command,
        run_config=run_config,
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        mask_sha256=mask_hashes,
        provenance_status=provenance_status,
    )
    make_tree_private(final_output_dir)
    make_private(log_path)
    if native_report_path.is_file():
        make_private(native_report_path)
    final_result_path.write_text(
        json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    make_private(final_result_path)
    return result
