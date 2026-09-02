from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .config import Settings, ensure_private_directory, make_private


VALID_DEVICE_POLICIES = {"auto", "cpu", "gpu", "mps"}


class DevicePolicyError(RuntimeError):
    pass


def _run_text(command: list[str], timeout: int = 20) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (completed.stdout + completed.stderr).strip()


def resolve_totalsegmentator_executable() -> str | None:
    venv_executable = Path(sys.prefix) / "bin" / "TotalSegmentator"
    if venv_executable.is_file():
        return str(venv_executable.resolve())
    resolved = shutil.which("TotalSegmentator")
    return str(Path(resolved).resolve()) if resolved else None


def _installed_mps_support() -> tuple[bool, str]:
    """Derive support from the exact installed runtime, not CLI syntax."""
    try:
        specification = importlib.util.find_spec("TotalSegmentator")
        if specification is not None and specification.submodule_search_locations:
            package_root = Path(next(iter(specification.submodule_search_locations)))
            cli_source = package_root / "bin" / "TotalSegmentator.py"
        else:
            distribution = importlib.metadata.distribution("TotalSegmentator")
            cli_source = Path(
                distribution.locate_file("TotalSegmentator/bin/TotalSegmentator.py")
            )
        text = cli_source.read_text(encoding="utf-8")
    except (AssertionError, OSError, TypeError, importlib.metadata.PackageNotFoundError):
        return False, "installed_runtime_support_not_verifiable"
    if "mps not working for now" in text or "ConvTranspose3D" in text:
        return False, "installed_totalsegmentator_declares_nnunet_mps_unsupported"
    return False, "installed_runtime_does_not_explicitly_confirm_task_mps_support"


def torch_capabilities() -> dict[str, Any]:
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
        cuda_devices: list[dict[str, Any]] = []
        for index in range(cuda_device_count):
            properties = torch.cuda.get_device_properties(index)
            try:
                free_memory, runtime_total_memory = torch.cuda.mem_get_info(index)
            except (RuntimeError, TypeError):
                free_memory, runtime_total_memory = None, None
            cuda_devices.append(
                {
                    "index": index,
                    "name": str(properties.name),
                    "total_memory_bytes": int(properties.total_memory),
                    "runtime_free_memory_bytes": (
                        int(free_memory) if free_memory is not None else None
                    ),
                    "runtime_total_memory_bytes": (
                        int(runtime_total_memory)
                        if runtime_total_memory is not None
                        else None
                    ),
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                }
            )
        mps_backend = getattr(torch.backends, "mps", None)
        mps_built = bool(mps_backend and mps_backend.is_built())
        mps_available = bool(mps_backend and mps_backend.is_available())
        mps_supported, mps_reason = _installed_mps_support()
        return {
            "version": str(torch.__version__),
            "cuda_runtime_version": str(torch.version.cuda or ""),
            "cuda_available": cuda_available,
            "cuda_device_count": cuda_device_count,
            "cuda_devices": cuda_devices,
            "mps_built": mps_built,
            "mps_available": mps_available,
            "totalsegmentator_mps_supported": mps_supported,
            "mps_support_reason": mps_reason,
        }
    except Exception as exc:
        return {
            "version": "unavailable",
            "cuda_runtime_version": "",
            "cuda_available": False,
            "cuda_device_count": 0,
            "cuda_devices": [],
            "mps_built": False,
            "mps_available": False,
            "totalsegmentator_mps_supported": False,
            "mps_support_reason": f"torch_probe_failed:{type(exc).__name__}",
        }


def select_device(requested: str, task: str, capabilities: Mapping[str, Any]) -> str:
    """Resolve DeepBridge policy to an official TotalSegmentator CLI value."""
    policy = requested.strip().lower()
    if policy not in VALID_DEVICE_POLICIES:
        raise DevicePolicyError(
            f"Invalid device policy {requested!r}; expected one of {sorted(VALID_DEVICE_POLICIES)}"
        )
    cuda = bool(capabilities.get("cuda_available"))
    mps = bool(capabilities.get("mps_available")) and bool(
        capabilities.get("totalsegmentator_mps_supported")
    )
    if policy == "auto":
        if cuda:
            return "gpu"
        if mps:
            return "mps"
        return "cpu"
    if policy == "gpu" and not cuda:
        raise DevicePolicyError(f"GPU override unavailable for task {task}: CUDA not available")
    if policy == "mps" and not mps:
        reason = capabilities.get("mps_support_reason", "MPS unavailable")
        raise DevicePolicyError(f"MPS override unavailable for task {task}: {reason}")
    return policy


def configured_device_policy(settings: Settings, explicit: str | None = None) -> str:
    return (
        explicit
        or os.environ.get("DEEPBRIDGE_DEVICE")
        or str(settings.segmentation.get("device", "auto"))
    ).strip().lower()


def resolve_device(
    settings: Settings,
    task: str,
    explicit: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    requested = configured_device_policy(settings, explicit)
    capabilities = torch_capabilities()
    return requested, select_device(requested, task, capabilities), capabilities


def _sysctl_value(name: str) -> str:
    if platform.system() != "Darwin":
        return ""
    return _run_text(["/usr/sbin/sysctl", "-n", name], timeout=5)


def ram_bytes() -> int | None:
    value = _sysctl_value("hw.memsize")
    if value.isdigit():
        return int(value)
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, TypeError, ValueError):
            return None


def swap_status() -> dict[str, float | None]:
    output = _run_text(["/usr/sbin/sysctl", "vm.swapusage"], timeout=5)
    values: dict[str, float | None] = {}
    for key in ("total", "used", "free"):
        match = re.search(rf"{key}\s*=\s*([0-9.]+)M", output)
        values[f"{key}_mib"] = float(match.group(1)) if match else None
    return values


def totalsegmentator_capabilities(executable: str) -> dict[str, Any]:
    help_text = _run_text([executable, "--help"])
    info_executable = str(Path(executable).with_name("totalseg_info"))
    tasks: list[dict[str, Any]] = []
    if Path(info_executable).is_file():
        raw = _run_text([info_executable, "--list-tasks", "--json"])
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                tasks = [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            tasks = []
    relevant_tasks = {
        item.get("name", ""): {
            "modality": item.get("modality"),
            "license_required": item.get("license_required"),
            "num_classes": item.get("num_classes"),
        }
        for item in tasks
        if item.get("name") in {"total", "headneck_bones_vessels"}
    }
    class_targets = {
        "total": {
            "common_carotid_artery_right",
            "common_carotid_artery_left",
        },
        "headneck_bones_vessels": {
            "internal_carotid_artery_right",
            "internal_carotid_artery_left",
        },
    }
    class_contract: dict[str, dict[str, int]] = {}
    for task, targets in class_targets.items():
        output = _run_text([executable, "--list-classes", task])
        parsed: dict[str, int] = {}
        for line in output.splitlines():
            match = re.match(r"\s*(\d+)\s+([a-z0-9_]+)\s*$", line)
            if match and match.group(2) in targets:
                parsed[match.group(2)] = int(match.group(1))
        class_contract[task] = parsed
    return {
        "task_inventory_available": bool(tasks),
        "relevant_tasks": relevant_tasks,
        "flags": {
            "roi_subset": "--roi_subset" in help_text,
            "roi_subset_robust": "--roi_subset_robust" in help_text,
            "robust_crop": "--robust_crop" in help_text,
            "report": "--report" in help_text,
            "force_split": "--force_split" in help_text,
            "fast_3mm": "--fast" in help_text,
            "fastest_6mm": "--fastest" in help_text,
            "nr_thr_saving": "--nr_thr_saving" in help_text,
            "higher_order_resampling": "--higher_order_resampling" in help_text,
            "multilabel": "--ml" in help_text,
        },
        "class_contract": class_contract,
    }


def collect_runtime_fingerprint(settings: Settings) -> dict[str, Any]:
    executable = resolve_totalsegmentator_executable()
    distribution = importlib.metadata.distribution("TotalSegmentator")
    torch = torch_capabilities()
    device_policy = configured_device_policy(settings)
    selected = select_device(device_policy, "total", torch)
    disk = shutil.disk_usage(settings.root)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "deepbridge_version": importlib.metadata.version("deepbridge"),
        "totalsegmentator": {
            "package_version": importlib.metadata.version("TotalSegmentator"),
            "package_name": distribution.metadata.get("Name", "TotalSegmentator"),
            "installation_location": str(distribution.locate_file("")),
            "cli_version": _run_text([executable, "--version"]) if executable else "unavailable",
            "executable": executable or "",
            "capabilities": totalsegmentator_capabilities(executable) if executable else {},
        },
        "torch": torch,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "model": _sysctl_value("hw.model"),
            "cpu_count": os.cpu_count(),
            "ram_bytes": ram_bytes(),
            "swap": swap_status(),
        },
        "device_policy": {"requested": device_policy, "selected": selected},
        "disk": {
            "root": str(settings.root),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
    }


def write_runtime_fingerprint(settings: Settings, fingerprint: dict[str, Any]) -> Path:
    path = settings.path("runtime_fingerprint_json")
    ensure_private_directory(path.parent)
    path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    make_private(path)
    return path
