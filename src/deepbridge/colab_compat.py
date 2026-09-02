from __future__ import annotations

import re
from typing import Any, Mapping


PROTECTED_RUNTIME_PACKAGES = ("numpy", "scipy", "torch")
PROTECTED_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+!-]*$")


class ColabCompatibilityError(RuntimeError):
    """The live Colab stack or pip plan would mutate a protected package."""


def _release(version: str) -> tuple[int, int, int]:
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version)
    if not match:
        raise ColabCompatibilityError(f"unparseable_version:{version}")
    return tuple(int(value or 0) for value in match.groups())


def validate_colab_stack(stack: Mapping[str, Any]) -> None:
    if stack.get("python") != "3.12.13":
        raise ColabCompatibilityError(f"python_3_12_13_required:{stack.get('python')}")
    numpy_version = _release(str(stack.get("numpy", "")))
    scipy_version = _release(str(stack.get("scipy", "")))
    torch_version = _release(str(stack.get("torch", "")))
    if not (numpy_version >= (1, 26, 0) and numpy_version < (3, 0, 0)):
        raise ColabCompatibilityError(f"numpy_outside_supported_range:{stack.get('numpy')}")
    if not (scipy_version >= (1, 13, 0) and scipy_version < (2, 0, 0)):
        raise ColabCompatibilityError(f"scipy_outside_supported_range:{stack.get('scipy')}")
    if torch_version < (2, 1, 2):
        raise ColabCompatibilityError(f"torch_below_totalsegmentator_minimum:{stack.get('torch')}")
    if not stack.get("cuda_available"):
        raise ColabCompatibilityError("cuda_required")
    if int(stack.get("cuda_device_count", 0)) < 1 or not stack.get("devices"):
        raise ColabCompatibilityError("nvidia_gpu_inventory_required")


def protected_constraints_text(stack: Mapping[str, Any]) -> str:
    constraints: list[str] = []
    for package in PROTECTED_RUNTIME_PACKAGES:
        version = str(stack.get(package, "")).strip()
        if not version or not PROTECTED_VERSION_PATTERN.fullmatch(version):
            raise ColabCompatibilityError(
                f"invalid_protected_version:{package}:{version}"
            )
        constraints.append(f"{package}=={version}")
    return "\n".join(constraints) + "\n"


def build_constrained_pip_commands(
    python_executable: str,
    install_target: str,
    constraints_path: str,
    report_path: str,
) -> tuple[list[str], list[str]]:
    install_command = [
        python_executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--constraint",
        constraints_path,
        "-e",
        install_target,
    ]
    dry_run_command = [
        *install_command[:4],
        "--dry-run",
        "--report",
        report_path,
        *install_command[4:],
    ]
    return install_command, dry_run_command


def protected_replacements(pip_report: Mapping[str, Any]) -> dict[str, str]:
    replacements: dict[str, str] = {}
    for operation in pip_report.get("install", []):
        metadata = operation.get("metadata", {})
        normalized = str(metadata.get("name", "")).lower().replace("_", "-")
        if normalized in PROTECTED_RUNTIME_PACKAGES:
            replacements[normalized] = str(metadata.get("version", "unknown"))
    return replacements


def require_non_mutating_pip_plan(pip_report: Mapping[str, Any]) -> None:
    replacements = protected_replacements(pip_report)
    if replacements:
        detail = ",".join(
            f"{name}={version}" for name, version in sorted(replacements.items())
        )
        raise ColabCompatibilityError(f"pip_would_replace_protected_stack:{detail}")


def require_unchanged_stack(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> None:
    for package in PROTECTED_RUNTIME_PACKAGES:
        if after.get(package) != before.get(package):
            raise ColabCompatibilityError(
                f"post_install_version_changed:{package}:"
                f"{before.get(package)}->{after.get(package)}"
            )
    if after.get("cuda_runtime") != before.get("cuda_runtime"):
        raise ColabCompatibilityError("post_install_cuda_runtime_changed")
    if not after.get("cuda_available"):
        raise ColabCompatibilityError("post_install_cuda_unavailable")
    if after.get("cuda_device_count") != before.get("cuda_device_count"):
        raise ColabCompatibilityError("post_install_gpu_count_changed")
    if after.get("devices") != before.get("devices"):
        raise ColabCompatibilityError("post_install_gpu_inventory_changed")
