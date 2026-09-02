from __future__ import annotations

import importlib.metadata

import pytest

from deepbridge.runtime import DevicePolicyError, select_device, torch_capabilities


def _capabilities(*, cuda: bool = False, mps: bool = False, mps_supported: bool = False):
    return {
        "cuda_available": cuda,
        "mps_available": mps,
        "totalsegmentator_mps_supported": mps_supported,
        "mps_support_reason": "runtime caveat",
    }


def test_auto_selects_official_gpu_value_when_cuda_is_available() -> None:
    assert select_device("auto", "total", _capabilities(cuda=True)) == "gpu"


def test_auto_falls_back_to_cpu_without_supported_accelerator() -> None:
    assert select_device(
        "auto", "total", _capabilities(mps=True, mps_supported=False)
    ) == "cpu"


def test_cpu_override_is_honored_even_when_cuda_is_available() -> None:
    assert select_device("cpu", "total", _capabilities(cuda=True)) == "cpu"


def test_unavailable_mps_override_is_rejected() -> None:
    with pytest.raises(DevicePolicyError, match="MPS override unavailable"):
        select_device("mps", "total", _capabilities(mps=True, mps_supported=False))


def test_totalsegmentator_declares_compatible_torch_minimum() -> None:
    try:
        metadata = importlib.metadata.metadata("TotalSegmentator")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("TotalSegmentator is installed only in the segmentation runtime")
    requirements = metadata.get_all("Requires-Dist") or []
    assert "torch>=2.1.2" in requirements


def test_runtime_fingerprint_probe_reports_installed_torch_version() -> None:
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("torch is installed only in an inference-capable runtime")
    capabilities = torch_capabilities()
    assert capabilities["version"] == torch_version
