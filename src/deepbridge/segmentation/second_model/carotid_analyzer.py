from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import CAROTID_ANALYZER_PROVENANCE, WEIGHT_SHA256
from .io import sha256_file


class CarotidAnalyzerError(RuntimeError):
    """The pinned headless CarotidAnalyzer contract cannot be executed."""


def preprocess_cta_crop(crop_hu: np.ndarray) -> np.ndarray:
    expected = CAROTID_ANALYZER_PROVENANCE.input_shape
    if tuple(crop_hu.shape) != expected:
        raise CarotidAnalyzerError(
            f"invalid_crop_shape:{tuple(crop_hu.shape)}:expected:{expected}"
        )
    if not np.isfinite(crop_hu).all():
        raise CarotidAnalyzerError("crop_contains_non_finite_values")
    clipped = np.clip(crop_hu.astype(np.float32, copy=False), 180.0, 650.0)
    return ((clipped - 180.0) / 470.0).astype(np.float32, copy=False)


def decode_prediction(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    expected = CAROTID_ANALYZER_PROVENANCE.input_shape
    if tuple(labels.shape) != expected:
        raise CarotidAnalyzerError(
            f"invalid_prediction_shape:{tuple(labels.shape)}:expected:{expected}"
        )
    unique = set(int(value) for value in np.unique(labels))
    if not unique.issubset({0, 1, 2}):
        raise CarotidAnalyzerError(f"unexpected_prediction_labels:{sorted(unique)}")
    plaque = (labels == 1).astype(np.uint8)
    lumen = (labels == 2).astype(np.uint8)
    return lumen, plaque


def runtime_fingerprint(torch_module: Any, monai_module: Any) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": str(torch_module.__version__),
        "monai": str(monai_module.__version__),
        "cuda_runtime": str(torch_module.version.cuda),
        "cuda_available": bool(torch_module.cuda.is_available()),
        "device_count": int(torch_module.cuda.device_count()),
    }


class CarotidAnalyzerAdapter:
    """Minimal model-only adapter with no legacy application dependency."""

    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "cuda",
        require_cuda: bool = True,
    ) -> None:
        actual_sha256 = sha256_file(weights_path)
        if actual_sha256 != WEIGHT_SHA256:
            raise CarotidAnalyzerError(
                f"weight_sha256_mismatch:{actual_sha256}:expected:{WEIGHT_SHA256}"
            )
        try:
            import monai
            import torch
            from monai.networks.nets import UNet
        except ImportError as exc:
            raise CarotidAnalyzerError(
                "second_model_runtime_missing:install_the_isolated_second-model_extra"
            ) from exc
        if require_cuda and not torch.cuda.is_available():
            raise CarotidAnalyzerError("cuda_required_for_medical_inference")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise CarotidAnalyzerError("requested_cuda_device_unavailable")
        self._torch = torch
        self._monai = monai
        self.device = torch.device(device)
        self.runtime = runtime_fingerprint(torch, monai)
        self.model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3,
            channels=(16, 32, 64, 128),
            strides=(2, 2, 2),
            num_res_units=3,
            norm="INSTANCE",
        ).to(self.device)
        state_dict = torch.load(
            str(weights_path), map_location=self.device, weights_only=True
        )
        missing, unexpected = self.model.load_state_dict(state_dict, strict=True)
        if missing or unexpected:
            raise CarotidAnalyzerError(
                f"checkpoint_contract_mismatch:missing={missing}:unexpected={unexpected}"
            )
        self.model.eval()

    def infer(self, crop_hu: np.ndarray) -> np.ndarray:
        torch = self._torch
        normalized = preprocess_cta_crop(crop_hu)
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            labels = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        if tuple(labels.shape) != CAROTID_ANALYZER_PROVENANCE.input_shape:
            raise CarotidAnalyzerError(f"unexpected_model_output_shape:{labels.shape}")
        return labels
