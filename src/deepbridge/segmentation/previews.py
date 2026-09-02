from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from ..config import ensure_private_directory, make_private


def _window(image: np.ndarray, low: float = -150.0, high: float = 500.0) -> np.ndarray:
    clipped = np.clip(np.nan_to_num(image, nan=low), low, high)
    return (clipped - low) / (high - low)


def _orientation_labels(axis: plt.Axes, horizontal: tuple[str, str], vertical: tuple[str, str]) -> None:
    style = {"color": "white", "fontsize": 9, "fontweight": "bold"}
    axis.text(0.02, 0.5, horizontal[0], transform=axis.transAxes, va="center", **style)
    axis.text(0.98, 0.5, horizontal[1], transform=axis.transAxes, ha="right", va="center", **style)
    axis.text(0.5, 0.98, vertical[0], transform=axis.transAxes, ha="center", va="top", **style)
    axis.text(0.5, 0.02, vertical[1], transform=axis.transAxes, ha="center", va="bottom", **style)


def create_overlay(source_path: Path, mask_path: Path, output_path: Path, title: str) -> Path:
    source_original = nib.load(str(source_path))
    mask_original = nib.load(str(mask_path))
    if source_original.shape[:3] != mask_original.shape[:3] or not np.allclose(
        source_original.affine, mask_original.affine, atol=1e-3
    ):
        raise ValueError("Cannot preview a mask with source geometry mismatch")

    source = nib.as_closest_canonical(source_original)
    mask_img = nib.as_closest_canonical(mask_original)
    if source.shape[:3] != mask_img.shape[:3] or not np.allclose(
        source.affine, mask_img.affine, atol=1e-3
    ):
        raise ValueError("Canonical source/mask geometry mismatch")
    raw_mask = np.asanyarray(mask_img.dataobj)
    if not np.isfinite(raw_mask).all() or not np.logical_or(raw_mask == 0, raw_mask == 1).all():
        raise ValueError("Cannot preview a non-binary or non-finite mask")
    mask = raw_mask == 1
    if not mask.any():
        raise ValueError("Cannot preview an empty mask")

    indices = [
        int(np.argmax(mask.sum(axis=(1, 2)))),
        int(np.argmax(mask.sum(axis=(0, 2)))),
        int(np.argmax(mask.sum(axis=(0, 1)))),
    ]
    source_slices = [
        np.asanyarray(source.dataobj[indices[0], :, :]).T,
        np.asanyarray(source.dataobj[:, indices[1], :]).T,
        np.asanyarray(source.dataobj[:, :, indices[2]]).T,
    ]
    mask_slices = [
        mask[indices[0], :, :].T,
        mask[:, indices[1], :].T,
        mask[:, :, indices[2]].T,
    ]
    sx, sy, sz = (float(value) for value in source.header.get_zooms()[:3])
    extents = [
        (0, source.shape[1] * sy, 0, source.shape[2] * sz),
        (0, source.shape[0] * sx, 0, source.shape[2] * sz),
        (0, source.shape[0] * sx, 0, source.shape[1] * sy),
    ]
    labels = ["sagittal", "coronal", "axial"]
    orientations = [("P", "A", "S", "I"), ("L", "R", "S", "I"), ("L", "R", "A", "P")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, image_slice, mask_slice, extent, label, orientation in zip(
        axes,
        source_slices,
        mask_slices,
        extents,
        labels,
        orientations,
        strict=True,
    ):
        axis.imshow(
            _window(image_slice),
            cmap="gray",
            interpolation="nearest",
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        overlay = np.ma.masked_where(~mask_slice, mask_slice)
        axis.imshow(
            overlay,
            cmap="autumn",
            alpha=0.55,
            interpolation="nearest",
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axis.set_title(label)
        _orientation_labels(axis, orientation[:2], orientation[2:])
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    ensure_private_directory(output_path.parent)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    make_private(output_path)
    return output_path
