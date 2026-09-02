from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..config import ensure_private_directory, make_private
from ..segmentation.previews import _orientation_labels, _window, create_overlay


CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)


def _validated_canonical_pair(
    source_path: Path, cca_path: Path, ica_path: Path
) -> tuple[nib.spatialimages.SpatialImage, np.ndarray, np.ndarray]:
    source_original = nib.load(str(source_path))
    cca_original = nib.load(str(cca_path))
    ica_original = nib.load(str(ica_path))
    for image in (cca_original, ica_original):
        if source_original.shape[:3] != image.shape[:3] or not np.allclose(
            source_original.affine, image.affine, atol=1e-3
        ):
            raise ValueError("pairing_preview_geometry_mismatch")
    source = nib.as_closest_canonical(source_original)
    cca_image = nib.as_closest_canonical(cca_original)
    ica_image = nib.as_closest_canonical(ica_original)
    cca_raw = np.asanyarray(cca_image.dataobj)
    ica_raw = np.asanyarray(ica_image.dataobj)
    if not np.logical_or(cca_raw == 0, cca_raw == 1).all() or not np.logical_or(
        ica_raw == 0, ica_raw == 1
    ).all():
        raise ValueError("pairing_preview_nonbinary_mask")
    cca = cca_raw == 1
    ica = ica_raw == 1
    if not cca.any() or not ica.any():
        raise ValueError("pairing_preview_empty_mask")
    return source, cca, ica


def _junction_index(cca: np.ndarray, ica: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    cca_boundary = cca & ~ndimage.binary_erosion(cca, structure=CONNECTIVITY_26)
    ica_boundary = ica & ~ndimage.binary_erosion(ica, structure=CONNECTIVITY_26)
    cca_coordinates = np.argwhere(cca_boundary)
    ica_coordinates = np.argwhere(ica_boundary)
    distances, nearest = cKDTree(ica_coordinates * spacing).query(
        cca_coordinates * spacing, k=1
    )
    closest = int(np.argmin(distances))
    midpoint = (
        cca_coordinates[closest] + ica_coordinates[int(nearest[closest])]
    ) / 2.0
    return np.rint(midpoint).astype(int)


def _mpr_slices(
    source: nib.spatialimages.SpatialImage,
    cca: np.ndarray,
    ica: np.ndarray,
    index: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    source_slices = [
        np.asanyarray(source.dataobj[index[0], :, :]).T,
        np.asanyarray(source.dataobj[:, index[1], :]).T,
        np.asanyarray(source.dataobj[:, :, index[2]]).T,
    ]
    cca_slices = [
        cca[index[0], :, :].T,
        cca[:, index[1], :].T,
        cca[:, :, index[2]].T,
    ]
    ica_slices = [
        ica[index[0], :, :].T,
        ica[:, index[1], :].T,
        ica[:, :, index[2]].T,
    ]
    return source_slices, cca_slices, ica_slices


def _draw_pairing_mpr(
    source: nib.spatialimages.SpatialImage,
    cca: np.ndarray,
    ica: np.ndarray,
    index: np.ndarray,
    output_path: Path,
    title: str,
    *,
    zoom_radius_mm: float | None,
) -> Path:
    source_slices, cca_slices, ica_slices = _mpr_slices(source, cca, ica, index)
    sx, sy, sz = (float(value) for value in source.header.get_zooms()[:3])
    extents = [
        (0, source.shape[1] * sy, 0, source.shape[2] * sz),
        (0, source.shape[0] * sx, 0, source.shape[2] * sz),
        (0, source.shape[0] * sx, 0, source.shape[1] * sy),
    ]
    centers = [
        (index[1] * sy, index[2] * sz),
        (index[0] * sx, index[2] * sz),
        (index[0] * sx, index[1] * sy),
    ]
    labels = ["sagittal", "coronal", "axial"]
    orientations = [
        ("P", "A", "S", "I"),
        ("L", "R", "S", "I"),
        ("L", "R", "A", "P"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, image_slice, cca_slice, ica_slice, extent, center, label, orientation in zip(
        axes,
        source_slices,
        cca_slices,
        ica_slices,
        extents,
        centers,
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
        axis.imshow(
            np.ma.masked_where(~cca_slice, cca_slice),
            cmap="autumn",
            alpha=0.60,
            interpolation="nearest",
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axis.imshow(
            np.ma.masked_where(~ica_slice, ica_slice),
            cmap="winter",
            alpha=0.60,
            interpolation="nearest",
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axis.set_title(label)
        _orientation_labels(axis, orientation[:2], orientation[2:])
        if zoom_radius_mm is not None:
            axis.set_xlim(center[0] - zoom_radius_mm, center[0] + zoom_radius_mm)
            axis.set_ylim(center[1] - zoom_radius_mm, center[1] + zoom_radius_mm)
        axis.axis("off")
    figure.suptitle(title + " — CCA orange / ICA blue")
    figure.tight_layout()
    ensure_private_directory(output_path.parent)
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    make_private(output_path)
    return output_path


def create_pairing_previews(
    *,
    source_path: Path,
    cca_path: Path,
    ica_path: Path,
    output_dir: Path,
    side: str,
) -> list[Path]:
    if side not in {"left", "right"}:
        raise ValueError(f"invalid_side:{side}")
    ensure_private_directory(output_dir)
    paths = [
        create_overlay(source_path, cca_path, output_dir / "cca_only.png", f"{side} CCA"),
        create_overlay(source_path, ica_path, output_dir / "ica_only.png", f"{side} ICA"),
    ]
    source, cca, ica = _validated_canonical_pair(source_path, cca_path, ica_path)
    spacing = np.asarray(source.header.get_zooms()[:3], dtype=float)
    index = _junction_index(cca, ica, spacing)
    paths.append(
        _draw_pairing_mpr(
            source,
            cca,
            ica,
            index,
            output_dir / "cca_ica_mpr.png",
            f"{side} CCA/ICA MPR",
            zoom_radius_mm=None,
        )
    )
    paths.append(
        _draw_pairing_mpr(
            source,
            cca,
            ica,
            index,
            output_dir / "cca_ica_junction.png",
            f"{side} CCA/ICA junction",
            zoom_radius_mm=25.0,
        )
    )
    return paths
