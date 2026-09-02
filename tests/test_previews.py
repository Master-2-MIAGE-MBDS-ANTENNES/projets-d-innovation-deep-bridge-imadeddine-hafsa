from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from deepbridge.segmentation.previews import create_overlay


def _save(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(data, affine), path)


def test_preview_refuses_geometry_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    output = tmp_path / "preview.png"
    _save(source, np.zeros((10, 10, 10), dtype=np.int16), np.eye(4))
    mask_data = np.zeros((10, 10, 10), dtype=np.uint8)
    mask_data[2:4, 4:6, 3:7] = 1
    shifted = np.eye(4)
    shifted[0, 3] = 10
    _save(mask, mask_data, shifted)
    with pytest.raises(ValueError, match="geometry mismatch"):
        create_overlay(source, mask, output, "test")
    assert not output.exists()
