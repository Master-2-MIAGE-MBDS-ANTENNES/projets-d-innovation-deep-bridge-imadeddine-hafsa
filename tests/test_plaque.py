from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from deepbridge.plaque import quantify_plaque_mask


def test_plaque_volume_and_centerline_relation_use_physical_evidence(
    tmp_path: Path,
) -> None:
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1, 1, 1] = 1
    mask[1, 1, 2] = 1
    affine = np.diag([0.5, 0.5, 2.0, 1.0])
    mask_path = tmp_path / "plaque.nii.gz"
    nib.save(nib.Nifti1Image(mask, affine), str(mask_path))
    sections_path = tmp_path / "sections.csv"
    with sections_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["arclength_mm", "plaque_adjacent", "branch_assignment"],
        )
        writer.writeheader()
        writer.writerow(
            {"arclength_mm": "10", "plaque_adjacent": "True", "branch_assignment": "BIFURCATION"}
        )
        writer.writerow(
            {"arclength_mm": "13.5", "plaque_adjacent": "True", "branch_assignment": "ICA"}
        )
        writer.writerow(
            {"arclength_mm": "20", "plaque_adjacent": "False", "branch_assignment": "ICA"}
        )

    result = quantify_plaque_mask(mask_path, sections_path)
    assert result["status"] == "DERIVED_MASK_QUANTIFIED"
    assert result["voxel_count"] == 2
    assert result["voxel_volume_mm3"] == 0.5
    assert result["volume_mm3"] == 1.0
    assert result["longitudinal_extent_mm"] == 3.5
    assert result["centerline_branches_in_relation"] == ["BIFURCATION", "ICA"]
    assert result["relation_to_bifurcation"] == "ADJACENT_TO_BIFURCATION_SECTIONS"
    assert result["composition_claimed"] is False
    assert result["attenuation_characterization_status"].startswith("NOT_ASSESSED")
