from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from deepbridge.geometry.centerline_completion import (
    measure_orthogonal_sections,
    validate_centerline_candidate,
)


def _write_mask(path: Path, data: np.ndarray, affine: np.ndarray) -> Path:
    image = nib.Nifti1Image(data.astype(np.uint8), affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))
    return path


def _write_centerline(
    path: Path,
    points: np.ndarray,
    radii: np.ndarray,
) -> Path:
    poly = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    for point in points:
        vtk_points.InsertNextPoint(*[float(value) for value in point])
    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(points))
    for index in range(len(points)):
        line.GetPointIds().SetId(index, index)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(line)
    poly.SetPoints(vtk_points)
    poly.SetLines(cells)
    radius_array = numpy_to_vtk(radii.astype(float), deep=True)
    radius_array.SetName("MaximumInscribedSphereRadius")
    poly.GetPointData().AddArray(radius_array)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    assert writer.Write() == 1
    return path


def _straight_fixture(tmp_path: Path, *, duplicate_terminal: bool = False):
    affine = np.diag([0.5, 0.5, 1.0, 1.0])
    shape = (48, 48, 64)
    grid = np.indices(shape)
    lumen = ((grid[0] - 24) ** 2 + (grid[1] - 24) ** 2) <= 16
    cca = lumen & (grid[2] <= 24)
    ica = lumen & (grid[2] >= 36)
    plaque = np.zeros(shape, dtype=np.uint8)
    lumen_path = _write_mask(tmp_path / "lumen.nii.gz", lumen, affine)
    cca_path = _write_mask(tmp_path / "cca.nii.gz", cca, affine)
    ica_path = _write_mask(tmp_path / "ica.nii.gz", ica, affine)
    plaque_path = _write_mask(tmp_path / "plaque.nii.gz", plaque, affine)
    z = np.arange(3.0, 61.0, 1.0)
    points = np.column_stack((np.full_like(z, 12.0), np.full_like(z, 12.0), z))
    radii = np.full(len(points), 2.0)
    if duplicate_terminal:
        points = np.vstack((points, points[-1]))
        radii = np.append(radii, radii[-1])
    vtp = _write_centerline(tmp_path / "centerline.vtp", points, radii)
    return vtp, lumen_path, cca_path, ica_path, plaque_path


def test_centerline_validation_uses_physical_evidence_and_only_derives_duplicates(
    tmp_path: Path,
) -> None:
    vtp, lumen, cca, ica, plaque = _straight_fixture(
        tmp_path, duplicate_terminal=True
    )
    before = vtp.read_bytes()
    result = validate_centerline_candidate(
        centerline_path=vtp,
        lumen_path=lumen,
        cca_prior_path=cca,
        ica_prior_path=ica,
        plaque_path=plaque,
        warning_text="vtkDelaunay3D degenerate triangles\n",
    )
    assert result.status == "CENTERLINE_VALIDATED"
    assert result.original_point_count == result.derived_point_count + 1
    assert result.duplicate_points_removed == 1
    assert result.self_loop_detected is False
    assert result.ica_to_cca_return_detected is False
    assert result.lumen_containment_fraction == pytest.approx(1.0)
    assert result.edt_agreement["correlation"] > 0.99
    assert result.warnings == ["VTK_DELAUNAY_DEGENERATE_TRIANGLES"]
    assert vtp.read_bytes() == before


def test_centerline_validator_rejects_nonlocal_loop(tmp_path: Path) -> None:
    vtp, lumen, cca, ica, plaque = _straight_fixture(tmp_path)
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(vtp))
    reader.Update()
    points = np.asarray([reader.GetOutput().GetPoint(i) for i in range(58)])
    points[30] = points[5]
    _write_centerline(vtp, points, np.full(len(points), 2.0))
    result = validate_centerline_candidate(
        centerline_path=vtp,
        lumen_path=lumen,
        cca_prior_path=cca,
        ica_prior_path=ica,
        plaque_path=plaque,
    )
    assert result.status == "CENTERLINE_VALIDATION_FAILED"
    assert result.self_loop_detected is True


def test_independent_sections_measure_native_lumen_without_vmtk(tmp_path: Path) -> None:
    vtp, lumen, cca, ica, plaque = _straight_fixture(tmp_path)
    validated = validate_centerline_candidate(
        centerline_path=vtp,
        lumen_path=lumen,
        cca_prior_path=cca,
        ica_prior_path=ica,
        plaque_path=plaque,
    )
    sections = measure_orthogonal_sections(validated, lumen, plaque)
    assert sections.status == "CROSS_SECTIONS_VALIDATED"
    assert sections.valid_count == len(validated.points_ras_mm)
    assert all(row["section_closed"] for row in sections.rows)
    median = float(np.median([row["equivalent_diameter_mm"] for row in sections.rows]))
    assert median == pytest.approx(4.0, abs=0.8)
    assert sections.qc["vmtk_centerline_sections_used"] is False
    assert sections.qc["measurement_plane"] == "ORTHOGONAL_TO_PHYSICAL_CENTERLINE"


def test_validation_result_is_json_serializable(tmp_path: Path) -> None:
    vtp, lumen, cca, ica, plaque = _straight_fixture(tmp_path)
    result = validate_centerline_candidate(
        centerline_path=vtp,
        lumen_path=lumen,
        cca_prior_path=cca,
        ica_prior_path=ica,
        plaque_path=plaque,
    )
    json.dumps(result.to_dict())
