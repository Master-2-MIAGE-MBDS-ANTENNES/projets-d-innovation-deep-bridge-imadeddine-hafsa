from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pytest

from deepbridge.geometry.vmtk_runner import (
    GeometryInputs,
    GeometryRunnerError,
    _run_isolated_stage,
    detect_nascet_candidate,
    ecst_result,
    execute_sides_crash_safe,
    failed_side_result,
    select_connecting_component,
    select_prior_grounded_seed_points,
    stage_status_from_returncode,
    triangle_is_degenerate,
)


def test_selects_only_component_that_physically_intersects_both_priors() -> None:
    lumen = np.zeros((24, 24, 24), dtype=bool)
    lumen[10:13, 10:13, 3:20] = True
    lumen[2:4, 2:4, 2:4] = True
    cca = np.zeros_like(lumen)
    ica = np.zeros_like(lumen)
    cca[9:14, 9:14, 2:7] = True
    ica[9:14, 9:14, 16:22] = True

    selected, evidence = select_connecting_component(lumen, cca, ica)

    assert selected[11, 11, 4]
    assert selected[11, 11, 18]
    assert not selected[2, 2, 2]
    assert evidence["input_component_count"] == 2
    assert evidence["discarded_disconnected_voxels"] == 8
    assert evidence["artificial_bridge_applied"] is False


def test_synthetic_clean_vessel_selects_one_complete_geometry_component() -> None:
    lumen = np.zeros((32, 32, 48), dtype=bool)
    lumen[14:18, 14:18, 4:44] = True
    cca = np.zeros_like(lumen)
    ica = np.zeros_like(lumen)
    cca[13:19, 13:19, 3:12] = True
    ica[13:19, 13:19, 36:45] = True

    selected, evidence = select_connecting_component(lumen, cca, ica)

    assert np.array_equal(selected, lumen)
    assert evidence["input_component_count"] == 1
    assert evidence["selected_fraction"] == 1.0
    assert evidence["artificial_bridge_applied"] is False


def test_rejects_when_no_unique_component_connects_both_priors() -> None:
    lumen = np.zeros((12, 12, 12), dtype=bool)
    lumen[2:4, 2:4, 2:4] = True
    lumen[8:10, 8:10, 8:10] = True
    cca = np.zeros_like(lumen)
    ica = np.zeros_like(lumen)
    cca[2:4, 2:4, 2:4] = True
    ica[8:10, 8:10, 8:10] = True
    with pytest.raises(GeometryRunnerError, match="connecting_component_count_invalid"):
        select_connecting_component(lumen, cca, ica)


def test_seed_selection_uses_prior_overlap_and_physical_affine_not_z_sort() -> None:
    component = np.zeros((40, 12, 12), dtype=bool)
    component[3:36, 5:8, 5:8] = True
    cca = np.zeros_like(component)
    ica = np.zeros_like(component)
    cca[3:12, 4:9, 4:9] = True
    ica[28:36, 4:9, 4:9] = True
    affine = np.array(
        [[0.0, 0.0, -0.7, 20.0], [0.0, 0.5, 0.0, -5.0], [0.6, 0.0, 0.0, 8.0], [0, 0, 0, 1]],
        dtype=float,
    )

    source, target, evidence = select_prior_grounded_seed_points(
        component, cca, ica, affine
    )

    assert np.linalg.norm(target - source) > 10
    assert evidence["uses_voxel_z_sorting"] is False
    assert evidence["manual_clicks"] is False


def _profile() -> list[dict[str, object]]:
    rows = []
    for index in range(121):
        distance = index * 0.5
        diameter = 5.0
        if 18 <= distance <= 24:
            diameter = 2.5 + 0.08 * abs(distance - 21)
        if distance >= 38:
            diameter = 5.0 + 0.01 * math.sin(distance)
        rows.append(
            {
                "distance_mm": distance,
                "world_x": distance,
                "world_y": 1.0,
                "world_z": 2.0,
                "section_area_mm2": math.pi * (diameter / 2.0) ** 2,
                "section_min_diameter_mm": diameter,
                "section_max_diameter_mm": diameter,
                "section_closed": True,
                "equivalent_diameter_mm": diameter,
            }
        )
    return rows


def test_nascet_candidate_requires_robust_dmin_and_stable_distal_reference() -> None:
    result = detect_nascet_candidate(_profile(), bifurcation_distance_mm=5.0)
    assert result["status"] == "NASCET_CANDIDATE"
    assert result["stenosis_pct"] == pytest.approx(48.4, abs=0.5)
    assert result["d_reference_mm"] == pytest.approx(5.0, abs=0.05)
    assert result["confidence"] == "REQUIRES_SPECIALIST_REVIEW"


def test_nascet_remains_not_computable_without_stable_distal_ica() -> None:
    rows = _profile()
    for index, row in enumerate(rows):
        if float(row["distance_mm"]) >= 20:
            row["equivalent_diameter_mm"] = 3.0 + index * 0.08
    result = detect_nascet_candidate(rows, bifurcation_distance_mm=5.0)
    assert result["status"] == "NOT_COMPUTABLE"
    assert "stenosis_pct" not in result


def test_ecst_never_uses_a_nascet_conversion() -> None:
    result = ecst_result()
    assert result["status"] == "NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE"
    assert "candidate_pct" not in result
    assert result["conversion_from_nascet_used"] is False


def test_degenerate_surface_triangle_is_rejected_without_repair() -> None:
    assert triangle_is_degenerate(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
    )
    assert not triangle_is_degenerate(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )


def test_sigsegv_is_reported_as_native_crash() -> None:
    assert stage_status_from_returncode(-11) == "VMTK_NATIVE_CRASH"
    assert stage_status_from_returncode(139) == "VMTK_NATIVE_CRASH"
    assert stage_status_from_returncode(1) == "STAGE_FAILED"


def test_crash_safe_stage_persists_return_code_and_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Completed:
        returncode = -11
        stdout = "centerline-started\n"
        stderr = "vtkDelaunay3D degenerate triangles\n"

    monkeypatch.setattr(
        "deepbridge.geometry.vmtk_runner.subprocess.run",
        lambda *args, **kwargs: Completed(),
    )
    record = _run_isolated_stage(
        side="left",
        stage="centerline",
        attempt=1,
        arguments=[],
        side_root=tmp_path,
    )

    assert record["status"] == "VMTK_NATIVE_CRASH"
    assert record["return_code"] == -11
    assert record["signal"] == 11
    assert (tmp_path / record["stdout_file"]).read_text() == "centerline-started\n"
    assert "degenerate triangles" in (tmp_path / record["stderr_file"]).read_text()


def _fake_inputs(tmp_path: Path) -> GeometryInputs:
    sides = {
        side: {
            "qc": {"status": "CAROTID_SPECIFIC_WARN", "warnings": ["fragmented"]},
            "geometry_gate": {"status": f"GO_VMTK_{side.upper()}"},
        }
        for side in ("left", "right")
    }
    return GeometryInputs(
        case_uid="case_test",
        source_sha256="a" * 64,
        second_root=tmp_path,
        total_root=tmp_path,
        second_manifest={"sides": sides},
        total_manifest={},
        second_bundle_sha256="b" * 64,
        total_bundle_sha256="c" * 64,
    )


def test_no_measurement_fields_when_centerline_failed(tmp_path: Path) -> None:
    result = failed_side_result(
        _fake_inputs(tmp_path),
        "left",
        failure_status="VMTK_NATIVE_CRASH",
        reason="centerline_sigsegv",
    )
    serialized = json.dumps(result)
    assert result["nascet_candidate"]["status"] == "NOT_COMPUTABLE"
    assert result["nascet_candidate"]["measurements_emitted"] is False
    for forbidden in ("stenosis_pct", "d_min_mm", "d_reference_mm", "candidate_pct"):
        assert forbidden not in serialized


def test_one_side_failure_does_not_block_other_side(tmp_path: Path) -> None:
    inputs = _fake_inputs(tmp_path)

    def operation(
        current: GeometryInputs, side: str, private_root: Path
    ) -> dict[str, object]:
        assert current is inputs
        if side == "left":
            raise RuntimeError("synthetic_left_failure")
        return {"side": side, "geometry_status": "PASS"}

    results = execute_sides_crash_safe(
        inputs,
        ("left", "right"),
        tmp_path / "private",
        operation=operation,
    )

    assert results["left"]["geometry_status"] == "PARENT_STAGE_FAILED"
    assert results["right"]["geometry_status"] == "PASS"
