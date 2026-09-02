from __future__ import annotations

import gc
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np

from ..config import ensure_private_directory, make_private, make_tree_private
from ..cuda_artifacts import PRIVATE_CLASSIFICATION
from ..manifest import sha256_file
from ..segmentation.qc import evaluate_mask
from .mask_pairing import (
    GeometryDataError,
    analyze_mask_pair,
    geometry_gate,
    verify_declared_sha256,
)
from .previews import create_pairing_previews
from .reporting import write_sanitized_geometry_reports
from .stenosis import ecst_status, nascet_candidate


EXPECTED_STRUCTURES = (
    "common_carotid_artery_left",
    "common_carotid_artery_right",
    "internal_carotid_artery_left",
    "internal_carotid_artery_right",
)
PAIRINGS = {
    "left": (
        "common_carotid_artery_left",
        "internal_carotid_artery_left",
    ),
    "right": (
        "common_carotid_artery_right",
        "internal_carotid_artery_right",
    ),
}
QC_COMPARISON_FIELDS = (
    "voxel_count",
    "volume_mm3",
    "connected_components",
    "largest_component_fraction",
    "bounding_box_voxels",
    "geometry_matches_source",
    "laterality_plausible",
    "provenance_status",
    "technical_qc",
    "geometry_eligible",
    "warnings",
    "critical_failures",
)


class PostCudaReviewError(RuntimeError):
    """The real CUDA result cannot be reviewed without violating its contract."""


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise PostCudaReviewError(f"BLOCKED_DATA:missing_required_json:{path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PostCudaReviewError(
            f"BLOCKED_DATA:invalid_json:{path.name}"
        ) from exc


def _safe_source_path(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    source_path = (resolved_root / relative_path).resolve()
    if not source_path.is_relative_to(resolved_root):
        raise PostCudaReviewError("BLOCKED_DATA:source_path_outside_project")
    if not source_path.is_file():
        raise PostCudaReviewError("BLOCKED_DATA:source_nifti_missing")
    return source_path


def _mask_records(private_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        mask["structure"]: mask
        for task in private_manifest["tasks"]
        for mask in task["masks"]
    }


def _task_by_structure(case_result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        structure: task
        for task in case_result["tasks"]
        for structure in task["requested_classes"]
    }


def _validate_declared_private_files(
    private_root: Path, private_manifest: dict[str, Any]
) -> None:
    for task in private_manifest["tasks"]:
        for mask in task["masks"]:
            verify_declared_sha256(
                private_root / mask["archive_path"], mask["sha256"]
            )
        native_report = task.get("native_report")
        if native_report:
            verify_declared_sha256(
                private_root / native_report["archive_path"],
                native_report["sha256"],
            )
    for preview in private_manifest.get("previews", []):
        if preview.get("status") == "CREATED":
            verify_declared_sha256(
                private_root / preview["archive_path"], preview["sha256"]
            )


def _recalculate_qc(
    *,
    case_uid: str,
    source_path: Path,
    source_sha256: str,
    case_result: dict[str, Any],
    private_root: Path,
    private_manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    source = nib.load(str(source_path))
    source_qform, source_qform_code = source.get_qform(coded=True)
    source_sform, source_sform_code = source.get_sform(coded=True)
    masks = _mask_records(private_manifest)
    tasks = _task_by_structure(case_result)
    reported_qc = {item["structure"]: item for item in case_result["qc"]}
    results: list[dict[str, Any]] = []
    for structure in EXPECTED_STRUCTURES:
        task = tasks[structure]
        mask_record = masks[structure]
        mask_path = private_root / mask_record["archive_path"]
        inference = SimpleNamespace(
            provenance_status=task["provenance_status"],
            source_nifti_sha256=case_result["source"]["sha256"],
            mask_sha256=task["mask_sha256"],
            localization_eligible=task["localization_eligible"],
            geometry_eligible=task["geometry_eligible"],
        )
        qc = evaluate_mask(
            case_uid,
            structure,
            source_path,
            mask_path,
            inference=inference,
            source_sha256=source_sha256,
        ).to_dict()
        image = nib.load(str(mask_path))
        mask_qform, mask_qform_code = image.get_qform(coded=True)
        mask_sform, mask_sform_code = image.get_sform(coded=True)
        raw = np.asanyarray(image.dataobj)
        centroid_voxel = np.argwhere(raw == 1).mean(axis=0)
        centroid_world = nib.affines.apply_affine(image.affine, centroid_voxel)
        normalized = dict(qc)
        normalized["bounding_box_voxels"] = normalized.pop("bounding_box")
        divergences = []
        for field in QC_COMPARISON_FIELDS:
            if normalized[field] != reported_qc[structure][field]:
                divergences.append(
                    {
                        "field": field,
                        "reported": reported_qc[structure][field],
                        "recalculated": normalized[field],
                    }
                )
        results.append(
            {
                "structure": structure,
                "task": task["task"],
                "shape": list(image.shape[:3]),
                "spacing_mm": [
                    round(float(value), 6)
                    for value in image.header.get_zooms()[:3]
                ],
                "affine_matches_source": bool(
                    np.allclose(image.affine, source.affine, atol=1e-3)
                ),
                "qform_code": int(mask_qform_code),
                "qform_matches_source": bool(
                    mask_qform_code == source_qform_code
                    and np.allclose(mask_qform, source_qform, atol=1e-3)
                ),
                "sform_code": int(mask_sform_code),
                "sform_matches_source": bool(
                    mask_sform_code == source_sform_code
                    and np.allclose(mask_sform, source_sform, atol=1e-3)
                ),
                "centroid_world_mm": [
                    round(float(value), 3) for value in centroid_world
                ],
                "bbox_edge_touch": "bounding_box_touches_volume_edge"
                in qc["warnings"],
                "mask_exists": qc["mask_exists"],
                "non_empty": qc["non_empty"],
                "voxel_count": qc["voxel_count"],
                "volume_mm3": qc["volume_mm3"],
                "connected_components": qc["connected_components"],
                "largest_component_fraction": qc["largest_component_fraction"],
                "bounding_box_voxels": qc["bounding_box"],
                "geometry_matches_source": qc["geometry_matches_source"],
                "laterality_plausible": qc["laterality_plausible"],
                "provenance_status": qc["provenance_status"],
                "technical_qc": qc["technical_qc"],
                "geometry_eligible": qc["geometry_eligible"],
                "warnings": qc["warnings"],
                "critical_failures": qc["critical_failures"],
                "case_result_divergences": divergences,
            }
        )
        del raw, image
        gc.collect()
    return results


def _critical_consistency_checks(
    *,
    case_uid: str,
    source_path: Path,
    local_record: dict[str, Any],
    runtime: dict[str, Any],
    case_result: dict[str, Any],
    private_manifest: dict[str, Any],
) -> tuple[str, list[int], list[float]]:
    failures: list[str] = []
    if not (
        local_record.get("case_uid")
        == case_result.get("case_uid")
        == private_manifest.get("case_uid")
        == case_uid
    ):
        failures.append("case_uid_mismatch")
    source_sha256 = sha256_file(source_path)
    declared_hashes = {
        local_record.get("nifti_sha256"),
        case_result.get("source", {}).get("sha256"),
        private_manifest.get("source_fingerprint", {}).get("sha256"),
    }
    if declared_hashes != {source_sha256}:
        failures.append("source_sha256_mismatch")
    source = nib.load(str(source_path))
    dimensions = [int(value) for value in source.shape[:3]]
    spacing = [round(float(value), 6) for value in source.header.get_zooms()[:3]]
    declared_dimensions = (
        local_record.get("dimensions"),
        case_result.get("source", {}).get("dimensions"),
        private_manifest.get("source_fingerprint", {}).get("dimensions"),
    )
    if any(list(value or []) != dimensions for value in declared_dimensions):
        failures.append("source_dimensions_mismatch")
    declared_spacing = (
        local_record.get("spacing"),
        case_result.get("source", {}).get("spacing"),
        private_manifest.get("source_fingerprint", {}).get("spacing"),
    )
    if any(
        not np.allclose(value or [], spacing, atol=1e-6)
        for value in declared_spacing
    ):
        failures.append("source_spacing_mismatch")
    if runtime.get("totalsegmentator_package") != "2.18.0" or runtime.get(
        "totalsegmentator_cli"
    ) != "2.18.0":
        failures.append("totalsegmentator_version_mismatch")
    if not runtime.get("cuda_available") or runtime.get("device_policy", {}).get(
        "selected"
    ) != "gpu":
        failures.append("cuda_gpu_not_verified")
    for task in case_result.get("tasks", []):
        if not (
            task.get("return_code") == 0
            and task.get("device_used") == "gpu"
            and task.get("resolution_mode") == "native"
            and task.get("provenance_status") == "VERIFIED"
        ):
            failures.append(f"task_contract_failed:{task.get('task')}")
    if private_manifest.get("classification") != PRIVATE_CLASSIFICATION:
        failures.append("private_classification_mismatch")
    if private_manifest.get("source_nifti_included") is not False:
        failures.append("private_bundle_source_contract_mismatch")
    if private_manifest.get("missing_structures"):
        failures.append("private_masks_missing")
    if set(private_manifest.get("present_structures", [])) != set(
        EXPECTED_STRUCTURES
    ):
        failures.append("private_structures_mismatch")
    for task in private_manifest.get("tasks", []):
        if not (
            task.get("totalsegmentator_version") == "2.18.0"
            and task.get("return_code") == 0
            and task.get("device") == "gpu"
            and task.get("resolution_mode") == "native"
            and task.get("provenance_status") == "VERIFIED"
        ):
            failures.append(f"private_task_contract_failed:{task.get('task')}")
    if failures:
        raise PostCudaReviewError("BLOCKED_DATA:" + ",".join(sorted(set(failures))))
    return source_sha256, dimensions, spacing


def run_post_cuda_geometry_review(root: Path, case_uid: str) -> dict[str, Any]:
    root = root.resolve()
    sanitized_root = root / f"deepbridge_cuda_result_{case_uid}"
    private_root = root / f"deepbridge_cuda_private_artifacts_{case_uid}"
    runtime = _load_json(sanitized_root / "runtime_fingerprint_gpu.json")
    case_result = _load_json(sanitized_root / "case_result.json")
    private_manifest = _load_json(private_root / "provenance_manifest.json")
    local_manifest = _load_json(root / "reports/case_manifest.json")
    records = [record for record in local_manifest if record.get("case_uid") == case_uid]
    if len(records) != 1:
        raise PostCudaReviewError(
            f"BLOCKED_DATA:case_manifest_match_count:{len(records)}"
        )
    local_record = records[0]
    source_path = _safe_source_path(root, local_record["nifti_path"])
    source_sha256, dimensions, spacing = _critical_consistency_checks(
        case_uid=case_uid,
        source_path=source_path,
        local_record=local_record,
        runtime=runtime,
        case_result=case_result,
        private_manifest=private_manifest,
    )
    try:
        _validate_declared_private_files(private_root, private_manifest)
    except GeometryDataError as exc:
        raise PostCudaReviewError(f"BLOCKED_DATA:{exc}") from exc

    recalculated_qc = _recalculate_qc(
        case_uid=case_uid,
        source_path=source_path,
        source_sha256=source_sha256,
        case_result=case_result,
        private_root=private_root,
        private_manifest=private_manifest,
    )
    critical_qc = [
        item["structure"]
        for item in recalculated_qc
        if item["critical_failures"]
        or not item["affine_matches_source"]
        or not item["qform_matches_source"]
        or not item["sform_matches_source"]
        or item["case_result_divergences"]
    ]
    if critical_qc:
        raise PostCudaReviewError(
            "BLOCKED_DATA:recalculated_qc_divergence:" + ",".join(critical_qc)
        )
    qc_by_structure = {item["structure"]: item for item in recalculated_qc}
    masks = _mask_records(private_manifest)
    junctions = []
    gates = []
    private_geometry_root = root / "artifacts_private" / "geometry" / case_uid
    ensure_private_directory(private_geometry_root)
    marker = private_geometry_root / "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"
    marker.write_text(PRIVATE_CLASSIFICATION + "\n", encoding="utf-8")
    make_private(marker)
    for side, (cca_structure, ica_structure) in PAIRINGS.items():
        cca_path = private_root / masks[cca_structure]["archive_path"]
        ica_path = private_root / masks[ica_structure]["archive_path"]
        try:
            pairing = analyze_mask_pair(
                source_path=source_path,
                cca_path=cca_path,
                ica_path=ica_path,
                cca_structure=cca_structure,
                ica_structure=ica_structure,
                side=side,
            )
        except GeometryDataError as exc:
            raise PostCudaReviewError(f"BLOCKED_DATA:{side}:{exc}") from exc
        gate = geometry_gate(
            pairing, qc_by_structure[cca_structure], qc_by_structure[ica_structure]
        )
        junctions.append(pairing.to_dict())
        gates.append(gate.to_dict())
        side_root = private_geometry_root / side
        preview_paths = create_pairing_previews(
            source_path=source_path,
            cca_path=cca_path,
            ica_path=ica_path,
            output_dir=side_root / "previews",
            side=side,
        )
        private_qc = {
            "classification": PRIVATE_CLASSIFICATION,
            "case_uid": case_uid,
            "side": side,
            "pairing": pairing.to_dict(),
            "geometry_gate": gate.to_dict(),
            "preview_files": [path.name for path in preview_paths],
            "original_masks_modified": False,
            "automatic_gap_bridging_applied": False,
        }
        ensure_private_directory(side_root)
        private_qc_path = side_root / "pairing_qc.json"
        private_qc_path.write_text(
            json.dumps(private_qc, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        make_private(private_qc_path)

    geometry_eligible = any(gate["status"] == "GO_GEOMETRY" for gate in gates)
    vmtk_available = importlib.util.find_spec("vmtk") is not None
    gates_by_side = {gate["side"]: gate for gate in gates}
    derived_geometry = {
        side: {
            "centerline_status": (
                "NOT_COMPUTED_REQUIRES_VERIFIED_EXTERNAL_GEOMETRY"
                if gates_by_side[side]["status"] == "GO_GEOMETRY"
                else "NOT_COMPUTED_GEOMETRY_GATE_CLOSED"
            ),
            "centerline_metrics": None,
            "cross_sections_status": (
                "NOT_COMPUTED_REQUIRES_VERIFIED_EXTERNAL_GEOMETRY"
                if gates_by_side[side]["status"] == "GO_GEOMETRY"
                else "NOT_COMPUTED_GEOMETRY_GATE_CLOSED"
            ),
            "nascet": nascet_candidate(
                None, None, distal_reference_reliable=False
            ).to_dict(),
            "ecst_status": ecst_status(),
        }
        for side in ("left", "right")
    }
    payload = {
        "schema_version": 1,
        "classification": "RESEARCH_ONLY_EXPERIMENTAL_NOT_CLINICALLY_VALIDATED",
        "case_uid": case_uid,
        "original_cuda_case_verdict": case_result["case_verdict"],
        "cuda_truth_verified": True,
        "source_fingerprint": {
            "sha256": source_sha256,
            "dimensions": dimensions,
            "spacing_mm": spacing,
        },
        "runtime": {
            "python": runtime["python"],
            "torch": runtime["torch"],
            "cuda_runtime": runtime["cuda_runtime"],
            "cuda_available": runtime["cuda_available"],
            "gpu_count": runtime["cuda_device_count"],
            "gpu_names": [device["name"] for device in runtime["cuda_devices"]],
            "totalsegmentator": runtime["totalsegmentator_package"],
        },
        "tasks": [
            {
                "task": task["task"],
                "return_code": task["return_code"],
                "device_used": task["device_used"],
                "resolution_mode": task["resolution_mode"],
                "provenance_status": task["provenance_status"],
            }
            for task in case_result["tasks"]
        ],
        "recalculated_qc": recalculated_qc,
        "case_result_qc_divergences": [],
        "junctions": junctions,
        "geometry_gates": gates,
        "vmtk": {
            "status": (
                "AVAILABLE_NOT_EXECUTED_REVIEW_ONLY"
                if vmtk_available and geometry_eligible
                else "NOT_INSTALLED_EXTERNAL_GEOMETRY_REQUIRED"
                if geometry_eligible
                else "AVAILABLE_NOT_EXECUTED_GATE_CLOSED"
                if vmtk_available
                else "NOT_INSTALLED_NOT_REQUIRED_GATE_CLOSED"
            ),
            "installed_by_this_lot": False,
            "executed": False,
        },
        "derived_geometry": derived_geometry,
        "limitations": [
            "CCA and ICA originate from distinct TotalSegmentator tasks.",
            "The bilateral CCA/ICA unions are disconnected and were not bridged.",
            "No ECA mask is available, so a complete carotid bifurcation is not represented.",
            "No surface, centerline, cross-section profile, or stenosis percentage was produced.",
            "The thin-portion flag is a reproducible axial sampling candidate, not an anatomical diagnosis.",
            "All outputs are research-only and not clinically validated.",
        ],
        "next_action": (
            "Import the separately verified second-model and geometry bundles without altering "
            "the verified CUDA artifacts."
            if geometry_eligible
            else "Keep geometry unavailable until independently validated evidence exists."
        ),
    }
    write_sanitized_geometry_reports(
        payload,
        root / f"reports/post_cuda_geometry_{case_uid}.json",
        root / f"reports/post_cuda_geometry_{case_uid}.md",
    )
    make_tree_private(private_geometry_root)
    return payload
