from __future__ import annotations

import importlib.metadata
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .config import Settings, make_private
from .manifest import build_manifest, sha256_file
from .runtime import collect_runtime_fingerprint, write_runtime_fingerprint
from .sanitized import build_sanitized_review, write_sanitized_review
from .segmentation.contracts import InferenceResult, MaskQCResult
from .segmentation.qc import evaluate_mask
from .segmentation.reporting import TASK_CONTRACT, choose_global_verdict


def _load_historical_inference(
    settings: Settings,
    manifest: list[dict[str, Any]],
) -> list[InferenceResult]:
    version = importlib.metadata.version("TotalSegmentator")
    results: list[InferenceResult] = []
    for record in manifest:
        case_uid = str(record["case_uid"])
        for task, classes_tuple in TASK_CONTRACT.items():
            classes = list(classes_tuple)
            result_path = settings.path("artifacts_dir") / case_uid / f"{task}.inference.json"
            if not result_path.is_file():
                results.append(
                    InferenceResult(
                        case_uid=case_uid,
                        task=task,
                        requested_classes=classes,
                        device_requested="unknown",
                        device_used="not_run",
                        duration_seconds=0.0,
                        return_code=75,
                        output_dir="",
                        log_path="",
                        resolution_mode="not_run",
                        error="historical_inference_record_missing",
                        failure_category="resources",
                        provenance_status="INCOMPLETE",
                    )
                )
                continue
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            result = InferenceResult.from_dict(payload)
            if result.return_code in {74, 75}:
                result.failure_category = "resources"
            output_dir = settings.root / result.output_dir
            mask_hashes = {
                structure: sha256_file(output_dir / f"{structure}.nii.gz")
                for structure in classes
                if (output_dir / f"{structure}.nii.gz").is_file()
            }
            report_exists = bool(
                result.native_report_path
                and (settings.root / result.native_report_path).is_file()
            )
            if not result.provenance_matches(
                case_uid=case_uid,
                source_nifti_sha256=str(record["nifti_sha256"]),
                task=task,
                requested_classes=classes,
                totalsegmentator_version=version,
                actual_mask_sha256=mask_hashes,
                native_report_exists=report_exists,
            ):
                result.mark_stale("historical_provenance_incomplete_or_incompatible")
            results.append(result)
    return results


def _evaluate_existing_masks(
    settings: Settings,
    manifest: list[dict[str, Any]],
    inference: list[InferenceResult],
) -> list[MaskQCResult]:
    by_key = {(item.case_uid, item.task): item for item in inference}
    results: list[MaskQCResult] = []
    for record in manifest:
        source_path = settings.root / record["nifti_path"]
        for task, classes in TASK_CONTRACT.items():
            run = by_key[(record["case_uid"], task)]
            output_dir = settings.root / run.output_dir if run.output_dir else Path("/__missing__")
            for structure in classes:
                results.append(
                    evaluate_mask(
                        record["case_uid"],
                        structure,
                        source_path,
                        output_dir / f"{structure}.nii.gz",
                        float(settings.segmentation["largest_component_warn_fraction"]),
                        int(settings.segmentation["max_components_warn"]),
                        inference=run,
                        source_sha256=str(record["nifti_sha256"]),
                    )
                )
    return results


def reconcile_current_state(settings: Settings) -> dict[str, Any]:
    """Reconcile current truth without launching inference or rewriting old results."""
    manifest = build_manifest(settings)
    fingerprint = collect_runtime_fingerprint(settings)
    fingerprint_path = write_runtime_fingerprint(settings, fingerprint)
    inference = _load_historical_inference(settings, manifest)
    qc = _evaluate_existing_masks(settings, manifest, inference)
    decision = choose_global_verdict(manifest, inference, qc)
    attempt_directories = list(settings.path("artifacts_dir").glob("*/attempts/*"))
    result_codes = Counter(item.return_code for item in inference)
    ram = fingerprint["platform"]["ram_bytes"]
    minimum_ram = float(settings.segmentation.get("local_native_min_ram_gb", 16.0))
    selected_device = fingerprint["device_policy"]["selected"]
    disk_free_gib = fingerprint["disk"]["free_bytes"] / (1024 ** 3)
    disk_ok = disk_free_gib >= float(settings.segmentation["min_start_free_gb"])
    ram_ok = bool(
        selected_device == "gpu"
        or (ram is not None and ram / (1024 ** 3) >= minimum_ram)
    )
    native_retry_safe = bool(disk_ok and ram_ok)
    sanitized = build_sanitized_review(manifest, fingerprint, inference, qc, decision)
    sanitized_path = write_sanitized_review(settings, sanitized)
    status: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": fingerprint["generated_at_utc"],
        "inference_launched": False,
        "historical_results_modified": False,
        "runtime_fingerprint": str(fingerprint_path.relative_to(settings.root)),
        "sanitized_review": str(sanitized_path.relative_to(settings.root)),
        "runtime": {
            "python": fingerprint["python"]["version"],
            "deepbridge": fingerprint["deepbridge_version"],
            "totalsegmentator_package": fingerprint["totalsegmentator"]["package_version"],
            "totalsegmentator_cli": fingerprint["totalsegmentator"]["cli_version"],
            "torch": fingerprint["torch"]["version"],
            "device_policy": fingerprint["device_policy"],
            "cuda_available": fingerprint["torch"]["cuda_available"],
            "mps_available": fingerprint["torch"]["mps_available"],
            "totalsegmentator_mps_supported": fingerprint["torch"][
                "totalsegmentator_mps_supported"
            ],
            "mps_support_reason": fingerprint["torch"]["mps_support_reason"],
            "ram_bytes": ram,
            "swap": fingerprint["platform"]["swap"],
            "disk_free_bytes": fingerprint["disk"]["free_bytes"],
        },
        "data_provenance": {
            "case_count": len(manifest),
            "verified_cases": sum(
                record.get("conversion_provenance_status") == "VERIFIED"
                for record in manifest
            ),
            "status_by_case": {
                record["case_uid"]: record.get("conversion_provenance_status")
                for record in manifest
            },
        },
        "historical_attempts": {
            "canonical_task_records": len(inference),
            "isolated_attempt_directories": len(attempt_directories),
            "return_codes": {str(code): count for code, count in sorted(result_codes.items())},
            "native_standard_completed_with_verified_provenance": sum(
                item.return_code == 0
                and item.resolution_mode in {"native", "standard"}
                and item.provenance_status == "VERIFIED"
                for item in inference
            ),
            "stale_unverified": sum(
                item.provenance_status == "STALE_UNVERIFIED" for item in inference
            ),
        },
        "retry_gate": {
            "disk_preflight_pass": disk_ok,
            "ram_preflight_pass": ram_ok,
            "native_retry_safe_on_current_host": native_retry_safe,
            "reason": (
                "safe_preflight_passed"
                if native_retry_safe
                else "current_host_below_local_native_safety_gate_after_prior_resource_failures"
            ),
        },
        **decision.to_dict(),
    }
    json_path = settings.path("runtime_retry_status_json")
    json_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    make_private(json_path)
    md_path = settings.path("runtime_retry_status_md")
    lines = [
        "# Current runtime and retry status",
        "",
        f"- Verdict exact : `{decision.global_verdict}`",
        f"- TotalSegmentator package/CLI : `{status['runtime']['totalsegmentator_package']}` / "
        f"`{status['runtime']['totalsegmentator_cli']}`",
        f"- Device AUTO effectif : `{selected_device}` (CUDA={status['runtime']['cuda_available']}, "
        f"MPS TotalSegmentator supporté={status['runtime']['totalsegmentator_mps_supported']})",
        f"- RAM : {ram / (1024 ** 3):.2f} GiB" if ram else "- RAM : inconnue",
        f"- Disque libre : {disk_free_gib:.2f} GiB",
        f"- Provenance DICOM→NIfTI vérifiée : "
        f"{status['data_provenance']['verified_cases']}/{len(manifest)} cas",
        f"- Tâches historiques : {len(inference)}; résultats `STALE_UNVERIFIED` : "
        f"{status['historical_attempts']['stale_unverified']}",
        "- Nouvelle inférence lancée : non",
        f"- Retry natif standard sûr sur cet hôte : {'oui' if native_retry_safe else 'non'}",
        "",
        "## Motifs",
        "",
        *[f"- `{reason}`" for reason in decision.verdict_basis],
        "",
        "## Action suivante unique",
        "",
        decision.next_action,
        "",
        "Les rapports scientifiques historiques et les volumes médicaux n'ont pas été modifiés.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_private(md_path)
    return status
