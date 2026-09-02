from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .clinical import write_clinical_summary
from .config import ensure_private_directory, load_settings, make_private
from .data_truth import write_data_truth
from .manifest import build_manifest, write_manifest
from .plaque import quantify_case_plaque
from .reconciliation import reconcile_current_state
from .runtime import (
    DevicePolicyError,
    collect_runtime_fingerprint,
    configured_device_policy,
    write_runtime_fingerprint,
)
from .segmentation.contracts import InferenceResult, MaskQCResult
from .segmentation.qc import evaluate_mask
from .segmentation.reporting import write_reports
from .segmentation.runner import ResourceGateError, run_task

if TYPE_CHECKING:
    from .cuda_benchmark import CudaBenchmarkBundles


def prepare() -> list[dict]:
    settings = load_settings()
    clinical = write_clinical_summary(settings)
    manifest = build_manifest(settings)
    write_manifest(settings, manifest)
    print(
        f"Prepared {len(manifest)} cases; clinical rows={clinical['real_data_rows']}; "
        f"with CODES={clinical['rows_with_codes']}",
        flush=True,
    )
    return manifest


def benchmark(force: bool = False, device_override: str | None = None) -> str:
    from .segmentation.previews import create_overlay

    settings = load_settings()
    manifest = prepare()
    if len(manifest) != 3 or any(record["qc_status"] == "FAIL" for record in manifest):
        empty_path = settings.path("verdict_json")
        empty_path.write_text(
            json.dumps(
                {
                    "global_verdict": "BLOCKED_DATA",
                    "verdict_basis": ["manifest_data_or_conversion_provenance_gate_failed"],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        make_private(empty_path)
        return "BLOCKED_DATA"
    groups = [
        (settings.segmentation["cca_task"], list(settings.segmentation["cca_classes"])),
        (settings.segmentation["ica_task"], list(settings.segmentation["ica_classes"])),
    ]
    inference: list[InferenceResult] = []
    inference_by_case_task: dict[tuple[str, str], InferenceResult] = {}
    qc_results: list[MaskQCResult] = []
    for task, classes in groups:
        for record in manifest:
            source_path = settings.root / record["nifti_path"]
            try:
                result = run_task(
                    settings,
                    record["case_uid"],
                    source_path,
                    task,
                    classes,
                    force,
                    device_override,
                )
            except (ResourceGateError, DevicePolicyError) as exc:
                case_dir = settings.path("artifacts_dir") / record["case_uid"]
                attempt_root = case_dir / "attempts" / f"preflight_{time.time_ns()}_{task}"
                output_dir = attempt_root / "output"
                ensure_private_directory(output_dir)
                result = InferenceResult(
                    case_uid=record["case_uid"],
                    task=task,
                    requested_classes=classes,
                    device_requested=configured_device_policy(settings, device_override),
                    device_used="not_run",
                    duration_seconds=0.0,
                    return_code=75,
                    output_dir=str(output_dir.relative_to(settings.root)),
                    log_path="",
                    resolution_mode="not_run",
                    error=f"not_run_resource_preflight:{exc}",
                    failure_category="resources",
                    source_nifti_sha256=str(record["nifti_sha256"]),
                    provenance_status="INCOMPLETE",
                )
                attempt_result = attempt_root / "inference.json"
                attempt_result.write_text(
                    json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                make_private(attempt_result)
            inference.append(result)
            inference_by_case_task[(record["case_uid"], task)] = result

    ensure_private_directory(settings.path("previews_dir"))
    for task, classes in groups:
        for record in manifest:
            source_path = settings.root / record["nifti_path"]
            run = inference_by_case_task[(record["case_uid"], task)]
            output_dir = settings.root / run.output_dir
            for structure in classes:
                mask_path = output_dir / f"{structure}.nii.gz"
                result = evaluate_mask(
                    record["case_uid"],
                    structure,
                    source_path,
                    mask_path,
                    float(settings.segmentation["largest_component_warn_fraction"]),
                    int(settings.segmentation["max_components_warn"]),
                    inference=run,
                    source_sha256=str(record["nifti_sha256"]),
                )
                if result.non_empty and result.geometry_matches_source:
                    preview_path = (
                        settings.path("previews_dir")
                        / record["case_uid"]
                        / f"{structure}.png"
                    )
                    try:
                        create_overlay(
                            source_path,
                            mask_path,
                            preview_path,
                            f"{record['case_uid']} — {structure}",
                        )
                        result.preview_path = str(preview_path.relative_to(settings.root))
                    except Exception as exc:
                        result.warnings.append(f"preview_error:{type(exc).__name__}")
                qc_results.append(result)
    verdict = write_reports(settings, manifest, inference, qc_results)
    print(f"Global verdict: {verdict}", flush=True)
    return verdict


def fingerprint() -> None:
    settings = load_settings()
    output = write_runtime_fingerprint(settings, collect_runtime_fingerprint(settings))
    print(output, flush=True)


def reconcile() -> str:
    settings = load_settings()
    status = reconcile_current_state(settings)
    print(f"Current verdict: {status['global_verdict']}", flush=True)
    return str(status["global_verdict"])


def complete_existing_geometry(
    case_uid: str,
    imported_version: str,
    total_masks_root: Path,
) -> Path:
    """Validate existing centerlines and derive sections without running VMTK or a model."""

    from .geometry.centerline_completion import complete_imported_geometry

    settings = load_settings()
    result = complete_imported_geometry(
        project_root=settings.root,
        case_uid=case_uid,
        imported_version=imported_version,
        total_masks_root=total_masks_root.expanduser().resolve(),
    )
    print(f"derived_geometry_result={result}", flush=True)
    return result


def cuda_case(
    case_uid: str,
    nifti_path: Path,
    expected_sha256: str,
    output_dir: Path | None,
    include_private_previews: bool,
) -> CudaBenchmarkBundles:
    from .cuda_benchmark import run_cuda_case_benchmark

    settings = load_settings()
    destination = output_dir or settings.root / "cuda_results" / case_uid
    bundles = run_cuda_case_benchmark(
        settings,
        case_uid=case_uid,
        source_path=nifti_path.expanduser().resolve(),
        expected_sha256=expected_sha256,
        output_dir=destination.expanduser().resolve(),
        include_private_previews=include_private_previews,
    )
    print(f"sanitized_bundle={bundles.sanitized_bundle}", flush=True)
    print(f"private_artifact_bundle={bundles.private_artifact_bundle}", flush=True)
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepBridge2026 research pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare", help="Build stable case manifest and clinical truth summary")
    subparsers.add_parser(
        "data-truth",
        help="Write private case/CODES truth and minimal validation-candidate reports",
    )
    subparsers.add_parser("fingerprint", help="Write runtime fingerprint without inference")
    subparsers.add_parser(
        "reconcile",
        help="Reconcile runtime, historical provenance and retry gate without inference",
    )
    benchmark_parser = subparsers.add_parser("benchmark", help="Run TotalSegmentator and QC")
    benchmark_parser.add_argument("--force", action="store_true", help="Re-run existing outputs")
    benchmark_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu", "mps"),
        help="Override config/DEEPBRIDGE_DEVICE for this run",
    )
    cuda_parser = subparsers.add_parser(
        "cuda-case",
        help="Run the authorized single-case native CUDA benchmark and sanitized QC",
    )
    cuda_parser.add_argument("--case-uid", required=True)
    cuda_parser.add_argument("--nifti", required=True, type=Path)
    cuda_parser.add_argument("--expected-sha256", required=True)
    cuda_parser.add_argument("--output-dir", type=Path)
    cuda_parser.add_argument(
        "--private-previews",
        action="store_true",
        help="Include optional derived-medical QC overlays only in the private bundle",
    )
    geometry_parser = subparsers.add_parser(
        "complete-existing-geometry",
        help=(
            "Validate immutable existing centerlines and derive native sections; "
            "does not run VMTK or inference"
        ),
    )
    geometry_parser.add_argument("--case-uid", required=True)
    geometry_parser.add_argument("--imported-version", required=True)
    geometry_parser.add_argument(
        "--total-masks-root",
        required=True,
        type=Path,
        help="Local directory containing the four checksum-declared TotalSegmentator masks",
    )
    plaque_parser = subparsers.add_parser(
        "quantify-plaque",
        help="Quantify a verified imported plaque mask without model inference",
    )
    plaque_parser.add_argument("--case-uid", required=True)
    ingest_parser = subparsers.add_parser(
        "ingest-batch-results",
        help=(
            "Verify, immutably import, and complete the configured downloaded "
            "batch results without running inference"
        ),
    )
    ingest_parser.add_argument(
        "--input-dir",
        type=Path,
        help="Must be the project root containing the downloaded result ZIPs",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "data-truth":
        truth_path, validation_path = write_data_truth(load_settings().root)
        print(f"data_truth={truth_path}", flush=True)
        print(f"validation_candidates={validation_path}", flush=True)
    elif args.command == "quantify-plaque":
        print(
            f"plaque_quantification={quantify_case_plaque(load_settings().root, args.case_uid)}",
            flush=True,
        )
    elif args.command == "fingerprint":
        fingerprint()
    elif args.command == "reconcile":
        reconcile()
    elif args.command == "benchmark":
        benchmark(force=args.force, device_override=args.device)
    elif args.command == "cuda-case":
        from .cuda_benchmark import CudaBenchmarkRefused

        try:
            cuda_case(
                args.case_uid,
                args.nifti,
                args.expected_sha256,
                args.output_dir,
                args.private_previews,
            )
        except CudaBenchmarkRefused as exc:
            parser.error(str(exc))
    elif args.command == "complete-existing-geometry":
        complete_existing_geometry(
            args.case_uid,
            args.imported_version,
            args.total_masks_root,
        )
    elif args.command == "ingest-batch-results":
        from .batch_ingest import ingest_batch_results

        report = ingest_batch_results(load_settings().root, args.input_dir)
        payload = json.loads(report.read_text(encoding="utf-8"))
        print(f"batch_ingest_report={report}", flush=True)
        print(json.dumps(payload["cases"], indent=2), flush=True)
        if not payload["all_pass"]:
            parser.error("batch_result_ingest_failed; inspect the report above")


if __name__ == "__main__":
    main()
