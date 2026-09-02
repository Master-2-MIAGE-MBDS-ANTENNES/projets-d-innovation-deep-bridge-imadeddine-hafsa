from __future__ import annotations

import json
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .config import Settings, ensure_private_directory, make_private
from .cuda_artifacts import (
    verify_sanitized_result_bundle,
    write_private_artifact_bundle,
)
from .manifest import sha256_file
from .runtime import collect_runtime_fingerprint, select_device
from .sanitized import DICOM_UID_PATTERN, FORBIDDEN_EXPORT_TOKENS
from .segmentation.contracts import InferenceResult, MaskQCResult
from .segmentation.qc import evaluate_mask
from .segmentation.reporting import TASK_CONTRACT, exact_coverage_errors
from .segmentation.runner import ResourceGateError, run_task


REQUIRED_TOTALSEGMENTATOR_VERSION = "2.18.0"
CASE_VERDICTS = {
    "RETRY_TOTALSEG_CAPABLE_DEVICE",
    "NEED_SECOND_MODEL",
    "GO_GEOMETRY_CASE",
}
CASE_NEXT_ACTIONS = {
    "RETRY_TOTALSEG_CAPABLE_DEVICE": (
        "Corriger la capacité CUDA/VRAM/runtime puis relancer uniquement ce cas en "
        "mode natif, sans fallback CPU ni réduction de résolution."
    ),
    "NEED_SECOND_MODEL": (
        "Évaluer séparément un second modèle sous le même contrat mono-cas; ne pas "
        "lancer la géométrie."
    ),
    "GO_GEOMETRY_CASE": (
        "Soumettre ce cas et son bundle sanitized à la revue géométrique expérimentale, "
        "sans modifier le verdict global trois-cas."
    ),
}
DATE_LIKE_PATTERN = re.compile(r"\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")
PATIENT_ALIAS_PATTERN = re.compile(r"\bpatient[_ -]?\d+\b", re.I)
ABSOLUTE_PATH_PATTERN = re.compile(r"(?:^|[\s\"'])(?:/Users/|/home/|/content/|/mnt/|[A-Za-z]:\\)")


class CudaBenchmarkRefused(RuntimeError):
    """The single-case benchmark was refused before medical inference."""


@dataclass(frozen=True)
class CudaBenchmarkBundles:
    sanitized_bundle: Path
    private_artifact_bundle: Path


@dataclass(frozen=True)
class CaseVerdictDecision:
    case_verdict: str
    verdict_basis: list[str]
    next_action: str

    def __post_init__(self) -> None:
        if self.case_verdict not in CASE_VERDICTS:
            raise ValueError(f"Invalid case verdict: {self.case_verdict}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_expected_sha256(value: str) -> str:
    normalized = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", normalized):
        raise CudaBenchmarkRefused("expected_sha256_must_be_64_lower_or_upper_hex_characters")
    return normalized


def _validate_case_uid(value: str) -> str:
    if re.fullmatch(r"case_[0-9a-f]{20}", value) is None:
        raise CudaBenchmarkRefused("case_uid_must_match_pseudonymous_contract")
    return value


def _validate_source(source_path: Path, expected_sha256: str) -> tuple[str, list[int], list[float]]:
    if not source_path.is_file():
        raise CudaBenchmarkRefused("nifti_input_file_not_found")
    if not (source_path.name.endswith(".nii") or source_path.name.endswith(".nii.gz")):
        raise CudaBenchmarkRefused("input_must_be_a_nifti_file")
    expected = _validate_expected_sha256(expected_sha256)
    actual = sha256_file(source_path)
    if actual != expected:
        raise CudaBenchmarkRefused("source_sha256_mismatch_inference_refused")
    try:
        image = nib.load(str(source_path))
        dimensions = [int(value) for value in image.shape[:3]]
        spacing = [round(float(value), 6) for value in image.header.get_zooms()[:3]]
        affine_finite = bool(np.isfinite(image.affine).all())
    except Exception as exc:
        raise CudaBenchmarkRefused(
            f"nifti_header_validation_failed:{type(exc).__name__}"
        ) from exc
    if len(image.shape) != 3 or any(value <= 0 for value in dimensions + spacing):
        raise CudaBenchmarkRefused("nifti_geometry_invalid")
    if not affine_finite:
        raise CudaBenchmarkRefused("nifti_affine_nonfinite")
    return actual, dimensions, spacing


def _assert_cuda_runtime(settings: Settings) -> dict[str, Any]:
    fingerprint = collect_runtime_fingerprint(settings)
    python_version = str(fingerprint["python"]["version"])
    if not re.fullmatch(r"3\.12(?:\.\d+)?", python_version):
        raise CudaBenchmarkRefused(f"python_3_12_required:{python_version}")
    package_version = fingerprint["totalsegmentator"]["package_version"]
    cli_version = fingerprint["totalsegmentator"]["cli_version"]
    if package_version != REQUIRED_TOTALSEGMENTATOR_VERSION:
        raise CudaBenchmarkRefused(
            f"totalsegmentator_package_version_mismatch:{package_version}"
        )
    if cli_version != REQUIRED_TOTALSEGMENTATOR_VERSION:
        raise CudaBenchmarkRefused(f"totalsegmentator_cli_version_mismatch:{cli_version}")
    torch = fingerprint["torch"]
    selected = select_device("auto", "total", torch)
    if not torch.get("cuda_available") or selected != "gpu":
        raise CudaBenchmarkRefused("cuda_gpu_required_auto_policy_did_not_select_gpu")
    if int(torch.get("cuda_device_count", 0)) < 1:
        raise CudaBenchmarkRefused("cuda_device_inventory_empty")
    resolution = str(settings.segmentation.get("resolution_mode", ""))
    if resolution != "native":
        raise CudaBenchmarkRefused("cuda_benchmark_requires_native_resolution")
    capabilities = fingerprint["totalsegmentator"]["capabilities"]
    flags = capabilities.get("flags", {})
    mandatory_flags = {
        "roi_subset",
        "robust_crop",
        "report",
        "nr_thr_saving",
        "higher_order_resampling",
    }
    missing_flags = sorted(flag for flag in mandatory_flags if not flags.get(flag))
    if missing_flags:
        raise CudaBenchmarkRefused(
            "totalsegmentator_required_capabilities_missing:" + ",".join(missing_flags)
        )
    expected_classes = {task: set(classes) for task, classes in TASK_CONTRACT.items()}
    actual_classes = {
        task: set(classes) for task, classes in capabilities.get("class_contract", {}).items()
    }
    if any(actual_classes.get(task) != classes for task, classes in expected_classes.items()):
        raise CudaBenchmarkRefused("totalsegmentator_class_contract_mismatch")
    return fingerprint


def _not_run_result(
    *,
    case_uid: str,
    task: str,
    source_sha256: str,
    reason: str,
    failure_category: str,
) -> InferenceResult:
    return InferenceResult(
        case_uid=case_uid,
        task=task,
        requested_classes=list(TASK_CONTRACT[task]),
        device_requested="auto",
        device_used="not_run",
        duration_seconds=0.0,
        return_code=75 if failure_category == "resources" else 70,
        output_dir="",
        log_path="",
        resolution_mode="not_run",
        error=reason,
        failure_category=failure_category,
        source_nifti_sha256=source_sha256,
        totalsegmentator_version=REQUIRED_TOTALSEGMENTATOR_VERSION,
        provenance_status="INCOMPLETE",
    )


def choose_case_verdict(
    case_uid: str,
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
) -> CaseVerdictDecision:
    coverage = exact_coverage_errors(
        [{"case_uid": case_uid}], inference, qc, TASK_CONTRACT
    )
    coverage_failures = [key for key, values in coverage.items() if values]
    if coverage_failures:
        verdict = "RETRY_TOTALSEG_CAPABLE_DEVICE"
        return CaseVerdictDecision(
            verdict,
            ["single_case_exact_coverage_failed:" + ",".join(coverage_failures)],
            CASE_NEXT_ACTIONS[verdict],
        )
    incomplete = [
        result
        for result in inference
        if result.return_code != 0
        or result.device_used != "gpu"
        or result.resolution_mode != "native"
        or result.provenance_status != "VERIFIED"
    ]
    if incomplete:
        verdict = "RETRY_TOTALSEG_CAPABLE_DEVICE"
        categories = sorted(
            {result.failure_category or "incomplete" for result in incomplete}
        )
        return CaseVerdictDecision(
            verdict,
            [
                f"single_case_inference_incomplete:{len(incomplete)}",
                "failure_categories:" + ",".join(categories),
            ],
            CASE_NEXT_ACTIONS[verdict],
        )
    provenance_failures = [
        result
        for result in qc
        if result.provenance_status != "VERIFIED"
        or "source_checksum_mismatch" in result.critical_failures
        or "mask_checksum_mismatch" in result.critical_failures
    ]
    if provenance_failures:
        verdict = "RETRY_TOTALSEG_CAPABLE_DEVICE"
        return CaseVerdictDecision(
            verdict,
            [f"single_case_provenance_not_verified:{len(provenance_failures)}"],
            CASE_NEXT_ACTIONS[verdict],
        )
    if all(result.geometry_eligible for result in qc):
        verdict = "GO_GEOMETRY_CASE"
        return CaseVerdictDecision(
            verdict,
            ["single_case_exact_native_provenance_and_technical_qc_passed"],
            CASE_NEXT_ACTIONS[verdict],
        )
    verdict = "NEED_SECOND_MODEL"
    return CaseVerdictDecision(
        verdict,
        [
            "single_case_native_inference_complete_but_qc_insufficient:"
            f"{sum(not result.geometry_eligible for result in qc)}"
        ],
        CASE_NEXT_ACTIONS[verdict],
    )


def _safe_failure_code(result: InferenceResult) -> str:
    if result.error.startswith("cuda_resource_exhausted:"):
        return result.error
    if result.return_code == 0:
        return ""
    return f"{result.failure_category or 'runtime'}_return_code_{result.return_code}"


def _sanitized_runtime(fingerprint: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "python": fingerprint["python"]["version"],
        "deepbridge": fingerprint["deepbridge_version"],
        "totalsegmentator_package": fingerprint["totalsegmentator"]["package_version"],
        "totalsegmentator_cli": fingerprint["totalsegmentator"]["cli_version"],
        "torch": fingerprint["torch"]["version"],
        "cuda_runtime": fingerprint["torch"].get("cuda_runtime_version", ""),
        "cuda_available": fingerprint["torch"]["cuda_available"],
        "cuda_device_count": fingerprint["torch"]["cuda_device_count"],
        "cuda_devices": fingerprint["torch"]["cuda_devices"],
        "platform": {
            "system": fingerprint["platform"]["system"],
            "machine": fingerprint["platform"]["machine"],
            "cpu_count": fingerprint["platform"]["cpu_count"],
            "ram_bytes": fingerprint["platform"]["ram_bytes"],
        },
        "disk": {
            "total_bytes": fingerprint["disk"]["total_bytes"],
            "free_bytes": fingerprint["disk"]["free_bytes"],
        },
        "device_policy": {"requested": "auto", "selected": "gpu"},
    }


def build_sanitized_case_result(
    *,
    case_uid: str,
    source_sha256: str,
    dimensions: list[int],
    spacing: list[float],
    fingerprint: dict[str, Any],
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
    decision: CaseVerdictDecision,
) -> tuple[dict[str, Any], dict[str, Any]]:
    runtime = _sanitized_runtime(fingerprint)
    tasks = []
    for result in inference:
        tasks.append(
            {
                "task": result.task,
                "requested_classes": result.requested_classes,
                "device_requested": result.device_requested,
                "device_used": result.device_used,
                "duration_seconds": result.duration_seconds,
                "return_code": result.return_code,
                "failure_category": result.failure_category,
                "failure_code": _safe_failure_code(result),
                "resolution_mode": result.resolution_mode,
                "provenance_status": result.provenance_status,
                "native_report_present": bool(result.native_report_path),
                "localization_eligible": result.localization_eligible,
                "geometry_eligible": result.geometry_eligible,
                "mask_sha256": result.mask_sha256,
                "run_config": {
                    key: result.run_config.get(key)
                    for key in (
                        "task",
                        "classes",
                        "device_policy",
                        "device",
                        "resolution_mode",
                        "nr_thr_saving",
                        "resampling_order",
                        "higher_order_resampling",
                        "robust_crop",
                        "force_split",
                    )
                    if key in result.run_config
                },
            }
        )
    qc_rows = [
        {
            "structure": result.structure,
            "technical_qc": result.technical_qc,
            "mask_exists": result.mask_exists,
            "non_empty": result.non_empty,
            "voxel_count": result.voxel_count,
            "volume_mm3": result.volume_mm3,
            "connected_components": result.connected_components,
            "largest_component_fraction": result.largest_component_fraction,
            "bounding_box_voxels": result.bounding_box,
            "geometry_matches_source": result.geometry_matches_source,
            "mask_values_finite": result.mask_values_finite,
            "data_is_binary": result.data_is_binary,
            "source_values_finite": result.source_values_finite,
            "laterality_plausible": result.laterality_plausible,
            "provenance_status": result.provenance_status,
            "localization_eligible": result.localization_eligible,
            "geometry_eligible": result.geometry_eligible,
            "warnings": result.warnings,
            "critical_failures": result.critical_failures,
        }
        for result in qc
    ]
    case_result = {
        "schema_version": 1,
        "scope": "single_case_cuda_benchmark",
        "case_uid": case_uid,
        "source": {
            "sha256": source_sha256,
            "dimensions": dimensions,
            "spacing": spacing,
        },
        "tasks": tasks,
        "qc": qc_rows,
        **decision.to_dict(),
        "global_three_case_verdict_changed": False,
        "previews_included": False,
        "medical_validation_claimed": False,
    }
    validate_cuda_result_payload(runtime)
    validate_cuda_result_payload(case_result)
    return runtime, case_result


def validate_cuda_result_payload(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    found = [token for token in FORBIDDEN_EXPORT_TOKENS if token in serialized]
    if found:
        raise ValueError(f"Sensitive fields in CUDA result export: {found}")
    if DICOM_UID_PATTERN.search(serialized):
        raise ValueError("DICOM-like UID in CUDA result export")
    if DATE_LIKE_PATTERN.search(serialized):
        raise ValueError("Date-like value in CUDA result export")
    if PATIENT_ALIAS_PATTERN.search(serialized):
        raise ValueError("Patient alias in CUDA result export")
    if ABSOLUTE_PATH_PATTERN.search(serialized):
        raise ValueError("Local absolute path in CUDA result export")


def write_cuda_result_bundle(
    settings: Settings,
    output_dir: Path,
    runtime: dict[str, Any],
    case_result: dict[str, Any],
) -> Path:
    ensure_private_directory(output_dir)
    runtime_path = output_dir / "runtime_fingerprint_gpu.json"
    result_path = output_dir / "case_result.json"
    readme_path = output_dir / "README.md"
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    result_path.write_text(
        json.dumps(case_result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    readme_path.write_text(
        "# DeepBridge single-case CUDA result\n\n"
        "This bundle contains sanitized runtime and QC metadata only. It contains "
        "no source image, mask, preview, DICOM identifier, clinical field, patient "
        "date, or local path. The three-case global verdict is unchanged.\n",
        encoding="utf-8",
    )
    for path in (runtime_path, result_path, readme_path):
        make_private(path)
    case_uid = _validate_case_uid(str(case_result.get("case_uid", "")))
    bundle_path = output_dir / f"deepbridge_cuda_result_{case_uid}.zip"
    if bundle_path.exists():
        raise CudaBenchmarkRefused("sanitized_bundle_exists_no_overwrite")
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (runtime_path, result_path, readme_path):
            info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, path.read_bytes())
    make_private(bundle_path)
    verify_sanitized_result_bundle(bundle_path)
    return bundle_path


def run_cuda_case_benchmark(
    settings: Settings,
    *,
    case_uid: str,
    source_path: Path,
    expected_sha256: str,
    output_dir: Path,
    include_private_previews: bool = False,
) -> CudaBenchmarkBundles:
    case_uid = _validate_case_uid(case_uid)
    expected_outputs = (
        output_dir / f"deepbridge_cuda_result_{case_uid}.zip",
        output_dir / f"deepbridge_cuda_private_artifacts_{case_uid}.zip",
    )
    if any(path.exists() for path in expected_outputs):
        raise CudaBenchmarkRefused("case_output_exists_no_overwrite")
    source_sha256, dimensions, spacing = _validate_source(
        source_path, expected_sha256
    )
    fingerprint = _assert_cuda_runtime(settings)
    inference: list[InferenceResult] = []
    stop_reason = ""
    for task, classes_tuple in TASK_CONTRACT.items():
        if stop_reason:
            inference.append(
                _not_run_result(
                    case_uid=case_uid,
                    task=task,
                    source_sha256=source_sha256,
                    reason="not_run_after_previous_task_failure",
                    failure_category=stop_reason,
                )
            )
            continue
        try:
            result = run_task(
                settings,
                case_uid,
                source_path,
                task,
                list(classes_tuple),
                force=True,
                device_override="auto",
            )
        except ResourceGateError as exc:
            result = _not_run_result(
                case_uid=case_uid,
                task=task,
                source_sha256=source_sha256,
                reason=f"resource_preflight:{type(exc).__name__}",
                failure_category="resources",
            )
        except RuntimeError as exc:
            result = _not_run_result(
                case_uid=case_uid,
                task=task,
                source_sha256=source_sha256,
                reason=f"runtime_preflight:{type(exc).__name__}",
                failure_category="runtime",
            )
        inference.append(result)
        if result.return_code != 0:
            stop_reason = result.failure_category or "runtime"

    by_task = {result.task: result for result in inference}
    qc: list[MaskQCResult] = []
    for task, classes in TASK_CONTRACT.items():
        result = by_task[task]
        output_path = settings.root / result.output_dir if result.output_dir else Path("/__missing__")
        for structure in classes:
            qc.append(
                evaluate_mask(
                    case_uid,
                    structure,
                    source_path,
                    output_path / f"{structure}.nii.gz",
                    float(settings.segmentation["largest_component_warn_fraction"]),
                    int(settings.segmentation["max_components_warn"]),
                    inference=result,
                    source_sha256=source_sha256,
                )
            )
    decision = choose_case_verdict(case_uid, inference, qc)
    runtime, case_result = build_sanitized_case_result(
        case_uid=case_uid,
        source_sha256=source_sha256,
        dimensions=dimensions,
        spacing=spacing,
        fingerprint=fingerprint,
        inference=inference,
        qc=qc,
        decision=decision,
    )
    sanitized_bundle = write_cuda_result_bundle(
        settings, output_dir, runtime, case_result
    )
    private_artifact_bundle = write_private_artifact_bundle(
        settings,
        output_dir,
        case_uid=case_uid,
        source_path=source_path,
        source_sha256=source_sha256,
        dimensions=dimensions,
        spacing=spacing,
        inference=inference,
        include_previews=include_private_previews,
    )
    return CudaBenchmarkBundles(sanitized_bundle, private_artifact_bundle)
