from __future__ import annotations

import json
import re
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import nibabel as nib

from .config import Settings, ensure_private_directory, make_private
from .manifest import sha256_file
from .sanitized import DICOM_UID_PATTERN
from .segmentation.contracts import InferenceResult
from .segmentation.previews import create_overlay
from .segmentation.reporting import TASK_CONTRACT


PRIVATE_CLASSIFICATION = "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
PRIVATE_MARKER_NAME = "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"
PRIVATE_MANIFEST_NAME = "provenance_manifest.json"
EXPECTED_STRUCTURES = tuple(
    structure for structures in TASK_CONTRACT.values() for structure in structures
)
PRIVATE_FORBIDDEN_TOKENS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "PatientName",
    "PatientID",
    "CODES",
    "clinical_code",
    "scan_date",
    "intervention_date",
    "source_folder",
    "nifti_path",
)
NATIVE_REPORT_PRIVATE_KEYS = {
    "input",
    "output",
    *(token.lower() for token in PRIVATE_FORBIDDEN_TOKENS),
}
DATE_LIKE_PATTERN = re.compile(r"\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")
PATIENT_ALIAS_PATTERN = re.compile(r"\bpatient[_ -]?\d+\b", re.I)
ABSOLUTE_PATH_PATTERN = re.compile(
    r"(?:^|[\s\"'])(?:/Users/|/home/|/content/|/mnt/|[A-Za-z]:\\)"
)


class PrivateArtifactError(RuntimeError):
    """A private artifact could not be persisted without breaking its contract."""


def _zip_info(name: str, mode: int = 0o600) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = mode << 16
    return info


def _inside_root(root: Path, relative: str) -> Path:
    if not relative:
        raise PrivateArtifactError("private_artifact_path_missing")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise PrivateArtifactError("private_artifact_path_outside_project_root")
    return candidate


def _validate_sensitive_free_text(raw: bytes, label: str) -> None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PrivateArtifactError(f"{label}_must_be_utf8_json") from exc
    lowered = text.lower()
    found = [
        token for token in PRIVATE_FORBIDDEN_TOKENS if token.lower() in lowered
    ]
    if found:
        raise PrivateArtifactError(f"{label}_contains_forbidden_fields")
    if DICOM_UID_PATTERN.search(text):
        raise PrivateArtifactError(f"{label}_contains_dicom_uid")
    if DATE_LIKE_PATTERN.search(text):
        raise PrivateArtifactError(f"{label}_contains_date_like_value")
    if PATIENT_ALIAS_PATTERN.search(text):
        raise PrivateArtifactError(f"{label}_contains_patient_alias")
    if ABSOLUTE_PATH_PATTERN.search(text):
        raise PrivateArtifactError(f"{label}_contains_absolute_path")
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        raise PrivateArtifactError(f"{label}_must_be_json") from exc


def _private_native_report(raw: bytes, task: str) -> tuple[bytes, list[str]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrivateArtifactError(f"native_report_{task}_must_be_json") from exc
    removed_fields: list[str] = []

    def scrub(value: Any, prefix: str = "") -> Any:
        if isinstance(value, dict):
            clean: dict[str, Any] = {}
            for key, item in value.items():
                field = str(key)
                qualified = f"{prefix}.{field}" if prefix else field
                if field.lower() in NATIVE_REPORT_PRIVATE_KEYS:
                    removed_fields.append(qualified)
                    continue
                clean[field] = scrub(item, qualified)
            return clean
        if isinstance(value, list):
            return [scrub(item, prefix) for item in value]
        return value

    clean_payload = scrub(payload)
    clean_bytes = (
        json.dumps(clean_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    _validate_sensitive_free_text(clean_bytes, f"native_report_{task}")
    return clean_bytes, sorted(removed_fields)


def _validate_mask_header(mask_path: Path, structure: str) -> None:
    try:
        image = nib.load(str(mask_path))
        header_text = "\n".join(
            str(image.header[field])
            for field in ("descrip", "aux_file", "intent_name")
            if field in image.header
        )
        extension_values = []
        for extension in image.header.extensions:
            content = extension.get_content()
            extension_values.append(
                content.decode("utf-8", errors="ignore")
                if isinstance(content, bytes)
                else str(content)
            )
        extension_text = "\n".join(extension_values)
    except Exception as exc:
        raise PrivateArtifactError(
            f"private_mask_header_invalid:{structure}:{type(exc).__name__}"
        ) from exc
    metadata = header_text + "\n" + extension_text
    lowered_metadata = metadata.lower()
    if any(token.lower() in lowered_metadata for token in PRIVATE_FORBIDDEN_TOKENS):
        raise PrivateArtifactError(f"private_mask_header_sensitive:{structure}")
    if DICOM_UID_PATTERN.search(metadata) or DATE_LIKE_PATTERN.search(metadata):
        raise PrivateArtifactError(f"private_mask_header_identifier:{structure}")
    if PATIENT_ALIAS_PATTERN.search(metadata) or ABSOLUTE_PATH_PATTERN.search(metadata):
        raise PrivateArtifactError(f"private_mask_header_patient_path:{structure}")


def _task_files(
    settings: Settings,
    inference: list[InferenceResult],
) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, bytes]]:
    records: list[dict[str, Any]] = []
    mask_paths: dict[str, Path] = {}
    report_payloads: dict[str, bytes] = {}
    by_task = {result.task: result for result in inference}
    for task, structures in TASK_CONTRACT.items():
        result = by_task[task]
        output_dir = (
            _inside_root(settings.root, result.output_dir) if result.output_dir else None
        )
        masks: list[dict[str, Any]] = []
        missing: list[str] = []
        for structure in structures:
            mask_path = output_dir / f"{structure}.nii.gz" if output_dir else None
            if mask_path is None or not mask_path.is_file():
                missing.append(structure)
                continue
            _validate_mask_header(mask_path, structure)
            actual_sha256 = sha256_file(mask_path)
            declared_sha256 = result.mask_sha256.get(structure, "")
            if declared_sha256 and declared_sha256 != actual_sha256:
                raise PrivateArtifactError(
                    f"private_mask_checksum_mismatch:{task}:{structure}"
                )
            archive_path = f"masks/{structure}.nii.gz"
            masks.append(
                {
                    "structure": structure,
                    "archive_path": archive_path,
                    "sha256": actual_sha256,
                    "size_bytes": mask_path.stat().st_size,
                }
            )
            mask_paths[structure] = mask_path

        native_report: dict[str, Any] | None = None
        if result.native_report_path:
            report_path = _inside_root(settings.root, result.native_report_path)
            if report_path.is_file():
                private_report, removed_fields = _private_native_report(
                    report_path.read_bytes(), task
                )
                archive_path = f"native_reports/{task}.totalsegmentator.json"
                native_report = {
                    "archive_path": archive_path,
                    "sha256": sha256(private_report).hexdigest(),
                    "size_bytes": len(private_report),
                    "removed_private_fields": removed_fields,
                }
                report_payloads[task] = private_report

        records.append(
            {
                "task": task,
                "totalsegmentator_version": result.totalsegmentator_version,
                "resolution_mode": result.resolution_mode,
                "device": result.device_used,
                "return_code": result.return_code,
                "provenance_status": result.provenance_status,
                "masks": masks,
                "missing_structures": missing,
                "native_report": native_report,
            }
        )
    return records, mask_paths, report_payloads


def write_private_artifact_bundle(
    settings: Settings,
    output_dir: Path,
    *,
    case_uid: str,
    source_path: Path,
    source_sha256: str,
    dimensions: list[int],
    spacing: list[float],
    inference: list[InferenceResult],
    include_previews: bool,
) -> Path:
    ensure_private_directory(output_dir)
    task_records, mask_paths, report_payloads = _task_files(settings, inference)
    preview_paths: dict[str, Path] = {}
    preview_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="private-previews-", dir=output_dir) as temp:
        preview_root = Path(temp)
        if include_previews:
            for structure in EXPECTED_STRUCTURES:
                mask_path = mask_paths.get(structure)
                if mask_path is None:
                    preview_records.append(
                        {"structure": structure, "status": "NOT_CREATED_MASK_MISSING"}
                    )
                    continue
                preview_path = preview_root / f"{structure}.png"
                try:
                    create_overlay(source_path, mask_path, preview_path, structure)
                except Exception as exc:
                    preview_records.append(
                        {
                            "structure": structure,
                            "status": "NOT_CREATED_PREVIEW_ERROR",
                            "error_type": type(exc).__name__,
                        }
                    )
                else:
                    archive_path = f"previews/{structure}.png"
                    preview_paths[structure] = preview_path
                    preview_records.append(
                        {
                            "structure": structure,
                            "status": "CREATED",
                            "archive_path": archive_path,
                            "sha256": sha256_file(preview_path),
                        }
                    )

        present_structures = sorted(mask_paths)
        missing_structures = sorted(set(EXPECTED_STRUCTURES) - set(mask_paths))
        manifest = {
            "schema_version": 1,
            "classification": PRIVATE_CLASSIFICATION,
            "case_uid": case_uid,
            "source_fingerprint": {
                "sha256": source_sha256,
                "dimensions": dimensions,
                "spacing": spacing,
            },
            "source_nifti_included": False,
            "expected_structures": list(EXPECTED_STRUCTURES),
            "present_structures": present_structures,
            "missing_structures": missing_structures,
            "tasks": task_records,
            "previews_requested": include_previews,
            "previews": preview_records,
            "preview_status_does_not_affect_case_verdict": True,
        }
        manifest_bytes = (
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        _validate_sensitive_free_text(manifest_bytes, "private_manifest")
        marker = (
            PRIVATE_CLASSIFICATION
            + "\n\nContains derived medical masks and optional QC overlays. "
            "Keep private. Never send this bundle for external review.\n"
        ).encode("utf-8")
        bundle_path = (
            output_dir / f"deepbridge_cuda_private_artifacts_{case_uid}.zip"
        )
        with zipfile.ZipFile(
            bundle_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr(_zip_info(PRIVATE_MARKER_NAME), marker)
            archive.writestr(_zip_info(PRIVATE_MANIFEST_NAME), manifest_bytes)
            for structure in sorted(mask_paths):
                archive.writestr(
                    _zip_info(f"masks/{structure}.nii.gz"),
                    mask_paths[structure].read_bytes(),
                )
            for task in sorted(report_payloads):
                archive.writestr(
                    _zip_info(f"native_reports/{task}.totalsegmentator.json"),
                    report_payloads[task],
                )
            for structure in sorted(preview_paths):
                archive.writestr(
                    _zip_info(f"previews/{structure}.png"),
                    preview_paths[structure].read_bytes(),
                )
        make_private(bundle_path)
    verify_private_artifact_bundle(bundle_path)
    return bundle_path


def verify_private_artifact_bundle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PrivateArtifactError("private_artifact_bundle_missing")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(name.endswith("/") for name in names):
            raise PrivateArtifactError("private_artifact_member_list_invalid")
        if PRIVATE_MARKER_NAME not in names or PRIVATE_MANIFEST_NAME not in names:
            raise PrivateArtifactError("private_artifact_contract_files_missing")
        manifest_bytes = archive.read(PRIVATE_MANIFEST_NAME)
        _validate_sensitive_free_text(manifest_bytes, "private_manifest")
        manifest = json.loads(manifest_bytes)
        if manifest.get("classification") != PRIVATE_CLASSIFICATION:
            raise PrivateArtifactError("private_artifact_classification_missing")
        if manifest.get("source_nifti_included") is not False:
            raise PrivateArtifactError("private_artifact_source_exclusion_missing")
        allowed = {PRIVATE_MARKER_NAME, PRIVATE_MANIFEST_NAME}
        allowed.update(f"masks/{item}.nii.gz" for item in EXPECTED_STRUCTURES)
        allowed.update(
            f"native_reports/{task}.totalsegmentator.json" for task in TASK_CONTRACT
        )
        allowed.update(f"previews/{item}.png" for item in EXPECTED_STRUCTURES)
        unexpected = sorted(set(names) - allowed)
        if unexpected:
            raise PrivateArtifactError("private_artifact_unexpected_members")
        manifest_masks = {
            item["structure"]: item
            for task in manifest.get("tasks", [])
            for item in task.get("masks", [])
        }
        present = sorted(
            name.removeprefix("masks/").removesuffix(".nii.gz")
            for name in names
            if name.startswith("masks/")
        )
        if present != sorted(manifest.get("present_structures", [])):
            raise PrivateArtifactError("private_artifact_present_mask_mismatch")
        expected_missing = sorted(set(EXPECTED_STRUCTURES) - set(present))
        if expected_missing != sorted(manifest.get("missing_structures", [])):
            raise PrivateArtifactError("private_artifact_missing_mask_mismatch")
        for structure in present:
            member = f"masks/{structure}.nii.gz"
            actual = sha256(archive.read(member)).hexdigest()
            if manifest_masks.get(structure, {}).get("sha256") != actual:
                raise PrivateArtifactError(
                    f"private_artifact_mask_checksum_invalid:{structure}"
                )
        for task in manifest.get("tasks", []):
            report = task.get("native_report")
            if report:
                report_bytes = archive.read(report["archive_path"])
                _validate_sensitive_free_text(
                    report_bytes, f"native_report_{task.get('task', '')}"
                )
                if sha256(report_bytes).hexdigest() != report.get("sha256"):
                    raise PrivateArtifactError(
                        f"private_artifact_report_checksum_invalid:{task.get('task', '')}"
                    )
        for preview in manifest.get("previews", []):
            if preview.get("status") == "CREATED" and sha256(
                archive.read(preview["archive_path"])
            ).hexdigest() != preview.get("sha256"):
                raise PrivateArtifactError(
                    f"private_artifact_preview_checksum_invalid:{preview.get('structure', '')}"
                )
        return manifest


def verify_sanitized_result_bundle(path: Path) -> None:
    expected = {
        "README.md",
        "case_result.json",
        "runtime_fingerprint_gpu.json",
    }
    if not path.is_file():
        raise ValueError("sanitized_result_bundle_missing")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("sanitized_result_bundle_members_invalid")
        forbidden = ("masks/", "previews/", "native_reports/", "private")
        if any(any(token in name.lower() for token in forbidden) for name in names):
            raise ValueError("private_artifact_in_sanitized_result_bundle")
