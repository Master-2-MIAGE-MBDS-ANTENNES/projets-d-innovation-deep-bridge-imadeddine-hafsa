from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from deepbridge.api.imports import (
    ExternalResultImporter,
    ExternalResultImportError,
    GeometryResultImporter,
    verify_external_result_bundles,
    verify_geometry_result_bundles,
)
from deepbridge.api.geometry_versions import resolve_active_geometry_version
from deepbridge.api.imaging import MedicalArtifactRegistry, ResolvedMedicalArtifact
from deepbridge.segmentation.second_model.contracts import (
    UPSTREAM_COMMIT,
    WEIGHT_SHA256,
)


CASE_UID = "case_contract_test"
SOURCE_SHA256 = "a" * 64


def _write_bundles(root: Path, *, include_source: bool = False) -> tuple[Path, Path]:
    sanitized_path = root / f"deepbridge_carotid_result_{CASE_UID}.zip"
    private_path = root / f"deepbridge_carotid_private_artifacts_{CASE_UID}.zip"
    sanitized = {
        "schema_version": 1,
        "classification": "EXTERNAL_SANITIZED_REVIEW_ONLY",
        "case_uid": CASE_UID,
        "model": {
            "upstream_commit": UPSTREAM_COMMIT,
            "weight_sha256": WEIGHT_SHA256,
        },
        "sides": {"left": {}, "right": {}},
        "contains_masks": False,
        "contains_source": False,
    }
    with zipfile.ZipFile(sanitized_path, "w") as archive:
        archive.writestr("second_model_result.json", json.dumps(sanitized))

    mask_payload = b"non-medical-contract-test-mask"
    mask_sha256 = hashlib.sha256(mask_payload).hexdigest()
    record = {
        "structure": "lumen",
        "status": "PRODUCED",
        "archive_path": "masks/carotid_lumen_left.nii.gz",
        "provenance": {
            "case_uid": CASE_UID,
            "source_sha256": SOURCE_SHA256,
            "upstream_model_commit": UPSTREAM_COMMIT,
            "weight_sha256": WEIGHT_SHA256,
            "mask_sha256": mask_sha256,
        },
    }
    private = {
        "schema_version": 1,
        "classification": "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE",
        "case_uid": CASE_UID,
        "source_fingerprint": {"sha256": SOURCE_SHA256},
        "model": {"commit": UPSTREAM_COMMIT, "weight_sha256": WEIGHT_SHA256},
        "sides": {"left": {}, "right": {}},
        "masks": [record],
    }
    with zipfile.ZipFile(private_path, "w") as archive:
        archive.writestr(
            "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt", "DO_NOT_SHARE\n"
        )
        archive.writestr("provenance_manifest.json", json.dumps(private))
        archive.writestr(record["archive_path"], mask_payload)
        if include_source:
            archive.writestr("source.nii.gz", b"forbidden")
    return sanitized_path, private_path


def test_external_result_import_verifies_contract_hashes_and_no_overwrite(
    tmp_path: Path,
) -> None:
    sanitized, private = _write_bundles(tmp_path)
    verified = verify_external_result_bundles(
        sanitized_zip=sanitized,
        private_zip=private,
        case_uid=CASE_UID,
        source_sha256=SOURCE_SHA256,
    )
    importer = ExternalResultImporter(tmp_path)
    destination = importer.import_verified(verified)
    assert (destination / "sanitized/second_model_result.json").is_file()
    assert (destination / "private/masks/carotid_lumen_left.nii.gz").is_file()
    receipt = json.loads(
        (destination / "import_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["source_sha256"] == SOURCE_SHA256
    assert receipt["model_commit"] == UPSTREAM_COMMIT
    assert receipt["import_contract"] == "VERIFIED_NO_OVERWRITE"
    with pytest.raises(
        ExternalResultImportError, match="already_imported_no_overwrite"
    ):
        importer.import_verified(verified)


def test_external_result_import_rejects_source_payload(tmp_path: Path) -> None:
    sanitized, private = _write_bundles(tmp_path, include_source=True)
    with pytest.raises(ExternalResultImportError, match="manifest_set_mismatch"):
        verify_external_result_bundles(
            sanitized_zip=sanitized,
            private_zip=private,
            case_uid=CASE_UID,
            source_sha256=SOURCE_SHA256,
        )


def _write_geometry_contract_bundles(
    root: Path,
) -> tuple[Path, Path, Path, Path]:
    case_uid = CASE_UID
    second = root / f"deepbridge_carotid_private_artifacts_{case_uid}.zip"
    total = root / f"deepbridge_cuda_private_artifacts_{case_uid}.zip"
    second_records = []
    second_hashes: dict[str, str] = {}
    with zipfile.ZipFile(second, "w") as archive:
        for side in ("left", "right"):
            for structure in ("lumen", "plaque"):
                payload = f"non-medical-{structure}-{side}".encode()
                sha256 = hashlib.sha256(payload).hexdigest()
                path = f"masks/carotid_{structure}_{side}.nii.gz"
                archive.writestr(path, payload)
                second_hashes[f"{structure}_{side}"] = sha256
                second_records.append(
                    {
                        "status": "PRODUCED",
                        "archive_path": path,
                        "provenance": {
                            "side": side,
                            "structure": structure,
                            "mask_sha256": sha256,
                        },
                    }
                )
        archive.writestr(
            "provenance_manifest.json",
            json.dumps(
                {
                    "source_fingerprint": {"sha256": SOURCE_SHA256},
                    "masks": second_records,
                }
            ),
        )

    total_hashes: dict[str, str] = {}
    total_tasks = []
    with zipfile.ZipFile(total, "w") as archive:
        for task, prefix in (
            ("total", "common_carotid_artery"),
            ("headneck_bones_vessels", "internal_carotid_artery"),
        ):
            masks = []
            for side in ("left", "right"):
                structure = f"{prefix}_{side}"
                payload = f"non-medical-{structure}".encode()
                sha256 = hashlib.sha256(payload).hexdigest()
                path = f"masks/{structure}.nii.gz"
                archive.writestr(path, payload)
                total_hashes[structure] = sha256
                masks.append(
                    {
                        "structure": structure,
                        "archive_path": path,
                        "sha256": sha256,
                    }
                )
            total_tasks.append(
                {
                    "task": task,
                    "totalsegmentator_version": "2.18.0",
                    "resolution_mode": "native",
                    "masks": masks,
                }
            )
        archive.writestr(
            "provenance_manifest.json",
            json.dumps(
                {
                    "source_fingerprint": {"sha256": SOURCE_SHA256},
                    "tasks": total_tasks,
                }
            ),
        )

    side_payloads: dict[str, dict[str, object]] = {}
    side_files: dict[str, bytes] = {}
    for side in ("left", "right"):
        surface = f"non-medical-vtp-{side}".encode()
        surface_sha = hashlib.sha256(surface).hexdigest()
        side_files[f"{side}/surface_cleaned.vtp"] = surface
        side_payloads[side] = {
            "side": side,
            "geometry_status": "VMTK_NATIVE_CRASH",
            "surface_status": "PASS",
            "centerline_status": "NOT_VALIDATED",
            "cross_sections_status": "NOT_VALIDATED",
            "input_mask_sha256": {
                "lumen": second_hashes[f"lumen_{side}"],
                "plaque": second_hashes[f"plaque_{side}"],
                "cca_prior": total_hashes[f"common_carotid_artery_{side}"],
                "ica_prior": total_hashes[f"internal_carotid_artery_{side}"],
            },
            "private_artifact_checksums": {
                "surface_cleaned.vtp": surface_sha
            },
        }

    second_sha = hashlib.sha256(second.read_bytes()).hexdigest()
    total_sha = hashlib.sha256(total.read_bytes()).hexdigest()
    sanitized_payload = {
        "schema_version": 3,
        "classification": "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
        "case_uid": case_uid,
        "source_fingerprint": {"sha256": SOURCE_SHA256},
        "runtime": {
            "runner": "geometry-vmtk-crash-safe-2",
            "vmtk": "1.5.0",
        },
        "totalsegmentator": {
            "version": "2.18.0",
            "private_bundle_sha256": total_sha,
        },
        "second_model": {"private_bundle_sha256": second_sha},
        "method": {},
        "sides": side_payloads,
    }
    sanitized = root / f"deepbridge_geometry_result_{case_uid}.zip"
    with zipfile.ZipFile(sanitized, "w") as archive:
        archive.writestr(
            f"geometry_result_{case_uid}.json", json.dumps(sanitized_payload)
        )
    private = root / f"deepbridge_geometry_private_artifacts_{case_uid}.zip"
    private_manifest = {
        **sanitized_payload,
        "classification": "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE",
        "private_artifacts": {
            side: side_payloads[side]["private_artifact_checksums"]
            for side in ("left", "right")
        },
    }
    with zipfile.ZipFile(private, "w") as archive:
        archive.writestr(
            "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt",
            "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE\n",
        )
        archive.writestr("provenance_manifest.json", json.dumps(private_manifest))
        archive.writestr("runtime_probe_left/runtime.json", "{}")
        archive.writestr("runtime_probe_left/logs/runtime_attempt_0.stdout.txt", "")
        archive.writestr("runtime_probe_left/logs/runtime_attempt_0.stderr.txt", "")
        for side in ("left", "right"):
            archive.writestr(
                f"{side}/geometry_result.json", json.dumps(side_payloads[side])
            )
        for name, payload in side_files.items():
            archive.writestr(name, payload)
    return sanitized, private, second, total


def test_geometry_result_import_is_versioned_verified_and_no_overwrite(
    tmp_path: Path,
) -> None:
    sanitized, private, second, total = _write_geometry_contract_bundles(tmp_path)
    verified = verify_geometry_result_bundles(
        sanitized_zip=sanitized,
        private_zip=private,
        case_uid=CASE_UID,
        source_sha256=SOURCE_SHA256,
        second_model_private_zip=second,
        totalsegmentator_private_zip=total,
    )
    assert len(verified.private_member_sha256) == 9
    importer = GeometryResultImporter(tmp_path)
    destination = importer.import_verified(verified)
    receipt = json.loads(
        (destination / "import_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["import_contract"] == "VERIFIED_VERSIONED_NO_OVERWRITE"
    assert receipt["source_sha256"] == SOURCE_SHA256
    assert receipt["private_member_sha256"]["left/surface_cleaned.vtp"]
    assert destination.parent.name == CASE_UID
    active = json.loads(
        (destination.parent / "active_version.json").read_text(encoding="utf-8")
    )
    assert active["version"] == destination.name
    assert active["sanitized_bundle_sha256"] == verified.sanitized_bundle_sha256
    assert active["private_bundle_sha256"] == verified.private_bundle_sha256
    assert resolve_active_geometry_version(tmp_path, CASE_UID) == destination
    with pytest.raises(
        ExternalResultImportError,
        match="verified_geometry_result_already_imported_no_overwrite",
    ):
        importer.import_verified(verified)


def test_verified_artifact_cache_invalidates_when_bytes_change(tmp_path: Path) -> None:
    path = tmp_path / "artifact.vtp"
    path.write_bytes(b"version-one")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    artifact = ResolvedMedicalArtifact(
        artifact_id="geometry_surface_left",
        path=path,
        sha256=sha256,
        size_bytes=path.stat().st_size,
        kind="GEOMETRY",
        structure="carotid_lumen_surface_left",
        classification="LOCAL_DERIVED_MEDICAL_DATA",
        media_type="application/vnd.vtk",
    )
    registry = object.__new__(MedicalArtifactRegistry)
    registry._cache = {(CASE_UID, "geometry-v1-left"): artifact}
    assert registry._cached_artifact((CASE_UID, "geometry-v1-left")) is artifact
    path.write_bytes(b"version-two")
    assert registry._cached_artifact((CASE_UID, "geometry-v1-left")) is None
    assert registry._cache == {}


def test_geometry_result_rejects_modified_private_artifact(tmp_path: Path) -> None:
    sanitized, private, second, total = _write_geometry_contract_bundles(tmp_path)
    corrupted = tmp_path / "corrupted-private.zip"
    with zipfile.ZipFile(private) as source, zipfile.ZipFile(corrupted, "w") as target:
        for info in source.infolist():
            payload = source.read(info)
            if info.filename == "left/surface_cleaned.vtp":
                payload = b"modified"
            target.writestr(info, payload)
    corrupted.replace(private)
    with pytest.raises(
        ExternalResultImportError,
        match="duplicate_zip_member|artifact_sha256_mismatch",
    ):
        verify_geometry_result_bundles(
            sanitized_zip=sanitized,
            private_zip=private,
            case_uid=CASE_UID,
            source_sha256=SOURCE_SHA256,
            second_model_private_zip=second,
            totalsegmentator_private_zip=total,
        )
