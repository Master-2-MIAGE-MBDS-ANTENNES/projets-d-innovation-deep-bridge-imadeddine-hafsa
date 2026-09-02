from __future__ import annotations

import hashlib
import json
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import ensure_private_directory, make_private, make_tree_private
from ..segmentation.second_model.contracts import (
    UPSTREAM_COMMIT,
    WEIGHT_SHA256,
)


class ExternalResultImportError(RuntimeError):
    """A second-model result is absent or violates its frozen contract."""


@dataclass(frozen=True)
class VerifiedExternalResult:
    case_uid: str
    source_sha256: str
    sanitized_zip: Path
    private_zip: Path
    sanitized_result: dict[str, Any]
    private_manifest: dict[str, Any]


@dataclass(frozen=True)
class VerifiedGeometryResult:
    case_uid: str
    source_sha256: str
    sanitized_zip: Path
    private_zip: Path
    sanitized_result: dict[str, Any]
    private_manifest: dict[str, Any]
    sanitized_bundle_sha256: str
    private_bundle_sha256: str
    sanitized_member_sha256: dict[str, str]
    private_member_sha256: dict[str, str]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: bytes, *, member: str) -> dict[str, Any]:
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExternalResultImportError(f"invalid_json:{member}") from exc
    if not isinstance(parsed, dict):
        raise ExternalResultImportError(f"invalid_json_root:{member}")
    return parsed


def _safe_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    records: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if (
            info.is_dir()
            or stat.S_ISLNK(info.external_attr >> 16)
            or path.is_absolute()
            or ".." in path.parts
            or "" in path.parts
        ):
            raise ExternalResultImportError(f"unsafe_zip_member:{info.filename}")
        name = path.as_posix()
        if name in records:
            raise ExternalResultImportError(f"duplicate_zip_member:{name}")
        records[name] = info
    return records


def _member_hashes(
    archive: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo]
) -> dict[str, str]:
    return {
        name: _sha256_bytes(archive.read(info))
        for name, info in sorted(members.items())
    }


def _require_geometry_core_match(
    sanitized: dict[str, Any], private_manifest: dict[str, Any]
) -> None:
    for key, value in sanitized.items():
        if key == "classification":
            continue
        if private_manifest.get(key) != value:
            raise ExternalResultImportError(f"geometry_private_core_mismatch:{key}")


def _upstream_mask_hashes(
    archive_path: Path,
    *,
    source_sha256: str,
    kind: str,
) -> dict[str, str]:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = _safe_members(archive)
            if "provenance_manifest.json" not in members:
                raise ExternalResultImportError(
                    f"geometry_{kind}_manifest_missing"
                )
            manifest = _json_bytes(
                archive.read(members["provenance_manifest.json"]),
                member=f"{kind}:provenance_manifest.json",
            )
            if manifest.get("source_fingerprint", {}).get("sha256") != source_sha256:
                raise ExternalResultImportError(
                    f"geometry_{kind}_source_sha256_mismatch"
                )
            hashes: dict[str, str] = {}
            if kind == "second_model":
                for record in manifest.get("masks", []):
                    provenance = record.get("provenance", {})
                    if record.get("status") != "PRODUCED":
                        continue
                    side = provenance.get("side")
                    structure = provenance.get("structure")
                    member = record.get("archive_path")
                    expected = provenance.get("mask_sha256")
                    if (
                        side not in {"left", "right"}
                        or structure not in {"lumen", "plaque"}
                        or not isinstance(member, str)
                        or member not in members
                        or not isinstance(expected, str)
                    ):
                        raise ExternalResultImportError(
                            "geometry_second_model_mask_record_invalid"
                        )
                    if _sha256_bytes(archive.read(members[member])) != expected:
                        raise ExternalResultImportError(
                            f"geometry_second_model_mask_sha256_mismatch:{member}"
                        )
                    hashes[f"{structure}_{side}"] = expected
            else:
                for task in manifest.get("tasks", []):
                    if (
                        task.get("totalsegmentator_version") != "2.18.0"
                        or task.get("resolution_mode") != "native"
                    ):
                        raise ExternalResultImportError(
                            "geometry_totalsegmentator_contract_mismatch"
                        )
                    for record in task.get("masks", []):
                        structure = record.get("structure")
                        member = record.get("archive_path")
                        expected = record.get("sha256")
                        if (
                            not isinstance(structure, str)
                            or not isinstance(member, str)
                            or member not in members
                            or not isinstance(expected, str)
                        ):
                            raise ExternalResultImportError(
                                "geometry_totalsegmentator_mask_record_invalid"
                            )
                        if _sha256_bytes(archive.read(members[member])) != expected:
                            raise ExternalResultImportError(
                                f"geometry_totalsegmentator_mask_sha256_mismatch:{member}"
                            )
                        hashes[structure] = expected
            return hashes
    except zipfile.BadZipFile as exc:
        raise ExternalResultImportError(f"geometry_{kind}_invalid_zip") from exc


def verify_geometry_result_bundles(
    *,
    sanitized_zip: Path,
    private_zip: Path,
    case_uid: str,
    source_sha256: str,
    second_model_private_zip: Path,
    totalsegmentator_private_zip: Path,
) -> VerifiedGeometryResult:
    expected_sanitized = f"deepbridge_geometry_result_{case_uid}.zip"
    expected_private = f"deepbridge_geometry_private_artifacts_{case_uid}.zip"
    if sanitized_zip.name != expected_sanitized:
        raise ExternalResultImportError("geometry_sanitized_filename_mismatch")
    if private_zip.name != expected_private:
        raise ExternalResultImportError("geometry_private_filename_mismatch")
    for path in (
        sanitized_zip,
        private_zip,
        second_model_private_zip,
        totalsegmentator_private_zip,
    ):
        if not path.is_file():
            raise ExternalResultImportError(f"geometry_required_bundle_missing:{path.name}")

    try:
        with zipfile.ZipFile(sanitized_zip) as archive:
            members = _safe_members(archive)
            result_name = f"geometry_result_{case_uid}.json"
            if set(members) != {result_name}:
                raise ExternalResultImportError("geometry_sanitized_members_invalid")
            sanitized = _json_bytes(
                archive.read(members[result_name]), member=result_name
            )
            sanitized_member_sha256 = _member_hashes(archive, members)
    except zipfile.BadZipFile as exc:
        raise ExternalResultImportError("geometry_sanitized_invalid_zip") from exc

    if sanitized.get("schema_version") != 3:
        raise ExternalResultImportError("geometry_sanitized_schema_mismatch")
    if sanitized.get("classification") != "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED":
        raise ExternalResultImportError("geometry_sanitized_classification_mismatch")
    if sanitized.get("case_uid") != case_uid:
        raise ExternalResultImportError("geometry_sanitized_case_uid_mismatch")
    if sanitized.get("source_fingerprint", {}).get("sha256") != source_sha256:
        raise ExternalResultImportError("geometry_sanitized_source_sha256_mismatch")
    if set(sanitized.get("sides", {})) != {"left", "right"}:
        raise ExternalResultImportError("geometry_sanitized_sides_invalid")
    runtime = sanitized.get("runtime", {})
    if (
        runtime.get("runner") != "geometry-vmtk-crash-safe-2"
        or runtime.get("vmtk") != "1.5.0"
        or sanitized.get("totalsegmentator", {}).get("version") != "2.18.0"
    ):
        raise ExternalResultImportError("geometry_runtime_provenance_mismatch")

    try:
        with zipfile.ZipFile(private_zip) as archive:
            members = _safe_members(archive)
            required = {
                "provenance_manifest.json",
                "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt",
                "runtime_probe_left/runtime.json",
                "runtime_probe_left/logs/runtime_attempt_0.stdout.txt",
                "runtime_probe_left/logs/runtime_attempt_0.stderr.txt",
                "left/geometry_result.json",
                "right/geometry_result.json",
            }
            if not required.issubset(members):
                raise ExternalResultImportError("geometry_private_required_members_missing")
            marker = archive.read(
                members["SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"]
            ).decode("utf-8", errors="strict")
            if marker.strip() != "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE":
                raise ExternalResultImportError("geometry_private_marker_mismatch")
            private_manifest = _json_bytes(
                archive.read(members["provenance_manifest.json"]),
                member="provenance_manifest.json",
            )
            if (
                private_manifest.get("schema_version") != 3
                or private_manifest.get("case_uid") != case_uid
                or private_manifest.get("classification")
                != "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
                or private_manifest.get("source_fingerprint", {}).get("sha256")
                != source_sha256
            ):
                raise ExternalResultImportError("geometry_private_manifest_mismatch")
            _require_geometry_core_match(sanitized, private_manifest)

            declared: set[str] = set()
            private_artifacts = private_manifest.get("private_artifacts", {})
            if set(private_artifacts) != {"left", "right"}:
                raise ExternalResultImportError("geometry_private_index_invalid")
            for side in ("left", "right"):
                side_result = _json_bytes(
                    archive.read(members[f"{side}/geometry_result.json"]),
                    member=f"{side}/geometry_result.json",
                )
                if side_result != sanitized["sides"][side]:
                    raise ExternalResultImportError(
                        f"geometry_side_result_mismatch:{side}"
                    )
                declared_map = private_artifacts.get(side)
                if (
                    not isinstance(declared_map, dict)
                    or declared_map
                    != side_result.get("private_artifact_checksums")
                ):
                    raise ExternalResultImportError(
                        f"geometry_private_side_index_mismatch:{side}"
                    )
                for relative, expected in declared_map.items():
                    member = f"{side}/{relative}"
                    if member not in members:
                        raise ExternalResultImportError(
                            f"geometry_private_artifact_missing:{member}"
                        )
                    if _sha256_bytes(archive.read(members[member])) != expected:
                        raise ExternalResultImportError(
                            f"geometry_private_artifact_sha256_mismatch:{member}"
                        )
                    declared.add(member)

            allowed = declared | required
            if set(members) != allowed:
                raise ExternalResultImportError("geometry_private_manifest_set_mismatch")
            forbidden_names = {
                name
                for name in members
                if any(
                    token in name.casefold()
                    for token in (
                        "patientname",
                        "patientid",
                        "studyinstanceuid",
                        "seriesinstanceuid",
                        "sopinstanceuid",
                        "codes",
                    )
                )
                or name.casefold().endswith((".dcm", ".xlsx", ".xls", ".cab"))
                or PurePosixPath(name).name.casefold().startswith("source")
            }
            if forbidden_names:
                raise ExternalResultImportError(
                    "geometry_private_forbidden_source_or_identifier"
                )
            private_member_sha256 = _member_hashes(archive, members)
    except zipfile.BadZipFile as exc:
        raise ExternalResultImportError("geometry_private_invalid_zip") from exc

    second_bundle_sha256 = _sha256_file(second_model_private_zip)
    total_bundle_sha256 = _sha256_file(totalsegmentator_private_zip)
    if second_bundle_sha256 != sanitized.get("second_model", {}).get(
        "private_bundle_sha256"
    ):
        raise ExternalResultImportError("geometry_second_model_bundle_sha256_mismatch")
    if total_bundle_sha256 != sanitized.get("totalsegmentator", {}).get(
        "private_bundle_sha256"
    ):
        raise ExternalResultImportError(
            "geometry_totalsegmentator_bundle_sha256_mismatch"
        )
    second_hashes = _upstream_mask_hashes(
        second_model_private_zip,
        source_sha256=source_sha256,
        kind="second_model",
    )
    total_hashes = _upstream_mask_hashes(
        totalsegmentator_private_zip,
        source_sha256=source_sha256,
        kind="totalsegmentator",
    )
    for side in ("left", "right"):
        actual_inputs = sanitized["sides"][side].get("input_mask_sha256", {})
        expected_inputs = {
            "lumen": second_hashes.get(f"lumen_{side}"),
            "plaque": second_hashes.get(f"plaque_{side}"),
            "cca_prior": total_hashes.get(f"common_carotid_artery_{side}"),
            "ica_prior": total_hashes.get(f"internal_carotid_artery_{side}"),
        }
        if actual_inputs != expected_inputs:
            raise ExternalResultImportError(
                f"geometry_input_mask_sha256_mismatch:{side}"
            )

    return VerifiedGeometryResult(
        case_uid=case_uid,
        source_sha256=source_sha256,
        sanitized_zip=sanitized_zip,
        private_zip=private_zip,
        sanitized_result=sanitized,
        private_manifest=private_manifest,
        sanitized_bundle_sha256=_sha256_file(sanitized_zip),
        private_bundle_sha256=_sha256_file(private_zip),
        sanitized_member_sha256=sanitized_member_sha256,
        private_member_sha256=private_member_sha256,
    )


def _model_contract(payload: dict[str, Any]) -> tuple[str, str]:
    commit = payload.get("upstream_commit", payload.get("commit"))
    weight = payload.get("weight_sha256")
    if commit != UPSTREAM_COMMIT:
        raise ExternalResultImportError("model_commit_mismatch")
    if weight != WEIGHT_SHA256:
        raise ExternalResultImportError("model_weight_sha256_mismatch")
    return str(commit), str(weight)


def verify_external_result_bundles(
    *,
    sanitized_zip: Path,
    private_zip: Path,
    case_uid: str,
    source_sha256: str,
) -> VerifiedExternalResult:
    expected_sanitized = f"deepbridge_carotid_result_{case_uid}.zip"
    expected_private = f"deepbridge_carotid_private_artifacts_{case_uid}.zip"
    if sanitized_zip.name != expected_sanitized:
        raise ExternalResultImportError("sanitized_bundle_filename_mismatch")
    if private_zip.name != expected_private:
        raise ExternalResultImportError("private_bundle_filename_mismatch")
    if not sanitized_zip.is_file() or not private_zip.is_file():
        raise ExternalResultImportError("verified_external_result_not_found")

    try:
        with zipfile.ZipFile(sanitized_zip) as archive:
            members = _safe_members(archive)
            if set(members) != {"second_model_result.json"}:
                raise ExternalResultImportError("sanitized_bundle_members_invalid")
            sanitized = _json_bytes(
                archive.read(members["second_model_result.json"]),
                member="second_model_result.json",
            )
    except zipfile.BadZipFile as exc:
        raise ExternalResultImportError("sanitized_bundle_invalid_zip") from exc

    if sanitized.get("schema_version") != 1:
        raise ExternalResultImportError("sanitized_schema_version_mismatch")
    if sanitized.get("classification") != "EXTERNAL_SANITIZED_REVIEW_ONLY":
        raise ExternalResultImportError("sanitized_classification_mismatch")
    if sanitized.get("case_uid") != case_uid:
        raise ExternalResultImportError("sanitized_case_uid_mismatch")
    if sanitized.get("contains_masks") is not False or sanitized.get("contains_source") is not False:
        raise ExternalResultImportError("sanitized_privacy_contract_mismatch")
    _model_contract(sanitized.get("model", {}))
    if set(sanitized.get("sides", {})) != {"left", "right"}:
        raise ExternalResultImportError("sanitized_side_contract_mismatch")

    try:
        with zipfile.ZipFile(private_zip) as archive:
            members = _safe_members(archive)
            required = {
                "provenance_manifest.json",
                "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt",
            }
            if not required.issubset(members):
                raise ExternalResultImportError("private_bundle_required_members_missing")
            manifest = _json_bytes(
                archive.read(members["provenance_manifest.json"]),
                member="provenance_manifest.json",
            )
            if manifest.get("schema_version") != 1:
                raise ExternalResultImportError("private_schema_version_mismatch")
            if manifest.get("case_uid") != case_uid:
                raise ExternalResultImportError("private_case_uid_mismatch")
            if manifest.get("source_fingerprint", {}).get("sha256") != source_sha256:
                raise ExternalResultImportError("private_source_sha256_mismatch")
            _model_contract(manifest.get("model", {}))
            if set(manifest.get("sides", {})) != {"left", "right"}:
                raise ExternalResultImportError("private_side_contract_mismatch")

            declared: set[str] = set()
            for record in manifest.get("masks", []):
                if record.get("status") != "PRODUCED":
                    continue
                member = record.get("archive_path")
                provenance = record.get("provenance")
                if not isinstance(member, str) or not isinstance(provenance, dict):
                    raise ExternalResultImportError("private_mask_record_invalid")
                path = PurePosixPath(member)
                if path.parent != PurePosixPath("masks") or path.suffixes[-2:] != [".nii", ".gz"]:
                    raise ExternalResultImportError("private_mask_path_invalid")
                if member not in members:
                    raise ExternalResultImportError(f"private_mask_missing:{member}")
                actual = _sha256_bytes(archive.read(members[member]))
                if actual != provenance.get("mask_sha256"):
                    raise ExternalResultImportError(f"private_mask_sha256_mismatch:{member}")
                if provenance.get("case_uid") != case_uid or provenance.get("source_sha256") != source_sha256:
                    raise ExternalResultImportError(f"private_mask_provenance_mismatch:{member}")
                if provenance.get("upstream_model_commit") != UPSTREAM_COMMIT or provenance.get("weight_sha256") != WEIGHT_SHA256:
                    raise ExternalResultImportError(f"private_mask_model_mismatch:{member}")
                declared.add(member)

            archive_masks = {
                name
                for name in members
                if name.casefold().endswith((".nii", ".nii.gz"))
            }
            if archive_masks != declared:
                raise ExternalResultImportError("private_mask_manifest_set_mismatch")
            forbidden = {
                name
                for name in members
                if name.casefold().startswith("source")
                or "patient" in name.casefold()
                or name.casefold().endswith((".dcm", ".xlsx", ".xls", ".cab"))
            }
            if forbidden:
                raise ExternalResultImportError("private_bundle_forbidden_source_or_identifier")
    except zipfile.BadZipFile as exc:
        raise ExternalResultImportError("private_bundle_invalid_zip") from exc

    return VerifiedExternalResult(
        case_uid=case_uid,
        source_sha256=source_sha256,
        sanitized_zip=sanitized_zip,
        private_zip=private_zip,
        sanitized_result=sanitized,
        private_manifest=manifest,
    )


class ExternalResultImporter:
    def __init__(self, project_root: Path) -> None:
        self.root = project_root.resolve(strict=True)
        self.import_root = self.root / "artifacts_private/imported_second_model"

    def discover_and_verify(
        self, *, case_uid: str, source_sha256: str
    ) -> VerifiedExternalResult:
        sanitized_name = f"deepbridge_carotid_result_{case_uid}.zip"
        private_name = f"deepbridge_carotid_private_artifacts_{case_uid}.zip"
        search_roots = (self.root, self.root / "second_model_results/import_queue")
        sanitized = next(
            (candidate / sanitized_name for candidate in search_roots if (candidate / sanitized_name).is_file()),
            None,
        )
        private = next(
            (candidate / private_name for candidate in search_roots if (candidate / private_name).is_file()),
            None,
        )
        if sanitized is None or private is None:
            raise ExternalResultImportError("verified_external_result_not_found")
        return verify_external_result_bundles(
            sanitized_zip=sanitized,
            private_zip=private,
            case_uid=case_uid,
            source_sha256=source_sha256,
        )

    def import_verified(self, result: VerifiedExternalResult) -> Path:
        destination = self.import_root / result.case_uid
        if destination.exists():
            raise ExternalResultImportError("verified_result_already_imported_no_overwrite")
        ensure_private_directory(self.import_root)
        staging = self.import_root / f".{result.case_uid}.importing"
        if staging.exists():
            raise ExternalResultImportError("verified_result_import_in_progress")
        ensure_private_directory(staging)
        try:
            with zipfile.ZipFile(result.sanitized_zip) as archive:
                archive.extractall(staging / "sanitized")
            with zipfile.ZipFile(result.private_zip) as archive:
                archive.extractall(staging / "private")
            receipt = {
                "schema_version": 1,
                "case_uid": result.case_uid,
                "source_sha256": result.source_sha256,
                "model_commit": UPSTREAM_COMMIT,
                "model_weight_sha256": WEIGHT_SHA256,
                "sanitized_bundle_sha256": _sha256_bytes(result.sanitized_zip.read_bytes()),
                "private_bundle_sha256": _sha256_bytes(result.private_zip.read_bytes()),
                "import_contract": "VERIFIED_NO_OVERWRITE",
            }
            (staging / "import_receipt.json").write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            make_tree_private(staging)
            staging.replace(destination)
            make_tree_private(destination)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        make_private(destination / "import_receipt.json")
        return destination


class GeometryResultImporter:
    """Verify and immutably import one versioned geometry result pair."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root.resolve(strict=True)
        self.import_root = self.root / "artifacts_private/imported_geometry"

    def discover_and_verify(
        self, *, case_uid: str, source_sha256: str
    ) -> VerifiedGeometryResult:
        sanitized = self.root / f"deepbridge_geometry_result_{case_uid}.zip"
        private = (
            self.root / f"deepbridge_geometry_private_artifacts_{case_uid}.zip"
        )
        second_model = (
            self.root / f"deepbridge_carotid_private_artifacts_{case_uid}.zip"
        )
        totalsegmentator = (
            self.root / f"deepbridge_cuda_private_artifacts_{case_uid}.zip"
        )
        return verify_geometry_result_bundles(
            sanitized_zip=sanitized,
            private_zip=private,
            case_uid=case_uid,
            source_sha256=source_sha256,
            second_model_private_zip=second_model,
            totalsegmentator_private_zip=totalsegmentator,
        )

    def import_verified(self, result: VerifiedGeometryResult) -> Path:
        version = (
            f"{result.sanitized_bundle_sha256[:16]}-"
            f"{result.private_bundle_sha256[:16]}"
        )
        case_root = self.import_root / result.case_uid
        destination = case_root / version
        if destination.exists():
            raise ExternalResultImportError(
                "verified_geometry_result_already_imported_no_overwrite"
            )
        ensure_private_directory(case_root)
        staging = case_root / f".{version}.importing"
        if staging.exists():
            raise ExternalResultImportError("verified_geometry_import_in_progress")
        ensure_private_directory(staging)
        try:
            with zipfile.ZipFile(result.sanitized_zip) as archive:
                _safe_members(archive)
                archive.extractall(staging / "sanitized")
            with zipfile.ZipFile(result.private_zip) as archive:
                _safe_members(archive)
                archive.extractall(staging / "private")
            receipt = {
                "schema_version": 1,
                "case_uid": result.case_uid,
                "source_sha256": result.source_sha256,
                "runner": result.sanitized_result["runtime"]["runner"],
                "vmtk_version": result.sanitized_result["runtime"]["vmtk"],
                "sanitized_bundle_sha256": result.sanitized_bundle_sha256,
                "private_bundle_sha256": result.private_bundle_sha256,
                "sanitized_member_sha256": result.sanitized_member_sha256,
                "private_member_sha256": result.private_member_sha256,
                "second_model_private_bundle_sha256": result.sanitized_result[
                    "second_model"
                ]["private_bundle_sha256"],
                "totalsegmentator_private_bundle_sha256": result.sanitized_result[
                    "totalsegmentator"
                ]["private_bundle_sha256"],
                "import_contract": "VERIFIED_VERSIONED_NO_OVERWRITE",
            }
            (staging / "import_receipt.json").write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            make_tree_private(staging)
            staging.replace(destination)
            make_tree_private(destination)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        make_private(destination / "import_receipt.json")
        active_path = case_root / "active_version.json"
        if not active_path.exists():
            active_path.write_text(
                json.dumps(
                    {
                        "activation_policy": "EXPLICIT_LOCAL_IMMUTABLE_RESULT_VERSION",
                        "case_uid": result.case_uid,
                        "version": version,
                        "sanitized_bundle_sha256": result.sanitized_bundle_sha256,
                        "private_bundle_sha256": result.private_bundle_sha256,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            make_private(active_path)
        return destination
