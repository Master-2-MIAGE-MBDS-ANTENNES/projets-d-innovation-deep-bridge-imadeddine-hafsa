from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


CASE_UID_PATTERN = re.compile(r"case_[0-9a-f]{20}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
BATCH_STATUSES = {
    "PENDING",
    "RUNNING",
    "PASS",
    "FAILED",
    "SKIPPED_ALREADY_VALIDATED",
}


class BatchContractError(RuntimeError):
    """A batch input, identity, checkpoint, or artifact violates the contract."""


@dataclass(frozen=True)
class BatchCase:
    case_uid: str
    display_alias: str
    source_nifti_filename: str
    source_sha256: str
    expected_provenance_identity: dict[str, Any]
    status: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_case(raw: dict[str, Any]) -> BatchCase:
    case_uid = str(raw.get("case_uid", ""))
    source_sha256 = str(raw.get("source_sha256", "")).lower()
    source_name = str(raw.get("source_nifti_filename", ""))
    identity = raw.get("expected_provenance_identity")
    if CASE_UID_PATTERN.fullmatch(case_uid) is None:
        raise BatchContractError(f"batch_case_uid_invalid:{case_uid}")
    if SHA256_PATTERN.fullmatch(source_sha256) is None:
        raise BatchContractError(f"batch_source_sha256_invalid:{case_uid}")
    if Path(source_name).name != source_name or not source_name.endswith(".nii.gz"):
        raise BatchContractError(f"batch_source_filename_invalid:{case_uid}")
    if not isinstance(identity, dict) or identity.get("case_uid") != case_uid:
        raise BatchContractError(f"batch_expected_identity_invalid:{case_uid}")
    if identity.get("source_sha256") != source_sha256:
        raise BatchContractError(f"batch_expected_source_invalid:{case_uid}")
    if identity.get("totalsegmentator_version") != "2.18.0":
        raise BatchContractError(f"batch_totalsegmentator_version_invalid:{case_uid}")
    if identity.get("resolution_mode") != "native":
        raise BatchContractError(f"batch_resolution_invalid:{case_uid}")
    status = str(raw.get("status", ""))
    if status != "PENDING":
        raise BatchContractError(f"batch_initial_status_invalid:{case_uid}")
    alias = str(raw.get("display_alias", ""))
    if not alias or re.search(r"patient", alias, re.I):
        raise BatchContractError(f"batch_display_alias_invalid:{case_uid}")
    return BatchCase(
        case_uid=case_uid,
        display_alias=alias,
        source_nifti_filename=source_name,
        source_sha256=source_sha256,
        expected_provenance_identity=dict(identity),
        status=status,
    )


def load_batch_manifest(path: Path) -> list[BatchCase]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchContractError("batch_manifest_invalid_json") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("classification")
        != "PSEUDONYMOUS_LOCAL_BATCH_CONFIGURATION"
        or not isinstance(payload.get("cases"), list)
        or not payload["cases"]
    ):
        raise BatchContractError("batch_manifest_contract_invalid")
    cases = [_validate_case(raw) for raw in payload["cases"]]
    case_uids = [case.case_uid for case in cases]
    hashes = [case.source_sha256 for case in cases]
    if len(case_uids) != len(set(case_uids)):
        raise BatchContractError("batch_case_uid_duplicate")
    if len(hashes) != len(set(hashes)):
        raise BatchContractError("batch_source_sha256_duplicate")
    return cases


def match_source_files(paths: Iterable[Path], cases: list[BatchCase]) -> dict[str, Path]:
    candidates = list(paths)
    if len(candidates) != len(cases):
        raise BatchContractError(
            f"batch_source_count_mismatch:{len(candidates)}:{len(cases)}"
        )
    by_hash: dict[str, Path] = {}
    for path in candidates:
        if not path.is_file() or not (
            path.name.endswith(".nii") or path.name.endswith(".nii.gz")
        ):
            raise BatchContractError(f"batch_source_not_nifti:{path.name}")
        digest = sha256_file(path)
        if digest in by_hash:
            raise BatchContractError("batch_duplicate_source_payload")
        by_hash[digest] = path
    expected = {case.source_sha256 for case in cases}
    if set(by_hash) != expected:
        missing = sorted(expected - set(by_hash))
        unexpected = sorted(set(by_hash) - expected)
        raise BatchContractError(
            f"batch_source_identity_mismatch:missing={missing}:unexpected={unexpected}"
        )
    return {case.case_uid: by_hash[case.source_sha256] for case in cases}


def _safe_zip_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        canonical = path.as_posix()
        if (
            info.is_dir()
            or stat.S_ISLNK(info.external_attr >> 16)
            or path.is_absolute()
            or ".." in path.parts
            or not info.filename
            or "\\" in info.filename
            or "\x00" in info.filename
            or info.filename != canonical
            or canonical in members
        ):
            raise BatchContractError(f"batch_zip_member_unsafe:{info.filename}")
        members[canonical] = info
    return members


def private_bundle_identity(path: Path) -> tuple[str, str, dict[str, Any]]:
    try:
        with zipfile.ZipFile(path) as archive:
            members = _safe_zip_members(archive)
            if "provenance_manifest.json" not in members:
                raise BatchContractError(
                    f"batch_private_manifest_missing:{path.name}"
                )
            payload = json.loads(archive.read(members["provenance_manifest.json"]))
    except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise BatchContractError(f"batch_private_bundle_invalid:{path.name}") from exc
    if not isinstance(payload, dict):
        raise BatchContractError(f"batch_private_manifest_invalid:{path.name}")
    case_uid = str(payload.get("case_uid", ""))
    source_sha256 = str(payload.get("source_fingerprint", {}).get("sha256", ""))
    if (
        CASE_UID_PATTERN.fullmatch(case_uid) is None
        or SHA256_PATTERN.fullmatch(source_sha256) is None
    ):
        raise BatchContractError(f"batch_private_identity_invalid:{path.name}")
    return case_uid, source_sha256, payload


def match_private_bundles(
    paths: Iterable[Path],
    cases: list[BatchCase],
    *,
    filename_prefix: str,
) -> dict[str, Path]:
    candidates = list(paths)
    if len(candidates) != len(cases):
        raise BatchContractError(
            f"batch_private_count_mismatch:{filename_prefix}:{len(candidates)}:{len(cases)}"
        )
    expected = {case.case_uid: case for case in cases}
    matched: dict[str, Path] = {}
    for path in candidates:
        case_uid, source_sha256, _ = private_bundle_identity(path)
        case = expected.get(case_uid)
        if case is None or source_sha256 != case.source_sha256:
            raise BatchContractError(f"batch_private_case_source_mismatch:{path.name}")
        if path.name != f"{filename_prefix}{case_uid}.zip":
            raise BatchContractError(f"batch_private_filename_mismatch:{path.name}")
        if case_uid in matched:
            raise BatchContractError(f"batch_private_case_duplicate:{case_uid}")
        matched[case_uid] = path
    if set(matched) != set(expected):
        raise BatchContractError("batch_private_case_set_mismatch")
    return matched


def safe_extract_zip(path: Path, destination: Path) -> None:
    if destination.exists():
        raise BatchContractError(f"batch_extract_destination_exists:{destination.name}")
    destination.mkdir(parents=True, mode=0o700)
    try:
        with zipfile.ZipFile(path) as archive:
            members = _safe_zip_members(archive)
            for name, info in members.items():
                target = destination.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                target.write_bytes(archive.read(info))
                target.chmod(0o600)
    except Exception:
        if destination.exists():
            shutil.rmtree(destination)
        raise


def _path_digest(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


def preserve_incomplete_paths(
    paths: Iterable[Path], *, quarantine_root: Path, case_uid: str
) -> list[Path]:
    """Move incomplete outputs aside without deleting or overwriting their bytes."""
    if CASE_UID_PATTERN.fullmatch(case_uid) is None:
        raise BatchContractError(f"batch_case_uid_invalid:{case_uid}")
    existing = [path for path in paths if path.exists()]
    if not existing:
        return []
    quarantine_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    preserved: list[Path] = []
    for path in existing:
        digest = _path_digest(path)
        target = quarantine_root / f"{path.name}.{digest[:16]}.preserved"
        if target.exists():
            raise BatchContractError(f"batch_preserved_output_conflict:{target.name}")
        shutil.move(str(path), str(target))
        preserved.append(target)
    return preserved


class BatchCheckpoint:
    def __init__(self, path: Path, stage: str, cases: list[BatchCase]) -> None:
        self.path = path
        self.stage = stage
        self.cases = {case.case_uid: case for case in cases}
        expected_identity = {
            case.case_uid: case.source_sha256 for case in cases
        }
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise BatchContractError("batch_checkpoint_invalid") from exc
            if (
                payload.get("schema_version") != 1
                or payload.get("stage") != stage
                or payload.get("batch_identity") != expected_identity
            ):
                raise BatchContractError("batch_checkpoint_identity_mismatch")
            self.payload = payload
        else:
            self.payload = {
                "schema_version": 1,
                "stage": stage,
                "batch_identity": expected_identity,
                "cases": {
                    case_uid: {
                        "status": "PENDING",
                        "artifacts": {},
                        "summary": {},
                        "error": None,
                    }
                    for case_uid in self.cases
                },
            }
            self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def can_skip(self, case_uid: str) -> bool:
        record = self.payload["cases"][case_uid]
        if record.get("status") not in {"PASS", "SKIPPED_ALREADY_VALIDATED"}:
            return False
        artifacts = record.get("artifacts", {})
        if not artifacts:
            return False
        return all(
            Path(path).is_file() and sha256_file(Path(path)) == digest
            for path, digest in artifacts.items()
        )

    def mark(
        self,
        case_uid: str,
        status: str,
        *,
        artifacts: Iterable[Path] = (),
        summary: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if case_uid not in self.cases or status not in BATCH_STATUSES:
            raise BatchContractError("batch_checkpoint_transition_invalid")
        artifact_paths = list(artifacts)
        if status in {"PASS", "SKIPPED_ALREADY_VALIDATED"}:
            if not artifact_paths or any(not path.is_file() for path in artifact_paths):
                raise BatchContractError("batch_checkpoint_pass_artifact_missing")
        artifact_map = {
            str(path): sha256_file(path) for path in artifact_paths if path.is_file()
        }
        self.payload["cases"][case_uid] = {
            "status": status,
            "artifacts": artifact_map,
            "summary": summary or {},
            "error": error,
        }
        self._write()

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "case_uid": case_uid,
                **self.payload["cases"][case_uid],
            }
            for case_uid in self.cases
        ]
