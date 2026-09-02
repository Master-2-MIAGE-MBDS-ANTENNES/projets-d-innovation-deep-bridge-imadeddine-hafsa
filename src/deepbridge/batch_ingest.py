from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .api.imports import ExternalResultImporter, GeometryResultImporter
from .batch import (
    BatchCase,
    load_batch_manifest,
    preserve_incomplete_paths,
    sha256_file,
)
from .config import ensure_private_directory, make_tree_private
from .cuda_artifacts import (
    verify_private_artifact_bundle,
    verify_sanitized_result_bundle,
)
from .geometry.centerline_completion import complete_imported_geometry
from .geometry.review import run_post_cuda_geometry_review
from .plaque import quantify_case_plaque


class BatchIngestError(RuntimeError):
    """Downloaded batch artifacts cannot be verified or imported immutably."""


def _safe_archive_members(path: Path) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            canonical = member.as_posix()
            if (
                info.is_dir()
                or stat.S_ISLNK(info.external_attr >> 16)
                or member.is_absolute()
                or ".." in member.parts
                or not info.filename
                or "\\" in info.filename
                or "\x00" in info.filename
                or info.filename != canonical
                or canonical in members
            ):
                raise BatchIngestError(f"unsafe_zip_member:{path.name}:{info.filename}")
            members[canonical] = info
    return members


def _tree_matches_zip(path: Path, destination: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            members = _safe_archive_members(path)
            expected = set(members)
            actual = {
                item.relative_to(destination).as_posix()
                for item in destination.rglob("*")
                if item.is_file()
            }
            if actual != expected:
                return False
            for name, info in members.items():
                digest = hashlib.sha256()
                with archive.open(info) as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if sha256_file(destination / name) != digest.hexdigest():
                    return False
            return True
    except (OSError, zipfile.BadZipFile):
        return False


def _ensure_exact_zip_tree(path: Path, destination: Path) -> None:
    if destination.exists():
        if not _tree_matches_zip(path, destination):
            raise BatchIngestError(
                f"existing_extracted_result_conflict:{destination.name}"
            )
        return
    staging = destination.with_name(f".{destination.name}.importing")
    if staging.exists():
        raise BatchIngestError(f"extraction_in_progress:{destination.name}")
    ensure_private_directory(staging)
    try:
        with zipfile.ZipFile(path) as archive:
            members = _safe_archive_members(path)
            for name, info in members.items():
                target = staging.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with archive.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        make_tree_private(staging)
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _manifest_source_hash(root: Path, case: BatchCase) -> Path:
    try:
        manifest = json.loads(
            (root / "reports/case_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchIngestError("local_case_manifest_unavailable") from exc
    matches = [item for item in manifest if item.get("case_uid") == case.case_uid]
    if len(matches) != 1 or matches[0].get("nifti_sha256") != case.source_sha256:
        raise BatchIngestError(f"local_case_identity_mismatch:{case.case_uid}")
    source_root = (root / "nifti_sample").resolve(strict=True)
    source_path = (root / str(matches[0].get("nifti_path", ""))).resolve(strict=True)
    if not source_path.is_relative_to(source_root):
        raise BatchIngestError(f"local_source_path_outside_private_root:{case.case_uid}")
    if sha256_file(source_path) != case.source_sha256:
        raise BatchIngestError(f"local_source_file_sha256_mismatch:{case.case_uid}")
    return source_path


def _already_imported_second(root: Path, case: BatchCase, sanitized: Path, private: Path) -> bool:
    receipt_path = (
        root
        / "artifacts_private/imported_second_model"
        / case.case_uid
        / "import_receipt.json"
    )
    if not receipt_path.is_file():
        return False
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = {
        "case_uid": case.case_uid,
        "source_sha256": case.source_sha256,
        "sanitized_bundle_sha256": sha256_file(sanitized),
        "private_bundle_sha256": sha256_file(private),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise BatchIngestError(f"existing_second_model_import_conflict:{case.case_uid}")
    destination = receipt_path.parent
    if not _tree_matches_zip(sanitized, destination / "sanitized") or not _tree_matches_zip(
        private, destination / "private"
    ):
        raise BatchIngestError(f"existing_second_model_tree_conflict:{case.case_uid}")
    return True


def _total_masks_root(root: Path, case: BatchCase, bundle: Path) -> tempfile.TemporaryDirectory[str]:
    ensure_private_directory(root / "artifacts_private")
    temporary = tempfile.TemporaryDirectory(
        prefix=f"total-masks-{case.case_uid}-",
        dir=root / "artifacts_private",
    )
    destination = Path(temporary.name)
    manifest = verify_private_artifact_bundle(bundle)
    if (
        manifest.get("case_uid") != case.case_uid
        or manifest.get("source_fingerprint", {}).get("sha256") != case.source_sha256
    ):
        temporary.cleanup()
        raise BatchIngestError(f"totalseg_private_identity_mismatch:{case.case_uid}")
    with zipfile.ZipFile(bundle) as archive:
        for structure in manifest.get("present_structures", []):
            name = f"masks/{structure}.nii.gz"
            target = destination / f"{structure}.nii.gz"
            with archive.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    make_tree_private(destination)
    return temporary


def _ingest_case(root: Path, case: BatchCase) -> dict[str, Any]:
    _manifest_source_hash(root, case)
    total_sanitized = root / f"deepbridge_cuda_result_{case.case_uid}.zip"
    total_private = root / f"deepbridge_cuda_private_artifacts_{case.case_uid}.zip"
    second_sanitized = root / f"deepbridge_carotid_result_{case.case_uid}.zip"
    second_private = root / f"deepbridge_carotid_private_artifacts_{case.case_uid}.zip"
    required = (total_sanitized, total_private, second_sanitized, second_private)
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise BatchIngestError(f"required_download_missing:{missing}")

    verify_sanitized_result_bundle(total_sanitized)
    total_manifest = verify_private_artifact_bundle(total_private)
    if (
        total_manifest.get("case_uid") != case.case_uid
        or total_manifest.get("source_fingerprint", {}).get("sha256")
        != case.source_sha256
    ):
        raise BatchIngestError(f"totalseg_identity_mismatch:{case.case_uid}")
    _ensure_exact_zip_tree(
        total_sanitized, root / f"deepbridge_cuda_result_{case.case_uid}"
    )
    _ensure_exact_zip_tree(
        total_private,
        root / f"deepbridge_cuda_private_artifacts_{case.case_uid}",
    )
    report_path = root / f"reports/post_cuda_geometry_{case.case_uid}.json"
    if not report_path.exists():
        run_post_cuda_geometry_review(root, case.case_uid)
    try:
        review = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchIngestError(f"post_cuda_review_invalid:{case.case_uid}") from exc
    if (
        review.get("case_uid") != case.case_uid
        or review.get("source_fingerprint", {}).get("sha256")
        != case.source_sha256
        or review.get("cuda_truth_verified") is not True
    ):
        raise BatchIngestError(f"post_cuda_review_identity_mismatch:{case.case_uid}")

    second_importer = ExternalResultImporter(root)
    verified_second = second_importer.discover_and_verify(
        case_uid=case.case_uid, source_sha256=case.source_sha256
    )
    if not _already_imported_second(
        root, case, verified_second.sanitized_zip, verified_second.private_zip
    ):
        second_importer.import_verified(verified_second)

    geometry_importer = GeometryResultImporter(root)
    verified_geometry = geometry_importer.discover_and_verify(
        case_uid=case.case_uid, source_sha256=case.source_sha256
    )
    version = (
        f"{verified_geometry.sanitized_bundle_sha256[:16]}-"
        f"{verified_geometry.private_bundle_sha256[:16]}"
    )
    geometry_destination = (
        root / "artifacts_private/imported_geometry" / case.case_uid / version
    )
    active_path = geometry_destination.parent / "active_version.json"
    if active_path.is_file():
        active = json.loads(active_path.read_text(encoding="utf-8"))
        if active.get("version") != version:
            raise BatchIngestError(
                f"active_geometry_version_conflict:{case.case_uid}:{active.get('version')}"
            )
    if geometry_destination.exists():
        receipt = json.loads(
            (geometry_destination / "import_receipt.json").read_text(encoding="utf-8")
        )
        if (
            receipt.get("sanitized_bundle_sha256")
            != verified_geometry.sanitized_bundle_sha256
            or receipt.get("private_bundle_sha256")
            != verified_geometry.private_bundle_sha256
            or not _tree_matches_zip(
                verified_geometry.sanitized_zip, geometry_destination / "sanitized"
            )
            or not _tree_matches_zip(
                verified_geometry.private_zip, geometry_destination / "private"
            )
        ):
            raise BatchIngestError(
                f"existing_geometry_import_conflict:{case.case_uid}:{version}"
            )
    else:
        geometry_importer.import_verified(verified_geometry)

    total_masks = _total_masks_root(root, case, total_private)
    try:
        derived_root = (
            root / "artifacts_private/derived_geometry" / case.case_uid / version
        )
        if derived_root.exists() and not (
            derived_root / "derived_geometry_result.json"
        ).is_file():
            preserve_incomplete_paths(
                [derived_root],
                quarantine_root=(
                    root
                    / "artifacts_private/preserved_incomplete_derived_geometry"
                    / case.case_uid
                ),
                case_uid=case.case_uid,
            )
        completion = complete_imported_geometry(
            project_root=root,
            case_uid=case.case_uid,
            imported_version=version,
            total_masks_root=Path(total_masks.name),
        )
    finally:
        total_masks.cleanup()
    plaque = quantify_case_plaque(root, case.case_uid)
    return {
        "status": "PASS",
        "case_uid": case.case_uid,
        "source_sha256": case.source_sha256,
        "geometry_version": version,
        "completion": str(completion.relative_to(root)),
        "plaque": str(plaque.relative_to(root)),
    }


def ingest_batch_results(root: Path, input_dir: Path | None = None) -> Path:
    root = root.resolve(strict=True)
    source_dir = (input_dir or root).resolve(strict=True)
    if source_dir != root:
        raise BatchIngestError("batch_downloads_must_be_placed_at_project_root")
    cases = load_batch_manifest(root / "config/batch_cases.json")
    rows: list[dict[str, Any]] = []
    for case in cases:
        try:
            rows.append(_ingest_case(root, case))
        except Exception as exc:
            rows.append(
                {
                    "status": "FAILED",
                    "case_uid": case.case_uid,
                    "source_sha256": case.source_sha256,
                    "error": f"{type(exc).__name__}:{exc}",
                }
            )
    output = root / "reports/batch_result_ingest.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operation": "VERIFY_IMPORT_COMPLETE_EXISTING_RESULTS_WITHOUT_INFERENCE",
                "cases": rows,
                "all_pass": all(row["status"] == "PASS" for row in rows),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output
