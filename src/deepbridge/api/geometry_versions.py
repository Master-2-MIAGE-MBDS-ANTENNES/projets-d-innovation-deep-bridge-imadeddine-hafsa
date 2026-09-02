from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class GeometryVersionError(RuntimeError):
    pass


def _json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeometryVersionError(f"invalid_active_geometry_version:{path.name}") from exc
    if not isinstance(payload, dict):
        raise GeometryVersionError("active_geometry_version_not_object")
    return payload


def resolve_active_geometry_version(project_root: Path, case_uid: str) -> Path:
    case_root = project_root / "artifacts_private/imported_geometry" / case_uid
    marker_path = case_root / "active_version.json"
    marker = _json(marker_path)
    if marker.get("case_uid") != case_uid:
        raise GeometryVersionError("active_geometry_case_mismatch")
    version = marker.get("version")
    if not isinstance(version, str) or not version or "/" in version or ".." in version:
        raise GeometryVersionError("active_geometry_version_invalid")
    resolved = (case_root / version).resolve(strict=True)
    if not resolved.is_relative_to(case_root.resolve(strict=True)) or not resolved.is_dir():
        raise GeometryVersionError("active_geometry_version_outside_case")
    receipt = _json(resolved / "import_receipt.json")
    if (
        receipt.get("case_uid") != case_uid
        or receipt.get("import_contract") != "VERIFIED_VERSIONED_NO_OVERWRITE"
        or receipt.get("sanitized_bundle_sha256")
        != marker.get("sanitized_bundle_sha256")
        or receipt.get("private_bundle_sha256")
        != marker.get("private_bundle_sha256")
    ):
        raise GeometryVersionError("active_geometry_version_receipt_mismatch")
    return resolved


def derived_geometry_result_path(
    project_root: Path, case_uid: str, imported_root: Path
) -> Path:
    return (
        project_root
        / "artifacts_private/derived_geometry"
        / case_uid
        / imported_root.name
        / "derived_geometry_result.json"
    )
