from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .api.geometry_versions import derived_geometry_result_path, resolve_active_geometry_version
from .config import ensure_private_directory, make_private


ALGORITHM_VERSION = "discrete-plaque-volume-centerline-relation-v1"


class PlaqueQuantificationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantify_plaque_mask(mask_path: Path, sections_path: Path) -> dict[str, Any]:
    image = nib.load(str(mask_path))
    mask = np.asanyarray(image.dataobj).astype(bool, copy=False)
    voxel_count = int(np.count_nonzero(mask))
    voxel_volume_mm3 = abs(float(np.linalg.det(image.affine[:3, :3])))
    if not math.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0:
        raise PlaqueQuantificationError("invalid_voxel_volume")
    plaque_sections: list[dict[str, str]] = []
    with sections_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("plaque_adjacent") == "True":
                plaque_sections.append(row)
    arclengths = [float(row["arclength_mm"]) for row in plaque_sections]
    branches = sorted(
        {
            str(row["branch_assignment"])
            for row in plaque_sections
            if row.get("branch_assignment")
        }
    )
    return {
        "status": "DERIVED_MASK_QUANTIFIED" if voxel_count else "NO_PLAQUE_VOXELS",
        "voxel_count": voxel_count,
        "voxel_volume_mm3": round(voxel_volume_mm3, 9),
        "volume_mm3": round(voxel_count * voxel_volume_mm3, 6),
        "plaque_adjacent_section_count": len(plaque_sections),
        "longitudinal_extent_mm": (
            round(max(arclengths) - min(arclengths), 6) if arclengths else None
        ),
        "centerline_branches_in_relation": branches,
        "relation_to_bifurcation": (
            "ADJACENT_TO_BIFURCATION_SECTIONS"
            if "BIFURCATION" in branches
            else "NOT_SUPPORTED_BY_SECTION_RELATION"
        ),
        "attenuation_characterization_status": "NOT_ASSESSED_NO_VALIDATED_CTA_ATTENUATION_PROTOCOL",
        "composition_claimed": False,
        "method": (
            "Discrete non-zero plaque-mask voxels multiplied by the affine-derived voxel "
            "volume; longitudinal relation uses plaque-adjacent validated physical centerline sections."
        ),
        "qc": [
            "finite_positive_affine_voxel_volume",
            "case_specific_plaque_mask",
            "physical_centerline_arclength_when_available",
        ],
        "limitations": [
            "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED",
            "Volume inherits CarotidAnalyzer plaque-mask segmentation uncertainty.",
            "Longitudinal extent is section-sampled and is not a sub-voxel boundary estimate.",
            "No plaque composition or vulnerability category is inferred from HU thresholds.",
        ],
    }


def quantify_case_plaque(project_root: Path, case_uid: str) -> Path:
    imported = resolve_active_geometry_version(project_root, case_uid)
    derived_path = derived_geometry_result_path(project_root, case_uid, imported)
    try:
        derived = json.loads(derived_path.read_text(encoding="utf-8"))
        private_manifest = json.loads(
            (
                project_root
                / "artifacts_private/imported_second_model"
                / case_uid
                / "private/provenance_manifest.json"
            ).read_text(encoding="utf-8")
        )
        case_manifest = json.loads(
            (project_root / "reports/case_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise PlaqueQuantificationError("required_provenance_unavailable") from exc
    case = next((item for item in case_manifest if item.get("case_uid") == case_uid), None)
    if (
        case is None
        or derived.get("case_uid") != case_uid
        or derived.get("imported_version") != imported.name
        or private_manifest.get("case_uid") != case_uid
        or private_manifest.get("source_fingerprint", {}).get("sha256")
        != case.get("nifti_sha256")
    ):
        raise PlaqueQuantificationError("case_provenance_mismatch")

    output = {
        "schema_version": 1,
        "classification": "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE",
        "case_uid": case_uid,
        "evidence_version": imported.name,
        "algorithm_version": ALGORITHM_VERSION,
        "source_sha256": case["nifti_sha256"],
        "original_geometry_immutable": True,
        "model_inference_run": False,
        "sides": {},
    }
    private_root = (
        project_root / "artifacts_private/imported_second_model" / case_uid / "private"
    )
    for side in ("left", "right"):
        record = next(
            (
                item
                for item in private_manifest.get("masks", [])
                if item.get("status") == "PRODUCED"
                and item.get("structure") == "plaque"
                and item.get("provenance", {}).get("side") == side
            ),
            None,
        )
        side_result = derived.get("sides", {}).get(side, {})
        if record is None or side_result.get("cross_sections_status") != "CROSS_SECTIONS_VALIDATED":
            output["sides"][side] = {
                "status": "NOT_COMPUTABLE",
                "reason": "PLAQUE_MASK_OR_VALIDATED_SECTIONS_NOT_AVAILABLE",
            }
            continue
        mask_path = (private_root / str(record["archive_path"])).resolve(strict=True)
        if not mask_path.is_relative_to(private_root.resolve(strict=True)):
            raise PlaqueQuantificationError("plaque_mask_outside_private_root")
        expected_mask_hash = str(record["provenance"]["mask_sha256"])
        if _sha256(mask_path) != expected_mask_hash:
            raise PlaqueQuantificationError("plaque_mask_sha256_mismatch")
        sections_path = (project_root / str(side_result["cross_sections_relative_path"])).resolve(
            strict=True
        )
        expected_sections_hash = str(side_result["cross_sections_sha256"])
        if _sha256(sections_path) != expected_sections_hash:
            raise PlaqueQuantificationError("sections_sha256_mismatch")
        quantification = quantify_plaque_mask(mask_path, sections_path)
        output["sides"][side] = {
            **quantification,
            "input_mask_sha256": expected_mask_hash,
            "input_sections_sha256": expected_sections_hash,
        }

    output_root = project_root / "artifacts_private/derived_plaque" / case_uid / imported.name
    ensure_private_directory(output_root)
    output_path = output_root / "plaque_quantification.json"
    serialized = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != serialized:
            raise PlaqueQuantificationError("immutable_plaque_quantification_conflict")
        return output_path
    output_path.write_text(serialized, encoding="utf-8")
    make_private(output_path)
    return output_path
