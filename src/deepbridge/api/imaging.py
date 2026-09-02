from __future__ import annotations

import hashlib
import gzip
import json
import shutil
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ..config import ensure_private_directory, make_private
from .models import (
    CaseImagingManifest,
    GeometryArtifactDescriptor,
    MedicalArtifactDescriptor,
)
from .geometry_versions import (
    GeometryVersionError,
    derived_geometry_result_path,
    resolve_active_geometry_version,
)


TOTAL_SEG_STRUCTURES = (
    "common_carotid_artery_left",
    "common_carotid_artery_right",
    "internal_carotid_artery_left",
    "internal_carotid_artery_right",
)
TOTAL_SEG_VISUALIZATION_LABELS = {
    1: "common_carotid_artery_left",
    2: "internal_carotid_artery_left",
    3: "common_carotid_artery_right",
    4: "internal_carotid_artery_right",
}
SECOND_MODEL_STRUCTURES = (
    "carotid_lumen_left",
    "carotid_plaque_left",
    "carotid_lumen_right",
    "carotid_plaque_right",
)
SECOND_MODEL_VISUALIZATION_LABELS = {
    1: "carotid_lumen_left",
    2: "carotid_plaque_left",
    3: "carotid_lumen_right",
    4: "carotid_plaque_right",
}


class MedicalArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedMedicalArtifact:
    artifact_id: str
    path: Path
    sha256: str
    size_bytes: int
    kind: str
    structure: str | None
    classification: str
    technical_qc: str = "PASS"
    media_type: str = "application/gzip"
    filename: str = "medical-artifact.nii.gz"
    mtime_ns: int | None = None

    @property
    def etag(self) -> str:
        return f'"sha256-{self.sha256}"'


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MedicalArtifactError(f"invalid_manifest:{path.name}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contained(path: Path, allowed_root: Path) -> Path:
    resolved = path.resolve(strict=True)
    root = allowed_root.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise MedicalArtifactError("artifact_outside_whitelist_root")
    if not resolved.is_file():
        raise MedicalArtifactError("artifact_not_file")
    return resolved


@lru_cache(maxsize=32)
def _cached_visualization_bounds(
    path_text: str,
    sha256: str,
    mtime_ns: int | None,
) -> tuple[float, float, float, float, float, float]:
    """Return label bounds while keying the cache to immutable file evidence."""

    del sha256, mtime_ns  # Both values intentionally participate in the cache key.
    image = nib.load(path_text, mmap=True)
    data = np.asanyarray(image.dataobj)
    coordinates = np.nonzero(data)
    if not coordinates[0].size:
        raise MedicalArtifactError("viewer_labelmap_empty")
    minima = np.array([axis.min() - 0.5 for axis in coordinates], dtype=float)
    maxima = np.array([axis.max() + 0.5 for axis in coordinates], dtype=float)
    corners = np.array(
        [
            [x, y, z]
            for x in (minima[0], maxima[0])
            for y in (minima[1], maxima[1])
            for z in (minima[2], maxima[2])
        ]
    )
    world = nib.affines.apply_affine(image.affine, corners)
    return (
        float(world[:, 0].min()),
        float(world[:, 0].max()),
        float(world[:, 1].min()),
        float(world[:, 1].max()),
        float(world[:, 2].min()),
        float(world[:, 2].max()),
    )


class MedicalArtifactRegistry:
    """Resolve only manifest-backed medical artifacts; never expose their paths."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root.resolve(strict=True)
        manifest_path = self.root / "reports/case_manifest.json"
        if not manifest_path.is_file():
            self._cases = {}
            self._cache = {}
            return
        raw_manifest = _load_json(manifest_path)
        if not isinstance(raw_manifest, list):
            raise MedicalArtifactError("case_manifest_not_list")
        self._cases = {
            str(item["case_uid"]): item
            for item in raw_manifest
            if isinstance(item, dict) and item.get("case_uid")
        }
        self._cache: dict[tuple[str, str], ResolvedMedicalArtifact] = {}

    def _cached_artifact(
        self, cache_key: tuple[str, str]
    ) -> ResolvedMedicalArtifact | None:
        artifact = self._cache.get(cache_key)
        if artifact is None:
            return None
        if (
            artifact.path.is_file()
            and artifact.path.stat().st_size == artifact.size_bytes
            and (
                (
                    artifact.mtime_ns is not None
                    and artifact.path.stat().st_mtime_ns == artifact.mtime_ns
                )
                or (
                    artifact.mtime_ns is None
                    and _sha256(artifact.path) == artifact.sha256
                )
            )
        ):
            return artifact
        self._cache.pop(cache_key, None)
        return None

    def _case(self, case_uid: str) -> dict[str, Any]:
        case = self._cases.get(case_uid)
        if case is None:
            raise MedicalArtifactError("case_not_found")
        if case.get("mapping_status") != "MATCHED_UNIQUE" or case.get("qc_status") != "PASS":
            raise MedicalArtifactError("case_not_verified")
        return case

    def source(self, case_uid: str) -> ResolvedMedicalArtifact:
        cache_key = (case_uid, "source")
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        case = self._case(case_uid)
        allowed_root = self.root / "nifti_sample"
        path = _contained(self.root / str(case["nifti_path"]), allowed_root)
        expected = str(case["nifti_sha256"])
        actual = _sha256(path)
        if actual != expected:
            raise MedicalArtifactError("source_sha256_mismatch")
        artifact = ResolvedMedicalArtifact(
            artifact_id="source_cta",
            path=path,
            sha256=actual,
            size_bytes=path.stat().st_size,
            kind="SOURCE_CTA",
            structure=None,
            classification="LOCAL_RAW_MEDICAL_DATA",
            mtime_ns=path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def _private_manifest(self, case_uid: str) -> tuple[Path, dict[str, Any]]:
        bundle_root = self.root / f"deepbridge_cuda_private_artifacts_{case_uid}"
        manifest = _load_json(bundle_root / "provenance_manifest.json")
        if not isinstance(manifest, dict) or manifest.get("case_uid") != case_uid:
            raise MedicalArtifactError("private_manifest_case_mismatch")
        source = self.source(case_uid)
        if manifest.get("source_fingerprint", {}).get("sha256") != source.sha256:
            raise MedicalArtifactError("private_manifest_source_mismatch")
        return bundle_root, manifest

    def segmentation(self, case_uid: str, structure: str) -> ResolvedMedicalArtifact:
        if structure not in TOTAL_SEG_STRUCTURES:
            raise MedicalArtifactError("structure_not_whitelisted")
        cache_key = (case_uid, structure)
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        bundle_root, manifest = self._private_manifest(case_uid)
        mask_record = None
        for task in manifest.get("tasks", []):
            for candidate in task.get("masks", []):
                if candidate.get("structure") == structure:
                    mask_record = candidate
                    break
        if mask_record is None:
            raise MedicalArtifactError("segmentation_not_in_manifest")
        path = _contained(bundle_root / str(mask_record["archive_path"]), bundle_root)
        actual = _sha256(path)
        if actual != str(mask_record["sha256"]):
            raise MedicalArtifactError("segmentation_sha256_mismatch")
        artifact = ResolvedMedicalArtifact(
            artifact_id=f"segmentation_{structure}",
            path=path,
            sha256=actual,
            size_bytes=path.stat().st_size,
            kind="SEGMENTATION",
            structure=structure,
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            mtime_ns=path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def _second_model_private_manifest(
        self, case_uid: str
    ) -> tuple[Path, dict[str, Any]]:
        bundle_root = (
            self.root
            / "artifacts_private/imported_second_model"
            / case_uid
            / "private"
        )
        manifest = _load_json(bundle_root / "provenance_manifest.json")
        source = self.source(case_uid)
        if (
            not isinstance(manifest, dict)
            or manifest.get("case_uid") != case_uid
            or manifest.get("classification")
            != "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
            or manifest.get("source_fingerprint", {}).get("sha256")
            != source.sha256
        ):
            raise MedicalArtifactError("second_model_manifest_mismatch")
        return bundle_root, manifest

    def _geometry_private_manifest(
        self, case_uid: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        case_root = self.root / "artifacts_private/imported_geometry" / case_uid
        if not case_root.exists():
            raise MedicalArtifactError("geometry_not_imported")
        try:
            imported_root = resolve_active_geometry_version(self.root, case_uid)
        except GeometryVersionError as exc:
            raise MedicalArtifactError(str(exc)) from exc
        private_root = imported_root / "private"
        manifest = _load_json(private_root / "provenance_manifest.json")
        receipt = _load_json(imported_root / "import_receipt.json")
        source = self.source(case_uid)
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 3
            or manifest.get("case_uid") != case_uid
            or manifest.get("classification")
            != "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
            or manifest.get("source_fingerprint", {}).get("sha256")
            != source.sha256
            or receipt.get("case_uid") != case_uid
            or receipt.get("source_sha256") != source.sha256
            or receipt.get("import_contract")
            != "VERIFIED_VERSIONED_NO_OVERWRITE"
        ):
            raise MedicalArtifactError("geometry_manifest_mismatch")
        return private_root, manifest, receipt

    def geometry_surface(
        self, case_uid: str, side: str
    ) -> ResolvedMedicalArtifact:
        if side not in {"left", "right"}:
            raise MedicalArtifactError("geometry_side_not_whitelisted")
        private_root, manifest, receipt = self._geometry_private_manifest(case_uid)
        cache_key = (
            case_uid,
            f"geometry_surface_{private_root.parent.name}_{side}",
        )
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        side_result = manifest.get("sides", {}).get(side, {})
        mesh = side_result.get("mesh_qc", {}).get("cleaned", {})
        if side_result.get("surface_status") != "PASS" or mesh.get("pass") is not True:
            raise MedicalArtifactError("geometry_surface_not_validated")
        relative = f"{side}/surface_cleaned.vtp"
        expected = manifest.get("private_artifacts", {}).get(side, {}).get(
            "surface_cleaned.vtp"
        )
        receipt_expected = receipt.get("private_member_sha256", {}).get(relative)
        if not isinstance(expected, str) or receipt_expected != expected:
            raise MedicalArtifactError("geometry_surface_manifest_sha256_mismatch")
        path = _contained(private_root / relative, private_root)
        actual = _sha256(path)
        if actual != expected:
            raise MedicalArtifactError("geometry_surface_sha256_mismatch")
        artifact = ResolvedMedicalArtifact(
            artifact_id=f"geometry_surface_{side}",
            path=path,
            sha256=actual,
            size_bytes=path.stat().st_size,
            kind="GEOMETRY",
            structure=f"carotid_lumen_surface_{side}",
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            technical_qc="PASS",
            media_type="application/vnd.vtk",
            filename=f"carotid_lumen_surface_{side}.vtp",
            mtime_ns=path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def geometry_surface_descriptor(
        self, case_uid: str, side: str
    ) -> GeometryArtifactDescriptor:
        artifact = self.geometry_surface(case_uid, side)
        return GeometryArtifactDescriptor(
            artifact_id=artifact.artifact_id,
            side=side,
            content_url=f"/api/cases/{case_uid}/geometry/{side}/surface",
            sha256=artifact.sha256,
            etag=artifact.etag,
            size_bytes=artifact.size_bytes,
        )

    def _derived_geometry(
        self, case_uid: str
    ) -> tuple[Path, dict[str, Any], Path]:
        try:
            imported_root = resolve_active_geometry_version(self.root, case_uid)
        except GeometryVersionError as exc:
            raise MedicalArtifactError(str(exc)) from exc
        result_path = derived_geometry_result_path(self.root, case_uid, imported_root)
        result = _load_json(result_path)
        if (
            not isinstance(result, dict)
            or result.get("case_uid") != case_uid
            or result.get("imported_version") != imported_root.name
            or result.get("original_geometry_immutable") is not True
            or result.get("model_inference_run") is not False
            or result.get("vmtk_rerun") is not False
        ):
            raise MedicalArtifactError("derived_geometry_manifest_mismatch")
        return imported_root, result, result_path.parent

    def geometry_centerline(
        self, case_uid: str, side: str
    ) -> ResolvedMedicalArtifact:
        if side not in {"left", "right"}:
            raise MedicalArtifactError("geometry_side_not_whitelisted")
        imported_root, result, _ = self._derived_geometry(case_uid)
        cache_key = (
            case_uid,
            f"geometry_centerline_{imported_root.name}_{side}",
        )
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        side_result = result.get("sides", {}).get(side, {})
        if side_result.get("centerline_status") != "CENTERLINE_VALIDATED":
            raise MedicalArtifactError("geometry_centerline_not_validated")
        relative = side_result.get("centerline_source_relative_path")
        expected = side_result.get("centerline_source_sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise MedicalArtifactError("geometry_centerline_provenance_missing")
        path = _contained(self.root / relative, imported_root / "private")
        actual = _sha256(path)
        if actual != expected:
            raise MedicalArtifactError("geometry_centerline_sha256_mismatch")
        artifact = ResolvedMedicalArtifact(
            artifact_id=f"geometry_centerline_{side}",
            path=path,
            sha256=actual,
            size_bytes=path.stat().st_size,
            kind="GEOMETRY",
            structure=f"carotid_centerline_{side}",
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            technical_qc="PASS",
            media_type="application/vnd.vtk",
            filename=f"carotid_centerline_{side}.vtp",
            mtime_ns=path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def geometry_centerline_descriptor(
        self, case_uid: str, side: str
    ) -> GeometryArtifactDescriptor:
        artifact = self.geometry_centerline(case_uid, side)
        return GeometryArtifactDescriptor(
            artifact_id=artifact.artifact_id,
            side=side,
            kind="VALIDATED_CENTERLINE",
            content_url=f"/api/cases/{case_uid}/geometry/{side}/centerline",
            sha256=artifact.sha256,
            etag=artifact.etag,
            size_bytes=artifact.size_bytes,
            visualization_only=False,
        )

    def geometry_profile(self, case_uid: str, side: str) -> dict[str, Any]:
        if side not in {"left", "right"}:
            raise MedicalArtifactError("geometry_side_not_whitelisted")
        _, result, derived_root = self._derived_geometry(case_uid)
        side_result = result.get("sides", {}).get(side, {})
        if side_result.get("diameter_profile_status") != "REAL_PHYSICAL_PROFILE_AVAILABLE":
            raise MedicalArtifactError("geometry_profile_not_available")
        relative = side_result.get("cross_sections_relative_path")
        expected = side_result.get("cross_sections_sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise MedicalArtifactError("geometry_profile_provenance_missing")
        path = _contained(self.root / relative, derived_root)
        if _sha256(path) != expected:
            raise MedicalArtifactError("geometry_profile_sha256_mismatch")
        numeric_fields = {
            "index": int,
            "arclength_mm": float,
            "ras_x_mm": float,
            "ras_y_mm": float,
            "ras_z_mm": float,
            "mis_radius_mm": float,
            "mis_diameter_mm": float,
            "edt_radius_mm": float,
            "mis_edt_error_mm": float,
            "section_area_mm2": float,
            "equivalent_diameter_mm": float,
            "minimum_caliper_mm": float,
            "maximum_caliper_mm": float,
            "area_uncertainty_upper_bound_mm2": float,
            "diameter_uncertainty_upper_bound_mm": float,
        }
        boolean_fields = {
            "plaque_adjacent",
            "section_closed",
            "centerline_component_selected",
            "section_valid",
        }
        points: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                parsed: dict[str, Any] = dict(row)
                for field, converter in numeric_fields.items():
                    value = row.get(field, "")
                    parsed[field] = converter(value) if value not in {None, ""} else None
                for field in boolean_fields:
                    parsed[field] = row.get(field) == "True"
                points.append(parsed)
        return {
            "status": side_result["diameter_profile_status"],
            "points": points,
            "cross_sections_status": side_result["cross_sections_status"],
            "cross_sections_qc": side_result["cross_sections_qc"],
            "nascet_candidate": side_result["nascet_candidate"],
        }

    def second_model_segmentation(
        self, case_uid: str, structure: str
    ) -> ResolvedMedicalArtifact:
        if structure not in SECOND_MODEL_STRUCTURES:
            raise MedicalArtifactError("structure_not_whitelisted")
        cache_key = (case_uid, structure)
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        _, tissue, side = structure.split("_", 2)
        bundle_root, manifest = self._second_model_private_manifest(case_uid)
        record = next(
            (
                item
                for item in manifest.get("masks", [])
                if item.get("status") == "PRODUCED"
                and item.get("structure") == tissue
                and item.get("provenance", {}).get("side") == side
            ),
            None,
        )
        if record is None:
            raise MedicalArtifactError("second_model_segmentation_not_in_manifest")
        provenance = record.get("provenance", {})
        source = self.source(case_uid)
        if (
            provenance.get("case_uid") != case_uid
            or provenance.get("source_sha256") != source.sha256
            or provenance.get("structure") != tissue
            or provenance.get("side") != side
        ):
            raise MedicalArtifactError("second_model_segmentation_provenance_mismatch")
        path = _contained(bundle_root / str(record["archive_path"]), bundle_root)
        actual = _sha256(path)
        if actual != provenance.get("mask_sha256"):
            raise MedicalArtifactError("second_model_segmentation_sha256_mismatch")
        artifact = ResolvedMedicalArtifact(
            artifact_id=f"segmentation_{structure}",
            path=path,
            sha256=actual,
            size_bytes=path.stat().st_size,
            kind="SEGMENTATION",
            structure=structure,
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            technical_qc="WARN",
            mtime_ns=path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def viewer_labelmap(self, case_uid: str) -> ResolvedMedicalArtifact:
        cache_key = (case_uid, "carotid_viewer_labelmap")
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        source = self.source(case_uid)
        masks = {
            structure: self.segmentation(case_uid, structure)
            for structure in TOTAL_SEG_STRUCTURES
        }
        output_root = self.root / "artifacts_private/viewer" / case_uid / "cornerstone-v1"
        ensure_private_directory(output_root)
        output_path = output_root / "carotid_visualization_labelmap.nii"
        manifest_path = output_root / "provenance_manifest.json"
        expected_inputs = {name: item.sha256 for name, item in masks.items()}

        if output_path.exists() or manifest_path.exists():
            if not output_path.exists() or not manifest_path.exists():
                raise MedicalArtifactError("viewer_labelmap_partial_existing_state")
            manifest = _load_json(manifest_path)
            if (
                not isinstance(manifest, dict)
                or manifest.get("case_uid") != case_uid
                or manifest.get("source_sha256") != source.sha256
                or manifest.get("input_mask_sha256") != expected_inputs
                or manifest.get("visualization_contract")
                != "VISUALIZATION_ONLY_SEGMENTATION_LABELMAP"
            ):
                raise MedicalArtifactError("viewer_labelmap_provenance_mismatch")
            actual = _sha256(output_path)
            if actual != manifest.get("sha256"):
                raise MedicalArtifactError("viewer_labelmap_sha256_mismatch")
        else:
            source_image = nib.load(str(source.path))
            labelmap = np.zeros(source_image.shape, dtype=np.uint8)
            occupied = np.zeros(source_image.shape, dtype=bool)
            for label, structure in TOTAL_SEG_VISUALIZATION_LABELS.items():
                mask_image = nib.load(str(masks[structure].path))
                if mask_image.shape != source_image.shape or not np.allclose(
                    mask_image.affine, source_image.affine, atol=1e-5
                ):
                    raise MedicalArtifactError(f"viewer_mask_geometry_mismatch:{structure}")
                mask = np.asanyarray(mask_image.dataobj).astype(bool, copy=False)
                if np.logical_and(occupied, mask).any():
                    raise MedicalArtifactError("viewer_mask_overlap_detected")
                labelmap[mask] = label
                occupied |= mask
            header = source_image.header.copy()
            header.set_data_dtype(np.uint8)
            viewer_image = nib.Nifti1Image(labelmap, source_image.affine, header)
            qform, qcode = source_image.get_qform(coded=True)
            sform, scode = source_image.get_sform(coded=True)
            viewer_image.set_qform(qform, int(qcode or 0))
            viewer_image.set_sform(sform, int(scode or 0))
            temporary = output_root / ".carotid_visualization_labelmap.tmp.nii"
            nib.save(viewer_image, str(temporary))
            temporary.replace(output_path)
            make_private(output_path)
            actual = _sha256(output_path)
            manifest = {
                "schema_version": 1,
                "case_uid": case_uid,
                "classification": "LOCAL_DERIVED_MEDICAL_DATA",
                "visualization_contract": "VISUALIZATION_ONLY_SEGMENTATION_LABELMAP",
                "scientific_measurement_eligible": False,
                "smoothing_applied": False,
                "morphology_applied": False,
                "source_sha256": source.sha256,
                "input_mask_sha256": expected_inputs,
                "labels": TOTAL_SEG_VISUALIZATION_LABELS,
                "sha256": actual,
            }
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            make_private(manifest_path)
        artifact = ResolvedMedicalArtifact(
            artifact_id="carotid_visualization_labelmap",
            path=output_path,
            sha256=actual,
            size_bytes=output_path.stat().st_size,
            kind="SEGMENTATION",
            structure="carotid_visualization_labelmap",
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            media_type="application/octet-stream",
            filename="carotid_visualization_labelmap.nii",
            mtime_ns=output_path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def second_model_viewer_labelmap(
        self, case_uid: str
    ) -> ResolvedMedicalArtifact:
        cache_key = (case_uid, "carotid_specific_visualization_labelmap")
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        source = self.source(case_uid)
        masks = {
            structure: self.second_model_segmentation(case_uid, structure)
            for structure in SECOND_MODEL_STRUCTURES
        }
        output_root = (
            self.root / "artifacts_private/viewer" / case_uid / "cornerstone-v2"
        )
        ensure_private_directory(output_root)
        output_path = output_root / "carotid_specific_visualization_labelmap.nii"
        manifest_path = output_root / "provenance_manifest.json"
        expected_inputs = {name: item.sha256 for name, item in masks.items()}

        if output_path.exists() or manifest_path.exists():
            if not output_path.exists() or not manifest_path.exists():
                raise MedicalArtifactError("second_model_labelmap_partial_existing_state")
            manifest = _load_json(manifest_path)
            if (
                not isinstance(manifest, dict)
                or manifest.get("case_uid") != case_uid
                or manifest.get("source_sha256") != source.sha256
                or manifest.get("input_mask_sha256") != expected_inputs
                or manifest.get("visualization_contract")
                != "VISUALIZATION_ONLY_SECOND_MODEL_LABELMAP"
            ):
                raise MedicalArtifactError("second_model_labelmap_provenance_mismatch")
            actual = _sha256(output_path)
            if actual != manifest.get("sha256"):
                raise MedicalArtifactError("second_model_labelmap_sha256_mismatch")
        else:
            source_image = nib.load(str(source.path))
            labelmap = np.zeros(source_image.shape, dtype=np.uint8)
            occupied = np.zeros(source_image.shape, dtype=bool)
            for label, structure in SECOND_MODEL_VISUALIZATION_LABELS.items():
                mask_image = nib.load(str(masks[structure].path))
                if mask_image.shape != source_image.shape or not np.allclose(
                    mask_image.affine, source_image.affine, atol=1e-5
                ):
                    raise MedicalArtifactError(
                        f"second_model_viewer_geometry_mismatch:{structure}"
                    )
                mask = np.asanyarray(mask_image.dataobj).astype(bool, copy=False)
                if np.logical_and(occupied, mask).any():
                    raise MedicalArtifactError("second_model_viewer_overlap_detected")
                labelmap[mask] = label
                occupied |= mask
            header = source_image.header.copy()
            header.set_data_dtype(np.uint8)
            viewer_image = nib.Nifti1Image(labelmap, source_image.affine, header)
            qform, qcode = source_image.get_qform(coded=True)
            sform, scode = source_image.get_sform(coded=True)
            viewer_image.set_qform(qform, int(qcode or 0))
            viewer_image.set_sform(sform, int(scode or 0))
            temporary = output_root / ".carotid_specific_visualization_labelmap.tmp.nii"
            nib.save(viewer_image, str(temporary))
            temporary.replace(output_path)
            make_private(output_path)
            actual = _sha256(output_path)
            manifest = {
                "schema_version": 1,
                "case_uid": case_uid,
                "classification": "LOCAL_DERIVED_MEDICAL_DATA",
                "visualization_contract": "VISUALIZATION_ONLY_SECOND_MODEL_LABELMAP",
                "scientific_measurement_eligible": False,
                "source_model": "CarotidAnalyzer",
                "smoothing_applied": False,
                "morphology_applied": False,
                "source_sha256": source.sha256,
                "input_mask_sha256": expected_inputs,
                "labels": SECOND_MODEL_VISUALIZATION_LABELS,
                "sha256": actual,
            }
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            make_private(manifest_path)
        artifact = ResolvedMedicalArtifact(
            artifact_id="carotid_specific_visualization_labelmap",
            path=output_path,
            sha256=actual,
            size_bytes=output_path.stat().st_size,
            kind="SEGMENTATION",
            structure="carotid_specific_visualization_labelmap",
            classification="LOCAL_DERIVED_MEDICAL_DATA",
            technical_qc="WARN",
            media_type="application/octet-stream",
            filename="carotid_specific_visualization_labelmap.nii",
            mtime_ns=output_path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact

    def manifest(self, case_uid: str) -> CaseImagingManifest:
        source = self.source(case_uid)
        total_available = (
            self.root
            / f"deepbridge_cuda_private_artifacts_{case_uid}"
            / "provenance_manifest.json"
        ).is_file()
        second_available = (
            self.root
            / "artifacts_private"
            / "imported_second_model"
            / case_uid
            / "private"
            / "provenance_manifest.json"
        ).is_file()
        segmentations: list[MedicalArtifactDescriptor] = []
        viewer_labelmap = None
        second_model_labelmap = None
        if total_available:
            segmentations.extend(
                self._descriptor(case_uid, self.segmentation(case_uid, structure))
                for structure in TOTAL_SEG_STRUCTURES
            )
            viewer_labelmap = self._descriptor(
                case_uid,
                self.viewer_labelmap(case_uid),
                viewer_labelmap=True,
                segments=TOTAL_SEG_VISUALIZATION_LABELS,
            )
        if second_available:
            segmentations.extend(
                self._descriptor(
                    case_uid, self.second_model_segmentation(case_uid, structure)
                )
                for structure in SECOND_MODEL_STRUCTURES
            )
            second_model_labelmap = self._descriptor(
                case_uid,
                self.second_model_viewer_labelmap(case_uid),
                viewer_labelmap=True,
                segments=SECOND_MODEL_VISUALIZATION_LABELS,
            )
        return CaseImagingManifest(
            case_uid=case_uid,
            source=self._descriptor(case_uid, source),
            viewer_source=self._descriptor(
                case_uid, self.viewer_source(case_uid), viewer_source=True
            ),
            segmentations=segmentations,
            viewer_labelmap=viewer_labelmap,
            second_model_labelmap=second_model_labelmap,
        )

    @staticmethod
    def _descriptor(
        case_uid: str,
        artifact: ResolvedMedicalArtifact,
        *,
        viewer_labelmap: bool = False,
        viewer_source: bool = False,
        segments: dict[int, str] | None = None,
    ) -> MedicalArtifactDescriptor:
        if viewer_source:
            content_url = f"/api/cases/{case_uid}/imaging/viewer-source"
        elif artifact.kind == "SOURCE_CTA":
            content_url = f"/api/cases/{case_uid}/imaging/source"
        else:
            content_url = f"/api/cases/{case_uid}/segmentations/{artifact.structure}"
        visualization_bounds = None
        if viewer_labelmap:
            visualization_bounds = _cached_visualization_bounds(
                str(artifact.path), artifact.sha256, artifact.mtime_ns
            )
        return MedicalArtifactDescriptor(
            artifact_id=artifact.artifact_id,
            kind=artifact.kind,
            structure=artifact.structure,
            content_url=content_url,
            sha256=artifact.sha256,
            etag=artifact.etag,
            size_bytes=artifact.size_bytes,
            technical_qc=artifact.technical_qc,
            classification=artifact.classification,
            media_type=artifact.media_type,
            visualization_contract=(
                (
                    "VISUALIZATION_ONLY_SECOND_MODEL_LABELMAP"
                    if artifact.artifact_id
                    == "carotid_specific_visualization_labelmap"
                    else "VISUALIZATION_ONLY_SEGMENTATION_LABELMAP"
                )
                if viewer_labelmap
                else (
                    "LOSSLESS_INTENSITY_PRESERVING_INT16_FOR_LOCAL_VIEWING"
                    if viewer_source
                    else None
                )
            ),
            segments=segments if viewer_labelmap and segments is not None else {},
            visualization_bounds_ras_mm=visualization_bounds,
        )

    def viewer_source(self, case_uid: str) -> ResolvedMedicalArtifact:
        cache_key = (case_uid, "source_cta_lossless_int16_viewer")
        cached = self._cached_artifact(cache_key)
        if cached is not None:
            return cached
        source = self.source(case_uid)
        output_root = (
            self.root
            / "artifacts_private/viewer"
            / case_uid
            / "cornerstone-source-v2"
        )
        ensure_private_directory(output_root)
        output_path = output_root / "source_cta_lossless_int16.nii"
        manifest_path = output_root / "source_cta_lossless_int16.provenance.json"
        visualization_contract = (
            "LOSSLESS_INTENSITY_PRESERVING_INT16_FOR_LOCAL_VIEWING"
        )
        if output_path.exists() or manifest_path.exists():
            if not output_path.exists() or not manifest_path.exists():
                raise MedicalArtifactError("viewer_source_partial_existing_state")
            manifest = _load_json(manifest_path)
            if (
                not isinstance(manifest, dict)
                or manifest.get("case_uid") != case_uid
                or manifest.get("compressed_source_sha256") != source.sha256
                or manifest.get("visualization_contract") != visualization_contract
            ):
                raise MedicalArtifactError("viewer_source_provenance_mismatch")
            actual = _sha256(output_path)
            if manifest.get("sha256") != actual:
                raise MedicalArtifactError("viewer_source_sha256_mismatch")
        else:
            temporary = output_root / ".source_cta_decompressed.tmp.nii"
            converted = output_root / ".source_cta_lossless_int16.tmp.nii"
            try:
                with gzip.open(source.path, "rb") as compressed, temporary.open("wb") as target:
                    shutil.copyfileobj(compressed, target, length=1024 * 1024)
            except (OSError, EOFError) as exc:
                if temporary.exists():
                    temporary.unlink()
                raise MedicalArtifactError("viewer_source_gzip_decompression_failed") from exc
            try:
                image = nib.load(str(temporary), mmap=True)
                source_dtype = np.dtype(image.get_data_dtype())
                source_data = np.asanyarray(image.dataobj)
                intensity_min = int(np.min(source_data))
                intensity_max = int(np.max(source_data))
                int16 = np.iinfo(np.int16)
                if intensity_min < int16.min or intensity_max > int16.max:
                    raise MedicalArtifactError(
                        "viewer_source_not_losslessly_representable_as_int16"
                    )
                narrowed = source_data.astype(np.int16, copy=source_dtype != np.int16)
                header = image.header.copy()
                header.set_data_dtype(np.int16)
                header.set_slope_inter(1.0, 0.0)
                nib.save(nib.Nifti1Image(narrowed, image.affine, header), str(converted))
                converted.replace(output_path)
            finally:
                temporary.unlink(missing_ok=True)
                converted.unlink(missing_ok=True)
            make_private(output_path)
            actual = _sha256(output_path)
            manifest = {
                "schema_version": 2,
                "case_uid": case_uid,
                "classification": "LOCAL_RAW_MEDICAL_DATA",
                "visualization_contract": visualization_contract,
                "compressed_source_sha256": source.sha256,
                "source_dtype": str(source_dtype),
                "viewer_dtype": "int16",
                "intensity_min": intensity_min,
                "intensity_max": intensity_max,
                "intensity_values_preserved_exactly": True,
                "voxel_transform_applied": source_dtype != np.dtype(np.int16),
                "voxel_transform": (
                    "LOSSLESS_DTYPE_NARROWING"
                    if source_dtype != np.dtype(np.int16)
                    else "NONE"
                ),
                "resampling_applied": False,
                "affine_preserved": True,
                "scientific_measurement_eligible": False,
                "sha256": actual,
            }
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            make_private(manifest_path)
        artifact = ResolvedMedicalArtifact(
            artifact_id="source_cta_lossless_int16_viewer",
            path=output_path,
            sha256=actual,
            size_bytes=output_path.stat().st_size,
            kind="SOURCE_CTA",
            structure=None,
            classification="LOCAL_RAW_MEDICAL_DATA",
            media_type="application/octet-stream",
            filename="source_cta_lossless_int16.nii",
            mtime_ns=output_path.stat().st_mtime_ns,
        )
        self._cache[cache_key] = artifact
        return artifact
