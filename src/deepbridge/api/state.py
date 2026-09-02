from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Any

from .models import (
    CaseDetail,
    CaseSummary,
    ClinicalReadiness,
    EcstEvidence,
    GeometrySideEvidence,
    NascetEvidence,
    PlaqueEvidence,
    ProvenanceSummary,
    SegmentationStructure,
    SideState,
    SourceSummary,
    SurfaceMeshQC,
)
from .geometry_versions import (
    GeometryVersionError,
    derived_geometry_result_path,
    resolve_active_geometry_version,
)
from ..geometry.nascet import nascet_category, nascet_percentage
from ..geometry.research_nascet import ResearchNascetError, interpret_persisted_sections


class ProductStateError(RuntimeError):
    """Sanitized project truth is absent or violates the product contract."""


def _json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProductStateError(f"state_unavailable:{path.name}") from exc
    if not isinstance(payload, dict):
        raise ProductStateError(f"state_invalid:{path.name}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _failure_classification(side: dict[str, Any]) -> str:
    stages = side.get("stage_summary", [])
    if side.get("surface_status") != "PASS":
        return "SURFACE_TOPOLOGY_FAILURE"
    section_failures = [
        stage
        for stage in stages
        if stage.get("stage") == "sections" and stage.get("status") != "PASS"
    ]
    if section_failures:
        return "SECTIONS_FAILURE"
    centerline_failures = [
        stage
        for stage in stages
        if stage.get("stage") == "centerline" and stage.get("status") != "PASS"
    ]
    if centerline_failures:
        return (
            "VMTK_DELAUNAY_VORONOI_FAILURE"
            if any(stage.get("status") == "VMTK_NATIVE_CRASH" for stage in centerline_failures)
            else "CENTERLINE_VALIDATION_FAILURE"
        )
    if side.get("geometry_status") == "PASS":
        return "NONE"
    if side.get("component_selection") is None or side.get("seed_evidence") is None:
        return "SEED_OR_BRANCH_FAILURE"
    return "OTHER_NATIVE_FAILURE"


def _geometry_evidence(
    side_name: str,
    payload: dict[str, Any],
    method: dict[str, Any],
    derived: dict[str, Any] | None = None,
) -> GeometrySideEvidence:
    mesh = payload.get("mesh_qc", {}).get("cleaned") or payload.get("surface_qc")
    if not isinstance(mesh, dict):
        raise ProductStateError(f"state_invalid:geometry_mesh_qc:{side_name}")
    mesh_qc = SurfaceMeshQC(
        passed=bool(mesh.get("pass")),
        points=int(mesh["points"]),
        triangles=int(mesh["triangles"]),
        connected_regions=int(mesh["connected_regions"]),
        boundary_edges=int(mesh["boundary_edges"]),
        non_manifold_edges=int(mesh["non_manifold_edges"]),
        degenerate_cells_present=int(mesh["degenerate_cells_present"]),
        degenerate_cells_removed=int(mesh["degenerate_cells_removed"]),
        open_profile_status=str(mesh["open_profile_status"]),
        bounds_ras_mm=tuple(float(value) for value in mesh["bounds_ras_mm"]),
        measurement_surface_smoothed=bool(mesh["measurement_surface_smoothed"]),
        scale_changed=bool(mesh["scale_changed"]),
        artificial_bridge_applied=bool(mesh["artificial_bridge_applied"]),
        self_intersection_check=str(mesh["self_intersection_check"]),
    )
    effective = derived or payload
    candidate = effective.get("final_nascet") or effective.get("nascet_candidate", {})
    measurements_emitted = candidate.get("measurements_emitted") is True or candidate.get("status") == "NASCET_CANDIDATE"
    measurement_keys = {
        "stenosis_pct",
        "d_min_mm",
        "d_reference_mm",
        "lesion_location_world_mm",
        "reference_segment_world_mm",
    }
    if not measurements_emitted:
        if measurement_keys.intersection(candidate):
            raise ProductStateError(f"state_invalid:unvalidated_nascet_fields:{side_name}")
        nascet = NascetEvidence(
            status=str(candidate.get("status", "NOT_COMPUTABLE")),
            qc=[str(value) for value in candidate.get("qc", [])],
            method=str(candidate.get("method", method.get("nascet", "NASCET"))),
            reason=str(candidate.get("reason", "MEASUREMENTS_NOT_EMITTED")),
            limitations=[str(value) for value in candidate.get("limitations", [])],
        )
    else:
        if (
            payload.get("surface_status") != "PASS"
            or effective.get("centerline_status")
            not in {"PASS", "CENTERLINE_VALIDATED"}
            or effective.get("cross_sections_status")
            not in {"PASS", "CROSS_SECTIONS_VALIDATED"}
        ):
            raise ProductStateError(f"state_invalid:nascet_without_valid_geometry:{side_name}")
        d_min = float(candidate["d_min_mm"])
        d_ref = float(candidate["d_reference_mm"])
        value = float(candidate["stenosis_pct"])
        if not all(math.isfinite(item) and item > 0 for item in (d_min, d_ref)):
            raise ProductStateError(f"state_invalid:nascet_nonpositive_diameter:{side_name}")
        try:
            expected = nascet_percentage(d_min, d_ref)
            category = nascet_category(value)
        except ValueError as exc:
            raise ProductStateError(f"state_invalid:nascet_domain:{side_name}") from exc
        tolerance = 0.2 if candidate.get("status") == "NASCET_RESEARCH_ESTIMATE" else 1e-4
        if not math.isfinite(value) or not math.isclose(value, expected, abs_tol=tolerance):
            raise ProductStateError(f"state_invalid:nascet_formula_mismatch:{side_name}")
        support = candidate.get("profile_support", {})
        if (
            float(support.get("reference_length_mm", 0.0)) < 9.0
            or abs(float(support.get("reference_slope_mm_per_mm", math.inf))) > 0.05
            or not {
                "earliest_stable_non_tapering_distal_ica_reference",
                "stable_distal_reference",
            }.intersection(candidate.get("qc", []))
        ):
            raise ProductStateError(f"state_invalid:nascet_reference_qc:{side_name}")
        nascet = NascetEvidence(
            status=str(candidate.get("status", "NASCET_CANDIDATE")),
            value_pct=value,
            category=category,
            lower_bound_pct=(float(candidate["lower_bound_pct"]) if candidate.get("lower_bound_pct") is not None else None),
            upper_bound_pct=(float(candidate["upper_bound_pct"]) if candidate.get("upper_bound_pct") is not None else None),
            category_status=candidate.get("category_status"),
            threshold_50_status=candidate.get("threshold_50_status"),
            threshold_70_status=candidate.get("threshold_70_status"),
            d_min_mm=d_min,
            d_min_lower_mm=(float(candidate["d_min_lower_mm"]) if candidate.get("d_min_lower_mm") is not None else None),
            d_min_upper_mm=(float(candidate["d_min_upper_mm"]) if candidate.get("d_min_upper_mm") is not None else None),
            d_reference_mm=d_ref,
            d_reference_lower_mm=(float(candidate["d_reference_lower_mm"]) if candidate.get("d_reference_lower_mm") is not None else None),
            d_reference_upper_mm=(float(candidate["d_reference_upper_mm"]) if candidate.get("d_reference_upper_mm") is not None else None),
            dmin_world_ras_mm=tuple(float(v) for v in candidate["lesion_location_world_mm"]),
            reference_segment_world_ras_mm={
                key: tuple(float(v) for v in candidate["reference_segment_world_mm"][key])
                for key in ("start", "end")
            },
            qc=[str(value) for value in candidate.get("qc", [])],
            method=str(candidate.get("method", method.get("nascet", "NASCET"))),
            profile_support={str(key): value for key, value in support.items()},
            uncertainty_method=(str(candidate["uncertainty_method"]) if candidate.get("uncertainty_method") else None),
            limitations=[str(value) for value in candidate.get("limitations", [])],
        )
    ecst_payload = effective.get("ecst", {})
    ecst = EcstEvidence(
        status=str(ecst_payload.get("status", "NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE")),
        value_pct=(
            float(ecst_payload["value_pct"])
            if ecst_payload.get("value_pct") is not None
            else None
        ),
        method=str(method.get("ecst", "no NASCET conversion")),
        reason=str(ecst_payload.get("reason", "ORIGINAL_BULB_DIAMETER_NOT_ESTABLISHED")),
        conversion_from_nascet_used=False,
    )
    selected_attempt = (
        derived.get("centerline_attempt_used")
        if derived
        else payload.get("selected_attempt")
    )
    sections_status = effective.get("cross_sections_status")
    sections_pass = sections_status in {"PASS", "CROSS_SECTIONS_VALIDATED"}
    centerline_length = (
        derived.get("centerline_length_mm")
        if derived
        else payload.get("centerline", {}).get("length_mm")
    )
    limitations = (
        [
            "Original vmtkCenterlineSections crashed; independent native orthogonal sections were used.",
            "Diameter profiles are research evidence and are not clinically validated.",
            *[str(value) for value in candidate.get("limitations", [])],
        ]
        if derived
        else [str(value) for value in payload.get("limitations", [])]
    )
    return GeometrySideEvidence(
        side=side_name,
        geometry_status=(
            "GEOMETRY_EVIDENCE_COMPLETED"
            if derived and sections_pass
            else str(payload["geometry_status"])
        ),
        surface_status=str(payload["surface_status"]),
        mesh_qc=mesh_qc,
        centerline_status=str(effective.get("centerline_status")),
        centerline_attempt_used=(int(selected_attempt) if selected_attempt is not None else None),
        centerline_length_mm=(
            float(centerline_length)
            if centerline_length is not None
            else None
        ),
        diameter_profile_status=str(
            effective.get("diameter_profile_status", "NOT_AVAILABLE")
        ),
        sections_status=str(sections_status),
        number_of_valid_sections=(
            int(
                effective.get("number_of_valid_sections")
                if derived
                else payload.get("cross_section_count")
            )
            if sections_pass
            and (
                effective.get("number_of_valid_sections") is not None
                if derived
                else payload.get("cross_section_count") is not None
            )
            else None
        ),
        sections_qc=(
            dict(effective.get("cross_sections_qc", {})) if derived else {}
        ),
        stenosis_detection_status=str(
            candidate.get("stenosis_detection_status", "UNDETERMINED")
        ),
        failure_classification=(
            "NONE" if derived and sections_pass else _failure_classification(payload)
        ),
        nascet=nascet,
        ecst=ecst,
        plaque_status="PRODUCED_SEGMENTATION_MASK_NOT_QUANTIFIED",
        evidence_quality=(
            "VALIDATED_GEOMETRY_WITH_UNCERTAINTY_AWARE_NASCET"
            if derived and sections_pass and measurements_emitted
            else "VALIDATED_GEOMETRY_NASCET_BLOCKED"
            if derived and sections_pass and not measurements_emitted
            else str(payload.get("evidence_quality", "INSUFFICIENT"))
        ),
        limitations=limitations,
    )


class ProductState:
    def __init__(self, root: Path) -> None:
        self.root = root
        reports_root = root / "reports"
        clinical_path = reports_root / "clinical_data_truth.json"
        manifest_path = reports_root / "case_manifest.json"
        self._cases: dict[str, CaseDetail] = {}

        # A public clone deliberately contains no medical reports.  Missing both
        # files is therefore a valid empty installation; a partially present
        # state remains an error because it cannot establish provenance.
        if not clinical_path.exists() and not manifest_path.exists():
            self._clinical = {}
            return
        if not clinical_path.is_file() or not manifest_path.is_file():
            raise ProductStateError("state_incomplete:clinical_or_case_manifest_missing")

        self._clinical = _json(clinical_path)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProductStateError("state_unavailable:case_manifest.json") from exc
        if not isinstance(manifest, list):
            raise ProductStateError("state_invalid:case_manifest.json")
        reports = sorted(root.glob("reports/post_cuda_geometry_case_*.json"))
        reports_by_case: dict[str, dict[str, Any]] = {}
        for path in reports:
            report = _json(path)
            case_uid = str(report.get("case_uid", ""))
            if not case_uid or case_uid in reports_by_case:
                raise ProductStateError("state_invalid:duplicate_case_uid")
            reports_by_case[case_uid] = report
        manifest_case_uids: set[str] = set()
        for raw_case in manifest:
            if not isinstance(raw_case, dict):
                raise ProductStateError("state_invalid:case_manifest_entry")
            case_uid = str(raw_case.get("case_uid", ""))
            if not case_uid or case_uid in manifest_case_uids:
                raise ProductStateError("state_invalid:duplicate_case_uid")
            manifest_case_uids.add(case_uid)
            if (
                raw_case.get("mapping_status") != "MATCHED_UNIQUE"
                or raw_case.get("qc_status") != "PASS"
            ):
                continue
            report = reports_by_case.get(case_uid)
            if report is None:
                self._cases[case_uid] = self._build_source_only_case(raw_case)
                continue
            if report.get("source_fingerprint", {}).get("sha256") != raw_case.get(
                "nifti_sha256"
            ):
                raise ProductStateError("state_invalid:report_source_case_mismatch")
            if case_uid in self._cases:
                raise ProductStateError("state_invalid:duplicate_case_uid")
            imported_root = root / "artifacts_private/imported_second_model" / case_uid
            second_model = self._load_verified_second_model(imported_root, report)
            geometry_result = self._load_verified_geometry(case_uid, report)
            plaque_result = self._load_verified_plaque(case_uid, report, geometry_result)
            self._cases[case_uid] = self._build_case(
                report, second_model, geometry_result, plaque_result
            )
        if set(reports_by_case).difference(manifest_case_uids):
            raise ProductStateError("state_invalid:report_case_not_in_manifest")
        if not self._cases:
            raise ProductStateError("state_unavailable:no_verified_cases")

    @staticmethod
    def _build_source_only_case(manifest_case: dict[str, Any]) -> CaseDetail:
        dimensions = manifest_case.get("dimensions")
        spacing = manifest_case.get("spacing")
        if (
            not isinstance(dimensions, list)
            or len(dimensions) != 3
            or not isinstance(spacing, list)
            or len(spacing) != 3
        ):
            raise ProductStateError("state_invalid:source_geometry")
        sides = [
            SideState(
                side=side,
                pairing="NOT_AVAILABLE",
                physical_gap_mm=None,
                second_model="NOT_RUN",
                second_model_warnings=[],
                geometry="NOT_AVAILABLE",
                centerline="NOT_AVAILABLE",
                nascet_status="NOT_COMPUTABLE_INPUTS_UNAVAILABLE",
                nascet_candidate_pct=None,
                ecst_status="NOT_COMPUTABLE_INPUTS_UNAVAILABLE",
            )
            for side in ("left", "right")
        ]
        return CaseDetail(
            case_uid=str(manifest_case["case_uid"]),
            evidence_version=None,
            active_version=True,
            source=SourceSummary(
                dimensions=tuple(int(value) for value in dimensions),
                spacing_mm=tuple(float(value) for value in spacing),
            ),
            workflow_state="GPU_REQUIRED",
            left_gap_mm=None,
            right_gap_mm=None,
            available_evidence=["SOURCE_CTA"],
            missing_evidence=[
                "TOTALSEGMENTATOR",
                "CAROTID_SPECIFIC_SEGMENTATION",
                "MEASUREMENT_SURFACE",
                "CENTERLINE",
                "CROSS_SECTIONS",
                "NASCET",
                "ECST",
            ],
            sides=sides,
            provenance=ProvenanceSummary(
                totalsegmentator_version=None,
                resolution="native",
                device=None,
                cuda_truth_verified=False,
            ),
            limitations=[
                "Only the checksum-verified local CTA is available for this case.",
                "No segmentation, geometry, NASCET, ECST, or clinical recommendation was copied from another case.",
                "Compatible NVIDIA CUDA execution is required before segmentation can be produced.",
            ],
        )

    def _load_verified_second_model(
        self, imported_root: Path, report: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not imported_root.exists():
            return None
        result = _json(imported_root / "sanitized/second_model_result.json")
        receipt = _json(imported_root / "import_receipt.json")
        case_uid = str(report["case_uid"])
        source_sha256 = str(report["source_fingerprint"]["sha256"])
        if (
            result.get("case_uid") != case_uid
            or result.get("classification") != "EXTERNAL_SANITIZED_REVIEW_ONLY"
            or result.get("contains_masks") is not False
            or result.get("contains_source") is not False
            or receipt.get("case_uid") != case_uid
            or receipt.get("source_sha256") != source_sha256
            or receipt.get("import_contract") != "VERIFIED_NO_OVERWRITE"
            or receipt.get("model_commit")
            != result.get("model", {}).get("upstream_commit")
            or receipt.get("model_weight_sha256")
            != result.get("model", {}).get("weight_sha256")
            or set(result.get("sides", {})) != {"left", "right"}
        ):
            raise ProductStateError("state_invalid:imported_second_model")
        return result

    def _load_verified_geometry(
        self, case_uid: str, report: dict[str, Any]
    ) -> dict[str, Any] | None:
        case_root = self.root / "artifacts_private/imported_geometry" / case_uid
        if not case_root.exists():
            return None
        try:
            imported = resolve_active_geometry_version(self.root, case_uid)
        except GeometryVersionError as exc:
            raise ProductStateError(f"state_invalid:{exc}") from exc
        result_path = imported / "sanitized" / f"geometry_result_{case_uid}.json"
        result = _json(result_path)
        receipt = _json(imported / "import_receipt.json")
        expected_member_hash = receipt.get("sanitized_member_sha256", {}).get(
            result_path.name
        )
        if (
            result.get("schema_version") != 3
            or result.get("case_uid") != case_uid
            or result.get("classification") != "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"
            or result.get("source_fingerprint", {}).get("sha256")
            != report["source_fingerprint"]["sha256"]
            or set(result.get("sides", {})) != {"left", "right"}
            or receipt.get("case_uid") != case_uid
            or receipt.get("source_sha256") != report["source_fingerprint"]["sha256"]
            or receipt.get("import_contract") != "VERIFIED_VERSIONED_NO_OVERWRITE"
            or receipt.get("runner") != result.get("runtime", {}).get("runner")
            or receipt.get("vmtk_version") != result.get("runtime", {}).get("vmtk")
            or expected_member_hash != _sha256(result_path)
        ):
            raise ProductStateError("state_invalid:imported_geometry")
        derived_path = derived_geometry_result_path(self.root, case_uid, imported)
        if derived_path.is_file():
            derived = _json(derived_path)
            if (
                derived.get("schema_version") != 1
                or derived.get("case_uid") != case_uid
                or derived.get("source_sha256")
                != report["source_fingerprint"]["sha256"]
                or derived.get("imported_version") != imported.name
                or derived.get("original_geometry_immutable") is not True
                or derived.get("vmtk_rerun") is not False
                or derived.get("model_inference_run") is not False
                or set(derived.get("sides", {})) != {"left", "right"}
            ):
                raise ProductStateError("state_invalid:derived_geometry_completion")
            for side in ("left", "right"):
                side_payload = derived["sides"][side]
                relative_profile = Path(str(side_payload.get("cross_sections_relative_path", "")))
                profile_path = (self.root / relative_profile).resolve()
                derived_root = derived_path.parent.resolve()
                if derived_root not in profile_path.parents:
                    raise ProductStateError("state_invalid:derived_profile_path")
                try:
                    side_payload["final_nascet"] = interpret_persisted_sections(
                        profile_path=profile_path,
                        expected_sha256=str(side_payload.get("cross_sections_sha256", "")),
                        centerline_validation=dict(side_payload.get("centerline_validation", {})),
                        sections_qc=dict(side_payload.get("cross_sections_qc", {})),
                    )
                except ResearchNascetError as exc:
                    raise ProductStateError(f"state_invalid:research_nascet:{side}") from exc
            result = {**result, "_derived_completion": derived}
        return {**result, "_active_evidence_version": imported.name}

    def _load_verified_plaque(
        self,
        case_uid: str,
        report: dict[str, Any],
        geometry_result: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if geometry_result is None:
            return None
        try:
            imported = resolve_active_geometry_version(self.root, case_uid)
        except GeometryVersionError as exc:
            raise ProductStateError(f"state_invalid:{exc}") from exc
        path = (
            self.root
            / "artifacts_private/derived_plaque"
            / case_uid
            / imported.name
            / "plaque_quantification.json"
        )
        if not path.is_file():
            return None
        payload = _json(path)
        if (
            payload.get("schema_version") != 1
            or payload.get("classification")
            != "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE"
            or payload.get("case_uid") != case_uid
            or payload.get("evidence_version") != imported.name
            or payload.get("source_sha256")
            != report["source_fingerprint"]["sha256"]
            or payload.get("original_geometry_immutable") is not True
            or payload.get("model_inference_run") is not False
            or set(payload.get("sides", {})) != {"left", "right"}
        ):
            raise ProductStateError("state_invalid:plaque_quantification")
        manifest = _json(
            self.root
            / "artifacts_private/imported_second_model"
            / case_uid
            / "private/provenance_manifest.json"
        )
        mask_hashes = {
            item.get("provenance", {}).get("side"): item.get("provenance", {}).get(
                "mask_sha256"
            )
            for item in manifest.get("masks", [])
            if item.get("structure") == "plaque" and item.get("status") == "PRODUCED"
        }
        derived_sides = geometry_result.get("_derived_completion", {}).get("sides", {})
        for side, evidence in payload["sides"].items():
            if evidence.get("status") == "NOT_COMPUTABLE":
                continue
            if (
                evidence.get("input_mask_sha256") != mask_hashes.get(side)
                or evidence.get("input_sections_sha256")
                != derived_sides.get(side, {}).get("cross_sections_sha256")
                or not math.isfinite(float(evidence.get("volume_mm3", math.nan)))
                or float(evidence["volume_mm3"]) < 0
                or evidence.get("composition_claimed") is not False
            ):
                raise ProductStateError("state_invalid:plaque_quantification_provenance")
        return payload

    def _build_case(
        self,
        report: dict[str, Any],
        second_model: dict[str, Any] | None,
        geometry_result: dict[str, Any] | None,
        plaque_result: dict[str, Any] | None,
    ) -> CaseDetail:
        junctions = {item["side"]: item for item in report["junctions"]}
        gates = {item["side"]: item for item in report["geometry_gates"]}
        qc = {item["structure"]: item for item in report["recalculated_qc"]}
        derived = report["derived_geometry"]
        source = report["source_fingerprint"]
        runtime = report["runtime"]
        sides: list[SideState] = []
        for side in ("left", "right"):
            cca_name = f"common_carotid_artery_{side}"
            ica_name = f"internal_carotid_artery_{side}"
            side_geometry = derived[side]
            second_side = (
                second_model.get("sides", {}).get(side)
                if second_model
                else None
            )
            second_qc = second_side.get("qc", {}) if second_side else {}
            second_gate = (
                second_side.get("geometry_gate", {}) if second_side else {}
            )
            geometry_side = (
                geometry_result.get("sides", {}).get(side)
                if geometry_result
                else None
            )
            derived_side = (
                geometry_result.get("_derived_completion", {})
                .get("sides", {})
                .get(side)
                if geometry_result
                else None
            )
            evidence = (
                _geometry_evidence(
                    side,
                    geometry_side,
                    geometry_result["method"],
                    derived_side,
                )
                if geometry_side
                else None
            )
            plaque_payload = (
                plaque_result.get("sides", {}).get(side) if plaque_result else None
            )
            plaque_evidence = None
            if plaque_payload and plaque_payload.get("status") != "NOT_COMPUTABLE":
                plaque_evidence = PlaqueEvidence(
                    status=plaque_payload["status"],
                    volume_mm3=float(plaque_payload["volume_mm3"]),
                    voxel_count=int(plaque_payload["voxel_count"]),
                    voxel_volume_mm3=float(plaque_payload["voxel_volume_mm3"]),
                    longitudinal_extent_mm=(
                        float(plaque_payload["longitudinal_extent_mm"])
                        if plaque_payload.get("longitudinal_extent_mm") is not None
                        else None
                    ),
                    plaque_adjacent_section_count=int(
                        plaque_payload["plaque_adjacent_section_count"]
                    ),
                    centerline_branches_in_relation=[
                        str(value)
                        for value in plaque_payload["centerline_branches_in_relation"]
                    ],
                    relation_to_bifurcation=str(
                        plaque_payload["relation_to_bifurcation"]
                    ),
                    attenuation_characterization_status=str(
                        plaque_payload["attenuation_characterization_status"]
                    ),
                    composition_claimed=False,
                    method=str(plaque_payload["method"]),
                    qc=[str(value) for value in plaque_payload["qc"]],
                    limitations=[
                        str(value) for value in plaque_payload["limitations"]
                    ],
                )
                if evidence is not None:
                    evidence.plaque_status = "DERIVED_MASK_QUANTIFIED"
            sides.append(
                SideState(
                    side=side,
                    cca=SegmentationStructure(
                        structure=cca_name,
                        technical_qc=qc[cca_name]["technical_qc"],
                        provenance=qc[cca_name]["provenance_status"],
                        connected_components=qc[cca_name]["connected_components"],
                    ),
                    ica=SegmentationStructure(
                        structure=ica_name,
                        technical_qc=qc[ica_name]["technical_qc"],
                        provenance=qc[ica_name]["provenance_status"],
                        connected_components=qc[ica_name]["connected_components"],
                    ),
                    pairing=junctions[side]["connection_status"],
                    physical_gap_mm=junctions[side]["min_gap_mm"],
                    second_model=(
                        str(second_qc["status"])
                        if second_side
                        else str(gates[side]["status"])
                    ),
                    second_model_warnings=(
                        [str(value) for value in second_qc.get("warnings", [])]
                        if second_side
                        else []
                    ),
                    geometry=(
                        evidence.geometry_status
                        if evidence
                        else (
                            str(second_gate["status"])
                            if second_side
                            else "NOT_COMPUTED_GEOMETRY_GATE_CLOSED"
                        )
                    ),
                    centerline=(
                        evidence.centerline_status
                        if evidence
                        else (
                            "NOT_EXECUTED_AWAITING_VMTK"
                            if second_side
                            else side_geometry["centerline_status"]
                        )
                    ),
                    nascet_status=(
                        evidence.nascet.status
                        if evidence
                        else (
                            str(second_side["nascet"])
                            if second_side
                            else side_geometry["nascet"]["status"]
                        )
                    ),
                    nascet_candidate_pct=(
                        evidence.nascet.value_pct if evidence else None
                    ),
                    ecst_status=(
                        evidence.ecst.status
                        if evidence
                        else (
                            str(second_side["ecst"])
                            if second_side
                            else side_geometry["ecst_status"]
                        )
                    ),
                    plaque_evidence=plaque_evidence,
                    geometry_evidence=evidence,
                )
            )
        provenance = ProvenanceSummary(
            totalsegmentator_version=str(runtime["totalsegmentator"]),
            resolution="native",
            device=str((runtime.get("gpu_names") or ["CUDA_GPU"])[0]),
            cuda_truth_verified=bool(report["cuda_truth_verified"]),
        )
        available_evidence = ["SOURCE_CTA", "TOTALSEGMENTATOR"]
        missing_evidence: list[str] = []
        if second_model:
            available_evidence.append("CAROTID_SPECIFIC_SEGMENTATION")
        else:
            missing_evidence.append("CAROTID_SPECIFIC_SEGMENTATION")
        if geometry_result:
            available_evidence.extend(
                ["MEASUREMENT_SURFACE", "CENTERLINE", "CROSS_SECTIONS"]
            )
        else:
            missing_evidence.extend(
                ["MEASUREMENT_SURFACE", "CENTERLINE", "CROSS_SECTIONS"]
            )
        for measurement, present in (
            (
                "NASCET",
                any(
                    side.geometry_evidence is not None
                    and side.geometry_evidence.nascet.value_pct is not None
                    for side in sides
                ),
            ),
            (
                "ECST",
                any(
                    side.geometry_evidence is not None
                    and side.geometry_evidence.ecst.value_pct is not None
                    for side in sides
                ),
            ),
        ):
            (available_evidence if present else missing_evidence).append(measurement)
        return CaseDetail(
            case_uid=report["case_uid"],
            evidence_version=(
                str(geometry_result["_active_evidence_version"])
                if geometry_result
                else None
            ),
            active_version=True,
            source=SourceSummary(
                dimensions=tuple(source["dimensions"]),
                spacing_mm=tuple(source["spacing_mm"]),
            ),
            workflow_state=(
                "PARTIAL_RESULT"
                if geometry_result
                else (
                    "EXTERNAL_ANALYSIS_REQUIRED"
                    if second_model
                    else "GPU_REQUIRED"
                )
            ),
            left_gap_mm=float(junctions["left"]["min_gap_mm"]),
            right_gap_mm=float(junctions["right"]["min_gap_mm"]),
            available_evidence=available_evidence,
            missing_evidence=missing_evidence,
            sides=sides,
            provenance=provenance,
            limitations=[
                str(value)
                for value in report["limitations"]
                if not geometry_result
                or "No surface, centerline, cross-section profile" not in str(value)
            ]
            + (
                [
                    f"{side}:{warning}"
                    for side, payload in second_model["sides"].items()
                    for warning in payload["qc"].get("warnings", [])
                ]
                if second_model
                else []
            )
            + (
                [
                    f"{side}:{limitation}"
                    for side_state in sides
                    if side_state.geometry_evidence is not None
                    for side in [side_state.side]
                    for limitation in side_state.geometry_evidence.limitations
                ]
                if geometry_result
                else []
            ),
        )

    def list_cases(self) -> list[CaseSummary]:
        return [
            CaseSummary(
                **case.model_dump(exclude={"sides", "provenance", "limitations"})
            )
            for case in self._cases.values()
        ]

    def get_case(self, case_uid: str) -> CaseDetail | None:
        return self._cases.get(case_uid)

    def clinical(self, case_uid: str) -> ClinicalReadiness | None:
        if case_uid not in self._cases:
            return None
        duplicate = self._clinical["duplicate_detection"]
        encoding = self._clinical.get("patch_eversion", {}).get("encoding", {})
        return ClinicalReadiness(
            case_uid=case_uid,
            real_rows=int(self._clinical["real_data_rows"]),
            rows_with_codes=int(self._clinical["rows_with_codes"]),
            invalid_duration_formulas=int(self._clinical["duration_kop_error_cells"]),
            repeated_patient_groups=int(
                duplicate["patient_number_candidate_duplicate_groups"]
            ),
            patch_eversion_encoding={str(k): str(v) for k, v in encoding.items()},
            target_readiness="DEFERRED_MEDICAL_DEFINITION_REQUIRED",
            model_status="NOT_TRAINED_TARGET_NOT_ESTABLISHED",
            cohort_limitation=(
                "The available cohort does not establish an operate-versus-not-operate "
                "supervised target; no decision classifier was trained."
            ),
        )
