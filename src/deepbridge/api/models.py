from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    service: Literal["deepbridge-local-api"] = "deepbridge-local-api"
    storage: Literal["local-sqlite"] = "local-sqlite"
    case_count: int


class SourceSummary(StrictModel):
    dimensions: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    integrity: Literal["VERIFIED"] = "VERIFIED"


class SegmentationStructure(StrictModel):
    structure: str
    technical_qc: Literal["PASS", "WARN", "FAIL"]
    provenance: Literal["VERIFIED", "UNVERIFIED"]
    connected_components: int


class SurfaceMeshQC(StrictModel):
    passed: bool
    points: int
    triangles: int
    connected_regions: int
    boundary_edges: int
    non_manifold_edges: int
    degenerate_cells_present: int
    degenerate_cells_removed: int
    open_profile_status: str
    bounds_ras_mm: tuple[float, float, float, float, float, float]
    measurement_surface_smoothed: bool
    scale_changed: bool
    artificial_bridge_applied: bool
    self_intersection_check: str


class NascetEvidence(StrictModel):
    status: str
    value_pct: float | None = None
    lower_bound_pct: float | None = None
    upper_bound_pct: float | None = None
    category: Literal["<50", "50-69", "70-99", "NEAR_OCCLUSION_OR_OCCLUSION"] | None = None
    category_status: str | None = None
    threshold_50_status: Literal["SUPPORTED", "EXCLUDED", "INDETERMINATE"] | None = None
    threshold_70_status: Literal["SUPPORTED", "EXCLUDED", "INDETERMINATE"] | None = None
    d_min_mm: float | None = None
    d_min_lower_mm: float | None = None
    d_min_upper_mm: float | None = None
    d_reference_mm: float | None = None
    d_reference_lower_mm: float | None = None
    d_reference_upper_mm: float | None = None
    dmin_world_ras_mm: tuple[float, float, float] | None = None
    reference_segment_world_ras_mm: dict[str, tuple[float, float, float]] | None = None
    profile_support: dict[str, float | bool] = Field(default_factory=dict)
    uncertainty_method: str | None = None
    research_only: Literal[True] = True
    clinically_validated: Literal[False] = False
    qc: list[str]
    method: str
    reason: str | None = None
    limitations: list[str]


class EcstEvidence(StrictModel):
    status: str
    value_pct: float | None = None
    method: str
    reason: str
    conversion_from_nascet_used: Literal[False] = False


class PlaqueEvidence(StrictModel):
    status: Literal["DERIVED_MASK_QUANTIFIED", "NO_PLAQUE_VOXELS", "NOT_COMPUTABLE"]
    volume_mm3: float | None = None
    voxel_count: int | None = None
    voxel_volume_mm3: float | None = None
    longitudinal_extent_mm: float | None = None
    plaque_adjacent_section_count: int | None = None
    centerline_branches_in_relation: list[str] = Field(default_factory=list)
    relation_to_bifurcation: str | None = None
    attenuation_characterization_status: str
    composition_claimed: Literal[False] = False
    method: str
    qc: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class GeometrySideEvidence(StrictModel):
    side: Literal["left", "right"]
    geometry_status: str
    surface_status: str
    mesh_qc: SurfaceMeshQC
    centerline_status: str
    centerline_attempt_used: int | None
    centerline_length_mm: float | None
    diameter_profile_status: str = "NOT_AVAILABLE"
    sections_status: str
    number_of_valid_sections: int | None
    sections_qc: dict[str, Any] = Field(default_factory=dict)
    stenosis_detection_status: str = "UNDETERMINED"
    failure_classification: Literal[
        "SURFACE_TOPOLOGY_FAILURE",
        "VMTK_DELAUNAY_VORONOI_FAILURE",
        "SEED_OR_BRANCH_FAILURE",
        "CENTERLINE_VALIDATION_FAILURE",
        "SECTIONS_FAILURE",
        "OTHER_NATIVE_FAILURE",
        "NONE",
    ]
    nascet: NascetEvidence
    ecst: EcstEvidence
    plaque_status: str
    evidence_quality: str
    limitations: list[str]


class SideState(StrictModel):
    side: Literal["left", "right"]
    cca: SegmentationStructure | None = None
    ica: SegmentationStructure | None = None
    pairing: Literal["DISCONNECTED", "CONNECTED", "INVALID", "NOT_AVAILABLE"]
    physical_gap_mm: float | None
    second_model: str
    second_model_warnings: list[str]
    geometry: str
    centerline: str
    nascet_status: str
    nascet_candidate_pct: float | None
    ecst_status: str
    plaque_evidence: PlaqueEvidence | None = None
    geometry_evidence: GeometrySideEvidence | None = None


class CaseSummary(StrictModel):
    case_uid: str
    evidence_version: str | None = None
    active_version: bool = True
    source: SourceSummary
    workflow_state: Literal[
        "READY",
        "MISSING_DATA",
        "GPU_REQUIRED",
        "EXTERNAL_ANALYSIS_REQUIRED",
        "RESULT_IMPORT_REQUIRED",
        "ANALYZING",
        "PARTIAL_RESULT",
        "COMPLETE",
        "FAILED_WITH_EVIDENCE",
    ]
    left_gap_mm: float | None
    right_gap_mm: float | None
    available_evidence: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


class ProvenanceSummary(StrictModel):
    totalsegmentator_version: str | None
    resolution: Literal["native"]
    device: str | None
    cuda_truth_verified: bool
    historical_artifacts_immutable: bool = True


class CaseDetail(CaseSummary):
    sides: list[SideState]
    provenance: ProvenanceSummary
    limitations: list[str]


class ClinicalReadiness(StrictModel):
    case_uid: str
    real_rows: int
    rows_with_codes: int
    invalid_duration_formulas: int
    repeated_patient_groups: int
    split_policy: Literal["PATIENT_GROUPED"] = "PATIENT_GROUPED"
    patch_eversion_encoding: dict[str, str]
    target_readiness: Literal["DEFERRED_MEDICAL_DEFINITION_REQUIRED"]
    model_status: Literal["NOT_TRAINED_TARGET_NOT_ESTABLISHED"]
    cohort_limitation: str


AnalysisMode = Literal[
    "REVIEW_EXISTING_STATE",
    "IMPORT_VERIFIED_EXTERNAL_RESULT",
    "IMPORT_VERIFIED_GEOMETRY_RESULT",
    "LOCAL_ANALYSIS",
]

AnalysisStatus = Literal[
    "READY_FOR_REVIEW",
    "IMPORTED_VERIFIED",
    "GPU_REQUIRED",
]


class AnalysisRequest(StrictModel):
    mode: AnalysisMode = "REVIEW_EXISTING_STATE"


class AnalysisRecord(StrictModel):
    analysis_id: str
    case_uid: str
    mode: AnalysisMode
    status: AnalysisStatus


class AnalysisEvent(StrictModel):
    sequence: int
    event: str
    state: str
    message: str


class AnalysisResult(StrictModel):
    analysis_id: str
    case_uid: str
    evidence_version: str | None = None
    segmentation: str
    segmentation_qc: str
    pairing: dict[str, str]
    second_model: dict[str, str]
    geometry: dict[str, str]
    stenosis: dict[str, Any]
    clinical: str
    decision_support: str
    limitations: list[str]
    provenance: ProvenanceSummary


class ArtifactDescriptor(StrictModel):
    artifact_id: str
    classification: Literal[
        "SANITIZED_LOCAL_REPORT", "PRIVATE_DERIVED_MEDICAL_DATA"
    ]
    availability: Literal["AVAILABLE_LOCAL", "NOT_PRODUCED"]
    served_by_api: bool = False
    content_url: str | None = None
    reason: str


class ArtifactList(StrictModel):
    analysis_id: str
    artifacts: list[ArtifactDescriptor]


class MedicalArtifactDescriptor(StrictModel):
    artifact_id: str
    kind: Literal["SOURCE_CTA", "SEGMENTATION", "GEOMETRY"]
    structure: str | None = None
    content_url: str
    sha256: str
    etag: str
    size_bytes: int
    media_type: Literal[
        "application/gzip",
        "application/octet-stream",
        "application/vnd.vtk",
    ] = "application/gzip"
    technical_qc: Literal["PASS", "WARN"]
    classification: Literal[
        "LOCAL_RAW_MEDICAL_DATA", "LOCAL_DERIVED_MEDICAL_DATA"
    ]
    visualization_contract: str | None = None
    segments: dict[int, str] = Field(default_factory=dict)
    visualization_bounds_ras_mm: tuple[float, float, float, float, float, float] | None = None


class CaseImagingManifest(StrictModel):
    case_uid: str
    source: MedicalArtifactDescriptor
    viewer_source: MedicalArtifactDescriptor
    segmentations: list[MedicalArtifactDescriptor]
    viewer_labelmap: MedicalArtifactDescriptor | None = None
    second_model_labelmap: MedicalArtifactDescriptor | None = None
    transport: Literal["LOCALHOST_RANGE_ETAG"] = "LOCALHOST_RANGE_ETAG"
    private_paths_exposed: Literal[False] = False


class GeometryArtifactDescriptor(StrictModel):
    artifact_id: str
    side: Literal["left", "right"]
    kind: Literal[
        "QC_PASSED_CLEANED_SURFACE", "VALIDATED_CENTERLINE"
    ] = "QC_PASSED_CLEANED_SURFACE"
    content_url: str
    sha256: str
    etag: str
    size_bytes: int
    coordinate_system: Literal["RAS_PHYSICAL_MM"] = "RAS_PHYSICAL_MM"
    validation_status: Literal["PASS"] = "PASS"
    visualization_only: bool = True


class GeometryProfileResponse(StrictModel):
    case_uid: str
    side: Literal["left", "right"]
    status: Literal["REAL_PHYSICAL_PROFILE_AVAILABLE"]
    coordinate_system: Literal["RAS_PHYSICAL_MM"] = "RAS_PHYSICAL_MM"
    points: list[dict[str, Any]]
    cross_sections_status: str
    cross_sections_qc: dict[str, Any]
    nascet: NascetEvidence
    private_paths_exposed: Literal[False] = False


class GeometryEvidenceManifest(StrictModel):
    case_uid: str
    status: Literal["AVAILABLE", "NOT_AVAILABLE"] = "AVAILABLE"
    reason: str | None = None
    sides: list[GeometrySideEvidence]
    surfaces: list[GeometryArtifactDescriptor]
    centerlines: list[GeometryArtifactDescriptor] = Field(default_factory=list)
    private_paths_exposed: Literal[False] = False
    classification: Literal["RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"] = (
        "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"
    )


class BilateralSideResult(StrictModel):
    side: Literal["left", "right"]
    narrowing_detected: bool | None
    stenosis_pct: float | None
    nascet: NascetEvidence
    ecst: EcstEvidence
    plaque_status: str
    plaque_volume_mm3: float | None = None
    interpretation: str
    evidence_quality: str


class BilateralSummary(StrictModel):
    both_sides_affected: bool | None
    significant_stenosis_supported: bool | None
    more_severe_side: Literal["left", "right"] | None
    max_valid_stenosis_pct: float | None
    interpretation: str
    limitations: list[str]


class BilateralCarotidResult(StrictModel):
    case_uid: str
    right: BilateralSideResult
    left: BilateralSideResult
    bilateral: BilateralSummary
    classification: Literal["RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"] = (
        "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED"
    )


class DecisionEvidence(StrictModel):
    source: str
    version: str
    statement: str
    url: str


class DecisionSupportResult(StrictModel):
    engine_version: str
    recommendation_status: Literal[
        "FAVORS_SPECIALIST_REVIEW_FOR_REVASCULARIZATION",
        "CONSIDER_REVASCULARIZATION",
        "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE",
        "INSUFFICIENT_EVIDENCE",
    ]
    recommendation_explanation: str
    supporting_evidence: list[DecisionEvidence]
    blocking_evidence: list[str]
    imaging_confidence: Literal["HIGH", "MODERATE", "LOW", "NONE"]
    clinical_model_confidence: Literal["HIGH", "MODERATE", "LOW", "NONE"]
    overall_evidence_quality: Literal["HIGH", "MODERATE", "LOW", "INSUFFICIENT"]
    complication_risk_pct: float | None = None
    success_without_complication_pct: float | None = None


class ClinicalTargetDefinition(StrictModel):
    target: str
    matched_column: str
    raw_name: str
    definition: str | None
    temporal_window: str | None
    timing_relative_to_procedure: Literal[
        "PRE_OPERATIVE",
        "INTRA_OPERATIVE",
        "POST_OPERATIVE",
        "MIXED",
        "UNRESOLVED",
    ]
    source: str
    evidence_source: str
    candidate_feature_or_target: str
    confidence: Literal["HIGH", "MODERATE", "LOW", "UNRESOLVED"]
    usable_for_training: bool
    blocking_reason: str


class ClinicalTargetDictionary(StrictModel):
    version: str
    semantic_review_status: Literal["UNRESOLVED_NO_MODEL_TRAINED"]
    targets: list[ClinicalTargetDefinition]


class ErrorResponse(StrictModel):
    detail: str = Field(min_length=1)
