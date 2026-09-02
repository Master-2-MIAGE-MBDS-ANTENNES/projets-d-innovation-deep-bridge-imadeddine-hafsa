export type Side = "left" | "right";

export interface SourceSummary {
  dimensions: [number, number, number];
  spacing_mm: [number, number, number];
  integrity: "VERIFIED";
}

export interface SegmentationStructure {
  structure: string;
  technical_qc: "PASS" | "WARN" | "FAIL";
  provenance: "VERIFIED" | "UNVERIFIED";
  connected_components: number;
}

export interface SideState {
  side: Side;
  cca: SegmentationStructure | null;
  ica: SegmentationStructure | null;
  pairing: "DISCONNECTED" | "CONNECTED" | "INVALID" | "NOT_AVAILABLE";
  physical_gap_mm: number | null;
  second_model: string;
  second_model_warnings: string[];
  geometry: string;
  centerline: string;
  nascet_status: string;
  nascet_candidate_pct: number | null;
  ecst_status: string;
  plaque_evidence: PlaqueEvidence | null;
  geometry_evidence: GeometrySideEvidence | null;
}

export interface SurfaceMeshQC {
  passed: boolean;
  points: number;
  triangles: number;
  connected_regions: number;
  boundary_edges: number;
  non_manifold_edges: number;
  degenerate_cells_present: number;
  degenerate_cells_removed: number;
  open_profile_status: string;
  bounds_ras_mm: [number, number, number, number, number, number];
  measurement_surface_smoothed: boolean;
  scale_changed: boolean;
  artificial_bridge_applied: boolean;
  self_intersection_check: string;
}

export interface NascetEvidence {
  status: string;
  value_pct: number | null;
  lower_bound_pct: number | null;
  upper_bound_pct: number | null;
  category: "<50" | "50-69" | "70-99" | "NEAR_OCCLUSION_OR_OCCLUSION" | null;
  category_status: string | null;
  threshold_50_status: "SUPPORTED" | "EXCLUDED" | "INDETERMINATE" | null;
  threshold_70_status: "SUPPORTED" | "EXCLUDED" | "INDETERMINATE" | null;
  d_min_mm: number | null;
  d_min_lower_mm: number | null;
  d_min_upper_mm: number | null;
  d_reference_mm: number | null;
  d_reference_lower_mm: number | null;
  d_reference_upper_mm: number | null;
  dmin_world_ras_mm: [number, number, number] | null;
  reference_segment_world_ras_mm: Record<string, [number, number, number]> | null;
  profile_support: Record<string, number | boolean>;
  uncertainty_method: string | null;
  research_only: true;
  clinically_validated: false;
  qc: string[];
  method: string;
  reason: string | null;
  limitations: string[];
}

export interface EcstEvidence {
  status: string;
  value_pct: number | null;
  method: string;
  reason: string;
  conversion_from_nascet_used: false;
}

export interface PlaqueEvidence {
  status: "DERIVED_MASK_QUANTIFIED" | "NO_PLAQUE_VOXELS" | "NOT_COMPUTABLE";
  volume_mm3: number | null;
  voxel_count: number | null;
  voxel_volume_mm3: number | null;
  longitudinal_extent_mm: number | null;
  plaque_adjacent_section_count: number | null;
  centerline_branches_in_relation: string[];
  relation_to_bifurcation: string | null;
  attenuation_characterization_status: string;
  composition_claimed: false;
  method: string;
  qc: string[];
  limitations: string[];
}

export interface GeometrySideEvidence {
  side: Side;
  geometry_status: string;
  surface_status: string;
  mesh_qc: SurfaceMeshQC;
  centerline_status: string;
  centerline_attempt_used: number | null;
  centerline_length_mm: number | null;
  diameter_profile_status: string;
  sections_status: string;
  number_of_valid_sections: number | null;
  sections_qc: Record<string, unknown>;
  stenosis_detection_status: string;
  failure_classification: string;
  nascet: NascetEvidence;
  ecst: EcstEvidence;
  plaque_status: string;
  evidence_quality: string;
  limitations: string[];
}

export interface ProvenanceSummary {
  totalsegmentator_version: string | null;
  resolution: "native";
  device: string | null;
  cuda_truth_verified: boolean;
  historical_artifacts_immutable: boolean;
}

export interface CaseSummary {
  case_uid: string;
  evidence_version: string | null;
  active_version: boolean;
  source: SourceSummary;
  workflow_state: "READY" | "MISSING_DATA" | "GPU_REQUIRED" | "EXTERNAL_ANALYSIS_REQUIRED" | "RESULT_IMPORT_REQUIRED" | "ANALYZING" | "PARTIAL_RESULT" | "COMPLETE" | "FAILED_WITH_EVIDENCE";
  left_gap_mm: number | null;
  right_gap_mm: number | null;
  available_evidence: string[];
  missing_evidence: string[];
}

export interface CaseDetail extends CaseSummary {
  sides: SideState[];
  provenance: ProvenanceSummary;
  limitations: string[];
}

export interface ClinicalReadiness {
  case_uid: string;
  real_rows: number;
  rows_with_codes: number;
  invalid_duration_formulas: number;
  repeated_patient_groups: number;
  split_policy: "PATIENT_GROUPED";
  patch_eversion_encoding: Record<string, string>;
  target_readiness: "DEFERRED_MEDICAL_DEFINITION_REQUIRED";
  model_status: "NOT_TRAINED_TARGET_NOT_ESTABLISHED";
  cohort_limitation: string;
}

export interface AnalysisRecord {
  analysis_id: string;
  case_uid: string;
  mode: "REVIEW_EXISTING_STATE" | "IMPORT_VERIFIED_EXTERNAL_RESULT" | "IMPORT_VERIFIED_GEOMETRY_RESULT" | "LOCAL_ANALYSIS";
  status: "READY_FOR_REVIEW" | "IMPORTED_VERIFIED" | "GPU_REQUIRED";
}

export interface AnalysisEvent {
  sequence: number;
  event: string;
  state: string;
  message: string;
}

export interface AnalysisResult {
  analysis_id: string;
  case_uid: string;
  segmentation: string;
  segmentation_qc: string;
  pairing: Record<Side, string>;
  second_model: Record<Side, string>;
  geometry: Record<Side, string>;
  stenosis: {
    nascet: Record<Side, number | null>;
    ecst: Record<Side, number | null>;
    status: string;
  };
  clinical: string;
  decision_support: string;
  limitations: string[];
  provenance: ProvenanceSummary;
}

export interface ArtifactDescriptor {
  artifact_id: string;
  classification: "SANITIZED_LOCAL_REPORT" | "PRIVATE_DERIVED_MEDICAL_DATA";
  availability: "AVAILABLE_LOCAL" | "NOT_PRODUCED";
  served_by_api: boolean;
  content_url: string | null;
  reason: string;
}

export interface ArtifactList {
  analysis_id: string;
  artifacts: ArtifactDescriptor[];
}

export interface MedicalArtifactDescriptor {
  artifact_id: string;
  kind: "SOURCE_CTA" | "SEGMENTATION" | "GEOMETRY";
  structure: string | null;
  content_url: string;
  sha256: string;
  etag: string;
  size_bytes: number;
  media_type: "application/gzip" | "application/octet-stream" | "application/vnd.vtk";
  technical_qc: "PASS" | "WARN";
  classification: "LOCAL_RAW_MEDICAL_DATA" | "LOCAL_DERIVED_MEDICAL_DATA";
  visualization_contract: string | null;
  segments: Record<string, string>;
  visualization_bounds_ras_mm: [number, number, number, number, number, number] | null;
}

export interface CaseImagingManifest {
  case_uid: string;
  source: MedicalArtifactDescriptor;
  viewer_source: MedicalArtifactDescriptor;
  segmentations: MedicalArtifactDescriptor[];
  viewer_labelmap: MedicalArtifactDescriptor | null;
  second_model_labelmap: MedicalArtifactDescriptor | null;
  transport: "LOCALHOST_RANGE_ETAG";
  private_paths_exposed: false;
}

export interface ClinicalTargetDefinition {
  target: string;
  matched_column: string;
  raw_name: string;
  definition: string | null;
  temporal_window: string | null;
  timing_relative_to_procedure: "PRE_OPERATIVE" | "INTRA_OPERATIVE" | "POST_OPERATIVE" | "MIXED" | "UNRESOLVED";
  source: string;
  evidence_source: string;
  candidate_feature_or_target: string;
  confidence: "HIGH" | "MODERATE" | "LOW" | "UNRESOLVED";
  usable_for_training: boolean;
  blocking_reason: string;
}

export interface GeometryArtifactDescriptor {
  artifact_id: string;
  side: Side;
  kind: "QC_PASSED_CLEANED_SURFACE" | "VALIDATED_CENTERLINE";
  content_url: string;
  sha256: string;
  etag: string;
  size_bytes: number;
  coordinate_system: "RAS_PHYSICAL_MM";
  validation_status: "PASS";
  visualization_only: boolean;
}

export interface GeometryProfilePoint {
  index: number;
  arclength_mm: number;
  ras_x_mm: number;
  ras_y_mm: number;
  ras_z_mm: number;
  mis_radius_mm: number;
  mis_diameter_mm: number;
  edt_radius_mm: number;
  mis_edt_error_mm: number;
  branch_assignment: "CCA" | "BIFURCATION" | "ICA";
  plaque_adjacent: boolean;
  section_area_mm2: number | null;
  equivalent_diameter_mm: number | null;
  minimum_caliper_mm: number | null;
  maximum_caliper_mm: number | null;
  section_closed: boolean;
  centerline_component_selected: boolean;
  section_valid: boolean;
  area_uncertainty_upper_bound_mm2: number;
  diameter_uncertainty_upper_bound_mm: number;
}

export interface GeometryProfileResponse {
  case_uid: string;
  side: Side;
  status: "REAL_PHYSICAL_PROFILE_AVAILABLE";
  coordinate_system: "RAS_PHYSICAL_MM";
  points: GeometryProfilePoint[];
  cross_sections_status: string;
  cross_sections_qc: Record<string, unknown>;
  nascet: NascetEvidence;
  private_paths_exposed: false;
}

export interface GeometryEvidenceManifest {
  case_uid: string;
  status: "AVAILABLE" | "NOT_AVAILABLE";
  reason: string | null;
  sides: GeometrySideEvidence[];
  surfaces: GeometryArtifactDescriptor[];
  centerlines: GeometryArtifactDescriptor[];
  private_paths_exposed: false;
  classification: "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED";
}

export interface BilateralSideResult {
  side: Side;
  narrowing_detected: boolean | null;
  stenosis_pct: number | null;
  nascet: NascetEvidence;
  ecst: EcstEvidence;
  plaque_status: string;
  plaque_volume_mm3: number | null;
  interpretation: string;
  evidence_quality: string;
}

export interface BilateralCarotidResult {
  case_uid: string;
  right: BilateralSideResult;
  left: BilateralSideResult;
  bilateral: {
    both_sides_affected: boolean | null;
    significant_stenosis_supported: boolean | null;
    more_severe_side: Side | null;
    max_valid_stenosis_pct: number | null;
    interpretation: string;
    limitations: string[];
  };
  classification: "RESEARCH_ONLY_NOT_CLINICALLY_VALIDATED";
}

export interface ClinicalTargetDictionary {
  version: string;
  semantic_review_status: "UNRESOLVED_NO_MODEL_TRAINED";
  targets: ClinicalTargetDefinition[];
}

export interface DecisionSupportResult {
  engine_version: string;
  recommendation_status: "FAVORS_SPECIALIST_REVIEW_FOR_REVASCULARIZATION" | "CONSIDER_REVASCULARIZATION" | "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE" | "INSUFFICIENT_EVIDENCE";
  recommendation_explanation: string;
  supporting_evidence: Array<{ source: string; version: string; statement: string; url: string }>;
  blocking_evidence: string[];
  imaging_confidence: "HIGH" | "MODERATE" | "LOW" | "NONE";
  clinical_model_confidence: "HIGH" | "MODERATE" | "LOW" | "NONE";
  overall_evidence_quality: "HIGH" | "MODERATE" | "LOW" | "INSUFFICIENT";
  complication_risk_pct: number | null;
  success_without_complication_pct: number | null;
}
