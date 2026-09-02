import type {
  AnalysisRecord,
  AnalysisResult,
  ArtifactList,
  CaseImagingManifest,
  CaseDetail,
  CaseSummary,
  ClinicalReadiness,
  ClinicalTargetDictionary,
  DecisionSupportResult,
  GeometryEvidenceManifest,
  GeometryProfileResponse,
  BilateralCarotidResult,
} from "./types";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...init?.headers },
    ...init,
  });
  if (!response.ok) {
    throw new Error(`DeepBridge API ${response.status}: ${url}`);
  }
  return (await response.json()) as T;
}

export const api = {
  cases: () => request<CaseSummary[]>("/api/cases"),
  case: (caseUid: string) => request<CaseDetail>(`/api/cases/${caseUid}`),
  clinical: (caseUid: string) =>
    request<ClinicalReadiness>(`/api/cases/${caseUid}/clinical`),
  clinicalTargets: (caseUid: string) =>
    request<ClinicalTargetDictionary>(`/api/cases/${caseUid}/clinical-targets`),
  decisionSupport: (caseUid: string) =>
    request<DecisionSupportResult>(`/api/cases/${caseUid}/decision-support`),
  imaging: (caseUid: string) =>
    request<CaseImagingManifest>(`/api/cases/${caseUid}/imaging`),
  geometry: (caseUid: string) =>
    request<GeometryEvidenceManifest>(`/api/cases/${caseUid}/geometry`),
  geometryProfile: (caseUid: string, side: "left" | "right") =>
    request<GeometryProfileResponse>(
      `/api/cases/${caseUid}/geometry/${side}/profile`,
    ),
  carotidResult: (caseUid: string) =>
    request<BilateralCarotidResult>(`/api/cases/${caseUid}/carotid-result`),
  createAnalysis: (
    caseUid: string,
    mode: AnalysisRecord["mode"],
  ) =>
    request<AnalysisRecord>(`/api/cases/${caseUid}/analyses`, {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  createReview: (caseUid: string) =>
    api.createAnalysis(caseUid, "REVIEW_EXISTING_STATE"),
  analysisResult: (analysisId: string) =>
    request<AnalysisResult>(`/api/analyses/${analysisId}/result`),
  artifacts: (analysisId: string) =>
    request<ArtifactList>(`/api/analyses/${analysisId}/artifacts`),
};
