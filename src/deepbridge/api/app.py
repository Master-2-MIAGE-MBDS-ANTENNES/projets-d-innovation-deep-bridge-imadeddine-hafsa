from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import re

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse

from ..config import PROJECT_ROOT
from .models import (
    AnalysisRecord,
    AnalysisRequest,
    AnalysisResult,
    ArtifactDescriptor,
    ArtifactList,
    BilateralCarotidResult,
    BilateralSideResult,
    BilateralSummary,
    CaseImagingManifest,
    CaseDetail,
    CaseSummary,
    ClinicalReadiness,
    ClinicalTargetDictionary,
    DecisionSupportResult,
    EcstEvidence,
    GeometryEvidenceManifest,
    GeometryProfileResponse,
    HealthResponse,
    NascetEvidence,
)
from .imaging import MedicalArtifactError, MedicalArtifactRegistry, ResolvedMedicalArtifact
from .imports import (
    ExternalResultImporter,
    ExternalResultImportError,
    GeometryResultImporter,
)
from .decision_support import clinical_target_dictionary, current_decision_support
from .state import ProductState
from .store import AnalysisNotFound, AnalysisStore, sse_encode


_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
_LOOPBACK_IPV4 = ".".join(("127", "0", "0", "1"))


def _medical_response(request: Request, artifact: ResolvedMedicalArtifact) -> Response:
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
        "Content-Disposition": f'inline; filename="{artifact.filename}"',
        "ETag": artifact.etag,
        "X-Content-Type-Options": "nosniff",
        "Cross-Origin-Resource-Policy": "same-origin",
    }
    if request.headers.get("if-none-match") == artifact.etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)

    start = 0
    end = artifact.size_bytes - 1
    response_status = status.HTTP_200_OK
    requested_range = request.headers.get("range")
    if requested_range:
        match = _RANGE.fullmatch(requested_range.strip())
        if match is None or "," in requested_range:
            raise HTTPException(
                status.HTTP_416_RANGE_NOT_SATISFIABLE,
                "unsupported_byte_range",
                headers={"Content-Range": f"bytes */{artifact.size_bytes}"},
            )
        raw_start, raw_end = match.groups()
        if not raw_start and not raw_end:
            raise HTTPException(
                status.HTTP_416_RANGE_NOT_SATISFIABLE,
                "empty_byte_range",
                headers={"Content-Range": f"bytes */{artifact.size_bytes}"},
            )
        if raw_start:
            start = int(raw_start)
            end = int(raw_end) if raw_end else end
        else:
            suffix = int(raw_end)
            if suffix <= 0:
                raise HTTPException(
                    status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    "invalid_suffix_range",
                    headers={"Content-Range": f"bytes */{artifact.size_bytes}"},
                )
            start = max(artifact.size_bytes - suffix, 0)
        if start >= artifact.size_bytes or start > end:
            raise HTTPException(
                status.HTTP_416_RANGE_NOT_SATISFIABLE,
                "byte_range_out_of_bounds",
                headers={"Content-Range": f"bytes */{artifact.size_bytes}"},
            )
        end = min(end, artifact.size_bytes - 1)
        response_status = status.HTTP_206_PARTIAL_CONTENT
        headers["Content-Range"] = f"bytes {start}-{end}/{artifact.size_bytes}"

    length = end - start + 1
    headers["Content-Length"] = str(length)
    if request.method == "HEAD":
        return Response(status_code=response_status, headers=headers, media_type=artifact.media_type)

    def stream() -> Iterator[bytes]:
        remaining = length
        with artifact.path.open("rb") as handle:
            handle.seek(start)
            while remaining:
                block = handle.read(min(1024 * 1024, remaining))
                if not block:
                    break
                remaining -= len(block)
                yield block

    return StreamingResponse(
        stream(),
        status_code=response_status,
        headers=headers,
        media_type=artifact.media_type,
    )


def create_app(
    *,
    project_root: Path = PROJECT_ROOT,
    database_path: Path | None = None,
) -> FastAPI:
    state_reader = ProductState(project_root)
    medical_registry = MedicalArtifactRegistry(project_root)
    external_importer = ExternalResultImporter(project_root)
    geometry_importer = GeometryResultImporter(project_root)
    store = AnalysisStore(
        database_path
        or project_root / "artifacts_private/product/deepbridge.sqlite3"
    )
    app = FastAPI(
        title="DeepBridge local research API",
        version="0.1.0",
        description="Local-only evidence API; not a clinical device.",
    )
    app.state.product_state = state_reader
    app.state.analysis_store = store
    app.state.medical_registry = medical_registry
    app.state.external_result_importer = external_importer
    app.state.geometry_result_importer = geometry_importer

    @app.middleware("http")
    async def localhost_only(request: Request, call_next):
        client_host = request.client.host if request.client else ""
        if client_host not in {_LOOPBACK_IPV4, "::1", "localhost", "testclient"}:
            return Response(status_code=status.HTTP_403_FORBIDDEN)
        return await call_next(request)

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(case_count=len(state_reader.list_cases()))

    @app.get("/api/cases", response_model=list[CaseSummary])
    def cases() -> list[CaseSummary]:
        return state_reader.list_cases()

    @app.get("/api/cases/{case_uid}", response_model=CaseDetail)
    def case(case_uid: str) -> CaseDetail:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        return found

    @app.get("/api/cases/{case_uid}/clinical", response_model=ClinicalReadiness)
    def clinical(case_uid: str) -> ClinicalReadiness:
        found = state_reader.clinical(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        return found

    @app.get(
        "/api/cases/{case_uid}/clinical-targets",
        response_model=ClinicalTargetDictionary,
    )
    def clinical_targets(case_uid: str) -> ClinicalTargetDictionary:
        if state_reader.get_case(case_uid) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        return clinical_target_dictionary()

    @app.get(
        "/api/cases/{case_uid}/decision-support",
        response_model=DecisionSupportResult,
    )
    def decision_support(case_uid: str) -> DecisionSupportResult:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        return current_decision_support(found)

    @app.get(
        "/api/cases/{case_uid}/geometry",
        response_model=GeometryEvidenceManifest,
    )
    def geometry(case_uid: str) -> GeometryEvidenceManifest:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        sides = [side.geometry_evidence for side in found.sides]
        if any(side is None for side in sides):
            return GeometryEvidenceManifest(
                case_uid=case_uid,
                status="NOT_AVAILABLE",
                reason="CASE_SPECIFIC_GEOMETRY_NOT_IMPORTED",
                sides=[],
                surfaces=[],
                centerlines=[],
            )
        surfaces = [
            _medical_or_404(
                lambda side=side: medical_registry.geometry_surface_descriptor(
                    case_uid, side
                )
            )
            for side in ("left", "right")
        ]
        centerlines = [
            _medical_or_404(
                lambda side=side: medical_registry.geometry_centerline_descriptor(
                    case_uid, side
                )
            )
            for side in ("left", "right")
            if next(
                item for item in sides if item is not None and item.side == side
            ).centerline_status
            == "CENTERLINE_VALIDATED"
        ]
        return GeometryEvidenceManifest(
            case_uid=case_uid,
            sides=[side for side in sides if side is not None],
            surfaces=surfaces,
            centerlines=centerlines,
        )

    @app.api_route(
        "/api/cases/{case_uid}/geometry/{side}/surface",
        methods=["GET", "HEAD"],
    )
    def geometry_surface(case_uid: str, side: str, request: Request) -> Response:
        artifact = _medical_or_404(
            lambda: medical_registry.geometry_surface(case_uid, side)
        )
        return _medical_response(request, artifact)

    @app.api_route(
        "/api/cases/{case_uid}/geometry/{side}/centerline",
        methods=["GET", "HEAD"],
    )
    def geometry_centerline(case_uid: str, side: str, request: Request) -> Response:
        artifact = _medical_or_404(
            lambda: medical_registry.geometry_centerline(case_uid, side)
        )
        return _medical_response(request, artifact)

    @app.get(
        "/api/cases/{case_uid}/geometry/{side}/profile",
        response_model=GeometryProfileResponse,
    )
    def geometry_profile(case_uid: str, side: str) -> GeometryProfileResponse:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        evidence = next(
            (item.geometry_evidence for item in found.sides if item.side == side),
            None,
        )
        if evidence is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "geometry_not_imported")
        profile = _medical_or_404(
            lambda: medical_registry.geometry_profile(case_uid, side)
        )
        return GeometryProfileResponse(
            case_uid=case_uid,
            side=side,
            status=profile["status"],
            points=profile["points"],
            cross_sections_status=profile["cross_sections_status"],
            cross_sections_qc=profile["cross_sections_qc"],
            nascet=evidence.nascet,
        )

    @app.get(
        "/api/cases/{case_uid}/carotid-result",
        response_model=BilateralCarotidResult,
    )
    def carotid_result(case_uid: str) -> BilateralCarotidResult:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        evidence = {
            side.side: side.geometry_evidence for side in found.sides
        }
        if any(value is None for value in evidence.values()):
            def unavailable_side(side: str) -> BilateralSideResult:
                return BilateralSideResult(
                    side=side,
                    narrowing_detected=None,
                    stenosis_pct=None,
                    nascet=NascetEvidence(
                        status="NOT_COMPUTABLE",
                        qc=[],
                        method="NASCET_NOT_RUN",
                        reason="CASE_SPECIFIC_GEOMETRY_NOT_AVAILABLE",
                        limitations=[
                            "No case-specific segmentation, centerline, or cross-sections are available."
                        ],
                    ),
                    ecst=EcstEvidence(
                        status="NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE",
                        method="ECST_NOT_RUN",
                        reason="CASE_SPECIFIC_GEOMETRY_NOT_AVAILABLE",
                    ),
                    plaque_status="NOT_AVAILABLE",
                    plaque_volume_mm3=None,
                    interpretation=(
                        "Mesure carotidienne indisponible : aucune géométrie propre à ce cas n'est disponible."
                    ),
                    evidence_quality="CTA_ONLY",
                )

            return BilateralCarotidResult(
                case_uid=case_uid,
                right=unavailable_side("right"),
                left=unavailable_side("left"),
                bilateral=BilateralSummary(
                    both_sides_affected=None,
                    significant_stenosis_supported=None,
                    more_severe_side=None,
                    max_valid_stenosis_pct=None,
                    interpretation="Les preuves propres à ce cas ne permettent pas d'interprétation bilatérale.",
                    limitations=[
                        "No bilateral average is computed.",
                        "Case-specific geometry is unavailable; no result from another case is reused.",
                    ],
                ),
            )

        def side_result(side: str) -> BilateralSideResult:
            item = evidence[side]
            assert item is not None
            value = item.nascet.value_pct
            state = item.stenosis_detection_status
            side_state = next(value for value in found.sides if value.side == side)
            if state == "NO_SIGNIFICANT_STENOSIS_SUPPORTED":
                interpretation = (
                    "Aucune sténose significative n'est soutenue par les mesures disponibles; "
                    "cela ne prouve pas une absence totale de réduction luminale."
                )
            elif state == "SIGNIFICANT_STENOSIS_SUPPORTED":
                interpretation = (
                    "Une sténose significative est soutenue par la mesure de recherche et sa borne physique."
                )
            elif state == "CATEGORY_INDETERMINATE":
                interpretation = (
                    "Une réduction luminale candidate est mesurée, mais l'incertitude physique ne permet "
                    "pas de confirmer sa catégorie de sévérité."
                )
            else:
                interpretation = "Les preuves géométriques ne permettent pas une mesure NASCET défendable."
            return BilateralSideResult(
                side=side,
                narrowing_detected=(
                    True
                    if state in {"SIGNIFICANT_STENOSIS_SUPPORTED", "CATEGORY_INDETERMINATE", "LOW_GRADE_REDUCTION_SUPPORTED"}
                    else False
                    if state in {"NO_SIGNIFICANT_STENOSIS_SUPPORTED", "NO_DEFENSIBLE_STENOSIS_DETECTED"}
                    else None
                ),
                stenosis_pct=value,
                nascet=item.nascet,
                ecst=item.ecst,
                plaque_status=item.plaque_status,
                plaque_volume_mm3=(
                    side_state.plaque_evidence.volume_mm3
                    if side_state.plaque_evidence is not None
                    else None
                ),
                interpretation=interpretation,
                evidence_quality=item.evidence_quality,
            )

        left = side_result("left")
        right = side_result("right")
        valid = {
            side: result.stenosis_pct
            for side, result in (("left", left), ("right", right))
            if result.stenosis_pct is not None
        }
        more_severe = max(valid, key=valid.get) if valid else None
        threshold_50 = [left.nascet.threshold_50_status, right.nascet.threshold_50_status]
        significant_supported = (
            True
            if "SUPPORTED" in threshold_50
            else False
            if all(value == "EXCLUDED" for value in threshold_50)
            else None
        )
        indeterminate_sides = [
            side
            for side, result in (("gauche", left), ("droit", right))
            if result.nascet.threshold_50_status == "INDETERMINATE"
        ]
        if significant_supported is True:
            bilateral_interpretation = (
                "Au moins un côté soutient une sténose d'au moins 50 % dans les limites de cette mesure de recherche."
            )
        elif significant_supported is False:
            bilateral_interpretation = (
                "Les intervalles de recherche excluent une sténose d'au moins 50 % des deux côtés."
            )
        else:
            bilateral_interpretation = (
                "Aucune sténose d'au moins 50 % n'est soutenue, mais la classification "
                f"reste indéterminée du côté {', '.join(indeterminate_sides)} à cause de "
                "l'incertitude physique."
            )
        return BilateralCarotidResult(
            case_uid=case_uid,
            right=right,
            left=left,
            bilateral=BilateralSummary(
                both_sides_affected=(
                    bool(left.narrowing_detected and right.narrowing_detected)
                    if left.narrowing_detected is not None
                    and right.narrowing_detected is not None
                    else None
                ),
                significant_stenosis_supported=significant_supported,
                more_severe_side=more_severe,
                max_valid_stenosis_pct=max(valid.values()) if valid else None,
                interpretation=bilateral_interpretation,
                limitations=[
                    "No bilateral average is computed.",
                    *[
                        f"{side.side}:{limitation}"
                        for side in found.sides
                        for limitation in (
                            side.geometry_evidence.limitations
                            if side.geometry_evidence
                            else []
                        )
                    ],
                ],
            ),
        )

    def _medical_or_404(resolve):
        try:
            return resolve()
        except MedicalArtifactError as exc:
            reason = str(exc)
            code = (
                status.HTTP_404_NOT_FOUND
                if reason in {"case_not_found", "structure_not_whitelisted", "segmentation_not_in_manifest"}
                else status.HTTP_409_CONFLICT
            )
            raise HTTPException(code, reason) from exc

    @app.get(
        "/api/cases/{case_uid}/imaging",
        response_model=CaseImagingManifest,
    )
    def imaging_manifest(case_uid: str) -> CaseImagingManifest:
        return _medical_or_404(lambda: medical_registry.manifest(case_uid))

    @app.api_route(
        "/api/cases/{case_uid}/imaging/source",
        methods=["GET", "HEAD"],
    )
    def imaging_source(case_uid: str, request: Request) -> Response:
        artifact = _medical_or_404(lambda: medical_registry.source(case_uid))
        return _medical_response(request, artifact)

    @app.api_route(
        "/api/cases/{case_uid}/imaging/viewer-source",
        methods=["GET", "HEAD"],
    )
    def imaging_viewer_source(case_uid: str, request: Request) -> Response:
        artifact = _medical_or_404(lambda: medical_registry.viewer_source(case_uid))
        return _medical_response(request, artifact)

    @app.api_route(
        "/api/cases/{case_uid}/segmentations/{structure}",
        methods=["GET", "HEAD"],
    )
    def segmentation(case_uid: str, structure: str, request: Request) -> Response:
        artifact = _medical_or_404(
            lambda: (
                medical_registry.viewer_labelmap(case_uid)
                if structure == "carotid_visualization_labelmap"
                else (
                    medical_registry.second_model_viewer_labelmap(case_uid)
                    if structure == "carotid_specific_visualization_labelmap"
                    else (
                        medical_registry.second_model_segmentation(
                            case_uid, structure
                        )
                        if structure.startswith("carotid_")
                        else medical_registry.segmentation(case_uid, structure)
                    )
                )
            )
        )
        return _medical_response(request, artifact)

    @app.post(
        "/api/cases/{case_uid}/analyses",
        response_model=AnalysisRecord,
        status_code=status.HTTP_201_CREATED,
    )
    def create_analysis(
        case_uid: str, request: AnalysisRequest
    ) -> AnalysisRecord:
        found = state_reader.get_case(case_uid)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case_not_found")
        if request.mode == "REVIEW_EXISTING_STATE":
            return store.create_review(found)
        if request.mode == "LOCAL_ANALYSIS":
            _medical_or_404(lambda: medical_registry.source(case_uid))
            return store.create_gpu_required(found)
        if request.mode == "IMPORT_VERIFIED_GEOMETRY_RESULT":
            try:
                verified_geometry = geometry_importer.discover_and_verify(
                    case_uid=case_uid,
                    source_sha256=medical_registry.source(case_uid).sha256,
                )
                geometry_importer.import_verified(verified_geometry)
            except (ExternalResultImportError, MedicalArtifactError) as exc:
                if (
                    str(exc)
                    == "verified_geometry_result_already_imported_no_overwrite"
                ):
                    return store.create_geometry_imported(found)
                raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
            return store.create_geometry_imported(found)
        try:
            verified = external_importer.discover_and_verify(
                case_uid=case_uid,
                source_sha256=medical_registry.source(case_uid).sha256,
            )
            external_importer.import_verified(verified)
        except (ExternalResultImportError, MedicalArtifactError) as exc:
            if str(exc) == "verified_result_already_imported_no_overwrite":
                return store.create_imported(found)
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        return store.create_imported(found)

    def _analysis_or_404(analysis_id: str) -> AnalysisRecord:
        try:
            return store.get(analysis_id)
        except AnalysisNotFound as exc:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, "analysis_not_found"
            ) from exc

    @app.get("/api/analyses/{analysis_id}", response_model=AnalysisRecord)
    def analysis(analysis_id: str) -> AnalysisRecord:
        return _analysis_or_404(analysis_id)

    @app.get("/api/analyses/{analysis_id}/events")
    def events(analysis_id: str) -> StreamingResponse:
        _analysis_or_404(analysis_id)

        def stream() -> Iterator[str]:
            for event in store.events(analysis_id):
                yield sse_encode(event)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/analyses/{analysis_id}/result", response_model=AnalysisResult)
    def result(analysis_id: str) -> AnalysisResult:
        try:
            return store.result(analysis_id)
        except AnalysisNotFound as exc:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, "analysis_not_found"
            ) from exc

    @app.get("/api/analyses/{analysis_id}/artifacts", response_model=ArtifactList)
    def artifacts(analysis_id: str) -> ArtifactList:
        _analysis_or_404(analysis_id)
        return ArtifactList(
            analysis_id=analysis_id,
            artifacts=[
                ArtifactDescriptor(
                    artifact_id="post_cuda_geometry_review",
                    classification="SANITIZED_LOCAL_REPORT",
                    availability="AVAILABLE_LOCAL",
                    reason="Metadata is reviewable locally; file paths are not exposed.",
                ),
                ArtifactDescriptor(
                    artifact_id="carotid_second_model_private_bundle",
                    classification="PRIVATE_DERIVED_MEDICAL_DATA",
                    availability="AVAILABLE_LOCAL",
                    reason=(
                        "Verified CarotidAnalyzer lumen/plaque artifacts are stored "
                        "privately and are never served as a downloadable bundle."
                    ),
                ),
                ArtifactDescriptor(
                    artifact_id="geometry_private_import",
                    classification="PRIVATE_DERIVED_MEDICAL_DATA",
                    availability="AVAILABLE_LOCAL",
                    reason=(
                        "Versioned geometry artifacts are checksum-verified; only the two "
                        "QC-passed cleaned surfaces are exposed to the localhost viewer."
                    ),
                ),
            ],
        )

    return app
