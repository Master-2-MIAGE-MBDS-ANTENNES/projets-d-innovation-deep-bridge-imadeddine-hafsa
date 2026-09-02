from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from ..config import ensure_private_directory, make_private
from .models import AnalysisEvent, AnalysisRecord, AnalysisResult, CaseDetail


class AnalysisNotFound(KeyError):
    pass


class AnalysisStore:
    def __init__(self, database_path: Path) -> None:
        ensure_private_directory(database_path.parent)
        self.database_path = database_path
        self._initialize()
        make_private(database_path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    case_uid TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analysis_events (
                    analysis_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_json TEXT NOT NULL,
                    PRIMARY KEY (analysis_id, sequence),
                    FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id)
                );
                """
            )

    def create_review(self, case: CaseDetail) -> AnalysisRecord:
        return self._create(
            case,
            mode="REVIEW_EXISTING_STATE",
            status="READY_FOR_REVIEW",
            events=[
                AnalysisEvent(
                    sequence=1,
                    event="analysis.created",
                    state="REVIEW_EXISTING_STATE",
                    message="Local review record created; no inference requested.",
                ),
                AnalysisEvent(
                    sequence=2,
                    event="analysis.truth_loaded",
                    state=case.workflow_state,
                    message=(
                        "Available case-specific evidence loaded; unavailable stages remain explicit."
                    ),
                ),
                AnalysisEvent(
                    sequence=3,
                    event="analysis.ready",
                    state="READY_FOR_REVIEW",
                    message="Current evidence is ready; unavailable values remain null.",
                ),
            ],
        )

    def create_gpu_required(self, case: CaseDetail) -> AnalysisRecord:
        return self._create(
            case,
            mode="LOCAL_ANALYSIS",
            status="GPU_REQUIRED",
            events=[
                AnalysisEvent(
                    sequence=1,
                    event="analysis.created",
                    state="LOCAL_ANALYSIS",
                    message="Local analysis request recorded; no inference started.",
                ),
                AnalysisEvent(
                    sequence=2,
                    event="source.verified",
                    state="SOURCE_VERIFIED",
                    message="Manifest-backed source identity is verified.",
                ),
                AnalysisEvent(
                    sequence=3,
                    event="gpu.required",
                    state="GPU_REQUIRED",
                    message="Compatible NVIDIA CUDA execution is required; this workstation did not start inference.",
                ),
            ],
        )

    def create_imported(self, case: CaseDetail) -> AnalysisRecord:
        return self._create(
            case,
            mode="IMPORT_VERIFIED_EXTERNAL_RESULT",
            status="IMPORTED_VERIFIED",
            events=[
                AnalysisEvent(
                    sequence=1,
                    event="analysis.created",
                    state="IMPORT_VERIFIED_EXTERNAL_RESULT",
                    message="External-result import requested; no inference started.",
                ),
                AnalysisEvent(
                    sequence=2,
                    event="external_result.verified",
                    state="PROVENANCE_VERIFIED",
                    message="Case, source, schema, model, and produced-mask hashes verified.",
                ),
                AnalysisEvent(
                    sequence=3,
                    event="external_result.imported",
                    state="IMPORTED_VERIFIED",
                    message="Verified result imported into private local storage without overwrite.",
                ),
            ],
        )

    def create_geometry_imported(self, case: CaseDetail) -> AnalysisRecord:
        return self._create(
            case,
            mode="IMPORT_VERIFIED_GEOMETRY_RESULT",
            status="IMPORTED_VERIFIED",
            events=[
                AnalysisEvent(
                    sequence=1,
                    event="analysis.created",
                    state="IMPORT_VERIFIED_GEOMETRY_RESULT",
                    message="Geometry-result verification requested; no inference started.",
                ),
                AnalysisEvent(
                    sequence=2,
                    event="geometry_result.verified",
                    state="PROVENANCE_VERIFIED",
                    message=(
                        "Case, source, upstream masks, schemas, and all declared geometry "
                        "artifact hashes verified."
                    ),
                ),
                AnalysisEvent(
                    sequence=3,
                    event="geometry_result.imported",
                    state="IMPORTED_VERIFIED",
                    message=(
                        "Versioned geometry result is available in private local storage "
                        "without overwrite."
                    ),
                ),
            ],
        )

    def _create(
        self,
        case: CaseDetail,
        *,
        mode: str,
        status: str,
        events: list[AnalysisEvent],
    ) -> AnalysisRecord:
        analysis_id = f"analysis_{uuid.uuid4().hex}"
        result = AnalysisResult(
            analysis_id=analysis_id,
            case_uid=case.case_uid,
            evidence_version=case.evidence_version,
            segmentation=(
                "COMPLETE_TOTAL_SEGMENTATOR_2_18_0"
                if case.provenance.totalsegmentator_version == "2.18.0"
                else "NOT_RUN"
            ),
            segmentation_qc=(
                "PASS_FOUR_STRUCTURES"
                if all(side.cca is not None and side.ica is not None for side in case.sides)
                else "NOT_AVAILABLE"
            ),
            pairing={side.side: side.pairing for side in case.sides},
            second_model={side.side: side.second_model for side in case.sides},
            geometry={side.side: side.geometry for side in case.sides},
            stenosis={
                "nascet": {
                    side.side: side.nascet_candidate_pct for side in case.sides
                },
                "ecst": {side.side: None for side in case.sides},
                "status": (
                    "RESEARCH_NASCET_WITH_PHYSICAL_BOUNDS"
                    if all(
                        side.geometry_evidence
                        and side.geometry_evidence.nascet.value_pct is not None
                        for side in case.sides
                    )
                    else "NOT_COMPUTABLE_NASCET_MEASUREMENT_UNCERTAINTY"
                    if any(
                        side.geometry_evidence
                        and side.geometry_evidence.sections_status
                        in {"PASS", "CROSS_SECTIONS_VALIDATED"}
                        and side.geometry_evidence.nascet.value_pct is None
                        for side in case.sides
                    )
                    else (
                        "NOT_COMPUTABLE_GEOMETRY_SECTIONS_FAILED"
                        if any(
                            side.geometry_evidence
                            and side.geometry_evidence.sections_status
                            not in {"PASS", "CROSS_SECTIONS_VALIDATED"}
                            for side in case.sides
                        )
                        else "NOT_COMPUTABLE_GEOMETRY_NOT_AVAILABLE"
                    )
                ),
            },
            clinical="TARGET_DEFINITION_REQUIRED_NO_MODEL_TRAINED",
            decision_support=(
                "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE"
                if all(
                    side.geometry_evidence
                    and side.geometry_evidence.nascet.value_pct is not None
                    for side in case.sides
                )
                else "INSUFFICIENT_EVIDENCE"
            ),
            limitations=case.limitations,
            provenance=case.provenance,
        )
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO analyses VALUES (?, ?, ?, ?, ?)",
                (
                    analysis_id,
                    case.case_uid,
                    mode,
                    status,
                    result.model_dump_json(),
                ),
            )
            connection.executemany(
                "INSERT INTO analysis_events VALUES (?, ?, ?)",
                [
                    (analysis_id, event.sequence, event.model_dump_json())
                    for event in events
                ],
            )
        return AnalysisRecord(
            analysis_id=analysis_id,
            case_uid=case.case_uid,
            mode=mode,
            status=status,
        )

    def get(self, analysis_id: str) -> AnalysisRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            raise AnalysisNotFound(analysis_id)
        return AnalysisRecord(
            analysis_id=row["analysis_id"],
            case_uid=row["case_uid"],
            mode=row["mode"],
            status=row["status"],
        )

    def result(self, analysis_id: str) -> AnalysisResult:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        if row is None:
            raise AnalysisNotFound(analysis_id)
        return AnalysisResult.model_validate_json(row["result_json"])

    def events(self, analysis_id: str) -> list[AnalysisEvent]:
        self.get(analysis_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT event_json FROM analysis_events WHERE analysis_id = ? ORDER BY sequence",
                (analysis_id,),
            ).fetchall()
        return [AnalysisEvent.model_validate_json(row["event_json"]) for row in rows]


def sse_encode(event: AnalysisEvent) -> str:
    payload: dict[str, Any] = event.model_dump()
    return (
        f"id: {event.sequence}\n"
        f"event: {event.event}\n"
        f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
    )
