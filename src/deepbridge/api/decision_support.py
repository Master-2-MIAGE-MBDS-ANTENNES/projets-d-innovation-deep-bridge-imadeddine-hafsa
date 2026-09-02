from __future__ import annotations

from .models import (
    CaseDetail,
    ClinicalTargetDefinition,
    ClinicalTargetDictionary,
    DecisionEvidence,
    DecisionSupportResult,
)


TARGET_DICTIONARY_VERSION = "deepbridge-clinical-targets-v3"
GUIDELINE_ENGINE_VERSION = "deepbridge-carotid-guideline-gate-v2"


def clinical_target_dictionary() -> ClinicalTargetDictionary:
    targets = [
        ClinicalTargetDefinition(
            target="complication_j30",
            matched_column="cplication J30",
            raw_name="cplication J30",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source=(
                "Workbook TOUT header; no Excel comment, formula, validation, local "
                "documentation, archived implementation, or public historical code definition."
            ),
            candidate_feature_or_target="TARGET_CANDIDATE_BLOCKED_UNRESOLVED_ENDPOINT",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The header and isolated free-text mentions suggest J30, but the workbook "
                "contains no definition, comment, validation, formula, or temporal contract "
                "that proves the event meaning or pre/post-operative timing."
            ),
        ),
        ClinicalTargetDefinition(
            target="complication_n",
            matched_column="cplction N (stroke + periph)",
            raw_name="cplction N (stroke + periph)",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source=(
                "Workbook TOUT header only; the parenthetical text does not define "
                "adjudication, severity, component scope, or timepoint."
            ),
            candidate_feature_or_target="TARGET_CANDIDATE_BLOCKED_UNRESOLVED_COMPOSITE",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The parenthetical header and isolated free-text mentions are insufficient "
                "to define included events, timing, severity, or adjudication; no workbook "
                "metadata supplies that contract."
            ),
        ),
        ClinicalTargetDefinition(
            target="complication_c",
            matched_column="cplction C ",
            raw_name="cplction C ",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source="Workbook TOUT header only; no defining metadata or implementation.",
            candidate_feature_or_target="NOT_USABLE_UNDEFINED_FIELD",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "No definition, comment, validation, formula, or temporal contract was found."
            ),
        ),
        ClinicalTargetDefinition(
            target="ait_avc",
            matched_column="AIT/AVC",
            raw_name="AIT/AVC",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source=(
                "Workbook TOUT header only; no evidence establishes whether this is "
                "history, presenting symptoms, peri-operative outcome, or follow-up outcome."
            ),
            candidate_feature_or_target="FEATURE_OR_TARGET_BLOCKED_UNRESOLVED_TIMEPOINT",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The column name does not establish whether events are presenting symptoms, "
                "history, peri-operative outcomes, or follow-up outcomes."
            ),
        ),
        ClinicalTargetDefinition(
            target="s_plus",
            matched_column="S+",
            raw_name="S+",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source="Workbook TOUT header only; abbreviation is not documented.",
            candidate_feature_or_target="NOT_USABLE_UNDEFINED_FIELD",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The abbreviation has no locally documented clinical meaning; workbook "
                "comments, validations, formulas, and defined names provide no definition."
            ),
        ),
        ClinicalTargetDefinition(
            target="arterio",
            matched_column="Arterio",
            raw_name="Arterio",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source="Workbook TOUT header only; no defining metadata or implementation.",
            candidate_feature_or_target="NOT_USABLE_UNDEFINED_FIELD",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The label alone does not prove the examination, finding, indication, or timing."
            ),
        ),
        ClinicalTargetDefinition(
            target="patch_eversion",
            matched_column="patch = 1, eversion = 2",
            raw_name="patch = 1, eversion = 2",
            definition="Categorical encoding only: 1 = patch; 2 = eversion.",
            temporal_window=None,
            timing_relative_to_procedure="INTRA_OPERATIVE",
            source="LOCAL_WORKBOOK_EXPLICIT_HEADER_ENCODING",
            evidence_source=(
                "Workbook TOUT header explicitly defines the two numeric categories; "
                "the procedure timestamp and decision timing are not documented."
            ),
            candidate_feature_or_target=(
                "PROCEDURE_FEATURE_NOT_ALLOWED_FOR_PREOPERATIVE_RISK_PREDICTION"
            ),
            confidence="MODERATE",
            usable_for_training=False,
            blocking_reason=(
                "It is a procedure-technique field and would leak intra-operative information "
                "into a pre-operative complication model."
            ),
        ),
        ClinicalTargetDefinition(
            target="shunt",
            matched_column="shunt",
            raw_name="shunt",
            definition=None,
            temporal_window=None,
            timing_relative_to_procedure="UNRESOLVED",
            source="LOCAL_WORKBOOK_METADATA_REVIEW",
            evidence_source="Workbook TOUT header only; no defining metadata or implementation.",
            candidate_feature_or_target="PROCEDURE_FEATURE_BLOCKED_UNRESOLVED_CONTRACT",
            confidence="UNRESOLVED",
            usable_for_training=False,
            blocking_reason=(
                "The field likely records a procedure choice, but its exact meaning, coding, "
                "and timing are not authoritatively documented."
            ),
        ),
    ]
    return ClinicalTargetDictionary(
        version=TARGET_DICTIONARY_VERSION,
        semantic_review_status="UNRESOLVED_NO_MODEL_TRAINED",
        targets=targets,
    )


def current_decision_support(case: CaseDetail) -> DecisionSupportResult:
    side_evidence = {
        side.side: side.geometry_evidence for side in case.sides
    }
    geometry_valid = all(
        evidence is not None
        and evidence.centerline_status == "CENTERLINE_VALIDATED"
        and evidence.sections_status == "CROSS_SECTIONS_VALIDATED"
        for evidence in side_evidence.values()
    )
    nascet_available = any(
        evidence is not None and evidence.nascet.value_pct is not None
        for evidence in side_evidence.values()
    )
    significant_supported = any(
        evidence is not None and evidence.nascet.threshold_50_status == "SUPPORTED"
        for evidence in side_evidence.values()
    )
    imaging_blockers = [
        f"{side.upper()}_NASCET_{evidence.nascet.reason or evidence.nascet.status}"
        for side, evidence in side_evidence.items()
        if evidence is not None and evidence.nascet.value_pct is None
    ]
    if not any(evidence is not None for evidence in side_evidence.values()):
        imaging_blockers = [
            "SEGMENTATION_NOT_AVAILABLE",
            "GEOMETRY_NOT_AVAILABLE",
            "NASCET_NOT_AVAILABLE",
        ]
    explanation = (
        (
            "Le CTA local est vérifié par empreinte, mais ce cas ne possède pas de "
            "segmentation ni de géométrie propre. Aucun résultat d'un autre patient "
            "n'est réutilisé. Une analyse CUDA NVIDIA compatible et un import vérifié "
            "sont requis avant toute mesure de sténose. "
        )
        if not any(evidence is not None for evidence in side_evidence.values())
        else (
            "Le cas possède des surfaces bilatérales vérifiées par empreinte, des "
            "centerlines validées et des sections orthogonales natives indépendantes. "
            + (
                "Des estimations NASCET de recherche avec bornes physiques sont disponibles. "
                + (
                    "Au moins un côté soutient le seuil de 50 %, ce qui justifie une revue spécialisée. "
                    if significant_supported
                    else "Aucun côté ne soutient le seuil de 50 % avec sa borne physique; une catégorie peut néanmoins rester indéterminée. "
                )
                + "Le statut symptomatique et un endpoint de risque péri-opératoire validé restent indisponibles. "
                if nascet_available
                else "Aucune valeur NASCET n'est exposée, car la réduction observée ne dépasse "
                "pas la borne d'incertitude de la résolution native. "
            )
        )
    )
    recommendation_status = (
        "FAVORS_SPECIALIST_REVIEW_FOR_REVASCULARIZATION"
        if significant_supported
        else "DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE"
        if nascet_available
        else "INSUFFICIENT_EVIDENCE"
    )
    return DecisionSupportResult(
        engine_version=GUIDELINE_ENGINE_VERSION,
        recommendation_status=recommendation_status,
        recommendation_explanation=(
            explanation
            + "L'ECST et le risque individuel de complication restent indisponibles; "
            "aucune commande thérapeutique n'est émise."
        ),
        supporting_evidence=[
            DecisionEvidence(
                source="ESVS carotid guidelines",
                version="2023",
                statement=(
                    "Carotid recommendations depend on validated stenosis measurement and "
                    "clinical symptomatic status; these inputs are unavailable here."
                ),
                url=(
                    "https://esvs.org/wp-content/uploads/2023/03/"
                    "ESVS-2023-Carotid-guidelines.pdf"
                ),
            ),
            DecisionEvidence(
                source="Society for Vascular Surgery clinical practice guidelines",
                version="2021 publication; official guideline index",
                statement=(
                    "Revascularization selection is a specialist clinical decision and is "
                    "not inferred from an unvalidated imaging surrogate."
                ),
                url=(
                    "https://vascular.org/vascular-specialists/practice-management/"
                    "clinical-guidelines-and-reporting-standards"
                ),
            ),
        ],
        blocking_evidence=[
            *imaging_blockers,
            "ECST_NOT_COMPUTABLE_ORIGINAL_BULB_DIAMETER_NOT_ESTABLISHED",
            "SYMPTOMATIC_STATUS_NOT_SEMANTICALLY_ESTABLISHED",
            "PERIOPERATIVE_RISK_TARGET_NOT_ESTABLISHED",
        ],
        imaging_confidence="MODERATE" if geometry_valid else "NONE",
        clinical_model_confidence="NONE",
        overall_evidence_quality="LOW" if nascet_available else "INSUFFICIENT",
        complication_risk_pct=None,
        success_without_complication_pct=None,
    )
