import type { BilateralSideResult, DecisionSupportResult } from "./types";

export function nombreFrancais(value: number | null | undefined, decimals = 1): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toLocaleString("fr-FR", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

// Presentation of the Python verdict only: never classify the point estimate here.
export function conclusionStenose(side: Pick<BilateralSideResult, "stenosis_pct" | "nascet">): { title: string; explanation: string; tone: "pass" | "warn" | "info" } {
  if (side.stenosis_pct == null || !Number.isFinite(side.stenosis_pct)) {
    return { title: "Mesure non disponible", explanation: "Consultez l’état du traitement de ce côté.", tone: "info" };
  }
  switch (side.nascet.threshold_50_status) {
    case "EXCLUDED":
      return { title: "Moins de 50 %", explanation: "Le seuil de 50 % reste exclu en tenant compte de l’incertitude.", tone: "pass" };
    case "INDETERMINATE":
      return { title: "Seuil de 50 % incertain", explanation: "L’incertitude ne permet pas de confirmer si ce seuil est atteint.", tone: "warn" };
    case "SUPPORTED":
      return { title: "Au moins 50 %", explanation: "Les mesures soutiennent un rétrécissement d’au moins 50 %.", tone: "warn" };
    default:
      return { title: "Seuil non déterminé", explanation: "Aucune conclusion sur le seuil de 50 % n’est disponible.", tone: "info" };
  }
}

export function orientationClinique(status: DecisionSupportResult["recommendation_status"]): string {
  const labels: Record<DecisionSupportResult["recommendation_status"], string> = {
    FAVORS_SPECIALIST_REVIEW_FOR_REVASCULARIZATION: "Avis spécialisé à privilégier pour envisager une intervention.",
    CONSIDER_REVASCULARIZATION: "Intervention à discuter avec un spécialiste.",
    DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE: "L’imagerie seule n’établit pas d’indication d’intervention.",
    INSUFFICIENT_EVIDENCE: "Données insuffisantes pour orienter le traitement.",
  };
  return labels[status] ?? labels.INSUFFICIENT_EVIDENCE;
}

const LABELS: Record<string, string> = {
  AVAILABLE: "DISPONIBLE",
  ADJACENT_TO_BIFURCATION_SECTIONS: "ADJACENTE AUX SECTIONS DE LA BIFURCATION",
  BLOCKED: "BLOQUÉ",
  CENTERLINE_VALIDATED: "CENTERLINE VALIDÉE",
  CROSS_SECTIONS_VALIDATED: "SECTIONS VALIDÉES",
  CURRENT_EVIDENCE: "PREUVES ACTUELLES",
  DERIVED_MASK: "MASQUE DÉRIVÉ",
  GEOMETRY_EVIDENCE_COMPLETED: "GÉOMÉTRIE VALIDÉE",
  GPU_REQUIRED: "GPU REQUIS",
  INSUFFICIENT_EVIDENCE: "PREUVES INSUFFISANTES",
  CATEGORY_INDETERMINATE: "CATÉGORIE INDÉTERMINÉE",
  NO_SIGNIFICANT_STENOSIS_SUPPORTED: "PAS DE STÉNOSE SIGNIFICATIVE SOUTENUE",
  SIGNIFICANT_STENOSIS_SUPPORTED: "STÉNOSE SIGNIFICATIVE SOUTENUE",
  NASCET_RESEARCH_ESTIMATE: "ESTIMATION NASCET DE RECHERCHE",
  DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE: "NE SOUTIENT PAS UNE REVASCULARISATION",
  EXCLUDED: "EXCLU",
  SUPPORTED: "SOUTENU",
  INDETERMINATE: "INDÉTERMINÉ",
  MODERATE: "MODÉRÉE",
  NONE: "AUCUNE",
  NOT_AVAILABLE: "INDISPONIBLE",
  NOT_COMPUTABLE: "NON CALCULABLE",
  NOT_COMPUTABLE_WITH_CURRENT_EVIDENCE: "NON CALCULABLE AVEC LES PREUVES ACTUELLES",
  NOT_COMPUTED: "NON CALCULÉ",
  NOT_REQUESTED_YET: "NON DEMANDÉ",
  PARTIAL_RESULT: "RÉSULTAT PARTIEL",
  PASS: "VALIDÉ",
  PENDING: "EN ATTENTE",
  RESEARCH_ONLY: "RECHERCHE UNIQUEMENT",
  UNAVAILABLE: "INDISPONIBLE",
  VALIDATED: "VALIDÉ",
  VERIFIED: "VÉRIFIÉ",
  WARN: "À VÉRIFIER",
  lumen_fragmented_outside_connecting_component: "Fragments de lumen hors de la composante carotidienne retenue",
  lumen_largest_component_fraction_below_0_9: "La composante principale du lumen représente moins de 90 % du masque",
};

export function libelleStatut(value: string | null | undefined): string {
  if (!value) return "INDISPONIBLE";
  return LABELS[value] ?? value.replaceAll("_", " ");
}

export function libelleCote(value: "left" | "right" | string | null | undefined): string {
  if (value === "left") return "GAUCHE";
  if (value === "right") return "DROITE";
  return value ? libelleStatut(value) : "INDISPONIBLE";
}

const EVENT_MESSAGES: Record<string, string> = {
  "Local review record created; no inference requested.": "Revue locale créée ; aucune inférence demandée.",
  "Current evidence is ready; unavailable values remain null.": "Les preuves actuelles sont prêtes ; les valeurs indisponibles restent nulles.",
  "Local analysis request recorded; no inference started.": "Demande d’analyse locale enregistrée ; aucune inférence lancée.",
  "Manifest-backed source identity is verified.": "L’identité de la source est vérifiée par le manifeste.",
  "Compatible NVIDIA CUDA execution is required; this workstation did not start inference.": "Une exécution CUDA NVIDIA compatible est requise ; cette workstation n’a lancé aucune inférence.",
  "External-result import requested; no inference started.": "Import d’un résultat externe demandé ; aucune inférence lancée.",
  "Case, source, schema, model, and produced-mask hashes verified.": "Cas, source, schéma, modèle et empreintes des masques vérifiés.",
  "Verified result imported into private local storage without overwrite.": "Résultat vérifié importé dans le stockage local privé sans écrasement.",
  "Geometry-result verification requested; no inference started.": "Vérification du résultat géométrique demandée ; aucune inférence lancée.",
};

export function libelleEvenement(message: string | null | undefined): string {
  if (!message) return "Aucun événement d’analyse pour cette session.";
  return EVENT_MESSAGES[message] ?? message;
}

export function libelleStructure(value: string): string {
  const labels: Record<string, string> = {
    common_carotid_artery_left: "Carotide commune gauche",
    common_carotid_artery_right: "Carotide commune droite",
    internal_carotid_artery_left: "Carotide interne gauche",
    internal_carotid_artery_right: "Carotide interne droite",
  };
  return labels[value] ?? value.replaceAll("_", " ");
}
