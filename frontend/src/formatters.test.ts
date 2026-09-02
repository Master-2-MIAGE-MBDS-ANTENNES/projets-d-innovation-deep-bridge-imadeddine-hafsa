import { expect, test } from "vitest";
import {
  libelleCote,
  libelleEvenement,
  libelleStatut,
  libelleStructure,
  conclusionStenose,
  nombreFrancais,
  orientationClinique,
} from "./formatters";
import type { NascetEvidence } from "./types";

test.each([
  ["EXCLUDED", "Moins de 50 %"],
  ["INDETERMINATE", "Seuil de 50 % incertain"],
  ["SUPPORTED", "Au moins 50 %"],
  [null, "Seuil non déterminé"],
] as const)("uses Python threshold status %s rather than reclassifying the number", (status, title) => {
  expect(conclusionStenose({ stenosis_pct: 50.8, nascet: { threshold_50_status: status } as NascetEvidence }).title).toBe(title);
});

test("French formatting distinguishes absent and zero measurements", () => {
  expect(nombreFrancais(0)).toBe("0,0");
  expect(nombreFrancais(null)).toBe("—");
  expect(nombreFrancais(Number.NaN)).toBe("—");
  expect(nombreFrancais(3.77, 2)).toBe("3,77");
  expect(conclusionStenose({ stenosis_pct: null, nascet: { threshold_50_status: "SUPPORTED" } as NascetEvidence }).title).toBe("Mesure non disponible");
});

test("clinical wording preserves the difference between insufficient evidence and specialist review", () => {
  expect(orientationClinique("INSUFFICIENT_EVIDENCE")).toBe("Données insuffisantes pour orienter le traitement.");
  expect(orientationClinique("DOES_NOT_SUPPORT_REVASCULARIZATION_FROM_AVAILABLE_EVIDENCE")).toContain("imagerie seule");
  expect(orientationClinique("FAVORS_SPECIALIST_REVIEW_FOR_REVASCULARIZATION")).toContain("Avis spécialisé");
});

test("traduit les états scientifiques sans modifier leur valeur source", () => {
  expect(libelleStatut("NOT_COMPUTABLE")).toBe("NON CALCULABLE");
  expect(libelleStatut("CROSS_SECTIONS_VALIDATED")).toBe("SECTIONS VALIDÉES");
  expect(libelleCote("left")).toBe("GAUCHE");
  expect(libelleCote("right")).toBe("DROITE");
});

test("traduit les structures et les événements visibles", () => {
  expect(libelleStructure("common_carotid_artery_left")).toBe("Carotide commune gauche");
  expect(libelleEvenement("Current evidence is ready; unavailable values remain null.")).toBe(
    "Les preuves actuelles sont prêtes ; les valeurs indisponibles restent nulles.",
  );
});
