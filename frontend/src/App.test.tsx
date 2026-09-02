import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import App, { CarotidSideCard } from "./App";
import type { BilateralSideResult } from "./types";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("side card shows a direct conclusion without upgrading an uncertain server verdict", () => {
  const side = {
    side: "right", stenosis_pct: 50.8, plaque_volume_mm3: 44.7,
    nascet: { threshold_50_status: "INDETERMINATE", threshold_70_status: "EXCLUDED", lower_bound_pct: 31.7, upper_bound_pct: 68.3, d_min_mm: 2.19, d_reference_mm: 4.44 },
    ecst: { value_pct: null }, interpretation: "Interprétation détaillée du serveur.",
  } as BilateralSideResult;
  render(<CarotidSideCard side={side} />);
  const card = screen.getByRole("article", { name: "Carotide droite" });
  expect(within(card).getByText("50,8")).toBeVisible();
  expect(within(card).getByText("Seuil de 50 % incertain")).toBeVisible();
  expect(within(card).getByText("31,7–68,3 %")).toBeVisible();
  expect(within(card).queryByText("Au moins 50 %")).not.toBeInTheDocument();
  expect(within(card).getByText("Diamètre minimal (Dmin)")).not.toBeVisible();
  fireEvent.click(within(card).getByText("Voir les mesures"));
  expect(within(card).getByText("Diamètre minimal (Dmin)")).toBeVisible();
  expect(within(card).getByText("2,19 mm")).toBeVisible();
  expect(within(card).getByText("Interprétation détaillée du serveur.")).toBeVisible();
});

test("side card does not turn a missing value into zero percent", () => {
  const side = { side: "left", stenosis_pct: null, nascet: { threshold_50_status: null }, ecst: { value_pct: null }, interpretation: "Analyse requise." } as BilateralSideResult;
  render(<CarotidSideCard side={side} />);
  expect(screen.getByText("Mesure non disponible")).toBeVisible();
  expect(screen.queryByText("0,0")).not.toBeInTheDocument();
  expect(screen.queryByText("Plage d’incertitude")).not.toBeInTheDocument();
});

test("public installation displays no case and never requests medical evidence", async () => {
  vi.stubGlobal("matchMedia", () => ({
    matches: true,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  const fetch = vi.fn().mockResolvedValue({ ok: true, json: async () => [] });
  vi.stubGlobal("fetch", fetch);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><App /></QueryClientProvider>);
  expect(await screen.findByRole("heading", { name: "Aucun examen installé" })).toBeVisible();
  expect(screen.queryByText("Patient / Cas 1")).not.toBeInTheDocument();
  expect(document.querySelector("canvas")).toBeNull();
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(fetch.mock.calls[0][0]).toBe("/api/cases");
  client.clear();
});

test("mobile selection loads the selected case without loading the imaging workspace", async () => {
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  const cases = [{ case_uid: "case_test_a" }, { case_uid: "case_test_b" }];
  const side = { stenosis_pct: null, nascet: { lower_bound_pct: null, upper_bound_pct: null } };
  const fetch = vi.fn(async (url: string) => ({
    ok: true,
    json: async () => {
      if (url === "/api/cases") return cases;
      if (url.endsWith("/decision-support")) return { recommendation_status: "INSUFFICIENT_EVIDENCE" };
      if (url.endsWith("/carotid-result")) return { left: { ...side, side: "left" }, right: { ...side, side: "right" }, bilateral: { interpretation: "Examen sans mesure." } };
      return { case_uid: url.split("/").at(-1), available_evidence: [], source: { dimensions: [2, 2, 2] } };
    },
  }));
  vi.stubGlobal("fetch", fetch);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><App /></QueryClientProvider>);
  const select = await screen.findByRole("combobox", { name: "Choisir un examen" });
  fireEvent.change(select, { target: { value: "case_test_b" } });
  await waitFor(() => expect(screen.getByRole("heading", { name: "Patient / Cas 2" })).toBeVisible());
  expect(fetch.mock.calls.some(([url]) => url === "/api/cases/case_test_b/carotid-result")).toBe(true);
  expect(fetch.mock.calls.some(([url]) => /\/(imaging|geometry)$/.test(url))).toBe(false);
  expect(document.querySelector("canvas")).toBeNull();
  expect(screen.getByText("Non calculable")).toBeVisible();
  client.clear();
});
