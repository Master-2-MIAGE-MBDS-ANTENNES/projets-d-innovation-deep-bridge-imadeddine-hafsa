import { expect, test } from "vitest";
import { ANALYSIS_EVENT_NAMES, TERMINAL_ANALYSIS_EVENTS } from "./useAnalysisEvents";

test("geometry import SSE is observed through its terminal event", () => {
  expect(ANALYSIS_EVENT_NAMES).toContain("geometry_result.verified");
  expect(ANALYSIS_EVENT_NAMES).toContain("geometry_result.imported");
  expect(TERMINAL_ANALYSIS_EVENTS.has("geometry_result.imported")).toBe(true);
});
