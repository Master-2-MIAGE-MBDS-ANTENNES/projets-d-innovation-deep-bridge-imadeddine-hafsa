import { expectTypeOf, test } from "vitest";
import type { CaseDetail, ClinicalReadiness, SideState } from "./types";

test("frontend contracts preserve nullable scientific values", () => {
  expectTypeOf<SideState["nascet_candidate_pct"]>().toEqualTypeOf<number | null>();
  expectTypeOf<CaseDetail["sides"]>().toEqualTypeOf<SideState[]>();
  expectTypeOf<ClinicalReadiness["model_status"]>().toEqualTypeOf<"NOT_TRAINED_TARGET_NOT_ESTABLISHED">();
});
