import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { GeometryProfileResponse } from "../types";
import { DiameterProfile } from "./DiameterProfile";

afterEach(cleanup);

// Small display-only fixture. It does not validate a medical measurement.
const profile = {
  side: "left",
  points: Array.from({ length: 101 }, (_, index) => ({
    index, arclength_mm: index, mis_diameter_mm: 2, equivalent_diameter_mm: 2,
    section_valid: true, plaque_adjacent: false, ras_x_mm: index, ras_y_mm: 0, ras_z_mm: 0,
  })),
  nascet: { dmin_world_ras_mm: null, reference_segment_world_ras_mm: null },
} as unknown as GeometryProfileResponse;

test.each([[32, 0], [230, 50], [428, 100], [0, 0], [440, 100]])(
  "SVG x=%s selects persisted point %s, accounting for plot padding and screen scaling",
  (svgX, index) => {
    const onSelectWorld = vi.fn();
    render(<DiameterProfile profile={profile} onSelectWorld={onSelectWorld} />);
    const svg = screen.getByRole("img");
    Object.defineProperty(svg, "getScreenCTM", { value: () => ({ inverse: () => "inverse" }) });
    Object.defineProperty(svg, "createSVGPoint", { value: () => ({
      x: 0, y: 0,
      matrixTransform(this: { x: number }, matrix: string) {
        expect(matrix).toBe("inverse");
        return { x: (this.x - 100) / 2 };
      },
    }) });
    fireEvent.pointerDown(svg, { clientX: 100 + 2 * svgX, clientY: 20 });
    expect(onSelectWorld).toHaveBeenCalledWith([index, 0, 0]);
  },
);

test("empty profiles never emit a world position", () => {
  const onSelectWorld = vi.fn();
  render(<DiameterProfile profile={{ ...profile, points: [] }} onSelectWorld={onSelectWorld} />);
  const svg = screen.getByRole("img");
  Object.defineProperty(svg, "getScreenCTM", { value: () => null });
  fireEvent.pointerDown(svg);
  expect(onSelectWorld).not.toHaveBeenCalled();
});
