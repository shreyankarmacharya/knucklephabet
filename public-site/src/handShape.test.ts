import { HandLandmarker } from "@mediapipe/tasks-vision";
import { describe, expect, it } from "vitest";
import shape from "./assets/hand-shape.json";
import { BONES, handShapeSvg } from "./handShape";

const key = (pairs: readonly (readonly [number, number])[]) => pairs.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`).sort();

describe("the hand shape on the privacy page", () => {
  it("joins the same points as MediaPipe does", () => {
    expect(key(BONES)).toEqual(key(HandLandmarker.HAND_CONNECTIONS.map(({ start, end }) => [start, end] as const)));
  });

  it("holds 21 points inside the drawing", () => {
    expect(shape.points).toHaveLength(21);
    for (const [x, y] of shape.points) {
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThanOrEqual(1);
      expect(y).toBeGreaterThanOrEqual(0);
      expect(y).toBeLessThanOrEqual(1);
    }
  });

  it("names the letter for screen readers", () => {
    expect(handShapeSvg("w", shape.points)).toContain('aria-label="The letter W as 21 points joined by lines"');
  });
});
