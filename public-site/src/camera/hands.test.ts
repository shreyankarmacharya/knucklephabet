import { describe, expect, it } from "vitest";
import { chooseHand, letterFeatures, readShape, SHAPE, type Hand, type Point, type SigningHand } from "./hands";

const TOLERANCE = 1e-4;

interface Fixture {
  label: string;
  input: { recording: { signingHand: SigningHand; video: { width: number; height: number }; frames: { t: number; hands: Hand[] }[] } };
  expected: { letter?: number[][] };
}

const fixtures = Object.entries(
  import.meta.glob<Fixture>("../../../tests/fixtures/features/recording_*.json", { eager: true, import: "default" }),
).map(([path, fixture]) => ({ name: path.split("/").pop(), fixture }));

describe("parity with the Python training code", () => {
  it("finds the fixtures", () => {
    expect(fixtures).toHaveLength(6);
  });

  // The expected numbers were written by scripts/features.py from the same recordings.
  it.each(fixtures)("$name", ({ fixture }) => {
    const { signingHand, video, frames } = fixture.input.recording;
    const points = frames.map((frame) => chooseHand(frame.hands, signingHand));
    const actual = letterFeatures(points, video.width / video.height, signingHand);
    const expected = (fixture.expected.letter ?? []).flat();
    expect(actual.length).toBe(expected.length);
    const largest = actual.reduce((most, value, i) => Math.max(most, Math.abs(value - expected[i])), 0);
    expect(largest).toBeLessThanOrEqual(TOLERANCE);
  });
});

const flat = (value: number) => new Float64Array(SHAPE).fill(value);

describe("letterFeatures", () => {
  it("skips a frame whose hand has no size", () => {
    const sized = flat(0.5);
    sized[28] = 0.3;
    expect(letterFeatures([flat(0.5), sized], 1, "right")).toHaveLength(SHAPE);
  });

  it("sizes a frame in 3D, so a hand pointing at the camera keeps its size", () => {
    const pointing = flat(0.5);
    pointing[29] = 0.8;
    expect(Array.from(letterFeatures([pointing], 1, "right").slice(27, 30))).toEqual([0, 0, 1]);
  });

  it("skips frames with no hand", () => {
    expect(letterFeatures([new Float64Array(SHAPE).fill(NaN)], 1, "right")).toHaveLength(0);
  });

  it("puts the wrist at zero and the middle finger base one unit away", () => {
    const hand = Float64Array.from({ length: SHAPE }, (_, i) => (i * 7) % 11 / 10);
    const out = letterFeatures([hand], 1, "right");
    expect(Array.from(out.slice(0, 3))).toEqual([0, 0, 0]);
    expect(Math.hypot(out[27], out[28], out[29])).toBeCloseTo(1, 5);
  });

  it("makes a left hand look like a right hand", () => {
    const hand = Float64Array.from({ length: SHAPE }, (_, i) => (i * 7) % 11 / 10);
    const mirrored = hand.map((value, i) => (i % 3 === 0 ? -value : value));
    const right = letterFeatures([hand], 1, "right");
    const left = letterFeatures([mirrored], 1, "left");
    right.forEach((value, i) => expect(left[i]).toBeCloseTo(value, 5));
  });
});

describe("chooseHand", () => {
  const at = (x: number, handedness: Hand["handedness"], score: number): Hand => ({
    handedness,
    score,
    landmarks: Array.from({ length: 21 }, (): Point => [x, 0.5, 0]),
  });

  it("takes the higher scoring of two copies of the signing hand", () => {
    expect(chooseHand([at(0.1, "Right", 0.6), at(0.2, "Right", 0.95)], "right")[0]).toBe(0.2);
  });

  it("takes the first copy when scores tie", () => {
    expect(chooseHand([at(0.1, "Right", 0.8), at(0.2, "Right", 0.8)], "right")[0]).toBe(0.1);
  });

  it("never lets a higher score beat the label", () => {
    expect(chooseHand([at(0.1, "Left", 0.99), at(0.2, "Right", 0.5)], "right")[0]).toBe(0.2);
  });

  it("falls back to the first hand when none matches", () => {
    expect(chooseHand([at(0.1, "Left", 0.5), at(0.2, "Left", 0.9)], "right")[0]).toBe(0.1);
  });

  it("is all NaN when no hand was seen", () => {
    expect(chooseHand([], "right").every(Number.isNaN)).toBe(true);
    expect(readShape([], "right", 1.78)).toHaveLength(0);
  });
});
