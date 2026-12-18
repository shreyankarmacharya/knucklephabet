// Turns one frame of hand landmarks into the model's input, as set out in docs/features-spec.md section 5.
// scripts/features.py is the training copy and both must give the same numbers within 1e-4,
// so each step follows the spec's wording and order. Step numbers match the spec.

export type Point = [number, number, number];
export type SigningHand = "right" | "left";

export interface Hand {
  handedness: "Left" | "Right";
  score: number;
  landmarks: Point[];
}

const POINTS = 21;
export const SHAPE = POINTS * 3;
const MIDDLE_BASE = 9 * 3;
const MIN_SCALE = 1e-6;

/** One frame's hand as x0, y0, z0, x1, ... z20. Any NaN means the frame is missing. */
export type HandPoints = Float64Array;

function handPoints(landmarks: Point[]): HandPoints {
  const values = landmarks.flat();
  if (values.length !== SHAPE) throw new Error(`expected ${POINTS} points of x, y, z`);
  return Float64Array.from(values);
}

/** Step 1: one hand's points, or all NaN when no hand was returned. */
export function chooseHand(hands: Hand[], signingHand: SigningHand): HandPoints {
  if (hands.length === 0) return new Float64Array(SHAPE).fill(NaN);
  const label = signingHand === "right" ? "Right" : "Left";
  let best: Hand | undefined;
  for (const hand of hands) {
    // Strictly higher, so the first of equal scores is kept, as the spec asks.
    if (hand.handedness === label && (best === undefined || hand.score > best.score)) best = hand;
  }
  return handPoints((best ?? hands[0]).landmarks);
}

const isPresent = (frame: HandPoints): boolean => !frame.some(Number.isNaN);

/** Step 5: x and z in units of the frame height. */
function fixAspect(points: HandPoints[], aspect: number): HandPoints[] {
  return points.map((frame) => frame.map((value, i) => (i % 3 === 1 ? value : value * aspect)));
}

/** Step 6: make a left hand look like a right hand. */
function mirror(points: HandPoints[], hand: SigningHand): HandPoints[] {
  if (hand === "right") return points;
  return points.map((frame) => frame.map((value, i) => (i % 3 === 0 ? -value : value)));
}

/** Step 7. */
function centerOnWrist(points: HandPoints[]): HandPoints[] {
  return points.map((frame) => frame.map((value, i) => value - frame[i % 3]));
}

/** 3D distance from point 0 to point 9 (section 5). */
function handSize3d(frame: HandPoints): number {
  return Math.hypot(
    frame[MIDDLE_BASE] - frame[0],
    frame[MIDDLE_BASE + 1] - frame[1],
    frame[MIDDLE_BASE + 2] - frame[2],
  );
}

/**
 * Section 5: present frames x 63, each frame scaled by its own hand size.
 * Frames with no hand, or with point 9 on top of the wrist, are skipped.
 */
export function letterFeatures(points: HandPoints[], aspect: number, hand: SigningHand): Float32Array {
  const seen = points.filter(isPresent);
  const rows = centerOnWrist(mirror(fixAspect(seen, aspect), hand)).flatMap((frame) => {
    const scale = handSize3d(frame);
    return scale < MIN_SCALE ? [] : [frame.map((value) => value / scale)];
  });
  const out = new Float32Array(rows.length * SHAPE);
  rows.forEach((row, i) => out.set(row, i * SHAPE));
  return out;
}

/** The model input for one camera frame: 63 numbers, or none when there is no usable hand. */
export const readShape = (hands: Hand[], signingHand: SigningHand, aspect: number): Float32Array =>
  letterFeatures([chooseHand(hands, signingHand)], aspect, signingHand);
