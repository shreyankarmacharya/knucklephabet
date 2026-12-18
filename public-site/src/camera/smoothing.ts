// Smoothing for the live reading: the shown letter comes from the mean of the last few frames'
// probabilities, so one odd frame does not make it flicker.
import { MODEL_LETTERS } from "../letters";

export const SMOOTH_FRAMES = 10;

export interface Reading {
  letter: string;
  probability: number;
}

/** The newest `size` frames' probabilities, oldest first. */
export function pushFrame(
  history: readonly Float32Array[],
  probabilities: Float32Array,
  size: number = SMOOTH_FRAMES,
): Float32Array[] {
  return [...history, probabilities].slice(-size);
}

/** The letter with the highest mean probability over `history`, or null when it is empty. */
export function bestLetter(history: readonly Float32Array[]): Reading | null {
  if (history.length === 0) return null;
  const mean = new Float64Array(MODEL_LETTERS.length);
  for (const frame of history) {
    if (frame.length !== MODEL_LETTERS.length) throw new Error(`expected ${MODEL_LETTERS.length} probabilities`);
    frame.forEach((value, i) => (mean[i] += value / history.length));
  }
  let best = 0;
  mean.forEach((value, i) => {
    if (value > mean[best]) best = i;
  });
  return { letter: MODEL_LETTERS[best], probability: mean[best] };
}
