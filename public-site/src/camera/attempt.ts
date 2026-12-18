import { EMPTY_HOLD, updateHold, type Hold } from "./hold";

/* In a quiz, a letter that is steadily something else for this long counts as a miss, as the pretend button does. */
export const WRONG_MS = 4000;

/** What the camera has seen of one try at a letter. */
export interface Attempt {
  hold: Hold;
  /** The camera, not the pretend button, started the hold on screen, so the camera may also end it. */
  cameraHold: boolean;
  /** The wrong letter being read steadily, and since when. */
  wrong: { letter: string | null; since: number };
}

export const START: Attempt = { hold: EMPTY_HOLD, cameraHold: false, wrong: { letter: null, since: 0 } };

/** What the screen should do after a reading. */
export type Event =
  | { kind: "pass" }
  | { kind: "hold" }
  | { kind: "release" }
  | { kind: "miss"; letter: string }
  | null;

export interface Reading {
  /** The letter read, or null when no hand was read. */
  letter: string | null;
  target: string;
  mode: "study" | "quiz";
  holdMs: number;
  /** The screen already shows a hold, started by the camera or by the pretend button. */
  holding: boolean;
  now: number;
}

/** One camera reading of a try at `target`: the next state of the try, and what the screen should do. */
export function step(attempt: Attempt, r: Reading): { attempt: Attempt; event: Event } {
  const { hold, done } = updateHold(attempt.hold, r.letter, r.target, r.now, r.holdMs);
  if (done) return { attempt: START, event: { kind: "pass" } };
  const matching = hold.start !== null;
  if (matching && !r.holding) return { attempt: { ...attempt, hold, cameraHold: true }, event: { kind: "hold" } };
  if (!matching && attempt.cameraHold && r.holding) return { attempt: { ...attempt, hold, cameraHold: false }, event: { kind: "release" } };
  if (r.mode !== "quiz" || !r.letter || r.letter === r.target) return { attempt: { ...attempt, hold, wrong: START.wrong }, event: null };
  if (attempt.wrong.letter !== r.letter) return { attempt: { ...attempt, hold, wrong: { letter: r.letter, since: r.now } }, event: null };
  if (r.now - attempt.wrong.since >= WRONG_MS) return { attempt: START, event: { kind: "miss", letter: r.letter } };
  return { attempt: { ...attempt, hold }, event: null };
}
