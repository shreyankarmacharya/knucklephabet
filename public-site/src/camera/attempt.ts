import { EMPTY_HOLD, FRAME_GAP_MS, updateHold, type Hold } from "./hold";

/* In a quiz, a letter that is steadily something else for this long counts as a miss, as the pretend button does. */
export const WRONG_MS = 4000;
/* How long the hand must be seen away from the letter just passed before a new try at it counts. */
export const CLEAR_MS = 400;

/** What the camera has seen of one try at a letter. */
export interface Attempt {
  hold: Hold;
  /** The camera, not the pretend button, started the hold on screen, so the camera may also end it. */
  cameraHold: boolean;
  /** The wrong letter being read steadily, and since when. */
  wrong: { letter: string | null; since: number };
  /** Set while the hand has yet to be seen leaving the letter being tried: since when it has been away, or null while it
   *  is still there, and when the last reading came. */
  clearing: { since: number | null; last: number } | null;
}

export const START: Attempt = { hold: EMPTY_HOLD, cameraHold: false, wrong: { letter: null, since: 0 }, clearing: null };

/** A new try at `target`. `stillUp` is the letter the camera passed last, if the hand has not been seen to leave it. The
 *  hand is often still up after a pass, and would pass the same letter again at once. */
export const begin = (target: string, stillUp: string | null): Attempt =>
  target === stillUp ? { ...START, clearing: { since: null, last: 0 } } : START;

/** What the screen should do after a reading. */
export type Event =
  | { kind: "pass" }
  | { kind: "hold" }
  | { kind: "release" }
  | { kind: "miss"; letter: string }
  | { kind: "clear" }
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
  if (attempt.clearing) {
    const { since, last } = attempt.clearing;
    if (r.letter === r.target) return { attempt: { ...attempt, clearing: { since: null, last: r.now } }, event: null };
    // A frozen camera cannot show that the hand stayed away.
    const from = since === null || r.now - last > FRAME_GAP_MS ? r.now : since;
    if (r.now - from >= CLEAR_MS) return { attempt: START, event: { kind: "clear" } };
    return { attempt: { ...attempt, clearing: { since: from, last: r.now } }, event: null };
  }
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
