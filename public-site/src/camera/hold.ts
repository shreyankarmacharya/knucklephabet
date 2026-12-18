export const LEARN_HOLD_MS = 1_000;
export const QUIZ_HOLD_MS = 2_000;
export const FRAME_GAP_MS = 350;
export const MISSES_ALLOWED = 1;

export interface Hold {
  /** When the current run of matching readings began, or null when there is none. */
  start: number | null;
  last: number | null;
  /** Readings in a row that did not match, during a run. */
  misses: number;
}

export const EMPTY_HOLD: Hold = { start: null, last: null, misses: 0 };

/** Adds one reading (`letter` null for no hand) at time `now` in ms; `done` once the target was held long enough. */
export function updateHold(
  hold: Hold,
  letter: string | null,
  target: string,
  now: number,
  holdMs: number = QUIZ_HOLD_MS,
): { hold: Hold; done: boolean } {
  // A frozen camera cannot establish a continuous hold.
  if (hold.last !== null && (now - hold.last > FRAME_GAP_MS || now < hold.last)) hold = EMPTY_HOLD;
  if (letter === target) {
    const start = hold.start ?? now;
    return { hold: { start, last: now, misses: 0 }, done: now - start >= holdMs };
  }
  if (hold.start !== null && hold.misses < MISSES_ALLOWED) {
    return { hold: { start: hold.start, last: now, misses: hold.misses + 1 }, done: false };
  }
  return { hold: EMPTY_HOLD, done: false };
}
