import type { Mark } from "./store";

export const today = (): string => new Date().toLocaleDateString("en-CA");

export interface Pass {
  mark: Mark;
  /* The day to record, when this pass is the first one. */
  day: string | null;
  /* A second pass on the same day does not count yet. */
  held: boolean;
}

/* A second pass only makes a letter "learned" on a later day. Passing twice in one sitting feels like learning but sticks less.
   A letter with no recorded day was first passed on an earlier visit, so its next pass counts. */
export function afterPass(mark: Mark | undefined, passedOn: string | undefined, now: string): Pass {
  // Not yet a later day. A first-pass day after today only happens when the clock was moved back, and still is not a later day.
  if (mark === "once" && passedOn !== undefined && passedOn >= now) return { mark: "once", day: null, held: true };
  // A letter the learner already checked themselves counts as known. A pass must never turn that back into "one pass".
  if (mark === "self") return { mark: "self", day: null, held: false };
  const next: Mark = mark === "once" || mark === "learned" ? "learned" : "once";
  return { mark: next, day: next === "once" ? now : null, held: false };
}

export interface Progress {
  marks: Readonly<Record<string, Mark>>;
  days?: Readonly<Record<string, string>>;
  seen?: Readonly<Record<string, number>>;
}

/** Most warm-ups ask this many letters. */
export const WARM_SIZE = 4;
/** A warm-up grows to fit letters waiting for their second pass, up to this many, so "the warm-up next time finishes the job" holds. */
export const WARM_MAX = 8;

/** A letter with one pass, made on an earlier day, so its next pass counts. A letter with no recorded day was passed on an earlier visit. */
export const due = (p: Progress, letter: string, now: string): boolean => p.marks[letter] === "once" && (!p.days?.[letter] || p.days[letter] < now);

/**
 * The letters for a warm-up, from `letters` already met: first those waiting for a second pass on a later day, then
 * self-checked ones, then learned ones, and last a letter passed once today, which cannot count again until tomorrow.
 * Within each group the one practised longest ago comes first, so warm-ups move through everything the learner knows.
 */
export function pickWarmUp(p: Progress, letters: readonly string[], now: string): string[] {
  const group = (l: string) => (due(p, l, now) ? 0 : p.marks[l] === "self" ? 1 : p.marks[l] === "learned" ? 2 : 3);
  const order = letters
    .filter((l) => p.marks[l])
    .sort((a, b) => group(a) - group(b) || (p.seen?.[a] ?? 0) - (p.seen?.[b] ?? 0) || letters.indexOf(a) - letters.indexOf(b));
  const waiting = order.filter((l) => group(l) === 0).length;
  return order.slice(0, Math.max(WARM_SIZE, Math.min(waiting, WARM_MAX)));
}
