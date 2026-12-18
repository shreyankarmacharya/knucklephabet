/* The learner's saved progress, shared by every tab of the site, and what it says about each letter.
   Each tab keeps a copy in S. A change is never written over what another tab saved: it is made to the newest saved copy,
   merged with this tab's, and written back. When another tab saves, this one merges that in, and writes the result back
   if it held something the other did not, which happens when two tabs save in the same instant and the browser keeps one. */
import { D } from "./data";
import { ALL } from "./letters";
import { afterPass, today } from "./spacing";
import { copy, empty, merge, migrateOldKey, normalize, same, STORAGE_KEY, type Mark, type Saved } from "./store";

export const KEY = STORAGE_KEY;
export const S: Saved = empty();

/* Whether the browser is actually keeping what we save. Private windows and full storage refuse writes, and the page must not claim otherwise. */
export const storage = { ok: true };

type Read = { ok: false } | { ok: true; raw: string | null; value: Saved | null };
function read(): Read {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw === null) return { ok: true, raw, value: null };
    let parsed: unknown = null;
    try {
      parsed = JSON.parse(raw);
    } catch {}
    return { ok: true, raw, value: normalize(parsed) };
  } catch {
    return { ok: false };
  }
}

/* Saves a copy. The first time a copy is saved it is given its birth time, and only then, so a copy that could not be
   saved still counts as never saved, and merges with whatever is saved later instead of giving way to it. */
function write(value: Saved, born = value.born ?? Date.now()) {
  try {
    localStorage.setItem(KEY, JSON.stringify({ ...value, born }));
  } catch {
    storage.ok = false;
    return;
  }
  value.born = born;
  storage.ok = true;
}

function adopt(next: Saved) {
  for (const key of Object.keys(S)) delete (S as unknown as Record<string, unknown>)[key];
  Object.assign(S, copy(next));
}

/* A copy with a birth time was saved. If nothing is saved now, browser data was cleared, and the tab starts again from
   nothing, as a copy never saved, so its old progress never comes back and it merges with whatever is saved next. */
const cleared = () => S.born !== undefined;

/** The newest saved copy merged with this tab's, or what this tab should hold now if browser data was cleared. */
function current(): Saved {
  const now = read();
  if (!now.ok) return copy(S);
  if (now.raw === null) return cleared() ? empty() : copy(S);
  // An unreadable copy cannot be merged, so this tab's own replaces it.
  return now.value ? merge(now.value, S) : copy(S);
}

/** Makes a change to the saved progress, and saves it. Every change to S goes through here, so no tab's progress is written over. */
export function update(change: (s: Saved) => void) {
  const next = current();
  change(next);
  adopt(next);
  write(S);
}

/** Replaces the saved progress outright, for a fresh start. It is born after every copy before it, so other tabs give up what they held. */
export function replace(next: Saved) {
  const saved = read();
  const last = Math.max(S.born ?? 0, (saved.ok && saved.value?.born) || 0);
  adopt(next);
  // Born only once it is saved: a copy the browser refused to keep must not count as cleared when nothing is found later.
  delete S.born;
  write(S, Math.max(Date.now(), last + 1));
}

/* Another tab saved, or browser data was cleared. Takes in the change without redrawing: the screen this tab is on stays
   as it is until the learner does something, so another tab can never pull a lesson, a quiz or a half-typed name away. */
export function sync(): boolean {
  const now = read();
  if (!now.ok) return false;
  let next: Saved;
  if (now.raw === null) {
    if (!cleared()) return false;
    next = empty();
  } else if (!now.value) return false;
  else {
    next = merge(now.value, S);
    if (!same(next, now.value)) write(next);
  }
  if (same(next, S)) return false;
  adopt(next);
  return true;
}

/* Whether saving still works. Checked on every move between screens, so the warning shows before the learner relies on
   it, and when saving works again, what could not be saved before is saved now. */
export function checkSaving() {
  try {
    localStorage.setItem(KEY + "-probe", "1");
    localStorage.removeItem(KEY + "-probe");
  } catch {
    storage.ok = false;
    return;
  }
  if (!storage.ok) update(() => {});
}

/* Read before any other module reads progress. Testers who saved under the old key keep it. */
if (!import.meta.env.SSR) {
  try {
    migrateOldKey(localStorage);
  } catch {}
  const first = read();
  if (first.ok && first.value) adopt(first.value);
  checkSaving();
}

/** Calls `changed` when another tab saved or browser data was cleared, at the moments a tab takes that in. */
export function watchOtherTabs(changed: () => void) {
  const remote = () => {
    if (sync()) changed();
  };
  addEventListener("storage", (e) => {
    // A null key means another tab cleared all of the site's storage.
    if (e.key === KEY || e.key === null) remote();
  });
  addEventListener("pageshow", (e) => {
    if (e.persisted) remote();
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) remote();
  });
}

/* ---- What the progress says about each letter. Marks: "once" (one quiz pass), "learned" (two), "self" (self-checked) ---- */
/* Only the 24 still letters count: J and Z are drawn in the air, and the totals say "of 24". */
export const STILL = ALL.filter((l) => !D.MOTION[l]);
export const RETURNING: Record<string, Mark> = { b: "learned", l: "learned", w: "learned", a: "once", i: "once" };
export const known = (l: string) => S.marks[l] === "learned" || S.marks[l] === "self";
export const tried = (l: string) => !!S.marks[l];
export const count = () => STILL.filter(known).length;
export const met = () => STILL.filter(tried).length;
export const started = () => Object.keys(S.marks).length > 0;
/** The first lesson with a letter not yet met, or -1 when every letter has been. */
export const nextLesson = () => D.LESSONS.findIndex((g) => [...g].some((l) => !tried(l)));
export const lessonOf = (l: string) => D.LESSONS.findIndex((g) => g.includes(l));

/** Notes when a letter was last practised, so warm-ups can rotate through what the learner knows. */
const practised = (s: Saved, letter: string) => {
  s.seen = { ...s.seen, [letter]: Date.now() };
};

/** Records a quiz pass or the learner's own mark. Nothing the learner does can lower what they already have. A pass only
 *  makes a letter "learned" on a later day than its first (spacing.ts), so a second pass the same day is held: the
 *  result is true then, and the letter waits for another day. Letters drawn in the air are always the learner's mark. */
export function learn(letter: string, how: "pass" | "self"): boolean {
  let held = false;
  update((s) => {
    practised(s, letter);
    if (how === "self" || D.MOTION[letter]) {
      if (s.marks[letter] !== "learned") s.marks[letter] = "self";
      return;
    }
    const pass = afterPass(s.marks[letter], s.days?.[letter], today());
    held = pass.held;
    if (held) return;
    s.marks[letter] = pass.mark;
    if (pass.day) s.days = { ...s.days, [letter]: pass.day };
  });
  return held;
}
