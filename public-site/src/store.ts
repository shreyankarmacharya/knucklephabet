/* What the learner's progress looks like in localStorage, and how two copies of it are combined.
   Every tab of the site keeps its own copy, and the browser keeps only the last write. So a copy is never
   written over another: the two are merged field by field. A letter keeps its best mark, a switch that only
   ever turns on stays on, and a choice (name, hand, theme, camera) keeps whichever was made last. */

/* How well a letter is known: one quiz pass, two on different days, or marked by the learner. */
export type Mark = "once" | "learned" | "self";
export type Theme = "system" | "light" | "dark";
/** Settings where the newest choice wins. */
export type Choice = "name" | "theme" | "left" | "nocam";

/* Everything kept in localStorage. Every field added since the first version is optional, so old saves still load. */
export interface Saved {
  marks: Record<string, Mark>;
  name: string;
  theme: Theme;
  left?: boolean;
  setup?: boolean;
  nocam?: boolean;
  /** The day of a letter's first quiz pass, so a second pass on the same day can be told apart. */
  days?: Record<string, string>;
  /** When each letter was last practised, in ms since 1970, so warm-ups rotate. */
  seen?: Record<string, number>;
  spacingSeen?: boolean;
  reminderOffered?: boolean;
  reminded?: boolean;
  /** The visitor has seen the privacy notice, so it is not shown again. */
  privacySeen?: boolean;
  /** When each choice was last made, so the newest wins when two copies are merged. */
  at?: Partial<Record<Choice, number>>;
  /** When this record was first saved, in ms since 1970. Saves from before the field existed count as born at 0. A copy
   *  that was never saved has none. Once browser data is cleared and progress is saved again, the new record is born
   *  later than any copy an open tab still holds from before, and that copy gives way instead of bringing old progress back. */
  born?: number;
}

const RANK: Record<Mark, number> = { once: 1, self: 2, learned: 3 };
const THEMES: readonly Theme[] = ["system", "light", "dark"];
const CHOICES: readonly Choice[] = ["name", "theme", "left", "nocam"];
const FLAGS = ["setup", "spacingSeen", "reminderOffered", "reminded", "privacySeen"] as const;
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const LETTER = /^[a-z]$/;

export const isMark = (value: unknown): value is Mark => typeof value === "string" && value in RANK;
/** The better of two marks: a letter never goes back down. */
export const better = (a: Mark | undefined, b: Mark | undefined): Mark | undefined => (!a ? b : !b ? a : RANK[a] >= RANK[b] ? a : b);

export const empty = (): Saved => ({ marks: {}, name: "", theme: "system" });

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

function entries<T>(value: unknown, keep: (key: string, item: unknown) => item is T): Record<string, T> {
  const out: Record<string, T> = {};
  if (!isRecord(value)) return out;
  for (const [key, item] of Object.entries(value)) if (keep(key, item)) out[key] = item;
  return out;
}

/** A saved copy in the shape the site expects, with anything malformed dropped. Null when it is not a save at all. */
export function normalize(raw: unknown): Saved | null {
  if (!isRecord(raw) || !isRecord(raw.marks) || typeof raw.name !== "string") return null;
  const out: Saved = {
    marks: entries(raw.marks, (key, item): item is Mark => LETTER.test(key) && isMark(item)),
    name: raw.name,
    theme: THEMES.find((t) => t === raw.theme) ?? "system",
  };
  if (typeof raw.left === "boolean") out.left = raw.left;
  if (typeof raw.nocam === "boolean") out.nocam = raw.nocam;
  for (const flag of FLAGS) if (raw[flag] === true) out[flag] = true;
  const days = entries(raw.days, (key, item): item is string => LETTER.test(key) && typeof item === "string" && DAY.test(item));
  if (Object.keys(days).length) out.days = days;
  const seen = entries(raw.seen, (key, item): item is number => LETTER.test(key) && finite(item));
  if (Object.keys(seen).length) out.seen = seen;
  const at = entries(raw.at, (key, item): item is number => (CHOICES as readonly string[]).includes(key) && finite(item));
  if (Object.keys(at).length) out.at = at;
  out.born = finite(raw.born) ? raw.born : 0;
  return out;
}

export const copy = (s: Saved): Saved => JSON.parse(JSON.stringify(s)) as Saved;

/** True when two copies hold the same progress and settings. */
export const same = (a: Saved, b: Saved): boolean => JSON.stringify(sorted(a)) === JSON.stringify(sorted(b));
function sorted(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sorted);
  if (!isRecord(value)) return value;
  return Object.fromEntries(
    Object.keys(value)
      .filter((key) => value[key] !== undefined)
      .sort()
      .map((key) => [key, sorted(value[key])]),
  );
}

/**
 * The saved copy and this tab's copy, combined. Nothing either holds is lost: a letter keeps its better mark, the
 * earlier first-pass day and the later practice time; a one-way switch stays on; each choice keeps the newer one, and the
 * saved one when neither is newer.
 *
 * The one exception: a saved record born later than this tab's is what was saved after browser data was cleared, and it
 * replaces this tab's copy whole. A copy never saved, a first visit or one that noticed the clear, has no birth time, so
 * it always merges and can never wipe out what another tab saved. A saved record born earlier than this tab's can only
 * have been written by a tab that does not read before it writes, the earlier version of the site, so the two merge.
 */
export function merge(saved: Saved, mine: Saved): Saved {
  if (saved.born !== undefined && mine.born !== undefined && saved.born > mine.born) return copy(saved);
  const out: Saved = { ...copy(saved), marks: {} };
  if (out.born === undefined && mine.born !== undefined) out.born = mine.born;
  for (const letter of new Set([...Object.keys(saved.marks), ...Object.keys(mine.marks)])) {
    const mark = better(saved.marks[letter], mine.marks[letter]);
    if (mark) out.marks[letter] = mark;
  }
  const days: Record<string, string> = { ...saved.days };
  for (const [letter, day] of Object.entries(mine.days ?? {})) if (!days[letter] || day < days[letter]) days[letter] = day;
  if (Object.keys(days).length) out.days = days;
  const seen: Record<string, number> = { ...saved.seen };
  for (const [letter, time] of Object.entries(mine.seen ?? {})) seen[letter] = Math.max(seen[letter] ?? 0, time);
  if (Object.keys(seen).length) out.seen = seen;
  for (const flag of FLAGS) if (saved[flag] || mine[flag]) out[flag] = true;
  const at: Partial<Record<Choice, number>> = { ...saved.at };
  for (const choice of CHOICES) {
    const mineAt = mine.at?.[choice] ?? 0;
    if (mineAt <= (saved.at?.[choice] ?? 0)) continue;
    at[choice] = mineAt;
    if (choice === "name") out.name = mine.name;
    else if (choice === "theme") out.theme = mine.theme;
    else if (choice === "left") out.left = mine.left;
    else out.nocam = mine.nocam;
  }
  if (Object.keys(at).length) out.at = at;
  return out;
}

/** Where the learner's progress lives in localStorage. */
export const STORAGE_KEY = "knucklephabet";
/** The key early testers' progress was saved under, before the site had its own name. */
export const OLD_STORAGE_KEY = "ft-mock-your-name-2";

type KeyStore = Pick<Storage, "getItem" | "setItem" | "removeItem">;

/** Moves progress saved under the old key to the new one. If the new key already exists it wins and the old one is left alone.
 *  Storage can be blocked, so a failure here is ignored: the site then starts from nothing, as it would anyway. */
export function migrateOldKey(storage: KeyStore): void {
  try {
    if (storage.getItem(STORAGE_KEY) !== null) return;
    const old = storage.getItem(OLD_STORAGE_KEY);
    if (old === null) return;
    storage.setItem(STORAGE_KEY, old);
    storage.removeItem(OLD_STORAGE_KEY);
  } catch {}
}
