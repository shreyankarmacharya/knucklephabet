import { ALL, speller, unique } from "./letters";

/* The longest name the lesson columns are built for. */
export const MAX = 10;

export const nameLetters = (raw: string): string[] => speller(raw).slice(0, MAX);

/* Say what the name box changed or left out, instead of dropping it silently. */
export function nameNote(raw: string): string {
  if (!raw.trim()) return "";
  const letters = speller(raw);
  if (!letters.length) return "Only the letters A to Z can be fingerspelled here. Try your name written in those letters.";
  const text = raw.normalize("NFD");
  const lost = unique([...text].filter((c) => /[\p{L}\p{N}]/u.test(c) && !ALL.includes(c.toLowerCase())));
  const notes: string[] = [];
  if (/\p{M}/u.test(text)) notes.push("Accent marks are left off.");
  if (lost.length) notes.push(`Left out: ${lost.join(" ")}. Only A to Z can be fingerspelled here.`);
  if (letters.length > MAX) notes.push(`Showing the first ${MAX} letters.`);
  return notes.join(" ");
}

/* Double letters: the same letter twice in a row is one step: a still letter is held once with a
   small bounce or slide, and J and Z are drawn twice. A longer run is split
   into pairs, so three in a row is a double and then a single, and nothing is ever called double that is not. */

/** The place each letter takes once doubles are paired up: A, N, N, A gives 0, 1, 1, 2, and A, A, A gives 0, 0, 1. */
export const slots = (word: string[]): number[] => {
  let k = -1;
  let filled = 0;
  return word.map((l, i) => {
    if (l === word[i - 1] && filled === 1) filled = 2;
    else {
      k++;
      filled = 1;
    }
    return k;
  });
};

/** One letter for each place: a double is signed once. */
export const collapse = (word: string[]): string[] => {
  const place = slots(word);
  return word.filter((_, i) => place[i] !== place[i - 1]);
};

export const isDouble = (word: string[], k: number): boolean => slots(word).filter((x) => x === k).length > 1;

/* A name lesson or quiz carries its own letters in the address, as "name-mia", so going Back, a new tab or another tab
   choosing a different name can never change which name a screen is about. Plain "name" is the older form. */
export const NAME_SET = "name";
export const nameSet = (letters: string[]): string => `${NAME_SET}-${letters.join("")}`;
export const isNameSet = (set: string): boolean => set === NAME_SET || set.startsWith(NAME_SET + "-");
/** The letters a name set carries, or null for the older plain form, which means the saved name. */
export const setName = (set: string): string[] | null => (set.startsWith(NAME_SET + "-") ? nameLetters(fromAddress(set.slice(NAME_SET.length + 1))) : null);

/* The browser escapes anything typed into the address that is not plain ASCII, so Zoë arrives as Zo%C3%AB. Read the
   letters from what was typed, never from the escape codes. Each run of escapes is read on its own, and only a broken
   part of one is dropped, so a stray % or a cut-off escape never takes the good letters with it. */
export function fromAddress(part: string): string {
  return part.replace(/(?:%[0-9a-f]{2})+/gi, (run) => {
    const bytes = (run.match(/%[0-9a-f]{2}/gi) ?? []).map((code) => parseInt(code.slice(1), 16));
    return new TextDecoder().decode(new Uint8Array(bytes)).replaceAll("\uFFFD", "");
  });
}
