export const ALL = "abcdefghijklmnopqrstuvwxyz".split("");

// NFD splits an accented letter into the plain letter and its mark, so the mark is dropped and the letter kept.
export const speller = (word: string): string[] => [...word.normalize("NFD").toLowerCase()].filter((c) => ALL.includes(c));

export const unique = <T>(items: T[]): T[] => [...new Set(items)];

/* The order the letter model answers in: the 24 letters that hold still, with no J or Z. It must match scripts/train_letters.py. */
export const MODEL_LETTERS: readonly string[] = [..."abcdefghiklmnopqrstuvwxy"];
