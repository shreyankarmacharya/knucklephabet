import { describe, expect, it } from "vitest";
import { spellableWords, unlockedBy } from "./words";

const met = (letters: string) => (l: string) => letters.includes(l);

describe("spellableWords", () => {
  it("offers only words made of letters already met", () => {
    const words = spellableWords(met("labw"));
    expect(words).toContain("lab");
    expect(words).toContain("wall");
    expect(words).not.toContain("cat");
  });

  it("offers nothing before any letter is met", () => {
    expect(spellableWords(met(""))).toEqual([]);
  });
});

describe("unlockedBy", () => {
  it("offers words that use the new group and nothing unmet outside it", () => {
    const words = unlockedBy("l", met("ab"));
    expect(words.length).toBeGreaterThan(0);
    for (const w of words) {
      expect([...w].every((c) => "abl".includes(c))).toBe(true);
      expect(w).toContain("l");
    }
  });

  it("gives at most three, longest first", () => {
    const words = unlockedBy("l", met("abdeghinoprstuwy"));
    expect(words.length).toBeLessThanOrEqual(3);
    for (let i = 1; i < words.length; i++) expect(words[i - 1].length).toBeGreaterThanOrEqual(words[i].length);
  });

  it("skips words that need no new letter", () => {
    expect(unlockedBy("l", met("lab"))).not.toContain("lab");
  });
});
