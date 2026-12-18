import { describe, expect, it } from "vitest";
import { speller } from "./letters";
import { collapse, fromAddress, isDouble, isNameSet, MAX, nameLetters, nameNote, nameSet, setName, slots } from "./names";

describe("speller", () => {
  it("keeps the plain letter when a name has an accent", () => {
    expect(speller("María").join("")).toBe("maria");
    expect(speller("Zoë").join("")).toBe("zoe");
    expect(speller("Nguyễn").join("")).toBe("nguyen");
  });

  it("drops spaces, hyphens and apostrophes", () => {
    expect(speller("Mary-Ann O'Neil").join("")).toBe("maryannoneil");
  });

  it("drops characters that are not A to Z", () => {
    expect(speller("李明123")).toEqual([]);
    expect(speller("Bjørn").join("")).toBe("bjrn");
  });
});

describe("nameLetters", () => {
  it("cuts a long name to the limit", () => {
    expect(nameLetters("Christopher").join("")).toBe("christophe");
    expect(nameLetters("Christopher")).toHaveLength(MAX);
  });
});

describe("nameNote", () => {
  it("says nothing for a blank box or a plain name", () => {
    expect(nameNote("")).toBe("");
    expect(nameNote("   ")).toBe("");
    expect(nameNote("Anna")).toBe("");
  });

  it("says nothing about punctuation, which is not signed", () => {
    expect(nameNote("Mary-Ann")).toBe("");
    expect(nameNote("D'Angelo")).toBe("");
  });

  it("says when accent marks are left off", () => {
    expect(nameNote("José")).toBe("Accent marks are left off.");
  });

  it("names the characters that were left out", () => {
    expect(nameNote("Straße")).toBe("Left out: ß. Only A to Z can be fingerspelled here.");
    expect(nameNote("Ma1ria")).toBe("Left out: 1. Only A to Z can be fingerspelled here.");
  });

  it("says when a name is cut to the limit", () => {
    expect(nameNote("Christopher")).toBe("Showing the first 10 letters.");
    expect(nameNote("Alexandria")).toBe("");
  });

  it("explains a name with no A to Z letters at all", () => {
    expect(nameNote("李明")).toMatch(/^Only the letters A to Z/);
    expect(nameNote("123")).toMatch(/^Only the letters A to Z/);
  });

  it("joins more than one note", () => {
    expect(nameNote("Renée-Christopher")).toBe("Accent marks are left off. Showing the first 10 letters.");
  });
});

describe("double letters", () => {
  const anna = ["a", "n", "n", "a"];

  it("counts a doubled letter once", () => {
    expect(collapse(anna)).toEqual(["a", "n", "a"]);
  });

  it("gives each letter the place it takes after collapsing", () => {
    expect(slots(anna)).toEqual([0, 1, 1, 2]);
    expect(slots([])).toEqual([]);
  });

  it("finds the places that are doubled", () => {
    expect(isDouble(anna, 1)).toBe(true);
    expect(isDouble(anna, 0)).toBe(false);
    expect(isDouble(anna, 2)).toBe(false);
  });

  it("calls only the pair double when the same letter also appears alone", () => {
    const bobby = [..."bobby"];
    expect(collapse(bobby)).toEqual([..."boby"]);
    expect([0, 1, 2, 3].map((k) => isDouble(bobby, k))).toEqual([false, false, true, false]);
    const aabba = [..."aabba"];
    expect(collapse(aabba)).toEqual([..."aba"]);
    expect([0, 1, 2].map((k) => isDouble(aabba, k))).toEqual([true, true, false]);
  });

  it("splits a run of three or more into pairs, so a triple is a double and a single", () => {
    expect(slots([..."aaa"])).toEqual([0, 0, 1]);
    expect(collapse([..."aaa"])).toEqual(["a", "a"]);
    expect([0, 1].map((k) => isDouble([..."aaa"], k))).toEqual([true, false]);
    expect(slots([..."aaaa"])).toEqual([0, 0, 1, 1]);
    expect(slots([..."zaaab"])).toEqual([0, 1, 1, 2, 3]);
  });
});

describe("names in the address", () => {
  it("carries the letters, so a screen never depends on the saved name", () => {
    expect(nameSet([..."mia"])).toBe("name-mia");
    expect(setName("name-mia")).toEqual([..."mia"]);
    expect(isNameSet("name-mia")).toBe(true);
  });

  it("treats the older plain form as the saved name", () => {
    expect(isNameSet("name")).toBe(true);
    expect(setName("name")).toBeNull();
  });

  it("is not confused with a lesson number, and cleans letters typed into the address by hand", () => {
    expect(isNameSet("3")).toBe(false);
    expect(setName("name-Zo%C3%AB")).toEqual([..."zoe"]);
    expect(setName("name-%F0%9F%91%8D")).toEqual([]);
    expect(setName("name-%E0%A4")).toEqual([]);
    expect(setName("name-")).toEqual([]);
    expect(setName("name-abcdefghijklmnop")).toHaveLength(MAX);
  });
});

describe("fromAddress", () => {
  it("reads what was typed, not the escape codes", () => {
    expect(fromAddress("Zo%C3%AB")).toBe("Zoë");
    expect(nameLetters(fromAddress("Zo%C3%AB")).join("")).toBe("zoe");
    expect(nameLetters(fromAddress("%F0%9F%91%8D"))).toEqual([]);
  });

  it("never reads letters out of a broken escape", () => {
    expect(fromAddress("100%")).toBe("100%");
    expect(fromAddress("Zo%C3")).toBe("Zo");
  });

  it("keeps the good letters when something else in the address is broken", () => {
    expect(nameLetters(fromAddress("Zo%C3%AB%")).join("")).toBe("zoe");
    expect(nameLetters(fromAddress("Jos%C3%A9%")).join("")).toBe("jose");
    expect(nameLetters(fromAddress("Zo%C3%AB%C3")).join("")).toBe("zoe");
    expect(nameLetters(fromAddress("%ZZMia%C3%A9")).join("")).toBe("zzmiae");
    expect(fromAddress("Zo%C3%AB%C3")).toBe("Zoë");
    expect(fromAddress("a%2Fb%23c")).toBe("a/b#c");
  });
});
