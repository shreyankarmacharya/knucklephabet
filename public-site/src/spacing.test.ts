import { describe, expect, it } from "vitest";
import { afterPass, due, pickWarmUp, WARM_MAX, WARM_SIZE } from "./spacing";

describe("afterPass", () => {
  it("makes a first pass 'once' and records the day", () => {
    expect(afterPass(undefined, undefined, "2026-12-16")).toEqual({ mark: "once", day: "2026-12-16", held: false });
  });

  it("holds a pass when the clock was moved back before the first pass's day, as the warm-up does", () => {
    expect(afterPass("once", "2026-12-20", "2026-12-16")).toEqual({ mark: "once", day: null, held: true });
    expect(due({ marks: { b: "once" }, days: { b: "2026-12-20" } }, "b", "2026-12-16")).toBe(false);
  });

  it("holds a second pass on the same day", () => {
    expect(afterPass("once", "2026-12-16", "2026-12-16")).toEqual({ mark: "once", day: null, held: true });
  });

  it("makes a second pass on a later day 'learned'", () => {
    expect(afterPass("once", "2026-12-16", "2026-12-17")).toEqual({ mark: "learned", day: null, held: false });
  });

  it("counts the next pass of a letter with no recorded day", () => {
    expect(afterPass("once", undefined, "2026-12-16")).toEqual({ mark: "learned", day: null, held: false });
  });

  it("keeps a learned letter learned", () => {
    expect(afterPass("learned", "2026-12-16", "2026-12-16").mark).toBe("learned");
  });

  it("never lowers a self-checked letter when the camera passes it", () => {
    expect(afterPass("self", undefined, "2026-12-16")).toEqual({ mark: "self", day: null, held: false });
    expect(afterPass("self", "2026-12-15", "2026-12-16").mark).toBe("self");
  });
});

describe("pickWarmUp", () => {
  const ABC = [..."abcdefghiklmnopqrstuvwxy"];
  const TODAY = "2026-12-17";

  it("finishes the letter it promised to: a second pass from an earlier day comes first", () => {
    const p = { marks: { a: "self", b: "self", c: "self", d: "self", g: "once" } as const, days: { g: "2026-12-16" } };
    expect(pickWarmUp(p, ABC, TODAY)).toContain("g");
    expect(pickWarmUp(p, ABC, TODAY)[0]).toBe("g");
  });

  it("counts a one-pass letter with no recorded day as waiting", () => {
    expect(pickWarmUp({ marks: { a: "self", b: "self", c: "self", d: "self", e: "self", g: "once" } }, ABC, TODAY)[0]).toBe("g");
  });

  it("puts a letter passed once today last, since it cannot count again until tomorrow", () => {
    const p = { marks: { a: "learned", g: "once" } as const, days: { g: TODAY } };
    expect(pickWarmUp(p, ABC, TODAY)).toEqual(["a", "g"]);
  });

  it("grows to fit every waiting letter, up to a limit", () => {
    const marks = Object.fromEntries(ABC.map((l) => [l, "once" as const]));
    const days = Object.fromEntries(ABC.map((l) => [l, "2026-12-16"]));
    expect(pickWarmUp({ marks, days }, ABC, TODAY)).toHaveLength(WARM_MAX);
    const six = Object.fromEntries(ABC.slice(0, 6).map((l) => [l, "once" as const]));
    expect(pickWarmUp({ marks: { ...six, z: "self" }, days }, ABC, TODAY)).toHaveLength(6);
  });

  it("moves through the whole alphabet instead of repeating the same four", () => {
    const marks = Object.fromEntries(ABC.map((l) => [l, "self" as const]));
    const seen: Record<string, number> = {};
    const asked = new Set<string>();
    for (let round = 1; round <= 6; round++) {
      const letters = pickWarmUp({ marks, seen }, ABC, TODAY);
      expect(letters).toHaveLength(WARM_SIZE);
      for (const l of letters) {
        expect(asked.has(l)).toBe(false);
        asked.add(l);
        seen[l] = round;
      }
    }
    expect(asked.size).toBe(ABC.length);
  });

  it("asks self-checked letters before learned ones", () => {
    const p = { marks: { a: "learned", b: "self", c: "learned", d: "learned", e: "learned" } as const, seen: { b: 99 } };
    expect(pickWarmUp(p, ABC, TODAY)[0]).toBe("b");
  });

  it("is empty when nothing has been met", () => {
    expect(pickWarmUp({ marks: {} }, ABC, TODAY)).toEqual([]);
  });
});
