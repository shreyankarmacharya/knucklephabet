import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { learn, S } from "./progress";

/* There is no browser storage here, so progress lives only in S, which is what learn() changes. */
describe("learn", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 11, 16, 10));
    S.marks = {};
    S.days = {};
  });
  afterEach(() => vi.useRealTimers());

  it("makes a first pass 'once' and notes the day", () => {
    expect(learn("b", "pass")).toBe(false);
    expect(S.marks.b).toBe("once");
    expect(S.days?.b).toBe("2026-12-16");
    expect(S.seen?.b).toBe(Date.now());
  });

  it("holds a second pass on the same day", () => {
    learn("b", "pass");
    expect(learn("b", "pass")).toBe(true);
    expect(S.marks.b).toBe("once");
  });

  it("makes a second pass on a later day 'learned'", () => {
    learn("b", "pass");
    vi.setSystemTime(new Date(2026, 11, 17, 10));
    expect(learn("b", "pass")).toBe(false);
    expect(S.marks.b).toBe("learned");
  });

  it("never lowers a learned letter when the learner marks it", () => {
    S.marks.b = "learned";
    learn("b", "self");
    expect(S.marks.b).toBe("learned");
  });

  it("counts a letter drawn in the air as the learner's own mark, even from a pass", () => {
    expect(learn("j", "pass")).toBe(false);
    expect(S.marks.j).toBe("self");
    expect(S.days?.j).toBeUndefined();
  });
});
