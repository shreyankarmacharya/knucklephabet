import { describe, expect, it } from "vitest";
import { better, empty, merge, migrateOldKey, normalize, OLD_STORAGE_KEY, same, STORAGE_KEY, type Saved } from "./store";

const save = (over: Partial<Saved>): Saved => ({ ...empty(), ...over });

describe("normalize", () => {
  it("loads a save written by the first version of the site", () => {
    const old = { marks: { b: "learned", a: "once" }, name: "Sam", theme: "dark", left: true, setup: true, days: { a: "2026-12-15" }, spacingSeen: true };
    expect(normalize(old)).toEqual({ ...old, born: 0 });
  });

  it("refuses something that is not a save", () => {
    expect(normalize(null)).toBeNull();
    expect(normalize("text")).toBeNull();
    expect(normalize({ marks: {} })).toBeNull();
    expect(normalize({ name: "Sam" })).toBeNull();
  });

  it("drops marks, days and times that do not make sense", () => {
    const raw = { marks: { b: "learned", c: "great", AB: "once", 1: "self" }, name: "Sam", theme: "neon", days: { b: "yesterday", c: "2026-12-15" }, seen: { b: "soon", c: 5 }, at: { name: "x", hand: 3, left: 4 }, born: "new" };
    expect(normalize(raw)).toEqual({ marks: { b: "learned" }, name: "Sam", theme: "system", days: { c: "2026-12-15" }, seen: { c: 5 }, at: { left: 4 }, born: 0 });
  });
});

describe("privacySeen", () => {
  it("is optional, so a save from before the privacy notice still loads without it", () => {
    expect(normalize({ marks: {}, name: "", theme: "system" })).not.toHaveProperty("privacySeen");
  });

  it("is kept when true and dropped for anything else", () => {
    expect(normalize({ marks: {}, name: "", theme: "system", privacySeen: true })?.privacySeen).toBe(true);
    expect(normalize({ marks: {}, name: "", theme: "system", privacySeen: "yes" })).not.toHaveProperty("privacySeen");
  });

  it("stays on once either tab has dismissed the notice", () => {
    expect(merge(save({}), save({ privacySeen: true })).privacySeen).toBe(true);
    expect(merge(save({ privacySeen: true }), save({})).privacySeen).toBe(true);
  });
});

describe("better", () => {
  it("never lets a letter go back down", () => {
    expect(better("learned", "self")).toBe("learned");
    expect(better("self", "once")).toBe("self");
    expect(better(undefined, "once")).toBe("once");
    expect(better("once", undefined)).toBe("once");
  });
});

describe("merge", () => {
  it("keeps marks from both copies, so two tabs saving at once lose nothing", () => {
    const merged = merge(save({ marks: { b: "self" } }), save({ marks: { c: "self" } }));
    expect(merged.marks).toEqual({ b: "self", c: "self" });
  });

  it("keeps the better mark of a letter both copies have", () => {
    expect(merge(save({ marks: { b: "once" } }), save({ marks: { b: "learned" } })).marks.b).toBe("learned");
    expect(merge(save({ marks: { b: "learned" } }), save({ marks: { b: "self" } })).marks.b).toBe("learned");
  });

  it("gives the same answer in either order when every choice has a time, so every tab ends up agreeing", () => {
    const a = save({ marks: { b: "once", c: "self" }, days: { b: "2026-12-16" }, seen: { b: 5 }, spacingSeen: true, name: "Mia", at: { name: 10 } });
    const b = save({ marks: { b: "learned", d: "once" }, days: { b: "2026-12-15", d: "2026-12-16" }, seen: { b: 9, d: 2 }, reminded: true, name: "Joe", left: true, at: { name: 20, left: 3 } });
    expect(same(merge(a, b), merge(b, a))).toBe(true);
    expect(same(merge(merge(a, b), b), merge(a, b))).toBe(true);
  });

  it("keeps the earlier first-pass day and the later practice time", () => {
    const merged = merge(save({ days: { g: "2026-12-16" }, seen: { g: 100 } }), save({ days: { g: "2026-12-15" }, seen: { g: 50 } }));
    expect(merged.days).toEqual({ g: "2026-12-15" });
    expect(merged.seen).toEqual({ g: 100 });
  });

  it("keeps a one-way switch on", () => {
    const merged = merge(save({ setup: true }), save({ reminderOffered: true }));
    expect(merged.setup).toBe(true);
    expect(merged.reminderOffered).toBe(true);
  });

  it("keeps the newer choice of name, hand, theme and camera", () => {
    const saved = save({ name: "Mia", left: false, theme: "dark", nocam: true, at: { name: 5, left: 5, theme: 5, nocam: 5 } });
    const mine = save({ name: "Joe", left: true, theme: "light", nocam: false, at: { name: 9, left: 1, theme: 9, nocam: 1 } });
    const merged = merge(saved, mine);
    expect([merged.name, merged.left, merged.theme, merged.nocam]).toEqual(["Joe", false, "light", true]);
    expect(merged.at).toEqual({ name: 9, left: 5, theme: 9, nocam: 5 });
  });

  it("keeps the saved choice when neither copy is newer", () => {
    expect(merge(save({ name: "Sam", left: true }), save({ name: "", left: false })).name).toBe("Sam");
    expect(merge(save({ name: "Sam", left: true }), save({ name: "", left: false })).left).toBe(true);
  });

  it("lets a record saved after browser data was cleared replace a copy from before", () => {
    const before = save({ born: 100, marks: { m: "self" }, name: "Maya", setup: true });
    const after = save({ born: 500, marks: { b: "self" }, name: "Mia" });
    expect(merge(after, before)).toEqual(after);
    // So does an old save from before birth times, which counts as born at 0.
    expect(merge(after, normalize({ marks: { m: "self" }, name: "Maya", theme: "system" }) as Saved)).toEqual(after);
  });

  it("never lets a copy that was never saved wipe out a saved record", () => {
    // A tab that noticed the clear holds an empty copy with no birth time. What a newer tab saved survives it.
    const saved = save({ born: 500, marks: { b: "self", i: "once" }, name: "Mia", setup: true, nocam: true, at: { name: 9, nocam: 9 } });
    expect(merge(saved, empty())).toEqual(saved);
    // A first visit's progress joins the saved record instead of starting another.
    const mine = save({ marks: { l: "once" } });
    expect(merge(saved, mine).marks).toEqual({ b: "self", i: "once", l: "once" });
    expect(merge(saved, mine).born).toBe(500);
  });

  it("merges an older record written over a newer one, so nothing is lost", () => {
    // Only a tab still running the earlier version writes without reading first. Every tab then settles on its record.
    const merged = merge(save({ born: 0, marks: { a: "once" } }), save({ born: 500, marks: { b: "self" } }));
    expect(merged.marks).toEqual({ a: "once", b: "self" });
    expect(merged.born).toBe(0);
  });
});

describe("migrateOldKey", () => {
  const fake = (start: Record<string, string>) => {
    const data = new Map(Object.entries(start));
    const writes: string[] = [];
    return {
      data,
      writes,
      getItem: (k: string) => data.get(k) ?? null,
      setItem: (k: string, v: string) => {
        writes.push(k);
        data.set(k, v);
      },
      removeItem: (k: string) => void data.delete(k),
    };
  };

  it("moves the old value to the new key and deletes the old key", () => {
    const store = fake({ [OLD_STORAGE_KEY]: '{"marks":{"b":"learned"}}' });
    migrateOldKey(store);
    expect(store.data.get(STORAGE_KEY)).toBe('{"marks":{"b":"learned"}}');
    expect(store.data.has(OLD_STORAGE_KEY)).toBe(false);
  });

  it("keeps the new key and leaves the old one alone when both exist", () => {
    const store = fake({ [OLD_STORAGE_KEY]: "old", [STORAGE_KEY]: "new" });
    migrateOldKey(store);
    expect(store.data.get(STORAGE_KEY)).toBe("new");
    expect(store.data.get(OLD_STORAGE_KEY)).toBe("old");
  });

  it("writes nothing when neither key exists", () => {
    const store = fake({});
    migrateOldKey(store);
    expect(store.writes).toEqual([]);
    expect(store.data.size).toBe(0);
  });

  it("does not throw when storage is blocked", () => {
    const blocked = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {},
      removeItem: () => {},
    };
    expect(() => migrateOldKey(blocked)).not.toThrow();
  });
});
