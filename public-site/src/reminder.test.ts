import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { eventTimes, lastDay, pad2, reminderFile, timeExists } from "./reminder";

describe("pad2", () => {
  it("pads to two digits", () => {
    expect(pad2(5)).toBe("05");
    expect(pad2(12)).toBe("12");
  });
});

describe("reminderFile", () => {
  const start = new Date(2026, 11, 17, 9, 5);
  const file = reminderFile(start, "https://example.org/", new Date("2026-12-16T10:20:30.456Z"), "fixed-id");
  const lines = file.split("\r\n");

  it("is a calendar file with one event", () => {
    expect(lines[0]).toBe("BEGIN:VCALENDAR");
    expect(lines.filter((l) => l === "BEGIN:VEVENT")).toHaveLength(1);
    expect(lines.at(-2)).toBe("END:VCALENDAR");
    expect(file.endsWith("\r\n")).toBe(true);
  });

  it("starts at the chosen time and lasts 15 minutes", () => {
    expect(lines).toContain("DTSTART:20261217T090500");
    expect(lines).toContain("DTEND:20261217T092000");
  });

  it("stamps when it was made, without punctuation", () => {
    expect(lines).toContain("DTSTAMP:20261216T102030Z");
  });

  it("is the same event when the same reminder is downloaded twice, and another for another time", () => {
    const uid = (file: string) => file.split("\r\n").find((l) => l.startsWith("UID:"));
    const once = reminderFile(start, "u", new Date(2026, 11, 16, 10, 0));
    expect(uid(once)).toBe("UID:warmup-20261217T090500@knucklephabet");
    expect(uid(reminderFile(start, "u", new Date(2026, 11, 16, 10, 1)))).toBe(uid(once));
    expect(uid(reminderFile(new Date(2026, 11, 17, 9, 6), "u"))).not.toBe(uid(once));
  });

  it("carries the page address and a stable id", () => {
    expect(lines).toContain("URL:https://example.org/");
    expect(lines).toContain("UID:fixed-id@knucklephabet");
  });

  it("rolls the end over midnight", () => {
    const late = reminderFile(new Date(2026, 11, 17, 23, 50), "u", new Date(), "x").split("\r\n");
    expect(late).toContain("DTEND:20261218T000500");
  });

  it("refuses a time a calendar file cannot hold, instead of writing NaN", () => {
    expect(() => reminderFile(new Date(Number.NaN), "u")).toThrow(RangeError);
    expect(() => reminderFile(new Date(275760, 8, 13, 0, 0), "u")).toThrow(RangeError);
    expect(() => reminderFile(new Date(9999, 11, 31, 23, 50), "u")).toThrow(RangeError);
    expect(eventTimes(new Date(9999, 11, 31, 23, 40)).end).toBe("99991231T235500");
  });
});

describe("lastDay", () => {
  it("is a year ahead, so the date box refuses a six-digit year", () => {
    expect(lastDay(new Date(2026, 11, 16, 18, 30))).toEqual(new Date(2027, 11, 16));
    expect(lastDay(new Date(2028, 1, 29))).toEqual(new Date(2029, 2, 1));
  });
});

/* Clock changes: the zone is set for the whole test file, so the dates below mean what the learner would pick in New York. */
describe("across a clock change", () => {
  beforeAll(() => {
    vi.stubEnv("TZ", "America/New_York");
  });
  afterAll(() => {
    vi.unstubAllEnvs();
  });

  it("ends after it starts when the hour repeats in the autumn", () => {
    const lines = reminderFile(new Date(2027, 10, 7, 1, 55), "u", new Date(), "x").split("\r\n");
    expect(lines).toContain("DTSTART:20271107T015500");
    expect(lines).toContain("DTEND:20271107T021000");
  });

  it("never ends inside the skipped spring hour, where the form itself refuses a time", () => {
    expect(eventTimes(new Date(2027, 2, 14, 1, 55))).toEqual({ start: "20270314T015500", end: "20270314T031000" });
    expect(eventTimes(new Date(2027, 2, 14, 1, 45))).toEqual({ start: "20270314T014500", end: "20270314T030000" });
    expect(eventTimes(new Date(2027, 2, 14, 1, 44)).end).toBe("20270314T015900");
    expect(eventTimes(new Date(2027, 2, 14, 3, 0)).end).toBe("20270314T031500");
  });

  it("knows the skipped spring hour does not exist", () => {
    expect(timeExists(2027, 3, 14, 2, 30)).toBe(false);
    expect(timeExists(2027, 3, 14, 3, 30)).toBe(true);
    expect(timeExists(2027, 11, 7, 1, 55)).toBe(true);
  });

  it("accepts an ordinary time", () => {
    expect(timeExists(2026, 12, 17, 9, 5)).toBe(true);
  });
});
