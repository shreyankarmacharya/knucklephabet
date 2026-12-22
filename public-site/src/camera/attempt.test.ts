import { describe, expect, it } from "vitest";
import { begin, CLEAR_MS, START, step, WRONG_MS, type Attempt, type Event, type Reading } from "./attempt";
import { QUIZ_HOLD_MS } from "./hold";

/** Feeds readings 100 ms apart, as the screen would apply them, and returns the events in order. */
function run(letters: readonly (string | null)[], mode: Reading["mode"] = "quiz", target = "a", from: Attempt = START) {
  let attempt = from;
  let holding = false;
  const events: { at: number; event: Event }[] = [];
  for (const [i, letter] of letters.entries()) {
    const now = i * 100;
    const next = step(attempt, { letter, target, mode, holdMs: QUIZ_HOLD_MS, holding, now });
    attempt = next.attempt;
    if (next.event?.kind === "hold") holding = true;
    if (next.event?.kind === "release" || next.event?.kind === "pass" || next.event?.kind === "miss") holding = false;
    if (next.event) events.push({ at: now, event: next.event });
  }
  return events;
}

describe("step", () => {
  it("shows a hold at the first matching reading and passes after the hold time", () => {
    expect(run(Array<string>(21).fill("a"))).toEqual([
      { at: 0, event: { kind: "hold" } },
      { at: QUIZ_HOLD_MS, event: { kind: "pass" } },
    ]);
  });

  it("releases a hold the camera started once the letter is lost", () => {
    const events = run(["a", "a", null, null, null]);
    expect(events.map((e) => e.event?.kind)).toEqual(["hold", "release"]);
  });

  it("never releases a hold the camera did not start", () => {
    const next = step(START, { letter: null, target: "a", mode: "quiz", holdMs: QUIZ_HOLD_MS, holding: true, now: 0 });
    expect(next.event).toBeNull();
  });

  it("counts a steady wrong letter as a miss in a quiz", () => {
    const steps = WRONG_MS / 100 + 1;
    const events = run(Array<string>(steps).fill("e"));
    expect(events).toEqual([{ at: WRONG_MS, event: { kind: "miss", letter: "e" } }]);
  });

  it("starts the wrong-letter clock again when the wrong letter changes", () => {
    const letters = [...Array<string>(30).fill("e"), ...Array<string>(30).fill("s")];
    expect(run(letters)).toEqual([]);
  });

  it("never counts a wrong letter as a miss while studying", () => {
    expect(run(Array<string>(60).fill("e"), "study")).toEqual([]);
  });

  it("forgets the wrong letter when no hand is read", () => {
    const letters = [...Array<string>(30).fill("e"), null, ...Array<string>(30).fill("e")];
    expect(run(letters)).toEqual([]);
  });
});

describe("a new try at the letter just passed", () => {
  const again = () => begin("a", "a");
  const kinds = (letters: readonly (string | null)[], mode: Reading["mode"] = "quiz") =>
    run(letters, mode, "a", again()).map((e) => e.event?.kind);

  it("never starts a hold while the hand stays in the letter", () => {
    expect(run(Array<string>(60).fill("a"), "study", "a", again())).toEqual([]);
  });

  it("does not count one flickering reading as the hand leaving", () => {
    const flicker = [null, "a", "a", "a", "a", "s", "a", "a", "a", "a"];
    expect(kinds([...flicker, ...flicker, ...flicker])).toEqual([]);
  });

  it("starts a hold once the hand has been away for a steady moment, with no hand or another letter", () => {
    for (const away of [null, "s"]) {
      const letters = [...Array<string>(3).fill("a"), ...Array<string | null>(CLEAR_MS / 100 + 1).fill(away), ...Array<string>(21).fill("a")];
      const events = run(letters, "study", "a", again());
      expect(events.map((e) => e.event?.kind)).toEqual(["clear", "hold", "pass"]);
      expect(events[0].at).toBe(300 + CLEAR_MS);
    }
  });

  it("is not cleared by two readings either side of a stalled camera", () => {
    const read = (attempt: Attempt, now: number) => step(attempt, { letter: null, target: "a", mode: "study", holdMs: QUIZ_HOLD_MS, holding: false, now });
    const first = read(again(), 0);
    const late = read(first.attempt, 1000);
    expect(late.event).toBeNull();
    expect(late.attempt.clearing).toEqual({ since: 1000, last: 1000 });
  });

  it("leaves a try at another letter, or with nothing passed, as it was", () => {
    expect(begin("b", "a")).toBe(START);
    expect(begin("a", null)).toBe(START);
    expect(run(["b"], "study", "b", begin("b", "a"))).toEqual([{ at: 0, event: { kind: "hold" } }]);
  });
});
