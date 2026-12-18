import { describe, expect, it } from "vitest";
import { START, step, WRONG_MS, type Attempt, type Event, type Reading } from "./attempt";
import { QUIZ_HOLD_MS } from "./hold";

/** Feeds readings 100 ms apart, as the screen would apply them, and returns the events in order. */
function run(letters: readonly (string | null)[], mode: Reading["mode"] = "quiz", target = "a") {
  let attempt: Attempt = START;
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
