import { describe, expect, it } from "vitest";
import { EMPTY_HOLD, QUIZ_HOLD_MS, updateHold, type Hold } from "./hold";

/** Feeds readings 100 ms apart and returns the time the hold completed, or null. */
function run(readings: readonly (string | null)[], target = "a"): number | null {
  let hold: Hold = EMPTY_HOLD;
  for (const [i, letter] of readings.entries()) {
    const step = updateHold(hold, letter, target, i * 100);
    if (step.done) return i * 100;
    hold = step.hold;
  }
  return null;
}

describe("updateHold", () => {
  it("succeeds once the target has been read for the hold time", () => {
    expect(run(Array<string>(21).fill("a"))).toBe(QUIZ_HOLD_MS);
  });

  it("is not done before the hold time", () => {
    expect(run(Array<string>(QUIZ_HOLD_MS / 100).fill("a"))).toBeNull();
  });

  it("forgives one flickering reading without restarting the clock", () => {
    expect(run(["a", "a", "s", "a", "a", "a", ...Array<string>(16).fill("a")])).toBe(QUIZ_HOLD_MS);
  });

  it("forgives one reading with no hand", () => {
    expect(run(["a", "a", null, "a", "a", "a", ...Array<string>(16).fill("a")])).toBe(QUIZ_HOLD_MS);
  });

  it("resets after two wrong readings in a row", () => {
    // The run restarts at 400 ms, so it completes 2000 ms later.
    expect(run(["a", "a", "s", "s", "a", "a", "a", "a", "a", ...Array<string>(16).fill("a")])).toBe(400 + QUIZ_HOLD_MS);
  });

  it("allows a second flicker once the run has recovered", () => {
    expect(run(["a", "s", "a", "s", ...Array<string>(17).fill("a")])).toBe(QUIZ_HOLD_MS);
  });

  it("never scores across a stalled stream, a lost hand or a changed sign", () => {
    for (const interruption of [null, "b", "stall"]) {
      let hold = EMPTY_HOLD;
      for (let t = 0; t <= 2000; t += 100) {
        const interrupted = t >= 1200 && t < 1600;
        if (interrupted && interruption === "stall") continue;
        const result = updateHold(hold, interrupted ? interruption : "a", "a", t);
        expect(result.done).toBe(false);
        hold = result.hold;
      }
    }
  });

  it("does not start a run on a wrong letter", () => {
    expect(updateHold(EMPTY_HOLD, "s", "a", 0).hold).toEqual(EMPTY_HOLD);
  });
});
