import { describe, expect, it } from "vitest";
import { ALL, MODEL_LETTERS } from "../letters";
import { bestLetter, pushFrame, SMOOTH_FRAMES } from "./smoothing";

function onlyLetter(letter: string, probability = 1): Float32Array {
  const frame = new Float32Array(MODEL_LETTERS.length).fill((1 - probability) / (MODEL_LETTERS.length - 1));
  frame[MODEL_LETTERS.indexOf(letter)] = probability;
  return frame;
}

describe("model output order", () => {
  it("matches LETTERS in scripts/train_letters.py", () => {
    expect(MODEL_LETTERS.join("")).toBe("abcdefghiklmnopqrstuvwxy");
  });

  it("is every letter except the two that move", () => {
    expect(MODEL_LETTERS).toEqual(ALL.filter((l) => l !== "j" && l !== "z"));
  });
});

describe("pushFrame", () => {
  it("keeps only the newest frames, oldest first", () => {
    let history: Float32Array[] = [];
    for (const letter of "abcd") history = pushFrame(history, onlyLetter(letter), 3);
    expect(history.map((frame) => bestLetter([frame])?.letter)).toEqual(["b", "c", "d"]);
  });

  it("keeps ten frames by default", () => {
    let history: Float32Array[] = [];
    for (let i = 0; i < 15; i += 1) history = pushFrame(history, onlyLetter("a"));
    expect(history).toHaveLength(SMOOTH_FRAMES);
  });

  it("does not change the history it was given", () => {
    const history = [onlyLetter("a")];
    pushFrame(history, onlyLetter("b"));
    expect(history).toHaveLength(1);
  });
});

describe("bestLetter", () => {
  it("is null with no frames", () => {
    expect(bestLetter([])).toBeNull();
  });

  it("averages the frames, so one odd frame does not win", () => {
    const reading = bestLetter([onlyLetter("b"), onlyLetter("b"), onlyLetter("y"), onlyLetter("b")]);
    expect(reading?.letter).toBe("b");
    expect(reading?.probability).toBeCloseTo(0.75);
  });

  it("lets steady weaker votes beat one confident frame", () => {
    expect(bestLetter([onlyLetter("k", 1), onlyLetter("v", 0.6), onlyLetter("v", 0.6)])?.letter).toBe("v");
  });

  it("gives a tie to the earlier letter in the alphabet", () => {
    expect(bestLetter([onlyLetter("a"), onlyLetter("c")])?.letter).toBe("a");
  });

  it("rejects a frame of the wrong length", () => {
    expect(() => bestLetter([new Float32Array(26)])).toThrow("expected 24");
  });
});
