/// <reference types="node" />
// Replays saved takes through the subject tracker. The takes live outside the repo, so this is skipped where they are
// missing. Only these participants are read: p4, p6 and p9 are held out and are never opened.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { Hand, SigningHand } from "./hands";
import { handSize, SEARCHING, trackSubject, type SubjectState } from "./subject";

const DIR = join(homedir(), "Datasets", "own-recordings");
const ALLOWED = ["p1", "p3", "p5", "p7", "p8", "p10", "p11", "p12", "p13", "p14"];

interface Take {
  signingHand: SigningHand;
  frames: { hands: Hand[] }[];
}

const wrist = (hand: Hand) => hand.landmarks[0];

describe.skipIf(!existsSync(DIR))("replaying saved takes", () => {
  const files = existsSync(DIR) ? readdirSync(DIR).filter((f) => f.endsWith(".json") && ALLOWED.includes(f.split("_")[0])) : [];

  it("reads only the allowed participants", () => {
    expect(files.length).toBeGreaterThan(0);
    expect(files.some((f) => ["p4", "p6", "p9"].includes(f.split("_")[0]))).toBe(false);
  });

  it("never jumps to another hand", () => {
    let frames = 0;
    let twoHand = 0;
    let differsFromOldRule = 0;
    let oneHandNoSubject = 0;

    for (const file of files) {
      const take = JSON.parse(readFileSync(join(DIR, file), "utf8")) as Take;
      const label = take.signingHand === "right" ? "Right" : "Left";
      let state: SubjectState = SEARCHING;
      let before: { x: number; y: number; size: number } | null = null;

      for (const { hands } of take.frames) {
        frames++;
        const wasSearching = state.phase === "searching";
        const step = trackSubject(state, hands, take.signingHand);
        state = step.state;
        const subject = step.hand;

        if (hands.length === 1 && !subject) oneHandNoSubject++;
        if (hands.length >= 2) twoHand++;

        if (subject) {
          expect(hands).toContain(subject);
          // A new lock goes to the signing side's hand whenever there is one.
          if (wasSearching && hands.some((h) => h.handedness === label)) expect(subject.handedness).toBe(label);
          // Following it never moves more than one hand-size between frames.
          if (before) {
            const moved = Math.hypot(wrist(subject)[0] - before.x, wrist(subject)[1] - before.y);
            expect(moved, file).toBeLessThanOrEqual(before.size + 1e-9);
          }
          // The old rule took the highest score of the signing side, or the first hand.
          const side = hands.filter((h) => h.handedness === label);
          const old = side.length ? side.reduce((a, b) => (b.score > a.score ? b : a)) : hands[0];
          if (hands.length >= 2 && subject !== old) differsFromOldRule++;
          before = { x: wrist(subject)[0], y: wrist(subject)[1], size: handSize(subject) };
        } else if (state.phase === "searching") {
          before = null;
        }
      }
    }

    // Reported so a change to the rules shows up as a change in these numbers.
    console.info(`replayed ${files.length} takes, ${frames} frames: ${twoHand} with two hands or more, the subject differs from the old rule in ${differsFromOldRule}, no subject with one hand in view in ${oneHandNoSubject}`);
    expect(frames).toBeGreaterThan(0);
  });
});
