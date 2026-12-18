import { describe, expect, it } from "vitest";
import type { Hand, Point } from "./hands";
import { chooseHand } from "./hands";
import { handSize, IGNORE_FOR, LOST_AFTER, release, SEARCHING, trackSubject, type SubjectState } from "./subject";

/** A hand with its wrist at (x, y) and a hand-size of `size`. */
const hand = (x: number, y: number, size: number, handedness: Hand["handedness"] = "Right", score = 0.9): Hand => {
  const landmarks: Point[] = Array.from({ length: 21 }, () => [x, y, 0]);
  landmarks[9] = [x + size, y, 0];
  return { handedness, score, landmarks };
};

const run = (frames: Hand[][], side: "right" | "left" = "right", from: SubjectState = SEARCHING) => {
  let state = from;
  return frames.map((hands) => {
    const step = trackSubject(state, hands, side);
    state = step.state;
    return step;
  });
};

describe("searching", () => {
  it("locks onto the biggest hand of the signing side", () => {
    const small = hand(0.2, 0.5, 0.1);
    const big = hand(0.6, 0.5, 0.2);
    expect(run([[small, big]])[0].hand).toBe(big);
  });

  it("ignores a bigger hand of the other side", () => {
    const mine = hand(0.2, 0.5, 0.1, "Right");
    const stranger = hand(0.6, 0.5, 0.3, "Left");
    expect(run([[stranger, mine]])[0].hand).toBe(mine);
  });

  it("uses the left label for a left signing hand", () => {
    const mine = hand(0.2, 0.5, 0.1, "Left");
    expect(run([[hand(0.6, 0.5, 0.3, "Right"), mine]], "left")[0].hand).toBe(mine);
  });

  it("takes a lone hand with the other label, as the old rule did", () => {
    const lone = hand(0.4, 0.5, 0.1, "Left");
    expect(run([[lone]], "right")[0].hand).toBe(lone);
  });

  it("does not guess between two hands that are both the other side", () => {
    expect(run([[hand(0.2, 0.5, 0.1, "Left"), hand(0.6, 0.5, 0.1, "Left")]], "right")[0].hand).toBeNull();
  });

  it("stays searching when there is no hand", () => {
    const step = run([[]])[0];
    expect(step.hand).toBeNull();
    expect(step.state.phase).toBe("searching");
  });
});

describe("locked", () => {
  it("keeps following its own hand when a bigger stranger's hand appears", () => {
    const mine = hand(0.3, 0.5, 0.1);
    const stranger = hand(0.7, 0.5, 0.25);
    const [first, second, third] = run([[mine], [hand(0.31, 0.5, 0.1), stranger], [hand(0.32, 0.5, 0.1), stranger]]);
    expect(first.hand).toBe(mine);
    expect(second.hand?.landmarks[0][0]).toBeCloseTo(0.31);
    expect(third.hand?.landmarks[0][0]).toBeCloseTo(0.32);
  });

  it("does not jump to a stranger's hand when its own hand leaves", () => {
    const frames = [[hand(0.3, 0.5, 0.1)], [hand(0.7, 0.5, 0.1, "Right", 0.99)]];
    const steps = run(frames);
    expect(steps[1].hand).toBeNull();
  });

  it("accepts a hand exactly one hand-size away, and not beyond it", () => {
    const start = run([[hand(0.3, 0.5, 0.1)]])[0].state;
    expect(run([[hand(0.4, 0.5, 0.1)]], "right", start)[0].hand).not.toBeNull();
    expect(run([[hand(0.4001, 0.5, 0.1)]], "right", start)[0].hand).toBeNull();
  });

  it("accepts a size change under 30% and rejects 30% or more", () => {
    const start = run([[hand(0.3, 0.5, 0.1)]])[0].state;
    expect(run([[hand(0.3, 0.5, 0.129)]], "right", start)[0].hand).not.toBeNull();
    expect(run([[hand(0.3, 0.5, 0.071)]], "right", start)[0].hand).not.toBeNull();
    expect(run([[hand(0.3, 0.5, 0.14)]], "right", start)[0].hand).toBeNull();
    expect(run([[hand(0.3, 0.5, 0.07)]], "right", start)[0].hand).toBeNull();
  });

  it("takes the closest of the hands that qualify", () => {
    const start = run([[hand(0.3, 0.5, 0.1)]])[0].state;
    const near = hand(0.32, 0.5, 0.1);
    const farther = hand(0.37, 0.5, 0.1);
    expect(run([[farther, near]], "right", start)[0].hand).toBe(near);
  });

  it("ignores the label once locked", () => {
    const start = run([[hand(0.3, 0.5, 0.1, "Right")]])[0].state;
    const flipped = hand(0.31, 0.5, 0.1, "Left");
    expect(run([[flipped]], "right", start)[0].hand).toBe(flipped);
  });

  it("follows a hand that drifts a little each frame", () => {
    const frames = Array.from({ length: 40 }, (_, i) => [hand(0.2 + i * 0.01, 0.5, 0.1), hand(0.9, 0.2, 0.12, "Left")]);
    const steps = run(frames);
    expect(steps.every((step, i) => step.hand?.landmarks[0][0] === frames[i][0].landmarks[0][0])).toBe(true);
  });
});

describe("lost", () => {
  const gone = (n: number): Hand[][] => Array.from({ length: n }, () => []);

  it("holds the lock through short gaps", () => {
    const steps = run([[hand(0.3, 0.5, 0.1)], ...gone(LOST_AFTER - 1), [hand(0.3, 0.5, 0.1)]]);
    expect(steps[LOST_AFTER - 1].state.phase).toBe("locked");
    expect(steps[LOST_AFTER].hand).not.toBeNull();
  });

  it("goes back to searching after 15 frames in a row with no match", () => {
    const steps = run([[hand(0.3, 0.5, 0.1)], ...gone(LOST_AFTER)]);
    expect(steps[LOST_AFTER - 1].state.phase).toBe("locked");
    expect(steps[LOST_AFTER].state.phase).toBe("searching");
  });

  it("counts only frames in a row, so a match resets the count", () => {
    const mine = hand(0.3, 0.5, 0.1);
    const steps = run([[mine], ...gone(10), [mine], ...gone(10)]);
    expect(steps[steps.length - 1].state.phase).toBe("locked");
  });

  it("counts frames with only a stranger's hand as no match", () => {
    const stranger = hand(0.8, 0.5, 0.1);
    const steps = run([[hand(0.2, 0.5, 0.1)], ...Array.from({ length: LOST_AFTER }, () => [stranger])]);
    expect(steps[LOST_AFTER].state.phase).toBe("searching");
    expect(steps.slice(1).every((step) => step.hand === null)).toBe(true);
  });

  it("can lock again, onto a new hand, once searching", () => {
    const next = hand(0.8, 0.5, 0.1);
    const steps = run([[hand(0.2, 0.5, 0.1)], ...gone(LOST_AFTER), [next]]);
    expect(steps[LOST_AFTER + 1].hand).toBe(next);
  });
});

describe("one hand in view", () => {
  it("gives the same hand the old rule gave, frame after frame", () => {
    const frames = Array.from({ length: 30 }, (_, i) => [hand(0.2 + i * 0.01, 0.4 + i * 0.002, 0.1 + (i % 3) * 0.004)]);
    const steps = run(frames);
    frames.forEach((hands, i) => {
      const subject = steps[i].hand;
      expect(subject).not.toBeNull();
      expect(chooseHand(subject ? [subject] : [], "right")).toEqual(chooseHand(hands, "right"));
    });
  });
});

describe("reset hand", () => {
  // Locked onto someone else's big hand, which happened in a real test.
  const bigHand = hand(0.6, 0.5, 0.2);
  const locked = run([[bigHand]])[0].state;

  it("does not take the same hand straight back when it is the only one in view", () => {
    const steps = run([[bigHand], [hand(0.61, 0.5, 0.2)], [hand(0.62, 0.51, 0.2)]], "right", release(locked));
    expect(steps.every((step) => step.hand === null)).toBe(true);
    expect(steps[2].state.phase).toBe("searching");
  });

  it("picks the other person's hand once it appears, even though it is smaller", () => {
    const mine = hand(0.25, 0.5, 0.1);
    const steps = run([[bigHand], [bigHand, mine]], "right", release(locked));
    expect(steps[0].hand).toBeNull();
    expect(steps[1].hand).toBe(mine);
    // And from then on it follows the new hand, not the bigger one.
    const next = trackSubject(steps[1].state, [hand(0.61, 0.5, 0.2), hand(0.26, 0.5, 0.1)], "right");
    expect(next.hand?.landmarks[0][0]).toBeCloseTo(0.26);
  });

  it("keeps passing over the let-go hand while it moves", () => {
    const moving = Array.from({ length: 10 }, (_, i) => [hand(0.6 + i * 0.02, 0.5, 0.2)]);
    const steps = run(moving, "right", release(locked));
    expect(steps.every((step) => step.hand === null)).toBe(true);
  });

  it("may pick the let-go hand again once it has left the picture", () => {
    const away = Array.from({ length: LOST_AFTER }, () => [] as Hand[]);
    const steps = run([...away, [bigHand]], "right", release(locked));
    expect(steps.at(-1)?.hand).toBe(bigHand);
  });

  it("may pick it again after IGNORE_FOR frames, so someone alone is not left without a hand", () => {
    const frames = Array.from({ length: IGNORE_FOR + 1 }, () => [bigHand]);
    const steps = run(frames, "right", release(locked));
    expect(steps[IGNORE_FOR - 2].hand).toBeNull();
    expect(steps.at(-1)?.hand).toBe(bigHand);
  });

  it("just searches when nothing was locked", () => {
    expect(release(SEARCHING)).toEqual(SEARCHING);
  });
});

describe("handSize", () => {
  it("is the wrist to middle-finger-base distance", () => {
    expect(handSize(hand(0.1, 0.1, 0.25))).toBeCloseTo(0.25);
  });
});
