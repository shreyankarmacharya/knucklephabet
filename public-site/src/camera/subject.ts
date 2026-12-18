// Picks which hand in the picture is the learner's, and keeps following that one, so a second person's hand
// (or the learner's other hand) in view never gets read as the letter.
import type { Hand, SigningHand } from "./hands";

/** Frames in a row with no match before the lock is given up. */
export const LOST_AFTER = 15;
/** How much a locked hand's size may change from one frame to the next, as a fraction. */
export const MAX_SIZE_CHANGE = 0.3;
/** Frames a let-go hand is passed over after Reset hand, about 5 seconds at 30 frames a second. */
export const IGNORE_FOR = 150;

/** A hand Reset hand let go of: followed like a lock, so it can be passed over while it moves. */
interface Ignored {
  wrist: [number, number];
  size: number;
  missed: number;
  /** Frames left before it may be picked again. */
  left: number;
}

export type SubjectState =
  | { phase: "searching"; ignored?: Ignored }
  | { phase: "locked"; wrist: [number, number]; size: number; missed: number };

export const SEARCHING: SubjectState = { phase: "searching" };

export interface Tracked {
  state: SubjectState;
  /** The learner's hand in this frame, or null when there is none. */
  hand: Hand | null;
}

/** Wrist (point 0) to the base of the middle finger (point 9), the same size the model's features use. */
export function handSize(hand: Hand): number {
  const [wrist, base] = [hand.landmarks[0], hand.landmarks[9]];
  return Math.hypot(base[0] - wrist[0], base[1] - wrist[1], base[2] - wrist[2]);
}

const wristOf = (hand: Hand): [number, number] => [hand.landmarks[0][0], hand.landmarks[0][1]];

function lockOn(hand: Hand): Tracked {
  return { state: { phase: "locked", wrist: wristOf(hand), size: handSize(hand), missed: 0 }, hand };
}

/** The biggest hand with the signing side's label. A lone hand with the other label is still taken, as it always was. */
function findSubject(hands: Hand[], side: SigningHand): Hand | null {
  const label = side === "right" ? "Right" : "Left";
  let best: Hand | null = null;
  for (const hand of hands) {
    if (hand.handedness === label && (best === null || handSize(hand) > handSize(best))) best = hand;
  }
  return best ?? (hands.length === 1 ? hands[0] : null);
}

/** The hand near the last wrist, within one hand-size and about the same size, closest first. */
function nearest(hands: Hand[], wrist: [number, number], size: number): Hand | null {
  let best: Hand | null = null;
  let bestDistance = Infinity;
  for (const hand of hands) {
    const [x, y] = wristOf(hand);
    const distance = Math.hypot(x - wrist[0], y - wrist[1]);
    const change = size > 0 ? Math.abs(handSize(hand) / size - 1) : Infinity;
    if (distance <= size && change < MAX_SIZE_CHANGE && distance < bestDistance) {
      best = hand;
      bestDistance = distance;
    }
  }
  return best;
}

/**
 * Reset hand. Picking again at once would take the same hand straight back whenever it is still the biggest in view,
 * which is the usual case: the learner's own hand is on the mouse. So the hand let go of is passed over until it
 * leaves the picture or IGNORE_FOR frames go by, and another hand can be picked.
 */
export function release(state: SubjectState): SubjectState {
  if (state.phase !== "locked") return SEARCHING;
  return { phase: "searching", ignored: { wrist: state.wrist, size: state.size, missed: 0, left: IGNORE_FOR } };
}

/**
 * One frame of following. While searching it locks onto the biggest hand of the signing side. Once locked it only
 * accepts a hand that is near the last wrist, within one hand-size, and about the same size. A bigger or closer
 * stranger's hand that fails those tests is ignored, and after LOST_AFTER frames without a match it searches again.
 */
export function trackSubject(previous: SubjectState, hands: Hand[], side: SigningHand): Tracked {
  if (previous.phase === "searching") {
    const { ignored } = previous;
    if (!ignored) {
      const found = findSubject(hands, side);
      return found ? lockOn(found) : { state: previous, hand: null };
    }
    const passed = nearest(hands, ignored.wrist, ignored.size);
    const found = findSubject(
      hands.filter((hand) => hand !== passed),
      side,
    );
    if (found) return lockOn(found);
    const missed = passed ? 0 : ignored.missed + 1;
    const left = ignored.left - 1;
    if (missed >= LOST_AFTER || left <= 0) return { state: SEARCHING, hand: null };
    const [wrist, size] = passed ? [wristOf(passed), handSize(passed)] : [ignored.wrist, ignored.size];
    return { state: { phase: "searching", ignored: { wrist, size, missed, left } }, hand: null };
  }

  const best = nearest(hands, previous.wrist, previous.size);
  if (best) return lockOn(best);

  const missed = previous.missed + 1;
  if (missed >= LOST_AFTER) return { state: SEARCHING, hand: null };
  return { state: { ...previous, missed }, hand: null };
}
