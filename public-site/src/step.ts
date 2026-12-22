/* The letter being checked (T) and the quiz it belongs to (Q). The camera, the pretend buttons and the learner's own
   mark all end up here, and each change redraws the screen. */
import { announcer } from "./announce";
import { LEARN_HOLD_MS, QUIZ_HOLD_MS } from "./camera/hold";
import { learn } from "./progress";
import { paint, setAim } from "./router";
import { screen } from "./screen";
import { rivalOf, U } from "./view";

export interface Target {
  letter: string | null;
  mode: "study" | "quiz";
  state: "idle" | "holding" | "passed" | "missed" | "stuck";
  read: string | null;
  misses: number;
  timer: number;
  /** Which step this is: a quiz and its place, or a lesson page. Everything below starts over when it changes. */
  key: string;
  /** The learner asked to see the drawing. */
  peek: boolean;
  /** The last try was a miss, so a hint may show. */
  missed: boolean;
  /** "self" when the learner marked it, not the camera. */
  by: "self" | null;
}

export interface Quiz {
  key: string;
  order: string[];
  i: number;
  skipped: string[];
  /** The learner pressed Start. Until then the quiz shows its opening screen and reads nothing. */
  begun?: boolean;
  /** How each place in the order ended. A letter that appears twice in a name has two places. */
  how: Record<number, "pass" | "self" | "skip">;
  /** Each quiz is new, even for the same letters, so nothing from an earlier one (a shown drawing, a miss) carries into it. */
  id: number;
}

export const HOLD: Record<Target["mode"], number> = { study: LEARN_HOLD_MS, quiz: QUIZ_HOLD_MS };
export const T: Target = { letter: null, mode: "study", state: "idle", read: null, misses: 0, timer: 0, key: "", peek: false, missed: false, by: null };

/* The letter the camera passed last, until the hand is seen to leave it (camera/attempt.ts). */
export let stillUp: string | null = null;
export const setStillUp = (letter: string | null) => {
  stillUp = letter;
};

/** Announces what the checking saw, for screen readers. */
export const say = announcer("say");

/** Points the checking at a letter. A new `key` is a new step, so everything about the last one starts over. */
export function target(letter: string, mode: Target["mode"], key: string) {
  if (T.key === key && T.letter === letter && T.mode === mode) return;
  clearTimeout(T.timer);
  Object.assign(T, { letter, mode, key, state: "idle", read: null, misses: 0, peek: false, missed: false, by: null });
}

/** No letter is being checked, and the next one starts fresh. */
export function untarget() {
  clearTimeout(T.timer);
  T.letter = null;
  T.key = "";
}

/** The step key for the lesson or look-alike page on screen. */
export const studyKey = () => "s:" + location.hash;

/** The pretend "I signed it" button: a hold that passes once it has lasted long enough. */
export function sign() {
  const letter = T.letter;
  T.by = null;
  T.missed = false;
  if (T.state !== "idle" || !letter) return;
  T.state = "holding";
  T.read = T.mode === "study" ? letter : null;
  paint();
  T.timer = window.setTimeout(() => finishPass(letter), HOLD[T.mode]);
}

/** The letter was held long enough, by the pretend button or by the camera. */
export function finishPass(letter: string) {
  T.state = "passed";
  T.by = null;
  if (T.mode === "quiz") {
    if (learn(letter, "pass")) screen.heldNow.add(letter);
    if (Q) Q.how[Q.i] = "pass";
  }
  say("The tool read " + U(letter));
  setAim('[data-k="next"]');
  paint();
}

/** `seen` is the wrong letter the camera really read. The pretend button picks the usual look-alike. */
export function misread(seen?: string) {
  if (T.state === "passed" || !T.letter) return;
  clearTimeout(T.timer);
  const other = seen ?? rivalOf(T.letter) ?? (T.letter === "s" ? "e" : "s");
  T.missed = true;
  if (T.mode === "study") {
    T.state = "idle";
    T.read = other;
    say("The tool read " + U(other));
  } else {
    T.misses++;
    T.state = T.misses >= 2 ? "stuck" : "missed";
    T.read = other;
    // A letter practised on its own has nothing to skip to.
    say(T.state === "stuck" ? "Compare the shapes, then decide" : Q?.key.startsWith("letter:") ? "No match yet. Try again" : "No match yet. Try again or skip");
  }
  paint();
}

export function again() {
  clearTimeout(T.timer);
  Object.assign(T, { state: "idle", read: null, peek: false, missed: false });
  paint();
}

/** The learner marks the letter themselves: "Mine matches the drawing", or "I drew it" for a letter drawn in the air. */
export function selfCheck() {
  if (!T.letter || T.state === "passed") return;
  learn(T.letter, "self");
  if (Q && T.mode === "quiz") Q.how[Q.i] = "self";
  T.state = "passed";
  T.by = "self";
  setAim('[data-k="next"]');
  paint();
}

/** What the camera area says about the current reading. */
export function caption(): string {
  const letter = T.letter ?? "";
  const hidden = T.mode === "quiz";
  if (T.state === "idle" && letter && stillUp === letter) return `Lower your hand, then sign ${U(letter)} again`;
  return T.state === "passed"
    ? `The tool read <b>${U(letter)}</b>`
    : T.state === "stuck" || T.state === "missed"
      ? "Checking paused"
      : hidden
        ? T.state === "holding"
          ? "Hold it there"
          : "Reading hidden until you pass"
        : T.read
          ? `The tool read <b>${U(T.read)}</b>`
          : "Show your hand";
}

/** Updates the caption in place, so a changing reading does not redraw the whole screen. */
export function refreshCaption() {
  const el = document.querySelector("figure.mirror figcaption");
  if (el) el.innerHTML = caption();
}

/* ---- A quiz is a queue of letters, asked one at a time ---- */
export let Q: Quiz | null = null;
export const setQ = (q: Quiz | null) => {
  Q = q;
};
let quizzes = 0;
/** A new quiz over `order`, asked in that order. */
export const newQuiz = (key: string, order: string[]): Quiz => ({ key, order: [...order], i: 0, skipped: [], how: {}, id: ++quizzes });
/** The step key of the quiz place on screen. */
const quizKey = (q: Quiz) => `q${q.id}:${q.i}`;

/** The quiz for `key`, made if this is a new one, and the checking pointed at its current letter. Asked in order when
 *  `inOrder`, as a name is; otherwise in a fixed rotation, which keeps screenshots repeatable while still not matching
 *  study order. */
export function quiz(key: string, letters: string[], inOrder: boolean): Quiz {
  if (!Q || Q.key !== key) {
    const order = [...letters];
    if (!inOrder && order.length > 1) order.push(...order.splice(0, 1));
    Q = newQuiz(key, order);
  }
  const letter: string | undefined = Q.order[Q.i];
  if (letter) target(letter, "quiz", quizKey(Q));
  return Q;
}

export function onward(skip: boolean) {
  if (!Q) return;
  // A pretend hold still running must not give credit to a letter that was just skipped.
  clearTimeout(T.timer);
  if (skip) {
    Q.skipped.push(Q.order[Q.i]);
    Q.how[Q.i] = "skip";
  }
  Q.i++;
  untarget();
  say("");
  paint();
}
