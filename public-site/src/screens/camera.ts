/* The camera's place on a lesson or quiz: the live picture, or an honest account of why there is none. Also what the
   camera's readings and buttons do. */
import { begin, START, step, type Attempt } from "../camera/attempt";
import type { Reading } from "../camera/smoothing";
import { failedHeading } from "../camera/problems";
import { cameraView, live, onLiveChange, onLiveReading, pretend, pretending, resetHand, REAL, turnOff, turnOn, type Pretend } from "../live";
import { update } from "../progress";
import { paint, setAim } from "../router";
import { screen } from "../screen";
import { again, caption, finishPass, HOLD, misread, refreshCaption, say, setStillUp, stillUp, T } from "../step";
import { esc, hard, phone, TOOLS, U } from "../view";

/* After the camera turns on or off, focus lands on what the camera area now says. */
const CAM_SPOT = ".cam-state h2, figure.mirror";
export const goOn = `<button class="btn line" data-do="nocam">Continue without the camera</button>`;
const stateBox = (title: string, text: string, buttons = "", cls = "") =>
  `<div class="cam-state${cls ? " " + cls : ""}"><h2>${title}</h2><p>${text}</p>${buttons ? `<div class="row">${buttons}</div>` : ""}</div>`;
export const nohandTips = `<div class="nohand"><b>I can't see your hand</b><ul><li>Hold it up near your shoulder.</li><li>Face a light, so it falls on your hand.</li><li>A plain wall behind you helps.</li></ul></div>`;

/** Turns the camera on or off by the learner's choice, which also sets how the next visit starts. */
function chooseCamera(on: boolean) {
  screen.camOff = !on;
  update((s) => {
    s.nocam = !on;
    s.at = { ...s.at, nocam: Date.now() };
    if (!on) s.setup = true;
  });
}

/** Why there is no picture, as a box with the ways forward, or "" when the camera is running. */
export function unavailable() {
  // The camera starts from a click on every visit. Some browsers ask again each time, and a prompt that appears out of nowhere gets denied.
  const view = cameraView();
  if (!phone() && !screen.camOff && view === "off")
    return stateBox("Ready when you are", "Turn on the camera to practise. Your browser may ask for permission, and your video stays on this device.", `<button class="btn" data-do="camgo">Turn on the camera</button>${goOn}`);
  if (view === "loading")
    return stateBox("Getting the hand reader ready", "This takes a few seconds the first time. You can keep reading while you wait.", `<button class="btn line" data-do="nocam">Turn the camera off</button>`);
  if (view === "failed")
    return stateBox(
      failedHeading(live.message),
      `Something stopped the camera or the hand reader. Try again, or carry on without it.<span class="detail">${esc(live.message)}</span>`,
      `<button class="btn" data-do="camretry">Try again</button>${goOn}`,
    );
  if (view === "blocked")
    return stateBox(
      "The camera is blocked",
      "Open your browser's site settings, usually the icon beside the address, and set Camera to Allow. Then try again.",
      `<button class="btn" data-do="camretry">I've allowed it, try again</button>${goOn}`,
    );
  if (view === "none") return stateBox("No camera found", "Plug one in, or open this page on a laptop with a webcam.", `<button class="btn" data-do="camretry">Check again</button>${goOn}`);
  return "";
}

/** The live picture, its controls, the hold bar and the caption. */
function mirror(cls: string, tips: string, text: string) {
  const pretendButtons = TOOLS
    ? `<button data-do="sign" data-k="sign">Pretend I signed it</button><button data-do="misread" data-k="misread">Pretend it misread</button>`
    : "";
  return `<figure class="mirror live ${cls}" data-state="${T.state}">
    <div class="view">
      <div class="live-slot"></div>${tips}
      <button class="cam-reset" data-do="resethand">Reset hand</button><button class="cam-off" data-do="nocam">Turn the camera off</button>
      <div class="sim">${pretendButtons}</div>
    </div>
    <div class="hold" style="--ms:${HOLD[T.mode]}ms"><i></i></div>
    <figcaption>${text}</figcaption>
  </figure>`;
}

/** The camera area: the picture when the camera runs, or why it does not. */
export function cam(cls = "") {
  const off = unavailable();
  if (off) return off;
  const passed = T.state === "passed";
  const noHand = live.nohand && !passed;
  const text = noHand
    ? "Looking for your hand"
    : passed && T.by === "self"
      ? "Marked by you"
      : live.searching && !passed
        ? live.picking
          ? "Show the hand you want to use"
          : "Show your hand"
        : caption();
  return mirror(cls, noHand ? nohandTips : "", text);
}

/* With the camera off by choice. Once the letter has passed, by the learner's mark or by the camera before it was turned
   off, the box says which instead of asking for it. */
export const camOffBox = (quiz: boolean) =>
  stateBox(
    "Camera off",
    T.state === "passed"
      ? T.by === "self"
        ? `You marked ${U(T.letter ?? "")} yourself.`
        : `The camera already read ${U(T.letter ?? "")}.`
      : quiz
        ? "Make the letter from memory, then check yourself against the drawing."
        : "Make the letter, compare it with the drawing, then mark it yourself.",
    `<button class="btn line" data-do="camon">Turn the camera on</button>`,
    "off",
  );

/* Short fixes shown after a miss. P and Q are the letters the camera reads worst, and both come from something the
   learner can change. C and E are look-alikes, so they get a fix too. */
const HINTS: Record<string, string> = {
  c: "Curve your fingers together in one smooth arc, as if holding a cup, and leave a gap above your thumb.",
  e: "Rest your fingertips on your thumb, with the thumb tucked underneath.",
  p: "Tip K forward until your middle finger points down. Fold only your ring and little fingers.",
  q: "Only your index finger and thumb point down. Keep your middle finger folded.",
};

export const hintHtml = (l: string) => {
  const text = HINTS[l] ?? (hard(l) ? `The camera often struggles with ${U(l)}. Compare with the drawing and decide.` : "");
  return text ? `<p class="hint" role="status">${text}</p>` : "";
};

export const laptopNote = () => `<p class="laptop-note">Checking with your camera needs a laptop or desktop. For now, compare the drawing with your own hand.</p>`;

/* ---- Readings become a held letter, and a steady wrong letter becomes a miss (camera/attempt.ts) ---- */
let attempt: Attempt = START;
let attemptKey = "";
const resetHold = () => {
  attempt = START;
  // The next reading begins a new try, even at the same step, so a retry in place waits for the hand to leave too.
  attemptKey = "";
};
/** For the test rig: the wrong letter being waited on. */
export const waitingOn = () => attempt.wrong;

/* A hold, or a steady wrong letter, belongs to the camera that was watching it. When that camera stops, so do they. */
function dropHold() {
  const holding = T.state === "holding";
  clearTimeout(T.timer);
  resetHold();
  if (holding) T.state = "idle";
}

function handIsSeen() {
  screen.handSeen = true;
  say("I can see your hand.");
  setAim('[data-do="setup-done"]');
  paint();
}

export function onReading(reading: Pick<Reading, "letter"> | null, now: number) {
  const letter = reading ? reading.letter : null;
  if (letter && screen.setupStep === 1 && !screen.handSeen && document.querySelector(".setup")) return handIsSeen();
  const target = T.letter;
  const waiting = T.state === "passed" || T.state === "missed" || T.state === "stuck";
  if (!target || waiting || !document.querySelector(".live-slot")) return resetHold();
  const key = `${T.key}|${T.mode}`;
  if (key !== attemptKey) {
    attemptKey = key;
    attempt = begin(target, stillUp);
  }
  if (T.mode === "study" && T.read !== letter) {
    T.read = letter;
    refreshCaption();
  }
  const next = step(attempt, { letter, target, mode: T.mode, holdMs: HOLD[T.mode], holding: T.state === "holding", now });
  attempt = next.attempt;
  const event = next.event;
  if (!event) return;
  if (event.kind === "pass") {
    setStillUp(target);
    finishPass(target);
  } else if (event.kind === "clear") {
    setStillUp(null);
    paint();
  } else if (event.kind === "hold" || event.kind === "release") {
    T.state = event.kind === "hold" ? "holding" : "idle";
    paint();
  } else misread(event.letter); // The miss redraws the screen at once, with its hint.
}

/** Follows the camera: its readings, and a redraw whenever what it is doing changes. */
export function watchCamera() {
  onLiveReading(onReading);
  onLiveChange(() => {
    if (live.state !== "ready") dropHold();
    if (live.state === "off") return;
    if (document.activeElement?.closest(".cam-state")) setAim(CAM_SPOT);
    paint();
  });
}

/* ---- Test builds: what the pretend camera is doing, cycled from the Mockup controls ---- */
const PRETEND_STATES: Pretend[] = ["ready", "loading", "blocked", "none", "nohand"];
const PRETEND_LABEL: Record<Pretend, string> = { ready: "ready", loading: "loading", blocked: "blocked", none: "none found", nohand: "no hand seen", failed: "did not start" };
export const pretendControl = () => (REAL ? "" : `<button data-do="camstate">Camera: ${PRETEND_LABEL[pretending()]}</button>`);

export const CAMERA_ACTIONS = {
  camstate: () => {
    pretend(PRETEND_STATES[(PRETEND_STATES.indexOf(pretending()) + 1) % PRETEND_STATES.length]);
    paint();
  },
  resethand: () => {
    setAim('[data-do="resethand"]');
    resetHand();
  },
  camretry: () => {
    turnOff();
    turnOn();
    setAim(CAM_SPOT);
    paint();
  },
  camgo: () => {
    turnOn();
    setAim(CAM_SPOT);
    paint();
  },
  "camon-setup": () => {
    // Turning the camera on here undoes an earlier "without the camera", or the lesson after setup would say "Camera off".
    if (screen.camOff) chooseCamera(true);
    turnOn();
    screen.setupStep = 1;
    paint();
  },
  seen: handIsSeen,
  nocam: () => {
    // From setup the lesson opens, and its heading takes focus.
    if (!document.querySelector(".setup")) setAim(CAM_SPOT);
    chooseCamera(false);
    turnOff();
    paint();
  },
  camon: () => {
    chooseCamera(true);
    turnOn();
    setAim(CAM_SPOT);
    paint();
  },
  misread: () => {
    const l = T.letter;
    misread();
    // A hard letter with no fix to show would only be misled by a wrong reading, so hide it.
    if (l && hard(l) && !HINTS[l]) {
      T.read = null;
      say("The camera often struggles with " + U(l) + ". Compare and decide.");
    }
    paint();
  },
  again: () => {
    resetHold();
    again();
  },
};
