// The one live camera for the page. The video and the canvas are made once and live outside the
// screen that gets redrawn, so a redraw can never destroy them. Each start makes a fresh reader,
// and stopping releases the camera, so off and on again always starts clean.
// The camera is only open while a screen with a camera area is showing. Between those screens it is
// "idle": still wanted, but released, so the browser's camera light goes out.
import { announcer } from "./announce";
import { S } from "./progress";
import { describeError } from "./camera/problems";
import type { LetterReader, ReaderStatus } from "./camera/reader";
import type { Reading } from "./camera/smoothing";

/* The test build keeps the pretend camera, so the rig is steady. Add ?camera=real there to try the real one. */
export const REAL = import.meta.env.SSR || import.meta.env.MODE !== "test" || new URLSearchParams(location.search).has("camera");

export type LiveState = "off" | "idle" | "loading" | "ready" | "blocked" | "none" | "failed";

export interface Live {
  state: LiveState;
  /** What went wrong, for the "didn't start" screen. */
  message: string;
  /** A hand has been seen recently. */
  hand: boolean;
  /** Ready, but no hand for a few seconds. */
  nohand: boolean;
  /** Ready, but not following any hand yet, so the learner is asked to show theirs. */
  searching: boolean;
  /** After Reset hand the hand it let go of is passed over, so the learner is asked for the one to use instead. */
  picking: boolean;
}

export const live: Live = { state: "off", message: "", hand: false, nohand: false, searching: false, picking: false };

/** The camera as the screens show it: "idle" (released between screens) reads as starting, and a ready camera may see no hand. */
export type CameraView = "off" | "loading" | "ready" | "nohand" | "blocked" | "none" | "failed";
export const cameraView = (): CameraView =>
  live.state === "idle" ? "loading" : live.state === "ready" ? (live.nohand ? "nohand" : "ready") : live.state;

/* A hand missing for this long is "no hand seen", so a blink or a quick shake does not flash the tips. */
const NOHAND_MS = 3000;

const SAYS: Record<LiveState, string> = {
  off: "Camera off.",
  idle: "",
  loading: "Starting the camera.",
  ready: "Camera on.",
  blocked: "The camera is blocked.",
  none: "No camera found.",
  failed: "The camera or the hand reader stopped.",
};

type Change = () => void;
type Heard = (reading: Reading | null, now: number) => void;
const changeListeners: Change[] = [];
const readingListeners: Heard[] = [];
export const onLiveChange = (fn: Change) => void changeListeners.push(fn);
export const onLiveReading = (fn: Heard) => void readingListeners.push(fn);

let video: HTMLVideoElement | undefined;
let canvas: HTMLCanvasElement | undefined;
let reader: LetterReader | null = null;
/* Tells a stale callback from the current start, so a slow old reader cannot change the new one. */
let current: object | null = null;
/* No screen shows the camera right now. */
let paused = false;
/* The learner turned the camera on and has not turned it off. */
let wanted = false;
let lastHandAt = 0;

function ensureElements() {
  if (video && canvas) return { video, canvas };
  video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.className = "live-video";
  video.setAttribute("aria-hidden", "true");
  document.body.append(video);
  canvas = document.createElement("canvas");
  canvas.className = "live-canvas";
  canvas.setAttribute("aria-hidden", "true");
  return { video, canvas };
}

const announce = announcer("cam-status");

function change(next: Partial<Live>, said?: string) {
  const before = JSON.stringify(live);
  Object.assign(live, next);
  if (JSON.stringify(live) === before) return;
  if (said) announce(said);
  for (const fn of changeListeners) fn();
}

function heard(token: object, reading: Reading | null, now: number) {
  if (current !== token) return;
  if (reading) lastHandAt = now;
  const missing = !reading && now - lastHandAt >= NOHAND_MS;
  const hand = !!reading || (live.hand && !missing);
  if (live.state === "ready" && (hand !== live.hand || missing !== live.nohand)) {
    // "I can see your hand" is only true when a hand really was read. Coming back to a screen resets the clock without one.
    change({ hand, nohand: missing }, missing ? "I can't see your hand." : reading && live.nohand ? "I can see your hand." : undefined);
  }
  for (const fn of readingListeners) fn(reading, now);
}

function status(token: object, next: ReaderStatus) {
  if (current !== token) return;
  if (next.state === "loading") return change({ state: "loading", message: "", hand: false, nohand: false, searching: false, picking: false }, SAYS.loading);
  if (next.state === "ready") {
    lastHandAt = performance.now();
    return change({ state: "ready", message: "", hand: false, nohand: false, searching: false, picking: false }, SAYS.ready);
  }
  // The reader has stopped itself or must be stopped, so a later start is a clean one.
  const state: LiveState = next.problem === "blocked" ? "blocked" : next.problem === "none" ? "none" : "failed";
  release();
  // A refused or broken camera is only retried when the learner asks, never by moving between screens.
  wanted = false;
  change({ state, message: next.message, hand: false, nohand: false, searching: false, picking: false }, SAYS[state]);
}

function release() {
  current = null;
  reader?.stop();
  reader = null;
}

async function start() {
  const { video, canvas } = ensureElements();
  const token = {};
  current = token;
  status(token, { state: "loading" });
  let module: typeof import("./camera/reader");
  try {
    module = await import("./camera/reader");
  } catch (error) {
    return status(token, { state: "error", problem: "other", message: describeError(error) });
  }
  // The learner may have left or switched off while the reader downloaded.
  if (current !== token) return;
  reader = module.startLetterReader({
    video,
    canvas,
    signingHand: () => (S.left ? "left" : "right"),
    onReading: (reading, now) => heard(token, reading, now),
    onStatus: (next) => status(token, next),
    onSearching: (searching) => {
      // Once a hand is picked, a later search is an ordinary one.
      if (current === token && live.state === "ready") change({ searching, picking: searching && live.picking });
    },
  });
}

/* ---- The pretend camera of the test build: the same states, set by hand instead of by a real camera ---- */
export type Pretend = Exclude<CameraView, "off">;
const QUIET = { message: "", hand: false, nohand: false, searching: false, picking: false };
const PRETEND: Record<Pretend, Partial<Live>> = {
  ready: { state: "ready" },
  nohand: { state: "ready", nohand: true },
  loading: { state: "loading" },
  blocked: { state: "blocked" },
  none: { state: "none" },
  failed: { state: "failed" },
};
/* What the pretend camera does the next time it is turned on. After that, as a real camera does once it is allowed, it starts. */
let outcome: Pretend = "ready";

function pretendOn() {
  const next = PRETEND[outcome];
  outcome = "ready";
  // A message set by hand, for the "did not start" screen, stays.
  change({ ...QUIET, message: live.message, ...next }, SAYS[next.state ?? "ready"]);
}

/** Test builds: the pretend camera shows `state` now if it is on, or when it is next turned on. */
export function pretend(state: Pretend) {
  if (REAL) return;
  outcome = state;
  if (live.state !== "off") pretendOn();
}

/** What the pretend camera shows, or will show once it is turned on. */
export const pretending = (): Pretend => {
  const view = cameraView();
  return view === "off" ? outcome : view;
};

/** Starts the camera. Does nothing when it is already starting or running. Call it straight from a click. */
export function turnOn() {
  wanted = true;
  if (!REAL) return pretendOn();
  if (current) return;
  if (paused) return change({ state: "idle", message: "", hand: false, nohand: false, searching: false, picking: false });
  void start();
}

/** Stops the camera and lets go of it. Safe to call when it is already off. */
export function turnOff() {
  const wasOn = current !== null || live.state === "idle";
  wanted = false;
  release();
  // The last frame would otherwise stay on screen as a frozen picture.
  canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  change({ state: "off", message: "", hand: false, nohand: false, searching: false, picking: false }, wasOn ? SAYS.off : undefined);
}

/** Lets go of the hand being followed and picks one again. */
export function resetHand() {
  if (!reader) return;
  // Shown once the reader says it is searching, which redraws the screen.
  live.picking = true;
  reader.resetSubject();
}

/** Releases the camera while no screen shows it, and starts it again when one does. The pretend camera has nothing to release. */
export function setPaused(value: boolean) {
  if (!REAL || value === paused) return;
  paused = value;
  if (value) {
    if (!current) return;
    release();
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    change({ state: "idle", message: "", hand: false, nohand: false, searching: false, picking: false });
  } else if (wanted && !current) {
    lastHandAt = performance.now();
    void start();
  }
}

/** Puts the live picture into the camera area of the screen just drawn, if there is one. */
export function mount(slot: Element | null) {
  if (slot && canvas && canvas.parentElement !== slot) slot.append(canvas);
}

if (!import.meta.env.SSR) addEventListener("pagehide", turnOff);
