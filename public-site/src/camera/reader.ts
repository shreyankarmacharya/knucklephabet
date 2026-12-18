import { readShape, type SigningHand } from "./hands";
import { loadLetterModel, type LetterModel } from "./model";
import { bestLetter, pushFrame, type Reading } from "./smoothing";
import { describeError, type CameraProblem } from "./problems";
import { startTracking, type TrackedFrame, type TrackingStatus } from "./tracking";

export type ReaderStatus =
  | { state: "loading" }
  | { state: "ready" }
  | { state: "error"; problem: CameraProblem | "model"; message: string };

export interface ReaderOptions {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  /** Asked for on every frame, so a change of signing hand takes effect at once. */
  signingHand: () => SigningHand;
  /** One call per camera frame: the smoothed reading, or null when there is no usable hand. */
  onReading: (reading: Reading | null, now: number) => void;
  /** Called only when the status changes. */
  onStatus: (status: ReaderStatus) => void;
  /** Called only when the reader starts or stops following a hand. It is searching until it has one. */
  onSearching?: (searching: boolean) => void;
}

export interface LetterReader {
  /** Lets go of the hand being followed and picks one again. */
  resetSubject(): void;
  stop(): void;
}

/** The camera, the hand tracker and the letter model, working together. */
export function startLetterReader(options: ReaderOptions): LetterReader {
  const { video, canvas, signingHand, onReading, onStatus, onSearching } = options;
  let tracking: TrackingStatus = { state: "loading" };
  let model: LetterModel | undefined;
  let modelError: string | undefined;
  let history: Float32Array[] = [];
  let busy = false;
  let stopped = false;
  let generation = 0;
  let lastHand = signingHand();
  let lastStatus = "";
  let lastSearching: boolean | null = null;

  function publish() {
    const status: ReaderStatus =
      tracking.state === "error"
        ? { state: "error", problem: tracking.problem, message: tracking.message }
        : modelError
          ? { state: "error", problem: "model", message: modelError }
          : tracking.state === "ready" && model
            ? { state: "ready" }
            : { state: "loading" };
    const key = JSON.stringify(status);
    if (key === lastStatus) return;
    lastStatus = key;
    onStatus(status);
  }

  /* A late prediction must never start the next letter's hold, so every clear makes the ones in flight stale. */
  function clear() {
    generation++;
    history = [];
  }

  function handleFrame(frame: TrackedFrame) {
    if (!model || stopped) return;
    const now = performance.now();
    const hand = signingHand();
    if (hand !== lastHand) {
      lastHand = hand;
      clear();
    }
    if (frame.searching !== lastSearching) {
      lastSearching = frame.searching;
      onSearching?.(frame.searching);
    }
    // Only the learner's own hand goes to the model, so another hand in view cannot be read as the letter.
    const shape = readShape(frame.subject ? [frame.subject] : [], hand, frame.width / frame.height);
    if (!shape.length) {
      clear();
      onReading(null, now);
      return;
    }
    if (busy) return;
    busy = true;
    const request = generation;
    model
      .predict(shape)
      .then((probabilities) => {
        if (generation !== request || stopped) return;
        history = pushFrame(history, probabilities);
        onReading(bestLetter(history), now);
      })
      .catch((error: unknown) => {
        if (generation !== request || stopped) return;
        modelError = describeError(error);
        publish();
      })
      .finally(() => {
        busy = false;
      });
  }

  const camera = startTracking({
    video,
    canvas,
    signingHand,
    onFrame: handleFrame,
    onStatus: (status) => {
      tracking = status;
      publish();
    },
  });

  loadLetterModel()
    .then((loaded) => {
      if (stopped) void loaded.close();
      else {
        model = loaded;
        publish();
      }
    })
    .catch((error: unknown) => {
      if (stopped) return;
      modelError = describeError(error);
      publish();
    });

  return {
    resetSubject() {
      camera.resetSubject();
      clear();
    },
    stop() {
      stopped = true;
      generation++;
      camera.stop();
      // Closing a model that is already closed is harmless, so a failure here is not worth reporting.
      model?.close().catch(() => {});
      model = undefined;
    },
  };
}
