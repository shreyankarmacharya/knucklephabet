import type { Hand, SigningHand } from "./hands";
import { CAMERA_STOPPED, classifyCameraError, describeError, type CameraProblem } from "./problems";
import { release, SEARCHING, trackSubject, type SubjectState } from "./subject";
import { createHandLandmarker, detectHands, drawHands } from "./tracker";

export interface TrackedFrame {
  timeMs: number;
  /** Every hand the tracker returned, so a recording of them stays complete. */
  hands: Hand[];
  /** The learner's hand among them, or null. */
  subject: Hand | null;
  /** No hand is being followed right now. */
  searching: boolean;
  width: number;
  height: number;
}

export type TrackingStatus =
  | { state: "loading" }
  | { state: "ready"; width: number; height: number }
  | { state: "error"; problem: CameraProblem; message: string };

export interface TrackingOptions {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  /** Asked for on every frame, so a change of signing hand takes effect at once. */
  signingHand: () => SigningHand;
  onFrame: (frame: TrackedFrame) => void;
  onStatus: (status: TrackingStatus) => void;
}

export interface Tracking {
  /** Stops the camera and the hand tracker and releases the camera. */
  stop: () => void;
  /** Forgets which hand was being followed and picks again. */
  resetSubject: () => void;
}

export function startTracking({ video, canvas, signingHand, onFrame, onStatus }: TrackingOptions): Tracking {
  let stopped = false;
  let subject: SubjectState = SEARCHING;
  let lastSide = signingHand();
  let stream: MediaStream | undefined;
  let landmarker: Awaited<ReturnType<typeof createHandLandmarker>> | undefined;
  const usedFallbackClock = !("requestVideoFrameCallback" in HTMLVideoElement.prototype);
  let lastVideoTime = -1;
  // The canvas keeps its size across a camera restart, so size alone cannot say "ready" again.
  let announced = false;

  onStatus({ state: "loading" });

  function stop() {
    stopped = true;
    if (video.srcObject === stream) video.srcObject = null;
    stream?.getTracks().forEach((track) => track.stop());
    landmarker?.close();
    landmarker = undefined;
  }

  function fail(problem: CameraProblem, message: string) {
    if (stopped) return;
    stop();
    onStatus({ state: "error", problem, message });
  }

  function processFrame(timeMs: number) {
    if (!landmarker) return;
    const { videoWidth: width, videoHeight: height } = video;
    if (!announced || canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      announced = true;
      onStatus({ state: "ready", width, height });
    }
    const hands = detectHands(landmarker, video);
    const side = signingHand();
    if (side !== lastSide) {
      lastSide = side;
      subject = SEARCHING;
    }
    const tracked = trackSubject(subject, hands, side);
    subject = tracked.state;
    drawHands(canvas, tracked.hand ? [tracked.hand] : [], video);
    onFrame({ timeMs, hands, subject: tracked.hand, searching: subject.phase === "searching", width, height });
  }

  function schedule() {
    const step = (timeMs: number | null) => {
      if (stopped) return;
      try {
        if (timeMs !== null) processFrame(timeMs);
        schedule();
      } catch (error) {
        fail("other", describeError(error));
      }
    };

    if (!usedFallbackClock) {
      video.requestVideoFrameCallback((_now, metadata) => step(metadata.mediaTime * 1000));
      return;
    }
    requestAnimationFrame(() => {
      // The screen repaints more often than the camera delivers, so skip repeated frames.
      const isNewFrame = video.currentTime !== lastVideoTime;
      lastVideoTime = video.currentTime;
      step(isNewFrame ? performance.now() : null);
    });
  }

  async function start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Open the tutor over HTTPS or on localhost to use the camera");
    }
    const camera = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    if (stopped) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = camera;
    camera.getVideoTracks()[0].addEventListener("ended", () => fail("other", CAMERA_STOPPED));
    video.srcObject = camera;
    await video.play();
    if (stopped) return;
    const created = await createHandLandmarker();
    if (stopped) {
      created.close();
      return;
    }
    landmarker = created;
    schedule();
  }

  start().catch((error: unknown) => fail(classifyCameraError(error), describeError(error)));

  return {
    stop,
    resetSubject: () => {
      subject = release(subject);
    },
  };
}
