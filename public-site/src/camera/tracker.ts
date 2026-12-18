import { HandLandmarker } from "@mediapipe/tasks-vision";
import wasmLoaderPath from "@mediapipe/tasks-vision/vision_wasm_internal.js?url";
import wasmBinaryPath from "@mediapipe/tasks-vision/vision_wasm_internal.wasm?url";
import { fetchWhole, wholeWasm, wholeZip } from "./download";
import type { Hand, Point } from "./hands";

// Served from this site, the same pinned bundle as the data pipeline, so no request goes to a third party.
const MODEL_URL = `${import.meta.env.BASE_URL}tracker/float16-1/hand_landmarker.task`;

// More than two, so a second person's hands are seen and can be told apart from the learner's.
export const NUM_HANDS = 4;

export async function createHandLandmarker(): Promise<HandLandmarker> {
  const [wasm, model] = await Promise.all([fetchWhole(wasmBinaryPath, wholeWasm), fetchWhole(MODEL_URL, wholeZip)]);
  // Handed over as checked bytes, so MediaPipe never reads a cut-off copy the browser may still hold.
  const wasmUrl = URL.createObjectURL(new Blob([wasm], { type: "application/wasm" }));
  try {
    return await HandLandmarker.createFromOptions(
      { wasmLoaderPath, wasmBinaryPath: wasmUrl },
      { baseOptions: { modelAssetBuffer: model }, runningMode: "VIDEO", numHands: NUM_HANDS },
    );
  } catch (error) {
    // The loader script is read by the browser itself and cannot be checked first. Fetching it past the cache replaces
    // any cut-off copy kept there, so the next try reads the server's.
    await fetch(wasmLoaderPath, { cache: "reload" }).catch(() => undefined);
    throw error;
  } finally {
    URL.revokeObjectURL(wasmUrl);
  }
}

export function detectHands(landmarker: HandLandmarker, video: HTMLVideoElement): Hand[] {
  // MediaPipe needs a strictly increasing clock of its own.
  const result = landmarker.detectForVideo(video, performance.now());
  return result.landmarks.map((points, i) => {
    const { categoryName, score } = result.handedness[i][0];
    if (categoryName !== "Left" && categoryName !== "Right") {
      throw new Error(`Unexpected handedness label: ${categoryName}`);
    }
    return {
      handedness: categoryName,
      score,
      landmarks: points.map(({ x, y, z }): Point => [x, y, z]),
    };
  });
}

/** Draws the camera picture (when given) with the hand points over it. */
export function drawHands(canvas: HTMLCanvasElement, hands: Hand[], video?: HTMLVideoElement): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  const { width, height } = canvas;
  const unit = Math.max(width, height) / 320;
  if (video) context.drawImage(video, 0, 0, width, height);
  else context.clearRect(0, 0, width, height);
  context.lineWidth = unit;
  context.strokeStyle = "#ffffff";
  context.fillStyle = "#ffb000";

  for (const { landmarks } of hands) {
    context.beginPath();
    for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
      context.moveTo(landmarks[start][0] * width, landmarks[start][1] * height);
      context.lineTo(landmarks[end][0] * width, landmarks[end][1] * height);
    }
    context.stroke();
    for (const [x, y] of landmarks) {
      context.beginPath();
      context.arc(x * width, y * height, unit * 1.5, 0, 2 * Math.PI);
      context.fill();
    }
  }
}
