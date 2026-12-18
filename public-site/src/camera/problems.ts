/** Why the camera is not working, in the terms the screens use. */
export type CameraProblem = "blocked" | "none" | "other";

/** The message when a running camera goes away, for example when it is unplugged. */
export const CAMERA_STOPPED = "The camera stopped";

/** The heading for the camera's failed screen: a camera that started and then went away did start. */
export const failedHeading = (message: string): string => (message === CAMERA_STOPPED ? "The camera stopped" : "The camera did not start");

/** Turns a failed getUserMedia call into the screen the learner should see. */
export function classifyCameraError(error: unknown): CameraProblem {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "blocked";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "none";
  return "other";
}

/* The engines' own messages can run to a whole trace. The screen keeps the first line, cut short, as a detail under the plain words. */
const MOST = 160;
function short(text: string): string {
  const line = text.trim().split("\n")[0].trim();
  return line.length > MOST ? line.slice(0, MOST - 3).trimEnd() + "..." : line;
}

/** Words for the "did not start" screen, whatever was thrown. A script that fails to load rejects with an Event, which would otherwise read "[object Event]". */
export function describeError(error: unknown): string {
  if (error instanceof Error || error instanceof DOMException) return short(error.message) || error.name;
  if (typeof error === "string" && error.trim()) return short(error);
  if (typeof Event !== "undefined" && error instanceof Event) return "Part of the hand reader did not download. Check the connection and try again.";
  return "Something went wrong while starting.";
}
