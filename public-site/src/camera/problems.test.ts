import { describe, expect, it } from "vitest";
import { CAMERA_STOPPED, classifyCameraError, describeError, failedHeading } from "./problems";

describe("classifyCameraError", () => {
  it("calls a refused permission 'blocked'", () => {
    expect(classifyCameraError(new DOMException("denied", "NotAllowedError"))).toBe("blocked");
    expect(classifyCameraError(new DOMException("insecure", "SecurityError"))).toBe("blocked");
  });

  it("calls a missing camera 'none'", () => {
    expect(classifyCameraError(new DOMException("no device", "NotFoundError"))).toBe("none");
    expect(classifyCameraError(new DOMException("no match", "OverconstrainedError"))).toBe("none");
  });

  it("keeps a camera another app is using, and anything unknown, as 'other'", () => {
    expect(classifyCameraError(new DOMException("busy", "NotReadableError"))).toBe("other");
    expect(classifyCameraError(new Error("something else"))).toBe("other");
    expect(classifyCameraError("text")).toBe("other");
  });
});

describe("describeError", () => {
  it("uses the message of an error", () => {
    expect(describeError(new Error("Could not download the letter reader (503)"))).toBe("Could not download the letter reader (503)");
    expect(describeError(new DOMException("Could not start video source", "NotReadableError"))).toBe("Could not start video source");
    expect(describeError(new DOMException("", "NotReadableError"))).toBe("NotReadableError");
  });

  it("never shows [object Event] when a script fails to download", () => {
    const said = describeError(new Event("error"));
    expect(said).not.toMatch(/object/);
    expect(said).toMatch(/did not download/);
  });

  it("keeps only the first line of an engine's trace, cut short", () => {
    const trace = "UNKNOWN: Unable to open zip archive.\n=== Source Location Trace: ===\nthird_party/mediapipe/framework/" + "x".repeat(400);
    expect(describeError(new Error(trace))).toBe("UNKNOWN: Unable to open zip archive.");
    const said = describeError(new Error("Aborted(CompileError: " + "y".repeat(400) + ")"));
    expect(said.length).toBeLessThanOrEqual(160);
    expect(said.endsWith("...")).toBe(true);
  });

  it("has words for anything else", () => {
    expect(describeError("text")).toBe("text");
    expect(describeError({})).not.toMatch(/object/);
    expect(describeError(undefined)).not.toMatch(/undefined/);
  });
});

describe("failedHeading", () => {
  it("says the camera stopped when a running camera went away", () => {
    expect(failedHeading(CAMERA_STOPPED)).toBe("The camera stopped");
  });
  it("says the camera did not start for any other failure", () => {
    expect(failedHeading("Could not start video source")).toBe("The camera did not start");
  });
});
