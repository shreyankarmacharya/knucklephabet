import { afterEach, describe, expect, it, vi } from "vitest";
import { CUT_OFF, fetchWhole, wholeWasm, wholeZip } from "./download";

const WASM = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
// The smallest zip: no files, only the end record, here with a 3-byte comment.
const ZIP = new Uint8Array([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0x61, 0x62, 0x63]);

/** A server that answers each request with the next of `bodies`, and remembers how each was asked for. */
function serve(...bodies: (Uint8Array | number)[]) {
  const asked: RequestCache[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_url: string, init?: RequestInit) => {
      asked.push(init?.cache ?? "default");
      const body = bodies[Math.min(asked.length - 1, bodies.length - 1)];
      return typeof body === "number" ? new Response(null, { status: body }) : new Response(body.slice());
    }),
  );
  return asked;
}

afterEach(() => vi.unstubAllGlobals());

describe("wholeWasm and wholeZip", () => {
  it("accept a whole file", () => {
    expect(wholeWasm(WASM.slice())).toEqual(WASM);
    expect(wholeZip(ZIP.slice())).toEqual(ZIP);
  });

  it("refuse one that was cut off", () => {
    expect(() => wholeWasm(WASM.slice(0, 5))).toThrow(CUT_OFF);
    expect(() => wholeZip(ZIP.slice(0, ZIP.length - 1))).toThrow(CUT_OFF);
    expect(() => wholeZip(ZIP.slice(0, 10))).toThrow(CUT_OFF);
    expect(() => wholeZip(new Uint8Array(0))).toThrow(CUT_OFF);
  });
});

describe("fetchWhole", () => {
  it("uses the browser's copy when it is whole", async () => {
    const asked = serve(WASM);
    expect(await fetchWhole("/a.wasm", wholeWasm)).toEqual(WASM);
    expect(asked).toEqual(["default"]);
  });

  it("fetches a cut-off copy again past the cache", async () => {
    const asked = serve(WASM.slice(0, 5), WASM);
    expect(await fetchWhole("/a.wasm", wholeWasm)).toEqual(WASM);
    expect(asked).toEqual(["default", "reload"]);
  });

  it("says so in words when the server's copy is cut off too", async () => {
    serve(WASM.slice(0, 5));
    await expect(fetchWhole("/a.wasm", wholeWasm)).rejects.toThrow(CUT_OFF);
  });

  it("does not fetch again when the server refuses, so Try again can", async () => {
    const asked = serve(503, WASM);
    await expect(fetchWhole("/a.wasm", wholeWasm)).rejects.toThrow(/did not download \(503\)/);
    expect(asked).toEqual(["default"]);
  });

  it("fetches again when the bytes cannot be opened", async () => {
    const asked = serve(new Uint8Array([1]), new Uint8Array([2]));
    const open = (bytes: Uint8Array) => {
      if (bytes[0] !== 2) throw new Error("cannot open");
      return "opened";
    };
    expect(await fetchWhole("/m.onnx", open)).toBe("opened");
    expect(asked).toEqual(["default", "reload"]);
  });
});
