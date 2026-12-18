import * as ort from "onnxruntime-web/wasm";
import wasmPath from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { MODEL_LETTERS } from "../letters";
import { fetchWhole, wholeWasm } from "./download";
import { SHAPE } from "./hands";

// Made by scripts/train_letters.py: `shape` (n, 63) in, `probabilities` (n, 24) out.
const MODEL_URL = `${import.meta.env.BASE_URL}models/letters.onnx`;

ort.env.wasm.wasmPaths = { wasm: wasmPath };
// Threads need extra page headers, and the model is small enough for one.
ort.env.wasm.numThreads = 1;

export interface LetterModel {
  /** One frame's 63 shape numbers in, 24 letter probabilities out. */
  predict(shape: Float32Array): Promise<Float32Array>;
  close(): Promise<void>;
}

/* The runtime remembers a failed start for the life of the page, so a download that dropped once could never be retried.
   Fetching the WebAssembly file ourselves means a failed or cut-off download throws here, before the runtime is touched,
   and the next try fetches again. */
let wasmBytes: Uint8Array<ArrayBuffer> | undefined;
async function prepareRuntime() {
  if (wasmBytes) return;
  wasmBytes = await fetchWhole(wasmPath, wholeWasm);
  ort.env.wasm.wasmBinary = wasmBytes;
}

export async function loadLetterModel(): Promise<LetterModel> {
  await prepareRuntime();
  // The model is read from checked bytes too: one the runtime cannot open is fetched again past the cache.
  const session = await fetchWhole(MODEL_URL, (bytes) => ort.InferenceSession.create(bytes));
  return {
    async predict(shape) {
      if (shape.length !== SHAPE) throw new Error(`expected ${SHAPE} shape numbers`);
      const { probabilities } = await session.run({ shape: new ort.Tensor("float32", shape, [1, SHAPE]) });
      if (!(probabilities.data instanceof Float32Array)) throw new Error("expected float32 probabilities");
      if (probabilities.data.length !== MODEL_LETTERS.length) throw new Error(`expected ${MODEL_LETTERS.length} probabilities`);
      return probabilities.data;
    },
    close: () => session.release(),
  };
}
