# Int8 models: decision rule (written 2026-12-10, before any measurement)

Question: is storing the two shipped ONNX models' weights as 8-bit integers worth it? The shipped files (`site/public/models/letters.onnx`, sha1 `426b1382`, and `words.onnx`, sha1 `88f6a7ec`) are not changed by this check. Quantized candidates are written outside the repo.

**Shipping is decided after tonight's preregistered p2 test, not now.** This rule only says whether a candidate is good enough to be considered then. The p2 test runs on the float files, so swapping a file before it would change what is being tested.

## Candidates

1. **Dynamic quantization** (onnxruntime `quantize_dynamic`): weights stored as int8, activations quantized on the fly at each call, so the matrix products run in integer arithmetic.
2. **Static quantization**, only if dynamic is clearly bad (fails the accuracy part below for a reason calibration could fix).
3. If a model's main weights are not touched by dynamic quantization (for example, if the GRU op is not supported), a **weight-only** variant: int8 weights with a per-row scale, turned back into float32 when the model loads (`DequantizeLinear`). That shrinks the download but not the arithmetic.

## Letter model (MLP)

The shipped model was trained on every frame we have, so it cannot be scored on held-out data. Instead, the shipped recipe (`scripts/asl_hg.py`, `run_fold`, kind "candidate": all own takes, mined letters, ASL-HG's 20 letters) is retrained with each preregistered fold held out, 3 seeds x 5 folds, and each fold model is exported to ONNX and quantized. Held-out measures are the ones the project already uses:

- strangers: mined rows of the held-out signer group, per-letter mean;
- ASL-HG: photos of the held-out pair of people (20 letters), per-letter mean;
- p1 held-out rounds: per frame and smoothed over 10 frames, as the live page does;
- p3 left out (letters A D E M N O R S T U V W X only): per frame and smoothed.

A candidate passes only if all of these hold:

1. **Agreement**: the int8 model's top letter equals the float model's on at least **99.5%** of frames, on each data set (strangers, ASL-HG, p1, p3), pooled over the fold models, and also for the shipped model on every frame we have. Why 99.5%: the live page smooths over 10 frames, so a stray disagreement every 200 frames almost never changes what the learner sees, while 1 in 100 would start to show up in the per-frame reading the tests report.
2. **No accuracy loss beyond seed noise**: on each held-out measure above, the int8 mean of 3 seeds is no more than the float models' seed spread (highest seed minus lowest seed) below the float mean. Why: a change smaller than what a different random start causes cannot be told apart from noise, and anything bigger can. Gains are allowed.
3. **No letter hurt**: no single letter loses more than **2 points** (mean of 3 seeds) on strangers or on p1's held-out rounds. Why: the per-letter tables are what the tutor's hints rest on, and a 2-point loss on one letter would be visible in them even if the totals hide it.

## Word model (GRU)

Measured on the shipped `words.onnx` and its int8 candidate, both run in onnxruntime:

1. **Greedy CER on p1's 30 webcam words** (`results/word-gru-webcam.md`, 120 letters): int8 at most **0.01** above float, which allows at most one more wrong letter of 120.
2. **Greedy CER on the 5,451 validation clips**: int8 at most **0.005** above float. Why: 30 words are too few to see a small loss; validation has about 50 times more letters, and 0.005 is half of the "up to about 0.01" that validation CER moves between neighbouring training epochs (`results/word-gru-kaggle.md`), so a loss within it is smaller than ordinary training noise.
3. **The practice page's flags**: on p1's 30 words, the mean-margin rule (threshold -1.27, `scripts/margins.py`) flags the same letters with the int8 model as with float, allowing at most **1** letter of 120 to change. Why: the practice page uses forced alignment and margins, not greedy decoding, so this is what the learner sees.

## Worth it

A candidate that passes its accuracy part is **worth considering** only if it also gives a real gain, measured in onnxruntime on CPU:

- the page download shrinks by at least **0.5 MB** (the site already downloads the 7.8 MB hand landmarker and a roughly 10 MB onnxruntime wasm file, so smaller savings do not matter), or
- inference per frame (letters) or per clip (words) is at least **20%** faster.

It must also load and run in onnxruntime-web, which the site uses. If that cannot be checked here, the verdict says so.
