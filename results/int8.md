# Int8 models: is quantization worth it? (2026-12-10)

Numbers only; recordings, fold models and raw readings stay in `~/Datasets/int8-check/`. Rule written and committed before measuring: `docs/int8-rule.md`. The script that measured this, `scripts/int8_check.py`, was removed once the answer was in; it is in the git history. The shipped files were only read; their sha1s are unchanged.

**Shipping is decided after tonight's p2 test, not here.** This file only says whether a candidate is good enough to be considered then.

## Candidates

- **Dynamic** (onnxruntime `quantize_dynamic`, int8 weights): weights stored as int8 and the matrix products run in integers, with each call's inputs quantized on the fly (`DynamicQuantizeLinear`, `MatMulInteger`).
- **Weights only** (words only, `weight_only` in the script): onnxruntime's dynamic quantization has no GRU kernel and leaves the GRU's weights as float, so this variant stores every large weight matrix as int8 with one scale per row and a `DequantizeLinear` that turns it back into float32 when the model runs. Smaller file, same float arithmetic.
- Static quantization was not tried. For words, onnxruntime's quantizer has no quantized GRU operator in either mode, so static would again leave the GRU as float. For letters, dynamic fails only the agreement part (below) and no int8 letter model can pass the gain part: the whole file is 75 KB, under the 0.5 MB bar, and integer arithmetic made it slower, not faster. So static could not change the letter verdict.

## Letter model (MLP)

File: 74.6 KB float, 23.7 KB int8 dynamic (68% smaller, 50.9 KB saved).

### The shipped model and its int8 copy

The shipped model trained on all of these, so accuracy here is not held out; agreement is what matters.

| Data | Rows | Same top letter | Accuracy float | Accuracy int8 |
|---|---|---|---|---|
| p1 frames | 14590 | 99.90% | 99.5% | 99.5% |
| p3 frames | 2909 | 99.69% | 99.1% | 98.9% |
| mined rows | 141936 | 98.71% | 88.5% | 88.5% |
| ASL-HG photos | 23980 | 99.59% | 86.7% | 86.7% |

### Held-out folds

The shipped recipe (`asl_hg.train_fold`, kind 'candidate': all own takes, mined letters, ASL-HG's 20 letters) retrained with each preregistered fold held out, 3 seeds x 5 folds; every fold model exported to ONNX as the site gets it, then quantized the same way. Both run in onnxruntime.

| Held-out data | Rows | Same top letter |
|---|---|---|
| strangers | 425808 | 98.83% |
| ASL-HG held-out people | 59991 | 99.58% |
| p1 held-out rounds | 43770 | 99.46% |
| p3 left out | 8727 | 99.20% |

Mean of 3 seeds, lowest and highest seed in brackets. 'Spread' is the float seeds' highest minus lowest.

| Measure | Float | Int8 | Change (points) | Float spread (points) | Within spread |
|---|---|---|---|---|---|
| Strangers, per-letter mean | 87.7% (87.5% to 87.9%) | 87.7% (87.5% to 87.8%) | -0.02 | 0.37 | Yes |
| ASL-HG held-out people, per-letter mean | 97.0% (96.4% to 97.8%) | 97.1% (96.5% to 98.0%) | +0.06 | 1.40 | Yes |
| p1 held-out rounds, per frame | 95.0% (94.5% to 95.9%) | 95.1% (94.7% to 95.8%) | +0.06 | 1.40 | Yes |
| p1 held-out rounds, smoothed | 95.5% (94.9% to 96.4%) | 95.5% (94.9% to 96.3%) | -0.04 | 1.58 | Yes |
| p3 left out, per frame | 91.3% (88.6% to 93.1%) | 91.5% (88.4% to 93.5%) | +0.25 | 4.50 | Yes |
| p3 left out, smoothed | 92.0% (88.9% to 94.1%) | 92.1% (88.4% to 94.6%) | +0.13 | 5.26 | Yes |

Largest one-letter loss (mean of 3 seeds): strangers R +0.87 points, p1 held-out rounds G +1.08 points (positive means int8 is worse).

### Rule

- No: same top letter as float on at least 99.5% of rows, every data set
- Yes: no held-out measure falls by more than the float seed spread
- Yes: no letter loses more than 2 points on strangers or p1's rounds

## Word model (GRU)

p1's 30 webcam words (120 letters) and the 5451 validation clips, greedy decoding for CER; the practice page's mean-margin flags (threshold -1.27) on p1's words.

| Model | File | Own words CER | Validation CER | Frames with the same top class (validation) | Margin flags changed (own words) | Letters aligned to other frames (own words) | Largest margin change, same frames (own words) |
|---|---|---|---|---|---|---|---|
| float (shipped) | 2.06 MB | 0.2500 | 0.2026 | | 6 letters flagged | | |
| int8 dynamic | 2.01 MB | 0.2500 | 0.2025 | 99.88% | 0 of 120 | 3 | 0.18 |
| int8 weights only | 0.55 MB | 0.2583 | 0.2021 | 99.54% | 0 of 120 | 3 | 0.31 |

How far single log-probabilities move (validation): every (frame, class) where the float model gives at least 1% probability, and the share that moved by more than 0.1 and 1.0 (natural log; 1.0 is a factor of 2.7 in probability). The last column is the largest change anywhere, unlikely classes included.

| Model | Likely (frame, class) pairs | Moved more than 0.1 | Moved more than 1.0 | Largest change anywhere |
|---|---|---|---|---|
| int8 dynamic | 1285437 | 0.93% | 0.00% | 0.28 |
| int8 weights only | 1285437 | 13.17% | 0.42% | 9.55 |

### Rule

int8 dynamic:

- Yes: own words CER at most 0.01 above float (+0.0000)
- Yes: validation CER at most 0.005 above float (-0.0002)
- Yes: margin flags change on at most 1 letter (0)

int8 weights only:

- Yes: own words CER at most 0.01 above float (+0.0083)
- Yes: validation CER at most 0.005 above float (-0.0005)
- Yes: margin flags change on at most 1 letter (0)

## Size and speed

onnxruntime on this Mac's CPU, one thread (the site sets `numThreads = 1`), default graph optimizations. Letters: one frame per call, as the live page calls it, median of 10000 calls on real p1 frames. Words: one clip per call, median over p1's 30 words x 10 (median clip 161 frames). Load: creating the session from the file, median of 20. Browser timings will differ (wasm is slower than native), but the ratio is the question.

| Model | File | Saved | Per call | Change | Load |
|---|---|---|---|---|---|
| letters float | 74.6 KB | 0.0 KB | 5.6 us |  | 0.3 ms |
| letters int8 dynamic | 23.7 KB | 50.9 KB | 6.8 us | +22% | 0.5 ms |
| words float | 2055.6 KB | 0.0 KB | 3.7 ms |  | 3.5 ms |
| words int8 dynamic | 2011.1 KB | 44.6 KB | 3.5 ms | -4% | 3.7 ms |
| words int8 weights only | 548.7 KB | 1507.0 KB | 6.9 ms | +86% | 2.8 ms |

## onnxruntime-web

Each file loaded and run in onnxruntime-web 1.31.1 (wasm backend, one thread, in Node), on real inputs (a batch of p1 letter frames; one p1 word clip), compared with onnxruntime in Python.

| Model | Loads and runs | Largest difference from onnxruntime |
|---|---|---|
| letters float | Yes | 5.36e-07 |
| letters int8 dynamic | Yes | 1.19e-07 |
| words float | Yes | 9.54e-06 |
| words int8 dynamic | Yes | 1.91e-06 |
| words int8 weights only | Yes | 8.58e-06 |

## Verdict

| Candidate | Accuracy rule | Real gain (0.5 MB or 20% faster) | Runs in onnxruntime-web | Worth considering after p2 |
|---|---|---|---|---|
| letters int8 dynamic | fail | No | Yes | **No** |
| words int8 dynamic | pass | No | Yes | **No** |
| words int8 weights only | pass | Yes | Yes | **Yes** |

## Reading

- **Letter model: keep float.** Int8 leaves every held-out accuracy within its seed spread, but it changes the top letter on more frames than the rule allows (worst on strangers and mined rows). Even a version that passed would save only about 50 KB and run slower, so there is nothing to gain.
- **Word model, dynamic: no.** onnxruntime's dynamic quantization skips the GRU, which holds almost all the weights, so the file barely shrinks.
- **Word model, weights only: worth considering after p2.** It passes the accuracy rule and cuts the file from 2.06 MB to 0.55 MB. For scale, the site's other big downloads are the 7.8 MB hand landmarker and the onnxruntime-web wasm file (14.8 MB uncompressed in version 1.31.1; the rule guessed about 10 MB). Its costs: each word takes about twice as long in onnxruntime (the weights are converted back to float on every call; a few ms per word attempt, but this should be timed in the browser before shipping), and single log-probabilities move more than with dynamic quantization, so a margin close to the threshold could flip for a new person. If it is considered after tonight's test, rerunning the p2 words with this file would show that directly.
