# Features spec (version 1.6)

Version 1.1 (2026-12-09): 64-bit time arithmetic in step 2, frame times must strictly increase, and section 5 skips frames whose hand size is below `1e-6`.

Version 1.2 (2026-12-09): wording only: the live-browser rule compares with the last frame kept, and section 7 says committed fixtures are synthetic only.

Version 1.3 (2026-12-09): augmentation only (section 6), no change to features or parity: frame drops and time stretching move before step 3 so trimming and filling see them, and the uniform scale is removed because step 8 cancels it.

Version 1.4 (2026-12-09): step 1 picks the matching hand with the highest `score`, because MediaPipe sometimes returns two overlapping copies of the same hand with the same label.

Version 1.5 (2026-12-09): section 5 divides by the 3D distance from point 0 to point 9, because the 2D distance collapses when the hand points at the camera (`results/hand-scale.md`). Step 8 is unchanged. Section 6 notes the letter model's own augmentation.

Version 1.6 (2026-12-09): augmentation only (section 6), no change to features or parity: the letter model also turns frames toward or away from the camera, up to 30 degrees, chosen by held-out recording rounds (`results/letters.md`).

This is the contract for turning hand landmarks into model input. Two implementations must follow it exactly:

- **Python:** `scripts/features.py`, used for training and evaluation.
- **TypeScript:** `public-site/src/camera/hands.ts` (`readShape`), used live in the browser. Its test, `hands.test.ts`, checks it against the same fixtures.

Given the same input, both must produce the same output, within an absolute difference of `1e-4` per number. If this page and the code disagree, the code is wrong. If this page turns out to be wrong, change the page first and bump its version.

Words used below:
- **Landmark:** one tracked point on the hand. MediaPipe gives 21 per hand, numbered 0 (wrist) to 20 (little fingertip), each with x, y, z.
- **Present frame:** a frame where the signing hand was detected (or filled in by step 4).
- **Clip:** one recording of one word or phrase.

---

## 1. Inputs

| Input | Training data (competition) | Own recordings and browser |
|---|---|---|
| Hand points | Signing hand only, from the extraction: (frames, 21, 3), NaN for a missing frame | Every hand MediaPipe returned for each frame (see step 1) |
| Time | None. Frame number `n` is at `n * 1000 / 30` ms. About 3% of clips skip frame numbers: insert a missing frame for each skipped number, so every clip is a complete 30 fps sequence | `t` in ms, from the video frame's own timestamp |
| Frame size W, H | Not stored: W / H = 0.5625 (9:16 portrait) | `video.width`, `video.height` |
| Signing hand | Chosen at extraction (the hand detected in more frames) | The user's setting |

A frame counts as **missing** if any of its 63 numbers is NaN, or if no hand was chosen for it. Coordinates are MediaPipe's normalized values for the **unmirrored** camera image: x from 0 (left edge) to 1 (right edge) as a share of W, y from 0 (top) to 1 (bottom) as a share of H, z as depth relative to the wrist, roughly on the same scale as x.

Hand coordinates are computed in 32-bit floats in Python (`numpy.float32`). TypeScript computes in 64-bit and stores results in a `Float32Array`; the `1e-4` tolerance covers the difference.

Time arithmetic in step 2 is the exception: grid times, the `t_k <= t_last` test, exact matches, the nearer-frame tie and the interpolation weight all use 64-bit floats in both languages, with grid times computed exactly as `t_first + k * (1000 / 30)`. These steps make yes/no choices, and float32 rounding could make Python and TypeScript pick different frames, which no tolerance can cover.

---

## 2. The steps, in order

### Step 1. Choose one hand per frame (own recordings and browser only)

The training data already holds one hand per clip. For own recordings and the browser:

- No hand returned: the frame is missing.
- One hand: use it.
- Two hands (rare, 0.5% of training frames): use the hand whose `handedness` label matches the signing hand setting (`"Right"` for right, `"Left"` for left; the capture page confirmed that a right hand is labelled `"Right"` on the unmirrored stream). If both match (MediaPipe sometimes returns two overlapping copies of one hand), use the one with the higher `score`, and the first of them on a tie. If neither matches, use the first one.

### Step 2. Resample to 30 frames per second (own recordings and browser only)

The training data is already 30 fps. Browser frames arrive unevenly (the capture page saw 21 to 24 per second, with some 66 ms gaps), so put them on the same 30 fps grid.

- Input frame times must strictly increase. A saved recording that breaks this is rejected with an error. In the live browser, a frame whose time is not later than that of the last frame **kept** is dropped before this step, instead of failing the word. For times 0, 100, 50, 60, both 50 and 60 are dropped.
- Output times: `t_k = t_first + k * (1000 / 30)` for `k = 0, 1, 2, ...` while `t_k <= t_last`.
- For each `t_k`, find the input frames just before and just after it (`t_a <= t_k <= t_b`).
  - If both are present: linear interpolation of every coordinate, with weight `(t_k - t_a) / (t_b - t_a)`.
  - Otherwise: copy the **nearer** of the two frames as it is, present or missing. If they are equally near, use the earlier one.
  - If `t_k` equals an input time exactly, copy that frame.

Resampling comes **before** gap filling, so that "a gap of 3 frames" means the same 100 ms in training and in the browser.

### Step 3. Trim the ends

Drop missing frames at the start and the end of the clip. If no present frame remains, the clip is **invalid**.

### Step 4. Fill short gaps

Inside the clip, a run of 1 to 3 consecutive missing frames is filled by linear interpolation between the present frames on either side, coordinate by coordinate. Filled frames count as present from here on.

Runs of 4 or more missing frames stay missing.

### Step 5. Fix the aspect ratio

For every present frame: `x = x * (W / H)` and `z = z * (W / H)`. y is unchanged. Now x, y and z are all in units of the frame height.

### Step 6. Mirror left hands

If the signing hand is left: `x = -x` for every point of every present frame. Only the sign changes. Steps 7 and 9 subtract positions, so where the hand sits does not matter.

### Step 7. Center on the wrist

For each present frame, subtract the wrist (point 0) from all 21 points, in x, y and z. The wrist becomes (0, 0, 0).

### Step 8. Scale by hand size

`s` = the mean, over present frames, of the **2D** distance between point 0 and point 9 (the base of the middle finger), using x and y only. Depth is left out because the data page warns that z is unreliable.

Divide every x, y and z of every present frame by `s`. If `s < 1e-6`, the clip is invalid.

### Step 9. Wrist path

Before step 7 removes it, keep the wrist's position (after steps 5 and 6). For each present frame:

`path = ((wrist_x - mean_x) / s, (wrist_y - mean_y) / s)`

where `mean_x` and `mean_y` are the means over present frames. Missing frames get (0, 0). This keeps the movement of J and Z.

### Step 10. Velocity

For each frame `t` and each of the 63 shape numbers: `v_t = shape_t - shape_(t-1)` if frames `t` and `t-1` are both present, otherwise 0. The first frame's velocity is 0.

### Step 11. Assemble

Missing frames get 0 for every number except "hand present", which is 0. Each frame becomes 129 numbers, in this order:

| Index | Count | What |
|---|---|---|
| 0 to 62 | 63 | Shape: `x0, y0, z0, x1, y1, z1, ... x20, y20, z20` after steps 5 to 8. Indices 0 to 2 (the wrist) are always 0; they are kept to keep the layout simple |
| 63 to 125 | 63 | Velocity, same order |
| 126, 127 | 2 | Wrist path x, y |
| 128 | 1 | Hand present: 1 or 0 |

Output: an array of shape (frames, 129), float32.

---

## 3. Which clips to keep

A clip is kept only if it is valid (steps 3 and 8) and has **at least 2 present frames per character** of its label (after step 4, with spaces removed from the label). This is checked on training clips. In the browser the same test decides "Lost track of your hand, try that word again".

---

## 4. Labels for the word model

- Lowercase, spaces removed. Digits and punctuation stay.
- The competition's character map gives space index 0 and the other 58 characters 1 to 58. With spaces removed, **the CTC blank takes index 0** and every other character keeps its original index. The model has 59 outputs.

---

## 5. Single-letter model input

The letter model sees one frame at a time, so it uses a simpler version:

- Steps 1, 5, 6 and 7 as above (no resampling, no gap filling, no velocity, no wrist path).
- Scale **per frame**: divide by that frame's own 3D distance from point 0 to point 9 (x, y and z, after step 5). Unlike the 2D distance, it does not shrink toward 0 when the hand points at the camera.
- Output: the 63 shape numbers. Frames with no hand are skipped, not zeroed. So is a frame whose own 3D distance from point 0 to point 9 is below `1e-6`.

---

## 6. Augmentation (training only, not part of the parity tests)

Fresh random values per clip. Two stages:

**Before step 3**, on the 30 fps clip (for own recordings, after step 2):

- stretch or squeeze time by a factor drawn uniformly from 0.8 to 1.25, using the step 2 resampling rule (frame `n` is placed at `n * factor * 1000 / 30` ms, then resampled to 30 fps);
- then drop about 10% of frames by marking them missing.

Steps 3 to 6 then run as normal, so trimming and the filling of 1 to 3 frame gaps treat these frames like those of a laggy camera.

**After step 6 and before step 7:**

- rotate all points around the wrist in the x-y plane by up to ±15 degrees;
- stretch x alone by 0.9 to 1.1;
- add Gaussian noise ("jitter") to every coordinate, with a standard deviation of 0.01 of `s` measured (as in step 8) on the clip just before the noise is added, so the noise is about 0.01 in final units.

Then steps 7 to 11 run as normal, so velocity and the present flag see the augmented clip.

There is no uniform scaling: step 8 divides by the hand size, which would cancel it exactly.

**Letter model (section 5).** Separate and simpler, in `scripts/train_letters.py`, with fresh random angles per frame each epoch, all about the wrist: first a turn toward or away from the camera of up to ±30 degrees about the y axis (x and z change), then, separately drawn, up to ±30 degrees about the x axis (y and z change), then a turn in the x-y plane of up to ±35 degrees (z unchanged). Turns keep every length, so the 3D hand size is unchanged and turning the finished section 5 numbers equals turning the landmarks. There is no scaling or noise. `results/letters.md` explains the ranges.

---

## 7. Parity tests

- Fixtures live in `tests/fixtures/` and are **never** made from competition data (rule 7.B). Committed fixtures are synthetic only: clips generated with a fixed random seed.
- My own recordings are never committed, and parity is checked on the synthetic fixtures only: `public-site/src/camera/hands.test.ts` reads `tests/fixtures/features/recording_*.json`.
- Python writes the expected output for each fixture. The TypeScript test reads the same fixtures and compares within `1e-4`.
- Edge cases each fixture set must cover: a left hand; two hands in one frame; a gap of exactly 3 frames (filled) and of 4 (not filled); missing frames at both ends; uneven timestamps including a 66 ms jump; a clip that becomes invalid; a frame time exactly on the 30 fps grid.

---

## 8. Decisions (approved on 2026-12-08)

1. **2D scale** (step 8). Uses x and y only for hand size, because z is noisy.
2. **Resample before filling** (steps 2 and 4), with "copy the nearer frame" when either neighbour is missing.
3. **Tutor margin**. Build two versions: the mean margin over a letter's aligned frames, and the margin at its single best frame. Choose between them on validation data (detection rate at the chosen false alarm rate) and record the choice in the preregistration. "Best other letter" never includes blank, and hints only name the letters a to z.
