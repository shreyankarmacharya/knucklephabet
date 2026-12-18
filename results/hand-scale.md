# Hand size in features-spec section 5

Made by `uv run python scripts/hand_scale.py`. Numbers only. Section 5 is the
single-letter model input; step 8 (word model) is checked separately at the end.

Sizes are in frame heights after steps 5 to 7. 2D = flat distance from point 0 to
point 9 (x, y). 3D = the same with z. Own recordings: the top folder of
`~/Datasets/own-recordings/` (p1 only). Competition: the local 5,000-clip
`train_subset` of the hand-only extract (raw landmarks, float16).

## 1. How often the 2D size collapses

Per present frame. Ratio = 2D / 3D. The last two share columns compare 2D with the
median 2D size of the same clip instead.

| Data | Frames | Ratio 0.1% | Ratio 1% | Ratio 5% | Ratio median | 2D < 0.75 x 3D | 2D < 0.5 x 3D | 2D < 0.25 x 3D | 2D < 0.1 x 3D | 2D < 0.5 x clip median | 2D < 0.25 x clip median | Smallest 2D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Own letters (p1) | 5,762 | 0.228 | 0.344 | 0.588 | 0.998 | 8.30% | 3.16% | 0.17% | 0.00% | 0.00% | 0.00% | 0.0777 |
| Own words (p1) | 4,033 | 0.085 | 0.443 | 0.790 | 0.998 | 4.56% | 1.56% | 0.27% | 0.12% | 3.12% | 0.35% | 0.0039 |
| Competition train subset | 467,450 | 0.263 | 0.622 | 0.838 | 0.988 | 2.51% | 0.43% | 0.09% | 0.02% | 0.82% | 0.15% | 0.0005 |

## 2. Candidate fixes

Changed = frames whose size differs from today's 2D size by more than 1%.
Largest = the largest absolute feature value. Blown up = frames with a feature above
4 (fingertips sit about 2 hand sizes from the wrist). Jitter = median
frame-to-frame change of the size within a clip (0 by construction for the clip
median); it includes real movement, so compare candidates within a row group.

| Data | Hand size | Changed | Largest | Blown up | Jitter |
|---|---|---|---|---|---|
| Own letters (p1) | 2D per frame (spec 1.4) | 0.00% | 11.6 | 2.864% | 0.42% |
| Own letters (p1) | 3D per frame | 20.96% | 2.0 | 0.000% | 0.42% |
| Own letters (p1) | 2D clip median | 42.57% | 6.8 | 3.332% | 0.00% |
| Own letters (p1) | 2D with floor 0.05 | 0.00% | 11.6 | 2.864% | 0.42% |
| Own words (p1) | 2D per frame (spec 1.4) | 0.00% | 85.6 | 0.843% | 0.64% |
| Own words (p1) | 3D per frame | 19.76% | 2.6 | 0.000% | 0.63% |
| Own words (p1) | 2D clip median | 81.58% | 2.7 | 0.000% | 0.00% |
| Own words (p1) | 2D with floor 0.05 | 0.22% | 10.4 | 0.843% | 0.64% |
| Competition train subset | 2D per frame (spec 1.4) | 0.00% | 262.0 | 0.292% | 5.62% |
| Competition train subset | 3D per frame | 53.79% | 4.8 | 0.001% | 4.78% |
| Competition train subset | 2D clip median | 90.79% | 6.4 | 0.004% | 0.00% |
| Competition train subset | 2D with floor 0.05 | 0.37% | 8.2 | 0.160% | 5.55% |

Floor 0.05 on the competition subset: it changes 0.38% of frames; 14.1% of those were not collapsed (2D > 0.9 x 3D, a small hand far from the camera), and it catches 55.8% of the frames with 2D < 0.5 x 3D.

### Held letters (own, 24 takes, one person in one seat)

Median size per take, across the 24 letters. Ideally the same for every letter.
Within = median over takes of (standard deviation / median) of the size.

| Hand size | Smallest take | Largest take | Largest / smallest | Within |
|---|---|---|---|---|
| 2D per frame (spec 1.4) | 0.136 | 0.312 | 2.28 | 1.20% |
| 3D per frame | 0.209 | 0.350 | 1.67 | 1.18% |
| 2D clip median | 0.136 | 0.312 | 2.28 | 0.00% |
| 2D with floor 0.05 | 0.136 | 0.312 | 2.28 | 1.20% |

### The p1_word_jump frame and the own-recording parity test

The jump frame is the frame with the smallest 2D size in p1_word_jump. Parity gap =
the largest difference, over all own recordings, between letter features computed in
float32 from float32 landmarks (as Python does) and in float64 then stored as float32
(as TypeScript does). The test allows 0.0001.

| Hand size | Size at jump frame | Largest feature there | Parity gap |
|---|---|---|---|
| 2D per frame (spec 1.4) | 0.0039 | 85.6 | 5.4e-04 (fails) |
| 3D per frame | 0.1566 | 2.1 | 4.8e-07 (passes) |
| 2D clip median | 0.2281 | 1.5 | 9.5e-07 (passes) |
| 2D with floor 0.05 | 0.0500 | 6.6 | 3.8e-06 (passes) |

On main (spec 1.3) the real test fails at 10.16, not 5.4e-4: the stored Python
outputs in `parity/` were written with the spec 1.4 hand choice, which picks a
different copy of a duplicated hand in p1_word_happy and p1_word_jump. With 1.4
merged, only the 5.4e-4 above remains.

## 3. Step 8 (word model) for comparison

Step 8 divides by the mean 2D size over the whole clip. Ratio = that mean / the mean
3D size. Largest = largest absolute shape value (indices 0 to 62) of the word features.

| Data | Valid clips | Ratio smallest | Ratio 1% | Ratio median | Largest | Clips above 4 |
|---|---|---|---|---|---|---|
| Own words (p1) | 30 | 0.822 | 0.832 | 0.996 | 3.2 | 0.00% |
| Competition train subset | 5,000 | 0.351 | 0.749 | 0.971 | 5.0 | 0.20% |

## 4. Recommendation (2026-12-09)

- **Use the 3D size in section 5.** It is the only candidate that fixes both the
  single collapsed frames (p1_word_jump, apple, happy) and whole takes that point at
  the camera (P: no blown-up frames left in own letters). It brings the parity gap
  from 5.4e-4 to 4.8e-7 without touching the tolerance, and adds no measurable
  jitter, so z at point 9 is not noisy enough to matter. It needs no history, so the
  live letter page keeps working one frame at a time.
- Known cost: z overshoots at steep angles (P reads 0.350 against about 0.27 for
  upright letters), so 3D narrows the spread across held letters but does not remove
  it. Leaving P and Q out, both 2D and 3D spread about 1.5x, most likely the
  distance from the camera changing between takes.
- **Not the clip median:** whole P takes stay blown up (3.3% of own letter frames),
  and the browser would need a window of recent frames.
- **Not the floor:** it never reaches P (smallest 2D 0.078), catches only about half
  of the collapsed competition frames, and about 1 in 7 frames it changes are small
  hands far from the camera, not collapsed ones.
- **Retraining cost:** section 5 feeds only the letter model. The word models (GRU,
  transformer) use step 8, which section 5 does not touch, so they need no
  retraining. Only the letter model is retrained: a small model on about 5,800
  own frames, run locally with no Kaggle GPU.
- **Step 8 can stay as it is.** The mean over a clip absorbs collapsed frames: its
  largest value is 5.0 on the competition subset and 3.2 on own words. Revisit it
  only if the word models are retrained for another reason.
