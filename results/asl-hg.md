# ASL-HG: the letter model on 10 new people

**Next step:** none for ASL-HG; the comparison below is complete.

Numbers only. Rule and folds were written first: `docs/preregistration-asl-hg.md`. Rerun with `scripts/asl_hg.py` (see its docstring).

## Data

ASL-HG (Mendeley Data, DOI 10.17632/j4y5w2c8w9.1, CC BY 4.0, by Pranto, Islam, Akbor, Ghosh, Alam, Chaki and Islam): 100 photos per person per class from 10 volunteers (P1 to P10), Dhaka, 2025. Only the 24 still letters are used (no J, Z or digits): 24,000 photos. The participants' consent covered research and academic use, so they are used here only for this educational research tool; the photos and landmarks stay in `~/Datasets/asl-hg/` and are never committed or shared.

Each photo is 300 x 300 pixels. MediaPipe Hand Landmarker ran with the site's model file (`hand_landmarker/float16/1`), 2 hands and default confidence settings, but in IMAGE mode instead of the site's VIDEO mode: photos are single frames, so there is no tracking from the previous frame. Then `choose_hand` (spec step 1) with each person's most common hand label as the signing hand, and `letter_features` (section 5). Section 5 uses no time steps (no resampling, gap filling or smoothing), so nothing in it assumes video; the only video-only part of the pipeline is the live 10-frame smoothing, which has no photo equivalent, so every figure here is per photo.

Visual check (5 people per letter against the chart): every letter uses the standard ASL handshape and every hand is a right hand, but G, H, P and Q face a different way from ours (measured below). A mirrored photo would only flip the hand label, and section 5 mirrors left-labelled hands, so the features do not depend on mirroring.

### Hand detection

| Person | Photos | Hand found | Two hands found | Signing hand (most common label) |
|---|---|---|---|---|
| P1 | 2400 | 100.0% | 0.0% | right |
| P2 | 2400 | 100.0% | 0.0% | right |
| P3 | 2400 | 99.9% | 0.0% | right |
| P4 | 2400 | 100.0% | 0.0% | right |
| P5 | 2400 | 100.0% | 0.0% | right |
| P6 | 2400 | 100.0% | 0.0% | right |
| P7 | 2400 | 100.0% | 0.0% | right |
| P8 | 2400 | 99.3% | 0.0% | right |
| P9 | 2400 | 100.0% | 1.7% | right |
| P10 | 2400 | 100.0% | 0.0% | right |
| all | 24000 | 99.9% | 0.2% | |

Hand found, by letter (all 10 people):

| A | B | C | D | E | F | G | H | I | K | L | M | N | O | P | Q | R | S | T | U | V | W | X | Y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

Person and letter pairs below 90%: P8 H 83.0%.

## The shipped model on all 10 people (free new-person test)

The file shipped before this work, `site/public/models/letters.onnx` (sha1 `2be0ba6ac6ca8664f74879703f6aa526163f4364`, trained on p1, p3 and mined letters, never on ASL-HG), reads every usable photo: 80.6% of 23980 photos, per-letter mean 80.5%.

| Person | Photos | Accuracy | Per-letter mean |
|---|---|---|---|
| P1 | 2400 | 79.1% | 79.1% |
| P2 | 2400 | 77.0% | 77.0% |
| P3 | 2397 | 75.1% | 75.1% |
| P4 | 2400 | 85.9% | 85.9% |
| P5 | 2400 | 79.3% | 79.3% |
| P6 | 2400 | 75.2% | 75.2% |
| P7 | 2400 | 83.7% | 83.7% |
| P8 | 2383 | 81.2% | 80.7% |
| P9 | 2400 | 85.9% | 85.9% |
| P10 | 2400 | 83.6% | 83.6% |

Lowest person, per-letter mean: 75.1%. (shipped file)

Most common confusions:

| Signed | Read as | Photos | Share of that letter's photos |
|---|---|---|---|
| G | K | 847 | 84.7% |
| H | U | 679 | 69.1% |
| C | O | 424 | 42.4% |
| X | T | 314 | 31.4% |
| Q | P | 273 | 27.3% |
| X | D | 219 | 21.9% |
| H | V | 203 | 20.7% |
| R | U | 170 | 17.1% |
| S | N | 134 | 13.4% |
| E | M | 119 | 11.9% |

## Letter conventions differ for G, H, P and Q (the comparison was stopped here)

G is read as K and H as U on nearly every photo. Measured on the 63 features (after mirroring, so +x is the same side for every right hand): ASL-HG's G, H and P point the opposite way along x from p1's and the mined signers', with the palm turned the other way. Q points down in all three but leans the other way. Letters that point up or make a fist (A, K, U) agree in all three, so the photos are not simply mirrored: these 4 sideways and downward letters are signed turned around the vertical axis. The task said to stop and report when conventions differ, so the preregistered training comparison was not run (a partial run was stopped and its results deleted).

| Letter | Source | Frames or photos | Index points to +x | Palm normal z above 0 |
|---|---|---|---|---|
| G | ASL-HG | 1000 | 0.0% | 0.0% |
| G | p1 | 681 | 100.0% | 68.0% |
| G | mined | 2413 | 99.9% | 77.6% |
| H | ASL-HG | 983 | 0.0% | 0.3% |
| H | p1 | 662 | 100.0% | 100.0% |
| H | mined | 4010 | 100.0% | 96.3% |
| P | ASL-HG | 1000 | 0.0% | 0.0% |
| P | p1 | 424 | 52.4% | 42.7% |
| P | mined | 1373 | 98.8% | 70.6% |
| Q | ASL-HG | 1000 | 0.1% | 0.5% |
| Q | p1 | 495 | 69.7% | 86.7% |
| Q | mined | 36 | 97.2% | 13.9% |
| A | ASL-HG | 1000 | 37.3% | 0.0% |
| A | p1 | 655 | 0.0% | 0.0% |
| A | mined | 13887 | 91.7% | 0.5% |
| K | ASL-HG | 1000 | 69.9% | 0.0% |
| K | p1 | 572 | 100.0% | 38.1% |
| K | mined | 2084 | 83.7% | 1.5% |
| U | ASL-HG | 1000 | 54.9% | 0.0% |
| U | p1 | 680 | 87.8% | 0.0% |
| U | mined | 3225 | 85.2% | 0.2% |

Without G, H, P and Q, the shipped file reads 89.2% of 19997 photos (per-letter mean 89.2%; lowest person 82.5%). Per letter, all 24, shipped file:

| A | B | C | D | E | F | G | H | I | K | L | M | N | O | P | Q | R | S | T | U | V | W | X | Y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 100 | 58 | 100 | 88 | 100 | 0 | 0 | 100 | 89 | 100 | 93 | 92 | 100 | 78 | 72 | 83 | 64 | 83 | 100 | 100 | 100 | 43 | 90 |

## Training with ASL-HG (the preregistered comparison, 20 letters)

ASL-HG is scored on its 20 letters other than G, H, P and Q (the preregistration's amendment), each person read by models that never saw them (leave-two-people-out, as preregistered).

Baseline: the shipped recipe (p1 and p3 takes, mined letters as 'p1 half of each letter'). Candidate: the same plus every usable ASL-HG photo of the people not held out, trained every epoch like own takes; the mined sample per epoch keeps its size. 5 folds per seed, each holding out 2 ASL-HG people, one mined signer group, and one p1 round or p3 (fold 4: no own data). Seeds 0, 1 and 2; means over seeds. 'Allowed' is the baseline's seed spread (largest minus smallest).

| Check | Baseline | Candidate | Allowed | Passed |
|---|---|---|---|---|
| ASL-HG new people, per-letter mean (must gain) | 89.4% | 97.0% | 2.5% | yes |
| Strangers, per-letter mean | 87.4% | 87.7% | 0.4% | yes |
| p1 held-out rounds, per frame | 94.4% | 95.0% | 0.8% | yes |
| p1 held-out rounds, smoothed | 95.1% | 95.5% | 1.0% | yes |
| p1 worst letter drop (C) | 79.6% | 77.8% | 10.0% | yes |
| p3 held out, per frame | 92.3% | 91.3% | 5.8% | yes |
| p3 held out, smoothed | 93.0% | 92.0% | 6.3% | yes |

**Decision: the candidate wins; `letters.onnx` is retrained on everything (seed 0).**

`site/public/models/letters.onnx` now: sha1 `6492f95fe889cfc08a640420911facae6d2fc7df` (rebuild it with `uv run python scripts/asl_hg.py ship`; `train_letters.py --asl-hg` trains the same recipe but gives a different file, because its evaluations run first and change the random state). `results/letters.md` still describes the model before ASL-HG.

**How far to trust the ASL-HG gain.** The held-out ASL-HG people are new people, but they share the dataset's setup (one phone, cropped 300 x 300 photos, mostly plain walls, the same way of holding each letter), so training on the other 8 teaches that setup as well as their hands. The gain for a new learner on a webcam will be smaller. The stranger proxy, p1 and p3 are the outside checks: they stay level. p3's seed spread is wide (about 6 points: her 14 takes are few), so check 4 is a loose test; her mean is 1 point lower with ASL-HG.

Per seed (baseline / candidate):

| Measure | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| ASL-HG per-letter mean | 88.1% / 97.8% | 89.5% / 96.4% | 90.6% / 96.8% |
| Strangers per-letter mean | 87.7% / 87.8% | 87.3% / 87.5% | 87.3% / 87.9% |
| p1 rounds per frame | 94.1% / 94.6% | 94.3% / 95.9% | 94.9% / 94.5% |
| p1 rounds smoothed | 94.6% / 95.3% | 94.9% / 96.4% | 95.6% / 94.9% |
| p3 per frame | 88.7% / 93.1% | 94.4% / 92.2% | 93.9% / 88.6% |
| p3 smoothed | 88.9% / 94.1% | 95.2% / 93.1% | 95.0% / 88.9% |

### ASL-HG people held out, by person (mean over seeds)

Baseline:

| Person | Photos | Accuracy | Per-letter mean |
|---|---|---|---|
| P1 | 2000 | 83.2% | 83.2% |
| P2 | 2000 | 80.0% | 80.0% |
| P3 | 1997 | 87.0% | 87.0% |
| P4 | 2000 | 91.7% | 91.7% |
| P5 | 2000 | 85.2% | 85.2% |
| P6 | 2000 | 92.4% | 92.4% |
| P7 | 2000 | 94.9% | 94.9% |
| P8 | 2000 | 90.2% | 90.2% |
| P9 | 2000 | 95.9% | 95.9% |
| P10 | 2000 | 93.8% | 93.8% |

Lowest person, per-letter mean: 80.0%. (baseline)

Candidate:

| Person | Photos | Accuracy | Per-letter mean |
|---|---|---|---|
| P1 | 2000 | 96.0% | 96.0% |
| P2 | 2000 | 93.1% | 93.1% |
| P3 | 1997 | 97.8% | 97.8% |
| P4 | 2000 | 100.0% | 100.0% |
| P5 | 2000 | 95.9% | 95.9% |
| P6 | 2000 | 100.0% | 100.0% |
| P7 | 2000 | 98.0% | 98.0% |
| P8 | 2000 | 94.2% | 94.2% |
| P9 | 2000 | 99.3% | 99.3% |
| P10 | 2000 | 95.9% | 95.9% |

Lowest person, per-letter mean: 93.1%. (candidate)

### By letter (ASL-HG held out)

| Letter | Photos | Shipped file | Baseline | Candidate | Most often read as (last column, first seed) |
|---|---|---|---|---|---|
| A | 1000 | 100.0% | 100.0% | 100.0% | none |
| B | 1000 | 100.0% | 97.5% | 100.0% | none |
| C | 1000 | 57.6% | 55.5% | 90.6% | O 1.5% |
| D | 1000 | 100.0% | 100.0% | 100.0% | none |
| E | 1000 | 87.8% | 90.4% | 99.9% | M 0.1% |
| F | 1000 | 100.0% | 99.9% | 100.0% | none |
| I | 1000 | 100.0% | 100.0% | 100.0% | none |
| K | 1000 | 89.4% | 76.6% | 100.0% | none |
| L | 1000 | 100.0% | 100.0% | 100.0% | none |
| M | 1000 | 93.0% | 97.8% | 94.0% | N 4.2% |
| N | 1000 | 92.5% | 83.7% | 86.7% | M 8.0%, T 1.4% |
| O | 1000 | 100.0% | 100.0% | 100.0% | none |
| R | 997 | 82.8% | 92.7% | 100.0% | U 0.1% |
| S | 1000 | 64.4% | 87.5% | 91.6% | N 9.6% |
| T | 1000 | 83.3% | 63.0% | 84.3% | N 9.8%, S 4.5% |
| U | 1000 | 100.0% | 98.3% | 100.0% | none |
| V | 1000 | 100.0% | 100.0% | 100.0% | none |
| W | 1000 | 100.0% | 100.0% | 100.0% | none |
| X | 1000 | 42.6% | 55.7% | 100.0% | none |
| Y | 1000 | 90.0% | 90.0% | 93.8% | I 3.8% |

### Candidate's most common confusions (ASL-HG held out, seed 0)

| Signed | Read as | Photos | Share of that letter's photos |
|---|---|---|---|
| T | N | 98 | 9.8% |
| S | N | 96 | 9.6% |
| N | M | 80 | 8.0% |
| T | S | 45 | 4.5% |
| M | N | 42 | 4.2% |
| Y | I | 38 | 3.8% |
| C | O | 15 | 1.5% |
| N | T | 14 | 1.4% |
| E | M | 1 | 0.1% |
| R | U | 1 | 0.1% |

### p1 held-out rounds by letter (mean over seeds)

| Letter | Baseline | Candidate |
|---|---|---|
| A | 100.0% | 100.0% |
| B | 100.0% | 99.6% |
| C | 79.6% | 77.8% |
| D | 99.7% | 98.3% |
| E | 84.6% | 85.6% |
| F | 98.8% | 99.1% |
| G | 100.0% | 98.7% |
| H | 100.0% | 100.0% |
| I | 100.0% | 100.0% |
| K | 63.5% | 66.1% |
| L | 99.8% | 100.0% |
| M | 93.1% | 93.5% |
| N | 97.4% | 96.0% |
| O | 95.7% | 97.1% |
| P | 100.0% | 100.0% |
| Q | 100.0% | 100.0% |
| R | 93.3% | 93.5% |
| S | 84.8% | 88.3% |
| T | 90.6% | 94.3% |
| U | 96.7% | 98.7% |
| V | 87.7% | 91.1% |
| W | 100.0% | 100.0% |
| X | 99.8% | 99.9% |
| Y | 99.6% | 100.0% |

**Update (2026-12-10):** the export now strips build details (`scripts/onnx_files.py`), because PyTorch wrote the exporting code's folder paths into the file. The shipped file is now sha1 `426b1382cc043317fcb90038d64da7b7bad196ab`: the same weights as `6492f95f` with outputs identical to the last digit, and `uv run python scripts/asl_hg.py ship` reproduces it exactly from any folder. The word model was cleaned the same way (sha1 `88f6a7ec`, same weights and outputs).
