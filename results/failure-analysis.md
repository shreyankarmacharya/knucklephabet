# Where the shipped letter model fails

Analysis only: nothing here is shipped and no model file changed. Numbers only (competition rule 7.B); rerun with `uv run python scripts/failure_analysis.py run` then `report`.

## Setup

The shipped file (`site/public/models/letters.onnx`, sha1 `426b1382`) trained on every group below, so it cannot be scored on them. Instead, every frame is read by a model trained with the same recipe (`asl_hg.ship`: p1 and p3 takes, mined letters as 'p1 half of each letter', ASL-HG's 20 letters) on everything except that frame's group, using the ASL-HG comparison's 5 folds: fold f holds out mined signer group f, ASL-HG people 2f+1 and 2f+2, and p1 round f (f < 3) or all of p3 (f = 3). Seed 0; the figures are per frame (no 10-frame smoothing).

- strangers: the 106 mined competition signers at the chosen cut-off (surest frame and its neighbours).
- asl-hg: the 10 ASL-HG people's usable photos of the 20 letters that face our way (no G, H, P, Q).
- p1: p1's three held-out rounds (still takes, first and second varied take).
- p3: p3's 13 recorded letters. Her takes of B, C, F, G, H, I, K, L, P, Q, Y and all of p2's files are reserved for docs/preregistration-p2.md and were never opened.

| Set | Frames | People | Letters | Per frame | Per-letter mean |
|---|---|---|---|---|---|
| strangers | 141936 | 106 | 24 | 87.4% | 87.8% |
| asl-hg | 19997 | 10 | 20 | 97.8% | 97.8% |
| p1 | 14590 | 1 | 24 | 94.6% | 94.5% |
| p3 | 2909 | 1 | 13 | 93.1% | 93.5% |

Other seeds, same folds (for spread):

- probs-seed1: strangers per-letter mean 87.5%, asl-hg per-letter mean 96.4%, p1 per-letter mean 95.8%, p3 per-letter mean 92.4%
- probs-seed2: strangers per-letter mean 87.9%, asl-hg per-letter mean 96.8%, p1 per-letter mean 94.4%, p3 per-letter mean 89.1%

## 1. Which letters are confused

**strangers** (17921 wrong frames of 141936):

| Signed | Read as | Frames | Share of signed letter | Share of all errors |
|---|---|---|---|---|
| R | U | 1484 | 14.6% | 8.3% |
| E | C | 1444 | 9.0% | 8.1% |
| E | O | 1129 | 7.1% | 6.3% |
| I | Y | 612 | 5.8% | 3.4% |
| O | E | 420 | 3.6% | 2.3% |
| E | M | 419 | 2.6% | 2.3% |
| A | T | 387 | 2.8% | 2.2% |
| S | A | 372 | 3.8% | 2.1% |
| D | O | 369 | 7.7% | 2.1% |
| U | R | 315 | 9.8% | 1.8% |
| A | S | 306 | 2.2% | 1.7% |
| M | O | 272 | 5.2% | 1.5% |

**asl-hg** (430 wrong frames of 19997):

| Signed | Read as | Frames | Share of signed letter | Share of all errors |
|---|---|---|---|---|
| T | N | 98 | 9.8% | 22.8% |
| S | N | 96 | 9.6% | 22.3% |
| N | M | 80 | 8.0% | 18.6% |
| T | S | 45 | 4.5% | 10.5% |
| M | N | 42 | 4.2% | 9.8% |
| Y | I | 38 | 3.8% | 8.8% |
| C | O | 15 | 1.5% | 3.5% |
| N | T | 14 | 1.4% | 3.3% |
| E | M | 1 | 0.1% | 0.2% |
| R | U | 1 | 0.1% | 0.2% |

**p1** (786 wrong frames of 14590):

| Signed | Read as | Frames | Share of signed letter | Share of all errors |
|---|---|---|---|---|
| K | V | 170 | 29.7% | 21.6% |
| C | E | 128 | 26.4% | 16.3% |
| S | E | 71 | 12.2% | 9.0% |
| V | U | 61 | 8.9% | 7.8% |
| E | S | 59 | 9.4% | 7.5% |
| R | U | 50 | 7.4% | 6.4% |
| T | A | 38 | 5.5% | 4.8% |
| T | N | 32 | 4.7% | 4.1% |
| G | L | 27 | 4.0% | 3.4% |
| N | T | 25 | 3.9% | 3.2% |
| E | M | 19 | 3.0% | 2.4% |
| M | N | 19 | 2.8% | 2.4% |

**p3** (202 wrong frames of 2909):

| Signed | Read as | Frames | Share of signed letter | Share of all errors |
|---|---|---|---|---|
| N | S | 67 | 27.7% | 33.2% |
| N | T | 52 | 21.5% | 25.7% |
| O | E | 31 | 8.1% | 15.3% |
| X | D | 28 | 15.5% | 13.9% |
| X | O | 7 | 3.9% | 3.5% |
| M | E | 5 | 2.3% | 2.5% |
| X | S | 3 | 1.7% | 1.5% |
| A | S | 2 | 0.9% | 1.0% |
| M | S | 2 | 0.9% | 1.0% |
| O | C | 2 | 0.5% | 1.0% |
| R | X | 2 | 0.9% | 1.0% |
| R | K | 1 | 0.5% | 0.5% |

The same pairs across sets (share of the signed letter's frames read as the other letter; the union of each set's top 8):

| Pair (share of the signed letter's frames) | strangers | asl-hg | p1 | p3 |
|---|---|---|---|---|
| R read as U | 14.6% | 0.1% | 7.4% | 0.0% |
| E read as C | 9.0% | 0.0% | 0.0% | 0.0% |
| E read as O | 7.1% | 0.0% | 0.0% | 0.0% |
| I read as Y | 5.8% | 0.0% | 0.0% | not recorded |
| O read as E | 3.6% | 0.0% | 1.1% | 8.1% |
| E read as M | 2.6% | 0.1% | 3.0% | 0.0% |
| A read as T | 2.8% | 0.0% | 0.0% | 0.0% |
| S read as A | 3.8% | 0.0% | 0.0% | 0.0% |
| T read as N | 1.1% | 9.8% | 4.7% | 0.0% |
| S read as N | 0.9% | 9.6% | 0.3% | 0.0% |
| N read as M | 1.4% | 8.0% | 0.2% | 0.0% |
| T read as S | 2.0% | 4.5% | 0.1% | 0.0% |
| M read as N | 1.5% | 4.2% | 2.8% | 0.0% |
| Y read as I | 14.5% | 3.8% | 0.0% | not recorded |
| C read as O | 2.2% | 1.5% | 2.3% | not recorded |
| N read as T | 3.0% | 1.4% | 3.9% | 21.5% |
| K read as V | 0.1% | 0.0% | 29.7% | not recorded |
| C read as E | 2.5% | 0.0% | 26.4% | not recorded |
| S read as E | 1.9% | 0.0% | 12.2% | 0.0% |
| V read as U | 1.1% | 0.0% | 8.9% | 0.0% |
| E read as S | 1.1% | 0.0% | 9.4% | 0.0% |
| T read as A | 3.0% | 0.0% | 5.5% | 0.0% |
| N read as S | 0.3% | 0.0% | 0.0% | 27.7% |
| X read as D | 1.4% | 0.0% | 0.0% | 15.5% |
| X read as O | 0.7% | 0.0% | 0.0% | 3.9% |
| M read as E | 1.8% | 0.0% | 0.0% | 2.3% |
| X read as S | 0.9% | 0.0% | 0.0% | 1.7% |
| A read as S | 2.2% | 0.0% | 0.0% | 0.9% |

Seed check: each set's top 5 pairs under every seed (share of the signed letter's frames):

| Set | Pair | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| strangers | R read as U | 14.6% | 11.9% | 8.5% |
| strangers | E read as C | 9.0% | 11.2% | 7.7% |
| strangers | E read as O | 7.1% | 11.4% | 8.0% |
| strangers | I read as Y | 5.8% | 7.2% | 6.6% |
| strangers | O read as E | 3.6% | 3.0% | 2.7% |
| asl-hg | T read as N | 9.8% | 3.2% | 9.8% |
| asl-hg | S read as N | 9.6% | 10.0% | 4.2% |
| asl-hg | N read as M | 8.0% | 7.3% | 14.6% |
| asl-hg | T read as S | 4.5% | 10.0% | 9.9% |
| asl-hg | M read as N | 4.2% | 6.4% | 7.5% |
| p1 | K read as V | 29.7% | 36.5% | 35.5% |
| p1 | C read as E | 26.4% | 11.8% | 16.9% |
| p1 | S read as E | 12.2% | 11.0% | 10.5% |
| p1 | V read as U | 8.9% | 0.0% | 17.3% |
| p1 | E read as S | 9.4% | 11.0% | 3.0% |
| p3 | N read as S | 27.7% | 40.9% | 59.5% |
| p3 | N read as T | 21.5% | 0.4% | 4.5% |
| p3 | O read as E | 8.1% | 2.3% | 16.4% |
| p3 | X read as D | 15.5% | 17.1% | 48.1% |
| p3 | X read as O | 3.9% | 0.6% | 0.6% |

## 2. Does accuracy depend on angle, distance or jitter?

Orientation is measured on the 63 features (after mirroring to a right hand): roll is the palm's long axis in the image (0 = fingers up), tilt is how far it leans toward or away from the camera, palm turn is the angle between the palm's normal and the camera axis. 'From usual' is the difference from that letter's centre over all strangers (circular mean for roll, median for tilt and palm turn); 'total turn' is the single 3D angle between the hand's axes and the strangers' mean axes for the letter. 'Expected from letter mix' is the accuracy the bin would have if every frame scored its letter's overall accuracy in that set: a bin is worse than its letters only when accuracy is below it.

### Orientation: total turn from the letter's usual orientation (degrees)

strangers:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 15 | 94918 | 90.2% | 87.1% |
| 15 to 30 | 36925 | 84.1% | 87.8% |
| 30 to 45 | 6268 | 79.3% | 89.1% |
| 45 to 60 | 2109 | 75.4% | 89.2% |
| 60 to 90 | 1125 | 54.8% | 88.5% |
| 90 to 181 | 591 | 26.1% | 88.1% |

asl-hg:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 15 | 5950 | 96.9% | 96.3% |
| 15 to 30 | 10560 | 97.8% | 98.3% |
| 30 to 45 | 1352 | 100.0% | 98.4% |
| 45 to 60 | 639 | 99.7% | 99.3% |
| 60 to 90 | 1121 | 98.8% | 99.8% |
| 90 to 181 | 375 | 100.0% | 99.8% |

p1:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 15 | 4868 | 95.2% | 94.3% |
| 15 to 30 | 6562 | 92.7% | 94.3% |
| 30 to 45 | 802 | 98.1% | 96.8% |
| 45 to 60 | 696 | 99.0% | 97.2% |
| 60 to 90 | 1331 | 96.2% | 97.8% |
| 90 to 181 | 331 | 100.0% | 82.2% |

p3:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 15 | 553 | 89.2% | 87.2% |
| 15 to 30 | 2155 | 95.3% | 94.9% |
| 30 to 45 | 121 | 96.7% | 91.4% |
| 45 to 60 | 52 | 82.7% | 89.3% |
| 60 to 90 | 28 | 3.6% | 79.0% |
| 90 to 181 | 0 | n/a | n/a |

### Orientation: roll from usual (absolute) (degrees)

strangers:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 102191 | 88.5% | 87.1% |
| 10 to 20 | 32007 | 86.1% | 87.7% |
| 20 to 30 | 5958 | 80.7% | 88.9% |
| 30 to 45 | 1555 | 72.5% | 89.6% |
| 45 to 181 | 225 | 57.3% | 88.8% |

asl-hg:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 9492 | 97.1% | 97.3% |
| 10 to 20 | 7183 | 99.1% | 98.5% |
| 20 to 30 | 2254 | 95.7% | 97.6% |
| 30 to 45 | 968 | 100.0% | 98.3% |
| 45 to 181 | 100 | 100.0% | 100.0% |

p1:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 9023 | 93.5% | 94.5% |
| 10 to 20 | 3714 | 95.9% | 95.1% |
| 20 to 30 | 1053 | 96.0% | 90.9% |
| 30 to 45 | 218 | 100.0% | 95.7% |
| 45 to 181 | 582 | 100.0% | 100.0% |

p3:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 2025 | 94.1% | 94.5% |
| 10 to 20 | 864 | 90.5% | 89.4% |
| 20 to 30 | 20 | 100.0% | 99.3% |
| 30 to 45 | 0 | n/a | n/a |
| 45 to 181 | 0 | n/a | n/a |

### Orientation: tilt toward camera from usual (absolute) (degrees)

strangers:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 123970 | 88.9% | 87.2% |
| 10 to 20 | 12923 | 79.7% | 88.2% |
| 20 to 30 | 3466 | 72.2% | 88.9% |
| 30 to 45 | 1322 | 67.3% | 89.3% |
| 45 to 181 | 255 | 54.9% | 90.4% |

asl-hg:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 13750 | 97.6% | 97.6% |
| 10 to 20 | 5439 | 98.2% | 98.3% |
| 20 to 30 | 752 | 99.7% | 99.5% |
| 30 to 45 | 56 | 100.0% | 99.1% |
| 45 to 181 | 0 | n/a | n/a |

p1:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 11089 | 93.3% | 93.4% |
| 10 to 20 | 2427 | 99.2% | 98.4% |
| 20 to 30 | 436 | 93.8% | 97.2% |
| 30 to 45 | 516 | 100.0% | 99.9% |
| 45 to 181 | 122 | 100.0% | 100.0% |

p3:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 1889 | 91.1% | 92.4% |
| 10 to 20 | 981 | 96.6% | 94.5% |
| 20 to 30 | 39 | 100.0% | 91.4% |
| 30 to 45 | 0 | n/a | n/a |
| 45 to 181 | 0 | n/a | n/a |

### Orientation: palm turn from usual (absolute) (degrees)

strangers:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 105441 | 89.5% | 87.3% |
| 10 to 20 | 23602 | 84.3% | 87.3% |
| 20 to 30 | 7013 | 80.9% | 88.5% |
| 30 to 45 | 4060 | 73.3% | 88.9% |
| 45 to 91 | 1820 | 60.6% | 87.8% |

asl-hg:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 10969 | 97.6% | 96.9% |
| 10 to 20 | 5657 | 97.4% | 98.9% |
| 20 to 30 | 758 | 99.9% | 98.0% |
| 30 to 45 | 1256 | 99.9% | 99.4% |
| 45 to 91 | 1357 | 99.0% | 99.7% |

p1:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 6536 | 94.7% | 94.3% |
| 10 to 20 | 5570 | 92.7% | 94.6% |
| 20 to 30 | 1000 | 99.4% | 98.6% |
| 30 to 45 | 557 | 99.6% | 91.2% |
| 45 to 91 | 927 | 97.2% | 94.7% |

p3:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 10 | 877 | 85.4% | 85.0% |
| 10 to 20 | 1481 | 98.9% | 97.5% |
| 20 to 30 | 371 | 93.5% | 96.0% |
| 30 to 45 | 159 | 81.8% | 89.1% |
| 45 to 91 | 21 | 81.0% | 89.1% |

### Orientation: palm turn from the camera (absolute, degrees; 0 = palm square on)

strangers:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 30 | 107662 | 88.8% | 87.2% |
| 30 to 60 | 28207 | 83.4% | 87.4% |
| 60 to 91 | 6067 | 80.1% | 90.1% |

asl-hg:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 30 | 17141 | 98.2% | 97.8% |
| 30 to 60 | 1442 | 92.2% | 96.4% |
| 60 to 91 | 1414 | 98.9% | 99.4% |

p1:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 30 | 11827 | 93.8% | 94.4% |
| 30 to 60 | 941 | 96.8% | 94.0% |
| 60 to 91 | 1822 | 98.5% | 96.1% |

p3:

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 30 | 2572 | 92.3% | 94.0% |
| 30 to 60 | 69 | 92.8% | 90.4% |
| 60 to 91 | 268 | 100.0% | 84.9% |

### Hand size in the frame (wrist to middle knuckle, share of frame height)

strangers (10th, 50th, 90th percentile: 0.113, 0.151, 0.191):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.11 | 11743 | 81.3% | 88.7% |
| 0.11 to 0.14 | 37372 | 85.2% | 87.4% |
| 0.14 to 0.17 | 55362 | 88.3% | 87.0% |
| 0.17 to 0.2 | 28650 | 89.9% | 87.4% |
| 0.2 to 0.25 | 8326 | 90.5% | 87.6% |
| 0.25 to 0.3 | 477 | 91.8% | 88.2% |
| 0.3 to 0.35 | 6 | 66.7% | 88.8% |
| >= 0.35 | 0 | n/a | n/a |

asl-hg (10th, 50th, 90th percentile: 0.268, 0.326, 0.409):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.11 | 0 | n/a | n/a |
| 0.11 to 0.14 | 0 | n/a | n/a |
| 0.14 to 0.17 | 0 | n/a | n/a |
| 0.17 to 0.2 | 0 | n/a | n/a |
| 0.2 to 0.25 | 696 | 100.0% | 99.3% |
| 0.25 to 0.3 | 4750 | 96.5% | 97.2% |
| 0.3 to 0.35 | 7821 | 99.3% | 97.9% |
| >= 0.35 | 6730 | 96.9% | 98.0% |

p1 (10th, 50th, 90th percentile: 0.200, 0.273, 0.353):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.11 | 99 | 100.0% | 100.0% |
| 0.11 to 0.14 | 312 | 100.0% | 99.8% |
| 0.14 to 0.17 | 518 | 81.9% | 96.7% |
| 0.17 to 0.2 | 517 | 97.9% | 94.7% |
| 0.2 to 0.25 | 3192 | 93.9% | 95.0% |
| 0.25 to 0.3 | 5903 | 94.9% | 94.9% |
| 0.3 to 0.35 | 2522 | 95.0% | 92.9% |
| >= 0.35 | 1527 | 96.2% | 93.6% |

p3 (10th, 50th, 90th percentile: 0.234, 0.279, 0.342):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.11 | 0 | n/a | n/a |
| 0.11 to 0.14 | 0 | n/a | n/a |
| 0.14 to 0.17 | 0 | n/a | n/a |
| 0.17 to 0.2 | 0 | n/a | n/a |
| 0.2 to 0.25 | 654 | 94.0% | 94.2% |
| 0.25 to 0.3 | 1271 | 90.5% | 90.7% |
| 0.3 to 0.35 | 766 | 94.5% | 98.6% |
| >= 0.35 | 218 | 100.0% | 84.0% |

### Tracker jitter (second difference, hand units; video only)

strangers (10th, 50th, 90th percentile: 0.028, 0.077, 0.263):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.02 | 3963 | 96.5% | 89.2% |
| 0.02 to 0.04 | 23547 | 93.9% | 88.1% |
| 0.04 to 0.08 | 38010 | 91.5% | 87.9% |
| 0.08 to 0.16 | 33150 | 88.1% | 88.3% |
| >= 0.16 | 27876 | 77.8% | 88.5% |

p1 (10th, 50th, 90th percentile: 0.011, 0.022, 0.053):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.02 | 3052 | 93.9% | 94.3% |
| 0.02 to 0.04 | 2673 | 94.8% | 94.2% |
| 0.04 to 0.08 | 957 | 95.1% | 94.4% |
| 0.08 to 0.16 | 223 | 92.8% | 96.6% |
| >= 0.16 | 60 | 96.7% | 98.9% |

p3 (10th, 50th, 90th percentile: 0.013, 0.022, 0.045):

| Bin | Frames | Accuracy | Expected from letter mix |
|---|---|---|---|
| 0 to 0.02 | 303 | 93.4% | 92.8% |
| 0.02 to 0.04 | 347 | 86.7% | 87.2% |
| 0.04 to 0.08 | 82 | 95.1% | 92.6% |
| 0.08 to 0.16 | 20 | 85.0% | 96.9% |
| >= 0.16 | 1 | 100.0% | 97.1% |

## 3. Confidently wrong or unsure?

**strangers**: right frames mean top probability 91.7%; wrong frames 66.2%, 14.9% of them at 0.9 or above, signed letter runner-up on 60.3%.

| Signed>Read | Frames | Mean top probability | Share at >= 0.9 | Mean probability of signed letter | Signed letter is runner-up |
|---|---|---|---|---|---|
| R>U | 1484 | 67.4% | 9.8% | 27.5% | 92.4% |
| E>C | 1444 | 72.7% | 18.8% | 22.9% | 92.2% |
| E>O | 1129 | 62.8% | 5.8% | 19.0% | 64.4% |
| I>Y | 612 | 72.1% | 17.8% | 25.3% | 96.4% |
| O>E | 420 | 65.9% | 11.7% | 19.4% | 70.2% |
| E>M | 419 | 67.3% | 14.6% | 17.2% | 61.8% |
| A>T | 387 | 69.0% | 20.9% | 14.7% | 58.7% |
| S>A | 372 | 66.6% | 11.6% | 21.9% | 81.7% |

**asl-hg**: right frames mean top probability 98.1%; wrong frames 68.2%, 3.7% of them at 0.9 or above, signed letter runner-up on 99.5%.

| Signed>Read | Frames | Mean top probability | Share at >= 0.9 | Mean probability of signed letter | Signed letter is runner-up |
|---|---|---|---|---|---|
| T>N | 98 | 79.6% | 8.2% | 20.1% | 100.0% |
| S>N | 96 | 75.6% | 6.2% | 21.7% | 100.0% |
| N>M | 80 | 66.0% | 2.5% | 32.3% | 97.5% |
| T>S | 45 | 60.5% | 0.0% | 39.1% | 100.0% |
| M>N | 42 | 55.9% | 0.0% | 41.0% | 100.0% |
| Y>I | 38 | 56.5% | 0.0% | 43.5% | 100.0% |
| C>O | 15 | 56.8% | 0.0% | 41.2% | 100.0% |
| N>T | 14 | 57.3% | 0.0% | 33.9% | 100.0% |

**p1**: right frames mean top probability 96.8%; wrong frames 69.6%, 17.2% of them at 0.9 or above, signed letter runner-up on 85.4%.

| Signed>Read | Frames | Mean top probability | Share at >= 0.9 | Mean probability of signed letter | Signed letter is runner-up |
|---|---|---|---|---|---|
| K>V | 170 | 62.2% | 0.0% | 37.2% | 100.0% |
| C>E | 128 | 60.1% | 0.0% | 37.0% | 100.0% |
| S>E | 71 | 96.1% | 90.1% | 3.9% | 67.6% |
| V>U | 61 | 65.4% | 1.6% | 34.5% | 100.0% |
| E>S | 59 | 76.5% | 27.1% | 11.4% | 49.2% |
| R>U | 50 | 80.9% | 34.0% | 18.7% | 100.0% |
| T>A | 38 | 68.1% | 0.0% | 24.9% | 100.0% |
| T>N | 32 | 67.8% | 3.1% | 28.8% | 100.0% |

**p3**: right frames mean top probability 96.7%; wrong frames 66.3%, 14.4% of them at 0.9 or above, signed letter runner-up on 47.5%.

| Signed>Read | Frames | Mean top probability | Share at >= 0.9 | Mean probability of signed letter | Signed letter is runner-up |
|---|---|---|---|---|---|
| N>S | 67 | 65.0% | 1.5% | 12.2% | 26.9% |
| N>T | 52 | 58.0% | 1.9% | 14.6% | 30.8% |
| O>E | 31 | 56.6% | 3.2% | 33.8% | 90.3% |
| X>D | 28 | 96.2% | 89.3% | 1.8% | 71.4% |
| X>O | 7 | 61.8% | 0.0% | 7.2% | 28.6% |
| M>E | 5 | 80.9% | 0.0% | 19.1% | 100.0% |
| X>S | 3 | 46.8% | 0.0% | 5.2% | 0.0% |
| A>S | 2 | 59.8% | 0.0% | 39.2% | 100.0% |

Accuracy by top probability:

| Set | Top probability | Frames | Share of frames | Accuracy |
|---|---|---|---|---|
| strangers | 0 to 0.5 | 6326 | 4.5% | 37.6% |
| strangers | 0.5 to 0.7 | 14847 | 10.5% | 57.8% |
| strangers | 0.7 to 0.9 | 24835 | 17.5% | 79.7% |
| strangers | 0.9 to 0.97 | 26862 | 18.9% | 93.4% |
| strangers | 0.97 to 1 | 69066 | 48.7% | 98.7% |
| asl-hg | 0 to 0.5 | 27 | 0.1% | 48.1% |
| asl-hg | 0.5 to 0.7 | 546 | 2.7% | 58.4% |
| asl-hg | 0.7 to 0.9 | 800 | 4.0% | 78.4% |
| asl-hg | 0.9 to 0.97 | 1296 | 6.5% | 98.9% |
| asl-hg | 0.97 to 1 | 17328 | 86.7% | 100.0% |
| p1 | 0 to 0.5 | 123 | 0.8% | 61.0% |
| p1 | 0.5 to 0.7 | 879 | 6.0% | 52.8% |
| p1 | 0.7 to 0.9 | 850 | 5.8% | 77.9% |
| p1 | 0.9 to 0.97 | 1098 | 7.5% | 94.7% |
| p1 | 0.97 to 1 | 11640 | 79.8% | 99.3% |
| p3 | 0 to 0.5 | 61 | 2.1% | 24.6% |
| p3 | 0.5 to 0.7 | 153 | 5.3% | 50.3% |
| p3 | 0.7 to 0.9 | 220 | 7.6% | 76.8% |
| p3 | 0.9 to 0.97 | 231 | 7.9% | 97.0% |
| p3 | 0.97 to 1 | 2244 | 77.1% | 99.0% |

## 4. Weak for everyone or for some people?

Strangers: per-signer accuracy for signers with at least 9 frames of the letter, and per signer group. ASL-HG: per person (all 10 have every letter).

| Letter | Strangers pooled | Signers with >= 9 rows | Signer median | Signer 10th percentile | Signers below 50% | 5 groups (min to max) | ASL-HG median (min to max of 10) | p1 | p3 |
|---|---|---|---|---|---|---|---|---|---|
| A | 91.3% | 100 | 91.7% | 77.0% | 2.0% | 85 to 96 | 100 (100 to 100) | 100.0% | 99.1% |
| B | 98.7% | 77 | 100.0% | 94.3% | 0.0% | 98 to 100 | 100 (100 to 100) | 100.0% | not recorded |
| C | 90.8% | 96 | 94.0% | 79.3% | 2.1% | 81 to 96 | 100 (87 to 100) | 70.7% | not recorded |
| D | 86.7% | 92 | 88.9% | 72.1% | 0.0% | 83 to 89 | 100 (100 to 100) | 98.3% | 100.0% |
| E | 75.4% | 103 | 75.6% | 54.0% | 6.8% | 69 to 83 | 100 (99 to 100) | 87.5% | 100.0% |
| F | 98.8% | 67 | 100.0% | 94.9% | 0.0% | 98 to 100 | 100 (100 to 100) | 99.0% | not recorded |
| G | 91.3% | 69 | 93.8% | 80.8% | 2.9% | 83 to 97 | not used | 96.0% | not recorded |
| H | 95.9% | 86 | 97.6% | 89.4% | 0.0% | 95 to 97 | not used | 100.0% | not recorded |
| I | 90.6% | 100 | 92.0% | 78.3% | 0.0% | 88 to 92 | 100 (100 to 100) | 100.0% | not recorded |
| K | 87.4% | 59 | 89.7% | 68.7% | 6.8% | 79 to 91 | 100 (100 to 100) | 70.3% | not recorded |
| L | 90.8% | 93 | 92.1% | 71.1% | 0.0% | 89 to 93 | 100 (100 to 100) | 100.0% | not recorded |
| M | 87.8% | 91 | 89.8% | 74.2% | 0.0% | 81 to 91 | 100 (58 to 100) | 93.0% | 96.7% |
| N | 87.9% | 100 | 89.8% | 67.1% | 1.0% | 80 to 94 | 100 (29 to 100) | 96.0% | 50.8% |
| O | 89.3% | 100 | 93.5% | 77.3% | 2.0% | 87 to 92 | 100 (100 to 100) | 97.4% | 91.4% |
| P | 87.2% | 46 | 93.5% | 71.4% | 0.0% | 81 to 92 | not used | 100.0% | not recorded |
| Q | 63.9% | 0 | n/a | n/a | n/a | 33 to 100 | not used | 100.0% | not recorded |
| R | 77.7% | 98 | 79.7% | 52.6% | 8.2% | 63 to 86 | 100 (99 to 100) | 92.3% | 98.6% |
| S | 86.8% | 100 | 87.0% | 73.0% | 1.0% | 82 to 95 | 100 (4 to 100) | 87.2% | 100.0% |
| T | 89.7% | 93 | 89.6% | 73.9% | 1.1% | 88 to 91 | 100 (2 to 100) | 89.7% | 100.0% |
| U | 82.7% | 70 | 82.2% | 58.3% | 5.7% | 75 to 87 | 100 (100 to 100) | 100.0% | 100.0% |
| V | 93.5% | 62 | 95.7% | 83.4% | 0.0% | 89 to 97 | 100 (100 to 100) | 90.6% | 100.0% |
| W | 91.5% | 91 | 93.5% | 82.1% | 0.0% | 89 to 94 | 100 (100 to 100) | 100.0% | 100.0% |
| X | 92.5% | 17 | 94.1% | 86.1% | 0.0% | 89 to 97 | 100 (100 to 100) | 100.0% | 79.0% |
| Y | 78.8% | 53 | 80.0% | 41.7% | 15.1% | 74 to 83 | 100 (62 to 100) | 100.0% | not recorded |

Rule (fixed before reading the table): weak for everyone = below 85% in every set that has the letter (strangers pooled, ASL-HG median, p1, p3). Weak for some = not that, but below 60% for the strangers' 10th-percentile signer, the lowest ASL-HG person, p1 or p3.

- Weak for everyone: none.
- Weak for some people: E, M, N, R, S, T, U, Y.

## What the numbers say

Hand-written from the tables above (seed 0 unless stated).

1. **Confusions are mostly not shared between groups.** Strangers lose most on R read as U (14.6% of R),
   E read as C or O (9.0% and 7.1% of E), Y read as I (14.5%) and I as Y (5.8%). ASL-HG people lose
   almost only inside the closed-fist group: T as N (9.8%), S as N (9.6%), N as M (8.0%). p1's own weak
   pairs are K read as V (29.7%) and C read as E (26.4%), plus S as E (12.2%). p3's errors are N read
   as S or T (27.7% and 21.5%) and X read as D (15.5%). The seed check shows the same pairs under every
   seed, though their sizes move (p3's N read as S: 28 to 60%, as T: 0 to 22%). Pairs that show up in three or four sets:
   N as T (3.0%, 1.4%, 3.9%, 21.5%), M as N, T as N and C as O. So each new person brings a few
   letters of their own, and they fall in the same families: the fist letters (A, E, M, N, S, T),
   R / U / V / K, C / E / O, I / Y and X / D.
2. **Angle matters for strangers, not (yet) for p1 or p3; distance a little; jitter not on a webcam.**
   Strangers whose hand is turned from the letter's usual way by 30 to 45 degrees score 79.3% against
   89.1% expected from the letters, 54.8% at 60 to 90 degrees. Tilt toward or away from the camera is the
   strongest single part (88.9% within 10 degrees of usual, 79.7% at 10 to 20, 72.2% at 20 to 30),
   then palm turn (80.9% at 20 to 30, 73.3% at 30 to 45); in-image roll matters least (still 86.1% at
   10 to 20). p1 and p3 show no such drop over the angles they recorded, but p3 has only 28 frames
   beyond 60 degrees (3.6% right) and both have few frames far from usual. Some of the strangers' drop is
   likely mined frames caught mid-movement, where the label is less sure (the mined labels agree with a
   reference about 88.6% of the time). Far hands do worse for strangers (81.3% below 0.11 of frame
   height, 90.5% at 0.20 to 0.25), but p1 and p3 sit at 0.27 and 0.28 (median) and ASL-HG at 0.33,
   where size makes no difference. Jitter only matters for the competition videos (77.8% at 0.16 and
   above, where hands are moving between letters); webcam takes have a median of 0.022 and no trend.
3. **Mostly unsure, not confidently wrong.** Wrong frames have a mean top probability of 66 to 70% in
   every set, and the signed letter is the runner-up on 60% (strangers), 85% (p1) and 99.5% (ASL-HG) of
   them. Frames read at 0.9 or above are 93 to 100% right. Two exceptions are confidently wrong, and
   both are one person's habit: p1's S read as E (90.1% of those frames at 0.9 or above, S given 3.9%)
   and p3's X read as D (89.3%, X given 1.8%). p3's N errors are unsure but far: N is the runner-up on
   only 27 to 31% of them, so her N looks like neither N nor its neighbours to the model.
4. **No letter is weak for everyone; E, M, N, R, S, T, U and Y are weak for some.** By the rule above,
   every letter is fine somewhere. The spread is the problem: one ASL-HG person scores 4% on S, another
   2% on T, 29% on N, 58% on M and 62% on Y, while the median is 100%. Among strangers the weakest
   letters (pooled) are E 75.4%, R 77.7%, Y 78.8% and U 82.7%, with 6 to 15% of signers below 50% on
   E, R, U, K and Y. Q has only 36 mined frames from 12 signers (63.9%) and X 440 frames from 57 signers,
   and ASL-HG gives no G, H, P or Q, so for G, H, P and Q the model has seen real hands only from p1, p3
   and the mined signers. p1 is weak on K (70.3%) and C (70.7%), p3 on N (50.8%) and X (79.0%).

Seed spread: per-letter means move by 0.4 points for strangers, 1.4 for ASL-HG and p1, and 4.4 for p3
(her 14 takes are few). ASL-HG's 97.8% is high because the 8 training people share its setup
(`results/asl-hg.md`); p1 is held out by round, so p1 is not a new person.


## Recording advice for tonight (hand-written from the numbers above)

The preregistered takes are recorded exactly as planned: p2's 24 letters as varied takes, p3's 11
new letters. Everything below is extra, recorded after the planned takes and saved for training later.

**Where to keep the extras:** `scripts/run_preregistered.sh` reads every `p2_letter_*.json` (and p3's
reserved letters) in the top of `~/Datasets/own-recordings/`, so an extra take saved there would enter
the preregistered test. Save every extra take in a separate folder (for example
`~/Datasets/own-recordings-extra/`) and move it in only after `results/p2-new-person.md` and
`results/p3-new-letters.md` are committed.

Why: a new person's errors come from a few letters of their own, in known families, and the model
usually knows it is unsure. More real people signing those families, at the angles that hurt strangers,
is what the tables say would help.

**For p2, extra takes (after the planned 24):**

1. **Letters to repeat (2 more varied takes each), most needed first:**
   - The fist letters **E, S, T, N, M, A**: the one group where whole people fail (single ASL-HG people
     at 2 to 58% on S, T, N, M; p3's N 50.8%; p1's S read confidently as E).
   - **R, U, V, K**: strangers' biggest pair is R read as U (14.6%), then U as R (9.8%); p1 reads K as V
     (29.7%).
   - **C, E, O** and **I, Y**: strangers read E as C or O, Y as I (14.5%); p1 reads C as E (26.4%).
   - **Q and X**, then **G, H, P**: almost no real data (Q 36 mined frames, X 440; ASL-HG has no G, H, P,
     Q).
2. **Angles, in those extra takes:** hold the letter, then slowly tip the fingertips toward the camera
   and away from it (about 20 to 30 degrees each way), then turn the palm sideways (about 20 to 45
   degrees) and back, holding each position about a second. Tilt and palm turn are where strangers drop
   (to 72 to 80%); in-image roll matters least, and training already rolls frames up to 35 degrees, so
   rolling needs little extra. Keep it natural: a beginner's real range, not contortions.
3. **Distance:** record most takes at the normal seat. If there is time, one extra pass over the fist
   letters and R, U, V sitting back so the hand is about half as tall on screen (wrist to middle knuckle
   about 0.15 of the frame height, the strangers' median). Our own takes have medians of 0.27 and 0.28, and far
   hands are the strangers' weaker end (81.3% below 0.11).
4. **Not needed:** extra B, F, H, L, W (strangers pooled at or above 90%, and p1 at 99 to 100%). Jitter does not
   need any special effort beyond good light and a steady camera.

**For p3 (after her planned 11):** 1 or 2 extra varied takes of **N** (50.8%, read as S or T in every seed) and **X**
(79.0%, read confidently as D), with the same tilt and palm turn as above. N and X are not among her
reserved letters, so these can be recorded and kept for training.

Every extra take stays in the separate folder until both preregistered results are committed.
