# Letters mined from the competition clips (2026-12-09)

Numbers only. The competition data, the mined arrays and my own recordings stay outside the repo (competition rule 7.B). Rerun with `uv run python scripts/mine_letters.py mine` and then `report`, which rewrites this file.

## How the letters are mined

The word model (the GRU of `results/word-gru-webcam.md`) reads each clip, and forced alignment (`scripts/align.py`) fits the known phrase onto its frames. For each still letter (not J or Z; digits and symbols are skipped) the frame where the GRU is surest of that letter is taken, with its neighbours. A frame is used only if the tracker really saw the hand there (not filled in between frames), and a neighbour only if it is not inside another letter's aligned frames. Each frame becomes the 63 shape numbers of `docs/features-spec.md` section 5 (spec 1.5, 3D hand size).

Each row keeps: p, the GRU's probability for the letter at the surest frame; the margin, p minus the most likely other non-blank class (digits and symbols count as rivals); whether the letter starts a word; and the frame's distance from the surest frame. The GRU was trained on the train_subset clips, so its confidence there is inflated; val clips are new to it.

| Split | Clips | Letters aligned (still letters) | Frames mined (surest +-1) | Signers |
|---|---|---|---|---|
| train_subset | 5000 | 40094 | 90824 | 91 |
| val | 6591 | 43303 | 94525 | 15 |

## Do neighbouring frames still hold the letter?

Distance is the straight-line distance between two frames' 63 shape numbers.

| Frames from the surest frame | Rows | Median distance from its shape |
|---|---|---|
| 1 | 91450 | 0.41 |
| 2 | 86049 | 0.67 |

For scale, random pairs of surest frames (p >= 0.9): same letter and same signer 1.18, same letter and different signers 1.53, different letters 2.58.

## Label check with other signers (does a shape-only model agree?)

The rows are split into 5 groups by signer. For each group, a throwaway letter model (the `train_letters.py` MLP and settings, turned up to 35 degrees, 1000 rows per letter resampled) is trained on the other groups' rows with p >= 0.5 (surest frame +-1) and reads this group's rows. 'Agree' is the share it reads as the mined letter. It never sees the GRU's scores, so a band of rows where agreement drops is a band with more wrong labels (or shapes the model has not learned). It is not a direct measure of label accuracy.

### By the GRU's probability for the letter (surest frame +-1)

| p | train_subset rows | train_subset agree | val rows | val agree |
|---|---|---|---|---|
| 0 to 0.1 | 4295 | 15.7% | 5727 | 17.1% |
| 0.1 to 0.5 | 3787 | 40.5% | 4942 | 41.8% |
| 0.5 to 0.7 | 2189 | 54.3% | 2646 | 56.3% |
| 0.7 to 0.9 | 5425 | 66.1% | 6058 | 65.8% |
| 0.9 to 0.97 | 8618 | 78.1% | 9577 | 77.0% |
| 0.97 to 1 | 66510 | 89.4% | 65575 | 89.8% |

### By margin over the next most likely letter (surest frame +-1, p >= 0.5)

| Margin | Rows | Agree |
|---|---|---|
| -1 to 0 | 0 | - |
| 0 to 0.3 | 737 | 53.2% |
| 0.3 to 0.5 | 1905 | 52.1% |
| 0.5 to 0.7 | 4846 | 58.6% |
| 0.7 to 0.9 | 11999 | 68.6% |
| 0.9 to 1 | 147111 | 88.6% |

### By frame and position (p >= 0.9)

| Rows | Count | Agree |
|---|---|---|
| Surest frame | 50486 | 89.6% |
| 1 frame away | 99794 | 87.4% |
| 2 frames away | 96787 | 74.0% |
| First letter of a word (+-1) | 27186 | 92.1% |
| Other letters (+-1) | 123094 | 87.3% |
| Surest frame seen (+-1) | 141936 | 88.6% |
| Surest frame filled in, neighbour seen | 8344 | 81.2% |

## Chosen cut-off

**p >= 0.9, surest frame seen, surest frame +-1.** Agreement rises steadily with p and drops below about 66% under p 0.9, so 0.9 is the line. Margin adds nothing once p >= 0.9 (it is then at least 0.8). Frames 1 away agree almost as well as the surest frame, frames 2 away do not. Rows whose surest frame had no real hand agree less, so they are left out. First letters of words agree better than the rest here, unlike in my own words, so they are kept. Agreement in the same p band is the same for train_subset and val, so the GRU having seen train_subset does not make its labels worse at a given p. Every row is saved with its scores, so a later step can choose differently.

## Rows kept per letter

Unique frames (surest +-1 unless the cut-off says otherwise). Signers and agreement are for the chosen cut-off.

| Letter | any p | p >= 0.5 | p >= 0.9 | p >= 0.97 | Signers (p >= 0.9, surest frame seen) | Agree (p >= 0.9, surest frame seen) |
|---|---|---|---|---|---|---|
| A | 17203 | 15941 | 14884 | 13563 | 105 | 93.4% |
| B | 3704 | 3457 | 3178 | 2900 | 100 | 98.0% |
| C | 8027 | 7453 | 6805 | 5844 | 102 | 93.8% |
| D | 6624 | 5635 | 5012 | 4432 | 101 | 86.1% |
| E | 20636 | 18540 | 16598 | 14191 | 106 | 84.8% |
| F | 2773 | 2517 | 2243 | 1787 | 95 | 98.9% |
| G | 3295 | 2933 | 2631 | 2311 | 94 | 90.7% |
| H | 5245 | 4895 | 4543 | 3985 | 99 | 95.6% |
| I | 12559 | 11938 | 11026 | 9694 | 106 | 84.8% |
| K | 3011 | 2555 | 2204 | 1941 | 96 | 90.3% |
| L | 9867 | 8827 | 7996 | 6907 | 103 | 92.8% |
| M | 6943 | 6091 | 5576 | 5031 | 103 | 90.7% |
| N | 10983 | 9883 | 9234 | 8455 | 102 | 89.5% |
| O | 15405 | 13838 | 12289 | 10748 | 105 | 85.7% |
| P | 2380 | 1948 | 1645 | 1335 | 81 | 92.1% |
| Q | 114 | 68 | 46 | 40 | 12 | 94.4% |
| R | 14206 | 12447 | 10775 | 9376 | 103 | 74.9% |
| S | 12200 | 11186 | 10210 | 9080 | 104 | 92.1% |
| T | 10727 | 9529 | 8606 | 7770 | 103 | 86.9% |
| U | 5065 | 4227 | 3360 | 2687 | 96 | 81.7% |
| V | 2615 | 2296 | 2063 | 1840 | 93 | 93.0% |
| W | 8398 | 7657 | 7062 | 6254 | 104 | 92.9% |
| X | 704 | 585 | 452 | 369 | 57 | 94.1% |
| Y | 2665 | 2152 | 1842 | 1545 | 100 | 87.9% |
| all | 185349 | 166598 | 150280 | 132085 | 106 | 88.6% |

### Per signer (p >= 0.9, surest frame seen)

| Split | Signers | Rows per signer: least | median | most | Signers with all 24 letters |
|---|---|---|---|---|---|
| train_subset | 91 | 20 | 702 | 2059 | 2 |
| val | 15 | 452 | 3627 | 14759 | 5 |

## Transfer to my own letter takes

A throwaway model is trained on mined rows only and reads p1's 69 still letter takes (12992 frames: `~/Datasets/own-recordings/` top folder, rows of `exclusions.csv` removed, first 1.5 s of each take cut, as in `train_letters.py`). Same model and settings as above, 1000 rows per letter, 3 seeds: the mean, with the lowest and highest seed in brackets. Letter columns are per-frame accuracy in percent. 'Smoothed' is the mean of the last 10 frames' probabilities, as in the live letter mode. None of p1's frames are used in training.

| Training set | Rows | Signers | Per frame | Smoothed | O | D | E | S | M | N | R | U | V | P | Q | G | X |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| any p | 185349 | 106 | 76.5% (75.2 to 78.7) | 77.2% (75.8 to 79.0) | 53 | 96 | 26 | 90 | 73 | 76 | 31 | 91 | 83 | 100 | 79 | 100 | 76 |
| p >= 0.5 | 166598 | 106 | 73.5% (73.1 to 73.7) | 73.8% (73.3 to 74.3) | 53 | 89 | 5 | 93 | 66 | 58 | 24 | 89 | 80 | 100 | 83 | 100 | 65 |
| p >= 0.7 | 161763 | 106 | 73.7% (73.0 to 74.3) | 74.0% (73.2 to 74.6) | 52 | 87 | 11 | 95 | 49 | 69 | 24 | 91 | 84 | 100 | 81 | 100 | 72 |
| p >= 0.9 | 150280 | 106 | 74.9% (72.8 to 76.0) | 75.1% (73.1 to 76.1) | 52 | 96 | 20 | 88 | 65 | 72 | 40 | 82 | 78 | 100 | 83 | 100 | 71 |
| p >= 0.97 | 132085 | 106 | 74.8% (74.5 to 75.0) | 75.2% (74.8 to 75.4) | 53 | 91 | 21 | 90 | 62 | 71 | 35 | 87 | 76 | 100 | 83 | 100 | 67 |
| p >= 0.9, surest frame only | 50486 | 106 | 74.8% (73.0 to 77.6) | 75.1% (72.9 to 78.2) | 47 | 98 | 37 | 89 | 46 | 83 | 36 | 92 | 81 | 100 | 73 | 100 | 59 |
| p >= 0.9, +-2 frames | 247067 | 106 | 75.9% (74.8 to 77.8) | 76.4% (75.1 to 78.3) | 49 | 93 | 24 | 95 | 76 | 55 | 35 | 91 | 81 | 100 | 88 | 100 | 77 |
| p >= 0.9, no first letters | 123094 | 106 | 74.9% (73.4 to 75.8) | 75.2% (73.9 to 76.1) | 54 | 90 | 14 | 93 | 60 | 63 | 37 | 82 | 86 | 100 | 84 | 100 | 70 |
| p >= 0.9, surest frame seen | 141936 | 106 | 74.4% (74.1 to 74.7) | 74.7% (74.5 to 75.0) | 51 | 93 | 30 | 90 | 55 | 71 | 9 | 94 | 85 | 100 | 78 | 100 | 72 |
| p >= 0.9, surest frame seen, train_subset only | 71221 | 91 | 74.0% (73.2 to 75.3) | 74.5% (73.9 to 75.3) | 59 | 95 | 4 | 96 | 57 | 73 | 14 | 65 | 91 | 100 | 74 | 97 | 83 |
| p >= 0.9, surest frame seen, val only | 70715 | 15 | 73.1% (72.1 to 73.7) | 73.4% (72.1 to 74.1) | 52 | 99 | 29 | 88 | 41 | 88 | 56 | 90 | 75 | 94 | 6 | 100 | 59 |
| p >= 0.9, surest frame seen, depth (z) set to 0 | 141936 | 106 | 74.9% (73.3 to 75.7) | 75.1% (73.4 to 76.0) | 53 | 89 | 30 | 80 | 57 | 68 | 28 | 95 | 88 | 100 | 80 | 100 | 79 |

The last row checks whether the two trackers' depth values differ enough to matter: the competition hands come from MediaPipe Holistic, mine from the capture page's hand tracker. z is set to 0 in both training and test frames (after section 5 sizing).

### Per letter (p >= 0.9, surest frame seen, all 3 seeds together)

| Letter | Frames | Read right | Most common misread |
|---|---|---|---|
| A | 589 | 84.2% | S (15.8%) |
| B | 599 | 100.0% | - |
| C | 410 | 0.0% | E (99.8%) |
| D | 611 | 93.3% | X (5.5%) |
| E | 552 | 30.0% | S (45.1%) |
| F | 607 | 93.6% | B (6.4%) |
| G | 607 | 100.0% | - |
| H | 588 | 100.0% | - |
| I | 585 | 99.7% | E (0.3%) |
| K | 499 | 56.6% | V (41.9%) |
| L | 408 | 100.0% | - |
| M | 596 | 55.0% | N (37.2%) |
| N | 572 | 71.4% | S (21.7%) |
| O | 550 | 50.9% | E (43.6%) |
| P | 374 | 100.0% | - |
| Q | 436 | 77.5% | L (10.1%) |
| R | 604 | 9.1% | U (56.0%) |
| S | 540 | 90.2% | E (4.5%) |
| T | 613 | 28.8% | A (66.6%) |
| U | 606 | 93.8% | N (6.2%) |
| V | 611 | 85.2% | U (13.8%) |
| W | 537 | 97.5% | M (2.5%) |
| X | 582 | 71.9% | T (19.5%) |
| Y | 316 | 100.0% | - |
