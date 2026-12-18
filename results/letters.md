# Single-letter model (2026-12-09)

Numbers only. The recordings stay in `~/Datasets/own-recordings/` and are never committed. Rerun with `uv run python scripts/train_letters.py`, which rewrites this file (about 3 minutes on a laptop CPU).

## Data

| Person | Round | What it is | Takes | Frames used | Letters |
|---|---|---|---|---|---|
| p1 | 0 | still takes | 23 | 4729 | ABDEFGHIKLMNOPQRSTUVWXY |
| p1 | 1 | first varied take | 24 | 5114 | ABCDEFGHIKLMNOPQRSTUVWXY |
| p1 | 2 | second varied take | 22 | 4747 | ABCDEFGHIKMNOPQRSTUVWX |
| p3 | 1 | first varied take | 13 | 2720 | ADEMNORSTUVWX |
| p3 | 2 | second varied take | 1 | 189 | O |

**Still takes** (round 0) are 10 s of one letter held still. Their first 1.5 s is dropped: comparing each half second with the take's typical shape, F is still moving into shape for about 1 s and C and Q for about 1.5 to 2 s. The old still C is in `mistakes/` (fingers too straight), so C has only varied takes.

**Varied takes** (rounds 1 and 2: the first and second varied take of each letter, by time) are 10 s each of deliberate variation: tilting, turning toward and away from the camera, moving nearer and further, and the natural slop of a beginner's thumb and fingers. They are in shape from the first frame, so nothing is cut from their start. Several hold a different base orientation from the still take (C, D and O palm forward, G and H palm toward the signer, K and X sideways). L and Y have one varied take each, so round 2 has no L or Y.

**p3** (a second beginner) recorded one varied take each of A, D, E, M, N, R, S, T, U, V, W and X and two of O, later the same day, at about 21 frames a second (p1's at about 24). Her takes vary less than p1's (tilt mostly within 15 degrees of her usual angle, distance within about 10%). Her tracking had extra detections from her jacket; the review (`scripts/review_takes.py`) found the spec's hand choice picks her real hand except in the first 1.4 s of X, where a small partial fit scored higher, and those frames are excluded. Her new-person test, before any training on her, is in `results/p3-new-person.md`.

`exclusions.csv` (next to the recordings) removes 1129 frames from the varied takes: tracker glitches, frames the tracker fitted as a left hand, deliberate palm-toward-signer stretches, and stretches that look like another letter. Takes in `mistakes/` are not used.

## Model

MLP 63 -> 128 -> 64 -> 24 with ReLU and dropout 0.1, 18,008 parameters. Input: one frame's 63 shape numbers (`docs/features-spec.md` section 5). Cross-entropy loss, AdamW (learning rate 0.001, weight decay 0.0001), batch 128, 40 epochs, seed 0, CPU. 'Smoothed' means the mean of the last 10 frames' probabilities, as in the live letter mode.

Training only (augmentation, meaning made-up variations of the real frames): each epoch, every frame is first turned toward or away from the camera by a fresh random angle up to plus or minus 30 degrees about the image's vertical axis and, separately, about its horizontal axis, then turned in the image plane (about the camera's line of sight) by up to plus or minus 35 degrees. All turns are about the wrist and keep every length, so the 3D hand size is unchanged and turning the finished 63 numbers is the same as turning the landmarks. There is no scaling (each frame is divided by its own size) and no added noise.

## Held-out rounds (the main test)

**Still one person.** Every number below is p1, in one session, with one camera and one room. Leaving a round out tests whether the model reads this person's poses it has not seen (other tilts, turns and slop), not whether it reads a new person. The tables in this section train on p1 only; adding other signers' letters is in 'Other signers' below, and other people's takes in 'Leave-one-person-out'.

Each test trains on two rounds and tests on the third, so every frame is tested by a model that never saw its take. Letters missing from a round are simply not tested in that round; every letter is in at least one training round of every test.

### Setups compared

Mean of 3 trainings with different seeds (random starts), per-frame accuracy. 'Lowest seed' is the worst of those trainings on all rounds together, to show how much a single training can vary.

| Setup | Round 0 held out | Round 1 held out | Round 2 held out | All rounds | Smoothed | Lowest seed |
|---|---|---|---|---|---|---|
| No turning | 80.9% | 89.1% | 86.7% | 85.7% | 86.4% | 84.2% |
| Image plane up to 35 (previous model's setup) | 86.8% | 92.2% | 88.8% | 89.4% | 89.6% | 88.2% |
| Image plane up to 60 | 88.8% | 91.2% | 88.2% | 89.4% | 90.0% | 89.1% |
| Toward or away up to 30 only | 81.5% | 93.7% | 91.6% | 89.1% | 89.9% | 88.0% |
| Image plane 35, toward or away up to 15 | 87.4% | 94.5% | 92.1% | 91.4% | 92.0% | 90.8% |
| Image plane 35, toward or away up to 30 (chosen) | 87.1% | 95.3% | 91.9% | 91.5% | 92.0% | 91.2% |
| Image plane 35, toward or away up to 45 | 87.7% | 95.5% | 91.5% | 91.7% | 92.2% | 91.2% |

Why this setup (measured 2026-12-09 with 5 seeds per setup; the table above reruns with 3, so its last digit can move):

- **Turning toward or away from the camera is the clear gain**: about 2 points over image-plane turning alone (89.3% to 91.5%, against a seed-to-seed spread of about 1.2 points), mostly from R (79% to 93% of its frames), O, C and U. Turning only toward or away, without the image-plane turn, is worse (88.6%), so both are kept.
- **A wider image-plane turn does not help**: 60 degrees ties 35 alone (89.3%) and is worse with toward-or-away turning added (90.7% against 91.5%), so it stays at 35.
- **Toward-or-away caps of 15, 30, 45 and 60 degrees tie overall** (91.4% to 91.8%). At 60, S and N start to drop (S 84% to 76%, N 73% to 70%, 3 seeds). 30 sits in the middle of the flat stretch. MediaPipe's depth (z) is its least accurate coordinate, and turning toward or away mixes z into x and y, which is a second reason not to push it.
- **The letters that differ by where the hand points stay apart**: P (K pointing down) and Q (G pointing down) read at 100% at every cap.
- **Old still K and G fail in every setup**: when round 0 is held out, the whole old K reads as V and the whole old G as L. Their base orientation differs from the varied K and G takes by a large turn (the take review measured 60 to 130 degrees between old and new orientations), more than any training turn makes up. The final model trains on both, so it has seen both poses; a third person's K and G will show whether that is enough.

### Chosen setup, seed 0

| Held out | What it is | Takes | Letters not in this round | Letters missing from training | Frames | Accuracy | Smoothed |
|---|---|---|---|---|---|---|---|
| 0 | still takes | 23 | C | none | 4729 | 84.86% | 85.81% |
| 1 | first varied take | 24 | none | none | 5114 | 96.62% | 96.73% |
| 2 | second varied take | 22 | LY | none | 4747 | 91.70% | 92.69% |
| all | | 69 | | | 14590 | 91.21% | 91.88% |

Not underfitting: the final model reads 99.41% of its own training frames (unturned), far above the held-out rounds, so the gap is poses it has not seen rather than too small a model. A larger MLP was therefore not tried.

### Most common confusions, all held-out rounds together

| Signed | Read as | Frames | Share of all test frames |
|---|---|---|---|
| K | V | 209 | 1.43% |
| G | L | 206 | 1.41% |
| N | E | 200 | 1.37% |
| S | E | 79 | 0.54% |
| X | D | 53 | 0.36% |
| E | S | 53 | 0.36% |
| X | G | 44 | 0.30% |
| E | O | 42 | 0.29% |
| M | N | 41 | 0.28% |
| V | K | 36 | 0.25% |
| U | R | 35 | 0.24% |
| L | D | 31 | 0.21% |

### Per letter

Per-frame accuracy when that letter's round was held out ('-': no take in that round).

| Letter | Round 0 | Round 1 | Round 2 | All | Most often misread as (share of its frames) |
|---|---|---|---|---|---|
| A | 100% | 100% | 100% | 100.0% | none |
| B | 100% | 100% | 100% | 100.0% | none |
| C | - | 91% | 97% | 94.2% | B 4%, O 1% |
| D | 100% | 100% | 92% | 97.2% | L 3% |
| E | 80% | 100% | 78% | 84.8% | S 8%, O 7% |
| F | 100% | 96% | 100% | 98.5% | B 1% |
| G | 0% | 100% | 100% | 69.8% | L 30% |
| H | 100% | 100% | 100% | 100.0% | none |
| I | 100% | 100% | 92% | 97.0% | Y 3% |
| K | 0% | 100% | 100% | 63.5% | V 37% |
| L | 100% | 87% | - | 93.0% | D 7% |
| M | 100% | 100% | 72% | 90.0% | N 6%, T 4% |
| N | 2% | 90% | 100% | 65.5% | E 31%, M 3%, T 1% |
| O | 100% | 100% | 95% | 98.6% | E 1% |
| P | 100% | 100% | 100% | 100.0% | none |
| Q | 100% | 100% | 100% | 100.0% | none |
| R | 99% | 100% | 87% | 95.4% | U 4%, X 0% |
| S | 98% | 99% | 62% | 86.0% | E 14%, N 0% |
| T | 100% | 92% | 77% | 89.1% | X 4%, N 3%, A 2% |
| U | 100% | 97% | 87% | 94.7% | R 5%, K 0% |
| V | 100% | 93% | 87% | 93.1% | K 5%, W 1%, U 1% |
| W | 100% | 100% | 100% | 100.0% | none |
| X | 73% | 82% | 100% | 85.2% | D 8%, G 7% |
| Y | 100% | 100% | - | 100.0% | none |

### Letters that broke in live testing

All held-out rounds together.

| Group | Signed | Frames | Read right | Misread as (share of its frames) |
|---|---|---|---|---|
| M/N | M | 669 | 89.99% | N 6%, T 4% |
| M/N | N | 646 | 65.48% | E 31%, M 3%, T 1% |
| E/S | E | 626 | 84.82% | S 8%, O 7% |
| E/S | S | 580 | 86.03% | E 14%, N 0% |
| R/U/V | R | 677 | 95.42% | U 4%, X 0% |
| R/U/V | U | 680 | 94.71% | R 5%, K 0% |
| R/U/V | V | 684 | 93.13% | K 5%, W 1%, U 1% |
| P/Q | P | 424 | 100.00% | none |
| P/Q | Q | 495 | 100.00% | none |
| D | D | 686 | 97.23% | L 3% |
| O | O | 623 | 98.56% | E 1% |
| X | X | 656 | 85.21% | D 8%, G 7% |
| G | G | 681 | 69.75% | L 30% |
| K | K | 572 | 63.46% | V 37% |
| B | B | 673 | 100.00% | none |

## Other signers (new-person proxy)

Letters mined from 5 groups of competition signers (141936 rows, `results/mined-letters.md`). For each group, a model trained on every own take (p1 and p3) plus the other groups' mined rows reads the group's rows; training on own takes only never sees mined rows, so one model reads them all. 'Per-letter mean' counts every letter the same, however many rows it has. The p1 held-out rounds keep every other person's takes in training. Seed 0; the comparison of mixes, with 3 seeds and every letter, is in `results/letters-combined.md`.

**What this can and cannot tell us.** It is the first measure of reading people the model has never seen (106 signers, many hands, cameras and rooms). But the labels come from the word model and forced alignment, and a shape-only model trained on other signers agrees with them on only about 88.6% of rows, so about 1 row in 9 may be mislabelled and no model should score near 100%. Models trained on mined rows also learn the competition's own style (fluent signers inside fast phrases, MediaPipe Holistic tracking), which p1-only training cannot. So read it as which training reads strangers better, not as how well the tutor will work for a new learner; only recordings of new people in the tutor answer that.

| Training | p1 held-out rounds, per frame | Strangers, per frame | Strangers, per-letter mean | Strangers, worst group |
|---|---|---|---|---|
| Own takes only (p1 and p3; p1 alone was the model shipped before mined letters) | 91.25% | 47.80% | 59.4% | 57.6% |
| p1 half of each letter (shipped) | 94.46% | 87.38% | 88.2% | 87.2% |

Per letter (strangers; p1 held-out rounds in brackets):

| Letter | Strangers rows | Own takes only | p1 half of each letter |
|---|---|---|---|
| A | 13887 | 23% (100%) | 92% (100%) |
| B | 3029 | 98% (100%) | 98% (100%) |
| C | 6411 | 39% (81%) | 92% (73%) |
| D | 4796 | 72% (96%) | 87% (100%) |
| E | 15969 | 10% (90%) | 70% (86%) |
| F | 2173 | 98% (99%) | 99% (99%) |
| G | 2413 | 80% (70%) | 94% (100%) |
| H | 4010 | 96% (100%) | 96% (100%) |
| I | 10502 | 63% (100%) | 93% (100%) |
| K | 2084 | 54% (63%) | 87% (63%) |
| L | 7603 | 86% (92%) | 91% (94%) |
| M | 5198 | 35% (93%) | 88% (94%) |
| N | 8642 | 48% (65%) | 90% (94%) |
| O | 11760 | 66% (100%) | 90% (96%) |
| P | 1373 | 58% (100%) | 88% (100%) |
| Q | 36 | 39% (100%) | 72% (100%) |
| R | 10199 | 1% (90%) | 78% (90%) |
| S | 9718 | 18% (89%) | 87% (87%) |
| T | 8068 | 59% (89%) | 92% (89%) |
| U | 3225 | 46% (98%) | 81% (99%) |
| V | 1967 | 94% (96%) | 94% (98%) |
| W | 6717 | 88% (100%) | 92% (100%) |
| X | 440 | 86% (85%) | 91% (100%) |
| Y | 1716 | 70% (100%) | 75% (100%) |

## Leave-one-person-out

Train on everyone else plus the mined rows ('p1 half of each letter'), test on the person left out. This measures how well the model reads someone it has never seen. Letters missing from training are not tested: the mix gives mined rows only to letters with own frames, so the model never learns them. Seed 0; 3 seeds and the per-letter effect of adding p3 are in `results/p3-new-person.md`.

| Held out | Letters they have | Letters missing from training (not tested) | Frames tested | Accuracy | Smoothed |
|---|---|---|---|---|---|
| p1 | 24 | BCFGHIKLPQY | 8480 | 79.88% | 80.51% |
| p3 | 13 | none | 2909 | 94.22% | 95.43% |

## Within-take check (sanity only)

The old headline check: each take cut into 5 time blocks, training on 4 blocks of every take and testing on the fifth, with 12 frames left out each side. With the chosen setup it reads 97.18% of 17499 frames. Because the test frames come from takes the model trained on, this is much easier than the held-out rounds above, which is why it no longer is the headline: the previous model scored 100% here and still broke on small pose changes live.

## Letters inside own words (weak check)

**Weak check.** The word model (GRU) and forced alignment (`scripts/align.py`) pick the frames of each letter in p1's own word recordings, and both letter models read them (mean probability over the letter's frames). These are different takes from the letter recordings, but the same person on the same day and seat. The GRU marks each letter on only 1 or 2 frames, which may sit early or late in the held shape, and it places dropped first letters with low confidence (`results/alignment-gru-own-words.md`), so some 'misreads' may be alignment errors. J and Z are left out (they move). 118 letters in 30 words, 183 frames.

| Model | Letters read right | Most common misreads (signed as read) |
|---|---|---|
| Still takes only, image plane up to 35 degrees (the first model) | 55 of 118 (46.61%) | A as S (6), E as I (6), M as B (5), E as F (3), O as D (3), U as R (3), N as M (2), P as Q (2) |
| Every own take, chosen setup, no mined rows | 97 of 118 (82.20%) | M as W (6), P as L (2), A as O (2), R as U (2), N as U (2), P as Q (1), E as C (1), C as B (1) |
| Every take, chosen setup, p1 half of each letter (shipped) | 106 of 118 (89.83%) | M as W (3), P as L (1), P as Q (1), N as M (1), D as X (1), R as U (1), P as D (1), E as M (1) |

## Final model

Trained on every frame of every take above (all rounds), with the chosen setup, plus every mined row of the other signers mixed as 'p1 half of each letter', and exported to `site/public/models/letters.onnx` (input `shape`, 63 numbers per frame; output `probabilities`, 24 letters in the order ABCDEFGHIKLMNOPQRSTUVWXY).
