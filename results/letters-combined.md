# Letter model with mined letters from other signers (2026-12-09)

Numbers only. p1's recordings and the mined rows stay outside the repo (competition rule 7.B). Rerun with `uv run python scripts/combine_letters.py run` (about 40 minutes on 6 CPU cores) and then `report`, which rewrites this file.

## Question

Does training on p1's frames plus letters mined from 106 competition signers (`results/mined-letters.md`) read new people better, without reading p1 worse?

## Data

- **p1**: 14590 frames in 3 recording rounds (still takes, first and second varied takes), `exclusions.csv` applied, as in `results/letters.md`.
- **Mined**: 141936 rows from 106 signers at the chosen cut-off of `results/mined-letters.md` (p >= 0.9, surest frame seen, surest frame +-1). Q has 36 rows, X 440.

The mined signers are split into 5 groups (every signer's rows in one group, groups of similar size, `signer_folds` in `scripts/mine_letters.py`). Every group has rows of all 24 letters.

| Group | Signers (train_subset + val) | Rows | Q rows | X rows |
|---|---|---|---|---|
| 0 | 19 (18 + 1) | 28433 | 12 | 67 |
| 1 | 20 (19 + 1) | 28443 | 2 | 83 |
| 2 | 22 (18 + 4) | 28366 | 2 | 64 |
| 3 | 23 (19 + 4) | 28352 | 11 | 122 |
| 4 | 22 (17 + 5) | 28342 | 9 | 104 |

## The two measurements

1. **p1 held-out rounds**: train on two of p1's rounds (plus mined rows), test on the third, for each round. The same test as `results/letters.md`.
2. **New-person proxy (strangers)**: for each group, train on all of p1 plus the other groups' mined rows, and read the held-out group's mined rows. p1-only training sees no mined rows, so its one model reads every group. 'Per-letter mean' is the mean of the 24 letters' accuracies, so common letters (E, A) do not outweigh rare ones (Q, X).

**What the proxy can and cannot tell us.** It is the first measure of reading people the model has never seen: 106 signers, many hands, cameras and rooms. But (a) its labels come from the word model and forced alignment, and a shape-only model trained on other signers agrees with them on only about 88.6% of rows (`results/mined-letters.md`), so about 1 row in 9 may carry a wrong label and no model should be expected to score near 100%; (b) models trained on mined rows learn the competition's own style (fluent signers, MediaPipe Holistic tracking, the word model's idea of where a letter is), so they have a home advantage over p1-only training here; (c) the signers are fluent and sign letters inside fast phrases, unlike a beginner holding one letter in the tutor. So read it as relative: which training reads strangers better, not how well the tutor will work for a new learner. Only recordings of new people in the tutor answer that.

## How p1 and mined rows are mixed

Every epoch (one pass over the training data) uses all of p1's training frames plus a fresh random sample of mined rows, chosen per letter so that p1's frames are a fixed share of each letter's rows. A share of a quarter means 3 mined rows for every p1 frame of that letter. Drawing a new sample each epoch uses many more of the 142k mined rows than a fixed sample would. A letter with fewer mined rows than its quota (Q, and X at small shares) gives all it has, or is repeated up to the quota in the 'repeated' mix. 'Turned' is the training-time turning of `results/letters.md` (toward or away from the camera up to 30 degrees, in the image plane up to 35). Same model and settings as the shipped one: MLP 63-128-64-24, 40 epochs, batch 128. Every mix is trained with 3 seeds (random starts).

## Results

Mean of 3 seeds, with the lowest and highest seed in brackets.

| Mix | p1 rounds, per frame | p1 rounds, smoothed | Strangers, per frame | Strangers, per-letter mean | Strangers, worst group |
|---|---|---|---|---|---|
| p1 only (the model shipped before) | 91.5% (91.2 to 92.3) | 92.0% (91.7 to 92.5) | 44.7% (43.8 to 46.2) | 57.2% (56.0 to 59.1) | 55.3% |
| p1 half of each letter | 93.3% (92.8 to 93.7) | 93.9% (93.3 to 94.3) | 87.0% (86.9 to 87.2) | 87.4% (87.2 to 87.5) | 85.7% |
| p1 a quarter of each letter | 93.1% (92.2 to 94.3) | 93.8% (92.8 to 94.9) | 89.2% (89.0 to 89.3) | 88.6% (88.5 to 88.8) | 87.0% |
| p1 a tenth of each letter | 91.6% (90.6 to 92.3) | 92.3% (91.3 to 92.9) | 91.0% (90.9 to 91.1) | 88.5% (88.2 to 88.8) | 86.3% |
| p1 a quarter, scarce mined letters repeated | 93.2% (92.2 to 94.1) | 93.8% (92.8 to 94.7) | 89.1% (88.8 to 89.5) | 90.0% (89.8 to 90.4) | 88.7% |
| p1 a quarter, mined rows not turned | 91.5% (91.2 to 91.8) | 92.0% (91.7 to 92.3) | 89.9% (89.7 to 90.2) | 89.7% (89.4 to 89.9) | 88.4% |
| p1 a quarter, nothing turned | 92.9% (92.3 to 93.2) | 93.6% (93.2 to 93.8) | 89.8% (89.8 to 89.9) | 90.1% (90.0 to 90.2) | 88.7% |

Seed 0 of 'p1 only' is the model shipped before this comparison (checked on 2026-12-09: the shipped file and the retrained seed-0 model gave the same letter on 100% of mined rows). On strangers it reads 44.1% of rows, per-letter mean 56.5%, worst group 54.4%.

### By group (per-letter mean, mean of 3 seeds)

| Group | p1 only | p1 half of each letter |
|---|---|---|
| 0 | 59.5% | 87.7% |
| 1 | 58.7% | 91.1% |
| 2 | 57.9% | 87.6% |
| 3 | 55.7% | 87.3% |
| 4 | 55.3% | 85.7% |

### By where the signers come from (per-letter mean, seed 0)

train_subset clips were in the word model's training set, val clips were not.

| Signers | Rows | p1 only | p1 half of each letter |
|---|---|---|---|
| train_subset (91) | 71221 | 57.3% | 87.1% |
| val (15) | 70715 | 55.8% | 87.9% |

## Per letter

p1 columns: per-frame accuracy on p1's held-out rounds (mean of 3 seeds). Stranger columns: share of the letter's mined rows read as their mined label, all groups pooled (mean of 3 seeds); misreads are seed 0.

| Letter | p1 rounds: p1 only | p1 rounds: p1 half of each letter | Strangers rows | Strangers: p1 only | Strangers: p1 half of each letter | p1 only misreads strangers as | p1 half of each letter misreads as |
|---|---|---|---|---|---|---|---|
| A | 100.0% | 99.7% | 13887 | 28.4% | 91.5% | T 62%, M 8% | T 3%, O 1% |
| B | 100.0% | 100.0% | 3029 | 97.5% | 98.1% | W 2%, F 1% | W 0%, F 0% |
| C | 86.8% | 79.3% | 6411 | 50.0% | 92.3% | B 45%, F 2% | B 2%, O 2% |
| D | 97.9% | 100.0% | 4796 | 74.9% | 86.9% | K 12%, R 4% | O 7%, N 1% |
| E | 87.8% | 86.8% | 15969 | 10.4% | 71.9% | C 62%, O 6% | C 12%, O 6% |
| F | 98.5% | 98.5% | 2173 | 98.2% | 98.8% | O 1%, B 0% | I 0%, B 0% |
| G | 69.8% | 100.0% | 2413 | 84.1% | 93.7% | X 10%, H 3% | P 2%, L 1% |
| H | 99.8% | 100.0% | 4010 | 95.8% | 95.8% | K 2%, G 1% | P 1%, G 1% |
| I | 96.6% | 100.0% | 10502 | 63.6% | 91.0% | Y 25%, O 4% | Y 7%, A 1% |
| K | 63.5% | 63.5% | 2084 | 58.7% | 88.0% | U 23%, R 13% | N 2%, R 2% |
| L | 92.3% | 98.0% | 7603 | 77.8% | 90.6% | G 13%, D 6% | A 3%, D 2% |
| M | 91.3% | 89.6% | 5198 | 13.9% | 86.8% | E 25%, W 15% | E 3%, O 3% |
| N | 73.0% | 72.5% | 8642 | 16.8% | 88.4% | M 40%, K 12% | T 4%, K 2% |
| O | 98.1% | 93.4% | 11760 | 45.8% | 87.9% | C 29%, M 6% | E 4%, M 3% |
| P | 100.0% | 100.0% | 1373 | 57.2% | 87.3% | H 20%, X 10% | H 3%, K 3% |
| Q | 100.0% | 99.7% | 36 | 33.3% | 59.3% | T 22%, P 17% | G 22%, T 8% |
| R | 93.4% | 89.8% | 10199 | 0.7% | 80.7% | U 43%, W 30% | U 12%, D 2% |
| S | 83.5% | 82.2% | 9718 | 17.9% | 85.3% | M 30%, T 28% | A 7%, T 3% |
| T | 86.5% | 91.7% | 8068 | 62.4% | 89.6% | X 19%, G 7% | A 3%, S 2% |
| U | 96.9% | 97.2% | 3225 | 54.8% | 77.7% | V 39%, W 7% | R 15%, D 2% |
| V | 94.8% | 97.9% | 1967 | 92.9% | 93.6% | K 2%, U 1% | U 2%, R 1% |
| W | 100.0% | 100.0% | 6717 | 88.0% | 91.8% | V 6%, B 4% | V 3%, R 1% |
| X | 90.6% | 99.3% | 440 | 78.2% | 89.8% | H 5%, K 5% | G 3%, D 3% |
| Y | 100.0% | 99.6% | 1716 | 71.5% | 80.3% | I 22%, T 4% | I 13%, A 3% |

## Decision

Judged mix: **p1 half of each letter** (the best on strangers among mixes that keep p1's rounds; if none keeps them, the best on strangers). Rule fixed before the combined runs:

- Yes: Strangers: mean per-letter accuracy at least 5 points above p1 only
- Yes: Strangers: better in every group
- Yes: p1 held-out rounds: per frame at most 1 point below p1 only
- Yes: p1 held-out rounds: smoothed at most 1 point below p1 only
- Yes: p1 held-out rounds: no letter more than 10 points below p1 only

Strangers per-letter mean: p1 only 57.2%, p1 half of each letter 87.4%. p1 rounds per frame: p1 only 91.5%, p1 half of each letter 93.3%.

**Outcome: ship this mix, trained on every p1 frame and every mined row (`scripts/train_letters.py`, `SHIPPED_MIX`).**

## Letters inside own words (weak check)

p1's own word recordings, letters found by the word model and forced alignment, as in `results/letters.md` (same caveats: alignment can be off by a frame or two). Both models trained on every p1 frame, seed 0.

| Model | Letters read right | Most common misreads (signed as read) |
|---|---|---|
| p1 only | 97 of 118 (82.2%) | M as W (6), N as U (3), E as O (2), P as L (1), P as Q (1), K as G (1) |
| p1 half of each letter, all mined rows | 109 of 118 (92.4%) | M as W (2), P as L (1), P as Q (1), N as R (1), D as X (1), P as D (1) |
