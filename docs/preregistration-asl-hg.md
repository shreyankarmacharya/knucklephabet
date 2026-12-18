# Preregistration: ASL-HG as new hands for the letter model (2026-12-09)

Written before any ASL-HG landmarks were extracted or any model read an ASL-HG photo.

## Data

ASL-HG (Mendeley Data, DOI 10.17632/j4y5w2c8w9.1, CC BY 4.0): photos of 10 volunteers, 100 per person per class. Only the 24 still letters are used (no J or Z, no digits). The raw photos stay in `~/Datasets/asl-hg/`, outside the repo; only numbers go in `results/asl-hg.md`. The participants' consent covered research and academic use, so this is used as an educational research tool and the data are never shared.

Each photo goes through the MediaPipe Hand Landmarker (the site's model file, `hand_landmarker/float16/1`, 2 hands, default confidence settings, IMAGE mode because photos are single frames), then `choose_hand` and `letter_features` (`docs/features-spec.md` section 5). A photo with no usable hand is dropped and counted in the detection table.

## Shipped model

`site/public/models/letters.onnx`, sha1 `2be0ba6ac6ca8664f74879703f6aa526163f4364` (commit 2c4d9b0: p1, p3 and mined letters, `SHIPPED_MIX`).

## Measures

- **Free new-person test:** the shipped file reads every usable ASL-HG photo. Per-person and per-letter accuracy (per photo), mean per-letter accuracy, and the most common confusions. Photos are single frames, so there is no smoothed figure.
- **Training comparison:** per-person, per-letter accuracy and confusions on held-out ASL-HG people; the existing stranger proxy (5 mined signer groups, per-letter mean); p1's held-out rounds (per frame and smoothed, per letter); p3 held out (per frame and smoothed).

## Baseline and candidate

- **Baseline:** the shipped recipe: p1 and p3 takes plus mined rows as `SHIPPED_MIX` (p1 and p3 frames are half of each letter's rows), `Settings()` defaults.
- **Candidate:** the same, plus every usable ASL-HG photo added to the own-takes side (trained every epoch, augmented like own takes). The mined sample per epoch stays the size it is in the baseline (its quota is still set by p1 and p3's frame counts). This is the only candidate. Any other mix tried afterwards is post hoc and is reported as such, never shipped tonight.

## Folds

To keep the cost down, each training holds out several things at once. Seeds 0, 1 and 2; each seed runs 5 folds for the baseline and 5 for the candidate (30 trainings in all).

| Fold | ASL-HG people held out (sorted IDs) | Stranger group held out | Own data held out |
|---|---|---|---|
| 0 | 1st and 2nd | 0 | p1 round 0 |
| 1 | 3rd and 4th | 1 | p1 round 1 |
| 2 | 5th and 6th | 2 | p1 round 2 |
| 3 | 7th and 8th | 3 | all of p3 |
| 4 | 9th and 10th | 4 | none |

So ASL-HG is leave-two-people-out (each person is read by models trained on the other 8), not leave-one-person-out: 5 trainings instead of 10 per seed. The baseline never trains on ASL-HG, so its ASL-HG numbers are a plain new-person test.

## Rule

"Spread" is the baseline's largest minus smallest value over the 3 seeds for that measure. All means are over the 3 seeds. Replace `letters.onnx` only if every check passes:

1. **ASL-HG new people:** mean per-letter accuracy (all 10 people pooled) above the baseline by more than its spread, and by at least 1 point.
2. **Strangers:** mean per-letter accuracy not below the baseline by more than its spread.
3. **p1 held-out rounds:** per frame and smoothed each not below the baseline by more than its spread; no p1 letter more than 10 points below the baseline.
4. **p3 held out:** per frame and smoothed each not below the baseline by more than its spread.
5. Python tests pass.

If it passes, the shipped file is retrained on everything (p1, p3, all 10 ASL-HG people, mined rows), seed 0. If any check fails, the shipped model stays and the numbers are reported.

**Amendment (2026-12-10, before any training run was scored):** G, H, P and Q are dropped from ASL-HG for training and for the ASL-HG measures, because ASL-HG signs them facing the other way from p1 and the mined signers (a convention mismatch found in the shipped-model test, `results/asl-hg.md`); the other 20 letters, the folds and the rule are unchanged.
