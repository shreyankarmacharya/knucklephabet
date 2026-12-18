# Preregistration: retraining the letter model with friends' takes (written 2026-12-10, before the data)

What this is: the rule for whether a letter model retrained with the training friends' recordings replaces the shipped one, fixed before any training friend has recorded. It serves steps 2 to 4 of the project path: retrain with friends, score on held-out strangers, ship only if it wins.

Status when written: `scripts/pull_friends.py --dry-run` on 2026-12-10 lists only p4 (24 takes), p6 (24 takes, the same person as p2) and p15 (1 take, the owner's test code). No training friend (p5, p7, p8, p10 to p14) has a take in the data repository or on disk. p4 and p6 have already been scored on the shipped model (`results/p4-new-person.md`, `results/p2-new-person.md`); nothing else about them has been read.

## The models

- **Baseline:** the shipped recipe, exactly as `scripts/asl_hg.py ship` builds it: the p1 and p3 takes the shipped model was trained on (once friends' takes are in `own-recordings`, the baseline must filter their codes out, because `load_data` reads every take there), mined letters as `SHIPPED_MIX`, ASL-HG's 20 letters as extra rows, `Settings()` defaults. Check before anything else: the baseline trained on everything with seed 0 must have sha1 `426b1382cc043317fcb90038d64da7b7bad196ab` (the shipped `letters.onnx`). If it does not, stop and find out why.
- **Candidate:** the same, plus every reviewed take of the training friends (p5, p7, p8, p10 to p14) as own takes, the way they arrive when moved into `~/Datasets/own-recordings/`. Because the mined sample per letter is sized from the own takes, it grows with them, so the own takes stay half of each letter's rows. This is the recipe that would ship; no other mix is tried. Any other mix tried afterwards is post hoc, is reported as such, and cannot ship under this rule.
- Training friends' takes go through the usual review (`scripts/review_takes.py`, `scripts/check_own_recordings.py`) before they are moved, and may get `exclusions.csv` rows like p1 and p3. Both of their takes of C, O and E train.

## When it runs

Once, when the owner calls time on recording, with whichever training friends' reviewed takes are in `own-recordings` that day. It needs at least one training friend with at least 12 letters; otherwise there is nothing to test. Takes that arrive later are not added to this run.

First, as `docs/preregistration-friends.md` requires, the shipped model is scored on every friend's takes (training friends, and p9 if p9 has recorded) with `scripts/new_person.py`, and those numbers are committed before any training.

## Who is scored, and how

**New webcam people.** Everyone below is read only by models that never trained on them.

- **Held-out strangers:** p6 (who is p2), p4 and p9, whichever have takes when the rule runs. Read by the baseline and the candidate each trained on everything, seeds 0, 1 and 2 (6 trainings). No exclusions. If p9 never records, nobody replaces them.
- **Training friends, left out:** the 5 folds below. Training friend number i (counting from 0, sorted by code number) is left out in fold i mod 5. The baseline never trains on friends, so for it this is a plain new-person test; it is read in the same folds for symmetry.

**Folds** (seeds 0, 1 and 2; 5 folds per seed per model, 30 trainings), as in `docs/preregistration-asl-hg.md`, with ASL-HG photos now training in every fold:

| Fold | Stranger group held out | Own data held out | Training friends left out |
|---|---|---|---|
| 0 | 0 | p1 round 0 | friends 0 and 5 |
| 1 | 1 | p1 round 1 | friends 1 and 6 |
| 2 | 2 | p1 round 2 | friends 2 and 7 |
| 3 | 3 | all of p3 | friend 3 |
| 4 | 4 | none | friend 4 |

**Takes and letters.** Each person is scored on the first take of each letter they recorded (earliest timestamp), so a second take of C, O or E is never scored. That matches the friends page's own score and how p2 and p4 were read. Each person's per-letter mean is over the letters they recorded, so a friend who stopped early is scored on fewer letters, the same ones for both models. Friends count as varied takes (no 1.5 s settling cut).

**Measures** (the same as `new_person.py`; the self-check below confirms the new code agrees with it): per-frame accuracy, smoothed accuracy (mean of the last 10 frames' probabilities), the per-letter mean of each, and the most common confusions. The headline for every person is the **per-letter mean, per frame**. "Spread" is the baseline's largest minus smallest value over the 3 seeds for that measure; all means are over the 3 seeds.

**Self-check before reading any candidate number:** the baseline at seed 0 trained on everything is the shipped model, so its p6 and p4 figures must match `results/p2-new-person.md` and `results/p4-new-person.md`. If they do not, stop and find out why.

## Rule

Replace `letters.onnx` only if every check passes:

1. **New webcam people (must gain):** the mean over people (each person counts the same, held-out strangers and left-out training friends together) of the per-letter mean per frame is above the baseline by more than its spread, and by at least 1.0 point.
2. **Held-out strangers:** their mean over people is not below the baseline by more than its spread, and no held-out person's per-letter mean per frame is 2.0 points or more below the baseline (the p2 loss threshold).
3. **Stranger proxy (mined signer groups):** per-letter mean not below the baseline by more than its spread.
4. **p1 held-out rounds:** per frame and smoothed each not below the baseline by more than its spread; no p1 letter more than 10 points below the baseline.
5. **p3 held out:** per frame and smoothed each not below the baseline by more than its spread. This is the form the ASL-HG rule used. With p3's few takes the spread is wide (about 6 points in `results/asl-hg.md`), so this only catches a large drop. p3 is trained on and close to the owner's setup, so a small drop for her does not say the model got worse on strangers.
6. Python tests pass.

If it passes, the candidate recipe is trained on everything (p1, p3, the training friends, mined rows, ASL-HG), seed 0, and replaces `site/public/models/letters.onnx`; its sha1 goes in the results. If any check fails, the shipped model stays and the numbers are reported. Results go in `results/friends-retrain.md`, numbers only.

## Known weaknesses, stated now

- **Few people.** Probably 2 to 3 training friends and 2 to 3 held-out strangers, mostly one take per letter. Per-letter figures will be noisy; the rule only uses means over people.
- **C, O and E were chosen with knowledge of p2 and p4.** The friends page asks for C, O and E twice because both strangers failed C. So the candidate gets extra data on exactly the letters p2 and p4 got wrong, which tilts check 2 toward it on those letters. For context only, the held-out strangers' per-letter mean without C, O and E is also reported; it does not enter the rule.
- **Same setting.** Friends and held-out strangers all recorded on the same friends page with the same instructions, so a gain partly reflects that setup. The stranger proxy is the outside check.
- **Device differences.** p4 recorded at about 10 frames a second and p2 at about 24, so per-person numbers can swing with the device.

## One analysis

Run once, on the data as recorded. No re-runs with a changed threshold, fold, exclusion, letter subset or person list after the numbers are seen. Anything decided afterwards is labelled exploratory and cannot change the verdict. Whether p4, p6 and p9 may later join training is a separate decision, made only after the final model is chosen.

## Clarification (2026-12-11, before the run, while the script was written; no result had been computed)

Writing `scripts/friends_retrain.py` raised seven questions the rule above did not settle. The owner answered them before any training friend was scored by a retrained model and before any held-out frame was read for this rule:

1. **Exclusions.** Training friends' `exclusions.csv` rows apply both in training and when a friend is scored in the fold that leaves them out, as in `scripts/new_person.py`. Held-out strangers keep no exclusions.
2. **First takes.** p1's held-out rounds and p3 are scored on every take, as in `scripts/asl_hg.py`. The first-take rule is for training friends and held-out strangers.
3. **Friends with few letters.** A training friend with fewer than 12 letters still trains and is scored. The 12-letter condition is only the gate for running at all.
4. **Self-check.** The self-check reads the seed-0 baseline through onnxruntime, exported as the shipped file is, as `scripts/new_person.py` did, and must match `results/p2-new-person.md` and `results/p4-new-person.md` exactly.
5. **Check 6.** "Python tests pass" runs in the `report` step.
6. **Check 1.** It needs both conditions: a gain above the spread, and a gain of at least 1.0 point.
7. **The shipped file.** It is the candidate recipe retrained on everything with seed 0 by the `ship` step. It need not be bit-identical to the seed-0 candidate scored in the run, and its sha1 goes in the results.

Two guards in the script stop the run without changing any number:

- `~/Datasets/own-recordings/` may hold only p1, p3 and training-friend codes (p5, p7, p8, p10 to p14). Any other code (a held-out stranger, p15 or an unknown code) stops the run.
- `run` waits until every training friend, and p9 if p9 has recorded, has a committed before-training score (`results/<code>-new-person.md`), as `docs/preregistration-friends.md` requires.

## Note: the recording cutoff and p9's missing K (2026-12-14, before the run and before any p9 take was opened)

Status when written: p9's 26 takes (23 letters; C, E and O twice) are downloaded. Only their file names have been read. No p9 take has been opened or scored, and no retrained model exists.

- **Cutoff.** The owner calls time on recording at the end of Tuesday 2026-12-15, moved from Monday 2026-12-14 because p10 gets a laptop on Tuesday. The run happens after that, with whoever has recorded by then.
- **p9's K.** p9 has no K take, seen from the file names alone. The owner asks p9 to record it. If it arrives by the cutoff, p9 is scored on 24 letters, otherwise on 23, the same letters for both models.
- **Only K is added.** If p9 records any other letter again, the first-take rule already ignores it in the run.
- **p9 on the shipped model** is scored now on the 23 letters, as step one of "When it runs" requires. If K arrives, the same script is run again on all of p9's takes and replaces `results/p9-new-person.md` before the run. No decision rests on either version.

## Addition: a blind sign check of the held-out strangers, after the run (2026-12-14, before the run)

Status when written: the shipped model's scores on p4, p6 and p9 are known, per letter. No retrained model exists, and no held-out take has been looked at by a person or a judge.

Why: held-out takes are scored as recorded, so a letter signed wrong counts against the model. That hardly moves the comparison of two models on the same takes, but it can make the absolute score too low or too high. This check measures that. It comes after the run, and covers every letter, because checking only the letters a model failed would raise the score of any model.

- **When:** only after `results/friends-retrain.md`, with its verdict, is committed.
- **What is judged:** the first take of every letter from p4, p6 and p9 (the scored takes), whatever the models read.
- **How:** one AI session draws the hand points under neutral item numbers, in shuffled order. A separate AI session, which sees nothing else, judges them from the drawings and the standard ASL manual alphabet alone. It is told the intended letter, and it does not see the person's code, any model output or anything in `results/`.
- **Verdicts:** `correct`, `borderline`, `wrong` or `can't tell` (including poor tracking). They are committed before they are matched with any model's reading.
- **Two numbers:** the official score on all takes, unchanged, and a second one without the takes judged `wrong`. Both are given for the baseline and the candidate, per person, as the per-letter mean per frame over seeds 0, 1 and 2. `borderline` and `can't tell` stay in. The number of takes dropped is always given beside the second score.
- **What it cannot do:** change the verdict of this rule, the official scores or the shipped model, or remove a held-out take from the official score of a later test.
