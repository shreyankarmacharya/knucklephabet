# Preregistration: ASL Hands as new hands for the letter model (written 2026-12-10, before the data)

What this is: the rule for whether a letter model trained with the ASL Hands photos replaces the shipped one, fixed before any ASL Hands photo is downloaded. It is the next experiment after the friends retrain (`docs/preregistration-retrain.md`) and does not change that rule.

Status when written: nothing from ASL Hands is on disk. Only the Kaggle metadata, the first page of the file list (`images/<person>/<letter>/<n>.jpg`) and the paper have been read. No model has read an ASL Hands photo. The friends retrain has not run.

## Data

ASL Hands (Kaggle `piotrpopis/asl-hands`, licence ODbL-1.0; paper: Chwesiuk and Popis, "The ASL Dataset for Real-Time Recognition and Integration with LLM Services", International Journal of Electronics and Telecommunications, 2024, DOI 10.24425/ijet.2024.152513). The paper describes 16 volunteers aged 22 to 34, each in their own folder, with up to 100 webcam images per letter grabbed automatically whenever MediaPipe found a hand. Their ASL experience is not stated, and the authors did not check that each sign is correct.

- Letter folders 0 to 25 are A to Z. J (9) and Z (25) are dropped, because they are drawn in the air. The other 24 letters are used.
- The photos stay in `~/Datasets/asl-hands/`, outside the repo, and are never committed or shared. Only numbers go in `results/asl-hands.md`.
- Each photo goes through the MediaPipe Hand Landmarker exactly as for ASL-HG (`docs/preregistration-asl-hg.md`): the site's model file, 2 hands, default confidence, IMAGE mode, then `choose_hand` with each person's most common hand label as the signing hand, then `letter_features`. A photo with no usable hand is dropped and counted in a detection table per person.
- If the download does not hold 16 person folders, the folds below use however many there are, and the count is reported.

## Sign check (before any model reads ASL Hands)

Because nobody checked these signs, a blind check comes first, using the method of the friends review (`docs/learner-mistakes.md`), but on the photos themselves:

- For each person and letter, the photo in the middle of the sorted file list is shown, one sheet per person with the 24 letters. A separate AI session judges each against the standard ASL handshape (`correct`, `borderline`, `wrong`, `can't tell`) with no model output in sight.
- **A person-letter judged `wrong` is dropped**: all its photos leave training and the ASL Hands measures.
- **A letter judged `wrong` for at least half of the people is dropped for everyone.** This covers a different convention for the whole set, as G, H, P and Q were for ASL-HG.
- `borderline` and `can't tell` are kept.
- The verdicts and the resulting drop list are committed before any model reads an ASL Hands photo.

## When it runs

Once, after both of these are committed: the friends retrain's result (`results/friends-retrain.md`) and the sign check's drop list. If the friends retrain has not run by then, this waits for it.

## The models

- **Baseline:** the recipe of the `letters.onnx` that is shipped when this runs, exactly as it was built (after the friends retrain, either the friends recipe or the current ASL-HG recipe). Check before anything else: the baseline trained on everything with seed 0 must have the shipped file's sha1. If it does not, stop and find out why.
- **Candidate:** the same, plus every usable ASL Hands photo that survives the sign check, added as extra rows trained every epoch, the way ASL-HG photos are added (`extra` in `train_letters.fit_model`). The mined sample per epoch stays the size it is in the baseline. This is the only candidate. Any other mix tried afterwards is post hoc, is reported as such, and cannot ship under this rule.

## Folds

Seeds 0, 1 and 2. Each seed runs 5 folds for the baseline and 5 for the candidate (30 trainings). People are numbered from 0, sorted by folder number for ASL Hands and by code number for training friends.

| Fold | ASL Hands people held out | Stranger group held out | Own data held out | Training friends left out |
|---|---|---|---|---|
| 0 | i mod 5 = 0 | 0 | p1 round 0 | i mod 5 = 0 |
| 1 | i mod 5 = 1 | 1 | p1 round 1 | i mod 5 = 1 |
| 2 | i mod 5 = 2 | 2 | p1 round 2 | i mod 5 = 2 |
| 3 | i mod 5 = 3 | 3 | all of p3 | i mod 5 = 3 |
| 4 | i mod 5 = 4 | 4 | none | i mod 5 = 4 |

- ASL Hands people are held out only from the candidate (the baseline never trains on them).
- Training friends are the reviewed friends' takes in `~/Datasets/own-recordings/`. If the shipped recipe trains on friends, each friend is left out of both models in their fold. If it does not, neither model trains on any friend, and every friend is a new person in every fold. p7's X take stays out (owner's decision, 2026-12-10).
- ASL-HG photos train in every fold, as in the shipped recipe.

## Measures

The same as `docs/preregistration-retrain.md` for webcam people: each person is scored on the first take of each letter they recorded, and the headline is the **per-letter mean, per frame**. Also the smoothed figures, the stranger proxy's per-letter mean, p1's held-out rounds per frame and smoothed and per letter, and p3 held out. ASL Hands held-out people are scored per photo, as ASL-HG was. "Spread" is the baseline's largest minus smallest value over the 3 seeds for that measure, and all means are over the 3 seeds.

## Rule

Replace `letters.onnx` only if every check passes:

1. **New webcam people (must gain):** the mean over training friends (each friend counts the same, each read in the fold that leaves them out) of the per-letter mean per frame is above the baseline by more than its spread, and by at least 1.0 point.
2. **Stranger proxy (mined signer groups):** per-letter mean not below the baseline by more than its spread.
3. **p1 held-out rounds:** per frame and smoothed each not below the baseline by more than its spread; no p1 letter more than 10 points below the baseline.
4. **p3 held out:** per frame and smoothed each not below the baseline by more than its spread (a loose guard, as in the retrain rule).
5. Python tests pass.

**Reported for context only, never part of the decision:**
- ASL Hands held-out people (per-letter mean per photo, per person). They share the set's camera and setup with the people the candidate trained on, so a gain there partly reflects that setup, as noted for ASL-HG in `results/asl-hg.md`.
- The held-out strangers p4, p6 and p9 (if p9 has recorded), read by both models trained on everything, seeds 0 to 2. p4 and p6 decide the friends retrain, so they do not decide this one too.
- Per-letter tables for everyone, including N, P, S and T.

If it passes, the candidate recipe is trained on everything, seed 0, and replaces `site/public/models/letters.onnx`; its sha1 goes in the results. The ODbL asks for a notice when a work made from the database is shared, so the site's credits and the README then say the letter model was trained partly on the ASL Hands database (ODbL-1.0), with the paper cited. If any check fails, the shipped model stays and the numbers are reported.

## Known weaknesses, stated now

- **Unchecked signs, checked lightly.** The authors did not verify the signs. The sign check sees one photo per person-letter and is done by an AI judge, not a fluent signer, so a person who drifts within a letter can slip through.
- **Near-copies.** Up to 100 images per letter come from a few seconds of webcam video, so they are much more alike than 100 separate photos. The data adds 16 people, not 1,600 hands.
- **Friends are reused.** Check 1 uses the same friends whose left-out scores help decide the friends retrain. They are training data, not test-only people, and each fold is a fresh training, but two decisions now rest on the same few people. There are probably 4 to 8 of them, so per-friend figures are noisy and the rule uses only their mean.
- **Letters seen in advance.** Before this rule was written, the friends' scores showed N, P, S and T failing even when signed correctly (`docs/learner-mistakes.md`). The rule does not single out any letter; those letters are reported for context only.
- **Different people, different setting.** The volunteers are adults in Poland on their own webcams, and the friends recorded on the friends page. That difference is the point of the test, but it means a gain or loss may come from the setting as much as from the hands.

## One analysis

Run once, on the data as downloaded and checked. No re-runs with a changed threshold, fold, drop, letter subset or person list after the numbers are seen. Anything decided afterwards is labelled exploratory and cannot change the verdict.

## Amendment: folder 8 is a copy of folder 3 (2026-12-10, after the download, before any model read ASL Hands)

Status when written: the photos are downloaded and turned into hand points (`scripts/asl_hands.py`), and the sign-check sheets are made. No letter model has read any ASL Hands photo or feature, and no sign-check verdict has been read.

- **Person folders 3 and 8 are byte-for-byte identical** (all 2,600 files), so the download holds at most 15 people, not 16. Only exact file copies were checked; two other folders could still show the same person.
- **Folder 8 is dropped** from training, from every measure and from the folds (owner's decision). Keeping it would not put the same photos on both sides of a fold, because both copies land in the same fold, but that person would count twice in training and twice in the results.
- **Folds:** the remaining 15 people are numbered 0 to 14 in order of folder number, skipping 8, and person i is held out in fold i mod 5 (3 people per fold).
- **Facts that change nothing in the rule**, recorded here so they are not decided later: folders 9, 12 and 13 have no photos for several letters and folder 4 has 29 photos of I, so those people are scored on the letters they have; MediaPipe finds a hand in 28% of folder 1's photos, so folder 1 gives few rows; folder 6 signs with the left hand, which the features already mirror.

## Clarification (2026-12-15, before the run, while the script was written; no result had been computed)

Status when written: `scripts/asl_hands_retrain.py` and its tests are written on made-up data only. It has not run on any real data. No letter model has read an ASL Hands photo or feature, and the friends retrain has not run. Writing the script raised two questions the rule above did not settle. The owner answered them:

1. **Which reading of a training friend counts.** Each training friend (number i, sorted by code number) is scored only by the models of fold i mod 5, as the fold table says and as in the friends retrain. This holds under either baseline. When the baseline is the ASL-HG recipe, "every friend is a new person in every fold" means no model trains on any friend; it does not mean a friend's readings are averaged over the five folds.
2. **"At least half of the people" for dropping a letter for everyone** counts all 15 people used (folder 8 excluded), not only the people who have photos of that letter.

How the script handles the rest, recorded here so it is not decided later: a non-empty drop list is written in `docs/asl-hands-sign-check.md` under "Drop list" as `- H03 G` (one person and letter) or `- G for everyone`; under the friends recipe the baseline reproduces the shipped sha1 only if `own-recordings`, the mined letters and ASL-HG are unchanged since `friends_retrain.py ship`, so any later change stops the run.
