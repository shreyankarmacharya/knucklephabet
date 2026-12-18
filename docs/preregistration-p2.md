# Preregistration: p2 and p3's new letters (written 2026-12-09, before the data)

What this is: the plan for judging the letter models on two new sets of recordings, fixed before anyone has looked at them. The point is that nobody (including me) can pick the measure or the rule after seeing which one flatters a model.

Status when written: no p2 recording has been opened or read by me. A directory listing of `~/Downloads` showed one file name that starts with `p2_letter_a_` (its contents were not opened). p3's 11 new letters do not exist yet. Nothing below was tuned on either set.

## The data

- **p2** (a friend): all 24 static letters as varied takes (start correct, then tilt and wiggle a little), and maybe 3 or 4 words, each with one deliberate mistake. p2 has never been tested or trained on, so this is the clean new-person test.
- **p3** (who recorded 13 letters earlier): the 11 letters they have not recorded: C, G, H, K, L, P, Q, R, T, U, V. The shipped model has seen p3's hand (13 other letters) but never these letters, so this is a test of letters, not of a new person.

Both sets are read with `scripts/new_person.py`, the code behind `results/p3-new-person.md`, with these preset choices:

- p2's takes count as varied takes (no 1.5 s settling cut), like p3's and p1's varied takes. Small code change, committed before the data arrives: `p2` added to `VARIED_FROM` in `scripts/train_letters.py`.
- No `exclusions.csv` rows for p2 or for p3's new takes in the preregistered analysis. Dropping frames after seeing the results would be exploratory.
- p3 is scored only on the 11 new letters (new option `--letters CGHKLPQRTUV` on `new_person.py`, committed before the data arrives), because the shipped model trained on her other 13.

## The models

| Model | File | sha1 |
|---|---|---|
| Shipped (MLP 63-128-64-24, trained on p1, p3 and mined letters; commit 2c4d9b0) | `site/public/models/letters.onnx` | `2be0ba6ac6ca8664f74879703f6aa526163f4364` |
| Finger-shape model | only if it passes the decision rule in `scripts/shape_features.py`; its path and sha1 are added to this file by the commit that adds it | to be recorded |

If the shape model passes and replaces `letters.onnx`, the shipped model above stays testable with `git show 2c4d9b0:site/public/models/letters.onnx`, and the sha1 above is how to check you have the right file. If the shape model fails its rule, it is not tested on p2 at all and only the shipped model is.

The shape model, if it exists, takes the same 63 numbers as the shipped model (its extra measurements are computed inside the network from those 63), so `new_person.py` reads it with no change.

## Measures (all from `scripts/new_person.py`, no others are reported as results)

For each model, on each set:

1. Per-frame accuracy: every frame read on its own, over all frames.
2. Smoothed accuracy: the mean of the last 10 frames' probabilities, as the live letter mode does.
3. Per-letter accuracy (per frame, smoothed in brackets), and the per-letter mean of each of the two.
4. The confusion list: the 8 most common (signed, read-as) pairs by frames.

The per-letter mean (every letter counts the same) is the headline number for p2, since a person's takes are uneven in length.

## When the shape model wins on p2

All three must hold, shape model against the shipped model on the same p2 takes:

1. Per-letter mean, per frame: at least 2.0 points higher.
2. Per-letter mean, smoothed: at least 1.0 point higher.
3. Word check (below): no more false flags than the shipped model.

Lower by 2.0 points or more on measure 1 is a loss. Everything else is a tie. A tie or a loss means the shape model does not stay shipped on the strength of p2. The reason for the 2.0 points: p2 is one person, and the stranger proxy's seeds differ by about 0.3 points while p3's differ by about 1.4, so a smaller gap cannot be told from noise. The ten letters M, N, X, E, S, R, U, D, G and P are listed separately for context and do not enter the rule.

## p3's new 11 letters

A test of the shipped model before anyone trains on them: the same measures, on the 11 letters only. Nobody trains on these takes until `results/p3-new-letters.md` is written and committed. If the shape model exists it is read on them too, with the same measures, for the record; no win rule applies, because the set is small.

## The word check

The practice page's rule (`site/src/spanCheck.ts`, `scripts/span_check.py`): forced alignment picks each letter's frames, the letter model reads the mean probability over them, and a letter is flagged when its top letter is not the target. As `new_person.py` already does it, for each model:

- Mistakes caught: of the deliberate mistakes, how many were flagged at the labelled position.
- False flags: letters flagged in the correctly signed words, plus flags on the other letters of the mistake words.

The margin rule and the greedy decode that `new_person.py` also prints are not part of the decision; they are reported as written. With 3 or 4 words, the counts are small, so they are read as counts, not percentages.

## One analysis each

Each analysis above is run once, on the data as recorded, and written to `results/p2-new-person.md` and `results/p3-new-letters.md`. No re-runs with a changed threshold, exclusion, smoothing length, alignment setting or letter subset after the numbers are seen. Anything decided after that is labelled exploratory in the write-up and cannot change a verdict above. A failed recording (camera lost, wrong letter) may be re-recorded before any analysis is run; a recording is not replaced after its numbers are seen.

## Amendment (2026-12-10, before any p2 or new p3 recording was opened)

Still true when this was written: no p2 recording and no new p3 recording has been opened or read.

- **The finger-shape model failed its own rule** (its report was never merged into this repository). So, as written above, it is not tested on p2.
- **The model under the rules above is the one named in the table, sha1 `2be0ba6a`.** It is no longer the shipped file, so the results call it "before ASL-HG". Get it with `git show 2c4d9b0:site/public/models/letters.onnx`.
- **Added comparison: the ASL-HG model**, sha1 `6492f95fe889cfc08a640420911facae6d2fc7df`. It won its own preregistered rule (`docs/preregistration-asl-hg.md`, `results/asl-hg.md`) after this file was written, and is now `site/public/models/letters.onnx`. It is read on both sets with the same measures and labelled as an added comparison.
- **Rule for keeping the ASL-HG model, fixed now:** it stays shipped unless, on p2, its per-letter mean per frame is 2.0 points or more below the before-ASL-HG model. That is the same loss threshold as above, for the same reason. If it loses, `letters.onnx` goes back to sha1 `2be0ba6a`. p3's new letters are reported for both models with no rule, as above.
- **How it is run:** `scripts/run_preregistered.sh p2` and `scripts/run_preregistered.sh p3`, each once. The script checks both sha1s and refuses to overwrite an existing results file.
- **Correction to p3's letter list.** The list above (C, G, H, K, L, P, Q, R, T, U, V) was wrong. p3 already has takes of R, T, U and V, recorded on 2026-12-09, and the shipped models trained on them. The 11 letters she has never recorded are B, C, F, G, H, I, K, L, P, Q and Y (the same list as `results/p3-new-person.md`). The p3 test scores those 11 (`--letters BCFGHIKLPQY`). Found from file names only, before any new p3 take existed.
- **Build paths stripped (2026-12-10, still before any p2 or new p3 recording was opened).** PyTorch had written the exporting code's folder paths into the model files. They were removed; the weights are identical and the outputs match exactly, but the file's sha1 changed. The ASL-HG model above is now sha1 `426b1382cc043317fcb90038d64da7b7bad196ab`, and the runner checks that. The before-ASL-HG model is still taken unchanged from commit `2c4d9b0` (sha1 `2be0ba6a`).

## Amendment (2026-12-10, written before p6's takes were downloaded or opened)

Status when written: the friend preregistered here as p2 has recorded the 24 still letters on the friends page under the code p6, one take each. The takes are only in the private data repository. None of them has been downloaded, opened or scored, and no p6 file is on disk.

- **p6 is p2.** They are the same person. This comes from the project owner (2026-12-10), not from any data.
- **p6 is held out**, like p4 and p9: test data only, never trained or tuned on (see `docs/preregistration-friends.md`).
- **The p2 letter test runs on the 24 takes recorded under code p6**, in `~/Datasets/held-out-recordings/`. The measures, the two models, the keep rule for the ASL-HG model (it stays shipped unless its per-letter mean per frame is 2.0 points or more below the before-ASL-HG model) and "one analysis, no exclusions, no re-runs" all stay as written. The results file is still `results/p2-new-person.md`; inside it the person appears as p6.
- **Varied takes.** p6 already counts as varied (`VARIED_FROM` in `scripts/train_letters.py`, commit dd1090c), as p2 does. No code change is needed for this.
- **No word check.** No words were recorded, so it is not reported.
- **Later takes are not part of this test.** Anything the same person records after these 24 takes is left out of it.
- **How it is run:** `scripts/run_preregistered.sh p2`, once, which now reads person p6 from the held-out folder.
