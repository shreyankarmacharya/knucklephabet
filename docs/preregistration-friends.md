# Preregistration: which friends are held out of training (written 2026-12-10, before the data)

What this is: the rule for which friends' recordings from the friends page may train the letter model, fixed before any friend has recorded. Without it, every friend would end up in training and no new person would be left to test the improved model on.

Status when written: the friends page is not deployed. No friend has a code, a link or a recording.

## Codes

- Codes p4 to p15 are made. About 6 or 7 friends will be invited.
- **p15 is the project owner's own test code** (amended 2026-12-10, before any friend recorded). It never goes to a friend. Its takes are site tests by the owner, who is already p1: they are never used to train, tune or score any model, and may be deleted at any time.
- Codes go out in alphabetical order of the friends' first names: the first name alphabetically gets p4, the next p5, and so on. This is fixed now so that nobody can steer a particular person onto a held-out code.

## Held out

- **p4 and p9** are held out of training. They were drawn at random from p4 to p9 (the codes certain to be used if at least 6 friends are invited) with Python's `secrets` module, on 2026-12-10.
- Held-out friends still record. Their takes are test data: read with `scripts/new_person.py` like p2, never used to train or tune any model, and never used to choose between models other than through a rule written down before they are opened.
- If a held-out friend does not take part or stops early, nobody replaces them. Their code is not moved to another person after the fact.

## Everyone else

Every other code (p5 to p8, p10 to p14) may train the model once its takes pass the usual review (`scripts/review_takes.py`, `scripts/check_own_recordings.py`).

## Before anything is trained on friends' data

The current shipped model is scored on all friends' takes first, held-out or not, with the same measures as `docs/preregistration-p2.md`. After that, only the codes listed under "Everyone else" go into training.

## Amendment: how p4 is scored (written before p4's takes were downloaded, 2026-12-10)

Status when written: p4 has recorded the 24 still letters, one take each. None of these takes has been downloaded, opened or scored.

- **Script and models.** p4 is scored with `scripts/new_person.py` on two letter models: the before-ASL-HG model, which is the preregistered one (sha1 `BEFORE_SHA` in `scripts/run_preregistered.sh`, extracted from commit 2c4d9b0 the same way that script does it), and the shipped ASL-HG model (`site/public/models/letters.onnx`, sha1 `ASL_HG_SHA` in the same script).
- **No decision rests on p4.** p4's result is reported as evidence only. The keep-or-replace decision for the ASL-HG model stays with the rule in `docs/preregistration-p2.md`, which is for p2 alone.
- **No trimming.** No frames are trimmed by hand and no takes are dropped. A held-out folder has no exclusions file, because trimming means looking at the data.
- **Headline.** p4 has one take per letter, so the per-letter numbers are noisy. The overall accuracy, per frame and smoothed, is the headline.

## Amendment: p6 is held out (2026-12-10, written before p6's takes were downloaded or opened)

Status when written: p6 has recorded the 24 still letters, one take each. None of these takes has been downloaded, opened or scored, and no p6 file is on disk.

- **p6 is the same person as p2** of `docs/preregistration-p2.md`. This comes from the project owner (2026-12-10), not from any data.
- **p6 is therefore held out like p4 and p9**: test data only, never used to train or tune any model, and never used to choose between models other than through a rule written down before the takes are opened. This was not a random draw: it follows from who p6 is. It replaces p6's place under "Everyone else".
- **Eight codes may train:** p5, p7, p8 and p10 to p14, once their takes pass the usual review.
- **p6's test is the p2 test.** The 24 takes are read once under the measures and the keep rule of `docs/preregistration-p2.md`. Any later takes by the same person are also held out, and are not part of that test.
