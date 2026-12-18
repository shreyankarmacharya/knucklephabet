# The data

This project learns from recordings of Deaf signers spelling phrases in American Sign Language (ASL). No data is included in this repository.

Figures are from checks run on 2026-12-08. Measurements of hand tracking come from a few sample files, not the whole 189 GB.

## What it is

Google's 2023 Kaggle competition, [American Sign Language Fingerspelling Recognition](https://www.kaggle.com/competitions/asl-fingerspelling/overview) (`asl-fingerspelling`). It holds no video, only **landmarks**: tracked points on the body, 21 of them on each hand. They were produced by MediaPipe Holistic, a Google tracking tool. A **clip** is one recorded phrase.

**Why not FSboard?** FSboard is a larger release of the same recordings, but its hand landmarks are broken: each hand keeps only 23 of its 63 numbers, so the middle, ring and little fingers are missing.

## How much there is

| Set | Clips | Signers | What the phrases are |
|---|---|---|---|
| Training | 67,208 | 94 | Mostly street addresses, phone numbers and web addresses |
| Supplemental (optional) | 52,958 | 72 (49 also in training) | 508 different everyday sentences |
| Published test set | 23,177 | Not labelled | Addresses, phone numbers, web addresses, names |

Only 12% of training phrases use just letters and spaces. With so few different sentences, a model could memorise the supplemental set, so it will be used only if it helps.

## Who I train and test on

A model should be judged on people it has never seen.

- **Training:** the 94 training signers.
- **Validation** (used to make choices while building): 15 other signers, 6,591 clips.
- **Test** (used once, at the end): another 15 signers, 6,778 clips.

The published test set does not say who signed each clip. I recover that by matching its phrases to FSboard's records, which identifies 13,369 of the 23,177 clips. None of these 30 signers appears in the training or supplemental sets, and none of the test set's phrases appear there either. FSboard's validation and test sets share 877 phrases, but my matched clips share none: a phrase that more than one signer spelled is left unassigned. So the matched clips are not a random sample of the published test set.

The matching uses anonymous signer codes. It separates one person's clips from another's and does not identify anyone. The competition forbids using the landmarks to identify people.

The test set is public and many other models have been scored on it, so nothing will be tuned on it.

## Missing hands

In about 41% of training frames the tracker found no hand. The loss comes from this tracking run: on the same videos, FSboard's run found hands far more often.

Throwing away every clip with a gap longer than 3 frames would keep only 10% of the sample. Instead:

- empty frames at the start and end of a clip are trimmed;
- gaps of up to 3 frames are filled by drawing a straight line between the frames on each side;
- longer gaps are left as zeros, and the model is told that no hand was there;
- a clip is kept only if it has at least 2 frames with a hand for each character (75% of the training sample passes).

About 18% of training clips are signed with the left hand. These are mirrored so every clip looks right-handed.

## Picture shape

The tracker records positions as fractions of the picture's width and height, so a tall picture squashes one direction. The data does not store the picture size. I assume a portrait 9:16 frame and multiply the sideways and depth values by 0.5625. A check that bones keep the same length as the hand turns supports this.

## Characters

Phrases use 59 characters: space, the digits, lowercase a to z, and punctuation.

**Spaces are removed from the text the model learns to produce**, because most signers run a phrase together without signing them. Digits and punctuation stay.

## Licence and rules

- The data is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): any use is allowed with credit.
- [Competition rule 7.B](https://www.kaggle.com/competitions/asl-fingerspelling/rules) forbids passing the data on. **No data, samples, extracted arrays or plots of the data go in this repository.**
- The rules do not mention trained models. My reading is that publishing a model is allowed. This is a reading, not written permission from the organisers, and not legal advice.
- The published test set is marked CC0 (public domain). Until that is clarified, I treat it under the same rules as the rest.

**Credit.** Thank you to the Deaf signers who recorded this data. I change it: hand landmarks are extracted, normalised and filtered. Citation:

> Ashley Chow, Glenn Cameron, Manfred Georg, Mark Sherwood, Phil Culliton, Sam Sepah, Sohier Dane, and Thad Starner. Google - American Sign Language Fingerspelling Recognition. https://www.kaggle.com/competitions/asl-fingerspelling, 2023. Kaggle.

## A warning about the phrases

Some training phrases are web addresses of adult sites. Raw training phrases are never to be shown on the website or in any write-up.

## The hand-only extract

Built on 2026-12-09 by [extract_competition.py](../scripts/extract_competition.py), run as the private Kaggle script `shreyankarmacharya/fingerspelling-extract-hands` (version 2).

**What is kept.** For each clip, the hand found in more frames (a tie goes to the right), 21 points of x, y, z per frame, stored as `float16` (2 bytes per number). Values are raw: not mirrored, normalised, gap-filled or filtered. A missing hand is NaN. Where a clip skips frame numbers, an all-NaN frame is inserted for each, so one row is always one frame at 30 per second.

**Files.** For each split, `<split>.npy` holds all its clips end to end, shaped (frames, 21, 3), and `<split>_index.parquet` has one row per clip:

| Column | Meaning |
|---|---|
| `sequence_id`, `file_id` | The clip and the competition file it came from |
| `source` | `train`, `supplemental` or `rerun` (the published test set) |
| `split` | `train`, `supplemental`, `val` or `test` |
| `signer` | Training and supplemental: the competition's `participant_id`. Validation and test: FSboard's code |
| `phrase` | The text that was spelled |
| `start`, `length` | The clip is rows `start` to `start + length - 1` of the array |
| `hand` | `right` or `left` |
| `missing_frames` | Frames without that hand, including inserted ones |
| `frame_number_gaps` | Frames inserted for skipped numbers |

`train_subset` is 5,000 training clips picked at random (fixed seed) for experiments on a laptop.

**Counts.**

| Split | Clips | Signers | Frames | No hand found | Left-handed clips | Size |
|---|---|---|---|---|---|---|
| `train` | 67,208 | 94 | 10,762,689 | 41.3% | 17.8% | 1.36 GB |
| `supplemental` | 52,957 | 72 | 9,133,336 | 39.0% | 13.6% | 1.15 GB |
| `val` | 6,591 | 15 | 925,866 | 42.7% | 10.3% | 117 MB |
| `test` | 6,778 | 15 | 1,066,753 | 42.0% | 1.4% | 134 MB |
| `train_subset` | 5,000 | 92 | 807,961 | about 42% | 17.3% | 102 MB |

"No hand found" counts recorded frames only, not inserted ones. One supplemental clip has a label but no landmarks, so it is not in the extract. Test has very few left-handed clips, so it says little about how well left-handed signing works.

**Split checks.** The run stops if a signer or a phrase is on both sides of a split. The competition and FSboard name signers differently, so each training signer is first linked to an FSboard code through phrases only one person spelled (all 94 link one to one). Supplemental signers cannot all be linked, because they all spell the same 508 sentences; for them the check is that every phrase belongs to FSboard's training recordings.

**To run it again,** build the script into a folder outside the project, then push that folder:

```bash
uv run python scripts/build_kaggle_kernel.py ~/Datasets/asl-fingerspelling/kernel --username YOUR_KAGGLE_NAME
```

```bash
uvx --with six kaggle kernels push -p ~/Datasets/asl-fingerspelling/kernel
```

## Where the data lives

On Kaggle, and for small local experiments in `~/Datasets/` outside the project. Never in the repository.

- **Kaggle:** the full extract (11 files, about 2.9 GB) is the private dataset `shreyankarmacharya/fingerspelling-hands`. Training notebooks attach this. It is a fixed copy of the script's output, so running the script again does not change it.
- **Local:** `~/Datasets/asl-fingerspelling/extract/` holds `val`, `train_subset` and `summary.json` (the counts), about 220 MB. The test split is deliberately not downloaded.

## Why this data

The datasets were compared on 2026-12-08, before any training. Three findings decided it:

- **FSboard's release could not be used.** Its hand landmarks are broken, as described above. This was checked on 72 clips from 3 of its files, and others reported the same fault in the [Kaggle discussion](https://www.kaggle.com/datasets/googleai/fsboard/discussion/610126).
- **The competition data is the same recordings with working landmarks.** Its training signers match FSboard's signers one for one, and its phrases appear in FSboard's prompt lists, so it keeps FSboard's size and variety without the fault.
- **No other public dataset was a better fit.** More than twenty were looked at, for both spelled words and single letters. None was clearly better: most were small, had no signer IDs or had unclear licences. One, [ASL-HG](../results/asl-hg.md) (CC BY 4.0, photos of single letters from 10 people), was later added as extra training data for the letter model.

The full working notes behind these checks are in the repository's git history.
