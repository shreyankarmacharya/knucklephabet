# Forced alignment of the GRU on our own words (2026-12-09)

Forced alignment: `scripts/align.py` fits the target word onto the GRU's per-frame outputs; this is a look at what it gives on p1's own recordings, to prepare the margin step. Numbers only; recordings and checkpoint stay out of git.

## Setup

- **Model:** the GRU from `results/word-gru-webcam.md` (epoch 54, validation CER 0.2026).
- **Clips:** p1's 30 own words. The table shows 13 picked for dropped first letters and doubles.
- **Check:** `align.py` and `torchaudio.functional.forced_align` give the same path and score on all 30 words.

## Per-letter numbers

"p" is the model's probability for the target letter, averaged over the letter's aligned frames. "Best other" is the most likely other letter a to z on those frames (blank excluded, as in the tutor margin).

| Word (greedy) | Letter | Frames | p | Blank | Best other |
|---|---|---|---|---|---|
| sea (eaa) | **s** | 3 | 0.079 | 0.378 | e 0.178 |
| seat (eat) | **s** | 3 | 0.041 | 0.506 | e 0.085 |
| stem (tem) | **s** | 4 | 0.039 | 0.769 | e 0.043 |
| sun (un) | **s** | 3 | 0.080 | 0.287 | e 0.126 |
| summer (umek) | **s** | 3 | 0.039 | 0.643 | e 0.105 |
| ten (en) | **t** | 4 | 0.144 | 0.467 | s 0.162 |
| team (tem) | t | 4-5 | 0.649 | 0.259 | i 0.007 |
| book (bok) | o, **o** | 35-38, 78 | 0.545, 0.428 | 0.252, 0.499 | a 0.044, c 0.013 |
| moon (mon) | o, **o** | 84, 115 | 0.849, 0.454 | 0.045, 0.521 | d 0.004, d 0.005 |
| happy (hapy) | p, **p** | 81, 143 | 0.914, 0.245 | 0.022, 0.740 | z 0.033, h 0.004 |
| summer (umek) | m, **m** | 82, 117 | 0.980, 0.187 | 0.017, 0.441 | w 0.002, a 0.117 |
| tree (tree) | e, e | 75-76, 108 | 0.956, 0.648 | 0.042, 0.183 | m 0.001, m 0.045 |
| summer (umek) | r | 192 | 0.009 | 0.021 | k 0.961 |

Bold marks a letter that greedy decoding dropped.

## What it shows

- **Spans are one or two frames.** The model is "peaky": it fires each letter on 1 to 2 frames and says blank everywhere else, even though each letter was held for about a second (letters are 35 to 45 frames apart). So the "mean over aligned frames" and "single best frame" margins will be almost the same number for this model.
- **Dropped first letters land in a sensible place with very low confidence.** In every dropped case the alignment puts the first letter at frame 3 or 4, inside the held handshape, where the model has a small bump (p 0.04 to 0.14). In 6 of 6 cases another letter beats it there (e in the five S words, s in ten), so a margin against the best other letter would be negative: the tutor would say "Your S looked like an E" for a correctly signed S. These are false alarms waiting to happen.
- **Second letters of doubles also land sensibly, with the blank as the main rival.** They sit between the first double and the next letter, at the usual spacing. The target letter is still far above every other letter in book, moon and happy (p 0.25 to 0.45 against 0.013 or less), so their margins would stay positive because blank is excluded. Summer's second m is close (0.187 against a 0.117).
- **Some low scores are real disagreements.** Summer's r comes out as k (0.009 against 0.961), and ten's t is slightly below s. These are the cases the hint is meant for, but we cannot tell from this data whether the signing or the model was off.

## What this means for the margin step

- The threshold step needs to know about the first-letter weakness: either the threshold absorbs it (more missed mistakes elsewhere) or the first letter is handled specially. Worth measuring on validation and comparing with the transformer, which may not have the same weakness.
