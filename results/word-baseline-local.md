# Word model baseline: local checks (2026-12-09)

Numbers only, no data (competition rule 7.B). Run on an M1 Mac with 8 GB RAM, PyTorch 2.15 on MPS. Model: bidirectional GRU, 2 layers, 128 units, 510,523 parameters (`scripts/models.py`). Training: `scripts/train_words.py`, CTC loss (blank 0, `zero_infinity`), AdamW (weight decay 0.05), gradient clipping 1.0, no augmentation, no dropout. Features: `docs/features-spec.md` v1.3.

## Checks before training

- **CTC loss on MPS matches CPU** on the same batch: losses identical to 6 decimals (48.570904 and 37.480606 in two runs), largest gradient difference 7.3e-07. The loss is computed on MPS. The script repeats this check at the start of every run and falls back to CPU if they differ.
- **Clip filter:** among the first 114 clips of the local subset, 14 (12.3%) have fewer than 2 present frames per character and are dropped; none are invalid.
- **Lengths:** in the 100 kept clips, every clip has at least as many frames as its label needs (characters plus repeated letters); the median is 9.5 frames per needed symbol. No label uses index 0.
- **Speed:** about 50 clips per second when training on MPS. Packing the padded batch (so the backward direction starts at each clip's real end) makes the GRU 2 to 5 times slower than running it on the padding.

## Overfit checkpoint: 100 training clips

| Run | Batch | Updates | Learning rate | Final loss | Final CER | Time |
|---|---|---|---|---|---|---|
| 1 | 64 | 800 (400 epochs) | warmup 5%, cosine to 0, peak 1e-3 | 2.00 | 0.951 | 27.6 min |
| Tiny check, 4 clips | 4 | 500 | constant 1e-3 | 0.006 | 0.000 | 4.1 min |
| Scout | 8 | 3,000 | constant 1e-3 | 0.08 | 0.016 | 24.9 min |
| 2 (official) | 8 | 3,250 (250 epochs) | warmup 5%, cosine to 0, peak 1e-3 | 0.177 | 0.081 | 32.2 min |

Loss is CTC loss per label character (PyTorch's `mean` reduction). CER is greedy decoding on the same 100 clips.

Run 2 loss by epoch: 39.3 (1), 3.41 (25), 2.66 (50), 1.87 (75), 1.15 (100), 0.75 (125), 0.49 (150), 0.30 (175), 0.21 (200), 0.18 (225), 0.18 (250).

Run 1 failed because 100 clips at batch 64 give only 2 updates per epoch. The 4-clip check and the scout show the data, labels, padding and loss are wired correctly. Run 2 memorises most of the 100 clips (CER 0.081) but stops at loss 0.18: the cosine schedule took the learning rate to 0 while loss was still falling. The scout, identical except for a constant learning rate, reached 0.08 and CER 0.016.

## The blank plateau

CTC first learns to output blank on every frame (CER 1.0), and only later starts placing letters. How many updates it took to leave that plateau on the 100 clips:

| Batch | Schedule | CER stays below 0.99 from | Below 0.9 from |
|---|---|---|---|
| 64 | warmup, cosine over 800 updates | update 352 | never (0.951 at update 800) |
| 8 | warmup, cosine over 3,250 updates | update 546 | update 1,053 |
| 8 | constant (scout, CER logged every 300 updates) | between 600 and 900 | between 900 and 1,200 |

A 25 minute local run on the 5,000-clip subset at batch 64 would be about 1,000 updates, most of it inside this plateau, so it was skipped. The first validation signal will come from GPU training on Kaggle.
