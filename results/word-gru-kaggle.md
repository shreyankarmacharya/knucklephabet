# Word model GRU baseline: first Kaggle GPU run (2026-12-09)

Numbers only, no data (competition rule 7.B). The test split was not used.

## Result

**Best validation CER 0.2026** (epoch 54 of 60, update 80,514). Final epoch: 0.2031.

CER is the character error rate of greedy CTC decoding on the validation split: 15 signers held out from training (`docs/data.md`). It is measured on the 5,451 of 6,591 validation clips that pass the clip filter (at least 2 frames with a hand per character); the 1,140 dropped clips (17.3%) are not scored.

## Setup

- **Model:** bidirectional GRU, 2 layers, 128 units, 510,523 parameters, dropout 0.1 (`scripts/models.py`). Features: `docs/features-spec.md` v1.3.
- **Training data:** train plus supplemental, 95,408 clips kept (train 54,104 of 67,208, supplemental 41,304 of 52,957; the rest have fewer than 2 frames with a hand per character). Augmentation on.
- **Optimisation:** CTC loss (blank 0, `zero_infinity`), AdamW, peak learning rate 1e-3, weight decay 0.05, gradient clipping 1.0, batch 64. Learning rate warms up linearly over the first 5% of updates (4,473), then follows a cosine down to 10% of the peak (1e-4).
- **Length:** 60 epochs of 1,491 updates, **89,460 updates** in all.
- **Hardware:** Kaggle, one NVIDIA T4 (the P100 is retired; the CLI says it is replaced). Private script kernel `shreyankarmacharya/fingerspelling-train-words`, version 2, built by `scripts/build_training_kernel.py`. CTC loss on CUDA matched CPU on the first batch (loss 30.413315 vs 30.413317, largest gradient difference 8.3e-08).
- **Command** (inside the kernel): `train_words.py --train train supplemental --val val --batch-size 64 --augment --workers 4 --epochs 60`, seed 0.

## Speed and cost

| | Value |
|---|---|
| Loading and filtering the data | 91 s |
| Training speed | median 7.7 updates per second (logged every 100 updates) |
| Time per epoch, including validation | about 3.3 min |
| Training wall time | 195.8 min |
| Peak GPU memory | 735 MB |
| GPU quota used | 3.31 h for this run, 0.06 h for the timing run |

The timing run (kernel version 1, 1,000 updates, same data and settings but a 20-epoch schedule) measured 8.1 to 9.0 updates per second, 708 MB, and loss falling from 29.5 to 3.04.

## The blank plateau

The model output blank on every frame (training batch CER 1.0) until update 1,900. Training batch CER, logged every 100 updates:

| Update | Training loss (mean of last 100) | Batch CER | Learning rate |
|---|---|---|---|
| 100 | 33.85 | 0.993 | 2.2e-5 |
| 500 | 3.589 | 1 | 1.1e-4 |
| 1,000 | 3.299 | 1 | 2.2e-4 |
| 1,500 | 3.117 | 1 | 3.4e-4 |
| 1,900 | 2.719 | 0.999 | 4.2e-4 |
| 2,100 | 2.393 | 0.983 | 4.7e-4 |
| 2,300 | 2.086 | 0.852 | 5.1e-4 |
| 2,500 | 1.86 | 0.612 | 5.6e-4 |

Batch CER stays below 0.99 from update 2,100, below 0.9 from update 2,300 and below 0.5 from update 3,000. So the plateau ended at update 2,100, during epoch 2, while the learning rate was still warming up.

In the timing run, with a shorter warmup (1,491 updates), batch CER first dropped below 1 at update 1,000, where the learning rate was 6.7e-4. So the two runs left the plateau at different update counts (1,000 and 2,100) but at similar learning rates (6.7e-4 and 4.7e-4). This suggests the plateau length here depends on the warmup, not only on the number of updates. That is a reading of two runs, not a tested claim.

## By epoch

Training loss is the mean over the epoch, with augmentation and dropout on. Validation loss and CER are computed without either. Learning rate is the value at the end of the epoch.

| Epoch | Updates | Train loss | Val loss | Val CER | Learning rate | Minutes |
|---|---|---|---|---|---|---|
| 1 | 1,491 | 6.496 | 3.173 | 1.0000 | 3.34e-4 | 3.3 |
| 2 | 2,982 | 2.198 | 1.502 | 0.4437 | 6.67e-4 | 6.6 |
| 3 | 4,473 | 1.321 | 1.222 | 0.3379 | 1.00e-3 | 9.8 |
| 4 | 5,964 | 1.137 | 1.103 | 0.3007 | 9.99e-4 | 13.1 |
| 5 | 7,455 | 1.051 | 1.051 | 0.2819 | 9.97e-4 | 16.2 |
| 6 | 8,946 | 1.001 | 1.003 | 0.2677 | 9.94e-4 | 19.4 |
| 7 | 10,437 | 0.967 | 0.988 | 0.2666 | 9.89e-4 | 22.7 |
| 8 | 11,928 | 0.941 | 0.959 | 0.2574 | 9.83e-4 | 26.0 |
| 9 | 13,419 | 0.920 | 0.955 | 0.2497 | 9.76e-4 | 29.3 |
| 10 | 14,910 | 0.901 | 0.940 | 0.2477 | 9.67e-4 | 32.6 |
| 11 | 16,401 | 0.885 | 0.928 | 0.2410 | 9.57e-4 | 35.9 |
| 12 | 17,892 | 0.873 | 0.910 | 0.2415 | 9.46e-4 | 39.1 |
| 13 | 19,383 | 0.864 | 0.913 | 0.2381 | 9.33e-4 | 42.4 |
| 14 | 20,874 | 0.857 | 0.908 | 0.2478 | 9.20e-4 | 45.7 |
| 15 | 22,365 | 0.845 | 0.890 | 0.2311 | 9.05e-4 | 49.0 |
| 16 | 23,856 | 0.840 | 0.895 | 0.2411 | 8.89e-4 | 52.3 |
| 17 | 25,347 | 0.833 | 0.890 | 0.2354 | 8.73e-4 | 55.6 |
| 18 | 26,838 | 0.826 | 0.881 | 0.2337 | 8.55e-4 | 58.8 |
| 19 | 28,329 | 0.819 | 0.880 | 0.2315 | 8.36e-4 | 62.0 |
| 20 | 29,820 | 0.814 | 0.870 | 0.2378 | 8.17e-4 | 65.3 |
| 21 | 31,311 | 0.807 | 0.868 | 0.2331 | 7.96e-4 | 68.5 |
| 22 | 32,802 | 0.803 | 0.864 | 0.2263 | 7.75e-4 | 71.8 |
| 23 | 34,293 | 0.795 | 0.873 | 0.2262 | 7.53e-4 | 75.1 |
| 24 | 35,784 | 0.792 | 0.867 | 0.2338 | 7.31e-4 | 78.4 |
| 25 | 37,275 | 0.787 | 0.861 | 0.2321 | 7.08e-4 | 81.7 |
| 26 | 38,766 | 0.781 | 0.855 | 0.2260 | 6.84e-4 | 84.8 |
| 27 | 40,257 | 0.778 | 0.853 | 0.2192 | 6.60e-4 | 88.1 |
| 28 | 41,748 | 0.774 | 0.836 | 0.2194 | 6.36e-4 | 91.4 |
| 29 | 43,239 | 0.769 | 0.840 | 0.2246 | 6.12e-4 | 94.6 |
| 30 | 44,730 | 0.762 | 0.824 | 0.2170 | 5.87e-4 | 97.8 |
| 31 | 46,221 | 0.759 | 0.837 | 0.2197 | 5.62e-4 | 101.0 |
| 32 | 47,712 | 0.756 | 0.833 | 0.2175 | 5.38e-4 | 104.3 |
| 33 | 49,203 | 0.752 | 0.821 | 0.2128 | 5.13e-4 | 107.4 |
| 34 | 50,694 | 0.748 | 0.823 | 0.2149 | 4.88e-4 | 110.7 |
| 35 | 52,185 | 0.743 | 0.825 | 0.2129 | 4.64e-4 | 114.0 |
| 36 | 53,676 | 0.740 | 0.806 | 0.2140 | 4.40e-4 | 117.3 |
| 37 | 55,167 | 0.737 | 0.814 | 0.2179 | 4.16e-4 | 120.6 |
| 38 | 56,658 | 0.733 | 0.811 | 0.2135 | 3.92e-4 | 123.8 |
| 39 | 58,149 | 0.729 | 0.809 | 0.2122 | 3.69e-4 | 127.1 |
| 40 | 59,640 | 0.725 | 0.798 | 0.2107 | 3.47e-4 | 130.3 |
| 41 | 61,131 | 0.721 | 0.807 | 0.2145 | 3.25e-4 | 133.5 |
| 42 | 62,622 | 0.718 | 0.806 | 0.2089 | 3.04e-4 | 136.8 |
| 43 | 64,113 | 0.715 | 0.801 | 0.2125 | 2.83e-4 | 140.0 |
| 44 | 65,604 | 0.711 | 0.801 | 0.2080 | 2.64e-4 | 143.3 |
| 45 | 67,095 | 0.709 | 0.798 | 0.2082 | 2.45e-4 | 146.5 |
| 46 | 68,586 | 0.706 | 0.791 | 0.2048 | 2.27e-4 | 149.8 |
| 47 | 70,077 | 0.703 | 0.794 | 0.2055 | 2.11e-4 | 152.9 |
| 48 | 71,568 | 0.700 | 0.790 | 0.2044 | 1.95e-4 | 156.2 |
| 49 | 73,059 | 0.697 | 0.790 | 0.2054 | 1.80e-4 | 159.5 |
| 50 | 74,550 | 0.696 | 0.788 | 0.2041 | 1.67e-4 | 162.8 |
| 51 | 76,041 | 0.694 | 0.787 | 0.2066 | 1.54e-4 | 166.0 |
| 52 | 77,532 | 0.691 | 0.783 | 0.2047 | 1.43e-4 | 169.3 |
| 53 | 79,023 | 0.690 | 0.785 | 0.2065 | 1.33e-4 | 172.6 |
| 54 | 80,514 | 0.687 | 0.783 | **0.2026** | 1.24e-4 | 175.9 |
| 55 | 82,005 | 0.687 | 0.782 | 0.2038 | 1.17e-4 | 179.2 |
| 56 | 83,496 | 0.685 | 0.786 | 0.2045 | 1.11e-4 | 182.5 |
| 57 | 84,987 | 0.683 | 0.779 | 0.2031 | 1.06e-4 | 185.8 |
| 58 | 86,478 | 0.683 | 0.779 | 0.2040 | 1.03e-4 | 189.1 |
| 59 | 87,969 | 0.682 | 0.782 | 0.2035 | 1.01e-4 | 192.4 |
| 60 | 89,460 | 0.680 | 0.779 | 0.2031 | 1.00e-4 | 195.8 |

## Observations

- Most of the gain came early. Val CER was 0.248 at epoch 10 and 0.217 at epoch 30, then improved by only 0.014 over the last 30 epochs. From epoch 46 on it stayed between 0.2026 and 0.2066.
- No sign of overfitting. Validation loss fell almost every epoch to the end (0.779 at epoch 60), and validation loss was never more than 0.10 above training loss (which is measured with augmentation). The limit looks like model capacity rather than too much training, but this run alone cannot separate the two.
- Validation CER moves by up to about 0.01 between neighbouring epochs, so differences smaller than that between runs should not be read as real.

## Where things are

- Checkpoints (`best.pt` from epoch 54, `last.pt`) and the full log stay in the private kernel's output on Kaggle (version 2). Nothing was downloaded except the log and `history.json`, which are kept outside the repository.
