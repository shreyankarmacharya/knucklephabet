"""Uses a tiny made-up extract: no competition data is committed or read."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import Example, LengthBucketSampler, WordDataset, collate
from features import FEATURES, Clip, word_features

CHARACTER_MAP = {" ": 0, "a": 1, "b": 2, "c": 3}


def example(frames: int, label: list[int], value: float = 1.0) -> Example:
    return Example(np.full((frames, FEATURES), value, dtype=np.float32), label)


def test_collate_pads_with_zeros_and_masks_the_padding() -> None:
    batch = collate([example(3, [1, 2]), example(5, [3])])
    assert batch.features.shape == (2, 5, FEATURES)
    assert (batch.features[0, :3] == 1).all()
    assert (batch.features[0, 3:] == 0).all()
    assert (batch.features[1] == 1).all()
    assert batch.padding_mask.tolist() == [
        [False, False, False, True, True],
        [False, False, False, False, False],
    ]


def test_collate_lengths_and_padded_labels() -> None:
    batch = collate([example(3, [1, 2]), example(5, [3])])
    assert batch.input_lengths.tolist() == [3, 5]
    assert batch.label_lengths.tolist() == [2, 1]
    assert batch.labels.tolist() == [[1, 2], [3, 0]]
    assert batch.input_lengths.dtype == batch.label_lengths.dtype == torch.long


def test_sampler_yields_every_clip_once_per_epoch() -> None:
    lengths = list(np.random.default_rng(0).integers(10, 300, size=1000))
    sampler = LengthBucketSampler(lengths, batch_size=64, pool_batches=4)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 16
    assert sorted(i for b in batches for i in b) == list(range(1000))
    assert all(len(b) <= 64 for b in batches)


def test_sampler_groups_similar_lengths() -> None:
    lengths = list(np.random.default_rng(0).integers(10, 300, size=1000))
    sampler = LengthBucketSampler(lengths, batch_size=64, pool_batches=16)
    spread = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in sampler])
    assert spread < 50  # A random batch of 64 would span about 280 frames.


def test_sampler_changes_order_by_epoch_and_repeats_with_the_seed() -> None:
    lengths = list(range(500))
    a = LengthBucketSampler(lengths, batch_size=8, seed=1)
    b = LengthBucketSampler(lengths, batch_size=8, seed=1)
    first = list(a)
    assert first == list(b)
    a.set_epoch(1)
    assert list(a) != first


def test_sampler_without_shuffle_is_sorted() -> None:
    lengths = [5, 1, 4, 2, 3]
    assert list(LengthBucketSampler(lengths, batch_size=2, shuffle=False)) == [[1, 3], [4, 2], [0]]


def write_extract(folder: Path) -> None:
    rng = np.random.default_rng(3)
    hand = rng.uniform(0.3, 0.7, size=(21, 3)).astype(np.float16)
    good = np.tile(hand, (12, 1, 1))
    missing = np.full((4, 21, 3), np.nan, dtype=np.float16)
    clips = [good, missing, good[:3], good[:10]]
    phrases = ["ab c", "a", "abc", "cab"]
    np.save(folder / "tiny.npy", np.concatenate(clips))
    starts = np.cumsum([0] + [len(c) for c in clips[:-1]])
    pd.DataFrame(
        {
            "start": starts,
            "length": [len(c) for c in clips],
            "phrase": phrases,
            "hand": ["right", "left", "right", "left"],
        }
    ).to_parquet(folder / "tiny_index.parquet")


def test_dataset_filters_and_reports_dropped_clips(tmp_path: Path) -> None:
    write_extract(tmp_path)
    data = WordDataset(tmp_path, "tiny", CHARACTER_MAP)
    assert len(data) == 2
    assert (data.report.clips, data.report.invalid, data.report.too_short) == (4, 1, 1)
    assert data.labels == [[1, 2, 3], [3, 1, 2]]
    assert data.feature_lengths == [12, 10]
    assert data[1].features.shape == (10, FEATURES)


def test_dataset_limit_counts_kept_clips(tmp_path: Path) -> None:
    write_extract(tmp_path)
    assert len(WordDataset(tmp_path, "tiny", CHARACTER_MAP, limit=1)) == 1


def test_dataset_augmentation_differs_by_epoch_and_repeats(tmp_path: Path) -> None:
    write_extract(tmp_path)

    def shift(clip: Clip, rng: np.random.Generator) -> np.ndarray | None:
        return word_features(clip, lambda p: p + rng.normal(size=p.shape).astype(np.float32))

    data = WordDataset(tmp_path, "tiny", CHARACTER_MAP, augment=shift, seed=5)
    first = data[0].features
    assert np.array_equal(first, data[0].features)
    data.set_epoch(1)
    assert not np.array_equal(first, data[0].features)
