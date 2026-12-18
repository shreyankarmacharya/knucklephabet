"""Training batches for the word model, read from the hand-only extract (docs/data.md).

Features are computed per clip when it is read, so augmentation can differ every epoch.
"""

import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from features import FEATURES, Clip, Hand, competition_clip, encode_label, keep_clip, word_features

Augment = Callable[[Clip, np.random.Generator], np.ndarray | None]


@dataclass
class Example:
    features: np.ndarray
    label: list[int]


@dataclass
class Batch:
    """Clips padded to the longest one in the batch.

    features: (clips, frames, 129) float32, zero after each clip's end.
    padding_mask: (clips, frames) bool, True on padding (PyTorch's convention).
    input_lengths: (clips,) frames per clip.
    labels: (clips, longest label) character indices, 0 after each label's end.
    label_lengths: (clips,) characters per label.
    """

    features: torch.Tensor
    padding_mask: torch.Tensor
    input_lengths: torch.Tensor
    labels: torch.Tensor
    label_lengths: torch.Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            self.features.to(device),
            self.padding_mask.to(device),
            self.input_lengths.to(device),
            self.labels.to(device),
            self.label_lengths.to(device),
        )


@dataclass
class FilterReport:
    clips: int
    invalid: int
    too_short: int

    @property
    def kept(self) -> int:
        return self.clips - self.invalid - self.too_short

    def __str__(self) -> str:
        dropped = self.invalid + self.too_short
        return (
            f"kept {self.kept:,} of {self.clips:,} clips; dropped {dropped:,} "
            f"({dropped / self.clips:.1%}): {self.invalid:,} invalid, "
            f"{self.too_short:,} with fewer than 2 present frames per character"
        )


class WordDataset(Dataset[Example]):
    """One split of the extract: `<split>.npy` and `<split>_index.parquet` in `folder`.

    Clips that fail the spec's section 3 test (on unaugmented features) are left out.
    `limit` keeps only the first that many kept clips, in index order.
    """

    def __init__(
        self,
        folder: Path,
        split: str,
        character_map: dict[str, int],
        augment: Augment | None = None,
        seed: int = 0,
        limit: int | None = None,
    ) -> None:
        self.points = np.load(folder / f"{split}.npy", mmap_mode="r")
        index = pd.read_parquet(folder / f"{split}_index.parquet")
        self.augment = augment
        self.seed = seed
        self.epoch = 0

        self.starts: list[int] = []
        self.lengths: list[int] = []
        self.feature_lengths: list[int] = []
        self.hands: list[Hand] = []
        self.labels: list[list[int]] = []
        invalid = too_short = 0
        for start, length, hand, phrase in zip(
            index["start"], index["length"], index["hand"], index["phrase"]
        ):
            if limit is not None and len(self.labels) == limit:
                break
            if hand not in ("right", "left"):
                raise ValueError(f"unknown hand {hand!r}")
            features = word_features(competition_clip(self.points[start : start + length], hand))
            if not keep_clip(features, phrase):
                invalid += features is None
                too_short += features is not None
                continue
            assert features is not None
            self.starts.append(int(start))
            self.lengths.append(int(length))
            self.feature_lengths.append(len(features))
            self.hands.append(cast(Hand, hand))
            self.labels.append(encode_label(phrase, character_map))
        seen = len(self.labels) + invalid + too_short
        self.report = FilterReport(seen, invalid, too_short)

    def set_epoch(self, epoch: int) -> None:
        """Changes the augmentation drawn for every clip."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Example:
        start, length = self.starts[i], self.lengths[i]
        clip = competition_clip(self.points[start : start + length], self.hands[i])
        features = None
        if self.augment is not None:
            # Seeded by (seed, epoch, clip), so runs repeat and data loader workers agree.
            features = self.augment(clip, np.random.default_rng([self.seed, self.epoch, i]))
        if features is None:
            # Augmentation can leave no present frame; fall back to the clean clip.
            features = word_features(clip)
            assert features is not None
        return Example(features, self.labels[i])


class LengthBucketSampler(Sampler[list[int]]):
    """Batches of clips with similar lengths, so little of each batch is padding.

    Shuffles the clips, sorts each pool of `pool_batches` batches by length, cuts it
    into batches, then shuffles the batch order. A new order every epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        pool_batches: int = 50,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.pool = batch_size * pool_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self.lengths)))
        rng = random.Random(self.seed * 1_000_003 + self.epoch)
        if self.shuffle:
            rng.shuffle(order)
        else:
            order.sort(key=lambda i: self.lengths[i])
        batches: list[list[int]] = []
        for p in range(0, len(order), self.pool):
            pool = sorted(order[p : p + self.pool], key=lambda i: self.lengths[i])
            batches += [pool[b : b + self.batch_size] for b in range(0, len(pool), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


def collate(examples: Sequence[Example]) -> Batch:
    input_lengths = torch.tensor([len(e.features) for e in examples], dtype=torch.long)
    label_lengths = torch.tensor([len(e.label) for e in examples], dtype=torch.long)
    frames, characters = int(input_lengths.max()), int(label_lengths.max())
    features = torch.zeros(len(examples), frames, FEATURES)
    labels = torch.zeros(len(examples), characters, dtype=torch.long)
    for i, e in enumerate(examples):
        features[i, : len(e.features)] = torch.from_numpy(e.features)
        labels[i, : len(e.label)] = torch.tensor(e.label)
    padding_mask = torch.arange(frames)[None, :] >= input_lengths[:, None]
    return Batch(features, padding_mask, input_lengths, labels, label_lengths)
