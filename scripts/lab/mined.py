"""The competition letters mined out of whole words: where they are, which were chosen, and how signers are split into folds."""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

EXTRACT = Path("~/Datasets/asl-fingerspelling/extract").expanduser()

MINED = Path("~/Datasets/asl-fingerspelling/mined-letters").expanduser()

SPLITS = ("train_subset", "val")


@dataclass
class Mined:
    """Mined examples as parallel arrays, one row per frame."""

    features: np.ndarray  # (rows, 63) float32
    letter: np.ndarray  # int64, index into LETTERS
    signer: np.ndarray  # str, as given by the split's index
    split: np.ndarray  # str
    sequence_id: np.ndarray  # int64
    position: np.ndarray  # int64
    frame: np.ndarray  # int64
    offset: np.ndarray  # int64
    p: np.ndarray  # float32
    margin: np.ndarray  # float32
    first: np.ndarray  # bool
    peak_seen: np.ndarray  # bool
    drift: np.ndarray  # float32, distance from the surest frame's shape; NaN when that frame is unseen

    def __len__(self) -> int:
        return len(self.letter)

    def take(self, rows: np.ndarray) -> "Mined":
        return Mined(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def save(self, path: Path) -> None:
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @staticmethod
    def load(path: Path) -> "Mined":
        with np.load(path) as data:
            return Mined(**{f.name: data[f.name] for f in fields(Mined)})

    @staticmethod
    def concat(parts: Sequence["Mined"]) -> "Mined":
        return Mined(**{f.name: np.concatenate([getattr(m, f.name) for m in parts]) for f in fields(Mined)})


@dataclass(frozen=True)
class Cutoff:
    name: str
    min_p: float
    min_margin: float = -1.0
    max_offset: int = 1
    skip_first: bool = False
    need_peak_seen: bool = False


def select(mined: Mined, cutoff: Cutoff) -> np.ndarray:
    keep = (mined.p >= cutoff.min_p) & (mined.margin >= cutoff.min_margin) & (np.abs(mined.offset) <= cutoff.max_offset)
    if cutoff.skip_first:
        keep &= ~mined.first
    if cutoff.need_peak_seen:
        keep &= mined.peak_seen
    return keep


def signer_keys(mined: Mined) -> np.ndarray:
    """Signer IDs made unique across splits (the two splits number signers differently)."""
    return np.char.add(np.char.add(mined.split, ":"), mined.signer)


def signer_folds(keys: np.ndarray, folds: int) -> np.ndarray:
    """A fold number per row, with every signer's rows in one fold and folds of similar size."""
    names, counts = np.unique(keys, return_counts=True)
    sizes = np.zeros(folds, dtype=np.int64)
    fold_of: dict[str, int] = {}
    for i in np.argsort(-counts, kind="stable"):
        fold = int(np.argmin(sizes))
        fold_of[str(names[i])] = fold
        sizes[fold] += counts[i]
    return np.array([fold_of[str(k)] for k in keys], dtype=np.int64)


CUTOFFS = (
    Cutoff("any p", 0.0),
    Cutoff("p >= 0.5", 0.5),
    Cutoff("p >= 0.7", 0.7),
    Cutoff("p >= 0.9", 0.9),
    Cutoff("p >= 0.97", 0.97),
    Cutoff("p >= 0.9, surest frame only", 0.9, max_offset=0),
    Cutoff("p >= 0.9, +-2 frames", 0.9, max_offset=2),
    Cutoff("p >= 0.9, no first letters", 0.9, skip_first=True),
    Cutoff("p >= 0.9, surest frame seen", 0.9, need_peak_seen=True),
)

# From the agreement tables in results/mined-letters.md: agreement falls from about 78-90% at
# p >= 0.9 to 66% or less below it, 2 frames away falls to 74%, and rows whose surest frame was
# filled in agree less (81% against 89%). First letters agree more, so they stay.
CHOSEN = CUTOFFS[8]
