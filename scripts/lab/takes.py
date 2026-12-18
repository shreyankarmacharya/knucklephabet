"""Reading recorded takes with a letter model, and how often it read them right."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab.training import Take, smooth

Predict = Callable[[np.ndarray], np.ndarray]


def onnx_predictor(path: Path) -> Predict:
    import onnxruntime  # dev dependency

    session = onnxruntime.InferenceSession(str(path))
    return lambda x: np.asarray(session.run(None, {"shape": x.astype(np.float32)})[0])


@dataclass
class TakeReading:
    letter: int
    predicted: np.ndarray  # per frame
    smoothed: np.ndarray  # per frame, after the site's smoothing


def read_takes(predict: Predict, takes: Sequence[Take]) -> list[TakeReading]:
    out = []
    for t in takes:
        probs = predict(t.features)
        out.append(TakeReading(t.letter, probs.argmax(axis=1), smooth(probs).argmax(axis=1)))
    return out


def accuracy(readings: Sequence[TakeReading], smoothed: bool = False) -> tuple[int, int]:
    right = sum(int(((r.smoothed if smoothed else r.predicted) == r.letter).sum()) for r in readings)
    return right, sum(len(r.predicted) for r in readings)


def letter_accuracy(readings: Sequence[TakeReading], smoothed: bool = False) -> dict[int, float]:
    right: Counter[int] = Counter()
    total: Counter[int] = Counter()
    for r in readings:
        chosen = r.smoothed if smoothed else r.predicted
        right[r.letter] += int((chosen == r.letter).sum())
        total[r.letter] += len(chosen)
    return {k: right[k] / total[k] for k in total}


def confusions(readings: Sequence[TakeReading]) -> Counter[tuple[int, int]]:
    out: Counter[tuple[int, int]] = Counter()
    for r in readings:
        out.update((r.letter, int(p)) for p in r.predicted if p != r.letter)
    return out
