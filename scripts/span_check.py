"""The practice page's main check: the letter model read inside each aligned letter span.

Forced alignment (align.py) says which frames of the word timeline belong to each letter of the
target word. Those frames go through section 5 of the features spec, the letter model reads each
one, and the mean probabilities over the span decide the letter. A letter is flagged when the
top letter of that mean is not the target. The early prototype site had a browser copy; the
fixtures in tests/fixtures/span_check/ still pin down the expected results.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from features import Clip, Hand, letter_features
from lab.training import LETTERS

Predict = Callable[[np.ndarray], np.ndarray]  # (frames, 63) shape numbers -> (frames, 24) probabilities


@dataclass
class SpanReading:
    read: str
    target_probability: float
    flagged: bool
    frames: int


def read_span(probabilities: np.ndarray, target: str) -> SpanReading | None:
    """One span's frame probabilities read as a whole, or None when no frame had a usable hand."""
    if len(probabilities) == 0:
        return None
    mean = probabilities.astype(np.float64).mean(axis=0)
    read = LETTERS[int(mean.argmax())]
    return SpanReading(read, float(mean[LETTERS.index(target)]), read != target, len(probabilities))


def check_spans(
    predict: Predict, timeline: np.ndarray, spans: Sequence[tuple[int, int]], word: str, aspect: float, hand: Hand
) -> list[SpanReading | None]:
    """A reading for each letter of the word. `timeline` is the frames the spans index (letters_in_words.word_timeline)."""
    out: list[SpanReading | None] = []
    for (start, end), letter in zip(spans, word):
        shapes = letter_features(Clip(timeline[start:end], None, aspect, hand))
        out.append(read_span(predict(shapes), letter) if len(shapes) else None)
    return out
