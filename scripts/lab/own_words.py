"""Words recorded by our own signers, and the rule that flags letters in them."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from decode import greedy_collapse
from features import (
    encode_label,
    load_recording,
    word_features,
)
from margins import LetterScore, edit_flags, score_letters


@dataclass(frozen=True)
class Rule:
    """Flag a letter when its margin is below the threshold for its position."""

    first: float
    rest: float

    def flags(self, position: int, margin: float) -> bool:
        return margin < (self.first if position == 0 else self.rest)


@dataclass
class OwnWord:
    file: str
    word: str
    labelled: int | None  # 0-based position of the labelled mistake, None for correct takes
    error: str
    scores: list[LetterScore] | None
    greedy: list[bool]
    decoded: str


def own_words(
    paths: Sequence[tuple[Path, int | None, str]], predict: Callable[[np.ndarray], np.ndarray],
    character_map: dict[str, int], letters: Sequence[int], decode: dict[int, str],
) -> list[OwnWord]:
    out = []
    for path, labelled, error in paths:
        word: str = json.loads(path.read_text())["label"]
        features = word_features(load_recording(path))
        if features is None:
            out.append(OwnWord(path.name, word, labelled, error, None, [], ""))
            continue
        log_probs = predict(features)
        target = encode_label(word, character_map)
        decoded = greedy_collapse(log_probs.argmax(-1).tolist())
        out.append(OwnWord(
            path.name, word, labelled, error, score_letters(log_probs, target, letters),
            edit_flags(decoded, target), "".join(decode[i] for i in decoded),
        ))
    return out


def flagged_positions(w: OwnWord, version: str, rule: Rule, double_threshold: float | None) -> list[int]:
    assert w.scores is not None
    found = []
    for p, s in enumerate(w.scores):
        margin = s.mean.value if version == "mean" else s.best.value
        hit = rule.flags(p, margin)
        if double_threshold is not None:
            blank = s.mean_with_blank if version == "mean" else s.best_with_blank
            hit = hit or (blank is not None and blank.value < double_threshold)
        if hit:
            found.append(p)
    return found


def positions_text(word: str, positions: Sequence[int]) -> str:
    return ", ".join(f"{p + 1} ({word[p]})" for p in positions) or "none"
