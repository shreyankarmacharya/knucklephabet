"""Tutor scoring: which letter of the target was wrong? (the tutor margin).

Forced alignment (align.py) says which frames belong to each target letter. On those frames:

    margin = log-probability of the target letter - log-probability of the best rival letter

A low margin means the hand looked more like the rival, and the hint names the rival. Rivals are
the letters a to z only (never blank, digits or symbols), so the hint is always a letter. Two
versions, as set out in docs/features-spec.md:

    mean: the rival with the highest average over the letter's frames, then the difference of averages
    best: the margin on each frame against that frame's best rival, keeping the largest

The greedy baseline decodes the clip, lines the text up with the target by edit
distance, and flags the target letters that do not match.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from align import force_align
from decode import BLANK


@dataclass(frozen=True)
class Margin:
    value: float
    rival: int


@dataclass(frozen=True)
class LetterScore:
    target: int
    span: tuple[int, int]  # aligned frames [start, end)
    mean: Margin
    best: Margin
    # Measured only for the second letter of a double (like the second o in book), with blank also
    # allowed as the rival: a double held without a bounce looks like one letter, then blank.
    mean_with_blank: Margin | None
    best_with_blank: Margin | None


def span_margins(
    log_probs: np.ndarray, start: int, end: int, target: int, rivals: Sequence[int]
) -> tuple[Margin, Margin]:
    """The mean and best-frame margins of `target` over frames [start, end) against `rivals`."""
    rivals = [r for r in rivals if r != target]
    frames = log_probs[start:end]
    others = frames[:, rivals]

    averages = others.mean(axis=0)
    top = int(averages.argmax())
    mean = Margin(float(frames[:, target].mean() - averages[top]), rivals[top])

    per_frame = frames[:, target] - others.max(axis=1)
    t = int(per_frame.argmax())
    best = Margin(float(per_frame[t]), rivals[int(others[t].argmax())])
    return mean, best


def score_letters(
    log_probs: np.ndarray, target: Sequence[int], letters: Sequence[int], blank: int = BLANK
) -> list[LetterScore] | None:
    """Margins for every target letter, or None when the clip is too short to hold the target."""
    alignment = force_align(log_probs, target, blank)
    if alignment is None:
        return None
    scores = []
    for k, (letter, (start, end)) in enumerate(zip(target, alignment.spans)):
        mean, best = span_margins(log_probs, start, end, letter, letters)
        mean_blank = best_blank = None
        if k > 0 and target[k - 1] == letter:
            mean_blank, best_blank = span_margins(log_probs, start, end, letter, [*letters, blank])
        scores.append(LetterScore(letter, (start, end), mean, best, mean_blank, best_blank))
    return scores


def flag_letters(scores: Sequence[LetterScore], threshold: float) -> list[bool]:
    """Which letters the tutor points out: mean margin below the threshold."""
    return [score.mean.value < threshold for score in scores]


def edit_flags(decoded: Sequence[int], target: Sequence[int]) -> list[bool]:
    """Greedy baseline: which target letters the decoded text gets wrong.

    A target letter is flagged when the cheapest edit alignment substitutes or drops it. An extra
    decoded letter flags the target letter after it (the last one if it comes at the end).
    Among equally cheap alignments, matches and substitutions are preferred, then drops.
    """
    n, m = len(target), len(decoded)
    cost = np.zeros((n + 1, m + 1), dtype=np.int64)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(
                cost[i - 1, j - 1] + (target[i - 1] != decoded[j - 1]),
                cost[i - 1, j] + 1,
                cost[i, j - 1] + 1,
            )

    flags = [False] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i, j] == cost[i - 1, j - 1] + (target[i - 1] != decoded[j - 1]):
            flags[i - 1] |= target[i - 1] != decoded[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            flags[i - 1] = True
            i -= 1
        else:
            if n > 0:
                flags[min(i, n - 1)] = True
            j -= 1
    return flags


def threshold_for_rate(correct_margins: Sequence[float], max_rate: float) -> float:
    """The highest threshold that flags (margin < threshold) at most `max_rate` of correct letters."""
    if not correct_margins:
        raise ValueError("no margins to choose a threshold from")
    ordered = np.sort(np.asarray(correct_margins, dtype=np.float64))
    allowed = int(np.floor(max_rate * len(ordered) + 1e-9))
    return float("inf") if allowed >= len(ordered) else float(ordered[allowed])


def swapped(target: Sequence[int], position: int, letter: int) -> list[int]:
    if target[position] == letter:
        raise ValueError("a swap must change the letter")
    return [*target[:position], letter, *target[position + 1 :]]


def removed(target: Sequence[int], position: int) -> tuple[list[int], list[int]]:
    """The target without one letter, and the positions next to the gap in the shorter target.

    The signer made a letter the shorter target lacks. No letter of the shorter target is wrong as
    such, so a flag on a neighbour of the gap counts as catching it.
    """
    shorter = [*target[:position], *target[position + 1 :]]
    neighbours = [p for p in (position - 1, position) if 0 <= p < len(shorter)]
    return shorter, neighbours
