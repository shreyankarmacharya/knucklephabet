"""Forced alignment: fit a known target word onto the word model's frames.

The model gives log-probabilities per frame. CTC lets the path through the frames repeat a letter or
put blanks between letters, and "collapsing" the path (merge repeats, drop blanks) gives the text.
Forced alignment finds the single most likely path that collapses to exactly the target, using the
Viterbi algorithm over the target with a blank before, between and after its letters:

    blank, l1, blank, l2, ..., blank

Kept in plain loops so it ports line by line to TypeScript.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from decode import BLANK


@dataclass(frozen=True)
class Alignment:
    path: list[int]  # the class chosen at each frame (a target letter or blank)
    spans: list[tuple[int, int]]  # for each target letter, its frames as [start, end)
    score: float  # total log-probability of the path


def frames_needed(target: Sequence[int]) -> int:
    """Shortest clip that can hold the target: one frame per letter, plus a blank between each double."""
    doubles = sum(1 for a, b in zip(target, target[1:]) if a == b)
    return len(target) + doubles


def force_align(log_probs: np.ndarray, target: Sequence[int], blank: int = BLANK) -> Alignment | None:
    """Most likely path through log_probs (frames x classes) that collapses to target, or None if the clip is too short."""
    frames = log_probs.shape[0]
    if frames < frames_needed(target) or frames == 0:
        return None

    states = [blank]
    for letter in target:
        states += [letter, blank]

    # best[t][s]: score of the best path that is in state s at frame t.
    # step[t][s]: how many states back that path came from (0 stay, 1 next, 2 skip a blank).
    best = np.full((frames, len(states)), -np.inf)
    step = np.zeros((frames, len(states)), dtype=np.int64)
    best[0, 0] = log_probs[0, states[0]]
    if len(states) > 1:
        best[0, 1] = log_probs[0, states[1]]

    for t in range(1, frames):
        for s in range(len(states)):
            score, came = best[t - 1, s], 0
            if s >= 1 and best[t - 1, s - 1] > score:
                score, came = best[t - 1, s - 1], 1
            # A blank can be skipped between two different letters, never between the same letter twice.
            if s >= 2 and states[s] != blank and states[s] != states[s - 2] and best[t - 1, s - 2] > score:
                score, came = best[t - 1, s - 2], 2
            best[t, s] = score + log_probs[t, states[s]]
            step[t, s] = came

    # The path must end on the last letter or the blank after it.
    s = len(states) - 1
    if len(states) > 1 and best[-1, s - 1] > best[-1, s]:
        s -= 1
    score = float(best[-1, s])

    visited = [0] * frames
    for t in range(frames - 1, -1, -1):
        visited[t] = s
        s -= int(step[t, s])

    spans: list[tuple[int, int]] = []
    for k in range(len(target)):
        frames_of_k = [t for t in range(frames) if visited[t] == 2 * k + 1]
        spans.append((frames_of_k[0], frames_of_k[-1] + 1))
    return Alignment(path=[states[s] for s in visited], spans=spans, score=score)
