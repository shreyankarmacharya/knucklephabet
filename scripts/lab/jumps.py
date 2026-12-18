"""Finding where the tracked hand jumps in a take, so those frames can be checked or cut."""

import re

import numpy as np

from features import Recording

NAME = re.compile(r"(p\d{1,3})_letter_([a-z])_(\d{8}-\d{6})\.json")


def label_counts(recording: Recording) -> np.ndarray:
    """Per frame, how many returned hands carry the signing hand's label (-1: no hand at all)."""
    label = str(recording["signingHand"]).capitalize()
    return np.array(
        [sum(h["handedness"] == label for h in f["hands"]) if f["hands"] else -1 for f in recording["frames"]]
    )


def smaller_pick(recording: Recording) -> np.ndarray:
    """Per frame, whether spec 1.4's highest-score choice is smaller on screen than another hand
    with the signing hand's label. A small partial fit inside the real hand can score higher
    (p3's X), and then the chosen points are not the signing hand.
    """
    label = str(recording["signingHand"]).capitalize()
    out = []
    for f in recording["frames"]:
        matching = [h for h in f["hands"] if h["handedness"] == label]
        if len(matching) < 2:
            out.append(False)
            continue
        sizes = [hand_size(np.asarray(h["landmarks"], dtype=float).reshape(1, 21, 3))[0] for h in matching]
        chosen = max(range(len(matching)), key=lambda k: matching[k]["score"])
        out.append(sizes[chosen] < max(sizes))
    return np.array(out, dtype=bool)


def hand_size(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, 9, :2] - points[:, 0, :2], axis=1)


def jumps(points: np.ndarray, reach: int = 3) -> np.ndarray:
    """Mean distance of each frame's shape from the median of its neighbours, in hand lengths."""
    c = points - points[:, :1]
    shape = c / np.linalg.norm(c[:, 9], axis=1)[:, None, None]
    out = np.zeros(len(shape))
    for i in range(len(shape)):
        near = [j for j in range(max(0, i - reach), min(len(shape), i + reach + 1)) if j != i]
        if near:
            out[i] = np.linalg.norm(shape[i] - np.median(shape[near], axis=0), axis=-1).mean()
    return out


def grow(flags: np.ndarray, times: np.ndarray, pad_ms: float) -> np.ndarray:
    """Also flag frames within pad_ms of a flagged frame."""
    flagged = times[flags]
    if len(flagged) == 0:
        return flags
    nearest = np.abs(times[:, None] - flagged[None, :]).min(axis=1)
    return nearest <= pad_ms


# Thresholds, picked from the p1 takes reviewed on 2026-12-09 (results in the shared notes):
JUMP = 0.15  # above the 99th percentile (0.12) of the still takes

LEFT_PAD_MS = 100  # frames next to a mislabelled one were often garbled too

JUMP_PAD_MS = 50

FINGERS = [[0, *range(first, first + 4)] for first in (1, 5, 9, 13, 17)]
