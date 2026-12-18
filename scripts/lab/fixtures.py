"""Small helpers for writing test fixtures."""

from typing import Any

import numpy as np

from features import (
    POINTS,
)


def float32_list(values: np.ndarray) -> Any:
    return [[float(f"{v:.9g}") for v in row] for row in values.tolist()]


def hand_track(rng: np.random.Generator, frames: int) -> np.ndarray:
    """A made-up hand: a fixed shape with a little noise, its wrist drifting slowly."""
    shape = rng.normal(0, 0.04, (POINTS, 3))
    shape[0] = 0
    shape[9] = [0.01, -0.12, -0.02]
    wrist = np.array([0.5, 0.6, 0.0]) + np.cumsum(rng.normal(0, 0.005, (frames, 3)), axis=0)
    wrist[:, 2] = 0
    points = wrist[:, None, :] + shape + rng.normal(0, 0.003, (frames, POINTS, 3))
    return np.round(points, 6)
