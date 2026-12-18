"""Tests use made-up numbers only: no competition data may be committed."""

import numpy as np
import pandas as pd
import pytest

from plot_clip import hand_columns, signing_hand


def make_clip(right_frames: list[bool], left_frames: list[bool]) -> pd.DataFrame:
    data: dict[str, list[float]] = {}
    for hand, present in (("right", right_frames), ("left", left_frames)):
        for column in hand_columns(hand):
            value = 1.0 if column.startswith("x") else 2.0
            data[column] = [value if seen else np.nan for seen in present]
    return pd.DataFrame(data)


def test_picks_hand_detected_in_more_frames() -> None:
    clip = make_clip([True, False, False], [True, True, False])
    hand, points = signing_hand(clip)
    assert hand == "left"
    assert points.shape == (2, 21, 2)


def test_rescales_x_only() -> None:
    _, points = signing_hand(make_clip([True], [False]))
    assert points[0, 0, 0] == pytest.approx(0.5625)
    assert points[0, 0, 1] == pytest.approx(2.0)
