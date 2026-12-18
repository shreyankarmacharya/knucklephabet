from pathlib import Path

import numpy as np

from lab.training import LETTERS
from privacy_hand_shape import Frame, choose, display_points, take_frames
from test_train_letters import write_take


def frame(letter: str, probability: float, score: float = 0.9, index: int = 0) -> Frame:
    return Frame(letter, "take.json", index, 0.0, probability, score, np.zeros((21, 3)), 1.0)


def test_choose_takes_the_surest_frame() -> None:
    assert choose([frame("b", 0.90), frame("y", 0.99, index=1), frame("v", 0.95)]).index == 1


def test_choose_prefers_l_or_w_within_a_point_of_the_best() -> None:
    assert choose([frame("b", 0.995, index=1), frame("l", 0.990, index=2)]).letter == "l"
    assert choose([frame("b", 0.995, index=1), frame("l", 0.980, index=2)]).letter == "b"


def test_choose_breaks_a_tie_with_the_trackers_confidence() -> None:
    assert choose([frame("l", 1.0, 0.8, index=1), frame("l", 1.0, 0.95, index=2)]).index == 2


def test_take_frames_skips_the_settling_start_and_excluded_spans(tmp_path: Path) -> None:
    write_take(tmp_path, "p1_letter_l_20261209-120000.json")
    seen: list[int] = []

    def predict(x: np.ndarray) -> np.ndarray:
        seen.append(len(x))
        return np.full((len(x), len(LETTERS)), 0.5)

    plain = take_frames(tmp_path / "p1_letter_l_20261209-120000.json", [], predict)
    cut = take_frames(tmp_path / "p1_letter_l_20261209-120000.json", [(2000.0, 2999.0)], predict)
    assert min(f.time_ms for f in plain) >= 1500
    assert not any(2000 <= f.time_ms <= 2999 for f in cut)
    assert len(cut) < len(plain)


def test_display_points_mirror_like_the_preview_and_fit_the_box() -> None:
    points = np.zeros((21, 3))
    points[:, 0] = np.linspace(0.2, 0.6, 21)
    points[:, 1] = np.linspace(0.1, 0.9, 21)
    shown = np.array(display_points(points, 16 / 9))
    assert shown[0, 0] > shown[-1, 0]  # left in the camera image is right in the mirror
    assert shown[0, 1] < shown[-1, 1]  # y still points down
    assert shown.min() >= 0 and shown.max() <= 1
