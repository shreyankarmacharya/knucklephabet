"""Made-up numbers only: no recordings, mined rows or photos are read."""

from pathlib import Path

import numpy as np
import pytest

from failure_analysis import (
    binned,
    classify,
    deviations,
    facing,
    hand_axes,
    instance_value,
    letter_centres,
    own_paths,
    person_letter_accuracy,
    second_difference,
    sureness,
    top_confusions,
    wrap_degrees,
)
from features import POINTS
from lab.training import LETTERS


def test_top_confusions_counts_wrong_frames_and_shares() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 2, 0, 1, 2])
    conf = top_confusions(y, pred, top=5)
    assert [(c.signed, c.read, c.frames) for c in conf] == [(0, 1, 2), (0, 2, 1), (1, 0, 1)]
    assert conf[0].share == pytest.approx(0.5)
    assert conf[2].share == pytest.approx(0.5)
    assert len(top_confusions(y, pred, top=1)) == 1


def test_binned_counts_accuracy_and_letter_mix() -> None:
    values = np.array([1.0, 2.0, 5.0, 6.0, np.nan, 20.0])
    correct = np.array([True, False, True, True, False, False])
    letters = np.array([0, 0, 1, 1, 1, 0])
    bins = binned(values, [0, 3, 10, float("inf")], correct, letters)
    assert [b.label for b in bins] == ["0 to 3", "3 to 10", ">= 10"]
    assert [b.count for b in bins] == [2, 2, 1]
    assert bins[0].accuracy == pytest.approx(0.5)
    assert bins[1].accuracy == pytest.approx(1.0)
    # NaN row left out: letter 0 is right on 1 of 3 rows, letter 1 on 2 of 2.
    assert bins[0].expected == pytest.approx(1 / 3)
    assert bins[1].expected == pytest.approx(1.0)
    assert bins[2].expected == pytest.approx(1 / 3)


def test_binned_empty_bin_is_nan() -> None:
    bins = binned(np.array([1.0]), [0, 2, 4], np.array([True]), np.array([0]))
    assert bins[1].count == 0 and np.isnan(bins[1].accuracy)


def test_wrap_degrees() -> None:
    assert wrap_degrees(np.array([190.0, -190.0, 0.0, 180.0])).tolist() == [-170.0, 170.0, 0.0, -180.0]


def upright_hand() -> np.ndarray:
    """A flat right hand, fingers up the image (-y), palm toward the camera, wrist at the origin."""
    p = np.zeros((POINTS, 3))
    p[5] = [-0.4, -1.0, 0]
    p[9] = [0, -1.0, 0]
    p[13] = [0.3, -0.95, 0]
    p[17] = [0.5, -0.9, 0]
    return p


def turn_about_z(points: np.ndarray, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return points @ r.T


def test_facing_of_an_upright_palm_and_a_rolled_one() -> None:
    hands = np.stack([upright_hand(), turn_about_z(upright_hand(), 30)])
    face = facing(hand_axes(hands))
    assert face[0] == pytest.approx([0, 0, 0], abs=1e-6)
    assert abs(face[1, 0]) == pytest.approx(30, abs=1e-6)
    assert face[1, 1:] == pytest.approx([0, 0], abs=1e-6)


def test_deviations_from_the_letter_centre() -> None:
    hands = np.stack([upright_hand(), upright_hand(), turn_about_z(upright_hand(), 40)])
    letters = np.array([0, 0, 0])
    rot = hand_axes(hands[:2])
    centres = letter_centres(rot, facing(rot), letters[:2])
    rot_all = hand_axes(hands)
    dev = deviations(rot_all, facing(rot_all), letters, centres)
    assert dev[:2] == pytest.approx(np.zeros((2, 4)), abs=1e-5)
    assert dev[2, 0] == pytest.approx(40, abs=1e-4)
    assert abs(dev[2, 1]) == pytest.approx(40, abs=1e-4)


def test_second_difference_needs_three_consecutive_steps() -> None:
    features = np.zeros((6, POINTS * 3))
    features[2, 0] = 0.3  # point 0 x jumps on the third frame
    instance = np.array([0, 0, 0, 0, 1, 1])
    step = np.array([0, 1, 2, 3, 0, 1])
    jit = second_difference(features, instance, step)
    assert np.isnan(jit[0]) and np.isnan(jit[3]) and np.isnan(jit[4:]).all()
    # Frame 1: 0 - 2*0 + 0.3; frame 2: 0 - 0.6 + 0; one point of 21 moves.
    assert jit[1] == pytest.approx(0.3 / POINTS)
    assert jit[2] == pytest.approx(0.6 / POINTS)


def test_second_difference_skips_gaps_and_ignores_row_order() -> None:
    features = np.zeros((3, POINTS * 3))
    features[1, 1] = 0.21
    jit = second_difference(features[[2, 0, 1]], np.zeros(3, dtype=np.int64), np.array([2, 0, 1]))
    assert jit[2] == pytest.approx(0.42 / POINTS)
    gap = second_difference(features, np.zeros(3, dtype=np.int64), np.array([0, 1, 3]))
    assert np.isnan(gap).all()


def test_instance_value_spreads_the_mean() -> None:
    out = instance_value(np.array([np.nan, 2.0, 4.0, np.nan, np.nan]), np.array([5, 5, 5, 7, 7]))
    assert out[:3].tolist() == [3.0, 3.0, 3.0]
    assert np.isnan(out[3:]).all()


def test_sureness_on_wrong_frames() -> None:
    probs = np.array([
        [0.05, 0.95, 0.0],  # signed 0, read 1, sure; signed letter runner-up
        [0.3, 0.6, 0.1],  # signed 0, read 1, unsure
        [0.9, 0.1, 0.0],  # right
    ])
    y = np.array([0, 0, 0])
    rows = probs.argmax(axis=1) != y
    s = sureness(y, probs, rows)
    assert s.errors == 2
    assert s.mean_top == pytest.approx(0.775)
    assert s.share_sure == pytest.approx(0.5)
    assert s.mean_true == pytest.approx(0.175)
    assert s.true_second == pytest.approx(1.0)
    assert np.isnan(sureness(y, probs, np.zeros(3, dtype=bool)).mean_top)


def test_person_letter_accuracy_respects_minimum_rows() -> None:
    y = np.array([0, 0, 0, 0, 1])
    correct = np.array([True, False, True, True, True])
    person = np.array(["a", "a", "b", "b", "a"])
    acc = person_letter_accuracy(y, correct, person, min_rows=2)
    assert sorted(acc[0].tolist()) == [0.5, 1.0]
    assert len(acc[1]) == 0
    assert len(acc[2]) == 0


def test_own_paths_never_returns_reserved_or_other_people(tmp_path: Path) -> None:
    for name in (
        "p3_letter_a_20261209-000001.json",
        "p3_letter_b_20261210-000001.json",
        "p3_letter_q_20261210-000001.json",
        "p1_letter_b_20261209-000001.json",
        "p2_letter_a_20261210-000001.json",
    ):
        (tmp_path / name).write_text("{}")
    (tmp_path / "mistakes").mkdir()
    (tmp_path / "mistakes" / "p3_letter_a_20261209-000002.json").write_text("{}")
    assert [p.name for p in own_paths("p3", tmp_path)] == ["p3_letter_a_20261209-000001.json"]
    assert [p.name for p in own_paths("p1", tmp_path)] == ["p1_letter_b_20261209-000001.json"]
    with pytest.raises(ValueError):
        own_paths("p2", tmp_path)


def test_classify_everyone_and_some() -> None:
    from failure_analysis import Frames, Scored

    def scored(letter: np.ndarray, correct: np.ndarray, person: np.ndarray) -> Scored:
        n = len(letter)
        frames = Frames(np.zeros((n, 63)), letter, person, np.zeros(n, dtype=np.int64), np.zeros(n), np.zeros(n))
        return Scored(frames, np.zeros((n, len(LETTERS))), np.zeros(n, dtype=np.int64), correct, np.zeros((n, 4)), np.zeros((n, 3)))

    # Letter 0: 50% for every stranger and everywhere else -> everyone. Letter 1: strangers fine, but p1 at 0.
    s_letter = np.repeat([0, 1], 20)
    s_correct = np.concatenate([np.tile([True, False], 10), np.ones(20, dtype=bool)])
    s_person = np.array(["s1"] * 10 + ["s2"] * 10 + ["s1"] * 10 + ["s2"] * 10)
    sets = {
        "strangers": scored(s_letter, s_correct, s_person),
        "asl-hg": scored(np.array([0, 0, 1, 1]), np.array([True, False, True, True]), np.array(["P1"] * 4)),
        "p1": scored(np.array([0, 1]), np.array([False, False]), np.array(["p1", "p1"])),
        "p3": scored(np.array([2]), np.array([True]), np.array(["p3"])),
    }
    everyone, some = classify(sets)
    assert everyone == ["A"]
    assert some == ["B"]
