"""Made-up hands only: no ASL-HG photos or landmarks are committed."""

from pathlib import Path

import numpy as np
import pytest

import lab.training
from asl_hg import parse_name
from features import POINTS, SHAPE
from lab.asl_hg_photos import fold_of_people, photo_features, signing_hands
from lab.training import LETTERS, Mix, Settings, train_mixed


def test_parse_name_keeps_still_letters_only() -> None:
    assert parse_name(Path("asl_dataset/F/P10_F_980.jpg")) == ("P10", "f")
    assert parse_name(Path("asl_dataset/J/P1_J_1.jpg")) is None
    assert parse_name(Path("asl_dataset/3/P1_3_1.jpg")) is None
    # The folder and the name must agree.
    assert parse_name(Path("asl_dataset/A/P1_B_1.jpg")) is None


def test_folds_pair_people_in_numeric_order() -> None:
    people = np.array([f"P{i}" for i in range(10, 0, -1)])
    folds = fold_of_people(people)
    assert folds["P1"] == folds["P2"] == 0
    assert folds["P9"] == folds["P10"] == 4


def test_signing_hand_is_the_most_common_single_hand_label() -> None:
    person = np.array(["P1", "P1", "P1", "P2", "P2"])
    labels = np.array([["Left", ""], ["Left", ""], ["Right", "Left"], ["Right", ""], ["Left", "Right"]])
    assert signing_hands(person, labels) == {"P1": "left", "P2": "right"}


def hand(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.2, 0.8, (POINTS, 3)).astype(np.float32)


def test_photo_features_pick_the_signing_hand_and_mirror_left_hands() -> None:
    right, left = hand(0), hand(1)
    points = np.stack([left, right])
    labels = np.array(["Left", "Right"])
    scores = np.array([0.9, 0.8], dtype=np.float32)
    size = np.array([300, 300])
    as_right = photo_features(points, labels, scores, size, "right")
    as_left = photo_features(points, labels, scores, size, "left")
    assert as_right is not None and as_left is not None and as_right.shape == (SHAPE,)
    one = photo_features(right[None], np.array(["Right"]), scores[:1], size, "right")
    assert one is not None and np.allclose(as_right, one)
    # The left hand is mirrored: its x numbers flip sign against an unmirrored right-hand reading.
    unmirrored = photo_features(left[None], np.array(["Left"]), scores[:1], size, "right")
    assert unmirrored is not None
    assert np.allclose(as_left.reshape(POINTS, 3)[:, 0], -unmirrored.reshape(POINTS, 3)[:, 0])


def test_photo_features_none_without_a_hand() -> None:
    empty = np.full((2, POINTS, 3), np.nan, dtype=np.float32)
    assert photo_features(empty, np.array(["", ""]), np.zeros(2, np.float32), np.array([300, 300]), "right") is None


def test_extra_rows_do_not_change_the_mined_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    quotas: list[np.ndarray] = []
    real = lab.training.epoch_sample

    def spy(labels: np.ndarray, quota: np.ndarray, upsample: bool, rng: np.random.Generator) -> np.ndarray:
        quotas.append(quota.copy())
        return real(labels, quota, upsample, rng)

    monkeypatch.setattr(lab.training, "epoch_sample", spy)
    rng = np.random.default_rng(0)
    own_y = np.repeat(np.arange(len(LETTERS)), 4)
    own_x = rng.normal(size=(len(own_y), SHAPE)).astype(np.float32)
    mined_y = np.repeat(np.arange(len(LETTERS)), 10)
    mined_x = rng.normal(size=(len(mined_y), SHAPE)).astype(np.float32)
    extra = (rng.normal(size=(48, SHAPE)).astype(np.float32), np.repeat(np.arange(len(LETTERS)), 2))
    settings = Settings(epochs=1)
    train_mixed(own_x, own_y, mined_x, mined_y, Mix("half", 0.5), settings)
    train_mixed(own_x, own_y, mined_x, mined_y, Mix("half", 0.5), settings, extra)
    assert np.array_equal(quotas[0], quotas[1])
    assert (quotas[0] == 4).all()
