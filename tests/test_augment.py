"""Made-up hands only: no competition data is committed or read."""

import numpy as np
import pytest

from augment import augmented_features, drop_frames, jitter, rotate, stretch_time, stretch_x
from features import FEATURES, competition_clip, present_frames, word_features

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
         (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
         (18, 19), (19, 20)]  # fmt: skip


def clip_points(frames: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hand = rng.uniform(0.3, 0.7, size=(21, 3))
    drift = np.linspace(0, 0.1, frames)[:, None, None]
    points = (hand + drift + rng.normal(0, 0.01, size=(frames, 21, 3))).astype(np.float32)
    points[[5, 6]] = np.nan
    return points


def bone_lengths(points: np.ndarray) -> np.ndarray:
    a, b = np.array(BONES).T
    return np.linalg.norm(points[:, b] - points[:, a], axis=-1)


def test_rotation_keeps_bone_lengths_and_wrist() -> None:
    points = clip_points()
    turned = rotate(points, 13.0)
    present = present_frames(points)
    assert np.allclose(bone_lengths(turned[present]), bone_lengths(points[present]), atol=1e-6)
    assert np.allclose(turned[present, 0], points[present, 0])
    assert not np.allclose(turned[present], points[present])
    assert np.isnan(turned[~present]).all()


def test_rotation_by_90_degrees_turns_x_into_y() -> None:
    points = np.zeros((1, 21, 3), dtype=np.float32)
    points[0, 9] = (1.0, 0.0, 0.5)
    turned = rotate(points, 90.0)
    assert np.allclose(turned[0, 9], (0.0, 1.0, 0.5), atol=1e-6)


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.25])
def test_stretch_time_frame_counts(factor: float) -> None:
    points = clip_points(frames=41)
    out = stretch_time(points, factor)
    assert out.shape == (int(40 * factor + 1e-9) + 1, 21, 3)
    assert out.dtype == np.float32


def test_neutral_settings_are_identities() -> None:
    points = clip_points()
    rng = np.random.default_rng(0)
    for out in [
        rotate(points, 0.0),
        stretch_x(points, 1.0),
        jitter(points, 0.0, rng),
        stretch_time(points, 1.0),
        drop_frames(points, 0.0, rng),
    ]:
        assert out.shape == points.shape
        np.testing.assert_array_equal(out, points)


def test_drop_frames_marks_about_the_share_missing() -> None:
    points = clip_points(frames=2000)
    out = drop_frames(points, 0.1, np.random.default_rng(1))
    newly_missing = present_frames(points) & ~present_frames(out)
    assert 0.08 < newly_missing.mean() < 0.12


def test_jitter_size_follows_hand_size() -> None:
    points = clip_points(frames=500)
    small = points * np.float32(0.5)
    noise_big = np.nanstd(jitter(points, 0.01, np.random.default_rng(2)) - points)
    noise_small = np.nanstd(jitter(small, 0.01, np.random.default_rng(2)) - small)
    assert noise_small == pytest.approx(noise_big / 2, rel=1e-3)


def test_no_augmentation_leaves_features_unchanged() -> None:
    clip = competition_clip(clip_points(), "left")
    expected = word_features(clip)
    assert expected is not None
    np.testing.assert_array_equal(word_features(clip, None), expected)
    np.testing.assert_array_equal(word_features(clip, lambda p: p), expected)


def test_augmented_features_shape_and_seeding() -> None:
    clip = competition_clip(clip_points(frames=60), "left")
    a = augmented_features(clip, np.random.default_rng(4))
    b = augmented_features(clip, np.random.default_rng(4))
    c = augmented_features(clip, np.random.default_rng(5))
    assert a is not None and b is not None and c is not None
    assert a.shape[1] == FEATURES and a.dtype == np.float32
    assert int(59 * 0.8) + 1 <= len(a) <= int(59 * 1.25) + 1
    np.testing.assert_array_equal(a, b)
    assert not (a.shape == c.shape and np.array_equal(a, c))


def test_dropped_frames_are_filled_like_a_laggy_camera() -> None:
    points = clip_points(frames=200)
    points[[5, 6]] = points[4]  # no gaps of its own
    features = augmented_features(competition_clip(points, "right"), np.random.default_rng(0))
    assert features is not None
    # About 10% of frames were dropped, but in runs of 1 to 3, which step 4 fills.
    assert features[:, -1].all()
