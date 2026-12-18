"""Tests use made-up hands only: no competition data or recordings are committed."""


import numpy as np

from features import Recording, competition_clip, letter_features
from hand_scale import (
    FLOOR,
    TOLERANCE,
    browser_clip,
    jitter,
    letter_features_with,
    parity_gap,
    recording_clip,
    scale_2d,
    scale_3d,
    scale_clip_median,
    scale_floor,
)


def centred(*nines: tuple[float, float, float]) -> np.ndarray:
    """Frames already on the wrist, with only point 9 moved."""
    points = np.zeros((len(nines), 21, 3), dtype=np.float32)
    points[:, 9] = nines
    return points


def recording(nine: tuple[float, float, float]) -> Recording:
    """One frame with a duplicate hand, so the hand choice matters."""
    landmarks = [[0.512345678, 0.487654321, 0.0]] * 21
    landmarks[9] = list(nine)
    landmarks[12] = [0.712345678, 0.287654321, -0.31234567]
    other = [[0.1, 0.1, 0.0]] * 21
    return {
        "signingHand": "right",
        "video": {"width": 1280, "height": 720},
        "frames": [
            {
                "t": 0,
                "hands": [
                    {"handedness": "Left", "score": 0.9, "landmarks": other},
                    {"handedness": "Right", "score": 0.9, "landmarks": landmarks},
                ],
            }
        ],
    }


def test_sizes_with_and_without_depth() -> None:
    points = centred((0.3, 0.4, 1.2))
    assert np.allclose(scale_2d(points), 0.5)
    assert np.allclose(scale_3d(points), 1.3)


def test_clip_median_gives_every_frame_the_median() -> None:
    points = centred((0.1, 0, 0), (0.2, 0, 0), (0.9, 0, 0))
    assert np.allclose(scale_clip_median(points), [0.2, 0.2, 0.2])


def test_floor_only_lifts_small_sizes() -> None:
    points = centred((0.01, 0, 0), (0.3, 0, 0))
    assert np.allclose(scale_floor(points), [FLOOR, 0.3])


def test_3d_candidate_matches_section_5() -> None:
    rng = np.random.default_rng(0)
    points = (rng.random((6, 21, 3)) * 0.4 + 0.3).astype(np.float32)
    points[2] = np.nan
    points[4, 9] = points[4, 0]
    clip = competition_clip(points, "left")
    assert np.array_equal(letter_features_with(clip, scale_3d), letter_features(clip))


def test_3d_keeps_a_hand_pointing_at_the_camera() -> None:
    points = np.zeros((1, 21, 3), dtype=np.float32)
    points[0, 9] = (0.0, 0.0, 0.2)
    clip = competition_clip(points, "right")
    assert letter_features_with(clip, scale_2d).shape == (0, 63)
    assert letter_features_with(clip, scale_3d).shape == (1, 63)


def test_browser_clip_keeps_the_chosen_hand_in_64_bit() -> None:
    record = recording((0.6, 0.3, -0.1))
    browser = browser_clip(record)
    assert browser.points.dtype == np.float64
    assert np.array_equal(browser.points.astype(np.float32), recording_clip(record).points)
    assert browser.points[0, 9, 0] == 0.6


def test_parity_gap_grows_when_the_2d_size_collapses() -> None:
    upright = recording((0.612345678, 0.287654321, -0.1))
    assert parity_gap(upright, scale_2d) <= TOLERANCE
    # Point 9 about 0.004 frame heights from the wrist in 2D, as in the p1_word_jump frame.
    pointing = recording((0.514567891, 0.489876543, -0.15))
    assert parity_gap(pointing, scale_2d) > TOLERANCE
    assert parity_gap(pointing, scale_3d) <= TOLERANCE


def test_jitter_is_the_median_change_between_frames() -> None:
    assert np.isclose(jitter(np.array([1.0, 1.1, 1.1, 0.99])), 0.1)
    assert np.isnan(jitter(np.array([1.0])))
