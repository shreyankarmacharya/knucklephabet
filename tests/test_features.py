"""Tests use made-up hands only: no competition data or recordings are committed."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from features import (
    FEATURES,
    FRAME_MS,
    Clip,
    Hand,
    Recording,
    TrackedHand,
    choose_hand,
    competition_clip,
    encode_label,
    keep_clip,
    letter_features,
    load_character_map,
    load_recording,
    mirror,
    recording_clip,
    resample,
    word_features,
)

NAN = np.nan
FIXTURES = Path(__file__).parent / "fixtures" / "features"
OWN_RECORDINGS = Path("~/Datasets/own-recordings").expanduser()


def hand(
    wrist: tuple[float, float, float] = (0.5, 0.5, 0.0),
    nine: tuple[float, float, float] = (0.5, 0.3, 0.0),
    one: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Every point on the wrist except point 9 and, if given, point 1."""
    points = np.tile(np.array(wrist, dtype=np.float32), (21, 1))
    points[9] = nine
    if one is not None:
        points[1] = one
    return points


def missing() -> np.ndarray:
    return np.full((21, 3), NAN, dtype=np.float32)


def clip(*frames: np.ndarray, hand_: Hand = "right") -> Clip:
    return competition_clip(np.stack(frames), hand_)


def random_clip(seed: int = 0, frames: int = 20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = (rng.random((frames, 21, 3)) * 0.4 + 0.3).astype(np.float32)
    points[[0, 5, 6, 10, 11, 12, 13, frames - 1]] = NAN
    return points


def as_hands(points: np.ndarray, label: str, score: float = 0.9) -> list[TrackedHand]:
    return [{"handedness": label, "score": score, "landmarks": points.tolist()}]


def recording(
    frames: list[tuple[float, list[TrackedHand]]],
    signing: Hand = "right",
    size: tuple[int, int] = (1280, 720),
) -> Recording:
    return {
        "signingHand": signing,
        "video": {"width": size[0], "height": size[1]},
        "frames": [{"t": t, "hands": hands} for t, hands in frames],
    }


# Hand-computed: wrist moves up 0.1, point 9 is 0.2 above it, point 1 is 0.1 to the
# right and 0.1 deeper. x and z shrink by 0.5625, then everything is divided by s = 0.2.
TWO_FRAMES = (
    hand((0.5, 0.5, 0), (0.5, 0.3, 0), (0.6, 0.5, 0.1)),
    hand((0.6, 0.4, 0), (0.6, 0.2, 0), (0.7, 0.4, 0.1)),
)


@pytest.mark.parametrize(("side", "sign"), [("right", 1), ("left", -1)])
def test_two_frame_clip_by_hand(side: Hand, sign: int) -> None:
    out = word_features(clip(*TWO_FRAMES, hand_=side))
    assert out is not None
    for row in out:
        assert row[3:6] == pytest.approx([sign * 0.28125, 0, 0.28125], abs=1e-6)
        assert row[27:30] == pytest.approx([0, -1, 0], abs=1e-6)
    # Wrist x is 0.28125 then 0.3375 (mean 0.309375); wrist y is 0.5 then 0.4.
    assert out[:, 126] == pytest.approx([-sign * 0.140625, sign * 0.140625], abs=1e-6)
    assert out[:, 127] == pytest.approx([0.25, -0.25], abs=1e-6)
    assert out[:, 63:126] == pytest.approx(0, abs=1e-6)
    assert out[:, 128].tolist() == [1, 1]


def test_velocity_by_hand_and_zero_next_to_missing_frames() -> None:
    frames = [
        hand(one=(0.6, 0.5, 0)),
        hand(one=(0.7, 0.5, 0)),
        *[missing()] * 4,
        hand(one=(0.6, 0.5, 0)),
        hand(one=(0.6, 0.5, 0.2)),
    ]
    out = word_features(clip(*frames))
    assert out is not None
    velocity = out[:, 63:126]
    assert velocity[0] == pytest.approx(0)
    # Point 1's x goes from 0.1 to 0.2 in raw units: 0.1 * 0.5625 / 0.2.
    assert velocity[1, 3] == pytest.approx(0.28125, abs=1e-6)
    assert velocity[2:7] == pytest.approx(0)
    assert velocity[7, 5] == pytest.approx(0.5625, abs=1e-6)
    assert out[:, 128].tolist() == [1, 1, 0, 0, 0, 0, 1, 1]
    assert out[2:6, :128] == pytest.approx(0)


def test_gap_of_three_is_filled_by_straight_line() -> None:
    frames = [hand(one=(0.6, 0.5, 0)), *[missing()] * 3, hand(one=(0.8, 0.5, 0))]
    out = word_features(clip(*frames))
    assert out is not None
    assert out[:, 128].tolist() == [1, 1, 1, 1, 1]
    # Point 1's raw x offset steps 0.1, 0.15, 0.2, 0.25, 0.3, then * 0.5625 / 0.2.
    assert out[:, 3] == pytest.approx([0.28125, 0.421875, 0.5625, 0.703125, 0.84375], abs=1e-6)
    assert out[1:, 66] == pytest.approx([0.140625] * 4, abs=1e-6)


def test_gap_of_four_stays_missing() -> None:
    frames = [hand(), *[missing()] * 4, hand()]
    out = word_features(clip(*frames))
    assert out is not None
    assert out[:, 128].tolist() == [1, 0, 0, 0, 0, 1]
    assert out[1:5] == pytest.approx(0)


def test_missing_ends_are_trimmed() -> None:
    out = word_features(clip(missing(), missing(), hand(), hand(), missing()))
    assert out is not None
    assert out.shape == (2, FEATURES)


def test_one_missing_number_makes_the_frame_missing() -> None:
    partial = hand()
    partial[4, 1] = NAN
    out = word_features(clip(hand(), *[missing()] * 3, partial, hand()))
    assert out is not None
    assert out[:, 128].tolist() == [1, 0, 0, 0, 0, 1]


@pytest.mark.parametrize(
    "frames",
    [
        [missing(), missing()],
        [hand(nine=(0.5, 0.5, 0)), hand(nine=(0.5, 0.5, 0.3))],
        [hand(nine=(0.5, 0.5 + 1e-7, 0))],
    ],
    ids=["no hand", "point 9 on the wrist", "hand below 1e-6"],
)
def test_invalid_clips_return_none(frames: list[np.ndarray]) -> None:
    assert word_features(clip(*frames)) is None


def test_empty_recording_is_invalid() -> None:
    assert word_features(recording_clip(recording([]))) is None


def test_output_shape_dtype_and_wrist_zero() -> None:
    out = word_features(competition_clip(random_clip(), "left"))
    assert out is not None
    assert out.dtype == np.float32
    assert out.shape == (18, FEATURES)
    assert not np.isnan(out).any()
    assert (out[:, 0:3] == 0).all()
    assert (out[:, 63:66] == 0).all()


def test_shift_and_scale_do_not_change_output() -> None:
    points = random_clip()
    expected = word_features(competition_clip(points, "right"))
    shifted = word_features(competition_clip(points + np.array([0.1, -0.2, 0.3], dtype=np.float32), "right"))
    scaled = word_features(competition_clip(points * np.float32(1.7), "right"))
    assert shifted == pytest.approx(expected, abs=1e-5)
    assert scaled == pytest.approx(expected, abs=1e-5)


def test_mirrored_left_hand_matches_right_hand() -> None:
    points = random_clip()
    flipped = points.copy()
    flipped[..., 0] = 1 - flipped[..., 0]
    right = word_features(competition_clip(points, "right"))
    left = word_features(competition_clip(flipped, "left"))
    assert left == pytest.approx(right, abs=1e-5)


def test_mirroring_twice_gives_the_original() -> None:
    points = random_clip()
    assert np.array_equal(mirror(mirror(points, "left"), "left"), points, equal_nan=True)


def test_float16_input_is_accepted() -> None:
    out = word_features(competition_clip(random_clip().astype(np.float16), "right"))
    assert out is not None and out.dtype == np.float32


def test_competition_clip_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        competition_clip(np.zeros((3, 63), dtype=np.float32), "right")


# Step 1


def test_no_hand_is_missing() -> None:
    assert np.isnan(choose_hand([], "right")).all()


def test_single_hand_is_used_whatever_its_label() -> None:
    assert choose_hand(as_hands(hand(), "Left"), "right") == pytest.approx(hand())


def test_matching_hand_wins_even_when_second() -> None:
    hands = as_hands(hand(wrist=(0.1, 0.1, 0)), "Right") + as_hands(hand(), "Left")
    assert choose_hand(hands, "left") == pytest.approx(hand())


def test_first_hand_wins_when_neither_matches() -> None:
    hands = as_hands(hand(), "Right") + as_hands(hand(wrist=(0.1, 0.1, 0)), "Right")
    assert choose_hand(hands, "left") == pytest.approx(hand())


def test_higher_scoring_copy_of_matching_hand_wins() -> None:
    weak = as_hands(hand(wrist=(0.1, 0.1, 0)), "Right", 0.6)
    assert choose_hand(weak + as_hands(hand(), "Right", 0.95), "right") == pytest.approx(hand())


def test_first_matching_hand_wins_a_tie() -> None:
    hands = as_hands(hand(), "Right", 0.8) + as_hands(hand(wrist=(0.1, 0.1, 0)), "Right", 0.8)
    assert choose_hand(hands, "right") == pytest.approx(hand())


def test_score_never_beats_the_label() -> None:
    hands = as_hands(hand(wrist=(0.1, 0.1, 0)), "Left", 0.99) + as_hands(hand(), "Right", 0.5)
    assert choose_hand(hands, "right") == pytest.approx(hand())


def test_recording_clip_reads_aspect_hand_and_times() -> None:
    made = recording([(0, as_hands(hand(), "Left")), (40.5, [])], signing="left", size=(640, 480))
    result = recording_clip(made)
    assert result.aspect == pytest.approx(4 / 3)
    assert result.hand == "left"
    assert result.times is not None and result.times.tolist() == [0, 40.5]
    assert np.isnan(result.points[1]).all()


@pytest.mark.parametrize("second", [0, -5], ids=["repeated", "going back"])
def test_recording_times_must_strictly_increase(second: float) -> None:
    with pytest.raises(ValueError):
        recording_clip(recording([(0, []), (second, [])]))


# Step 2


def flat(*values: float) -> np.ndarray:
    """Frames whose 63 numbers all equal one value, NaN for a missing frame."""
    return np.array([np.full((21, 3), v) for v in values], dtype=np.float32)


def times(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


def test_resample_interpolates_on_a_30_fps_grid() -> None:
    out = resample(flat(0, 0.5, 1), times(0, 50, 100))
    assert out[:, 0, 0] == pytest.approx([0, 1 / 3, 2 / 3, 1], abs=1e-6)


def test_resample_handles_a_66_ms_jump() -> None:
    out = resample(flat(0, 0.3, 0.96, 1.3), times(0, 30, 96, 130))
    # Grid 0, 33.3, 66.7 and 100: each value equals its time / 100 on these points.
    assert out[:, 0, 0] == pytest.approx([0, 1 / 3, 2 / 3, 1], abs=1e-6)


def test_resample_copies_the_nearer_frame_next_to_a_missing_one() -> None:
    out = resample(flat(0, 0.2, NAN), times(0, 80, 105))
    # 100 ms sits between a present frame at 80 and a missing one at 105: copy 105.
    assert np.isnan(out[3]).all()
    out = resample(flat(0, NAN, 0.7), times(0, 80, 105))
    assert out[3, 0, 0] == pytest.approx(0.7)


def test_resample_tie_goes_to_the_earlier_frame() -> None:
    out = resample(flat(0, 0.9, NAN), times(0, 90, 110))
    assert out[3, 0, 0] == pytest.approx(0.9)
    out = resample(flat(0, NAN, 1.1), times(0, 90, 110))
    assert np.isnan(out[3]).all()


def test_resample_copies_a_frame_exactly_on_the_grid() -> None:
    out = resample(flat(0, 0.5, NAN, 1.5), times(0, 50, 3 * FRAME_MS, 150))
    assert len(out) == 5
    assert np.isnan(out[3]).all()


def test_resample_keeps_the_last_frame_when_it_is_on_the_grid() -> None:
    assert len(resample(flat(0, 1), times(0, 3 * FRAME_MS))) == 4
    assert len(resample(flat(0, 1), times(0, 3 * FRAME_MS - 0.001))) == 3


def test_resample_single_frame() -> None:
    assert len(resample(flat(0.4), times(12.5))) == 1


def test_recording_runs_resampling_before_gap_filling() -> None:
    # One missing input frame, but it is nearest to 4 grid frames (100 to 200 ms),
    # so after resampling the gap is too long to fill.
    made = recording([(0, as_hands(hand(), "Right")), (150, []), (310, as_hands(hand(), "Right"))])
    out = word_features(recording_clip(made))
    assert out is not None
    assert out[:, 128].tolist() == [1, 1, 1, 0, 0, 0, 0, 1, 1, 1]


# Sections 3 and 4


def test_keep_clip_needs_two_present_frames_per_character() -> None:
    out = word_features(clip(*[hand()] * 3, *[missing()] * 4, *[hand()] * 3))
    assert out is not None
    assert keep_clip(out, "c a t")
    assert not keep_clip(out, "cats")
    assert not keep_clip(None, "")


@pytest.fixture
def character_map(tmp_path: Path) -> dict[str, int]:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({" ": 0, "a": 1, "b": 2, "1": 3, ".": 4}))
    return load_character_map(path)


def test_encode_label_removes_spaces_and_keeps_blank_free(character_map: dict[str, int]) -> None:
    assert encode_label("A b.1", character_map) == [1, 2, 4, 3]
    assert 0 not in encode_label("ab ab", character_map)


def test_encode_label_rejects_unknown_characters(character_map: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="z"):
        encode_label("az", character_map)


def test_character_map_must_put_space_at_zero(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"a": 0, " ": 1}))
    with pytest.raises(ValueError):
        load_character_map(path)


# Section 5


def test_letter_features_scale_each_frame_and_skip_missing() -> None:
    made = recording(
        [
            (0, as_hands(hand(one=(0.6, 0.5, 0)), "Right")),
            (40, []),
            (80, as_hands(hand(nine=(0.5, 0.1, 0), one=(0.7, 0.5, 0)), "Right")),
            (120, as_hands(hand(nine=(0.5, 0.5, 0)), "Right")),
        ],
        signing="left",
    )
    out = letter_features(recording_clip(made))
    assert out.shape == (2, 63)
    assert out.dtype == np.float32
    # Point 1 is 0.1 (then 0.2) to the right, * 16 / 9, over a hand of 0.2 (then 0.4).
    assert out[:, 3] == pytest.approx([-0.1 * 16 / 9 / 0.2] * 2, abs=1e-6)
    assert out[:, 27:30] == pytest.approx(np.array([[0, -1, 0]] * 2), abs=1e-6)
    assert (out[:, :3] == 0).all()


def test_letter_features_use_the_3d_hand_size_when_the_hand_points_at_the_camera() -> None:
    # Point 9 straight toward the camera: the 2D size is 0, the 3D size is 0.3.
    made = recording([(0, as_hands(hand(nine=(0.5, 0.5, 0.3), one=(0.5, 0.5, 0.15)), "Right"))])
    out = letter_features(recording_clip(made))
    assert out.shape == (1, 63)
    assert out[0, 27:30] == pytest.approx([0, 0, 1], abs=1e-6)
    assert out[0, 3:6] == pytest.approx([0, 0, 0.5], abs=1e-6)


# Parity fixtures and own recordings


def fixture_clip(fixture: dict[str, Any]) -> Clip:
    source = fixture["input"]
    if "recording" in source:
        return recording_clip(source["recording"])
    points = np.array(source["competition"]["points"], dtype=np.float64)
    return competition_clip(points, source["competition"]["hand"])


FIXTURE_FILES = sorted(FIXTURES.glob("*.json"))


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=[p.stem for p in FIXTURE_FILES])
def test_fixture_matches_expected(path: Path) -> None:
    fixture = json.loads(path.read_text())
    expected = fixture["expected"]
    result = word_features(fixture_clip(fixture))
    if expected["word"] is None:
        assert result is None
    else:
        assert result == pytest.approx(np.array(expected["word"]), abs=1e-6)
    assert keep_clip(result, fixture["label"]) == expected["keep"]
    if "letter" in expected:
        letters = letter_features(fixture_clip(fixture))
        assert letters == pytest.approx(np.array(expected["letter"]).reshape(-1, 63), abs=1e-6)


def test_fixtures_cover_every_section_7_case() -> None:
    covered = {c for p in FIXTURE_FILES for c in json.loads(p.read_text())["covers"]}
    assert covered >= {
        "left hand",
        "two hands in one frame",
        "gap of 3 filled",
        "gap of 4 not filled",
        "missing at both ends",
        "uneven timestamps",
        "66 ms jump",
        "invalid clip",
        "frame time on the grid",
    }


OWN_FILES = sorted(OWN_RECORDINGS.glob("*.json")) if OWN_RECORDINGS.exists() else []


@pytest.mark.skipif(not OWN_FILES, reason="no own recordings on this machine")
@pytest.mark.parametrize("path", OWN_FILES, ids=[p.stem for p in OWN_FILES])
def test_own_recording_gives_clean_features(path: Path) -> None:
    out = word_features(load_recording(path))
    assert out is not None
    assert out.shape[1] == FEATURES
    assert not np.isnan(out).any()
    assert (out[:, 0:3] == 0).all()
