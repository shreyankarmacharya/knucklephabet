import csv
from pathlib import Path

import numpy as np
import pytest

from features import Recording, TrackedHand, VideoSize
from lab.jumps import JUMP, grow, jumps, label_counts, smaller_pick
from review_takes import (
    Measures,
    angle_up,
    exclusion_rows,
    hand_frame,
    kept_share,
    measures,
    palm_area,
    pointing,
    ranges,
    rule_flags,
    smoothed,
    straightness,
    thumb_line,
    tracking,
    untilt,
    write_exclusions,
)

KNUCKLE = {5: (0.2, -1.0), 9: (0.0, -1.05), 13: (-0.2, -1.0), 17: (-0.4, -0.9)}

VIDEO: VideoSize = {"width": 640, "height": 480}


def hand(fingers: str = "ssss", thumb_tip: tuple[float, float, float] = (0.6, -0.7, 0.0)) -> np.ndarray:
    """An upright right hand, palm to the camera, as the camera sees it (y down, z toward the viewer is negative).

    fingers: index to pinky, s straight or c curled.
    """
    p = np.zeros((21, 3))
    p[1:4] = [(0.25, -0.2, 0), (0.45, -0.4, 0), (0.55, -0.6, 0)]
    p[4] = thumb_tip
    for (knuckle, (x, y)), state in zip(KNUCKLE.items(), fingers):
        p[knuckle] = (x, y, 0)
        bends = [(0, -0.4, 0), (0, -0.65, 0), (0, -0.85, 0)] if state == "s" else [(0, -0.3, -0.1), (0, -0.2, -0.3), (0, 0.05, -0.25)]
        p[knuckle + 1 : knuckle + 4] = np.array([x, y, 0]) + np.array(bends)
    return p


def turned(points: np.ndarray, degrees: float) -> np.ndarray:
    """Clockwise on screen about the wrist."""
    a = np.radians(degrees)
    out = points.copy()
    out[..., 0] = np.cos(a) * points[..., 0] - np.sin(a) * points[..., 1]
    out[..., 1] = np.sin(a) * points[..., 0] + np.cos(a) * points[..., 1]
    return out


def test_palm_area_sign_tells_which_side_faces_the_camera() -> None:
    front = hand()[None]
    back = front * np.array([-1, 1, -1])  # the same hand turned half way round about the vertical
    assert palm_area(front)[0] < -0.2
    assert palm_area(back)[0] > 0.2


def test_angle_up_and_untilt_undo_each_other() -> None:
    tilted = turned(hand()[None], 30.0)
    base = angle_up(hand()[None])[0]
    assert angle_up(tilted)[0] - base == pytest.approx(30.0)
    assert np.allclose(untilt(tilted, np.array([30.0])), hand()[None])


def test_hand_frame_ignores_tilt_turn_and_distance() -> None:
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation = q * np.sign(np.linalg.det(q))
    moved = (hand() @ rotation.T) * 2.5 + np.array([0.4, 0.2, 0.1])
    assert np.allclose(hand_frame(moved[None]), hand_frame(hand()[None]))


def test_straightness_separates_straight_and_curled_fingers() -> None:
    s = straightness(hand("sccs")[None])[0]
    assert s[0] > 1.55 and s[3] > 1.55
    assert s[1] < 1.35 and s[2] < 1.35


def test_thumb_line_counts_knuckles_from_the_index() -> None:
    between_middle_and_ring = (-0.1, -0.9, -0.1)
    assert thumb_line(hand_frame(hand("cccc", between_middle_and_ring)[None]))[0] == pytest.approx(2.5)
    at_index = (0.2, -0.9, -0.1)
    assert thumb_line(hand_frame(hand("cccc", at_index)[None]))[0] == pytest.approx(1.0)


def test_pointing_is_measured_from_straight_up() -> None:
    upright = hand()[None]
    assert pointing(upright, 5, 8)[0] == pytest.approx(0.0, abs=1e-9)
    assert pointing(turned(upright, 90.0), 5, 8)[0] == pytest.approx(90.0)
    assert pointing(turned(upright, -170.0), 5, 8)[0] == pytest.approx(170.0)


def test_jumps_flag_only_the_odd_frame() -> None:
    frames = np.repeat(hand()[None], 9, axis=0)
    frames[4] = hand("cccc")
    j = jumps(frames)
    assert j[4] > JUMP
    assert np.all(np.delete(j, 4) < 0.01)


def test_smoothed_skips_nan_and_keeps_it() -> None:
    values = np.array([1.0, 1.0, 9.0, 1.0, np.nan, 1.0])
    out = smoothed(values)
    assert out[2] == 1.0
    assert np.isnan(out[4])


def test_grow_ranges_and_rows_merge_close_flags_with_their_reasons() -> None:
    times = np.arange(0, 1000, 100.0)
    first = np.zeros(10, dtype=bool)
    first[2] = True
    second = np.zeros(10, dtype=bool)
    second[4] = True
    second[9] = True
    assert grow(first, times, 100).sum() == 3
    assert ranges(times, first | second) == [(200, 400), (900, 900)]
    rows = exclusion_rows("t.json", times, [("one", first), ("two", second)])
    assert rows == [("t.json", 200, 400, "one; two"), ("t.json", 900, 900, "two")]
    assert kept_share(times, rows) == pytest.approx(0.6)


def take_measures(frames: np.ndarray, labels: np.ndarray | None = None) -> Measures:
    times = np.arange(len(frames)) * 33.3
    return measures(frames, times, np.ones(len(frames), dtype=int) if labels is None else labels)


def reasons(letter: str, m: Measures) -> list[str]:
    return [reason for reason, _ in rule_flags(letter, m)]


def test_thumb_across_the_fist_is_kept_for_s_but_dropped_for_a() -> None:
    frames = np.repeat(hand("cccc", (-0.1, -0.9, -0.1))[None], 10, axis=0)
    m = take_measures(frames)
    assert reasons("s", m) == []
    assert reasons("a", m) == ["thumb across the fingers, looks like S"]


def test_tucked_thumb_position_does_not_decide_m_or_n() -> None:
    for thumb in [(-0.1, -0.9, -0.1), (-0.3, -0.9, -0.1)]:
        m = take_measures(np.repeat(hand("cccc", thumb)[None], 10, axis=0))
        assert reasons("m", m) == [] and reasons("n", m) == []


def test_back_of_hand_to_camera_is_dropped_except_for_letters_that_face_inward() -> None:
    back = np.array([-1, 1, -1])
    assert "palm_toward_signer (back of the hand to the camera)" in reasons("b", take_measures(np.repeat((hand() * back)[None], 10, axis=0)))
    h_shape = np.repeat((hand("sscc") * back)[None], 10, axis=0)
    assert reasons("h", take_measures(h_shape)) == ["fingers point up, looks like U"]


def test_mislabelled_frames_are_dropped_and_ignored_by_shape_rules() -> None:
    frames = np.repeat(hand()[None], 10, axis=0)
    frames[5] = hand("cccc")
    labels = np.ones(10, dtype=int)
    labels[5] = 0
    flags = dict(rule_flags("b", take_measures(frames, labels)))
    assert set(flags) == {"tracker labelled the hand Left (mirror-image fit)", "tracking glitch (shape jumps for a frame)"}
    assert flags["tracker labelled the hand Left (mirror-image fit)"][4:7].all()


def test_tracking_counts_missing_duplicate_and_mislabelled_hands() -> None:
    right: TrackedHand = {"handedness": "Right", "score": 0.9, "landmarks": []}
    left: TrackedHand = {"handedness": "Left", "score": 0.9, "landmarks": []}
    hands = [[], [right, right], [left], [right]]
    recording: Recording = {"signingHand": "right", "video": VIDEO, "frames": [{"t": 100.0 * i, "hands": h} for i, h in enumerate(hands)]}
    t = tracking(recording)
    assert (t.frames, t.with_hand, t.two_or_more, t.duplicates, t.wrong_label) == (4, 3, 1, 1, 1)
    assert label_counts(recording).tolist() == [-1, 2, 0, 1]


def test_smaller_pick_flags_a_small_duplicate_that_outscores_the_real_hand() -> None:
    def fit(scale: float, score: float, label: str = "Right") -> TrackedHand:
        return {"handedness": label, "score": score, "landmarks": (hand() * scale).reshape(21, 3).tolist()}

    hands = [
        [fit(1.0, 0.99), fit(0.4, 0.995)],
        [fit(1.0, 0.999), fit(0.4, 0.99)],
        [fit(1.0, 0.9), fit(0.4, 0.99, "Left")],
        [fit(1.0, 0.9)],
    ]
    recording: Recording = {"signingHand": "right", "video": VIDEO, "frames": [{"t": 100.0 * i, "hands": h} for i, h in enumerate(hands)]}
    assert smaller_pick(recording).tolist() == [True, False, False, False]


def test_smaller_pick_frames_are_dropped_and_ignored_by_shape_rules() -> None:
    frames = np.repeat(hand()[None], 10, axis=0)
    smaller = np.zeros(10, dtype=bool)
    smaller[5] = True
    times = np.arange(10) * 100.0
    flags = dict(rule_flags("b", measures(frames, times, np.ones(10, dtype=int), smaller)))
    assert list(flags) == ["spec 1.4 picked a smaller duplicate hand"]
    assert flags["spec 1.4 picked a smaller duplicate hand"].tolist() == smaller.tolist()


def test_write_exclusions_replaces_only_these_files(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.csv"
    write_exclusions(path, {"a.json", "b.json"}, [("a.json", 0, 10, "old"), ("b.json", 5, 6, "keep")])
    write_exclusions(path, {"a.json"}, [("a.json", 20, 30, "new")])
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["file", "start_ms", "end_ms", "reason"], ["b.json", "5", "6", "keep"], ["a.json", "20", "30", "new"]]


def test_write_exclusions_clears_a_reviewed_file_that_now_has_nothing_to_drop(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.csv"
    write_exclusions(path, {"a.json", "b.json"}, [("a.json", 0, 10, "old"), ("b.json", 5, 6, "keep")])
    write_exclusions(path, {"a.json"}, [])
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["file", "start_ms", "end_ms", "reason"], ["b.json", "5", "6", "keep"]]
