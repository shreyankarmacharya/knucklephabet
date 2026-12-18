"""Tests use made-up hands only: no recordings are committed."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch

from features import SHAPE
from lab.fixtures import hand_track
from lab.training import (
    LETTERS,
    LetterMLP,
    Scores,
    Settings,
    Take,
    augment,
    export_onnx,
    frame_letter_accuracy,
    leave_one_person_out,
    leave_one_round_out,
    load_exclusions,
    load_takes,
    probabilities,
    rotate_frames,
    smooth,
    time_blocks,
    turn_in_depth,
)
from make_feature_fixtures import hand_entry, recording
from train_letters import read_as


def test_time_blocks_cover_every_frame_once_as_test() -> None:
    tests = [time_blocks(103, 5, k, 0)[1] for k in range(5)]
    assert np.concatenate(tests).tolist() == list(range(103))


def test_time_blocks_leave_a_gap_around_the_test_block() -> None:
    train, test = time_blocks(100, 5, 2, 3)
    assert test.tolist() == list(range(40, 60))
    assert train.tolist() == list(range(37)) + list(range(63, 100))


def test_first_and_last_block_gap_only_on_the_inside() -> None:
    assert time_blocks(100, 5, 0, 3)[0].tolist() == list(range(23, 100))
    assert time_blocks(100, 5, 4, 3)[0].tolist() == list(range(77))


def test_smooth_averages_up_to_the_last_frames() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    expected = np.array([[1, 0], [0.5, 0.5], [1 / 3, 2 / 3], [1 / 3, 2 / 3]])
    assert smooth(probs, 3) == pytest.approx(expected)


def write_take(folder: Path, name: str, seconds: float = 3.0) -> None:
    rng = np.random.default_rng(len(name))
    times = np.arange(0, seconds * 1000, 40.0)
    points = hand_track(rng, len(times))
    frames = [{"t": float(t), "hands": [hand_entry(p, "Right")]} for t, p in zip(times, points)]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(recording("right", "x", (1280, 720), frames)))


def test_load_takes_reads_top_folder_only_and_drops_the_settling_start(tmp_path: Path) -> None:
    write_take(tmp_path, "p1_letter_b_20261209-120000.json")
    write_take(tmp_path, "p2_letter_y_20261209-120000.json")
    write_take(tmp_path, "p1_letter_j_20261209-120000.json")
    write_take(tmp_path / "mistakes", "p1_letter_a_20261209-120000.json")
    takes = load_takes(tmp_path)
    assert [(t.person, LETTERS[t.letter]) for t in takes] == [("p1", "b"), ("p2", "y")]
    # 75 frames 40 ms apart; those before 1500 ms (0 to 37) are dropped.
    assert takes[0].features.shape == (75 - 38, SHAPE)


def test_load_exclusions_reads_quoted_reasons_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.csv"
    path.write_text(
        "file,start_ms,end_ms,reason\n"
        'a.json,100,200,"thumb out, then back"\n'
        "a.json,500,500,glitch\n"
        "b.json,0,40,glitch\n"
    )
    assert load_exclusions(path) == {"a.json": [(100, 200), (500, 500)], "b.json": [(0, 40)]}
    assert load_exclusions(tmp_path / "none.csv") == {}


def test_varied_takes_keep_their_start_drop_excluded_spans_and_number_rounds(tmp_path: Path) -> None:
    write_take(tmp_path, "p1_letter_b_20261209-120000.json")
    write_take(tmp_path, "p1_letter_b_20261209-172000.json")
    write_take(tmp_path, "p1_letter_b_20261209-171000.json")
    write_take(tmp_path, "p1_letter_c_20261209-173000.json")
    write_take(tmp_path, "p99_letter_b_20261209-180000.json")
    exclusions = {"p1_letter_b_20261209-171000.json": [(0.0, 80.0), (1000.0, 1039.0)]}
    takes = load_takes(tmp_path, exclusions)
    found = [(t.person, LETTERS[t.letter], t.round, len(t.features)) for t in takes]
    # 75 frames at 0, 40, ... ms. Still takes lose the first 1500 ms (38 frames); varied
    # takes keep them. Spans include both ends: 0, 40, 80 and 1000 go, 1040 stays.
    assert found == [
        ("p1", "b", 0, 37),
        ("p1", "b", 1, 75 - 4),
        ("p1", "b", 2, 75),
        ("p1", "c", 1, 75),
        ("p99", "b", 0, 37),
    ]


def round_takes(rounds: dict[int, str], person: str = "p1") -> list[Take]:
    rng = np.random.default_rng(4)
    centres = rng.normal(0, 1, (len(LETTERS), SHAPE)).astype(np.float32)
    takes = []
    for number, letters in rounds.items():
        for letter in letters:
            i = LETTERS.index(letter)
            frames = centres[i] + rng.normal(0, 0.05, (20, SHAPE)).astype(np.float32)
            takes.append(Take(person, i, frames, number))
    return takes


def test_leave_one_round_out_tests_each_round_once_and_handles_missing_letters() -> None:
    takes = round_takes({0: "abd", 1: "abcd", 2: "ac"})
    results = leave_one_round_out(takes, Settings(epochs=30, max_degrees=0, depth_degrees=0))
    assert sorted(results) == [0, 1, 2]
    assert [results[r].frames for r in (0, 1, 2)] == [60, 80, 40]
    assert all(isinstance(s, Scores) for s in results.values())
    # Every letter of round 1 is in round 0 or 2, so the separated letters are read right.
    assert results[1].correct == 80


def test_leave_one_round_out_holds_out_only_that_persons_round() -> None:
    p1 = round_takes({0: "ab", 1: "ab"})
    p3 = round_takes({1: "cd"}, person="p3")
    results = leave_one_round_out(p1 + p3, Settings(epochs=30, max_degrees=0, depth_degrees=0))
    # p3's round 1 always trains, and only p1's frames are tested.
    assert sorted(results) == [0, 1]
    assert [results[r].frames for r in (0, 1)] == [40, 40]
    assert set(results[1].letter_frames) == {0, 1}


def test_leave_one_person_out_tests_only_letters_the_others_have() -> None:
    p1 = round_takes({0: "abcd"})
    p3 = round_takes({1: "ab"}, person="p3")
    results = leave_one_person_out(p1 + p3, Settings(epochs=30, max_degrees=0, depth_degrees=0))
    assert set(results["p1"].letter_frames) == {0, 1}
    assert results["p1"].frames == 40
    assert results["p3"].frames == 40


def test_turn_in_depth_moves_points_toward_the_camera_and_keeps_lengths() -> None:
    frame = np.zeros((1, SHAPE), dtype=np.float32)
    frame[0, 3:6] = [1, 0, 0]
    frame[0, 6:9] = [0, 1, 0]
    assert turn_in_depth(frame, 90.0, 0.0)[0, 3:6] == pytest.approx([0, 0, -1], abs=1e-6)
    assert turn_in_depth(frame, 0.0, 90.0)[0, 6:9] == pytest.approx([0, 0, -1], abs=1e-6)
    x = np.random.default_rng(5).normal(0, 1, (4, SHAPE)).astype(np.float32)
    x[:, :3] = 0  # the wrist, as section 5 frames are centred on it
    turned = turn_in_depth(x, np.array([10, -20, 30, 0]), np.array([-5, 15, 0, 40]))
    lengths = np.linalg.norm(x.reshape(4, 21, 3), axis=2)
    assert np.linalg.norm(turned.reshape(4, 21, 3), axis=2) == pytest.approx(lengths, abs=1e-5)
    assert (turned[:, :3] == 0).all()


def test_augment_turns_in_depth_only_when_asked() -> None:
    x = np.zeros((200, SHAPE), dtype=np.float32)
    x[:, 27:30] = [0, -1, 0]
    flat = augment(x, Settings(max_degrees=0, depth_degrees=0), np.random.default_rng(0))
    assert (flat[:, 29] == 0).all()
    deep = augment(x, Settings(max_degrees=0, depth_degrees=20), np.random.default_rng(0))
    # Point 9 points up the image, so only the turn about x moves it in depth: z = sin(angle).
    degrees = np.degrees(np.arcsin(deep[:, 29]))
    assert np.abs(degrees).max() <= 20 + 1e-3
    assert np.abs(degrees).max() > 18


def test_onnx_matches_pytorch(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = LetterMLP().eval()
    path = tmp_path / "letters.onnx"
    export_onnx(model, path)
    inputs = np.random.default_rng(0).normal(0, 1.5, (50, SHAPE)).astype(np.float32)
    session = onnxruntime.InferenceSession(str(path))
    (onnx_out,) = session.run(["probabilities"], {"shape": inputs})
    assert onnx_out.shape == (50, len(LETTERS))
    assert np.abs(onnx_out - probabilities(model, inputs)).max() < 1e-5
    (single,) = session.run(["probabilities"], {"shape": inputs[:1]})
    assert single == pytest.approx(onnx_out[:1], abs=1e-6)


def test_rotate_frames_turns_up_toward_plus_x_and_keeps_z() -> None:
    frame = np.zeros((1, SHAPE), dtype=np.float32)
    frame[0, 27:30] = [0, -1, 0.4]  # point 9 straight up, a little toward the camera
    turned = rotate_frames(frame, 90.0)
    assert turned[0, 27:30] == pytest.approx([1, 0, 0.4], abs=1e-6)
    assert (turned[0, :3] == 0).all()


def test_rotate_frames_keeps_lengths_and_undoes_with_the_opposite_angle() -> None:
    x = np.random.default_rng(1).normal(0, 1, (6, SHAPE)).astype(np.float32)
    angles = np.array([-35, -10, 0, 5, 20, 35], dtype=np.float32)
    turned = rotate_frames(x, angles)
    lengths = np.linalg.norm(x.reshape(6, 21, 3), axis=2)
    assert np.linalg.norm(turned.reshape(6, 21, 3), axis=2) == pytest.approx(lengths, abs=1e-5)
    assert rotate_frames(turned, -angles) == pytest.approx(x, abs=1e-5)


def test_augment_turns_each_frame_by_its_own_angle_within_the_cap() -> None:
    x = np.zeros((500, SHAPE), dtype=np.float32)
    x[:, 28] = -1
    out = augment(x, Settings(max_degrees=30, depth_degrees=0), np.random.default_rng(0))
    degrees = np.degrees(np.arctan2(out[:, 27], -out[:, 28]))
    assert np.abs(degrees).max() <= 30 + 1e-4
    assert np.abs(degrees).max() > 28
    assert len(np.unique(degrees.round(3))) > 400


def test_augment_without_settings_changes_nothing() -> None:
    x = np.random.default_rng(2).normal(0, 1, (8, SHAPE)).astype(np.float32)
    assert (augment(x, Settings(max_degrees=0, depth_degrees=0), np.random.default_rng(0)) == x).all()


def test_letter_accuracy_and_read_as_use_each_letter_s_own_frames() -> None:
    m, n, s = (LETTERS.index(c) for c in "mns")
    scores = Scores(300, 0, 0, Counter({(m, n): 30, (m, s): 10, (n, m): 50}), Counter({m: 200, n: 100}))
    assert frame_letter_accuracy(scores) == pytest.approx({m: 0.8, n: 0.5})
    assert read_as(scores, m) == "N 15%, S 5%"
    assert read_as(scores, s) == "none"


def test_p2_and_new_p3_takes_count_as_varied() -> None:
    from lab.training import is_varied

    assert is_varied("p2", "20261210-190000")
    assert is_varied("p3", "20261210-190000")
    assert not is_varied("p1", "20261209-120000")


def test_every_friend_take_counts_as_varied_and_the_test_code_does_not() -> None:
    from lab.training import is_varied

    assert all(is_varied(f"p{n}", "20261210-100000") for n in range(4, 15))
    assert not is_varied("p15", "20261210-100000")
