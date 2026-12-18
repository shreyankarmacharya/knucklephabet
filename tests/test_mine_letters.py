from pathlib import Path

import numpy as np
import pytest

from align import Alignment
from lab.mined import Cutoff, Mined, select, signer_folds
from lab.training import LETTERS
from mine_letters import Candidate, balanced, candidates, drifts, kept_times, letter_positions, read_exclusions

CHARACTER_MAP = {" ": 0, "-": 1, "1": 2, **{c: 3 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}}
CLASSES = 3 + 26


def test_letter_positions_count_places_without_spaces_and_mark_word_starts() -> None:
    assert letter_positions("Ab c-d1e") == [
        (0, "a", True),
        (1, "b", False),
        (2, "c", True),
        (4, "d", True),
        (6, "e", True),
    ]


def log_probs(peaks: dict[int, tuple[str, float]], frames: int) -> np.ndarray:
    """Blank everywhere except the given frames, where a letter gets probability p and blank the rest."""
    probs = np.full((frames, CLASSES), 1e-6)
    probs[:, 0] = 1.0
    for t, (character, p) in peaks.items():
        probs[t, 0] = 1 - p
        probs[t, CHARACTER_MAP[character]] = p
    return np.log(probs / probs.sum(axis=1, keepdims=True))


def test_candidates_take_the_surest_frame_and_its_seen_neighbours() -> None:
    # "ab": a held over frames 2-3 (surer at 3), b at frame 6.
    lp = log_probs({2: ("a", 0.6), 3: ("a", 0.9), 6: ("b", 0.8)}, 10)
    alignment = Alignment(path=[], spans=[(2, 4), (6, 7)], score=0.0)
    seen = np.ones(10, dtype=bool)
    seen[7] = False
    found = candidates("ab", alignment, lp, seen, CHARACTER_MAP, neighbours=1)
    assert [(LETTERS[c.letter], c.frame, c.offset) for c in found] == [
        ("a", 2, -1),
        ("a", 3, 0),
        ("a", 4, 1),
        ("b", 5, -1),
        ("b", 6, 0),
    ]
    # frame 2 is inside a's own aligned frames, so it is allowed; frame 7 is unseen.
    assert found[1].p == pytest.approx(0.9, abs=1e-4)
    assert found[1].peak_seen


def test_candidates_skip_neighbours_inside_another_letters_frames() -> None:
    lp = log_probs({3: ("a", 0.9), 4: ("b", 0.9)}, 8)
    alignment = Alignment(path=[], spans=[(3, 4), (4, 5)], score=0.0)
    found = candidates("ab", alignment, lp, np.ones(8, dtype=bool), CHARACTER_MAP, neighbours=1)
    assert [(LETTERS[c.letter], c.frame) for c in found] == [("a", 2), ("a", 3), ("b", 4), ("b", 5)]


def test_candidates_skip_moving_letters_digits_and_symbols_but_keep_places() -> None:
    lp = log_probs({1: ("j", 0.9), 3: ("1", 0.9), 5: ("-", 0.9), 7: ("c", 0.9)}, 9)
    alignment = Alignment(path=[], spans=[(1, 2), (3, 4), (5, 6), (7, 8)], score=0.0)
    found = candidates("j1-c", alignment, lp, np.ones(9, dtype=bool), CHARACTER_MAP, neighbours=0)
    assert [(LETTERS[c.letter], c.position, c.first) for c in found] == [("c", 3, True)]


def test_margin_ignores_blank_and_counts_digits_as_rivals() -> None:
    probs = np.full((3, CLASSES), 1e-6)
    probs[1, 0] = 0.5
    probs[1, CHARACTER_MAP["o"]] = 0.3
    probs[1, CHARACTER_MAP["1"]] = 0.1
    probs[[0, 2], 0] = 1
    alignment = Alignment(path=[], spans=[(1, 2)], score=0.0)
    found = candidates("o", alignment, np.log(probs), np.ones(3, dtype=bool), CHARACTER_MAP, neighbours=0)
    assert found[0].margin == pytest.approx(0.2, abs=1e-4)


def test_drifts_measure_distance_from_the_surest_frame() -> None:
    found = [
        Candidate(0, 0, 1, -1, 0.9, 0.8, True, True),
        Candidate(0, 0, 2, 0, 0.9, 0.8, True, True),
        Candidate(1, 1, 6, 1, 0.9, 0.8, False, False),
    ]
    features = np.zeros((3, 63), dtype=np.float32)
    features[0, :2] = [3, 4]
    d = drifts(features, found)
    assert d[0] == pytest.approx(5)
    assert d[1] == 0
    assert np.isnan(d[2])


def mined(**columns: np.ndarray) -> Mined:
    rows = len(next(iter(columns.values())))
    base: dict[str, np.ndarray] = {
        "features": np.zeros((rows, 63), np.float32),
        "letter": np.zeros(rows, np.int64),
        "signer": np.array(["1"] * rows),
        "split": np.array(["val"] * rows),
        "sequence_id": np.zeros(rows, np.int64),
        "position": np.zeros(rows, np.int64),
        "frame": np.zeros(rows, np.int64),
        "offset": np.zeros(rows, np.int64),
        "p": np.ones(rows, np.float32),
        "margin": np.ones(rows, np.float32),
        "first": np.zeros(rows, bool),
        "peak_seen": np.ones(rows, bool),
        "drift": np.zeros(rows, np.float32),
    }
    return Mined(**{**base, **columns})


def test_select_applies_every_rule() -> None:
    m = mined(
        p=np.array([0.95, 0.5, 0.95, 0.95, 0.95], np.float32),
        offset=np.array([0, 0, 2, 1, 0]),
        first=np.array([False, False, False, False, True]),
        peak_seen=np.array([True, True, True, False, True]),
    )
    assert select(m, Cutoff("a", 0.9)).tolist() == [True, False, False, True, True]
    assert select(m, Cutoff("b", 0.9, skip_first=True, need_peak_seen=True)).tolist() == [True, False, False, False, False]
    assert select(m, Cutoff("c", 0.0, max_offset=0, min_margin=2.0)).tolist() == [False] * 5


def test_mined_round_trips_through_a_file(tmp_path: Path) -> None:
    m = mined(signer=np.array(["a1", "b"]), p=np.array([0.1, 0.2], np.float32))
    m.save(tmp_path / "m.npz")
    back = Mined.load(tmp_path / "m.npz")
    assert back.signer.tolist() == ["a1", "b"]
    assert Mined.concat([back, back.take(np.array([1]))]).p.tolist() == pytest.approx([0.1, 0.2, 0.2])


def test_signer_folds_keep_each_signer_in_one_fold_and_balance_sizes() -> None:
    keys = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20 + ["d"] * 20 + ["e"] * 10)
    folds = signer_folds(keys, 2)
    for k in np.unique(keys):
        assert len(set(folds[keys == k])) == 1
    assert sorted(np.bincount(folds).tolist()) == [60, 70]


def test_balanced_gives_each_letter_the_same_count() -> None:
    labels = np.array([0] * 10 + [3] * 2)
    rows = balanced(labels, 5, np.random.default_rng(0))
    assert np.bincount(labels[rows]).tolist() == [5, 0, 0, 5]
    assert len(set(rows[labels[rows] == 0])) == 5


def test_exclusions_drop_frames_inside_each_range_inclusive(tmp_path: Path) -> None:
    path = tmp_path / "exclusions.csv"
    path.write_text('file,start_ms,end_ms,reason\nx.json,100,200,"glitch, left"\nx.json,0,0,glitch\n')
    ranges = read_exclusions(path)
    assert ranges == {"x.json": [(100.0, 200.0), (0.0, 0.0)]}
    times = np.array([0.0, 50, 100, 150, 200, 233])
    assert kept_times(times, ranges["x.json"]).tolist() == [False, True, False, False, False, True]
