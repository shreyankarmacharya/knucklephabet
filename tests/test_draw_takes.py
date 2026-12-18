import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import draw_takes
from draw_takes import (
    ROUNDS,
    Take,
    chosen_frames,
    find_takes,
    front_view,
    shuffled,
    side_view,
    take_frames,
    verdict_committed,
)
from features import Recording, TrackedHand


def right_hand() -> np.ndarray:
    """A right hand, palm to the camera, fingers up, in image space (y down, nearer is negative z)."""
    p = np.zeros((21, 3))
    p[:, 1] = 0.8
    p[1:5, 0] = [0.55, 0.6, 0.64, 0.68]
    p[1:5, 1] = [0.74, 0.68, 0.63, 0.58]
    p[0, 0] = 0.5
    for first, x in zip((5, 9, 13, 17), (0.54, 0.50, 0.46, 0.42)):
        p[first : first + 4, 0] = x
        p[first : first + 4, 1] = [0.6, 0.52, 0.46, 0.4]
    p[4, 2] = -0.05  # the thumb tip is in front of the palm
    return p


def recording(hands_per_frame: list[bool], width: int = 100, height: int = 100) -> Recording:
    hand: TrackedHand = {"handedness": "Right", "score": 0.9, "landmarks": right_hand().tolist()}
    return {
        "signingHand": "right",
        "video": {"width": width, "height": height},
        "frames": [{"t": 100.0 * i, "hands": [hand] if there else []} for i, there in enumerate(hands_per_frame)],
    }


def test_chosen_frames_cover_the_middle_80_percent() -> None:
    times = np.arange(101) * 100.0
    assert chosen_frames(times, np.ones(101, dtype=bool)) == [10, 37, 63, 90]


def test_chosen_frames_skip_frames_without_a_hand() -> None:
    times = np.arange(101) * 100.0
    present = np.ones(101, dtype=bool)
    present[5:14] = False
    picked = chosen_frames(times, present)
    assert picked == [14, 37, 63, 90]


def test_chosen_frames_stay_inside_the_middle_80_percent() -> None:
    times = np.arange(101) * 100.0
    usable = np.ones(101, dtype=bool)
    usable[10:30] = False  # 0.9 s would be nearer to the first target than 3.0 s
    assert chosen_frames(times, usable)[0] == 30


def test_chosen_frames_needs_a_hand() -> None:
    with pytest.raises(ValueError):
        chosen_frames(np.arange(5.0), np.zeros(5, dtype=bool))


def test_front_view_is_the_observers_view() -> None:
    plot = front_view(right_hand())
    assert (plot[[8, 12, 16, 20], 1] > plot[0, 1]).all()  # fingers up
    assert plot[4, 0] > plot[8, 0] > plot[20, 0]  # a right palm facing you: thumb on your right
    assert np.allclose(plot[0], 0)


def test_side_view_puts_nearer_points_toward_the_observer_on_the_right() -> None:
    plot = side_view(right_hand())
    assert plot[4, 0] > plot[0, 0]
    assert plot[12, 1] > plot[0, 1]


def test_take_frames_uses_frame_height_units_and_counts_gaps() -> None:
    there = [True] * 20
    there[0] = False
    frames = take_frames(recording(there, width=200))
    assert frames.points.shape == (4, 21, 3)
    assert frames.points[0, 0, 0] == pytest.approx(1.0)  # x 0.5 times the aspect of 2
    assert (frames.missing, frames.rejected, frames.total) == (1, 0, 20)
    assert frames.moved == []


def test_take_frames_moves_off_a_frame_with_only_the_other_label() -> None:
    made = recording([True] * 101)
    made["frames"][10]["hands"][0] = {**made["frames"][10]["hands"][0], "handedness": "Left"}
    frames = take_frames(made)
    assert frames.moved == [1]
    assert abs(frames.times[0] - 1000) == 200  # the neighbouring frames are rejected too


def make_takes(root: Path, number: int, text: str = "") -> None:
    """One take of every letter in the round, for each of its people."""
    for person, (folder, letters) in ROUNDS[number].sources.items():
        (root / folder).mkdir(exist_ok=True)
        for letter in letters:
            (root / folder / f"{person}_letter_{letter}_20260101-000000.json").write_text(text)


def test_find_takes_numbers_repeats_and_ignores_other_people(tmp_path: Path) -> None:
    make_takes(tmp_path, 1)
    (tmp_path / "own-recordings" / "p12_letter_e_20260101-000001.json").touch()
    (tmp_path / "friends-incoming" / "p4_letter_a_20260101-000000.json").touch()
    takes = find_takes(tmp_path, ROUNDS[1].sources)
    assert {t.person for t in takes} == {"p7", "p12"}
    assert [t.number for t in takes if t.person == "p12" and t.letter == "e"] == [1, 2]
    assert len(takes) == 24


def test_second_round_numbers_items_from_25(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_takes(tmp_path, 2, json.dumps(recording([True] * 20)))
    monkeypatch.setattr(draw_takes, "draw", lambda *args: None)
    out = tmp_path / "out"
    draw_takes.main(["--round", "2", "--datasets", str(tmp_path), "--out", str(out)])
    with (out / "items.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["item"] for r in rows] == [f"item-{n}" for n in range(25, 40)]
    assert {r["person"] for r in rows} == {"p8", "p11"}


def test_shuffle_is_fixed_by_the_seed() -> None:
    takes = [Take("p7", letter, 1, Path(letter)) for letter in "abcdefgh"]
    assert shuffled(takes, 1) == shuffled(takes, 1)
    assert shuffled(takes, 1) != takes
    assert sorted(shuffled(takes, 1), key=lambda t: t.letter) == takes


def test_rounds_1_and_2_still_need_every_letter(tmp_path: Path) -> None:
    make_takes(tmp_path, 1)
    (tmp_path / "friends-incoming" / "p7_letter_k_20260101-000000.json").unlink()
    with pytest.raises(SystemExit):
        find_takes(tmp_path, ROUNDS[1].sources)


def test_rounds_1_and_2_shuffle_as_before() -> None:
    """The orders the two rounds were drawn in, recorded before the held-out round was added."""
    drawn = {
        1: "p12a p12m p7e p12b p7a p7p p12h p12r p12t p7c p7x p7n p12e p7b p12y p12w p12g p7k p7v p12u p12k p7y p12p",
        2: "p11n p8c p11u p8h p11s p8n p11a p11t p11i p8p p11p p8m p8e p8g p8x",
    }
    for number, order in drawn.items():
        chosen = ROUNDS[number]
        assert chosen.seed is not None and chosen.key_folder is None and not chosen.held_out
        takes = [Take(p, x, 1, Path(p + x)) for p, (_, letters) in chosen.sources.items() for x in letters]
        assert " ".join(t.person + t.letter for t in shuffled(takes, chosen.seed)) == order


HELD_OUT_TAKES = {
    "p4": ["a_20261201-100000", "c_20261201-100500", "c_20261201-100100"],  # c's first take is the 10:01 one
    "p6": ["b_20261202-090000"],
}


def make_held_out(root: Path) -> Path:
    folder = root / "held-out-recordings"
    folder.mkdir()
    text = json.dumps(recording([True] * 20))
    for person, names in HELD_OUT_TAKES.items():
        for name in names:
            (folder / f"{person}_letter_{name}.json").write_text(text)
    return folder


def test_held_out_round_draws_first_takes_and_skips_missing_letters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_held_out(tmp_path)
    takes = find_takes(tmp_path, ROUNDS[3].sources, held_out=True)
    assert [(t.person, t.letter, t.number, t.path.name) for t in takes] == [
        ("p4", "a", 1, "p4_letter_a_20261201-100000.json"),
        ("p4", "c", 1, "p4_letter_c_20261201-100100.json"),
        ("p6", "b", 1, "p6_letter_b_20261202-090000.json"),
    ]
    printed = capsys.readouterr().out
    assert "No take of k for p9; skipped" in printed
    assert "No take of j" not in printed and "No take of z" not in printed


def run_held_out(tmp_path: Path, *extra: str) -> tuple[Path, Path]:
    out, key = tmp_path / "review" / "drawings-heldout", tmp_path / "review" / "heldout-key"
    draw_takes.main(["--round", "3", "--datasets", str(tmp_path), "--out", str(out), "--key", str(key), *extra])
    return out, key


def test_held_out_round_keeps_the_key_apart_from_the_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_held_out(tmp_path)
    monkeypatch.setattr(draw_takes, "verdict_committed", lambda: True)
    monkeypatch.setattr(draw_takes.secrets, "randbits", lambda bits: 987654321)
    out, key = run_held_out(tmp_path)
    assert sorted(p.name for p in out.iterdir()) == ["item-101.png", "item-102.png", "item-103.png"]
    assert sorted(p.name for p in key.iterdir()) == ["items.csv", "seed.txt"]
    assert (key / "seed.txt").read_text() == "987654321\n"
    with (key / "items.csv").open() as f:
        rows = list(csv.DictReader(f))
    takes = shuffled(find_takes(tmp_path, ROUNDS[3].sources, held_out=True), 987654321)
    assert [(r["item"], r["person"], r["letter"], r["take"]) for r in rows] == [
        (f"item-{n}", t.person, t.letter, "1") for n, t in enumerate(takes, start=101)
    ]


def test_held_out_round_refuses_a_key_inside_the_image_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_held_out(tmp_path)
    monkeypatch.setattr(draw_takes, "verdict_committed", lambda: True)
    out = tmp_path / "drawings-heldout"
    with pytest.raises(SystemExit):
        draw_takes.main(["--round", "3", "--datasets", str(tmp_path), "--out", str(out), "--key", str(out / "key")])
    assert not out.exists()


def test_held_out_round_refuses_a_folder_already_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_held_out(tmp_path)
    monkeypatch.setattr(draw_takes, "verdict_committed", lambda: True)
    monkeypatch.setattr(draw_takes, "draw", lambda *args: None)
    run_held_out(tmp_path)
    with pytest.raises(SystemExit):
        run_held_out(tmp_path)


def test_held_out_round_refuses_until_the_verdict_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_held_out(tmp_path)
    monkeypatch.setattr(draw_takes, "verdict_committed", lambda: False)
    with pytest.raises(SystemExit, match="friends-retrain.md is not committed"):
        run_held_out(tmp_path)
    assert not (tmp_path / "review").exists()


def git(root: Path, *args: str) -> None:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args]
    subprocess.run(command, cwd=root, check=True, capture_output=True)


def test_verdict_committed_needs_the_results_file_in_git(tmp_path: Path) -> None:
    git(tmp_path, "init")
    assert not verdict_committed(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "friends-retrain.md").write_text("verdict")
    assert not verdict_committed(tmp_path)
    git(tmp_path, "add", "results/friends-retrain.md")
    git(tmp_path, "commit", "-m", "verdict")
    assert verdict_committed(tmp_path)


def test_held_out_items_cannot_be_confused_with_earlier_rounds() -> None:
    for number in (1, 2):
        chosen = ROUNDS[number]
        letters = sum(len(letters) for _, letters in chosen.sources.values())
        assert chosen.first_item + 2 * letters <= ROUNDS[3].first_item  # even if every letter had a second take
