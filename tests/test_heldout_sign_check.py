import csv
from pathlib import Path

import numpy as np

from heldout_sign_check import scores, wrong_letters
from lab.takes import TakeReading
from lab.training import LETTERS


def reading(letter: str, right: int, frames: int = 10) -> TakeReading:
    index = LETTERS.index(letter)
    predicted = np.array([index] * right + [(index + 1) % len(LETTERS)] * (frames - right))
    return TakeReading(index, predicted, predicted)


def write(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_wrong_letters_joins_the_key_and_keeps_only_wrong(tmp_path: Path) -> None:
    key = write(tmp_path / "items.csv", ["item", "person", "letter", "take"],
                [["item-101", "p4", "q", "1"], ["item-102", "p9", "q", "1"], ["item-103", "p4", "a", "1"]])
    verdicts = write(tmp_path / "v.csv", ["item", "letter", "verdict"],
                     [["item-101", "q", "wrong"], ["item-102", "q", "borderline"], ["item-103", "a", "wrong"]])
    assert wrong_letters(verdicts, key) == {"p4": {"q", "a"}}


def test_a_wrong_take_is_left_out_of_the_second_score() -> None:
    readings = [reading("a", 10), reading("q", 2)]
    assert scores(readings, {"q"}) == (0.6, 1.0)
    assert scores(readings, set()) == (0.6, 0.6)
