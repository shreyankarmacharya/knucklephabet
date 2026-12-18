from pathlib import Path

import numpy as np
import pytest

import new_person
from lab.takes import TakeReading, accuracy, confusions, letter_accuracy
from lab.training import LETTERS
from letters_in_words import WordLetter
from new_person import read_word_letters
from test_train_letters import write_take


def test_a_person_with_only_letter_takes_gets_a_letters_only_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_a(x: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(x), len(LETTERS)))
        probs[:, 0] = 1.0
        return probs

    monkeypatch.setattr(new_person, "onnx_predictor", lambda path: always_a)
    write_take(tmp_path, "p4_letter_a_20261210-120000.json")
    write_take(tmp_path, "p4_letter_b_20261210-120100.json")
    out = tmp_path / "report.md"
    new_person.main(["--person", "p4", "--model", "m=unused.onnx", "--data", str(tmp_path), "--out", str(out)])
    report = out.read_text()
    assert "- Words: none recorded" in report
    assert "## Letter takes under the shipped models" in report
    assert "| m | 50.0% (75/150) |" in report
    assert "## Words" not in report
    assert "## Letters inside the words" not in report


def test_accuracy_counts_frames_per_frame_and_smoothed() -> None:
    readings = [
        TakeReading(0, np.array([0, 0, 1, 0]), np.array([0, 0, 0, 0])),
        TakeReading(1, np.array([1, 2]), np.array([2, 2])),
    ]
    assert accuracy(readings) == (4, 6)
    assert accuracy(readings, smoothed=True) == (4, 6)
    assert letter_accuracy(readings) == {0: 0.75, 1: 0.5}
    assert letter_accuracy(readings, smoothed=True) == {0: 1.0, 1: 0.0}
    assert confusions(readings) == {(0, 1): 1, (1, 2): 1}


def test_word_letters_keep_their_position_when_j_is_skipped() -> None:
    def frames(letter: str) -> np.ndarray:
        return np.zeros((2, 63), dtype=np.float32) + LETTERS.find(letter)

    def predict(x: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(x), len(LETTERS)))
        probs[np.arange(len(x)), x[:, 0].astype(int)] = 1.0
        return probs

    found = [WordLetter("jam", "j", frames("a")), WordLetter("jam", "a", frames("a")), WordLetter("jam", "m", frames("n"))]
    readings = read_word_letters(found, predict)
    assert [(r.position, r.letter, r.read, r.target_probability) for r in readings] == [(1, "a", "a", 1.0), (2, "m", "n", 0.0)]
