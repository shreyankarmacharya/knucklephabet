import json
from pathlib import Path

import numpy as np
import pytest

from lab.training import LETTERS
from make_span_fixtures import predictor
from span_check import check_spans, read_span

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "span_check").glob("*.json"))


def probabilities(*letters: str) -> np.ndarray:
    """One confident frame for each letter given."""
    rows = np.full((len(letters), len(LETTERS)), 0.01)
    for i, letter in enumerate(letters):
        rows[i, LETTERS.index(letter)] = 1.0
    return rows / rows.sum(axis=1, keepdims=True)


def test_a_span_read_as_the_target_is_not_flagged() -> None:
    reading = read_span(probabilities("t", "t", "t"), "t")
    assert reading is not None
    assert (reading.read, reading.flagged, reading.frames) == ("t", False, 3)


def test_a_span_read_as_another_letter_is_flagged_with_the_target_probability() -> None:
    reading = read_span(probabilities("s", "s"), "t")
    assert reading is not None
    assert reading.read == "s"
    assert reading.flagged
    assert reading.target_probability == pytest.approx(0.01 / 1.23)


def test_the_mean_over_the_span_decides_not_the_last_frame() -> None:
    reading = read_span(probabilities("t", "t", "s"), "t")
    assert reading is not None
    assert not reading.flagged


def test_a_span_with_no_frames_is_not_checked() -> None:
    assert read_span(np.empty((0, len(LETTERS))), "t") is None


def test_the_fixtures_exist() -> None:
    assert len(FIXTURES) >= 6


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_fixture_is_what_check_spans_gives(path: Path) -> None:
    fixture = json.loads(path.read_text())
    timeline = np.array(
        [np.full((21, 3), np.nan) if f is None else f for f in fixture["timeline"]], dtype=np.float32
    )
    model = fixture["model"]
    got = check_spans(
        predictor(np.array(model["w"]), np.array(model["b"])),
        timeline,
        [tuple(s) for s in fixture["spans"]],
        fixture["word"],
        fixture["aspect"],
        fixture["hand"],
    )
    assert len(got) == len(fixture["expected"])
    for reading, want in zip(got, fixture["expected"]):
        if want is None:
            assert reading is None
            continue
        assert reading is not None
        assert (reading.frames, reading.read, reading.flagged) == (want["frames"], want["read"], want["flagged"])
        assert reading.target_probability == pytest.approx(want["target_probability"], abs=1e-9)
