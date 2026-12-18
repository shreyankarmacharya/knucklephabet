"""Write synthetic parity fixtures for margins.py to tests/fixtures/margins/.

Every case is made up from a fixed random seed or written by hand: none comes from competition
data or from anyone's recordings. Each file is one JSON object:

- name, covers (what the case is there to check);
- target, letters (the rivals allowed) and threshold;
- log_probs (frames x classes, blank is 0);
- expected: null when the clip is too short, else scores (span, mean, best and the with-blank
  margins of each letter, as margins.score_letters gives them) and flags (flag_letters).

Floats are written in full (Python's repr), so TypeScript reads back the exact same numbers.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from align import frames_needed
from margins import LetterScore, Margin, flag_letters, score_letters

SEED = 23
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "margins"
CLASSES = 8
LETTERS = list(range(1, CLASSES))
THRESHOLD = -1.27
WORD_LETTERS = list(range(32, 58))  # a to z in the word model's 59 classes


def random_log_probs(rng: np.random.Generator, frames: int, classes: int = CLASSES) -> np.ndarray:
    logits = rng.normal(size=(frames, classes)) * 3
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def whole_numbers(rng: np.random.Generator, frames: int, classes: int = CLASSES) -> np.ndarray:
    """Scores of -1, -2 or -3: averages tie exactly, so the first rival must win."""
    return -rng.integers(1, 4, size=(frames, classes)).astype(np.float64)


Case = tuple[str, list[str], list[int], list[int], np.ndarray]


def cases(rng: np.random.Generator) -> list[Case]:
    made: list[Case] = []
    for i in range(10):
        # Letters 1 to 4 only, so doubles come up often; rivals are 1 to 7.
        target = [int(x) for x in rng.integers(1, 5, size=int(rng.integers(1, 7)))]
        frames = frames_needed(target) + int(rng.integers(0, 16))
        made.append((f"random_{i:02d}", ["random"], target, LETTERS, random_log_probs(rng, frames)))

    made.append(("double", ["double", "with blank"], [2, 3, 3, 4], LETTERS, random_log_probs(rng, 20)))
    made.append(("triple", ["double", "with blank"], [1, 5, 5, 5, 2], LETTERS, random_log_probs(rng, 25)))
    made.append(("too_short", ["too short"], [2, 3, 3, 4], LETTERS, random_log_probs(rng, 4)))
    made.append(("one_frame_spans", ["one frame per letter"], [1, 2, 3], LETTERS, random_log_probs(rng, 3)))
    made.append(("few_rivals", ["rivals"], [1, 2, 1], [1, 2, 6], random_log_probs(rng, 12)))

    # Blank is far ahead everywhere: it must still never be the rival, except in the with-blank margins.
    blank_heavy = random_log_probs(rng, 10)
    blank_heavy[:, 0] += 8
    blank_heavy -= np.log(np.exp(blank_heavy).sum(axis=1, keepdims=True))
    made.append(("blank_heavy", ["rivals", "double", "with blank"], [3, 3], LETTERS, blank_heavy))

    for i in range(4):
        target = [int(x) for x in rng.integers(1, 4, size=int(rng.integers(2, 6)))]
        frames = frames_needed(target) + int(rng.integers(0, 10))
        made.append((f"ties_whole_{i}", ["ties"], target, LETTERS, whole_numbers(rng, frames)))
    made.append(("ties_all_zero", ["ties", "double"], [1, 2, 2], LETTERS, np.zeros((7, CLASSES))))

    # m o o n over the word model's 59 classes, rivals a to z.
    moon = [44, 46, 46, 45]
    made.append(("word_model_classes", ["double", "59 classes"], moon, WORD_LETTERS, random_log_probs(rng, 30, 59)))
    return made


def margin(m: Margin | None) -> dict[str, Any] | None:
    return None if m is None else {"value": m.value, "rival": m.rival}


def score(s: LetterScore) -> dict[str, Any]:
    return {
        "target": s.target,
        "span": list(s.span),
        "mean": margin(s.mean),
        "best": margin(s.best),
        "mean_with_blank": margin(s.mean_with_blank),
        "best_with_blank": margin(s.best_with_blank),
    }


def build(name: str, covers: list[str], target: list[int], letters: list[int], log_probs: np.ndarray) -> dict[str, Any]:
    scores = score_letters(log_probs, target, letters)
    expected = None
    if scores is not None:
        expected = {"scores": [score(s) for s in scores], "flags": flag_letters(scores, THRESHOLD)}
    return {
        "name": name,
        "covers": covers,
        "target": target,
        "letters": letters,
        "threshold": THRESHOLD,
        "log_probs": log_probs.tolist(),
        "expected": expected,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for name, covers, target, letters, log_probs in cases(rng):
        fixture = build(name, covers, target, letters, log_probs)
        (args.out / f"{name}.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        expected = fixture["expected"]
        result = "too short" if expected is None else f"flags {expected['flags']}"
        print(f"{name}: {len(log_probs)} frames, target {target}, {result}")


if __name__ == "__main__":
    main()
