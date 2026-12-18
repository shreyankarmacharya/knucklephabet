"""Write synthetic parity fixtures for align.py to tests/fixtures/align/.

Every case is made up from a fixed random seed or written by hand: none comes from competition
data or from anyone's recordings. Each file is one JSON object:

- name, covers (what the case is there to check);
- target (class indices, blank is 0) and log_probs (frames x classes);
- expected: null when the clip is too short, else path, spans ([start, end) per letter) and score.

Floats are written in full (Python's repr), so TypeScript reads back the exact same numbers.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from align import force_align, frames_needed

SEED = 17
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "align"
CLASSES = 8  # small, so the files stay small; one case uses the word model's 59


def random_log_probs(rng: np.random.Generator, frames: int, classes: int = CLASSES) -> np.ndarray:
    logits = rng.normal(size=(frames, classes)) * 3
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def whole_numbers(rng: np.random.Generator, frames: int, classes: int = CLASSES) -> np.ndarray:
    """Scores of -1, -2 or -3: sums of whole numbers are exact, so many paths tie exactly."""
    return -rng.integers(1, 4, size=(frames, classes)).astype(np.float64)


def cases(rng: np.random.Generator) -> list[tuple[str, list[str], list[int], np.ndarray]]:
    made: list[tuple[str, list[str], list[int], np.ndarray]] = []
    for i in range(12):
        # Letters 1 to 4 only, so doubles come up often.
        target = [int(x) for x in rng.integers(1, 5, size=int(rng.integers(1, 7)))]
        frames = frames_needed(target) + int(rng.integers(0, 16))
        made.append((f"random_{i:02d}", ["random"], target, random_log_probs(rng, frames)))

    moon = [2, 3, 3, 4]
    made.append(("double_exact_length", ["double", "exactly frames_needed"], moon, random_log_probs(rng, 5)))
    made.append(("double_too_short", ["double", "too short"], moon, random_log_probs(rng, 4)))
    made.append(("double_roomy", ["double"], moon, random_log_probs(rng, 20)))
    triple = [1, 5, 5, 5, 2]
    made.append(("triple_exact_length", ["triple", "exactly frames_needed"], triple, random_log_probs(rng, 7)))
    made.append(("triple_too_short", ["triple", "too short"], triple, random_log_probs(rng, 6)))
    made.append(("triple_roomy", ["triple"], triple, random_log_probs(rng, 25)))
    made.append(("two_doubles", ["double"], [3, 3, 6, 6], random_log_probs(rng, 18)))
    made.append(("one_letter_one_frame", ["one letter", "exactly frames_needed"], [4], random_log_probs(rng, 1)))
    made.append(("one_letter_long", ["one letter"], [4], random_log_probs(rng, 12)))
    made.append(("one_letter_no_frames", ["one letter", "too short"], [4], np.zeros((0, CLASSES))))
    made.append(("empty_target", ["empty target"], [], random_log_probs(rng, 4)))

    made.append(("ties_all_zero", ["ties"], [1, 2, 2, 3], np.zeros((9, CLASSES))))
    made.append(("ties_all_zero_one_letter", ["ties", "one letter"], [5], np.zeros((4, CLASSES))))
    for i in range(4):
        target = [int(x) for x in rng.integers(1, 4, size=int(rng.integers(2, 6)))]
        frames = frames_needed(target) + int(rng.integers(0, 10))
        made.append((f"ties_whole_{i}", ["ties"], target, whole_numbers(rng, frames)))
    # The last letter and the final blank score the same, so the end must pick the blank.
    end_tie = np.full((5, CLASSES), -5.0)
    end_tie[:3, 1] = -1.0
    end_tie[3:, 2] = -1.0
    end_tie[4, 0] = -1.0
    made.append(("ties_at_the_end", ["ties", "end tie"], [1, 2], end_tie))
    # Reaching B at frame 2 through the blank (A _ B) or by skipping it (A A B) scores the same:
    # advance must beat skip.
    advance_or_skip = np.full((3, CLASSES), -5.0)
    advance_or_skip[0, 1] = 0.0
    advance_or_skip[1, [0, 1]] = -1.0
    advance_or_skip[2, 2] = 0.0
    made.append(("ties_advance_or_skip", ["ties", "advance beats skip"], [1, 2], advance_or_skip))

    word = [8, 15, 15, 11]  # four letters with a double, over the word model's 59 classes
    made.append(("word_model_classes", ["double", "59 classes"], word, random_log_probs(rng, 30, 59)))
    return made


def build(name: str, covers: list[str], target: list[int], log_probs: np.ndarray) -> dict[str, Any]:
    alignment = force_align(log_probs, target)
    expected = None
    if alignment is not None:
        expected = {
            "path": alignment.path,
            "spans": [list(span) for span in alignment.spans],
            "score": alignment.score,
        }
    return {
        "name": name,
        "covers": covers,
        "target": target,
        "log_probs": log_probs.tolist(),
        "expected": expected,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for name, covers, target, log_probs in cases(rng):
        fixture = build(name, covers, target, log_probs)
        (args.out / f"{name}.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        result = "too short" if fixture["expected"] is None else f"score {fixture['expected']['score']:.3f}"
        print(f"{name}: {len(log_probs)} frames, target {target}, {result}")


if __name__ == "__main__":
    main()
