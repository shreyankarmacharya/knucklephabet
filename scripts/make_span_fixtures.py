"""Write synthetic parity fixtures for span_check.py to tests/fixtures/span_check/.

Every case is made up from a fixed random seed: none comes from anyone's recordings (rule 7.B).
The letter model is a small made-up linear softmax (weights in the file), so the test needs no
checkpoint. Each file is one JSON object:

- name, covers, hand, aspect, word, spans (frames [start, end) of the timeline, one per letter);
- timeline: frames x 21 x 3, null for a missing frame;
- model: w (63 x 24) and b (24): probabilities are softmax(shape @ w + b);
- expected: one entry per letter, null when no frame of its span had a usable hand, else
  frames (usable frames), read, target_probability and flagged (span_check.check_spans).

Floats are written in full, so TypeScript reads back the exact same numbers.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from features import Clip, Hand, letter_features
from lab.fixtures import hand_track
from lab.training import LETTERS
from span_check import check_spans

SEED = 31
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "span_check"
SHAPE = 63
MIN_GAP = 0.02  # between the top two mean probabilities, so float32 against float64 cannot flip a read


def made_up_model(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return rng.normal(0, 0.6, (SHAPE, len(LETTERS))), rng.normal(0, 0.3, len(LETTERS))


def predictor(w: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    def predict(shapes: np.ndarray) -> np.ndarray:
        logits = shapes.astype(np.float64) @ w + b
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    return predict


def clear_read(predict: Callable[[np.ndarray], np.ndarray], timeline: np.ndarray, span: tuple[int, int], aspect: float, hand: Hand) -> bool:
    mean = np.sort(predict(letter_features(Clip(timeline[span[0] : span[1]], None, aspect, hand))).mean(axis=0))
    return bool(mean[-1] - mean[-2] > MIN_GAP)


def build(
    rng: np.random.Generator,
    name: str,
    covers: list[str],
    hand: Hand,
    timeline: np.ndarray,
    spans: list[tuple[int, int]],
    wrong: set[int],
) -> dict[str, Any]:
    """Letters 'wrong' are given a target the model does not read; the others the one it reads."""
    aspect = 0.5625
    timeline = timeline.astype(np.float32)  # as the browser and features.py hold it
    while True:
        w, b = made_up_model(rng)
        predict = predictor(w, b)
        word = "".join(LETTERS[int(rng.integers(len(LETTERS)))] for _ in spans)
        letters = []
        for k, reading in enumerate(check_spans(predict, timeline, spans, word, aspect, hand)):
            if reading is None:
                letters.append(word[k])
            elif k in wrong:
                letters.append(next(c for c in LETTERS if c != reading.read))
            else:
                letters.append(reading.read)
        word = "".join(letters)
        readings = check_spans(predict, timeline, spans, word, aspect, hand)
        if all(clear_read(predict, timeline, s, aspect, hand) for s, r in zip(spans, readings) if r is not None):
            break
    return {
        "name": name,
        "covers": covers,
        "hand": hand,
        "aspect": aspect,
        "word": word,
        "spans": [list(s) for s in spans],
        "timeline": [None if np.isnan(f).any() else f.tolist() for f in timeline],
        "model": {"w": w.tolist(), "b": b.tolist()},
        "expected": [
            None
            if r is None
            else {
                "frames": r.frames,
                "read": r.read,
                "target_probability": r.target_probability,
                "flagged": r.flagged,
            }
            for r in readings
        ],
    }


def cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    track = hand_track(rng, 24)
    out.append(build(rng, "clean_right", ["right hand", "all letters read as the target"], "right", track,
                     [(0, 8), (8, 16), (16, 24)], set()))
    out.append(build(rng, "flagged_left", ["left hand mirrored", "some letters flagged"], "left", hand_track(rng, 24),
                     [(0, 6), (6, 14), (14, 24)], {1}))

    gaps = hand_track(rng, 20)
    gaps[3:6] = np.nan
    gaps[12] = np.nan
    out.append(build(rng, "missing_frames", ["frames without a hand are skipped, not read"], "right", gaps,
                     [(0, 7), (7, 14), (14, 20)], {0, 2}))

    empty = hand_track(rng, 18)
    empty[6:12] = np.nan
    out.append(build(rng, "span_without_hand", ["a span with no usable frame is not checked"], "right", empty,
                     [(0, 6), (6, 12), (12, 18)], {2}))

    out.append(build(rng, "one_frame_spans", ["spans of one frame, as the aligner often gives"], "right",
                     hand_track(rng, 5), [(0, 1), (1, 2), (2, 3), (3, 5)], {1, 3}))

    flat = hand_track(rng, 10)
    flat[2:4, 9] = flat[2:4, 0]  # point 9 on the wrist: no hand size, so skipped
    out.append(build(rng, "zero_scale_frames", ["frames with point 9 on the wrist are skipped"], "right", flat,
                     [(0, 5), (5, 10)], set()))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for fixture in cases(np.random.default_rng(SEED)):
        (args.out / f"{fixture['name']}.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        flags = ["-" if e is None else ("check" if e["flagged"] else "ok") for e in fixture["expected"]]
        print(f"{fixture['name']}: word {fixture['word']}, {flags}")


if __name__ == "__main__":
    main()
