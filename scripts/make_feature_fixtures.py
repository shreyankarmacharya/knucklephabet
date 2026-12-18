"""Write synthetic parity fixtures for features.py to tests/fixtures/features/.

Every clip is made up from a fixed random seed: none comes from competition data (rule
7.B) or from anyone's recordings. Each file is one JSON object:

- name, covers (the spec section 7 edge cases it exercises), label;
- input: either "recording" (a capture-page recording, docs/recording-format.md) or
  "competition" ({"hand", "points"}: frames x 21 x [x, y, z], null where NaN);
- expected: "word" (word_features rows, or null when invalid), "keep" (keep_clip with
  the label) and, for recordings, "letter" (letter_features rows).

Floats are written with 9 significant digits, enough to give back the exact float32.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from features import (
    FRAME_MS,
    Hand,
    competition_clip,
    keep_clip,
    letter_features,
    recording_clip,
    word_features,
)
from lab.fixtures import float32_list, hand_track

SEED = 7
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "features"
TRACKER = {
    "package": "@mediapipe/tasks-vision",
    "version": "1.3.0",
    "model": "hand_landmarker.task float16",
    "numHands": 2,
}


def hand_entry(points: np.ndarray, handedness: str, score: float = 0.95) -> dict[str, Any]:
    return {"handedness": handedness, "score": score, "landmarks": points.tolist()}


def recording(
    hand: Hand, label: str, size: tuple[int, int], frames: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "version": 1,
        "kind": "word",
        "label": label,
        "person": "p0",
        "signingHand": hand,
        "video": {"width": size[0], "height": size[1]},
        "tracker": TRACKER,
        "recordedAt": "2026-12-08T00:00:00.000Z",
        "frames": frames,
    }


def right_uneven(rng: np.random.Generator) -> dict[str, Any]:
    steps = rng.choice([33.4, 41.7, 45.1, 47.9], size=40)
    steps[17] = 66.6
    times = np.concatenate([[0.0], np.cumsum(steps)])
    # Move one frame exactly onto the 30 fps grid (neighbours are over 66 ms apart).
    times[25] = (int(times[24] // FRAME_MS) + 1) * FRAME_MS
    assert times[24] < times[25] < times[26]
    points = hand_track(rng, len(times))
    frames = [
        {"t": float(t), "hands": [] if i < 2 or i == len(times) - 1 else [hand_entry(p, "Right")]}
        for i, (t, p) in enumerate(zip(times, points))
    ]
    return {
        "covers": ["uneven timestamps", "66 ms jump", "frame time on the grid", "missing at both ends"],
        "label": "cat",
        "recording": recording("right", "cat", (1280, 720), frames),
    }


def left_two_hands(rng: np.random.Generator) -> dict[str, Any]:
    times = np.round(np.cumsum(rng.uniform(38, 46, size=30)) - 40, 3)
    times[0] = 0
    signing = hand_track(rng, len(times))
    other = hand_track(rng, len(times))
    other[..., 0] -= 0.3
    frames = []
    for i, t in enumerate(times):
        hands = [hand_entry(signing[i], "Left")]
        if i in (4, 5, 6):  # the signing hand comes second and must still win
            hands = [hand_entry(other[i], "Right"), hand_entry(signing[i], "Left")]
        elif i == 10:  # neither label matches, so the first hand is used
            hands = [hand_entry(signing[i], "Right"), hand_entry(other[i], "Right")]
        elif i == 12:  # a single hand is used whatever its label
            hands = [hand_entry(signing[i], "Right")]
        frames.append({"t": float(t), "hands": hands})
    return {
        "covers": ["left hand", "two hands in one frame"],
        "label": "dog",
        "recording": recording("left", "dog", (640, 480), frames),
    }


def grid_gaps(rng: np.random.Generator) -> dict[str, Any]:
    count = 24
    points = hand_track(rng, count)
    missing = {0, 1, 6, 7, 8, 13, 14, 15, 16, 22, 23}
    frames = [
        {"t": k * FRAME_MS, "hands": [] if k in missing else [hand_entry(points[k], "Right")]}
        for k in range(count)
    ]
    return {
        "covers": [
            "gap of 3 filled",
            "gap of 4 not filled",
            "missing at both ends",
            "frame time on the grid",
        ],
        "label": "abcd",
        "recording": recording("right", "abcd", (1280, 720), frames),
    }


def competition_left(rng: np.random.Generator) -> dict[str, Any]:
    points = hand_track(rng, 30).astype(np.float16).astype(np.float64)
    points[[0, 8, 9, 15, 16, 17, 18, 28, 29]] = np.nan
    points[10, 4, 1] = np.nan  # one missing number makes the whole frame missing
    return {
        "covers": ["left hand", "gap of 3 filled", "gap of 4 not filled", "missing at both ends"],
        "label": "hello world",
        "competition": {"hand": "left", "points": points},
    }


def no_hand(rng: np.random.Generator) -> dict[str, Any]:
    frames = [{"t": round(i * 41.7, 1), "hands": []} for i in range(6)]
    return {
        "covers": ["invalid clip"],
        "label": "a",
        "recording": recording("right", "a", (1280, 720), frames),
    }


def zero_scale(rng: np.random.Generator) -> dict[str, Any]:
    points = hand_track(rng, 8)
    points[:, 9] = points[:, 0]
    return {
        "covers": ["invalid clip"],
        "label": "b",
        "competition": {"hand": "right", "points": points},
    }


def one_frame(rng: np.random.Generator) -> dict[str, Any]:
    points = hand_track(rng, 1)
    frames = [{"t": 0, "hands": [hand_entry(points[0], "Right")]}]
    return {
        "covers": ["single frame"],
        "label": "i",
        "recording": recording("right", "i", (720, 1280), frames),
    }


def duplicate_hand(rng: np.random.Generator) -> dict[str, Any]:
    """Two overlapping copies of one hand, both labelled Right, as MediaPipe sometimes returns."""
    times = np.round(np.cumsum(rng.uniform(38, 46, size=20)) - 40, 3)
    times[0] = 0
    signing = hand_track(rng, len(times))
    copy = signing + rng.normal(0, 0.01, signing.shape)
    other = hand_track(rng, len(times))
    other[..., 0] -= 0.3
    frames = []
    for i, t in enumerate(times):
        hands = [hand_entry(signing[i], "Right")]
        if i in (3, 4, 5):  # the weaker copy comes first and must lose
            hands = [hand_entry(copy[i], "Right", 0.62), hand_entry(signing[i], "Right", 0.97)]
        elif i == 8:  # the stronger copy comes first and must win
            hands = [hand_entry(signing[i], "Right", 0.9), hand_entry(copy[i], "Right", 0.6)]
        elif i == 11:  # equal scores: the first is used
            hands = [hand_entry(signing[i], "Right", 0.8), hand_entry(copy[i], "Right", 0.8)]
        elif i == 14:  # a stronger hand with the wrong label never wins
            hands = [hand_entry(other[i], "Left", 0.99), hand_entry(signing[i], "Right", 0.5)]
        frames.append({"t": float(t), "hands": hands})
    return {
        "covers": ["two hands in one frame", "duplicate hand"],
        "label": "hi",
        "recording": recording("right", "hi", (1280, 720), frames),
    }


FIXTURES: dict[str, Callable[[np.random.Generator], dict[str, Any]]] = {
    "recording_right_uneven": right_uneven,
    "recording_left_two_hands": left_two_hands,
    "recording_grid_gaps": grid_gaps,
    "competition_left_gaps": competition_left,
    "recording_invalid_no_hand": no_hand,
    "competition_invalid_zero_scale": zero_scale,
    "recording_one_frame": one_frame,
    "recording_duplicate_hand": duplicate_hand,
}


def build(name: str, made: dict[str, Any]) -> dict[str, Any]:
    if "recording" in made:
        clip = recording_clip(made["recording"])
        source = {"recording": made["recording"]}
    else:
        competition = made["competition"]
        points = np.asarray(competition["points"], dtype=np.float64)
        clip = competition_clip(points, competition["hand"])
        nulls = [[[None if np.isnan(v) else float(v) for v in p] for p in f] for f in points]
        source = {"competition": {"hand": competition["hand"], "points": nulls}}

    word = word_features(clip)
    expected: dict[str, Any] = {
        "word": None if word is None else float32_list(word),
        "keep": keep_clip(word, made["label"]),
    }
    if "recording" in made:
        expected["letter"] = float32_list(letter_features(clip))
    return {
        "name": name,
        "covers": made["covers"],
        "label": made["label"],
        "input": source,
        "expected": expected,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for name, make in FIXTURES.items():
        fixture = build(name, make(rng))
        (args.out / f"{name}.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        print(f"{name}: {'invalid' if fixture['expected']['word'] is None else len(fixture['expected']['word'])} frames")


if __name__ == "__main__":
    main()
