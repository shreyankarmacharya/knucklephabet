"""Pick the clearest frame of one letter from p1's recordings, for the privacy page's "what the letter model sees" picture.

Every p1 take of a few clear letters is read frame by frame by the shipped letters.onnx. The frame the model is surest
of wins, with L or W preferred when within a percentage point of the best. Only its 21 points are kept (rounded, mirrored
like the site's camera preview, scaled to fit a box), never the take, its file name or its time.

    uv run python scripts/privacy_hand_shape.py [recordings folder]

Writes public-site/src/assets/hand-shape.json and prints which take and frame it came from. The recordings stay outside
the repository (docs/recording-format.md).
"""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import Clip, TrackedHand, letter_features, load_recording
from lab.takes import onnx_predictor
from lab.training import LETTERS, NAME, RECORDINGS, ROOT, SETTLE_MS, is_varied, load_exclusions

LETTERS_TO_TRY = "lwbyv"
PREFERRED = "lw"
PREFERRED_MARGIN = 0.01
MODEL = ROOT / "public-site" / "public" / "models" / "letters.onnx"
OUT = ROOT / "public-site" / "src" / "assets" / "hand-shape.json"
BOX = 0.05  # empty space kept around the hand, as a share of its longer side

Predict = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Frame:
    letter: str
    file: str
    index: int  # in the take's own frame list
    time_ms: float
    probability: float
    score: float  # the tracker's confidence in the hand, to break ties
    points: np.ndarray  # (21, 3), as recorded
    aspect: float


def take_frames(path: Path, spans: Sequence[tuple[float, float]], predict: Predict) -> list[Frame]:
    """Every frame of one take that training would have used, with the probability of the take's own letter."""
    match = NAME.fullmatch(path.name)
    if match is None or match[2] not in LETTERS:
        return []
    letter, stamp = match[2], match[3]
    recording = json.loads(path.read_text())
    clip = load_recording(path)
    assert clip.times is not None
    keep = [
        i
        for i, t in enumerate(clip.times)
        if not any(start <= t <= end for start, end in spans) and (is_varied(match[1], stamp) or t >= SETTLE_MS)
    ]
    rows: list[int] = []
    features: list[np.ndarray] = []
    for i in keep:
        one = letter_features(Clip(clip.points[i : i + 1], clip.times[i : i + 1], clip.aspect, clip.hand))
        if len(one):
            rows.append(i)
            features.append(one[0])
    if not rows:
        return []
    probs = predict(np.stack(features))[:, LETTERS.index(letter)]
    frames = recording["frames"]
    return [
        Frame(letter, path.name, i, float(clip.times[i]), float(p), best_hand(frames[i]["hands"], clip.hand), clip.points[i], clip.aspect)
        for i, p in zip(rows, probs)
    ]


def best_hand(hands: Sequence[TrackedHand], signing_hand: str) -> float:
    label = signing_hand.capitalize()
    return max((float(h["score"]) for h in hands if h["handedness"] == label), default=0.0)


def choose(frames: Sequence[Frame]) -> Frame:
    """The surest frame; a preferred letter wins if it is within the margin of it."""
    if not frames:
        raise ValueError("no frames to choose from")
    best = max(frames, key=lambda f: (f.probability, f.score))
    near = [f for f in frames if f.letter in PREFERRED and f.probability >= best.probability - PREFERRED_MARGIN]
    return max(near, key=lambda f: (f.probability, f.score)) if near else best


def display_points(points: np.ndarray, aspect: float) -> list[list[float]]:
    """x, y as the signer sees the camera preview: mirrored, true proportions, y down, centred in a unit box."""
    xy = np.stack([(1.0 - points[:, 0]) * aspect, points[:, 1]], axis=1).astype(np.float64)
    xy -= xy.min(axis=0)
    size = xy.max(axis=0)
    scale = (1 - 2 * BOX) / size.max()
    xy = xy * scale + (1 - size * scale) / 2
    return [[round(float(x), 3), round(float(y), 3)] for x, y in xy]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, default=RECORDINGS)
    args = parser.parse_args(argv)
    predict = onnx_predictor(MODEL)
    exclusions = load_exclusions(args.folder / "exclusions.csv")
    frames: list[Frame] = []
    for letter in LETTERS_TO_TRY:
        for path in sorted(args.folder.glob(f"p1_letter_{letter}_*.json")):
            frames += take_frames(path, exclusions.get(path.name, []), predict)
    chosen = choose(frames)
    OUT.write_text(json.dumps({"letter": chosen.letter, "points": display_points(chosen.points, chosen.aspect)}) + "\n")
    print(f"letter {chosen.letter.upper()}, take {chosen.file}, frame {chosen.index} at {chosen.time_ms:.0f} ms, probability {chosen.probability:.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
