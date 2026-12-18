"""Turn hand landmarks into model input, as set out in docs/features-spec.md (version 1.4).

The browser runs a TypeScript copy that must give the same numbers within 1e-4, so
each step follows the spec's wording and order closely. Step numbers match the spec.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np

Hand = Literal["right", "left"]


class TrackedHand(TypedDict):
    """One hand the tracker returned in a frame (docs/recording-format.md)."""

    handedness: str
    score: float
    # 21 [x, y, z] points: lists when read from JSON, an array when built from photo landmarks.
    landmarks: Sequence[Sequence[float]] | np.ndarray


class Frame(TypedDict):
    t: float
    hands: list[TrackedHand]


class VideoSize(TypedDict):
    width: int
    height: int


class Recording(TypedDict):
    """A capture-page recording, the fields read here (docs/recording-format.md lists the rest)."""

    signingHand: Hand
    video: VideoSize
    frames: list[Frame]

POINTS = 21
SHAPE = POINTS * 3
FEATURES = 2 * SHAPE + 3
FRAME_MS = 1000 / 30
COMPETITION_ASPECT = 0.5625
LONGEST_FILLED_GAP = 3
MIN_SCALE = 1e-6
PRESENT_FRAMES_PER_CHARACTER = 2


@dataclass
class Clip:
    """The spec's input once one hand is chosen per frame.

    points: (frames, 21, 3) float32, NaN on missing frames.
    times: milliseconds per frame (float64), or None when already 30 fps.
    aspect: frame width / height.
    """

    points: np.ndarray
    times: np.ndarray | None
    aspect: float
    hand: Hand


def choose_hand(hands: Sequence[TrackedHand], signing_hand: Hand) -> np.ndarray:
    """Step 1: one hand's (21, 3) points, or all NaN when no hand was returned."""
    if not hands:
        return np.full((POINTS, 3), np.nan, dtype=np.float32)
    label = signing_hand.capitalize()
    matching = [h for h in hands if h["handedness"] == label]
    # max keeps the first of equal scores, as the spec asks.
    chosen = max(matching, key=lambda h: h["score"]) if matching else hands[0]
    return np.asarray(chosen["landmarks"], dtype=np.float32).reshape(POINTS, 3)


def recording_clip(recording: Recording) -> Clip:
    """A capture-page recording (docs/recording-format.md) as the spec's input."""
    hand = recording["signingHand"]
    frames = recording["frames"]
    points = np.array([choose_hand(f["hands"], hand) for f in frames], dtype=np.float32)
    times = np.array([f["t"] for f in frames], dtype=np.float64)
    if (np.diff(times) <= 0).any():
        raise ValueError("frame times must increase")
    video = recording["video"]
    return Clip(
        points=points.reshape(len(frames), POINTS, 3),
        times=times,
        aspect=video["width"] / video["height"],
        hand=hand,
    )


def load_recording(path: Path) -> Clip:
    return recording_clip(json.loads(path.read_text()))


def competition_clip(points: np.ndarray, hand: Hand) -> Clip:
    """One clip from the extraction: (frames, 21, 3), NaN for missing, already 30 fps."""
    if points.ndim != 3 or points.shape[1:] != (POINTS, 3):
        raise ValueError(f"expected (frames, 21, 3), got {points.shape}")
    return Clip(points.astype(np.float32), None, COMPETITION_ASPECT, hand)


def present_frames(points: np.ndarray) -> np.ndarray:
    return ~np.isnan(points).any(axis=(1, 2))


def resample(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Step 2: put frames on a 30 fps grid starting at the first frame's time."""
    if len(times) == 0:
        return points
    present = present_frames(points)
    first, last = float(times[0]), float(times[-1])
    out = []
    k = 0
    # Built by repeated multiplication, not a count, so the "<= last" test matches the spec.
    while (t := first + k * FRAME_MS) <= last:
        b = int(np.searchsorted(times, t, side="left"))
        if times[b] == t:
            out.append(points[b])
        else:
            a = b - 1
            if present[a] and present[b]:
                weight = np.float32((t - times[a]) / (times[b] - times[a]))
                out.append(points[a] + weight * (points[b] - points[a]))
            else:
                out.append(points[a] if t - times[a] <= times[b] - t else points[b])
        k += 1
    return np.array(out, dtype=np.float32)


def trim(points: np.ndarray) -> np.ndarray:
    """Step 3: drop missing frames at both ends. Empty means the clip is invalid."""
    kept = np.flatnonzero(present_frames(points))
    if len(kept) == 0:
        return points[:0]
    return points[kept[0] : kept[-1] + 1]


def fill_gaps(points: np.ndarray) -> np.ndarray:
    """Step 4: fill runs of 1 to 3 missing frames between present frames."""
    points = points.copy()
    kept = np.flatnonzero(present_frames(points))
    for a, b in zip(kept[:-1], kept[1:]):
        if 1 < b - a <= LONGEST_FILLED_GAP + 1:
            for i in range(a + 1, b):
                weight = np.float32((i - a) / (b - a))
                points[i] = points[a] + weight * (points[b] - points[a])
    return points


def fix_aspect(points: np.ndarray, aspect: float) -> np.ndarray:
    """Step 5: x and z in units of the frame height."""
    return points * np.array([aspect, 1, aspect], dtype=np.float32)


def mirror(points: np.ndarray, hand: Hand) -> np.ndarray:
    """Step 6: make a left hand look like a right hand."""
    if hand == "right":
        return points
    return points * np.array([-1, 1, 1], dtype=np.float32)


def center_on_wrist(points: np.ndarray) -> np.ndarray:
    """Step 7."""
    return points - points[:, :1, :]


def hand_scale(points: np.ndarray, present: np.ndarray) -> np.float32:
    """Step 8's s: mean 2D distance from point 0 to point 9 over present frames."""
    offsets = points[present, 9, :2] - points[present, 0, :2]
    return np.float32(np.sqrt((offsets**2).sum(axis=1)).mean())


def wrist_path(points: np.ndarray, present: np.ndarray, scale: np.float32) -> np.ndarray:
    """Step 9: (frames, 2) wrist position around its mean, 0 on missing frames."""
    wrist = points[:, 0, :2]
    path = (wrist - wrist[present].mean(axis=0)) / scale
    return np.where(present[:, None], path, np.float32(0))


def velocity(shape: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Step 10: change since the previous frame, 0 unless both frames are present."""
    out = np.zeros_like(shape)
    both = present[1:] & present[:-1]
    out[1:][both] = shape[1:][both] - shape[:-1][both]
    return out


def assemble(
    shape: np.ndarray, moves: np.ndarray, path: np.ndarray, present: np.ndarray
) -> np.ndarray:
    """Step 11: (frames, 129) float32, all 0 on missing frames."""
    out = np.zeros((len(shape), FEATURES), dtype=np.float32)
    out[present, :SHAPE] = shape[present]
    out[:, SHAPE : 2 * SHAPE] = moves
    out[:, 2 * SHAPE : 2 * SHAPE + 2] = path
    out[:, -1] = present
    return out


def word_features(
    clip: Clip, augment: Callable[[np.ndarray], np.ndarray] | None = None
) -> np.ndarray | None:
    """Steps 2 to 11: (frames, 129) float32, or None when the clip is invalid.

    `augment` (training only, section 6) receives the points after step 6 and returns
    new points, NaN on missing frames. It may change the number of frames.
    """
    points = clip.points
    if clip.times is not None:
        points = resample(points, clip.times)
    points = trim(points)
    if len(points) == 0:
        return None
    points = fill_gaps(points)
    present = present_frames(points)
    points = mirror(fix_aspect(points, clip.aspect), clip.hand)
    if augment is not None:
        points = augment(points)
        present = present_frames(points)
        if not present.any():
            return None

    scale = hand_scale(points, present)
    if scale < MIN_SCALE:
        return None
    path = wrist_path(points, present, scale)
    shape = (center_on_wrist(points) / scale).reshape(len(points), SHAPE)
    shape[~present] = 0
    return assemble(shape, velocity(shape, present), path, present)


def keep_clip(features: np.ndarray | None, label: str) -> bool:
    """Section 3: valid, with at least 2 present frames per character (spaces removed)."""
    if features is None:
        return False
    characters = len(label.replace(" ", ""))
    return int(features[:, -1].sum()) >= PRESENT_FRAMES_PER_CHARACTER * characters


def load_character_map(path: Path) -> dict[str, int]:
    """The competition's character_to_prediction_index.json, checked for space at 0."""
    mapping: dict[str, int] = json.loads(path.read_text())
    if mapping.get(" ") != 0:
        raise ValueError("the character map must give space index 0")
    return mapping


def encode_label(label: str, character_map: Mapping[str, int]) -> list[int]:
    """Section 4: lowercase, spaces removed. Blank takes space's index 0."""
    text = label.lower().replace(" ", "")
    unknown = sorted(set(text) - set(character_map))
    if unknown:
        raise ValueError(f"characters missing from the map: {unknown}")
    return [character_map[c] for c in text]


def letter_features(clip: Clip) -> np.ndarray:
    """Section 5: (present frames, 63) float32, each frame scaled by its own 3D hand size.

    Frames with no hand, or with point 9 on top of the wrist, are skipped.
    """
    points = clip.points[present_frames(clip.points)]
    points = center_on_wrist(mirror(fix_aspect(points, clip.aspect), clip.hand))
    scales = np.sqrt((points[:, 9] ** 2).sum(axis=1))
    usable = scales >= MIN_SCALE
    return (points[usable] / scales[usable, None, None]).reshape(-1, SHAPE)
