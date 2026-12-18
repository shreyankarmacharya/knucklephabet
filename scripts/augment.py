"""Training augmentation, docs/features-spec.md section 6 (version 1.3).

Each step takes (frames, 21, 3) float32 points, NaN on missing frames, and returns
new points. Random values come from the caller's seeded generator.
"""

import numpy as np

from features import (
    FRAME_MS,
    Clip,
    competition_clip,
    hand_scale,
    present_frames,
    resample,
    word_features,
)

MAX_DEGREES = 15.0
X_STRETCH = (0.9, 1.1)
JITTER = 0.01
TIME_STRETCH = (0.8, 1.25)
DROP_SHARE = 0.1


def rotate(points: np.ndarray, degrees: float) -> np.ndarray:
    """Turn every frame's hand around its own wrist, in the x-y plane."""
    angle = np.deg2rad(degrees)
    cos, sin = np.float32(np.cos(angle)), np.float32(np.sin(angle))
    wrist = points[:, :1, :2]
    x, y = (points[..., :2] - wrist).transpose(2, 0, 1)
    out = points.copy()
    out[..., 0] = wrist[..., 0] + cos * x - sin * y
    out[..., 1] = wrist[..., 1] + sin * x + cos * y
    return out


def stretch_x(points: np.ndarray, factor: float) -> np.ndarray:
    return points * np.array([factor, 1, 1], dtype=np.float32)


def jitter(points: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian noise on every coordinate, sized as a share of the clip's hand size s."""
    present = present_frames(points)
    if not present.any():
        return points
    sigma = share * float(hand_scale(points, present))
    return points + rng.normal(0, sigma, size=points.shape).astype(np.float32)


def stretch_time(points: np.ndarray, factor: float) -> np.ndarray:
    """Play the clip `factor` times as long (above 1 is slower), with the step 2 rule."""
    times = np.arange(len(points), dtype=np.float64) * (FRAME_MS * factor)
    return resample(points, times)


def drop_frames(points: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Mark each frame missing with probability `share`."""
    out = points.copy()
    out[rng.random(len(points)) < share] = np.nan
    return out


def augment_timing(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """First stage, on the 30 fps clip before step 3: time stretch, then frame drops."""
    points = stretch_time(points, rng.uniform(*TIME_STRETCH))
    return drop_frames(points, DROP_SHARE, rng)


def augment_shape(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Second stage, after step 6: rotation, x stretch, then jitter."""
    points = rotate(points, rng.uniform(-MAX_DEGREES, MAX_DEGREES))
    points = stretch_x(points, rng.uniform(*X_STRETCH))
    return jitter(points, JITTER, rng)


def augmented_features(clip: Clip, rng: np.random.Generator) -> np.ndarray | None:
    """Word features of a competition clip with both augmentation stages applied."""
    if clip.times is not None:
        raise ValueError("expected a 30 fps competition clip")
    timed = competition_clip(augment_timing(clip.points, rng), clip.hand)
    return word_features(timed, lambda points: augment_shape(points, rng))
