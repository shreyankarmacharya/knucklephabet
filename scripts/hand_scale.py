"""Measure how often the 2D hand size of features-spec section 5 collapses, and compare fixes.

Section 5 (the single-letter model) divides each frame by its own flat (x, y) distance from
the wrist to point 9. When the hand points at the camera that distance shrinks towards 0
and the features blow up. This script measures how often that happens on our own
recordings and on the local competition subset, and scores three candidate fixes.

Writes numbers only to results/hand-scale.md. Run: uv run python scripts/hand_scale.py
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features import (
    MIN_SCALE,
    POINTS,
    SHAPE,
    Clip,
    Recording,
    center_on_wrist,
    competition_clip,
    fix_aspect,
    hand_scale,
    mirror,
    present_frames,
    recording_clip,
    word_features,
)

RECORDINGS = Path("~/Datasets/own-recordings").expanduser()
EXTRACT = Path("~/Datasets/asl-fingerspelling/extract").expanduser()
RESULTS = Path(__file__).resolve().parent.parent / "results" / "hand-scale.md"

# Frame heights. Below the 1st percentile of competition 2D sizes (0.069) but above most
# collapsed frames; chosen by looking at the competition subset, see the results file.
FLOOR = 0.05
TOLERANCE = 1e-4
# The fingertips reach about 2 hand sizes from the wrist, so a feature above this is a blow-up.
BLOWN_UP = 4.0
CHANGED = 0.01

Scale = Callable[[np.ndarray], np.ndarray]

# Written on 2026-12-09 from the numbers above it. Rerunning the script keeps this text, so
# check it still matches if the data changes.
RECOMMENDATION = [
    "",
    "## 4. Recommendation (2026-12-09)",
    "",
    "- **Use the 3D size in section 5.** It is the only candidate that fixes both the",
    "  single collapsed frames (p1_word_jump, apple, happy) and whole takes that point at",
    "  the camera (P: no blown-up frames left in own letters). It brings the parity gap",
    "  from 5.4e-4 to 4.8e-7 without touching the tolerance, and adds no measurable",
    "  jitter, so z at point 9 is not noisy enough to matter. It needs no history, so the",
    "  live letter page keeps working one frame at a time.",
    "- Known cost: z overshoots at steep angles (P reads 0.350 against about 0.27 for",
    "  upright letters), so 3D narrows the spread across held letters but does not remove",
    "  it. Leaving P and Q out, both 2D and 3D spread about 1.5x, most likely the",
    "  distance from the camera changing between takes.",
    "- **Not the clip median:** whole P takes stay blown up (3.3% of own letter frames),",
    "  and the browser would need a window of recent frames.",
    "- **Not the floor:** it never reaches P (smallest 2D 0.078), catches only about half",
    "  of the collapsed competition frames, and about 1 in 7 frames it changes are small",
    "  hands far from the camera, not collapsed ones.",
    "- **Retraining cost:** section 5 feeds only the letter model. The word models (GRU,",
    "  transformer) use step 8, which section 5 does not touch, so they need no",
    "  retraining. Only the letter model is retrained: a small model on about 5,800",
    "  own frames, run locally with no Kaggle GPU.",
    "- **Step 8 can stay as it is.** The mean over a clip absorbs collapsed frames: its",
    "  largest value is 5.0 on the competition subset and 3.2 on own words. Revisit it",
    "  only if the word models are retrained for another reason.",
]


def scale_2d(points: np.ndarray) -> np.ndarray:
    """The spec today: each frame's flat distance from point 0 to point 9."""
    return np.sqrt((points[:, 9, :2] ** 2).sum(axis=1))


def scale_3d(points: np.ndarray) -> np.ndarray:
    """Each frame's distance from point 0 to point 9 with depth included."""
    return np.sqrt((points[:, 9, :] ** 2).sum(axis=1))


def scale_clip_median(points: np.ndarray) -> np.ndarray:
    """One size for the whole clip: the median of the per-frame 2D sizes."""
    sizes = scale_2d(points)
    return np.full_like(sizes, np.median(sizes) if len(sizes) else 0)


def scale_floor(points: np.ndarray) -> np.ndarray:
    """The 2D size, but never below FLOOR frame heights."""
    return np.maximum(scale_2d(points), points.dtype.type(FLOOR))


CANDIDATES: dict[str, Scale] = {
    "2D per frame (spec 1.4)": scale_2d,
    "3D per frame": scale_3d,
    "2D clip median": scale_clip_median,
    f"2D with floor {FLOOR}": scale_floor,
}


def letter_points(clip: Clip) -> np.ndarray:
    """Section 5 before scaling: present frames after steps 5, 6 and 7, in the clip's dtype."""
    points = clip.points[present_frames(clip.points)]
    return center_on_wrist(mirror(fix_aspect(points, clip.aspect), clip.hand))


def letter_features_with(clip: Clip, scale: Scale) -> np.ndarray:
    """Section 5 with a chosen hand size: (frames kept, 63), skipping sizes below MIN_SCALE."""
    points = letter_points(clip)
    sizes = scale(points)
    usable = sizes >= MIN_SCALE
    return (points[usable] / sizes[usable, None, None]).reshape(-1, SHAPE)


def browser_clip(recording: Recording) -> Clip:
    """The same clip as recording_clip, kept in 64-bit like the TypeScript copy computes.

    Python stores landmarks in float32 and TypeScript in float64; comparing the two runs
    shows how far apart the parity test would find them.
    """
    clip = recording_clip(recording)
    points = np.full(clip.points.shape, np.nan)
    for i, frame in enumerate(recording["frames"]):
        # Whichever hand step 1 picked in features.py, so both runs see the same hand.
        for hand in frame["hands"]:
            landmarks = np.asarray(hand["landmarks"], dtype=np.float64).reshape(POINTS, 3)
            if np.array_equal(landmarks.astype(np.float32), clip.points[i]):
                points[i] = landmarks
                break
    return Clip(points, clip.times, clip.aspect, clip.hand)


def parity_gap(recording: Recording, scale: Scale) -> float:
    """Largest difference between the float32 (Python) and float64 (browser) letter features."""
    python = letter_features_with(recording_clip(recording), scale)
    browser = letter_features_with(browser_clip(recording), scale).astype(np.float32)
    if python.shape != browser.shape:
        return float("inf")
    return float(np.abs(python - browser).max()) if python.size else 0.0


@dataclass
class Group:
    """One set of clips: per clip, the section 5 points (present frames, 21, 3)."""

    name: str
    clips: list[np.ndarray]


def ratio_share(numerator: np.ndarray, denominator: np.ndarray, below: float) -> float:
    return float((numerator < below * denominator).mean())


def jitter(sizes: np.ndarray) -> float:
    """Median frame-to-frame change of the size, as a share. Clips are passed one by one."""
    return float(np.median(np.abs(sizes[1:] / sizes[:-1] - 1))) if len(sizes) > 1 else np.nan


def own_recordings() -> dict[str, Recording]:
    paths = sorted(RECORDINGS.glob("p1_*.json"))
    return {path.name: json.loads(path.read_text()) for path in paths}


def competition_clips() -> list[Clip]:
    index = pd.read_parquet(EXTRACT / "train_subset_index.parquet")
    points = np.load(EXTRACT / "train_subset.npy", mmap_mode="r")
    return [
        competition_clip(np.asarray(points[row.start : row.start + row.length]), row.hand)
        for row in index.itertuples()
    ]


def collapse_rows(group: Group) -> list[str]:
    s2 = np.concatenate([scale_2d(c) for c in group.clips])
    s3 = np.concatenate([scale_3d(c) for c in group.clips])
    s2_median = np.concatenate([scale_clip_median(c) for c in group.clips])
    q = np.quantile(s2 / s3, [0.001, 0.01, 0.05, 0.5])
    shares = [ratio_share(s2, s3, t) for t in (0.75, 0.5, 0.25, 0.1)]
    shares_median = [ratio_share(s2, s2_median, t) for t in (0.5, 0.25)]
    return [
        f"| {group.name} | {len(s2):,} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} | {q[3]:.3f} | "
        + " | ".join(f"{100 * s:.2f}%" for s in shares)
        + " | "
        + " | ".join(f"{100 * s:.2f}%" for s in shares_median)
        + f" | {s2.min():.4f} |"
    ]


def candidate_rows(group: Group) -> list[str]:
    rows = []
    s2 = [scale_2d(c) for c in group.clips]
    for name, scale in CANDIDATES.items():
        sizes = [scale(c) for c in group.clips]
        flat, flat_2d = np.concatenate(sizes), np.concatenate(s2)
        changed = float((np.abs(flat / flat_2d - 1) > CHANGED).mean())
        usable = flat >= MIN_SCALE
        largest = np.concatenate(
            [np.abs(c).max(axis=(1, 2)) for c in group.clips]
        )[usable] / flat[usable]
        shakes = [jitter(s) for s in sizes if len(s) > 1]
        rows.append(
            f"| {group.name} | {name} | {100 * changed:.2f}% | {largest.max():.1f} | "
            f"{100 * float((largest > BLOWN_UP).mean()):.3f}% | {100 * np.nanmedian(shakes):.2f}% |"
        )
    return rows


def letter_spread_rows(letters: Group) -> list[str]:
    """Same person, same seat: the hand size should not depend on which letter is held."""
    rows = []
    for name, scale in CANDIDATES.items():
        medians = np.array([np.median(scale(c)) for c in letters.clips])
        within = np.median([np.std(scale(c)) / np.median(scale(c)) for c in letters.clips])
        rows.append(
            f"| {name} | {medians.min():.3f} | {medians.max():.3f} | "
            f"{medians.max() / medians.min():.2f} | {100 * within:.2f}% |"
        )
    return rows


def jump_rows(recordings: Mapping[str, Recording]) -> list[str]:
    name = next(n for n in recordings if n.startswith("p1_word_jump_"))
    points = letter_points(recording_clip(recordings[name]))
    worst = int(np.argmin(scale_2d(points)))
    rows = []
    for label, scale in CANDIDATES.items():
        size = float(scale(points)[worst])
        largest = float(np.abs(points[worst]).max() / size)
        gaps = [parity_gap(r, scale) for r in recordings.values()]
        verdict = "passes" if max(gaps) <= TOLERANCE else "fails"
        rows.append(
            f"| {label} | {size:.4f} | {largest:.1f} | {max(gaps):.1e} ({verdict}) |"
        )
    return rows


def word_rows(own_words: list[Clip], competition: list[Clip]) -> list[str]:
    """Step 8 (word model): clip-mean 2D size against clip-mean 3D size, and its largest value."""
    rows = []
    for name, clips in (("Own words (p1)", own_words), ("Competition train subset", competition)):
        ratios, largest = [], []
        for clip in clips:
            features = word_features(clip)
            if features is None:
                continue
            points = letter_points(clip)
            ratios.append(hand_scale(points, np.ones(len(points), bool)) / scale_3d(points).mean())
            largest.append(np.abs(features[:, :SHAPE]).max())
        r, big = np.array(ratios), np.array(largest)
        rows.append(
            f"| {name} | {len(r):,} | {r.min():.3f} | {np.quantile(r, 0.01):.3f} | "
            f"{np.median(r):.3f} | {big.max():.1f} | {100 * float((big > BLOWN_UP).mean()):.2f}% |"
        )
    return rows


def main() -> None:
    recordings = own_recordings()
    letter_clips = [recording_clip(r) for n, r in recordings.items() if n.startswith("p1_letter_")]
    word_clips = [recording_clip(r) for n, r in recordings.items() if n.startswith("p1_word_")]
    competition = competition_clips()
    letters = Group("Own letters (p1)", [letter_points(c) for c in letter_clips])
    words = Group("Own words (p1)", [letter_points(c) for c in word_clips])
    shown = Group("Competition train subset", [letter_points(c) for c in competition])
    groups = [letters, words, shown]

    lines = [
        "# Hand size in features-spec section 5",
        "",
        "Made by `uv run python scripts/hand_scale.py`. Numbers only. Section 5 is the",
        "single-letter model input; step 8 (word model) is checked separately at the end.",
        "",
        "Sizes are in frame heights after steps 5 to 7. 2D = flat distance from point 0 to",
        "point 9 (x, y). 3D = the same with z. Own recordings: the top folder of",
        "`~/Datasets/own-recordings/` (p1 only). Competition: the local 5,000-clip",
        "`train_subset` of the hand-only extract (raw landmarks, float16).",
        "",
        "## 1. How often the 2D size collapses",
        "",
        "Per present frame. Ratio = 2D / 3D. The last two share columns compare 2D with the",
        "median 2D size of the same clip instead.",
        "",
        "| Data | Frames | Ratio 0.1% | Ratio 1% | Ratio 5% | Ratio median | 2D < 0.75 x 3D"
        " | 2D < 0.5 x 3D | 2D < 0.25 x 3D | 2D < 0.1 x 3D | 2D < 0.5 x clip median"
        " | 2D < 0.25 x clip median | Smallest 2D |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group in groups:
        lines += collapse_rows(group)

    lines += [
        "",
        "## 2. Candidate fixes",
        "",
        f"Changed = frames whose size differs from today's 2D size by more than {CHANGED:.0%}.",
        "Largest = the largest absolute feature value. Blown up = frames with a feature above",
        f"{BLOWN_UP:g} (fingertips sit about 2 hand sizes from the wrist). Jitter = median",
        "frame-to-frame change of the size within a clip (0 by construction for the clip",
        "median); it includes real movement, so compare candidates within a row group.",
        "",
        "| Data | Hand size | Changed | Largest | Blown up | Jitter |",
        "|---|---|---|---|---|---|",
    ]
    for group in groups:
        lines += candidate_rows(group)

    s2_all = np.concatenate([scale_2d(c) for c in groups[2].clips])
    s3_all = np.concatenate([scale_3d(c) for c in groups[2].clips])
    floored = s2_all < FLOOR
    collapsed = s2_all < 0.5 * s3_all
    lines += [
        "",
        f"Floor {FLOOR} on the competition subset: it changes {100 * floored.mean():.2f}% of"
        f" frames; {100 * float((s2_all[floored] > 0.9 * s3_all[floored]).mean()):.1f}% of"
        " those were not collapsed (2D > 0.9 x 3D, a small hand far from the camera), and it"
        f" catches {100 * float(floored[collapsed].mean()):.1f}% of the frames with 2D < 0.5 x 3D.",
        "",
        "### Held letters (own, 24 takes, one person in one seat)",
        "",
        "Median size per take, across the 24 letters. Ideally the same for every letter.",
        "Within = median over takes of (standard deviation / median) of the size.",
        "",
        "| Hand size | Smallest take | Largest take | Largest / smallest | Within |",
        "|---|---|---|---|---|",
    ]
    lines += letter_spread_rows(letters)

    lines += [
        "",
        "### The p1_word_jump frame and the own-recording parity test",
        "",
        "The jump frame is the frame with the smallest 2D size in p1_word_jump. Parity gap =",
        "the largest difference, over all own recordings, between letter features computed in",
        "float32 from float32 landmarks (as Python does) and in float64 then stored as float32",
        f"(as TypeScript does). The test allows {TOLERANCE:g}.",
        "",
        "| Hand size | Size at jump frame | Largest feature there | Parity gap |",
        "|---|---|---|---|",
    ]
    lines += jump_rows(recordings)
    lines += [
        "",
        "On main (spec 1.3) the real test fails at 10.16, not 5.4e-4: the stored Python",
        "outputs in `parity/` were written with the spec 1.4 hand choice, which picks a",
        "different copy of a duplicated hand in p1_word_happy and p1_word_jump. With 1.4",
        "merged, only the 5.4e-4 above remains.",
    ]

    lines += [
        "",
        "## 3. Step 8 (word model) for comparison",
        "",
        "Step 8 divides by the mean 2D size over the whole clip. Ratio = that mean / the mean",
        "3D size. Largest = largest absolute shape value (indices 0 to 62) of the word features.",
        "",
        "| Data | Valid clips | Ratio smallest | Ratio 1% | Ratio median | Largest"
        " | Clips above 4 |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += word_rows(word_clips, competition)
    lines += RECOMMENDATION

    RESULTS.write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
