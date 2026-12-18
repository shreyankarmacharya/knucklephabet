"""Draw friends' letter takes as hand skeletons for a blind review of the signing. Local only.

One PNG per take: four frames spread over the middle 80% (skipping those review_takes counts as
tracker errors), each as a front view (what an observer facing the signer sees, as ASL charts
show letters) over a smaller side view from the tracker's rough depth. Images are named item-NN
in a shuffled order, and items.csv says which person, letter and take each one is. Each round
of the review has its own people, shuffle, item numbers and folder.

Round 3 is the blind sign check of the held-out strangers in docs/preregistration-retrain.md (the
2026-12-14 addition). It runs only once results/friends-retrain.md is committed, draws the first
take of every letter from p4, p6 and p9, and shuffles with a seed drawn at draw time. The seed and
items.csv go in a key folder apart from the images; the judge is given the images only.

    uv run python scripts/draw_takes.py --round 2
    uv run python scripts/draw_takes.py --round 3
"""

import argparse
import csv
import json
import random
import secrets
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import Recording, fix_aspect, present_frames, recording_clip
from lab.friends import HELD_OUT, HELD_OUT_FOLDER
from lab.jumps import FINGERS, JUMP, JUMP_PAD_MS, LEFT_PAD_MS, NAME, grow, jumps, label_counts, smaller_pick
from lab.training import LETTERS

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path("~/Datasets").expanduser()
PANELS = 4
MIDDLE = (0.1, 0.9)
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
COLOURS = ("#d62728", "#1f77b4", "#2ca02c", "#ff9f1c", "#8e44ad")
VERDICT = "results/friends-retrain.md"


@dataclass(frozen=True)
class Round:
    sources: Mapping[str, tuple[str, str]]  # person: folder under the datasets root, letters
    seed: int | None  # None: drawn at draw time and kept only in the key folder, so the repo cannot undo the shuffle
    first_item: int
    folder: str
    key_folder: str | None = None  # None: items.csv goes beside the images
    held_out: bool = False  # first takes only, a missing letter skipped, and only after the retrain verdict


# Only the people listed here may be opened. Held-out takes appear only in the held-out round (3), which
# follows the 2026-12-14 addition to docs/preregistration-retrain.md and runs only after that rule's
# verdict, results/friends-retrain.md, is committed.
ROUNDS: dict[int, Round] = {
    1: Round(
        sources={"p7": ("friends-incoming", "abceknpvxy"), "p12": ("own-recordings", "abeghkmprtuwy")},
        seed=20261210,
        first_item=1,
        folder="drawings",
    ),
    2: Round(
        sources={"p8": ("friends-incoming", "ceghmnpx"), "p11": ("friends-incoming", "ainpstu")},
        seed=20261211,
        first_item=25,  # carries on from round 1, so items cannot be confused
        folder="drawings-round2",
    ),
    3: Round(
        sources={code: (HELD_OUT_FOLDER, LETTERS) for code in HELD_OUT},
        seed=None,
        first_item=101,  # far past rounds 1 and 2, so items cannot be confused
        folder="drawings-heldout",
        key_folder="heldout-key",
        held_out=True,
    ),
}


@dataclass(frozen=True)
class Take:
    person: str
    letter: str
    number: int  # 1 or 2 for a repeated letter, in recording order
    path: Path


def find_takes(root: Path, sources: Mapping[str, tuple[str, str]], held_out: bool = False) -> list[Take]:
    """With held_out: each letter's first take only (as friends_retrain.first_takes), and a missing letter skipped."""
    takes: list[Take] = []
    for person, (folder, letters) in sources.items():
        for letter in letters:
            # Sorted by name is sorted by the timestamp in it, so the first path is the earliest take.
            paths = sorted((root / folder).glob(f"{person}_letter_{letter}_*.json"))
            paths = [p for p in paths if NAME.fullmatch(p.name)]
            if not paths and held_out:
                print(f"No take of {letter} for {person}; skipped")
                continue
            if not paths:
                raise SystemExit(f"No take of {letter} for {person} in {root / folder}")
            if held_out:
                paths = paths[:1]
            takes.extend(Take(person, letter, k, path) for k, path in enumerate(paths, start=1))
    return takes


def shuffled(takes: Sequence[Take], seed: int) -> list[Take]:
    out = list(takes)
    random.Random(seed).shuffle(out)
    return out


def verdict_committed(root: Path = REPO_ROOT) -> bool:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", VERDICT], cwd=root, capture_output=True)
    return tracked.returncode == 0


def chosen_frames(times: np.ndarray, usable_frames: np.ndarray, panels: int = PANELS) -> list[int]:
    """The usable frames nearest to evenly spaced times over the middle 80% of the take, all inside it."""
    targets = times[0] + (times[-1] - times[0]) * np.linspace(*MIDDLE, panels)
    inside = (times >= targets[0] - 1) & (times <= targets[-1] + 1)  # 1 ms for rounding
    usable = np.flatnonzero(usable_frames & inside)
    if len(usable) == 0:
        raise ValueError("no usable frame")
    return [int(usable[np.abs(times[usable] - target).argmin()]) for target in targets]


def front_view(points: np.ndarray) -> np.ndarray:
    """(21, 2) plot coordinates, y up. The unmirrored camera frame is already the observer's view."""
    centred = points - points[:1]
    return np.stack([centred[:, 0], -centred[:, 1]], axis=1)


def side_view(points: np.ndarray) -> np.ndarray:
    """(21, 2) plot coordinates seen from the observer's left, so the observer is to the right."""
    centred = points - points[:1]
    return np.stack([-centred[:, 2], -centred[:, 1]], axis=1)


def tracked_well(recording: Recording, points: np.ndarray, times: np.ndarray, aspect: float) -> np.ndarray:
    """Frames with a hand that none of review_takes' tracker-error checks reject.

    These checks are about the tracker only, never about whether the letter is formed correctly.
    """
    present = present_frames(points)
    t = times[present]
    bad = (
        grow(label_counts(recording)[present] == 0, t, LEFT_PAD_MS)
        | grow(jumps(fix_aspect(points[present], aspect)) > JUMP, t, JUMP_PAD_MS)
        | grow(smaller_pick(recording)[present], t, JUMP_PAD_MS)
    )
    usable = present.copy()
    usable[present] = ~bad
    return usable


@dataclass
class Frames:
    points: np.ndarray  # (panels, 21, 3) in units of the frame height
    times: np.ndarray  # ms
    missing: int  # frames in the whole take with no hand
    rejected: int  # frames with a hand that the tracker checks rejected
    total: int
    moved: list[int]  # panels (1-based) that moved off a rejected frame


def take_frames(recording: Recording) -> Frames:
    clip = recording_clip(recording)
    assert clip.times is not None
    present = present_frames(clip.points)
    usable = tracked_well(recording, clip.points, clip.times, clip.aspect)
    picked = chosen_frames(clip.times, usable)
    unchecked = chosen_frames(clip.times, present)
    return Frames(
        points=fix_aspect(clip.points[picked], clip.aspect),
        times=clip.times[picked],
        missing=int((~present).sum()),
        rejected=int((present & ~usable).sum()),
        total=len(present),
        moved=[k for k, (new, old) in enumerate(zip(picked, unchecked), 1) if new != old],
    )


def draw(item: str, letter: str, frames: Frames, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    views = (front_view, side_view)
    panels = len(frames.points)
    figure, axes = plt.subplots(2, panels, figsize=(4 * panels, 9), height_ratios=[2.6, 1.4])
    outline = [effects.withStroke(linewidth=7, foreground="white")]
    for row, view in enumerate(views):
        hands = [view(hand) for hand in frames.points]
        every = np.concatenate(hands)
        middle = (every.min(axis=0) + every.max(axis=0)) / 2
        half = 0.56 * float((every.max(axis=0) - every.min(axis=0)).max())
        for column, (hand, points) in enumerate(zip(hands, frames.points)):
            axis = axes[row, column]
            axis.plot(*hand[[5, 9, 13, 17]].T, color="0.65", linewidth=2, zorder=1)
            bones = [(a, b, colour) for chain, colour in zip(FINGERS, COLOURS) for a, b in zip(chain, chain[1:])]
            if view is front_view:
                # Nearer bones (smaller z) go on top, as the observer would see them.
                bones.sort(key=lambda bone: -(points[bone[0], 2] + points[bone[1], 2]))
            for order, (a, b, colour) in enumerate(bones):
                axis.plot(*hand[[a, b]].T, color=colour, linewidth=4, solid_capstyle="round",
                          path_effects=outline, zorder=2 + order)  # fmt: skip
                if b % 4 == 0:  # fingertips are points 4, 8, 12, 16 and 20
                    axis.scatter(*hand[b], s=110, color=colour, edgecolors="black", zorder=2.5 + order)
            axis.scatter(*hand[0], s=130, marker="s", color="black", zorder=40)
            axis.set_xlim(middle[0] - half, middle[0] + half)
            axis.set_ylim(middle[1] - half, middle[1] + half)
            axis.set_aspect("equal", adjustable="box")
            axis.set_xticks([])
            axis.set_yticks([])
            if view is front_view:
                axis.set_title(f"frame {column + 1} ({frames.times[column] / 1000:.1f} s): front view", fontsize=12)
            else:
                axis.set_title("side view, rough depth\naway  <-->  toward observer", fontsize=10)
    figure.suptitle(f"{item}    intended letter: {letter.upper()}", fontsize=30, fontweight="bold")
    legend = [Line2D([], [], color=c, linewidth=5, label=n) for n, c in zip(FINGER_NAMES, COLOURS)]
    legend.append(Line2D([], [], color="black", marker="s", linestyle="", markersize=10, label="wrist"))
    legend.append(Line2D([], [], color="0.7", marker="o", markeredgecolor="black", linestyle="", markersize=10,
                         label="fingertip"))  # fmt: skip
    figure.legend(handles=legend, loc="lower center", ncols=len(legend), fontsize=13, frameon=False)
    figure.text(0.5, 0.055, "Front view: as an observer facing the signer sees the hand.", ha="center", fontsize=11)
    figure.tight_layout(rect=(0, 0.08, 1, 0.95), h_pad=3)
    figure.savefig(out, dpi=100)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, choices=sorted(ROUNDS), required=True)
    parser.add_argument("--datasets", type=Path, default=DATASETS)
    parser.add_argument("--out", type=Path, help="default: the round's folder in friend-sign-review")
    parser.add_argument("--key", type=Path, help="held-out round only; default: its key folder in friend-sign-review")
    args = parser.parse_args(argv)

    chosen = ROUNDS[args.round]
    review = DATASETS / "friend-sign-review"
    out: Path = (args.out or review / chosen.folder).expanduser().resolve()
    key = out
    if chosen.key_folder is not None:
        key = (args.key or review / chosen.key_folder).expanduser().resolve()
        if key.is_relative_to(out) or out.is_relative_to(key):
            raise SystemExit("The answer key must be kept in a folder apart from the drawings.")
    if out.is_relative_to(REPO_ROOT) or key.is_relative_to(REPO_ROOT):
        raise SystemExit("Drawings of friends' recordings must be saved outside the repository.")
    if chosen.held_out:
        if not verdict_committed():
            raise SystemExit(f"{VERDICT} is not committed; held-out takes are drawn only after the retrain verdict.")
        # A second draw would be a second shuffle: one key, and nothing but its images, per folder.
        if any(folder.exists() and any(folder.iterdir()) for folder in (out, key)):
            raise SystemExit(f"{out} and {key} must be empty or not yet exist.")
    seed = chosen.seed if chosen.seed is not None else secrets.randbits(64)
    takes = shuffled(find_takes(args.datasets.expanduser(), chosen.sources, chosen.held_out), seed)
    out.mkdir(parents=True, exist_ok=True)
    key.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, str, int]] = []
    for number, take in enumerate(takes, start=chosen.first_item):
        item = f"item-{number:02d}"
        frames = take_frames(json.loads(take.path.read_text()))
        draw(item, take.letter, frames, out / f"{item}.png")
        rows.append((item, take.person, take.letter, take.number))
        # For the person running this, not for the reviewer: nothing here goes into the output folder.
        print(
            f"{item} {take.path.name}: of {frames.total} frames, no hand in {frames.missing}, "
            f"tracker error in {frames.rejected}; panels moved {frames.moved}; "
            f"panel times {(frames.times / 1000).round(1).tolist()}"
        )
    with (key / "items.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "person", "letter", "take"])
        writer.writerows(rows)
    if chosen.seed is None:
        (key / "seed.txt").write_text(f"{seed}\n")
    print(f"{len(rows)} images in {out}; items.csv in {key}")


if __name__ == "__main__":
    main()
