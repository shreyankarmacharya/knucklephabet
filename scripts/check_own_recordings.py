"""Print what features.py makes of our own recordings. Local only: the files stay out of git.

For each recording: raw and resampled frame counts, the share of present frames after
gap filling, and the range of each group of the 129 features.
"""

import argparse
from pathlib import Path

import numpy as np

from features import SHAPE, keep_clip, letter_features, load_recording, word_features

GROUPS = {
    "shape": slice(0, SHAPE),
    "velocity": slice(SHAPE, 2 * SHAPE),
    "wrist path": slice(2 * SHAPE, 2 * SHAPE + 2),
    "present": slice(2 * SHAPE + 2, 2 * SHAPE + 3),
}


def describe(path: Path) -> None:
    clip = load_recording(path)
    raw_present = int((~np.isnan(clip.points).any(axis=(1, 2))).sum())
    print(f"{path.name}: {len(clip.points)} raw frames, {raw_present} with the signing hand")
    features = word_features(clip)
    if features is None:
        print("  invalid clip")
        return
    label = path.name.split("_")[2]
    present = features[:, -1]
    print(
        f"  {len(features)} frames at 30 fps, present share {present.mean():.3f}, "
        f"keep for label '{label}': {keep_clip(features, label)}"
    )
    for name, columns in GROUPS.items():
        values = features[:, columns]
        print(f"  {name:<10} min {values.min():+.4f}  max {values.max():+.4f}")
    widest = np.abs(features[:, :SHAPE]).max(axis=0).argmax()
    print(f"  largest shape value at index {widest} (point {widest // 3}, {'xyz'[widest % 3]})")
    print(f"  letter features: {len(letter_features(clip))} frames")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("~/Datasets/own-recordings"))
    folder: Path = parser.parse_args(argv).folder.expanduser()
    files = sorted(folder.glob("*.json"))
    if not files:
        print(f"No recordings in {folder}; nothing to check.")
        return
    for path in files:
        describe(path)


if __name__ == "__main__":
    main()
