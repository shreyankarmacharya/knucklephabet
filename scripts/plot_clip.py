"""Plot the signing hand from one clip of the local competition sample."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SAMPLE_ROOT = Path.home() / "Datasets" / "asl-fingerspelling"
DEFAULT_PARQUET = SAMPLE_ROOT / "competition/lm/train_landmarks/1255240050.parquet"
DEFAULT_LABELS = SAMPLE_ROOT / "competition/csv/train.csv"
DEFAULT_OUT_DIR = SAMPLE_ROOT / "plots"
REPO_ROOT = Path(__file__).resolve().parents[1]

# The data stores no frame size; 9:16 portrait was checked (see "Picture shape" in docs/data.md).
ASPECT_RATIO = 9 / 16
HANDS = ("right", "left")
POINTS = 21
# Each chain starts at the wrist (point 0) and runs out to a fingertip.
FINGERS = [[0, *range(first, first + 4)] for first in (1, 5, 9, 13, 17)]
PALM = [5, 9, 13, 17]
BONES = [pair for chain in [*FINGERS, PALM] for pair in zip(chain, chain[1:])]


def hand_columns(hand: str) -> list[str]:
    return [f"{axis}_{hand}_hand_{i}" for axis in "xy" for i in range(POINTS)]


def load_clip(path: Path, sequence_id: int | None) -> tuple[int, pd.DataFrame]:
    if sequence_id is None:
        ids = pq.read_table(path, columns=["sequence_id"])
        sequence_id = int(ids["sequence_id"][0].as_py())
    columns = ["sequence_id", "frame", *hand_columns("right"), *hand_columns("left")]
    table = pq.read_table(path, columns=columns, filters=[("sequence_id", "==", sequence_id)])
    if table.num_rows == 0:
        raise SystemExit(f"Clip {sequence_id} is not in {path}")
    return sequence_id, table.to_pandas().sort_values("frame")


def signing_hand(clip: pd.DataFrame) -> tuple[str, np.ndarray]:
    """Return the more often detected hand and its points, shaped (frames, 21, 2).

    Frames without that hand are dropped. x is rescaled to the same units as y.
    """
    detected = {hand: clip[hand_columns(hand)].notna().all(axis=1) for hand in HANDS}
    hand = max(HANDS, key=lambda name: int(detected[name].sum()))
    values = clip.loc[detected[hand], hand_columns(hand)].to_numpy(dtype=np.float32)
    points = values.reshape(-1, 2, POINTS).transpose(0, 2, 1).copy()
    points[:, :, 0] *= ASPECT_RATIO
    return hand, points


def clip_phrase(labels: Path, sequence_id: int) -> str:
    rows = pd.read_csv(labels, usecols=["sequence_id", "phrase"], dtype={"phrase": str})
    match = rows.loc[rows["sequence_id"] == sequence_id, "phrase"]
    if match.empty:
        raise SystemExit(f"Clip {sequence_id} has no phrase in {labels}")
    return str(match.iloc[0])


def plot_hand(points: np.ndarray, title: str, out_path: Path, panels: int = 8) -> None:
    picked = np.unique(np.linspace(0, len(points) - 1, panels).round().astype(int))
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, picked):
        hand = points[index]
        for start, end in BONES:
            axis.plot(*hand[[start, end]].T, color="0.55", linewidth=1.5)
        axis.scatter(*hand.T, s=14, color="black", zorder=3)
        axis.scatter(*hand[0], s=60, marker="s", color="tab:orange", zorder=4)
        axis.set_title(f"hand frame {index + 1} of {len(points)}", fontsize=10)
        # Image coordinates grow downwards, and equal units keep the hand's shape true.
        axis.set_aspect("equal", adjustable="datalim")
        axis.invert_yaxis()
    figure.suptitle(title)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", nargs="?", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--sequence-id", type=int, help="default: the first clip in the file")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir.expanduser().resolve()
    if out_dir.is_relative_to(REPO_ROOT):
        raise SystemExit("Plots of competition data must be saved outside the repository.")

    sequence_id, clip = load_clip(args.parquet.expanduser(), args.sequence_id)
    hand, points = signing_hand(clip)
    phrase = clip_phrase(args.labels.expanduser(), sequence_id)
    print(f"Clip {sequence_id}: {len(clip)} frames, {hand} hand found in {len(points)}")
    print(f"Phrase: {phrase}")
    if len(points) == 0:
        raise SystemExit("No hand was detected in this clip, so there is nothing to plot.")

    out_path = out_dir / f"clip-{sequence_id}.png"
    plot_hand(points, f"Clip {sequence_id}, {hand} hand", out_path)
    print(f"Plot: {out_path}")


if __name__ == "__main__":
    main()
