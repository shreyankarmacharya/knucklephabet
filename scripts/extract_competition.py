"""Copy each clip's signing hand from the competition data into compact arrays.

Made to run on Kaggle (see build_kaggle_kernel.py). Values stay raw: no mirroring,
normalisation, gap filling or filtering. The one addition is an all-NaN frame for each
skipped frame number, so every clip is a complete sequence. Output per split:
<split>.npy, shaped (total frames, 21 points, x y z), and <split>_index.parquet,
one row per clip.
"""

import argparse
import json
import os
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from match_splits import assign_by_phrase, check_splits, link_signers

POINTS = 21
SPLITS = ("train", "supplemental", "val", "test")
SUBSET_CLIPS = 5000
INDEX_COLUMNS = [
    "sequence_id",
    "source",
    "file_id",
    "start",
    "length",
    "phrase",
    "signer",
    "split",
    "hand",
    "missing_frames",
    "frame_number_gaps",
]
METADATA_NAME = re.compile(r"(?:daun|dmk)(?:_v3)?-(train|validation|test)\.json")
# Folders with too many files to be worth searching.
SKIP_DIRS = {
    "train_landmarks",
    "supplemental_landmarks",
    "test_landmarks",
    "landmarks",
    "video_clips",
}


def hand_columns(hand: str) -> list[str]:
    return [f"{axis}_{hand}_hand_{i}" for i in range(POINTS) for axis in "xyz"]


@dataclass
class Clip:
    hand: str
    points: np.ndarray
    missing_frames: int
    frame_number_gaps: int
    no_hand_frames: int


def extract_clip(frames: np.ndarray, right: np.ndarray, left: np.ndarray) -> Clip:
    """Keep the hand detected in more frames (a tie goes to the right hand).

    right and left are (frames, 63) in the order of hand_columns. The result runs from
    the first frame number to the last, so skipped numbers become missing frames.
    """
    positions = frames.astype(np.int64) - int(frames.min())
    if len(np.unique(positions)) != len(positions):
        raise ValueError("a clip repeats a frame number")
    length = int(positions.max()) + 1

    detected = {name: ~np.isnan(v).any(axis=1) for name, v in (("right", right), ("left", left))}
    hand = "left" if detected["left"].sum() > detected["right"].sum() else "right"
    points = np.full((length, POINTS * 3), np.nan, dtype=np.float16)
    points[positions] = left if hand == "left" else right
    skipped = length - len(positions)
    return Clip(
        hand=hand,
        points=points.reshape(-1, POINTS, 3),
        missing_frames=skipped + int((~detected[hand]).sum()),
        frame_number_gaps=skipped,
        no_hand_frames=skipped + int((~detected["right"] & ~detected["left"]).sum()),
    )


def extract_file(path: Path, wanted: Collection[int]) -> Iterator[tuple[int, Clip]]:
    right, left = hand_columns("right"), hand_columns("left")
    table = pq.read_table(path, columns=["sequence_id", "frame", *right, *left])
    rows = table.to_pandas(ignore_metadata=True)
    for sequence_id, group in rows[rows["sequence_id"].isin(wanted)].groupby("sequence_id"):
        yield int(sequence_id), extract_clip(
            group["frame"].to_numpy(),
            group[right].to_numpy(dtype=np.float32),
            group[left].to_numpy(dtype=np.float32),
        )


@dataclass
class Inputs:
    competition: Path
    rerun: Path
    metadata: list[Path]


def find_inputs(root: Path) -> Inputs:
    """Locate the three attached datasets, wherever Kaggle mounted them."""
    found: dict[str, Path] = {}
    metadata: list[Path] = []
    for folder, dirs, files in os.walk(root, followlinks=True):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        for name in files:
            if name in ("train.csv", "labels.pq"):
                found[name] = Path(folder)
            elif METADATA_NAME.fullmatch(name):
                metadata.append(Path(folder) / name)
    if len(found) != 2 or not metadata:
        raise SystemExit(f"Inputs missing under {root}: found {sorted(found)} and {metadata}")
    return Inputs(found["train.csv"], found["labels.pq"], sorted(metadata))


def load_fsboard(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        match = METADATA_NAME.fullmatch(path.name)
        assert match
        split = "val" if match[1] == "validation" else match[1]
        rows += [(r["phrase"], r["signerId"], split) for r in json.loads(path.read_text())]
    return pd.DataFrame(rows, columns=["phrase", "signer", "split"])


def competition_clips(csv: Path, source: str) -> pd.DataFrame:
    clips = pd.read_csv(csv, dtype={"phrase": str, "participant_id": str}, keep_default_na=False)
    clips = clips.rename(columns={"participant_id": "signer"})
    return clips.assign(source=source, split=source)


def labelled_clips(inputs: Inputs, fsboard: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Every clip to extract, with its file, signer and split, and the rerun total."""
    train = competition_clips(inputs.competition / "train.csv", "train")
    supplemental = competition_clips(
        inputs.competition / "supplemental_metadata.csv", "supplemental"
    )
    for table in (train, supplemental):
        table["path"] = [str(inputs.competition / path) for path in table["path"]]

    labels = pd.read_parquet(inputs.rerun / "labels.pq")
    matched = assign_by_phrase(labels, fsboard).dropna(subset=["signer"])
    matched = matched.assign(
        source="rerun",
        path=[str(inputs.rerun / "test_landmarks" / f"{i}.parquet") for i in matched["file_id"]],
    )
    columns = ["sequence_id", "file_id", "path", "source", "signer", "split", "phrase"]
    clips = pd.concat([t[columns] for t in (train, supplemental, matched)], ignore_index=True)
    return clips, len(labels)


def save_split(out: Path, name: str, index: pd.DataFrame, parts: list[np.ndarray]) -> None:
    index = index.assign(start=index["length"].cumsum() - index["length"])
    np.save(out / f"{name}.npy", np.concatenate(parts))
    index[INDEX_COLUMNS].to_parquet(out / f"{name}_index.parquet", index=False)


def summarise(index: pd.DataFrame) -> dict[str, int | float]:
    frames = int(index["length"].sum())
    return {
        "clips": len(index),
        "signers": int(index["signer"].nunique()),
        "frames": frames,
        "signing_hand_missing_share": round(float(index["missing_frames"].sum()) / frames, 4),
        "no_hand_share": round(float(index["no_hand_frames"].sum()) / frames, 4),
        "left_hand_clip_share": round(float((index["hand"] == "left").mean()), 4),
        "clips_with_frame_gaps": int((index["frame_number_gaps"] > 0).sum()),
        "inserted_frames": int(index["frame_number_gaps"].sum()),
    }


def run(input_root: Path, out: Path, subset_clips: int = SUBSET_CLIPS) -> dict[str, object]:
    inputs = find_inputs(input_root)
    fsboard = load_fsboard(inputs.metadata)
    clips, rerun_total = labelled_clips(inputs, fsboard)
    links = link_signers(clips[clips["split"] == "train"], fsboard)
    # Check before the slow part, so a broken split fails in the first minute.
    check_splits(clips, links, fsboard)

    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "rerun_clips": rerun_total,
        "rerun_matched": int((clips["source"] == "rerun").sum()),
        "linked_training_signers": len(links),
    }
    absent = 0
    for split in SPLITS:
        wanted = clips[clips["split"] == split]
        rows: list[dict[str, object]] = []
        parts: list[np.ndarray] = []
        files = list(wanted.groupby("path", sort=True))
        for number, (path, group) in enumerate(files, start=1):
            labels = group.set_index("sequence_id").to_dict("index")
            for sequence_id, clip in extract_file(Path(str(path)), labels.keys()):
                parts.append(clip.points)
                rows.append(
                    {
                        **labels[sequence_id],
                        "sequence_id": sequence_id,
                        "length": len(clip.points),
                        "hand": clip.hand,
                        "missing_frames": clip.missing_frames,
                        "frame_number_gaps": clip.frame_number_gaps,
                        "no_hand_frames": clip.no_hand_frames,
                    }
                )
            print(f"{split}: file {number} of {len(files)}", flush=True)
        index = pd.DataFrame(rows)
        absent += len(wanted) - len(index)
        save_split(out, split, index, parts)
        summary[split] = summarise(index)

        if split == "train":
            picked = np.random.default_rng(0).choice(
                len(index), min(subset_clips, len(index)), replace=False
            )
            picked.sort()
            save_split(out, "train_subset", index.iloc[picked], [parts[i] for i in picked])
            summary["train_subset"] = summarise(index.iloc[picked])
        del parts

    summary["labelled_clips_without_landmarks"] = absent
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args(argv)

    out: Path = args.out.expanduser().resolve()
    if any((folder / ".git").exists() for folder in (out, *out.parents)):
        raise SystemExit("Competition data must not be written inside a repository.")
    print(json.dumps(run(args.input.expanduser(), out), indent=2))


if __name__ == "__main__":
    main()
