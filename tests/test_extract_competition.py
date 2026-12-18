"""Tests use made-up numbers only: no competition data may be committed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from extract_competition import INDEX_COLUMNS, extract_clip, hand_columns, main, run

NAN = np.nan


def hand(*present: bool, value: float = 1.0) -> np.ndarray:
    return np.array([[value if seen else NAN] * 63 for seen in present], dtype=np.float32)


@pytest.mark.parametrize(
    ("right", "left", "expected"),
    [
        ((True, False, False), (True, True, False), "left"),
        ((True, True, False), (False, False, True), "right"),
        ((True, False, False), (False, True, False), "right"),
        ((False, False, False), (False, False, False), "right"),
    ],
)
def test_hand_choice(right: tuple[bool, ...], left: tuple[bool, ...], expected: str) -> None:
    assert extract_clip(np.arange(3), hand(*right), hand(*left)).hand == expected


def test_partly_missing_frame_is_not_detected() -> None:
    right = hand(True, True)
    right[:, 5] = NAN
    clip = extract_clip(np.arange(2), right, hand(True, False))
    assert clip.hand == "left"


def test_keeps_nan_and_stores_float16() -> None:
    clip = extract_clip(np.arange(3), hand(True, False, True, value=0.5), hand(False, True, False))
    assert clip.points.dtype == np.float16
    assert clip.points.shape == (3, 21, 3)
    assert np.isnan(clip.points[1]).all()
    assert (clip.points[[0, 2]] == 0.5).all()
    assert clip.missing_frames == 1
    assert clip.no_hand_frames == 0


def test_all_missing_clip_keeps_every_frame() -> None:
    clip = extract_clip(np.arange(2), hand(False, False), hand(False, False))
    assert np.isnan(clip.points).all()
    assert clip.missing_frames == clip.no_hand_frames == 2


def test_point_order_is_x_y_z_per_point() -> None:
    columns = hand_columns("left")
    assert columns[:4] == [
        "x_left_hand_0",
        "y_left_hand_0",
        "z_left_hand_0",
        "x_left_hand_1",
    ]
    assert columns[-1] == "z_left_hand_20"
    values = np.arange(63, dtype=np.float32).reshape(1, 63)
    clip = extract_clip(np.arange(1), values, hand(False))
    assert clip.points[0, 1].tolist() == [3, 4, 5]
    assert clip.points[0, 20].tolist() == [60, 61, 62]


def test_sorts_by_frame_and_inserts_skipped_numbers_as_missing() -> None:
    right = np.repeat(np.array([[7.0], [2.0], [3.0]], dtype=np.float32), 63, axis=1)
    clip = extract_clip(np.array([7, 2, 3]), right, hand(False, False, False))
    assert clip.points.shape == (6, 21, 3)
    assert clip.points[[0, 1, 5], 0, 0].tolist() == [2, 3, 7]
    assert np.isnan(clip.points[2:5]).all()
    assert clip.frame_number_gaps == 3
    assert clip.missing_frames == clip.no_hand_frames == 3


def test_rejects_repeated_frame_numbers() -> None:
    with pytest.raises(ValueError, match="repeats"):
        extract_clip(np.array([0, 0]), hand(True, True), hand(False, False))


def landmarks(path: Path, clips: dict[int, int]) -> None:
    """Write a landmark file where every right-hand value equals the clip's ID."""
    rows = []
    for sequence_id, length in clips.items():
        for frame in range(length):
            row: dict[str, float] = {"sequence_id": sequence_id, "frame": frame}
            row |= {column: float(sequence_id) for column in hand_columns("right")}
            row |= {column: NAN for column in hand_columns("left")}
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).set_index("sequence_id").to_parquet(path)


def fake_kaggle_input(root: Path) -> None:
    competition = root / "asl-fingerspelling"
    for name, folder, ids, signers, phrases in [
        ("train.csv", "train_landmarks", [1, 2], [10, 11], ["red fox", "blue jay"]),
        ("supplemental_metadata.csv", "supplemental_landmarks", [3], [12], ["a hill"]),
    ]:
        landmarks(competition / folder / "5.parquet", {i: i + 1 for i in ids})
        pd.DataFrame(
            {
                "path": f"{folder}/5.parquet",
                "file_id": 5,
                "sequence_id": ids,
                "participant_id": signers,
                "phrase": phrases,
            }
        ).to_csv(competition / name, index=False)

    landmarks(root / "rerun" / "test_landmarks" / "6.parquet", {4: 2, 5: 3, 6: 1})
    pd.DataFrame(
        {"file_id": 6, "sequence_id": [4, 5, 6], "phrase": ["owl", "elm", "unmatched"]}
    ).to_parquet(root / "rerun" / "labels.pq")

    metadata = root / "fsboard" / "daun_v3" / "metadata"
    metadata.mkdir(parents=True)
    for split, rows in {
        "train": [("red fox", "aaaa"), ("blue jay", "bbbb"), ("a hill", "cccc")],
        "validation": [("owl", "vvvv")],
        "test": [("elm", "tttt")],
    }.items():
        records = [{"phrase": phrase, "signerId": signer} for phrase, signer in rows]
        (metadata / f"daun_v3-{split}.json").write_text(json.dumps(records))


def test_writes_arrays_that_the_index_points_into(tmp_path: Path) -> None:
    fake_kaggle_input(tmp_path / "input")
    out = tmp_path / "out"
    summary = run(tmp_path / "input", out, subset_clips=1)

    assert summary["rerun_clips"] == 3
    assert summary["rerun_matched"] == 2
    assert summary["labelled_clips_without_landmarks"] == 0
    for split, ids in {"train": [1, 2], "supplemental": [3], "val": [4], "test": [5]}.items():
        points = np.load(out / f"{split}.npy")
        index = pd.read_parquet(out / f"{split}_index.parquet")
        assert list(index.columns) == INDEX_COLUMNS
        assert index["sequence_id"].tolist() == ids
        assert len(points) == index["length"].sum()
        for row in index.itertuples():
            assert (points[row.start : row.start + row.length] == row.sequence_id).all()

    assert pd.read_parquet(out / "val_index.parquet")["signer"].tolist() == ["vvvv"]
    subset = pd.read_parquet(out / "train_subset_index.parquet")
    assert len(subset) == 1
    assert subset["start"].tolist() == [0]
    assert (np.load(out / "train_subset.npy") == subset["sequence_id"][0]).all()


def test_refuses_to_write_inside_a_repository(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit, match="repository"):
        main(["--input", str(tmp_path), "--out", str(tmp_path / "out")])
