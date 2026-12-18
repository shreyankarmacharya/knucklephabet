"""Made-up folders and hands only: no ASL Hands photos or landmarks are committed."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from asl_hands import find_photos, letter_of_folder, make_sheets, middle_photo, save_features
from features import POINTS
from lab.training import LETTERS


def test_folders_map_to_letters_without_j_and_z() -> None:
    mapped = [letter_of_folder(i) for i in range(26)]
    assert mapped[0] == "a" and mapped[8] == "i" and mapped[10] == "k" and mapped[24] == "y"
    assert mapped[9] is None and mapped[25] is None
    assert "".join(m for m in mapped if m is not None) == LETTERS


def test_middle_photo_sorts_numbers_as_numbers() -> None:
    files = [Path(f"{n}.jpg") for n in (100, 2, 1, 11, 3)]
    assert middle_photo(files) == Path("3.jpg")
    assert middle_photo([]) is None


def photo(images: Path, person: int, folder: int, number: int) -> None:
    path = images / str(person) / str(folder) / f"{number}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), "gray").save(path)


def test_photos_keep_their_person_and_skip_j_and_z(tmp_path: Path) -> None:
    for person, folder, number in ((10, 0, 2), (10, 0, 10), (2, 1, 1), (2, 9, 1), (2, 25, 1)):
        photo(tmp_path, person, folder, number)
    found = [(p.person, p.letter, p.path.name) for p in find_photos(tmp_path)]
    assert found == [("H02", "b", "1.jpg"), ("H10", "a", "2.jpg"), ("H10", "a", "10.jpg")]


def test_sheets_record_the_photo_shown_in_every_cell(tmp_path: Path) -> None:
    images, out = tmp_path / "images", tmp_path / "out"
    for number in (1, 2, 10):
        photo(images, 3, 0, number)
    make_sheets(images, out)
    assert (out / "sign-check" / "person-03.png").exists()
    with (out / "sign-check" / "sheet-photos.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["letter"] for r in rows] == list(LETTERS)
    assert rows[0] == {"person": "H03", "letter": "a", "file": "3/0/2.jpg"}
    assert rows[1]["file"] == ""


def test_saved_features_keep_the_person_of_each_usable_photo(tmp_path: Path) -> None:
    points = np.full((3, 2, POINTS, 3), np.nan, dtype=np.float32)
    points[:2, 0] = np.random.default_rng(0).uniform(0.2, 0.8, (2, POINTS, 3))
    np.savez_compressed(
        tmp_path / "landmarks.npz",
        person=np.array(["H01", "H02", "H02"]),
        letter=np.array([0, 1, 2]),
        photo=np.array(["1/0/1.jpg", "2/1/1.jpg", "2/2/1.jpg"]),
        points=points,
        labels=np.array([["Right", ""], ["Left", ""], ["", ""]]),
        scores=np.array([[0.9, 0], [0.9, 0], [0, 0]], dtype=np.float32),
        size=np.full((3, 2), 300),
    )
    save_features(tmp_path)
    saved = np.load(tmp_path / "features.npz")
    assert saved["features"].shape == (2, 63)
    assert saved["person"].tolist() == ["H01", "H02"]
    assert saved["letter"].tolist() == [0, 1]
    assert saved["photo"].tolist() == ["1/0/1.jpg", "2/1/1.jpg"]
    with (tmp_path / "detection.csv").open() as handle:
        rows = list(csv.reader(handle))
    assert rows[1:] == [["H01", "1", "1", "0", "right"], ["H02", "2", "1", "0", "left"]]
