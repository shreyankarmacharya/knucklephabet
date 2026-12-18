"""ASL Hands letter photos (webcam volunteers, ODbL-1.0): hand points and blind sign-check sheets.

Rule and folds: docs/preregistration-asl-hands.md. Photos, landmarks, features and sheets stay in
~/Datasets/asl-hands/ and are never committed. No letter model is run here: the sign check's drop
list has to be committed before any model reads these photos.

    uv run --with mediapipe python scripts/asl_hands.py extract   # hand points, features, detection.csv
    uv run python scripts/asl_hands.py sheets                     # one sign-check sheet per person
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from string import ascii_lowercase
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from lab.asl_hands_photos import DATA_DIR, person_id
from lab.asl_hg_photos import detect, load_photos, person_order
from lab.training import LETTERS

SUFFIXES = {".jpg", ".jpeg", ".png"}
COLUMNS = 6
CELL = (480, 360)
LABEL_HEIGHT = 80
GAP = 24


@dataclass(frozen=True)
class Photo:
    person: str
    letter: str
    path: Path


def letter_of_folder(folder: int) -> str | None:
    """Folders 0 to 25 are A to Z; None for J and Z, which are drawn in the air."""
    letter = ascii_lowercase[folder]
    return letter if letter in LETTERS else None


def numbered_folders(parent: Path) -> list[tuple[int, Path]]:
    return sorted((int(p.name), p) for p in parent.iterdir() if p.is_dir() and p.name.isdigit())


def in_number_order(paths: Sequence[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: int(p.stem))


def find_photos(images: Path) -> list[Photo]:
    """Every still-letter photo of images/<person>/<letter folder>/<n>.jpg, in numeric order."""
    photos = []
    for person, person_dir in numbered_folders(images):
        for folder, letter_dir in numbered_folders(person_dir):
            letter = letter_of_folder(folder)
            if letter is None:
                continue
            files = [p for p in letter_dir.iterdir() if p.suffix.lower() in SUFFIXES]
            photos += [Photo(person_id(person), letter, p) for p in in_number_order(files)]
    return photos


def middle_photo(photos: Sequence[Path]) -> Path | None:
    ordered = in_number_order(photos)
    return ordered[len(ordered) // 2] if ordered else None


# ---------- extraction ----------


def extract(images: Path, out: Path) -> None:
    photos = find_photos(images)
    print(f"{len(photos)} still-letter photos of {len({p.person for p in photos})} people")
    found = detect([p.path for p in photos])
    # Typed loosely because numpy's stubs would let a key named allow_pickle reach that flag.
    arrays: dict[str, Any] = {
        "person": np.array([p.person for p in photos]),
        "letter": np.array([LETTERS.index(p.letter) for p in photos]),
        "photo": np.array([str(p.path.relative_to(images)) for p in photos]),
        **found,
    }
    np.savez_compressed(out / "landmarks.npz", **arrays)
    save_features(out)


def save_features(out: Path) -> None:
    """features.npz (usable photos only) and detection.csv, from landmarks.npz."""
    photos = load_photos(out / "landmarks.npz")
    names = np.load(out / "landmarks.npz")["photo"]
    np.savez_compressed(
        out / "features.npz",
        features=photos.features,
        letter=photos.letters,
        person=photos.person,
        photo=names[photos.usable],
    )
    with (out / "detection.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["person", "images_read", "hand_found", "two_hands_found", "common_hand_label"])
        for p in person_order(photos.all_person):
            rows = photos.all_person == p
            writer.writerow(
                [p, rows.sum(), photos.usable[rows].sum(), photos.two_hands[rows].sum(), photos.hand_of[p]]
            )


# ---------- sign-check sheets ----------


def sheet(cells: Sequence[tuple[str, Path | None]]) -> Image.Image:
    """A grid of photos, each under its intended letter. Nothing else, so the check stays blind."""
    width, height = CELL
    rows = -(-len(cells) // COLUMNS)
    page = Image.new(
        "RGB", (GAP + COLUMNS * (width + GAP), GAP + rows * (LABEL_HEIGHT + height + GAP)), "white"
    )
    draw = ImageDraw.Draw(page)
    big, small = ImageFont.load_default(size=64), ImageFont.load_default(size=32)
    for i, (letter, path) in enumerate(cells):
        x = GAP + (i % COLUMNS) * (width + GAP)
        y = GAP + (i // COLUMNS) * (LABEL_HEIGHT + height + GAP)
        centre = x + width // 2
        draw.text((centre, y + LABEL_HEIGHT // 2), letter.upper(), fill="black", font=big, anchor="mm")
        if path is None:
            draw.text((centre, y + LABEL_HEIGHT + height // 2), "no photo", fill="black", font=small, anchor="mm")
            continue
        with Image.open(path) as opened:
            picture = ImageOps.contain(ImageOps.exif_transpose(opened).convert("RGB"), CELL)
        page.paste(picture, (centre - picture.width // 2, y + LABEL_HEIGHT + (height - picture.height) // 2))
    return page


def make_sheets(images: Path, out: Path) -> None:
    """sign-check/person-NN.png and sheet-photos.csv, which records the photo in every cell."""
    folder = out / "sign-check"
    folder.mkdir(parents=True, exist_ok=True)
    photos = find_photos(images)
    shown: list[tuple[str, str, str]] = []
    for number, _ in numbered_folders(images):
        person = person_id(number)
        cells = [
            (letter, middle_photo([p.path for p in photos if p.person == person and p.letter == letter]))
            for letter in LETTERS
        ]
        sheet(cells).save(folder / f"person-{number:02d}.png")
        shown += [(person, letter, str(path.relative_to(images)) if path else "") for letter, path in cells]
    with (folder / "sheet-photos.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["person", "letter", "file"])
        writer.writerows(shown)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "sheets"))
    parser.add_argument("--images", type=Path, default=DATA_DIR / "raw" / "images")
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    if args.step == "extract":
        extract(args.images, args.out)
    else:
        make_sheets(args.images, args.out)


if __name__ == "__main__":
    main()
