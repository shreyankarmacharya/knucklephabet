"""ASL-HG's photos as hand points: detecting the hand, loading the photos, and splitting them by person."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import POINTS, Clip, Hand, TrackedHand, choose_hand, letter_features
from lab.training import (
    LETTERS,
    Take,
)

DATA_DIR = Path("~/Datasets/asl-hg").expanduser()

LANDMARKS = DATA_DIR / "landmarks.npz"

MODEL = DATA_DIR / "model" / "hand_landmarker.task"

# Letters ASL-HG signs facing another way from ours (see convention_lines): left out of training and of
# the ASL-HG measures by the preregistration's amendment.
TURNED = "ghpq"


def detect(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    """Hand Landmarker on each photo, as the site runs it but in IMAGE mode (photos have no video).

    Stores up to 2 hands per photo: points (n, 2, 21, 3) NaN where absent, labels, scores, and the
    picture's width and height after EXIF rotation (phones store portrait photos turned).
    """
    import mediapipe as mp  # only for extraction: uv run --with mediapipe
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image, ImageOps

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    n = len(paths)
    points = np.full((n, 2, POINTS, 3), np.nan, dtype=np.float32)
    labels = np.full((n, 2), "", dtype="<U5")
    scores = np.zeros((n, 2), dtype=np.float32)
    size = np.zeros((n, 2), dtype=np.int64)
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for i, path in enumerate(paths):
            with Image.open(path) as opened:
                picture = ImageOps.exif_transpose(opened).convert("RGB")
            size[i] = picture.size
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(picture)))
            for h, (marks, side) in enumerate(zip(result.hand_landmarks[:2], result.handedness[:2])):
                points[i, h] = [(p.x, p.y, p.z) for p in marks]
                labels[i, h] = side[0].category_name
                scores[i, h] = side[0].score
            if i % 1000 == 0:
                print(f"{i} of {n}", flush=True)
    return {"points": points, "labels": labels, "scores": scores, "size": size}


def hands_of(points: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> list[TrackedHand]:
    return [
        {"handedness": str(labels[h]), "score": float(scores[h]), "landmarks": points[h]}
        for h in range(len(labels))
        if labels[h]
    ]


def signing_hands(person: np.ndarray, labels: np.ndarray) -> dict[str, Hand]:
    """Each person's signing hand: the label MediaPipe gives most often on photos with one hand."""
    out: dict[str, Hand] = {}
    for p in np.unique(person):
        one = labels[(person == p) & (labels[:, 1] == "")][:, 0]
        counts = Counter(one.tolist())
        out[str(p)] = "left" if counts["Left"] > counts["Right"] else "right"
    return out


@dataclass
class Photos:
    features: np.ndarray  # (usable photos, 63)
    letters: np.ndarray
    person: np.ndarray
    # Every photo, usable or not, for the detection table.
    all_person: np.ndarray
    all_letter: np.ndarray
    usable: np.ndarray  # bool per photo
    two_hands: np.ndarray  # bool per photo
    hand_of: dict[str, Hand]


def photo_features(
    points: np.ndarray, labels: np.ndarray, scores: np.ndarray, size: np.ndarray, hand: Hand
) -> np.ndarray | None:
    """Section 5 features of one photo (spec step 1 picks the hand), or None when there is no usable hand."""
    chosen = choose_hand(hands_of(points, labels, scores), hand)
    clip = Clip(chosen[None], None, float(size[0] / size[1]), hand)
    rows = letter_features(clip)
    return rows[0] if len(rows) else None


def load_photos(path: Path = LANDMARKS) -> Photos:
    # Read each array once: indexing an npz file entry reloads the whole array every time.
    data = dict(np.load(path))
    person, letter, labels = data["person"], data["letter"], data["labels"]
    hand_of = signing_hands(person, labels)
    rows = [
        photo_features(data["points"][i], labels[i], data["scores"][i], data["size"][i], hand_of[str(person[i])])
        for i in range(len(person))
    ]
    usable = np.array([r is not None for r in rows])
    features = np.array([r for r in rows if r is not None], dtype=np.float32).reshape(-1, 63)
    return Photos(
        features, letter[usable], person[usable], person, letter, usable, labels[:, 1] != "", hand_of
    )


def without_turned(photos: Photos) -> Photos:
    """The usable photos of the 20 letters whose direction matches ours; the detection arrays stay whole."""
    keep = np.array([LETTERS[i] not in TURNED for i in photos.letters])
    return Photos(
        photos.features[keep], photos.letters[keep], photos.person[keep], photos.all_person, photos.all_letter,
        photos.usable, photos.two_hands, photos.hand_of,
    )


def person_order(people: np.ndarray) -> list[str]:
    return sorted({str(p) for p in people}, key=lambda p: int(p[1:]))


def fold_of_people(people: np.ndarray) -> dict[str, int]:
    """The preregistered folds: sorted IDs in pairs, the 1st and 2nd in fold 0 and so on."""
    return {p: i // 2 for i, p in enumerate(person_order(people))}


def held_own(takes: Sequence[Take], fold: int) -> tuple[list[Take], str]:
    if fold < 3:
        return [t for t in takes if t.person == "p1" and t.round == fold], f"p1 round {fold}"
    if fold == 3:
        return [t for t in takes if t.person == "p3"], "p3"
    return [], "none"
