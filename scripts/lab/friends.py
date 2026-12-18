"""The friends' recordings and the friends experiment's shared design: who is held out, the folds, the jobs and the decision."""

import hashlib
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from lab.asl_hg_photos import Photos, held_own
from lab.takes import TakeReading, letter_accuracy, read_takes
from lab.training import (
    LETTERS,
    NAME,
    RECORDINGS,
    ROOT,
    LetterMLP,
    OtherSigners,
    Scores,
    Settings,
    Take,
    export_onnx,
    fit_model,
    load_exclusions,
    load_takes,
    probabilities,
    stack,
)

DATASETS = Path("~/Datasets").expanduser()

HELD_OUT = ("p4", "p6", "p9")

TRAINING = ("p5", "p7", "p8", "p10", "p11", "p12", "p13", "p14")

HELD_OUT_FOLDER = "held-out-recordings"

HELD_OUT_DIR = DATASETS / HELD_OUT_FOLDER

OUT_DIR = DATASETS / "friends-retrain"

RAW = OUT_DIR / "results.pkl"

SHIPPED_SHA1 = "426b1382cc043317fcb90038d64da7b7bad196ab"

# The shipped model's own people; every friend code (p4 to p14) is filtered out of the baseline.
SHIPPED_PEOPLE = ("p1", "p3")

FRIEND_CODES = tuple(f"p{n}" for n in range(4, 15))

SEEDS = (0, 1, 2)

FOLDS = 5

KINDS = ("baseline", "candidate")

DECISION_PASS = "**Decision: every check passed; the candidate replaces `letters.onnx` (`friends_retrain.py ship`).**"

DECISION_FAIL = "**Decision: at least one check failed; the shipped model stays.**"


class Stamped(Protocol):
    person: str
    letter: int
    stamp: str


@dataclass
class TakeName:
    """A take known by its file name only."""

    person: str
    letter: int
    stamp: str


def take_names(folder: Path) -> list[TakeName]:
    """The letter takes in `folder` by name, without opening any file (J and Z skipped, as load_takes does)."""
    out = []
    for path in sorted(folder.glob("p*_letter_*.json")):
        match = NAME.fullmatch(path.name)
        if match is not None and match[2] in LETTERS:
            out.append(TakeName(match[1], LETTERS.index(match[2]), match[3]))
    return out


def first_takes[T: Stamped](takes: Sequence[T]) -> list[T]:
    """Each person's take with the earliest timestamp of each letter, in the input order."""
    first: dict[tuple[str, int], T] = {}
    for t in takes:
        key = (t.person, t.letter)
        if key not in first or t.stamp < first[key].stamp:
            first[key] = t
    keep = {id(t) for t in first.values()}
    return [t for t in takes if id(t) in keep]


def code_number(code: str) -> int:
    return int(code[1:])


def check_own_codes(people: Sequence[str]) -> None:
    """Only p1, p3 and reviewed training friends may be in own-recordings."""
    wrong = sorted(set(people) - set(SHIPPED_PEOPLE) - set(TRAINING), key=code_number)
    if wrong:
        raise SystemExit(f"own-recordings holds takes of {', '.join(wrong)}, who may not train under the rule")


def training_friends(takes: Sequence[Stamped]) -> list[str]:
    """The training friends with takes, sorted by code number."""
    return sorted({t.person for t in takes if t.person in FRIEND_CODES}, key=code_number)


def friend_folds(friends: Sequence[str]) -> dict[str, int]:
    """Training friend i (counting from 0, sorted by code number) is left out in fold i mod 5."""
    return {code: i % FOLDS for i, code in enumerate(sorted(friends, key=code_number))}


def left_out(takes: Sequence[Stamped], fold: int) -> list[str]:
    folds = friend_folds(training_friends(takes))
    return [code for code, f in folds.items() if f == fold]


def training_takes(takes: Sequence[Take], kind: str, fold: int | None) -> list[Take]:
    """The own takes one model trains on, in file order. `fold` None means trained on everything.

    Baseline: p1 and p3 only (friend codes filtered out). Candidate: the same plus the training friends
    who are not left out. Both lose the fold's held-out p1 round or p3.
    """
    held = held_own(takes, fold)[0] if fold is not None else []
    out_friends = set(left_out(takes, fold)) if fold is not None else set()
    out = []
    for t in takes:
        if any(t is h for h in held):
            continue
        if t.person in FRIEND_CODES and (kind == "baseline" or t.person in out_friends):
            continue
        out.append(t)
    return out


def letters_text(letters: Sequence[int]) -> str:
    counts = Counter(letters)
    text = "".join(LETTERS[k].upper() for k in sorted(counts))
    repeated = [f"{LETTERS[k].upper()} x{n}" for k, n in sorted(counts.items()) if n > 1]
    return text + (f"; {', '.join(repeated)}" if repeated else "")


def load_own() -> list[Take]:
    takes = load_takes(RECORDINGS, load_exclusions(RECORDINGS / "exclusions.csv"))
    check_own_codes([t.person for t in takes])
    return takes


def load_held_out(folder: Path = HELD_OUT_DIR) -> dict[str, list[Take]]:
    """Held-out strangers' first takes, as recorded (no exclusions)."""
    takes = load_takes(folder)
    stray = sorted({t.person for t in takes} - set(HELD_OUT), key=code_number)
    if stray:
        raise SystemExit(f"the held-out folder holds takes of {', '.join(stray)}")
    return {code: first_takes([t for t in takes if t.person == code]) for code in HELD_OUT if any(t.person == code for t in takes)}


def fit_takes(takes: Sequence[Take], others: OtherSigners, photos: Photos, settings: Settings) -> LetterMLP:
    """The shipped recipe: own takes, mined rows as SHIPPED_MIX sized by the own takes, ASL-HG as extra rows."""
    x, y = stack([t.features for t in takes], [t.letter for t in takes])
    return fit_model(x, y, settings, others, (photos.features, photos.letters))


def exported(model: LetterMLP, folder: Path) -> Path:
    """The model saved as the shipped letters.onnx is (export_onnx strips build paths)."""
    path = folder / "letters.onnx"
    export_onnx(model, path)
    return path


def sha1_of(model: LetterMLP) -> str:
    with tempfile.TemporaryDirectory() as folder:
        return hashlib.sha1(exported(model, Path(folder)).read_bytes()).hexdigest()


def read_people(model: LetterMLP, people: dict[str, list[Take]]) -> dict[str, list[TakeReading]]:
    return {code: read_takes(lambda x: probabilities(model, x), takes) for code, takes in people.items()}


Job = tuple[str, int, int | None]  # kind, seed, fold (None: trained on everything)


@dataclass
class EverythingResult:
    held_out: dict[str, list[TakeReading]]


@dataclass
class FoldResult:
    friends: dict[str, list[TakeReading]]  # left-out training friends' first takes
    strangers: np.ndarray  # row indices into OtherSigners (the held-out group)
    stranger_predicted: np.ndarray
    own: Scores | None  # the held-out p1 round or p3; None for fold 4
    own_name: str


Result = EverythingResult | FoldResult


def all_jobs() -> list[Job]:
    folds: list[int | None] = [None, *range(FOLDS)]
    return [(k, s, f) for s in SEEDS for k in KINDS for f in folds]


def letter_mean(readings: Sequence[TakeReading], smoothed: bool = False, skip: str = "") -> float:
    """Per-letter mean over the letters scored (each letter counts the same), skipping `skip`."""
    kept = [r for r in readings if LETTERS[r.letter] not in skip]
    return float(np.mean(list(letter_accuracy(kept, smoothed).values())))


@dataclass
class Check:
    name: str
    baseline: str
    candidate: str
    allowed: str
    passed: bool


def tests_pass() -> bool:
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode == 0
