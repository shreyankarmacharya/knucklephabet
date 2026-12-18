"""ASL Hands photos as new hands for the letter model: the preregistered rule.

Rule: docs/preregistration-asl-hands.md, with its folder 8 amendment. Drop list: the "Drop list" section
of docs/asl-hands-sign-check.md. It runs once, after the friends retrain's result and the sign check
are committed. Raw results stay in ~/Datasets/asl-hands-retrain/; only numbers go in
results/asl-hands.md.

The baseline is the recipe of the letters.onnx shipped when this runs, which the friends retrain
decided. `--baseline` names it, and every step first checks that the choice agrees with
results/friends-retrain.md (its decision line, and for the friends recipe its "Shipped:" sha1) and
with the sha1 of models/letters.onnx, and that those files and the sign check are
committed.

    asl-hg:  the ASL-HG recipe (p1 and p3, mined rows, ASL-HG photos); the friends candidate failed
    friends: the friends recipe (the same plus the training friends); the friends candidate shipped

    uv run python scripts/asl_hands_retrain.py selfcheck --baseline B          # baseline, everything, seed 0: sha1
    uv run python scripts/asl_hands_retrain.py run --baseline B --dry-run      # what each fold trains on; trains nothing
    uv run python scripts/asl_hands_retrain.py run --baseline B [--workers N]  # 3 seeds x (5 folds + everything) x 2
    uv run python scripts/asl_hands_retrain.py report --baseline B             # runs the tests (check 5), writes results
    uv run python scripts/asl_hands_retrain.py ship --baseline B               # only if the report passed

A non-empty drop list is written in that section as bullet lines, one per drop:

    - H03 G                (person-letter judged wrong: all of that person's G photos leave)
    - G for everyone       (a letter judged wrong for at least half of the people)

A letter with person-letter drops for at least half of the people is dropped for everyone even if the
second kind of line is missing. A section saying **None.** with no bullet lines means no drops.
"""

import argparse
import csv
import hashlib
import pickle
import re
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

import lab.friends as fr
from lab.asl_hands_photos import DATA_DIR as HANDS_DIR
from lab.asl_hands_photos import person_id
from lab.asl_hg_photos import Photos, held_own, load_photos, without_turned
from lab.friends import (
    DATASETS,
    HELD_OUT,
    Check,
    code_number,
    first_takes,
    friend_folds,
    letter_mean,
    letters_text,
    read_people,
    sha1_of,
    take_names,
    training_friends,
)
from lab.report import pct, spread
from lab.takes import TakeReading, accuracy, letter_accuracy
from lab.training import (
    LETTERS,
    ROOT,
    LetterMLP,
    OtherSigners,
    Scores,
    Settings,
    Take,
    fit_model,
    frame_letter_accuracy,
    load_other_signers,
    merge,
    per_letter,
    probabilities,
    score,
    ship_onnx,
    stack,
)

OUT_DIR = DATASETS / "asl-hands-retrain"
FEATURES = HANDS_DIR / "features.npz"
DETECTION = HANDS_DIR / "detection.csv"
RESULTS = ROOT / "results" / "asl-hands.md"
FRIENDS_RESULTS = Path("results") / "friends-retrain.md"
SIGN_CHECK = Path("docs") / "asl-hands-sign-check.md"
ONNX = Path("models") / "letters.onnx"
# Must be committed and unchanged before any step runs (paths relative to the repo root).
COMMITTED = (FRIENDS_RESULTS, SIGN_CHECK, ONNX)
ASL_HG_SHA1 = fr.SHIPPED_SHA1
BASELINES = ("asl-hg", "friends")
# Folder 8 is a byte-for-byte copy of folder 3 (the preregistration's amendment).
COPY = person_id(8)
SEEDS = fr.SEEDS
FOLDS = fr.FOLDS
KINDS = fr.KINDS
MIN_GAIN = 0.01  # check 1: at least 1.0 point
LETTER_DROP = 0.10  # check 3: no p1 letter more than 10 points below
NOTED_LETTERS = "npst"  # named in the rule's context tables
SHIPPED_LINE = re.compile(r"^Shipped: .*sha1 `([0-9a-f]{40})`")
DROP_PERSON = re.compile(r"^- (H\d{2}) ([A-Z])$")
DROP_LETTER = re.compile(r"^- ([A-Z]) for everyone$")
DECISION_PASS = "**Decision: every check passed; the candidate replaces `letters.onnx` (`asl_hands_retrain.py ship`).**"
DECISION_FAIL = "**Decision: at least one check failed; the shipped model stays.**"
NOTICE = (
    "If the candidate ships, the site's credits and the README must say that the letter model was trained "
    "partly on the ASL Hands database (Kaggle `piotrpopis/asl-hands`, ODbL-1.0), citing Chwesiuk and Popis, "
    '"The ASL Dataset for Real-Time Recognition and Integration with LLM Services", International Journal '
    "of Electronics and Telecommunications, 2024, DOI 10.24425/ijet.2024.152513."
)


def baseline_line(baseline: str) -> str:
    return f"Baseline recipe: `{baseline}`."


# ---------- checks before anything else ----------


def readiness_problems(root: Path = ROOT) -> list[str]:
    """The friends retrain's result, the sign check and the shipped model must be committed, unchanged."""
    problems = []
    for path in COMMITTED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=root, capture_output=True)
        if tracked.returncode != 0:
            problems.append(f"{path} is not committed")
            continue
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=root, capture_output=True)
        if changed.returncode != 0:
            problems.append(f"{path} has changes that are not committed")
    return problems


def friends_decision(text: str) -> str | None:
    """The recipe the friends retrain left shipped: "friends" if it passed, "asl-hg" if it failed."""
    lines = text.splitlines()
    passed, failed = fr.DECISION_PASS in lines, fr.DECISION_FAIL in lines
    if passed == failed:
        return None
    return "friends" if passed else "asl-hg"


def shipped_shas(text: str) -> list[str]:
    return [m[1] for line in text.splitlines() if (m := SHIPPED_LINE.match(line))]


def agreement_problems(baseline: str, friends_text: str, onnx_sha: str) -> tuple[str | None, list[str]]:
    """The sha1 the baseline must reproduce, and how the choice disagrees with the friends result and the file."""
    problems = []
    decided = friends_decision(friends_text)
    if decided is None:
        problems.append(f"{FRIENDS_RESULTS} does not have exactly one decision line")
    elif decided != baseline:
        problems.append(f"--baseline {baseline}, but {FRIENDS_RESULTS} left the {decided} recipe shipped")
    shas = shipped_shas(friends_text)
    expected: str | None = None
    if baseline == "asl-hg":
        expected = ASL_HG_SHA1
        if shas:
            problems.append(f"{FRIENDS_RESULTS} has a 'Shipped:' line, so the ASL-HG recipe is no longer shipped")
    elif len(shas) == 1:
        expected = shas[0]
    else:
        problems.append(
            f"{FRIENDS_RESULTS} has {len(shas)} 'Shipped:' lines; the friends recipe needs exactly one "
            "(run friends_retrain.py ship and commit its result first)"
        )
    if expected is not None and onnx_sha != expected:
        problems.append(f"{ONNX} has sha1 {onnx_sha}, not the {baseline} recipe's {expected}")
    return expected, problems


def hard_checks(baseline: str, root: Path = ROOT) -> str:
    """Stops unless everything agrees; returns the sha1 the baseline (everything, seed 0) must have."""
    problems = readiness_problems(root)
    friends = root / FRIENDS_RESULTS
    onnx = root / ONNX
    if friends.exists() and onnx.exists():
        expected, more = agreement_problems(baseline, friends.read_text(), hashlib.sha1(onnx.read_bytes()).hexdigest())
        problems += more
    else:
        expected = None
        problems += [f"{p.relative_to(root)} is missing" for p in (friends, onnx) if not p.exists()]
    if problems or expected is None:
        raise SystemExit("stopped before anything else: " + "; ".join(problems))
    return expected


def data_problems(takes: Sequence[Take]) -> list[str]:
    problems = []
    if not training_friends(takes):
        problems.append("no training friend has takes in own-recordings")
    if any(t.person == "p7" and LETTERS[t.letter] == "x" for t in takes):
        problems.append("own-recordings holds p7's X take, which stays out (owner's decision, 2026-12-10)")
    return problems


# ---------- the sign check's drop list ----------


@dataclass(frozen=True)
class DropList:
    person_letters: frozenset[tuple[str, int]] = frozenset()
    letters: frozenset[int] = frozenset()  # dropped for everyone


def drop_section(text: str) -> list[str]:
    lines = text.splitlines()
    if "## Drop list" not in lines:
        raise SystemExit(f"{SIGN_CHECK} has no '## Drop list' section")
    start = lines.index("## Drop list") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [line.strip() for line in lines[start:end] if line.strip()]


def parse_drop_list(text: str) -> DropList:
    """The drop list from the sign check's committed summary (see the module docstring for the format)."""
    section = drop_section(text)
    bullets = [line for line in section if line.startswith("- ")]
    if not bullets:
        if not section or not section[0].startswith("**None.**"):
            raise SystemExit(f"the drop list in {SIGN_CHECK} neither says **None.** nor lists drops")
        return DropList()
    if section[0].startswith("**None.**"):
        raise SystemExit(f"the drop list in {SIGN_CHECK} says **None.** but also lists drops")
    pairs: set[tuple[str, int]] = set()
    letters: set[int] = set()
    for line in bullets:
        person, letter = DROP_PERSON.match(line), DROP_LETTER.match(line)
        name = (person[2] if person else letter[1] if letter else "").lower()
        if len(name) != 1 or name not in LETTERS:
            raise SystemExit(f"cannot read the drop list line {line!r} in {SIGN_CHECK}")
        if person:
            pairs.add((person[1], LETTERS.index(name)))
        else:
            letters.add(LETTERS.index(name))
    return DropList(frozenset(pairs), frozenset(letters))


def with_letter_rule(drops: DropList, people: Sequence[str]) -> DropList:
    """Adds every letter judged wrong for at least half of the people, dropped for everyone."""
    unknown = sorted({p for p, _ in drops.person_letters} - set(people))
    if unknown:
        raise SystemExit(f"the drop list names {', '.join(unknown)}, who are not among the ASL Hands people")
    counts = np.bincount(np.array([k for _, k in drops.person_letters], dtype=np.int64), minlength=len(LETTERS))
    half = {int(k) for k in np.flatnonzero(2 * counts >= len(people)) if counts[k] > 0}
    return DropList(drops.person_letters, drops.letters | frozenset(half))


def drop_text(drops: DropList) -> str:
    parts = [f"{p} {LETTERS[k].upper()}" for p, k in sorted(drops.person_letters)]
    parts += [f"{LETTERS[k].upper()} for everyone" for k in sorted(drops.letters)]
    return ", ".join(parts) or "none"


# ---------- ASL Hands people and rows ----------


def hands_people(people: Sequence[str]) -> list[str]:
    """The person folders in folder order, without folder 8 (the copy of folder 3)."""
    return sorted({p for p in people if p != COPY}, key=lambda p: int(p[1:]))


def hands_folds(people: Sequence[str]) -> dict[str, int]:
    """Person i (counting from 0 in folder order, folder 8 skipped) is held out in fold i mod 5."""
    return {p: i % FOLDS for i, p in enumerate(hands_people(people))}


@dataclass
class HandsRows:
    features: np.ndarray  # (usable photos that survive the drops, 63)
    letters: np.ndarray
    person: np.ndarray
    fold: np.ndarray  # the fold that holds each row's person out


def hands_rows(
    features: np.ndarray, letters: np.ndarray, person: np.ndarray, people: Sequence[str], drops: DropList
) -> HandsRows:
    folds = hands_folds(people)
    keep = np.array([
        str(p) in folds and int(k) not in drops.letters and (str(p), int(k)) not in drops.person_letters
        for p, k in zip(person, letters)
    ], dtype=bool)
    kept = person[keep]
    return HandsRows(
        features[keep].astype(np.float32), letters[keep], kept, np.array([folds[str(p)] for p in kept], dtype=np.int64)
    )


@dataclass
class Detection:
    person: str
    read: int
    found: int


def load_detection(path: Path = DETECTION) -> list[Detection]:
    with path.open() as handle:
        return [Detection(r["person"], int(r["images_read"]), int(r["hand_found"])) for r in csv.DictReader(handle)]


def load_hands(drops: DropList) -> tuple[HandsRows, list[str], DropList]:
    """Every usable ASL Hands photo that survives the drop list; the people (folder order); the drops applied."""
    people = hands_people([d.person for d in load_detection()])
    applied = with_letter_rule(drops, people)
    data = dict(np.load(FEATURES))
    return hands_rows(data["features"], data["letter"], data["person"], people, applied), people, applied


# ---------- who trains and who is scored ----------


def own_kind(baseline: str) -> str:
    """The friends_retrain.training_takes kind that gives the baseline recipe's own takes."""
    return "candidate" if baseline == "friends" else "baseline"


def own_training(takes: Sequence[Take], baseline: str, fold: int | None) -> list[Take]:
    """Own takes both models train on: the fold's p1 round or p3 out, and under the friends recipe the
    fold's friends out; under the ASL-HG recipe no friend trains at all."""
    return fr.training_takes(list(takes), own_kind(baseline), fold)


def scored_friends(takes: Sequence[Take], baseline: str, fold: int) -> list[str]:
    """Friends neither model in this fold trained on, whose first takes it reads. The rule uses each
    friend's reading from fold i mod 5 only; under the ASL-HG recipe every fold also reads the others."""
    if baseline == "friends":
        return fr.left_out(takes, fold)
    return training_friends(takes)


def friend_takes(takes: Sequence[Take], code: str) -> list[Take]:
    """The first take of each letter, exclusions applied (as in the friends retrain)."""
    return first_takes([t for t in takes if t.person == code])


# ---------- data and training ----------


@dataclass
class Data:
    takes: list[Take]  # own-recordings: p1, p3 and the training friends, exclusions applied
    others: OtherSigners
    photos: Photos  # ASL-HG, 20 letters
    hands: HandsRows
    held_out: dict[str, list[Take]]  # first takes of p4, p6 and p9 (context only)
    people: list[str] = field(default_factory=list)  # ASL Hands, folder order
    drops: DropList = field(default_factory=DropList)


def load_data(with_held_out: bool, root: Path = ROOT) -> Data:
    takes = fr.load_own()
    problems = data_problems(takes)
    if problems:
        raise SystemExit("not ready: " + "; ".join(problems))
    others = load_other_signers()
    if others is None:
        raise SystemExit("mined letters are missing (scripts/mine_letters.py)")
    hands, people, drops = load_hands(parse_drop_list((root / SIGN_CHECK).read_text()))
    held = fr.load_held_out() if with_held_out else {}
    return Data(takes, others, without_turned(load_photos()), hands, held, people, drops)


def candidate_extra(photos: Photos, hands: HandsRows, fold: int | None) -> tuple[np.ndarray, np.ndarray]:
    """ASL-HG photos (every fold) and the ASL Hands rows of people this fold does not hold out."""
    keep = hands.fold != fold if fold is not None else np.ones(len(hands.letters), dtype=bool)
    return (
        np.concatenate([photos.features, hands.features[keep]]).astype(np.float32),
        np.concatenate([photos.letters, hands.letters[keep]]),
    )


def fit(data: Data, baseline: str, kind: str, seed: int, fold: int | None, others: OtherSigners) -> LetterMLP:
    takes = own_training(data.takes, baseline, fold)
    if kind == "baseline":
        return fr.fit_takes(takes, others, data.photos, Settings(seed=seed))
    # Extra rows do not count toward the mined quota, so the mined sample stays the baseline's size.
    x, y = stack([t.features for t in takes], [t.letter for t in takes])
    return fit_model(x, y, Settings(seed=seed), others, candidate_extra(data.photos, data.hands, fold))


def train_everything(data: Data, baseline: str, kind: str, seed: int) -> LetterMLP:
    return fit(data, baseline, kind, seed, None, data.others)


Job = tuple[str, int, int | None]  # kind, seed, fold (None: trained on everything)


@dataclass
class EverythingResult:
    held_out: dict[str, list[TakeReading]]  # context only


@dataclass
class FoldResult:
    friends: dict[str, list[TakeReading]]  # friends neither model trained on, first takes
    strangers: np.ndarray  # row indices into OtherSigners (the held-out group)
    stranger_predicted: np.ndarray
    own: Scores | None  # the held-out p1 round or p3; None for fold 4
    own_name: str
    # Context only: the fold's held-out ASL Hands people, per photo.
    hands_person: np.ndarray
    hands_letters: np.ndarray
    hands_predicted: np.ndarray


Result = EverythingResult | FoldResult


def run_fold(data: Data, baseline: str, kind: str, seed: int, fold: int) -> FoldResult:
    group = data.others.groups == fold
    others = OtherSigners(data.others.features[~group], data.others.letters[~group], data.others.groups[~group])
    model = fit(data, baseline, kind, seed, fold, others)
    held, name = held_own(data.takes, fold)
    friends = {c: friend_takes(data.takes, c) for c in scored_friends(data.takes, baseline, fold)}
    rows = data.hands.fold == fold
    return FoldResult(
        read_people(model, friends),
        np.flatnonzero(group),
        probabilities(model, data.others.features[group]).argmax(axis=1),
        score(model, held) if held else None,
        name,
        data.hands.person[rows],
        data.hands.letters[rows],
        probabilities(model, data.hands.features[rows]).argmax(axis=1),
    )


def run_job(data: Data, baseline: str, job: Job) -> Result:
    kind, seed, fold = job
    if fold is None:
        return EverythingResult(read_people(train_everything(data, baseline, kind, seed), data.held_out))
    return run_fold(data, baseline, kind, seed, fold)


DATA: Data | None = None
BASELINE = ""


def _start_worker(baseline: str) -> None:
    global DATA, BASELINE
    torch.set_num_threads(1)
    DATA, BASELINE = load_data(with_held_out=True), baseline


def _worker_job(job: Job) -> tuple[Job, Result]:
    assert DATA is not None
    return job, run_job(DATA, BASELINE, job)


def all_jobs() -> list[Job]:
    return fr.all_jobs()


def raw_path(baseline: str) -> Path:
    return OUT_DIR / f"results-{baseline}.pkl"


def self_check_path(baseline: str) -> Path:
    return OUT_DIR / f"self-check-{baseline}.txt"


# ---------- steps ----------


def check_trained_sha(sha: str, expected: str) -> None:
    if sha != expected:
        raise SystemExit(f"baseline sha1 {sha} is not the shipped {expected}; stop and find out why")


def selfcheck(baseline: str) -> None:
    expected = hard_checks(baseline)
    sha = sha1_of(train_everything(load_data(with_held_out=False), baseline, "baseline", 0))
    print(f"baseline ({baseline}), seed 0, everything: sha1 {sha}")
    check_trained_sha(sha, expected)
    print("matches the shipped letters.onnx")


def run(baseline: str, workers: int) -> None:
    expected = hard_checks(baseline)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data(with_held_out=True)
    raw: dict[Job, Result] = pickle.loads(raw_path(baseline).read_bytes()) if raw_path(baseline).exists() else {}
    # Every run starts here, resumed or not: in this process with its default threads, as the shipped
    # file was built, and before any candidate number exists.
    model = train_everything(data, baseline, "baseline", 0)
    check_trained_sha(sha1_of(model), expected)
    first: Job = ("baseline", 0, None)
    if first not in raw:
        raw[first] = EverythingResult(read_people(model, data.held_out))
    self_check_path(baseline).write_text(
        f"Baseline ({baseline} recipe), seed 0, trained on everything: sha1 {expected}, the shipped letters.onnx.\n"
    )
    raw_path(baseline).write_bytes(pickle.dumps(raw))
    jobs = [j for j in all_jobs() if j not in raw]
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(baseline,)) as pool:
        for job, done in pool.map(_worker_job, jobs):
            raw[job] = done
            # Saved after every training, so a stopped run resumes where it was.
            raw_path(baseline).write_bytes(pickle.dumps(raw))
            print("done", job, flush=True)


def dry_run(baseline: str) -> list[str]:
    """What each fold trains on and scores. Training data are loaded; held-out takes by name only."""
    expected = hard_checks(baseline)
    data = load_data(with_held_out=False)
    takes, hands = data.takes, data.hands
    friends = training_friends(takes)
    folds = friend_folds(friends)
    held = first_takes([t for t in take_names(fr.HELD_OUT_DIR) if t.person in HELD_OUT])

    def by_person(chosen: Sequence[Take]) -> str:
        people = sorted({t.person for t in chosen}, key=code_number)
        return "; ".join(
            f"{p} {sum(t.person == p for t in chosen)} takes ({letters_text([t.letter for t in chosen if t.person == p])})"
            for p in people
        ) or "none"

    def hands_text(fold: int) -> str:
        rows = hands.fold == fold
        return ", ".join(f"{p} ({int((hands.person[rows] == p).sum())} photos)" for p in data.people if p in set(hands.person[rows].tolist())) or "none"

    lines = [
        "Dry run: nothing is trained and no held-out frame is read.",
        f"Baseline: the {baseline} recipe; on everything at seed 0 it must have sha1 {expected}.",
        f"ASL Hands: {len(data.people)} people (folder 8 left out), {len(hands.letters)} usable photos after the drop list.",
        f"Drop list (with the half-of-the-people rule): {drop_text(data.drops)}",
        f"Training friends (sorted, fold): {', '.join(f'{c} fold {folds[c]}' for c in friends)}",
        "Training friends train: " + ("yes, each left out of both models in their fold" if baseline == "friends" else "no, in no model"),
        "Every training: ASL-HG 20 letters, all 10 people; Settings() defaults; seeds " + ", ".join(map(str, SEEDS)) + ".",
        "",
    ]
    for fold in range(FOLDS):
        held_takes, name = held_own(takes, fold)
        lines += [
            f"Fold {fold}: mined signer group {fold} held out (read by both); own held out: {name}",
            f"  scored, held-out own: {by_person(held_takes)}",
            f"  trains, both: {by_person(own_training(takes, baseline, fold))}",
            f"  trains, candidate only: ASL Hands, {int((hands.fold != fold).sum())} photos",
            f"  ASL Hands held out (context only): {hands_text(fold)}",
            "  scored, training friends (first takes, rule): "
            + by_person([t for c in friends if folds[c] == fold for t in friend_takes(takes, c)]),
        ]
    lines += [
        "",
        "Trained on everything (both models, seeds " + ", ".join(map(str, SEEDS)) + "):",
        f"  trains, both: {by_person(own_training(takes, baseline, None))}",
        f"  trains, candidate only: ASL Hands, {len(hands.letters)} photos",
        "  scored, held-out strangers (context only, first takes, by file name): "
        + ("; ".join(
            f"{c} {sum(t.person == c for t in held)} takes ({letters_text([t.letter for t in held if t.person == c])})"
            for c in HELD_OUT if any(t.person == c for t in held)
        ) or "none"),
    ]
    return lines


# ---------- measures and the rule ----------


@dataclass
class Collected:
    """One model kind, per seed: the readings the rule uses. Nothing context-only is in here."""

    friends: list[dict[str, list[TakeReading]]]  # each friend read in fold i mod 5
    stranger_predicted: list[np.ndarray]
    p1: list[Scores]
    p3: list[Scores]


def collect(raw: dict[Job, Result], kind: str, mined_rows: int, folds: dict[str, int]) -> Collected:
    c = Collected([], [], [], [])
    for seed in SEEDS:
        results: list[FoldResult] = []
        for fold in range(FOLDS):
            r = raw[kind, seed, fold]
            assert isinstance(r, FoldResult)
            results.append(r)
        predicted = np.full(mined_rows, -1)
        own: dict[str, Scores] = {}
        for r in results:
            predicted[r.strangers] = r.stranger_predicted
            if r.own is not None:
                own[r.own_name] = r.own
        c.friends.append({code: results[f].friends[code] for code, f in folds.items()})
        c.stranger_predicted.append(predicted)
        c.p1.append(merge([s for name, s in own.items() if name.startswith("p1")]))
        c.p3.append(own["p3"])
    return c


@dataclass
class Measures:
    """One model kind, one value per seed for each measure the rule decides on."""

    friends: list[float]  # mean over training friends of the per-letter mean per frame
    strangers: list[float]  # stranger proxy, per-letter mean
    p1_frame: list[float]
    p1_smoothed: list[float]
    p1_letters: np.ndarray  # (seeds, letters) per frame, NaN where untested
    p3_frame: list[float]
    p3_smoothed: list[float]


def measures(c: Collected, mined_letters: np.ndarray) -> Measures:
    p1_letters = np.full((len(SEEDS), len(LETTERS)), np.nan)
    for i, s in enumerate(c.p1):
        for letter, value in frame_letter_accuracy(s).items():
            p1_letters[i, letter] = value
    return Measures(
        [float(np.mean([letter_mean(r) for r in people.values()])) for people in c.friends],
        [float(np.nanmean(per_letter(mined_letters, p))) for p in c.stranger_predicted],
        [s.correct / s.frames for s in c.p1],
        [s.smoothed_correct / s.frames for s in c.p1],
        p1_letters,
        [s.correct / s.frames for s in c.p3],
        [s.smoothed_correct / s.frames for s in c.p3],
    )


def checks(base: Measures, cand: Measures, tests_passed: bool) -> list[Check]:
    """One row per rule line (checks 1 to 5 of docs/preregistration-asl-hands.md). "Spread" is the baseline's
    largest minus smallest value over the seeds; every mean is over the seeds."""
    out: list[Check] = []

    def gain(b: Sequence[float], c: Sequence[float]) -> float:
        return float(np.mean(c) - np.mean(b))

    def level(name: str, b: Sequence[float], c: Sequence[float]) -> None:
        out.append(Check(name, pct(float(np.mean(b))), pct(float(np.mean(c))), f"-{pct(spread(b))}",
                         gain(b, c) >= -spread(b)))

    b, c = base.friends, cand.friends
    out.append(Check(
        "1. Training friends, mean over friends of the per-letter mean per frame (must gain)",
        pct(float(np.mean(b))), pct(float(np.mean(c))),
        f"+more than {pct(spread(b))} and at least {pct(MIN_GAIN)}",
        gain(b, c) > spread(b) and gain(b, c) >= MIN_GAIN,
    ))
    level("2. Stranger proxy (mined signer groups), per-letter mean", base.strangers, cand.strangers)
    level("3. p1 held-out rounds, per frame", base.p1_frame, cand.p1_frame)
    level("3. p1 held-out rounds, smoothed", base.p1_smoothed, cand.p1_smoothed)
    drops = np.nanmean(base.p1_letters, axis=0) - np.nanmean(cand.p1_letters, axis=0)
    worst = int(np.nanargmax(drops))
    out.append(Check(
        f"3. p1 worst letter ({LETTERS[worst].upper()}), per frame",
        pct(float(np.nanmean(base.p1_letters[:, worst]))), pct(float(np.nanmean(cand.p1_letters[:, worst]))),
        f"-{pct(LETTER_DROP)}", bool(drops[worst] <= LETTER_DROP),
    ))
    level("4. p3 held out, per frame", base.p3_frame, cand.p3_frame)
    level("4. p3 held out, smoothed", base.p3_smoothed, cand.p3_smoothed)
    out.append(Check("5. Python tests pass", "", "", "", tests_passed))
    return out


def tests_pass() -> bool:
    return fr.tests_pass()


# ---------- context only ----------


@dataclass
class Context:
    """One model kind, per seed. Read by the report's context section only, never by `checks`."""

    hands_person: list[np.ndarray]
    hands_letters: list[np.ndarray]
    hands_predicted: list[np.ndarray]
    held_out: list[dict[str, list[TakeReading]]]


def context(raw: dict[Job, Result], kind: str) -> Context:
    ctx = Context([], [], [], [])
    for seed in SEEDS:
        folds = [raw[kind, seed, f] for f in range(FOLDS)]
        everything = raw[kind, seed, None]
        assert all(isinstance(r, FoldResult) for r in folds) and isinstance(everything, EverythingResult)
        ctx.hands_person.append(np.concatenate([r.hands_person for r in folds if isinstance(r, FoldResult)]))
        ctx.hands_letters.append(np.concatenate([r.hands_letters for r in folds if isinstance(r, FoldResult)]))
        ctx.hands_predicted.append(np.concatenate([r.hands_predicted for r in folds if isinstance(r, FoldResult)]))
        ctx.held_out.append(everything.held_out)
    return ctx


def photo_letter_mean(letters: np.ndarray, predicted: np.ndarray) -> float:
    values = per_letter(letters, predicted)
    return float(np.nanmean(values)) if not np.isnan(values).all() else float("nan")


def letter_table(rows: Sequence[tuple[str, np.ndarray, np.ndarray]]) -> list[str]:
    """Per-letter table, one baseline and candidate column pair per group of people."""
    lines = [
        "| Letter | " + " | ".join(f"{name}, baseline | {name}, candidate" for name, _, _ in rows) + " |",
        "|---|" + "---|---|" * len(rows),
    ]
    for i, letter in enumerate(LETTERS):
        cells = []
        for _, b, c in rows:
            cells += [pct(float(np.nanmean(v[:, i]))) if not np.isnan(v[:, i]).all() else "-" for v in (b, c)]
        mark = " (noted)" if letter in NOTED_LETTERS else ""
        lines.append(f"| {letter.upper()}{mark} | " + " | ".join(cells) + " |")
    return lines


def people_letters(readings: Sequence[dict[str, list[TakeReading]]]) -> np.ndarray:
    """(seeds, letters): per letter, the mean over people who signed it of their per-frame accuracy."""
    out = np.full((len(readings), len(LETTERS)), np.nan)
    for i, people in enumerate(readings):
        per = [letter_accuracy(r) for r in people.values()]
        for k in range(len(LETTERS)):
            values = [p[k] for p in per if k in p]
            if values:
                out[i, k] = float(np.mean(values))
    return out


def context_lines(collected: dict[str, Collected], m: dict[str, Measures], ctx: dict[str, Context], people: Sequence[str]) -> list[str]:
    lines = [
        "## Context only (never part of the decision)",
        "",
        "### ASL Hands held-out people, per-letter mean per photo (mean over seeds)",
        "",
        "Each person is read by the fold models that hold them out of the candidate; the baseline never trains on ASL Hands.",
        "",
        "| Person | Photos | Baseline | Candidate |",
        "|---|---|---|---|",
    ]
    for p in people:
        cells = []
        for k in KINDS:
            c = ctx[k]
            values = [photo_letter_mean(c.hands_letters[s][c.hands_person[s] == p], c.hands_predicted[s][c.hands_person[s] == p]) for s in range(len(SEEDS))]
            cells.append(pct(float(np.mean(values))))
        lines.append(f"| {p} | {int((ctx['baseline'].hands_person[0] == p).sum())} | " + " | ".join(cells) + " |")
    means = {
        k: float(np.mean([np.mean([photo_letter_mean(c.hands_letters[s][c.hands_person[s] == p], c.hands_predicted[s][c.hands_person[s] == p]) for p in people]) for s in range(len(SEEDS))]))
        for k, c in ctx.items()
    }
    lines += [
        f"| Mean over people | | {pct(means['baseline'])} | {pct(means['candidate'])} |",
        "",
        "### Held-out strangers, both models trained on everything (mean over seeds)",
        "",
        "| Person | Letters scored | Per-letter mean per frame, baseline | candidate | Per-letter mean smoothed, baseline | candidate |",
        "|---|---|---|---|---|---|",
    ]
    held = list(ctx["baseline"].held_out[0])
    for p in held:
        cells = []
        for smoothed in (False, True):
            cells += [pct(float(np.mean([letter_mean(h[p], smoothed) for h in ctx[k].held_out]))) for k in KINDS]
        lines.append(f"| {p} | {letters_text([r.letter for r in ctx['baseline'].held_out[0][p]])} | " + " | ".join(cells) + " |")
    if not held:
        lines.append("| none | | | | | |")
    tables: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("Training friends", people_letters(collected["baseline"].friends), people_letters(collected["candidate"].friends)),
        ("p1 held-out rounds", m["baseline"].p1_letters, m["candidate"].p1_letters),
    ]
    if held:
        tables.append(("Held-out strangers", people_letters(ctx["baseline"].held_out), people_letters(ctx["candidate"].held_out)))

    def hands_letters(c: Context) -> np.ndarray:
        return np.array([per_letter(c.hands_letters[s], c.hands_predicted[s]) for s in range(len(SEEDS))])

    tables.append(("ASL Hands (per photo)", hands_letters(ctx["baseline"]), hands_letters(ctx["candidate"])))
    lines += [
        "",
        "### Per letter, per frame (mean over seeds)",
        "",
        "Training friends and held-out strangers: the mean over the people who signed the letter. "
        f"{', '.join(c.upper() for c in NOTED_LETTERS)} are marked because the rule names them.",
        "",
        *letter_table(tables),
        "",
    ]
    return lines


# ---------- report and ship ----------


def report(
    raw: dict[Job, Result],
    baseline: str,
    takes: Sequence[Take],
    others: OtherSigners,
    hands_people_list: Sequence[str],
    drops: DropList,
    tests_passed: bool,
    self_check: str,
    detection: Sequence[Detection] = (),
) -> str:
    missing = [j for j in all_jobs() if j not in raw]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(all_jobs())} trainings missing; finish `run` first")
    friends = training_friends(takes)
    folds = friend_folds(friends)
    collected = {k: collect(raw, k, len(others.letters), folds) for k in KINDS}
    m = {k: measures(collected[k], others.letters) for k in KINDS}
    result = checks(m["baseline"], m["candidate"], tests_passed)
    won = all(c.passed for c in result)
    ctx = {k: context(raw, k) for k in KINDS}
    hands_folds_of = hands_folds(hands_people_list)
    trained = own_training(takes, baseline, None)
    lines = [
        "# ASL Hands as new hands for the letter model",
        "",
        "Numbers only. Rule written first: `docs/preregistration-asl-hands.md` (with its folder 8 amendment). "
        "Generated by `scripts/asl_hands_retrain.py` (see its docstring).",
        "",
        baseline_line(baseline),
        "",
        self_check.strip() or "Self-check record missing.",
        "",
        "## Data",
        "",
        f"Drop list from `docs/asl-hands-sign-check.md`, with the half-of-the-people rule: {drop_text(drops)}.",
        "",
        "| ASL Hands person | Fold | Photos read | Hand found | Usable photos after the drop list |",
        "|---|---|---|---|---|",
    ]
    found = {d.person: d for d in detection}
    for p in hands_people_list:
        d = found.get(p)
        used = int((ctx["baseline"].hands_person[0] == p).sum())
        lines.append(f"| {p} | {hands_folds_of[p]} | {d.read if d else '-'} | {d.found if d else '-'} | {used} |")
    lines += [
        "",
        f"Folder 8 ({COPY}) is left out: it is a copy of folder 3.",
        "",
        "| Training friend | Fold | Takes in training | Letters scored (first takes) |",
        "|---|---|---|---|",
    ]
    readings0 = collected["baseline"].friends[0]
    for p in friends:
        count = sum(t.person == p for t in trained)
        lines.append(f"| {p} | {folds[p]} | {count or '-'} | {letters_text([r.letter for r in readings0[p]])} |")
    lines += [
        "",
        "## Rule",
        "",
        "Means over seeds " + ", ".join(map(str, SEEDS)) + ". 'Allowed' is the change the rule allows; the "
        "spread is the baseline's largest minus smallest value over the seeds.",
        "",
        "| Check | Baseline | Candidate | Allowed | Passed |",
        "|---|---|---|---|---|",
        *[f"| {c.name} | {c.baseline} | {c.candidate} | {c.allowed} | {'yes' if c.passed else 'no'} |" for c in result],
        "",
        DECISION_PASS if won else DECISION_FAIL,
        "",
    ]
    if won:
        lines += [NOTICE, ""]

    def smoothed_friends(k: str) -> list[float]:
        return [float(np.mean([letter_mean(r, smoothed=True) for r in ps.values()])) for ps in collected[k].friends]

    rows = [
        ("Training friends, per-letter mean per frame", m["baseline"].friends, m["candidate"].friends),
        ("Training friends, per-letter mean smoothed", smoothed_friends("baseline"), smoothed_friends("candidate")),
        ("Stranger proxy, per-letter mean", m["baseline"].strangers, m["candidate"].strangers),
        ("p1 held-out rounds, per frame", m["baseline"].p1_frame, m["candidate"].p1_frame),
        ("p1 held-out rounds, smoothed", m["baseline"].p1_smoothed, m["candidate"].p1_smoothed),
        ("p3, per frame", m["baseline"].p3_frame, m["candidate"].p3_frame),
        ("p3, smoothed", m["baseline"].p3_smoothed, m["candidate"].p3_smoothed),
    ]
    lines += [
        "## Per seed (baseline / candidate)",
        "",
        "| Measure | " + " | ".join(f"Seed {s}" for s in SEEDS) + " |",
        "|---|" + "---|" * len(SEEDS),
        *[f"| {name} | " + " | ".join(f"{pct(x)} / {pct(z)}" for x, z in zip(b, c)) + " |" for name, b, c in rows],
        "",
        "## Training friends by person (mean over seeds)",
        "",
        "| Person | Per frame, baseline | Per frame, candidate | Per-letter mean, baseline | Per-letter mean, candidate "
        "| Per-letter mean smoothed, baseline | Per-letter mean smoothed, candidate |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in friends:
        cells = []
        for value in (
            lambda r: accuracy(r)[0] / accuracy(r)[1],
            letter_mean,
            lambda r: letter_mean(r, smoothed=True),
        ):
            cells += [pct(float(np.mean([value(ps[p]) for ps in collected[k].friends]))) for k in KINDS]
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines += ["", *context_lines(collected, m, ctx, hands_people_list)]
    return "\n".join(lines)


def ship_allowed(report_text: str, baseline: str) -> bool:
    lines = report_text.splitlines()
    return DECISION_PASS in lines and DECISION_FAIL not in report_text and baseline_line(baseline) in lines


def ship(baseline: str) -> None:
    if not RESULTS.exists() or not ship_allowed(RESULTS.read_text(), baseline):
        raise SystemExit(f"{RESULTS.name} does not say every check passed with this baseline; the shipped model stays")
    hard_checks(baseline)
    model = train_everything(load_data(with_held_out=False), baseline, "candidate", 0)
    sha = ship_onnx(model)
    with RESULTS.open("a") as f:
        f.write(f"\nShipped: the candidate recipe on everything, seed 0, `models/letters.onnx` sha1 `{sha}`.\n")
    print(f"letters.onnx sha1 {sha}")
    print(NOTICE)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("selfcheck", "run", "report", "ship"))
    parser.add_argument("--baseline", choices=BASELINES, required=True, help="the recipe of the shipped letters.onnx")
    parser.add_argument("--dry-run", action="store_true", help="with run: list what each fold trains on and scores")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.dry_run and args.step != "run":
        parser.error("--dry-run goes with run")
    if args.step == "selfcheck":
        selfcheck(args.baseline)
    elif args.step == "run" and args.dry_run:
        print("\n".join(dry_run(args.baseline)))
    elif args.step == "run":
        run(args.baseline, args.workers)
    elif args.step == "report":
        hard_checks(args.baseline)
        data = load_data(with_held_out=False)
        raw: dict[Job, Result] = pickle.loads(raw_path(args.baseline).read_bytes())
        check = self_check_path(args.baseline)
        RESULTS.write_text(report(
            raw, args.baseline, data.takes, data.others, data.people, data.drops, tests_pass(),
            check.read_text() if check.exists() else "", load_detection(),
        ))
    else:
        ship(args.baseline)


if __name__ == "__main__":
    main()
