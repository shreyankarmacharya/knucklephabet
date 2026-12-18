"""Retraining the letter model with the training friends' takes: the preregistered rule.

Rule: docs/preregistration-retrain.md. It runs once, when the owner calls time on recording, on the
reviewed takes in ~/Datasets/own-recordings/ that day. Raw results stay in ~/Datasets/friends-retrain/;
only numbers go in results/friends-retrain.md.

    uv run python scripts/friends_retrain.py selfcheck        # baseline on everything, seed 0: sha1 must match
    uv run python scripts/friends_retrain.py run --dry-run    # what each fold trains on and scores; trains nothing
    uv run python scripts/friends_retrain.py run              # self-check, then 3 seeds x (5 folds + everything) x 2
    uv run python scripts/friends_retrain.py report           # runs the tests (check 6), writes the results file
    uv run python scripts/friends_retrain.py ship             # only if the report passed: candidate, seed 0, shipped

`selfcheck` and `run --dry-run` read no held-out frame. `run` reads the held-out strangers' takes, and
before any candidate number exists it checks that the baseline (seed 0, everything) is the shipped
file and, read through onnxruntime as new_person.py reads, reproduces results/p2-new-person.md and
results/p4-new-person.md exactly.
"""

import argparse
import hashlib
import pickle
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lab.asl_hg_photos import TURNED, Photos, held_own, load_photos, without_turned
from lab.friends import (
    DECISION_FAIL,
    DECISION_PASS,
    FOLDS,
    FRIEND_CODES,
    HELD_OUT,
    HELD_OUT_DIR,
    KINDS,
    OUT_DIR,
    RAW,
    SEEDS,
    SHIPPED_SHA1,
    Check,
    EverythingResult,
    FoldResult,
    Job,
    Result,
    all_jobs,
    code_number,
    exported,
    first_takes,
    fit_takes,
    friend_folds,
    left_out,
    letter_mean,
    letters_text,
    load_held_out,
    load_own,
    read_people,
    sha1_of,
    take_names,
    tests_pass,
    training_friends,
    training_takes,
)
from lab.report import count_pct, pct, spread
from lab.takes import TakeReading, accuracy, confusions, letter_accuracy, onnx_predictor, read_takes
from lab.training import (
    LETTERS,
    ROOT,
    LetterMLP,
    OtherSigners,
    Scores,
    Settings,
    Take,
    frame_letter_accuracy,
    load_other_signers,
    merge,
    per_letter,
    probabilities,
    score,
    ship_onnx,
)

SELF_CHECK = OUT_DIR / "self-check.txt"
ONNX = ROOT / "models" / "letters.onnx"
RESULTS = ROOT / "results" / "friends-retrain.md"
# The baseline at seed 0 is the shipped file, so it must give these files' "ASL-HG, shipped" rows.
NEW_PERSON_FILES = {"p6": ROOT / "results" / "p2-new-person.md", "p4": ROOT / "results" / "p4-new-person.md"}
SHIPPED_ROW = "| ASL-HG, shipped"
MIN_LETTERS = 12
MIN_GAIN = 0.01  # check 1: at least 1.0 point
HELD_OUT_LOSS = 0.02  # check 2: no held-out person 2.0 points or more below
LETTER_DROP = 0.10  # check 4: no p1 letter more than 10 points below
CONTEXT_LETTERS = "coe"  # left out of the context-only figure


# ---------- who trains and who is scored ----------


# ---------- data and training ----------


@dataclass
class Data:
    takes: list[Take]  # own-recordings: p1, p3 and the training friends, exclusions applied
    others: OtherSigners
    photos: Photos  # ASL-HG, 20 letters
    held_out: dict[str, list[Take]]  # first takes of p4, p6 and p9 (whoever recorded); no exclusions


def load_data(with_held_out: bool) -> Data:
    others = load_other_signers()
    if others is None:
        raise SystemExit("mined letters are missing (scripts/mine_letters.py)")
    return Data(load_own(), others, without_turned(load_photos()), load_held_out() if with_held_out else {})


def train_everything(data: Data, kind: str, seed: int) -> LetterMLP:
    return fit_takes(training_takes(data.takes, kind, None), data.others, data.photos, Settings(seed=seed))


def run_fold(data: Data, kind: str, seed: int, fold: int) -> FoldResult:
    group = data.others.groups == fold
    others = OtherSigners(data.others.features[~group], data.others.letters[~group], data.others.groups[~group])
    model = fit_takes(training_takes(data.takes, kind, fold), others, data.photos, Settings(seed=seed))
    held, name = held_own(data.takes, fold)
    friends = {c: first_takes([t for t in data.takes if t.person == c]) for c in left_out(data.takes, fold)}
    return FoldResult(
        read_people(model, friends),
        np.flatnonzero(group),
        probabilities(model, data.others.features[group]).argmax(axis=1),
        score(model, held) if held else None,
        name,
    )


def run_job(data: Data, job: Job) -> Result:
    kind, seed, fold = job
    if fold is None:
        return EverythingResult(read_people(train_everything(data, kind, seed), data.held_out))
    return run_fold(data, kind, seed, fold)


DATA: Data | None = None


def _start_worker() -> None:
    global DATA
    torch.set_num_threads(1)
    DATA = load_data(with_held_out=True)


def _worker_job(job: Job) -> tuple[Job, Result]:
    assert DATA is not None
    return job, run_job(DATA, job)


# ---------- checks before the run ----------


def readiness_problems(takes: Sequence[Take], held_out_codes: Sequence[str], root: Path = ROOT) -> list[str]:
    """What stops the run: no training friend with 12 letters, or a friend's new-person result not committed."""
    problems = []
    friends = training_friends(takes)
    if not any(len({t.letter for t in takes if t.person == c}) >= MIN_LETTERS for c in friends):
        problems.append(f"no training friend has {MIN_LETTERS} or more letters")
    for code in [*friends, *(c for c in held_out_codes if c == "p9")]:
        path = f"results/{code}-new-person.md"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=root, capture_output=True)
        if tracked.returncode != 0:
            problems.append(f"{path} (the shipped model on {code}) is not committed")
    return problems


def shipped_row(text: str) -> list[str]:
    row = next(line for line in text.splitlines() if line.startswith(SHIPPED_ROW))
    return [cell.strip() for cell in row.strip().strip("|").split("|")][1:5]


def new_person_cells(readings: Sequence[TakeReading]) -> list[str]:
    """The four figures of a new_person.py model row, formatted as it formats them."""
    per, smoothed = letter_accuracy(readings), letter_accuracy(readings, smoothed=True)
    return [
        count_pct(*accuracy(readings)),
        count_pct(*accuracy(readings, smoothed=True)),
        f"{100 * np.mean(list(per.values())):.1f}%",
        f"{100 * np.mean(list(smoothed.values())):.1f}%",
    ]


def self_check_problems(held_out: dict[str, list[TakeReading]], files: dict[str, Path] = NEW_PERSON_FILES) -> list[str]:
    """Differences between the baseline (seed 0, everything) and the committed new-person results."""
    problems = []
    for code, path in files.items():
        if code not in held_out:
            problems.append(f"{code} has no takes in the held-out folder")
            continue
        ours, theirs = new_person_cells(held_out[code]), shipped_row(path.read_text())
        if ours != theirs:
            problems.append(f"{code}: this script reads {ours}, {path.name} has {theirs}")
    return problems


def onnx_self_check(
    model: LetterMLP, held_out: dict[str, list[Take]], files: dict[str, Path] = NEW_PERSON_FILES
) -> tuple[str, list[str]]:
    """The exported model's sha1, and how its readings differ from the committed new-person rows.

    Read through onnxruntime with new_person.py's own reading code, so the comparison is exact.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = exported(model, Path(folder))
        predict = onnx_predictor(path)
        readings = {code: read_takes(predict, held_out[code]) for code in files if code in held_out}
        return hashlib.sha1(path.read_bytes()).hexdigest(), self_check_problems(readings, files)


# ---------- steps ----------


def selfcheck() -> None:
    sha = sha1_of(train_everything(load_data(with_held_out=False), "baseline", 0))
    print(f"baseline, seed 0, everything: sha1 {sha}")
    if sha != SHIPPED_SHA1:
        raise SystemExit(f"does not match the shipped letters.onnx ({SHIPPED_SHA1}); stop and find out why")
    print("matches the shipped letters.onnx")


def run(workers: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data(with_held_out=True)
    problems = readiness_problems(data.takes, list(data.held_out))
    if problems:
        raise SystemExit("not ready: " + "; ".join(problems))
    raw: dict[Job, Result] = pickle.loads(RAW.read_bytes()) if RAW.exists() else {}
    # Every run starts here, resumed or not: in this process with its default threads, as the shipped
    # file was built, and before any candidate number exists.
    model = train_everything(data, "baseline", 0)
    sha, problems = onnx_self_check(model, data.held_out)
    if sha != SHIPPED_SHA1:
        raise SystemExit(f"baseline sha1 {sha} is not the shipped {SHIPPED_SHA1}; stop and find out why")
    if problems:
        raise SystemExit("self-check failed, stop and find out why: " + "; ".join(problems))
    first: Job = ("baseline", 0, None)
    if first not in raw:
        raw[first] = EverythingResult(read_people(model, data.held_out))
    SELF_CHECK.write_text(
        f"Baseline, seed 0, trained on everything: sha1 {SHIPPED_SHA1} (the shipped letters.onnx). "
        "Read through onnxruntime, its p6 and p4 figures match results/p2-new-person.md and "
        "results/p4-new-person.md exactly.\n"
    )
    RAW.write_bytes(pickle.dumps(raw))
    jobs = [j for j in all_jobs() if j not in raw]
    with ProcessPoolExecutor(workers, initializer=_start_worker) as pool:
        for job, done in pool.map(_worker_job, jobs):
            raw[job] = done
            # Saved after every training, so a stopped run resumes where it was.
            RAW.write_bytes(pickle.dumps(raw))
            print("done", job, flush=True)


def dry_run() -> list[str]:
    """What each fold trains on and scores. Own takes are loaded (training data); held-out takes by name only."""
    takes = load_own()
    held = first_takes([t for t in take_names(HELD_OUT_DIR) if t.person in HELD_OUT])
    stray = sorted({t.person for t in take_names(HELD_OUT_DIR)} - set(HELD_OUT))
    friends = training_friends(takes)
    folds = friend_folds(friends)

    def by_person(chosen: Sequence[Take]) -> str:
        people = sorted({t.person for t in chosen}, key=code_number)
        return "; ".join(
            f"{p} {sum(t.person == p for t in chosen)} takes ({letters_text([t.letter for t in chosen if t.person == p])})"
            for p in people
        ) or "none"

    lines = [
        "Dry run: nothing is trained and no held-out frame is read.",
        f"Training friends (sorted, fold): {', '.join(f'{c} fold {folds[c]}' for c in friends) or 'none'}",
        f"Every training (both models, every fold): ASL-HG {len(LETTERS) - len(TURNED)} letters, all 10 people; "
        "Settings() defaults; seeds " + ", ".join(map(str, SEEDS)) + ".",
        "",
    ]
    for fold in range(FOLDS):
        held_takes, name = held_own(takes, fold)
        base = training_takes(takes, "baseline", fold)
        extra = [t for t in training_takes(takes, "candidate", fold) if t.person in FRIEND_CODES]
        lines += [
            f"Fold {fold}: mined signer group {fold} held out (read by both); own held out: {name}",
            f"  scored, held-out own: {by_person(held_takes)}",
            f"  trains, both: {by_person(base)}",
            f"  trains, candidate only: {by_person(extra)}",
            "  scored, left-out friends (first takes): "
            + by_person([t for c in left_out(takes, fold) for t in first_takes([t for t in takes if t.person == c])]),
        ]
    lines += [
        "",
        "Trained on everything (both models, seeds " + ", ".join(map(str, SEEDS)) + "):",
        f"  trains, both: {by_person(training_takes(takes, 'baseline', None))}",
        f"  trains, candidate only: {by_person([t for t in training_takes(takes, 'candidate', None) if t.person in FRIEND_CODES])}",
        "  scored, held-out strangers (first takes, by file name): "
        + ("; ".join(
            f"{c} {sum(t.person == c for t in held)} takes ({letters_text([t.letter for t in held if t.person == c])})"
            for c in HELD_OUT if any(t.person == c for t in held)
        ) or "none"),
        f"  held-out codes with no takes: {', '.join(c for c in HELD_OUT if not any(t.person == c for t in held)) or 'none'}",
    ]
    if stray:
        lines.append(f"  NOT READY: the held-out folder holds takes of {', '.join(stray)}")
    problems = readiness_problems(takes, sorted({t.person for t in held}))
    lines += ["", "Ready to run: " + ("yes" if not problems else "no; " + "; ".join(problems))]
    return lines


# ---------- measures and the rule ----------


@dataclass
class Collected:
    """One model kind: per seed, every reading the rule uses."""

    people: list[dict[str, list[TakeReading]]]  # new webcam people (held-out strangers and left-out friends)
    held_out: list[str]
    stranger_predicted: list[np.ndarray]
    p1: list[Scores]
    p3: list[Scores]


def collect(raw: dict[Job, Result], kind: str, mined_rows: int) -> Collected:
    c = Collected([], [], [], [], [])
    for seed in SEEDS:
        everything = raw[kind, seed, None]
        assert isinstance(everything, EverythingResult)
        people = dict(everything.held_out)
        c.held_out = list(everything.held_out)
        predicted = np.full(mined_rows, -1)
        own: dict[str, Scores] = {}
        for fold in range(FOLDS):
            r = raw[kind, seed, fold]
            assert isinstance(r, FoldResult)
            people.update(r.friends)
            predicted[r.strangers] = r.stranger_predicted
            if r.own is not None:
                own[r.own_name] = r.own
        c.people.append(people)
        c.stranger_predicted.append(predicted)
        c.p1.append(merge([s for name, s in own.items() if name.startswith("p1")]))
        c.p3.append(own["p3"])
    return c


@dataclass
class Measures:
    """One model kind, one value per seed for each measure the rule reads."""

    new_people: list[float]  # mean over people of the per-letter mean per frame
    held_out: list[float]  # the same, held-out strangers only
    held_out_people: dict[str, list[float]]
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
        [float(np.mean([letter_mean(r) for r in people.values()])) for people in c.people],
        [float(np.mean([letter_mean(people[p]) for p in c.held_out])) for people in c.people],
        {p: [letter_mean(people[p]) for people in c.people] for p in c.held_out},
        [float(np.nanmean(per_letter(mined_letters, p))) for p in c.stranger_predicted],
        [s.correct / s.frames for s in c.p1],
        [s.smoothed_correct / s.frames for s in c.p1],
        p1_letters,
        [s.correct / s.frames for s in c.p3],
        [s.smoothed_correct / s.frames for s in c.p3],
    )


def checks(base: Measures, cand: Measures, tests_passed: bool) -> list[Check]:
    """One row per rule line (checks 1 to 6 of docs/preregistration-retrain.md). "Spread" is the baseline's
    largest minus smallest value over the seeds; every mean is over the seeds."""
    out: list[Check] = []

    def gain(b: Sequence[float], c: Sequence[float]) -> float:
        return float(np.mean(c) - np.mean(b))

    def level(name: str, b: Sequence[float], c: Sequence[float]) -> None:
        out.append(Check(name, pct(float(np.mean(b))), pct(float(np.mean(c))), f"-{pct(spread(b))}",
                         gain(b, c) >= -spread(b)))

    b, c = base.new_people, cand.new_people
    out.append(Check(
        "1. New webcam people, mean over people of the per-letter mean per frame (must gain)",
        pct(float(np.mean(b))), pct(float(np.mean(c))),
        f"+more than {pct(spread(b))} and at least {pct(MIN_GAIN)}",
        gain(b, c) > spread(b) and gain(b, c) >= MIN_GAIN,
    ))
    level("2. Held-out strangers, mean over people", base.held_out, cand.held_out)
    for person, values in base.held_out_people.items():
        theirs = cand.held_out_people[person]
        out.append(Check(
            f"2. Held-out stranger {person}, per-letter mean per frame",
            pct(float(np.mean(values))), pct(float(np.mean(theirs))),
            f"less than -{pct(HELD_OUT_LOSS)}", gain(values, theirs) > -HELD_OUT_LOSS,
        ))
    level("3. Stranger proxy (mined signer groups), per-letter mean", base.strangers, cand.strangers)
    level("4. p1 held-out rounds, per frame", base.p1_frame, cand.p1_frame)
    level("4. p1 held-out rounds, smoothed", base.p1_smoothed, cand.p1_smoothed)
    drops = np.nanmean(base.p1_letters, axis=0) - np.nanmean(cand.p1_letters, axis=0)
    worst = int(np.nanargmax(drops))
    out.append(Check(
        f"4. p1 worst letter ({LETTERS[worst].upper()}), per frame",
        pct(float(np.nanmean(base.p1_letters[:, worst]))), pct(float(np.nanmean(cand.p1_letters[:, worst]))),
        f"-{pct(LETTER_DROP)}", bool(drops[worst] <= LETTER_DROP),
    ))
    level("5. p3 held out, per frame", base.p3_frame, cand.p3_frame)
    level("5. p3 held out, smoothed", base.p3_smoothed, cand.p3_smoothed)
    out.append(Check("6. Python tests pass", "", "", "", tests_passed))
    return out


# ---------- report and ship ----------


def report(raw: dict[Job, Result], takes: Sequence[Take], others: OtherSigners, tests_passed: bool) -> str:
    missing = [j for j in all_jobs() if j not in raw]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(all_jobs())} trainings missing; finish `run` first")
    collected = {k: collect(raw, k, len(others.letters)) for k in KINDS}
    m = {k: measures(collected[k], others.letters) for k in KINDS}
    result = checks(m["baseline"], m["candidate"], tests_passed)
    won = all(c.passed for c in result)
    friends = training_friends(takes)
    folds = friend_folds(friends)
    held = collected["baseline"].held_out
    people = [*held, *friends]
    lines = [
        "# Retraining with the training friends' takes",
        "",
        "Numbers only. Rule written first: `docs/preregistration-retrain.md`. Generated by "
        "`scripts/friends_retrain.py` (see its docstring).",
        "",
        "## Data",
        "",
        "| Person | Role | Takes in training (candidate) | Letters scored (first takes) |",
        "|---|---|---|---|",
    ]
    readings0 = collected["baseline"].people[0]
    for p in people:
        role = "held-out stranger" if p in held else f"training friend, fold {folds[p]}"
        trained = [t.letter for t in takes if t.person == p]
        lines.append(f"| {p} | {role} | {len(trained) or '-'} | {letters_text([r.letter for r in readings0[p]])} |")
    lines += [
        "",
        SELF_CHECK.read_text().strip() if SELF_CHECK.exists() else "Self-check record missing.",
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
        "## Per seed (baseline / candidate)",
        "",
        "| Measure | " + " | ".join(f"Seed {s}" for s in SEEDS) + " |",
        "|---|" + "---|" * len(SEEDS),
    ]

    def smoothed_people(k: str, codes: Sequence[str]) -> list[float]:
        return [float(np.mean([letter_mean(ps[p], smoothed=True) for p in codes])) for ps in collected[k].people]

    rows = [
        ("New webcam people, per-letter mean per frame", m["baseline"].new_people, m["candidate"].new_people),
        ("New webcam people, per-letter mean smoothed", smoothed_people("baseline", people), smoothed_people("candidate", people)),
        ("Held-out strangers, per-letter mean per frame", m["baseline"].held_out, m["candidate"].held_out),
        ("Held-out strangers, per-letter mean smoothed", smoothed_people("baseline", held), smoothed_people("candidate", held)),
        ("Stranger proxy, per-letter mean", m["baseline"].strangers, m["candidate"].strangers),
        ("p1 held-out rounds, per frame", m["baseline"].p1_frame, m["candidate"].p1_frame),
        ("p1 held-out rounds, smoothed", m["baseline"].p1_smoothed, m["candidate"].p1_smoothed),
        ("p3, per frame", m["baseline"].p3_frame, m["candidate"].p3_frame),
        ("p3, smoothed", m["baseline"].p3_smoothed, m["candidate"].p3_smoothed),
    ]
    for name, b, c in rows:
        lines.append(f"| {name} | " + " | ".join(f"{pct(x)} / {pct(z)}" for x, z in zip(b, c)) + " |")
    lines += [
        "",
        "## By person (mean over seeds)",
        "",
        "| Person | Per frame, baseline | Per frame, candidate | Per-letter mean, baseline | Per-letter mean, candidate "
        "| Per-letter mean smoothed, baseline | Per-letter mean smoothed, candidate |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in people:
        cells = []
        for value in (
            lambda r: accuracy(r)[0] / accuracy(r)[1],
            letter_mean,
            lambda r: letter_mean(r, smoothed=True),
        ):
            cells += [pct(float(np.mean([value(ps[p]) for ps in collected[k].people]))) for k in KINDS]
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    context = {
        k: float(np.mean([np.mean([letter_mean(ps[p], skip=CONTEXT_LETTERS) for p in held]) for ps in collected[k].people]))
        for k in KINDS
    }
    lines += [
        "",
        f"Context only (not in the rule): held-out strangers' mean over people of the per-letter mean per frame "
        f"without C, O and E: baseline {pct(context['baseline'])}, candidate {pct(context['candidate'])}.",
        "",
    ]
    for k in KINDS:
        wrong = confusions([r for readings in collected[k].people[0].values() for r in readings])
        frames = sum(len(r.predicted) for readings in collected[k].people[0].values() for r in readings)
        lines += [
            f"### Most common confusions, new webcam people, {k}, seed {SEEDS[0]}",
            "",
            "| Signed | Read as | Frames | Share of all frames |",
            "|---|---|---|---|",
            *[f"| {LETTERS[s].upper()} | {LETTERS[r].upper()} | {n} | {pct(n / frames)} |" for (s, r), n in wrong.most_common(10)],
            "",
        ]
    lines += [
        "## p1 held-out rounds by letter (per frame, mean over seeds)",
        "",
        "| Letter | Baseline | Candidate |",
        "|---|---|---|",
        *[
            f"| {LETTERS[i].upper()} | {pct(float(np.nanmean(m['baseline'].p1_letters[:, i])))} | "
            f"{pct(float(np.nanmean(m['candidate'].p1_letters[:, i])))} |"
            for i in range(len(LETTERS))
            if not np.isnan(m["baseline"].p1_letters[:, i]).all()
        ],
        "",
    ]
    return "\n".join(lines)


def ship_allowed(report_text: str) -> bool:
    return DECISION_PASS in report_text.splitlines() and DECISION_FAIL not in report_text


def ship() -> None:
    if not RESULTS.exists() or not ship_allowed(RESULTS.read_text()):
        raise SystemExit(f"{RESULTS.name} does not say every check passed; the shipped model stays")
    model = train_everything(load_data(with_held_out=False), "candidate", 0)
    sha = ship_onnx(model)
    with RESULTS.open("a") as f:
        f.write(f"\nShipped: the candidate recipe on everything, seed 0, `models/letters.onnx` sha1 `{sha}`.\n")
    print(f"letters.onnx sha1 {sha}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("selfcheck", "run", "report", "ship"))
    parser.add_argument("--dry-run", action="store_true", help="with run: list what each fold trains on and scores")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.dry_run and args.step != "run":
        parser.error("--dry-run goes with run")
    if args.step == "selfcheck":
        selfcheck()
    elif args.step == "run" and args.dry_run:
        print("\n".join(dry_run()))
    elif args.step == "run":
        run(args.workers)
    elif args.step == "report":
        others = load_other_signers()
        assert others is not None
        raw: dict[Job, Result] = pickle.loads(RAW.read_bytes())
        RESULTS.write_text(report(raw, load_own(), others, tests_pass()))
    else:
        ship()


if __name__ == "__main__":
    main()
