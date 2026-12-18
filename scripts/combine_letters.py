"""Does adding letters mined from competition signers help the letter model?

Two measurements, for p1-only training (the setup shipped before) and for mixes of p1's frames with
the mined letters of scripts/mine_letters.py:

1. p1 held-out rounds: train on two of p1's recording rounds (plus mined rows), test on the third.
2. New-person proxy: the mined signers split into groups; train on all of p1 plus the other
   groups' mined rows, test on the held-out group's mined rows. The labels come from the word
   model and forced alignment, so they are noisy (see results/mined-letters.md).

    uv run python scripts/combine_letters.py run      # trains everything, saves raw results outside the repo
    uv run python scripts/combine_letters.py report   # writes results/letters-combined.md

`stranger_proxy` (in lab/training.py) takes any fit function, so later feature sets can be judged on the same groups.
Competition rule 7.B: mined rows and recordings stay outside the repo; only numbers are written.
"""

import argparse
import pickle
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch

from lab.mined import CHOSEN, MINED, SPLITS, Mined, select, signer_folds, signer_keys
from lab.training import (
    LETTERS,
    RECORDINGS,
    ROOT,
    SHIPPED_MIX,
    Mix,
    Predict,
    Scores,
    Settings,
    Take,
    load_exclusions,
    load_takes,
    merge,
    per_letter,
    probabilities,
    score,
    stack,
    stranger_proxy,
    train,
    train_mixed,
)
from letters_in_words import CHARACTER_MAP, CHECKPOINT, letters_in_words

GROUPS = 5
SEEDS = (0, 1, 2)
RAW = MINED / "combine-results.pkl"


MIXES = (
    Mix("p1 only (the model shipped before)", None),
    SHIPPED_MIX,
    Mix("p1 a quarter of each letter", 0.25),
    Mix("p1 a tenth of each letter", 0.1),
    Mix("p1 a quarter, scarce mined letters repeated", 0.25, upsample=True),
    Mix("p1 a quarter, mined rows not turned", 0.25, augment_mined=False),
    Mix("p1 a quarter, nothing turned", 0.25, augment_mined=False, augment_p1=False),
)


def held_out_rounds(takes: Sequence[Take], mined: Mined, mix: Mix, settings: Settings) -> dict[int, Scores]:
    results = {}
    for held in sorted({t.round for t in takes}):
        rest = [t for t in takes if t.round != held]
        own_x, own_y = stack([t.features for t in rest], [t.letter for t in rest])
        model = train_mixed(own_x, own_y, mined.features, mined.letter, mix, settings)
        results[held] = score(model, [t for t in takes if t.round == held])
    return results


@dataclass
class Data:
    takes: list[Take]
    mined: Mined
    groups: np.ndarray


def load_data() -> Data:
    takes = load_takes(RECORDINGS, load_exclusions(RECORDINGS / "exclusions.csv"))
    mined = Mined.concat([Mined.load(MINED / f"{split}.npz") for split in SPLITS])
    mined = mined.take(np.flatnonzero(select(mined, CHOSEN)))
    return Data(takes, mined, signer_folds(signer_keys(mined), GROUPS))


DATA: Data | None = None


def _start_worker() -> None:
    global DATA
    torch.set_num_threads(1)
    DATA = load_data()


Job = tuple[str, int, str]  # mix name, seed, "rounds" or "strangers"
Raw = dict[Job, dict[int, Scores] | np.ndarray]


def run_job(job: Job) -> tuple[Job, dict[int, Scores] | np.ndarray]:
    assert DATA is not None
    name, seed, kind = job
    mix = next(m for m in MIXES if m.name == name)
    settings = Settings(seed=seed)
    if kind == "rounds":
        return job, held_out_rounds(DATA.takes, DATA.mined, mix, settings)
    own_x, own_y = stack([t.features for t in DATA.takes], [t.letter for t in DATA.takes])

    def fit(x: np.ndarray, y: np.ndarray) -> Predict:
        model = train_mixed(own_x, own_y, x, y, mix, settings)
        return lambda frames: probabilities(model, frames.astype(np.float32))

    if mix.p1_share is None:
        # p1-only training ignores the mined rows, so one model reads every group.
        whole = fit(DATA.mined.features[:0], DATA.mined.letter[:0])
        return job, whole(DATA.mined.features).argmax(axis=1)
    return job, stranger_proxy(fit, DATA.mined.features, DATA.mined.letter, DATA.groups)


def run(workers: int) -> None:
    jobs = [(m.name, s, kind) for kind in ("strangers", "rounds") for m in MIXES for s in SEEDS]
    raw: Raw = {}
    with ProcessPoolExecutor(workers, initializer=_start_worker) as pool:
        for job, result in pool.map(run_job, jobs):
            raw[job] = result
            print("done", job, flush=True)
    RAW.write_bytes(pickle.dumps(raw))


def pct(value: float) -> str:
    return "-" if np.isnan(value) else f"{100 * value:.1f}%"


def spread(values: Sequence[float]) -> str:
    return f"{100 * np.mean(values):.1f}% ({100 * min(values):.1f} to {100 * max(values):.1f})"


def round_accuracy(runs: Sequence[dict[int, Scores]]) -> tuple[list[float], list[float], np.ndarray]:
    """Per seed: all-round accuracy and smoothed accuracy; and per-letter accuracy (seeds, 24)."""
    totals = [merge(list(r.values())) for r in runs]
    letters = []
    for t in totals:
        wrong: Counter[int] = Counter()
        for (true, _), n in t.confusions.items():
            wrong[true] += n
        letters.append([1 - wrong[i] / t.letter_frames[i] if t.letter_frames[i] else np.nan for i in range(len(LETTERS))])
    return [t.correct / t.frames for t in totals], [t.smoothed_correct / t.frames for t in totals], np.array(letters)


def misread(y: np.ndarray, predicted: np.ndarray, letter: int, top: int = 2) -> str:
    wrong = Counter(int(p) for p in predicted[(y == letter) & (predicted != y)])
    total = int((y == letter).sum())
    return ", ".join(f"{LETTERS[p].upper()} {100 * n / total:.0f}%" for p, n in wrong.most_common(top)) or "none"


@dataclass
class Summary:
    """One mix, averaged over seeds."""

    p1_frames: float  # p1 held-out rounds, per frame
    p1_smoothed: float
    p1_letters: np.ndarray  # (24,) per-letter accuracy on p1 held-out rounds
    proxy_letter_mean: float  # strangers: mean of the 24 per-letter accuracies, all groups pooled
    proxy_groups: np.ndarray  # (groups,) the same within each group


# The decision rule, fixed before the combined runs were looked at.
PROXY_GAIN = 0.05
P1_DROP = 0.01
LETTER_DROP = 0.10


def rule_checks(base: Summary, mix: Summary) -> list[tuple[str, bool]]:
    return [
        (
            f"Strangers: mean per-letter accuracy at least {100 * PROXY_GAIN:g} points above p1 only",
            mix.proxy_letter_mean >= base.proxy_letter_mean + PROXY_GAIN,
        ),
        ("Strangers: better in every group", bool((mix.proxy_groups > base.proxy_groups).all())),
        (
            f"p1 held-out rounds: per frame at most {100 * P1_DROP:g} point below p1 only",
            mix.p1_frames >= base.p1_frames - P1_DROP,
        ),
        (
            f"p1 held-out rounds: smoothed at most {100 * P1_DROP:g} point below p1 only",
            mix.p1_smoothed >= base.p1_smoothed - P1_DROP,
        ),
        (
            f"p1 held-out rounds: no letter more than {100 * LETTER_DROP:g} points below p1 only",
            bool(np.nanmax(base.p1_letters - mix.p1_letters) <= LETTER_DROP),
        ),
    ]


def choose(summaries: dict[str, Summary], base: str) -> str:
    """The mix to judge: the best on strangers among those that keep p1's rounds, else the best on strangers."""
    others = {n: s for n, s in summaries.items() if n != base}
    keeps_p1 = {n: s for n, s in others.items() if all(ok for _, ok in rule_checks(summaries[base], s)[2:])}
    pool = keeps_p1 or others
    return max(pool, key=lambda n: pool[n].proxy_letter_mean)


def proxy_scores(y: np.ndarray, predicted: np.ndarray, groups: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Per frame and mean per-letter accuracy, all groups pooled; and mean per-letter accuracy per group."""
    by_group = np.array([np.nanmean(per_letter(y[groups == g], predicted[groups == g])) for g in np.unique(groups)])
    return float((predicted == y).mean()), float(np.nanmean(per_letter(y, predicted))), by_group


def rounds_of(raw: Raw, name: str) -> list[dict[int, Scores]]:
    runs = [raw[name, s, "rounds"] for s in SEEDS]
    return [r for r in runs if isinstance(r, dict)]


def strangers_of(raw: Raw, name: str, seed: int) -> np.ndarray:
    predicted = raw[name, seed, "strangers"]
    assert isinstance(predicted, np.ndarray)
    return predicted


def summarise(raw: Raw, name: str, data: Data) -> Summary:
    frames, smoothed, letters = round_accuracy(rounds_of(raw, name))
    proxy = [proxy_scores(data.mined.letter, strangers_of(raw, name, s), data.groups) for s in SEEDS]
    return Summary(
        float(np.mean(frames)),
        float(np.mean(smoothed)),
        np.nanmean(letters, axis=0),
        float(np.mean([p[1] for p in proxy])),
        np.mean([p[2] for p in proxy], axis=0),
    )


def word_check(predictors: Sequence[tuple[str, Predict]]) -> list[str]:
    found = [w for w in letters_in_words(RECORDINGS) if w.letter in LETTERS and len(w.features)]
    lines = ["| Model | Letters read right | Most common misreads (signed as read) |", "|---|---|---|"]
    for name, predict in predictors:
        wrong: Counter[str] = Counter()
        right = 0
        for w in found:
            read = LETTERS[int(predict(w.features).mean(axis=0).argmax())]
            right += read == w.letter
            if read != w.letter:
                wrong[f"{w.letter.upper()} as {read.upper()}"] += 1
        misreads = ", ".join(f"{k} ({n})" for k, n in wrong.most_common(6)) or "none"
        lines.append(f"| {name} | {right} of {len(found)} ({pct(right / len(found))}) | {misreads} |")
    return lines


def report(data: Data, raw: Raw) -> str:
    y, groups, mined = data.mined.letter, data.groups, data.mined
    base_name = MIXES[0].name
    summaries = {m.name: summarise(raw, m.name, data) for m in MIXES}
    base = summaries[base_name]
    chosen_name = choose(summaries, base_name)
    chosen = summaries[chosen_name]
    checks = rule_checks(base, chosen)
    adopt = all(ok for _, ok in checks)
    seed0 = strangers_of(raw, base_name, 0)
    keys = signer_keys(mined)
    split = mined.split

    lines = [
        f"# Letter model with mined letters from other signers ({date.today().isoformat()})",
        "",
        "Numbers only. p1's recordings and the mined rows stay outside the repo (competition rule 7.B). Rerun with "
        "`uv run python scripts/combine_letters.py run` (about 40 minutes on 6 CPU cores) and then `report`, which "
        "rewrites this file.",
        "",
        "## Question",
        "",
        "Does training on p1's frames plus letters mined from 106 competition signers (`results/mined-letters.md`) "
        "read new people better, without reading p1 worse?",
        "",
        "## Data",
        "",
        f"- **p1**: {sum(len(t.features) for t in data.takes)} frames in 3 recording rounds (still takes, first and "
        "second varied takes), `exclusions.csv` applied, as in `results/letters.md`.",
        f"- **Mined**: {len(mined)} rows from {len(np.unique(keys))} signers at the chosen cut-off of "
        f"`results/mined-letters.md` ({CHOSEN.name}, surest frame +-1). Q has {int((y == LETTERS.index('q')).sum())} "
        f"rows, X {int((y == LETTERS.index('x')).sum())}.",
        "",
        f"The mined signers are split into {GROUPS} groups (every signer's rows in one group, groups of similar size, "
        "`signer_folds` in `scripts/mine_letters.py`). Every group has rows of all 24 letters.",
        "",
        "| Group | Signers (train_subset + val) | Rows | Q rows | X rows |",
        "|---|---|---|---|---|",
    ]
    for g in range(GROUPS):
        rows = groups == g
        signers = np.unique(keys[rows])
        val = sum(str(k).startswith("val:") for k in signers)
        lines.append(
            f"| {g} | {len(signers)} ({len(signers) - val} + {val}) | {int(rows.sum())} | "
            f"{int((rows & (y == LETTERS.index('q'))).sum())} | {int((rows & (y == LETTERS.index('x'))).sum())} |"
        )
    lines += [
        "",
        "## The two measurements",
        "",
        "1. **p1 held-out rounds**: train on two of p1's rounds (plus mined rows), test on the third, for each round. "
        "The same test as `results/letters.md`.",
        "2. **New-person proxy (strangers)**: for each group, train on all of p1 plus the other groups' mined rows, "
        "and read the held-out group's mined rows. p1-only training sees no mined rows, so its one model reads every "
        "group. 'Per-letter mean' is the mean of the 24 letters' accuracies, so common letters (E, A) do not "
        "outweigh rare ones (Q, X).",
        "",
        "**What the proxy can and cannot tell us.** It is the first measure of reading people the model has never "
        "seen: 106 signers, many hands, cameras and rooms. But (a) its labels come from the word model and forced "
        "alignment, and a shape-only model trained on other signers agrees with them on only about 88.6% of rows "
        "(`results/mined-letters.md`), so about 1 row in 9 may carry a wrong label and no model should be expected "
        "to score near 100%; (b) models trained on mined rows learn the competition's own style (fluent signers, "
        "MediaPipe Holistic tracking, the word model's idea of where a letter is), so they have a home advantage "
        "over p1-only training here; (c) the signers are fluent and sign letters inside fast phrases, unlike a "
        "beginner holding one letter in the tutor. So read it as relative: which training reads strangers better, "
        "not how well the tutor will work for a new learner. Only recordings of new people in the tutor answer that.",
        "",
        "## How p1 and mined rows are mixed",
        "",
        "Every epoch (one pass over the training data) uses all of p1's training frames plus a fresh random sample "
        "of mined rows, chosen per letter so that p1's frames are a fixed share of each letter's rows. A share of a "
        "quarter means 3 mined rows for every p1 frame of that letter. Drawing a new sample each epoch uses many "
        "more of the 142k mined rows than a fixed sample would. A letter with fewer mined rows than its quota "
        "(Q, and X at small shares) gives all it has, or is repeated up to the quota in the 'repeated' mix. "
        "'Turned' is the training-time turning of `results/letters.md` (toward or away from the camera up to 30 "
        "degrees, in the image plane up to 35). Same model and settings as the shipped one: MLP 63-128-64-24, 40 "
        f"epochs, batch 128. Every mix is trained with {len(SEEDS)} seeds (random starts).",
        "",
        "## Results",
        "",
        "Mean of 3 seeds, with the lowest and highest seed in brackets.",
        "",
        "| Mix | p1 rounds, per frame | p1 rounds, smoothed | Strangers, per frame | Strangers, per-letter mean | "
        "Strangers, worst group |",
        "|---|---|---|---|---|---|",
    ]
    for m in MIXES:
        frames, smoothed, _ = round_accuracy(rounds_of(raw, m.name))
        proxy = [proxy_scores(y, strangers_of(raw, m.name, s), groups) for s in SEEDS]
        lines.append(
            f"| {m.name} | {spread(frames)} | {spread(smoothed)} | {spread([p[0] for p in proxy])} | "
            f"{spread([p[1] for p in proxy])} | {pct(float(min(np.mean([p[2] for p in proxy], axis=0))))} |"
        )
    seed0_frame, seed0_letter, seed0_groups = proxy_scores(y, seed0, groups)
    lines += [
        "",
        "Seed 0 of 'p1 only' is the model shipped before this comparison (checked on 2026-12-09: the shipped file "
        "and the retrained seed-0 model gave the same letter on 100% of mined rows). On strangers it reads "
        f"{pct(seed0_frame)} of rows, per-letter mean {pct(seed0_letter)}, worst group {pct(float(seed0_groups.min()))}.",
        "",
        "### By group (per-letter mean, mean of 3 seeds)",
        "",
        "| Group | p1 only | " + chosen_name + " |",
        "|---|---|---|",
    ]
    for g in range(GROUPS):
        lines.append(f"| {g} | {pct(float(base.proxy_groups[g]))} | {pct(float(chosen.proxy_groups[g]))} |")
    lines += [
        "",
        "### By where the signers come from (per-letter mean, seed 0)",
        "",
        "train_subset clips were in the word model's training set, val clips were not.",
        "",
        "| Signers | Rows | p1 only | " + chosen_name + " |",
        "|---|---|---|---|",
    ]
    chosen0 = strangers_of(raw, chosen_name, 0)
    for part in SPLITS:
        rows = split == part
        lines.append(
            f"| {part} ({len(np.unique(keys[rows]))}) | {int(rows.sum())} | "
            f"{pct(float(np.nanmean(per_letter(y[rows], seed0[rows]))))} | "
            f"{pct(float(np.nanmean(per_letter(y[rows], chosen0[rows]))))} |"
        )

    lines += [
        "",
        "## Per letter",
        "",
        "p1 columns: per-frame accuracy on p1's held-out rounds (mean of 3 seeds). Stranger columns: share of the "
        "letter's mined rows read as their mined label, all groups pooled (mean of 3 seeds); misreads are seed 0.",
        "",
        f"| Letter | p1 rounds: p1 only | p1 rounds: {chosen_name} | Strangers rows | "
        f"Strangers: p1 only | Strangers: {chosen_name} | p1 only misreads strangers as | {chosen_name} misreads as |",
        "|---|---|---|---|---|---|---|---|",
    ]
    base_letters = np.nanmean([per_letter(y, strangers_of(raw, base_name, s)) for s in SEEDS], axis=0)
    chosen_letters = np.nanmean([per_letter(y, strangers_of(raw, chosen_name, s)) for s in SEEDS], axis=0)
    for i, letter in enumerate(LETTERS):
        lines.append(
            f"| {letter.upper()} | {pct(float(base.p1_letters[i]))} | {pct(float(chosen.p1_letters[i]))} | "
            f"{int((y == i).sum())} | {pct(float(base_letters[i]))} | "
            f"{pct(float(chosen_letters[i]))} | {misread(y, seed0, i)} | {misread(y, chosen0, i)} |"
        )

    lines += ["", "## Decision", "", f"Judged mix: **{chosen_name}** (the best on strangers among mixes that keep "
              "p1's rounds; if none keeps them, the best on strangers). Rule fixed before the combined runs:", ""]
    lines += [f"- {'Yes' if ok else 'No'}: {text}" for text, ok in checks]
    lines += [
        "",
        f"Strangers per-letter mean: p1 only {pct(base.proxy_letter_mean)}, {chosen_name} {pct(chosen.proxy_letter_mean)}. "
        f"p1 rounds per frame: p1 only {pct(base.p1_frames)}, {chosen_name} {pct(chosen.p1_frames)}.",
        "",
        "**Outcome: " + ("ship this mix, trained on every p1 frame and every mined row "
                         "(`scripts/train_letters.py`, `SHIPPED_MIX`)." if adopt
                         else "keep the p1-only model.") + "**",
        "",
    ]

    if CHECKPOINT.exists() and CHARACTER_MAP.exists():
        mix = next(m for m in MIXES if m.name == chosen_name)
        own_x, own_y = stack([t.features for t in data.takes], [t.letter for t in data.takes])
        final = train_mixed(own_x, own_y, mined.features, mined.letter, mix, Settings())
        alone = train(own_x, own_y, Settings())

        lines += [
            "## Letters inside own words (weak check)",
            "",
            "p1's own word recordings, letters found by the word model and forced alignment, as in `results/letters.md` "
            "(same caveats: alignment can be off by a frame or two). Both models trained on every p1 frame, seed 0.",
            "",
            *word_check([
                ("p1 only", lambda x: probabilities(alone, x.astype(np.float32))),
                (f"{chosen_name}, all mined rows", lambda x: probabilities(final, x.astype(np.float32))),
            ]),
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "letters-combined.md")
    args = parser.parse_args(argv)
    if args.step == "run":
        run(args.workers)
        return
    text = report(load_data(), pickle.loads(RAW.read_bytes()))
    args.results.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
