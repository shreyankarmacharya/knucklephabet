"""The new-person test: shipped models on someone they never trained on. Local only.

Reads one person's letter and word takes from ~/Datasets/own-recordings (exclusions applied,
mistakes/ for labelled wrong words) and writes results/<person>-new-person.md, numbers only:

1. Each letter model (ONNX, as the site runs it) on the person's letter takes: per frame,
   smoothed over the site's 10 frames, per letter, and the confusions.
2. Their words through the word model (GRU): the margin rule of scripts/margins.py at a fixed
   threshold, and the greedy baseline.
3. The letters inside their words, found by GRU forced alignment as results/letters.md does,
   read by each letter model: would the strict letter model catch the word mistakes?
4. With --training: should their letters join training? p1's held-out rounds with and without
   them (3 seeds, mined rows mixed as SHIPPED_MIX), each person held out, and the strangers.

    git show 4840d27:site/public/models/letters.onnx > /tmp/letters-p1-only.onnx
    uv run python scripts/new_person.py --person p3 \\
        --model "p1 only=/tmp/letters-p1-only.onnx" --model "p1 plus mined=models/letters.onnx"
"""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch

import lab.training as tl
from features import load_character_map
from lab.own_words import OwnWord, Rule, flagged_positions, own_words, positions_text
from lab.report import count_pct
from lab.takes import Predict, TakeReading, accuracy, confusions, letter_accuracy, onnx_predictor, read_takes
from lab.training import EXCLUSIONS, LETTERS, RECORDINGS, ROOT, SMOOTH_FRAMES, Take, load_exclusions, load_takes
from letters_in_words import CHARACTER_MAP, CHECKPOINT, WordLetter, letters_in_words
from models import GRUBaseline
from span_check import read_span

# The GRU's mean-margin threshold from results/margins-gru.md (at most 10% false alarms on validation).
MARGIN_THRESHOLD = -1.27


def misread_text(readings: Sequence[TakeReading], letter: int, top: int = 3) -> str:
    frames = sum(len(r.predicted) for r in readings if r.letter == letter)
    wrong = Counter(int(p) for r in readings if r.letter == letter for p in r.predicted if p != letter)
    return ", ".join(f"{LETTERS[k].upper()} {100 * n / frames:.0f}%" for k, n in wrong.most_common(top)) or "none"


@dataclass
class WordReading:
    word: str
    position: int
    letter: str
    read: str
    target_probability: float


def read_word_letters(found: Sequence[WordLetter], predict: Predict) -> list[WordReading]:
    """Each aligned letter read from the mean probabilities over its frames (J and Z left out)."""
    out = []
    position: Counter[str] = Counter()
    for w in found:
        k = position[w.word]
        position[w.word] += 1
        if w.letter not in LETTERS or not len(w.features):
            continue
        reading = read_span(predict(w.features), w.letter)
        assert reading is not None
        out.append(WordReading(w.word, k, w.letter, reading.read, reading.target_probability))
    return out


def gru_predictor() -> Predict:
    model = GRUBaseline(dropout=0.0)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu")["model"])
    model.eval()

    def predict(features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            log_probs, lengths = model(torch.from_numpy(features).unsqueeze(0), torch.tensor([len(features)]))
        return log_probs[0, : int(lengths[0])].double().numpy()

    return predict


def letter_section(person: str, takes: Sequence[Take], models: Sequence[tuple[str, Predict]], fps: float) -> list[str]:
    readings = {name: read_takes(predict, takes) for name, predict in models}
    lines = [
        "## Letter takes under the shipped models",
        "",
        f"Neither model trained on {person}. Per frame: each frame read on its own. Smoothed: the mean of the last "
        f"{SMOOTH_FRAMES} frames' probabilities, as the live letter mode does ({person}'s takes run at about "
        f"{fps:.0f} frames a second, so that is about {SMOOTH_FRAMES / fps:.1f} s). 'Per-letter mean' counts every "
        "letter the same.",
        "",
        "| Model | Per frame | Smoothed | Per-letter mean (per frame) | Per-letter mean (smoothed) |",
        "|---|---|---|---|---|",
    ]
    for name, r in readings.items():
        per, smoothed = letter_accuracy(r), letter_accuracy(r, smoothed=True)
        lines.append(
            f"| {name} | {count_pct(*accuracy(r))} | {count_pct(*accuracy(r, smoothed=True))} | "
            f"{100 * np.mean(list(per.values())):.1f}% | {100 * np.mean(list(smoothed.values())):.1f}% |"
        )
    names = list(readings)
    lines += [
        "",
        "### Per letter",
        "",
        "Per frame, then smoothed in brackets, then the most common misreads (share of the letter's frames, per frame).",
        "",
        "| Letter | Frames | " + " | ".join(names) + " | " + " | ".join(f"{n}: misread as" for n in names) + " |",
        "|---|---|" + "---|" * (2 * len(names)),
    ]
    letters = sorted({t.letter for t in takes})
    for k in letters:
        frames = sum(len(t.features) for t in takes if t.letter == k)
        cells = [
            f"{100 * letter_accuracy(r)[k]:.0f}% ({100 * letter_accuracy(r, smoothed=True)[k]:.0f}%)" for r in readings.values()
        ]
        misreads = [misread_text(r, k) for r in readings.values()]
        lines.append(f"| {LETTERS[k].upper()} | {frames} | " + " | ".join(cells + misreads) + " |")
    for name, r in readings.items():
        total = accuracy(r)[1]
        lines += [
            "",
            f"### Most common confusions: {name}",
            "",
            "| Signed | Read as | Frames | Share of all frames |",
            "|---|---|---|---|",
        ]
        for (signed, read), n in confusions(r).most_common(8):
            lines.append(f"| {LETTERS[signed].upper()} | {LETTERS[read].upper()} | {n} | {100 * n / total:.1f}% |")
    return lines + [""]


def word_section(
    person: str, correct: Sequence[OwnWord], mistakes: Sequence[OwnWord], decode: dict[int, str]
) -> list[str]:
    rule = Rule(MARGIN_THRESHOLD, MARGIN_THRESHOLD)
    valid = [w for w in correct if w.scores is not None]
    total = sum(len(w.word) for w in valid)
    margin_flags = {w.file: flagged_positions(w, "mean", rule, None) for w in valid}
    greedy_flags = {w.file: [p for p, f in enumerate(w.greedy) if f] for w in valid}
    lines = [
        "## Words: margin rule and greedy baseline (word model, GRU)",
        "",
        f"Mean margin, one threshold ({MARGIN_THRESHOLD}, from `results/margins-gru.md`; no doubles variant). "
        "Positions count from 1.",
        "",
        f"### {person}'s {len(valid)} correct words",
        "",
        "| Word | Greedy reads | Flagged (margin) | Flagged (greedy) | Lowest margin |",
        "|---|---|---|---|---|",
    ]
    for w in valid:
        assert w.scores is not None
        scores = w.scores
        low = min(range(len(scores)), key=lambda p: scores[p].mean.value)
        lines.append(
            f"| {w.word} | {w.decoded} | {positions_text(w.word, margin_flags[w.file])} | "
            f"{positions_text(w.word, greedy_flags[w.file])} | {scores[low].mean.value:.2f} at {low + 1} ({w.word[low]}) |"
        )
    lines += [
        "",
        f"Letters flagged on correct words: margin {sum(map(len, margin_flags.values()))} of {total}, "
        f"greedy {sum(map(len, greedy_flags.values()))} of {total}.",
        "",
        "### Labelled mistakes",
        "",
        "| Word | Mistake | Greedy reads | Margin there | Flagged (margin) | Flagged (greedy) |",
        "|---|---|---|---|---|---|",
    ]
    for w in mistakes:
        if w.scores is None or w.labelled is None:
            lines.append(f"| {w.word} | {w.error} | invalid clip | | | |")
            continue
        s = w.scores[w.labelled]
        flagged = flagged_positions(w, "mean", rule, None)
        greedy = [p for p, f in enumerate(w.greedy) if f]
        lines.append(
            f"| {w.word} | {w.error} at {w.labelled + 1} ({w.word[w.labelled]}) | {w.decoded} | "
            f"{s.mean.value:.2f} against {decode[s.mean.rival]} | "
            f"{positions_text(w.word, flagged)} | {positions_text(w.word, greedy)} |"
        )
    return lines + [""]


def word_letter_section(
    correct: dict[str, list[WordReading]], mistakes: dict[str, list[WordReading]], labels: dict[str, tuple[int, str]]
) -> list[str]:
    lines = [
        "## Letters inside the words, read by the letter models",
        "",
        "The GRU and forced alignment pick each letter's frames (often 1 or 2), and each letter model reads the "
        "mean probability over them, as in `results/letters.md`. A letter counts as flagged when the letter model's "
        "top letter is not the target. 'P(target)' is the letter model's probability of the target letter.",
        "",
    ]
    for name in correct:
        right = [r for r in correct[name] if r.read == r.letter]
        lines += [
            f"### {name}",
            "",
            f"Correct words: {len(right)} of {len(correct[name])} letters read as the target "
            f"({len(correct[name]) - len(right)} false flags). Misreads: "
            + (", ".join(f"{r.word} {r.position + 1} {r.letter.upper()} as {r.read.upper()}" for r in correct[name] if r.read != r.letter) or "none")
            + ".",
            "",
            "| Mistake word | Position | Mistake | Read as | P(target) | Flagged here | Other letters flagged |",
            "|---|---|---|---|---|---|---|",
        ]
        for word, (position, error) in labels.items():
            readings = [r for r in mistakes[name] if r.word == word]
            at = next((r for r in readings if r.position == position), None)
            others = [r for r in readings if r.position != position and r.read != r.letter]
            if at is None:
                lines.append(f"| {word} | {position + 1} | | not aligned | | | |")
                continue
            lines.append(
                f"| {word} | {position + 1} ({at.letter}) | {error} | {at.read.upper()} | {at.target_probability:.2f} | "
                f"{'yes' if at.read != at.letter else 'no'} | "
                + (", ".join(f"{r.position + 1} {r.letter.upper()} as {r.read.upper()}" for r in others) or "none")
                + " |"
            )
        lines.append("")
    return lines


# Decided before the first run (shared notes, 2026-12-09).
MAX_ROUND_DROP = 1.0  # points, p1 held-out rounds, per frame and smoothed, mean of the seeds
MAX_LETTER_DROP = 10.0  # points, any one p1 letter


@dataclass
class RoundRuns:
    """p1's held-out rounds, all rounds merged, once per seed."""

    runs: list[tl.Scores]

    def per_frame(self) -> float:
        return 100 * float(np.mean([s.correct / s.frames for s in self.runs]))

    def smoothed(self) -> float:
        return 100 * float(np.mean([s.smoothed_correct / s.frames for s in self.runs]))

    def letters(self) -> dict[int, float]:
        per_seed = [tl.frame_letter_accuracy(s) for s in self.runs]
        return {k: 100 * float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}


def ship_verdict(baseline: RoundRuns, candidate: RoundRuns) -> tuple[bool, list[str]]:
    """Whether the candidate passes the rule, with a reason per check."""
    frame_drop = baseline.per_frame() - candidate.per_frame()
    smooth_drop = baseline.smoothed() - candidate.smoothed()
    before, after = baseline.letters(), candidate.letters()
    worst = max(before, key=lambda k: before[k] - after[k])
    letter_drop = before[worst] - after[worst]
    checks = [
        (frame_drop <= MAX_ROUND_DROP, f"per frame {candidate.per_frame():.1f}% against {baseline.per_frame():.1f}%"),
        (smooth_drop <= MAX_ROUND_DROP, f"smoothed {candidate.smoothed():.1f}% against {baseline.smoothed():.1f}%"),
        (letter_drop <= MAX_LETTER_DROP, f"largest fall of one p1 letter: {LETTERS[worst].upper()}, {letter_drop:.1f} points"),
    ]
    return all(ok for ok, _ in checks), [f"{'pass' if ok else 'FAIL'}: {text}" for ok, text in checks]


def training_section(takes: Sequence[Take], person: str, others: tl.OtherSigners, seeds: Sequence[int]) -> list[str]:
    settings = [tl.Settings(seed=seed) for seed in seeds]
    p1 = [t for t in takes if t.person == "p1"]
    baseline = RoundRuns([tl.merge(list(tl.leave_one_round_out(p1, s, others).values())) for s in settings])
    candidate = RoundRuns([tl.merge(list(tl.leave_one_round_out(takes, s, others).values())) for s in settings])
    by_person = [tl.leave_one_person_out(takes, s, others) for s in settings]
    alone = [tl.leave_one_person_out(takes, s)[person] for s in settings]
    ship, checks = ship_verdict(baseline, candidate)
    theirs = {t.letter for t in takes if t.person == person}
    lacking = "".join(LETTERS[k] for k in range(len(LETTERS)) if k not in theirs).upper()

    def mean_pct(scores: Sequence[tl.Scores], smoothed: bool = False) -> str:
        return f"{100 * np.mean([(s.smoothed_correct if smoothed else s.correct) / s.frames for s in scores]):.1f}%"

    lines = [
        f"## Adding {person}'s letters to training",
        "",
        f"Mean of {len(seeds)} seeds ({', '.join(map(str, seeds))}). Mined letters mixed as in `scripts/train_letters.py` "
        f"(`SHIPPED_MIX`, '{tl.SHIPPED_MIX.name}': each letter's mined rows per epoch match its own frames, so "
        f"{person}'s letters also bring more mined rows of those letters).",
        "",
        "### Leave one person out",
        "",
        f"{person} lacks {len(lacking)} letters ({lacking}). With {person} as the only own data, those letters have no "
        "own frames and so no mined rows either, and the model never learns them; so p1 held out is scored only on "
        f"{person}'s {len(theirs)} letters.",
        "",
        "| Held out | Trained on | Letters scored | Frames | Per frame | Smoothed |",
        "|---|---|---|---|---|---|",
        f"| {person} | p1, no mined rows | {len(theirs)} | {alone[0].frames} | {mean_pct(alone)} | {mean_pct(alone, True)} |",
    ]
    for held, other in ((person, "p1"), ("p1", person)):
        runs = [r[held] for r in by_person]
        lines.append(
            f"| {held} | {other} + mined | {len(runs[0].letter_frames)} | {runs[0].frames} | "
            f"{mean_pct(runs)} | {mean_pct(runs, True)} |"
        )
    before, after = baseline.letters(), candidate.letters()
    lines += [
        "",
        f"### p1's held-out rounds, with and without {person} in training",
        "",
        "Each of p1's rounds held out in turn (still takes, first and second varied take); everything else trains.",
        "",
        "| Training | Per frame | Smoothed | Lowest seed |",
        "|---|---|---|---|",
        f"| p1 + mined (shipped setup) | {baseline.per_frame():.1f}% | {baseline.smoothed():.1f}% | "
        f"{100 * min(s.correct / s.frames for s in baseline.runs):.1f}% |",
        f"| p1 + {person} + mined | {candidate.per_frame():.1f}% | {candidate.smoothed():.1f}% | "
        f"{100 * min(s.correct / s.frames for s in candidate.runs):.1f}% |",
        "",
        f"Per letter, p1 held-out rounds (letters {person} has in bold):",
        "",
        f"| Letter | p1 + mined | p1 + {person} + mined | Change |",
        "|---|---|---|---|",
    ]
    for k in sorted(before):
        name = f"**{LETTERS[k].upper()}**" if k in theirs else LETTERS[k].upper()
        lines.append(f"| {name} | {before[k]:.1f}% | {after[k]:.1f}% | {after[k] - before[k]:+.1f} |")
    lines += [
        "",
        f"### Strangers (seed {seeds[0]}, new-person proxy)",
        "",
        "Mined signer groups, each read by a model that never saw the group, as in `results/letters.md`.",
        "",
        "| Training | Strangers, per frame | Per-letter mean | Worst group |",
        "|---|---|---|---|",
    ]
    for name, own in (("p1 + mined", p1), (f"p1 + {person} + mined", list(takes))):
        own_x, own_y = tl.stack([t.features for t in own], [t.letter for t in own])

        def fit(x: np.ndarray, y: np.ndarray, own_x: np.ndarray = own_x, own_y: np.ndarray = own_y) -> tl.Predict:
            model = tl.train_mixed(own_x, own_y, x, y, tl.SHIPPED_MIX, settings[0])
            return lambda frames: tl.probabilities(model, frames)

        predicted = tl.stranger_proxy(fit, others.features, others.letters, others.groups)
        groups = np.unique(others.groups)
        worst = min(
            float(np.nanmean(tl.per_letter(others.letters[others.groups == g], predicted[others.groups == g])))
            for g in groups
        )
        lines.append(
            f"| {name} | {100 * float((predicted == others.letters).mean()):.1f}% | "
            f"{100 * float(np.nanmean(tl.per_letter(others.letters, predicted))):.1f}% | {100 * worst:.1f}% |"
        )
    lines += [
        "",
        "### Ship rule (written before the first run)",
        "",
        f"Replace `models/letters.onnx` with a model trained on p1 + {person} + mined only if p1's held-out "
        f"rounds lose at most {MAX_ROUND_DROP:g} point per frame and smoothed, and no p1 letter falls more than "
        f"{MAX_LETTER_DROP:g} points (plus all tests and the build passing).",
        "",
        *[f"- {c}" for c in checks],
        "",
        f"Verdict: {'ship' if ship else 'keep the current model'}.",
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--person", required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=PATH of an ONNX letter model")
    parser.add_argument("--letters", help="score only these letters, e.g. CGHKLPQRTUV")
    parser.add_argument("--data", type=Path, default=RECORDINGS)
    parser.add_argument("--out", type=Path, help="default results/<person>-new-person.md")
    parser.add_argument("--training", action="store_true", help="also run the training section (about 10 minutes)")
    args = parser.parse_args(argv)

    models = [(name, onnx_predictor(Path(path))) for name, _, path in (m.partition("=") for m in args.model)]
    exclusions = load_exclusions(args.data / EXCLUSIONS.name)
    wanted = None if args.letters is None else {LETTERS.index(c) for c in args.letters.lower()}
    takes = [t for t in load_takes(args.data, exclusions) if t.person == args.person and (wanted is None or t.letter in wanted)]
    raw = [t for t in load_takes(args.data) if t.person == args.person and (wanted is None or t.letter in wanted)]
    files = sorted(args.data.glob(f"{args.person}_letter_*.json"))
    seconds = [json.loads(p.read_text())["frames"] for p in files]
    fps = sum(len(f) for f in seconds) / sum((f[-1]["t"] - f[0]["t"]) / 1000 for f in seconds)

    lines = [
        f"# New-person test: {args.person} ({date.today().isoformat()})",
        "",
        "Numbers only; recordings stay in `~/Datasets/own-recordings/`. Generated by `scripts/new_person.py`.",
        "",
        "## Data",
        "",
        f"- Letter takes: {len(takes)} ({''.join(sorted(LETTERS[t.letter] for t in takes)).upper()}), "
        f"{sum(len(t.features) for t in takes)} frames used of {sum(len(t.features) for t in raw)} "
        f"({sum(len(t.features) for t in raw) - sum(len(t.features) for t in takes)} dropped by `exclusions.csv`), "
        f"about {fps:.0f} frames a second.",
    ]

    # Friends record letters only, so their folders have no mistakes/ at all.
    labels = args.data / "mistakes" / "labels.csv"
    labelled: list[dict[str, str]] = []
    if labels.exists():
        with labels.open() as f:
            labelled = [r for r in csv.DictReader(f) if r["kind"] == "word" and r["file"].startswith(f"{args.person}_")]
    correct_paths = sorted(args.data.glob(f"{args.person}_word_*.json"))
    has_words = bool(correct_paths or labelled)
    lines.append(
        f"- Words: {len(correct_paths)} signed correctly ({', '.join(json.loads(p.read_text())['label'] for p in correct_paths)}), "
        f"{len(labelled)} with a labelled mistake ("
        + ", ".join(f"{r['target']}: {r['error']} at {r['position']}" for r in labelled)
        + ")."
        if has_words
        else "- Words: none recorded, so the word sections are left out.",
    )
    lines.append("")
    lines += letter_section(args.person, takes, models, fps)

    if has_words and CHECKPOINT.exists() and CHARACTER_MAP.exists():
        character_map = load_character_map(CHARACTER_MAP)
        decode = {index: character for character, index in character_map.items()}
        letters = [character_map[c] for c in "abcdefghijklmnopqrstuvwxyz"]
        gru = gru_predictor()
        correct = own_words([(p, None, "") for p in correct_paths], gru, character_map, letters, decode)
        mistakes = own_words(
            [(args.data / "mistakes" / r["file"], int(r["position"]) - 1, r["error"]) for r in labelled],
            gru, character_map, letters, decode,
        )
        lines += word_section(args.person, correct, mistakes, decode)

        in_correct = letters_in_words(args.data, args.person)
        in_mistakes = [w for w in letters_in_words(args.data / "mistakes", args.person)
                       if any(w.word == r["target"] for r in labelled)]
        positions = {r["target"]: (int(r["position"]) - 1, r["error"]) for r in labelled}
        lines += word_letter_section(
            {name: read_word_letters(in_correct, predict) for name, predict in models},
            {name: read_word_letters(in_mistakes, predict) for name, predict in models},
            positions,
        )
    elif has_words:
        lines += ["## Words", "", "Skipped: no word model checkpoint.", ""]

    if args.training:
        others = tl.load_other_signers()
        if others is None:
            raise SystemExit("--training needs the mined letters (scripts/mine_letters.py)")
        lines += training_section(load_takes(args.data, exclusions), args.person, others, tl.COMPARE_SEEDS)

    out = args.out or ROOT / "results" / f"{args.person}-new-person.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
