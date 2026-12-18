"""Does the tutor catch mistakes? Tutor margins on validation, plus our own recordings.

Validation clips are paired with their true phrase, the phrase with one letter swapped, and the
phrase with one letter removed. The threshold is chosen on the true pairings (at most 1 false
alarm in 10 correct letters), on validation only. Our own recordings are test only. Writes
results/margins-<model>.md with numbers only; data and checkpoints stay out of git.

    uv run python scripts/margins_report.py --model gru --checkpoint ~/Datasets/asl-fingerspelling/gru-run/words/best.pt
"""

import argparse
import csv
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from decode import greedy_collapse
from features import (
    competition_clip,
    encode_label,
    keep_clip,
    letter_features,
    load_character_map,
    load_recording,
    word_features,
)
from lab.own_words import Rule, flagged_positions, own_words, positions_text
from lab.training import LETTERS, settled, smooth
from margins import LetterScore, edit_flags, removed, score_letters, swapped, threshold_for_rate
from models import build_model

ROOT = Path(__file__).resolve().parent.parent
MAX_RATE = 0.1
VERSIONS = ("mean", "best")
NEG_INF = float("-inf")


@dataclass
class Correct:
    signer: int
    letters_only: bool
    position: int
    margins: dict[str, float]
    greedy: bool
    double_margins: dict[str, float] | None  # with blank as a rival, second letter of a double only
    span: int


@dataclass
class Swap:
    signer: int
    letters_only: bool
    position: int
    original: int
    margins: dict[str, float]
    rivals: dict[str, int]
    greedy: bool


@dataclass
class Removal:
    signer: int
    letters_only: bool
    neighbours: list[tuple[int, dict[str, float]]]
    greedy: bool
    # The same letters on the true pairing, where nothing is wrong: how often a flag lands there anyway.
    unchanged: list[tuple[int, dict[str, float]]]
    unchanged_greedy: bool


@dataclass
class Validation:
    correct: list[Correct] = field(default_factory=list)
    swaps: list[Swap] = field(default_factory=list)
    removals: list[Removal] = field(default_factory=list)
    clips: int = 0
    letters_only_clips: int = 0
    too_short: int = 0


def margin_dict(score: LetterScore) -> dict[str, float]:
    return {"mean": score.mean.value, "best": score.best.value}


def score_clip(
    log_probs: np.ndarray,
    target: list[int],
    signer: int,
    letters_only: bool,
    letters: Sequence[int],
    rng: np.random.Generator,
    out: Validation,
) -> None:
    decoded = greedy_collapse(log_probs.argmax(-1).tolist())
    letter_positions = [p for p, c in enumerate(target) if c in letters]
    scores = score_letters(log_probs, target, letters)
    if scores is None:
        out.too_short += 1
        return
    greedy = edit_flags(decoded, target)
    for p in letter_positions:
        s = scores[p]
        double = None
        if s.mean_with_blank is not None and s.best_with_blank is not None:
            double = {"mean": s.mean_with_blank.value, "best": s.best_with_blank.value}
        out.correct.append(
            Correct(signer, letters_only, p, margin_dict(s), greedy[p], double, s.span[1] - s.span[0])
        )
    if not letter_positions:
        return

    position = int(rng.choice(letter_positions))
    letter = int(rng.choice([c for c in letters if c != target[position]]))
    wrong = swapped(target, position, letter)
    swap_scores = score_letters(log_probs, wrong, letters)
    if swap_scores is not None:
        s = swap_scores[position]
        out.swaps.append(
            Swap(signer, letters_only, position, target[position], margin_dict(s),
                 {"mean": s.mean.rival, "best": s.best.rival}, edit_flags(decoded, wrong)[position])
        )

    position = int(rng.choice(letter_positions))
    shorter, neighbours = removed(target, position)
    removal_scores = score_letters(log_probs, shorter, letters)
    if removal_scores is not None and neighbours:
        flags = edit_flags(decoded, shorter)
        unchanged = [p for p in (position - 1, position + 1) if 0 <= p < len(target)]
        out.removals.append(
            Removal(signer, letters_only, [(n, margin_dict(removal_scores[n])) for n in neighbours],
                    any(flags[n] for n in neighbours),
                    [(p, margin_dict(scores[p])) for p in unchanged], any(greedy[p] for p in unchanged))
        )


def run_validation(
    predict: Callable[[np.ndarray], np.ndarray], data: Path, character_map: dict[str, int],
    letters: Sequence[int], seed: int,
) -> Validation:
    points = np.load(data / "val.npy", mmap_mode="r")
    index = pd.read_parquet(data / "val_index.parquet")
    signers = {s: i for i, s in enumerate(sorted(index["signer"].unique()))}
    rng = np.random.default_rng(seed)
    out = Validation()
    for start, length, hand, phrase, signer in zip(
        index["start"], index["length"], index["hand"], index["phrase"], index["signer"]
    ):
        features = word_features(competition_clip(points[start : start + length], hand))
        if not keep_clip(features, phrase):
            continue
        assert features is not None
        letters_only = re.fullmatch(r"[a-z ]+", phrase) is not None
        out.clips += 1
        out.letters_only_clips += letters_only
        target = encode_label(phrase, character_map)
        score_clip(predict(features), target, signers[signer], letters_only, letters, rng, out)
    return out


@dataclass
class Rates:
    false_alarms: tuple[int, int]
    first_false_alarms: tuple[int, int]
    rest_false_alarms: tuple[int, int]
    swaps: tuple[int, int]
    first_swaps: tuple[int, int]
    removals: tuple[int, int]
    removals_by_chance: tuple[int, int]
    hint_right: tuple[int, int]  # caught swaps whose hint names the letter actually signed


def count(flags: Sequence[bool]) -> tuple[int, int]:
    return sum(flags), len(flags)


def rates(
    v: Validation, keep: Callable[[int, bool], bool], version: str | None, rule: Rule | None
) -> Rates:
    """version None means the greedy baseline."""
    correct = [c for c in v.correct if keep(c.signer, c.letters_only)]
    swaps = [s for s in v.swaps if keep(s.signer, s.letters_only)]
    removals = [r for r in v.removals if keep(r.signer, r.letters_only)]

    def flag(position: int, margins: dict[str, float], greedy: bool) -> bool:
        if version is None or rule is None:
            return greedy
        return rule.flags(position, margins[version])

    correct_flags = [flag(c.position, c.margins, c.greedy) for c in correct]
    swap_flags = [flag(s.position, s.margins, s.greedy) for s in swaps]
    hint = (
        [s.rivals[version] == s.original for s, f in zip(swaps, swap_flags) if f]
        if version is not None else []
    )
    return Rates(
        count(correct_flags),
        count([f for c, f in zip(correct, correct_flags) if c.position == 0]),
        count([f for c, f in zip(correct, correct_flags) if c.position > 0]),
        count(swap_flags),
        count([f for s, f in zip(swaps, swap_flags) if s.position == 0]),
        count([
            r.greedy if version is None or rule is None
            else any(rule.flags(n, m[version]) for n, m in r.neighbours)
            for r in removals
        ]),
        count([
            r.unchanged_greedy if version is None or rule is None
            else any(rule.flags(n, m[version]) for n, m in r.unchanged)
            for r in removals
        ]),
        count(hint),
    )


def single_rule(v: Validation, keep: Callable[[int, bool], bool], version: str) -> Rule:
    t = threshold_for_rate([c.margins[version] for c in v.correct if keep(c.signer, c.letters_only)], MAX_RATE)
    return Rule(t, t)


def split_rule(v: Validation, keep: Callable[[int, bool], bool], version: str) -> Rule:
    correct = [c for c in v.correct if keep(c.signer, c.letters_only)]
    return Rule(
        threshold_for_rate([c.margins[version] for c in correct if c.position == 0], MAX_RATE),
        threshold_for_rate([c.margins[version] for c in correct if c.position > 0], MAX_RATE),
    )


def skip_first_rule(v: Validation, keep: Callable[[int, bool], bool], version: str) -> Rule:
    correct = [c for c in v.correct if keep(c.signer, c.letters_only)]
    return Rule(NEG_INF, threshold_for_rate([c.margins[version] for c in correct if c.position > 0], MAX_RATE))


def pct(pair: tuple[int, int]) -> str:
    part, whole = pair
    return "n/a" if whole == 0 else f"{part / whole:.1%} ({part:,}/{whole:,})"


def threshold_text(value: float) -> str:
    return "never flag" if value == NEG_INF else f"{value:.2f}"


def rule_text(rule: Rule) -> str:
    if rule.first == rule.rest:
        return threshold_text(rule.rest)
    return f"first {threshold_text(rule.first)}, rest {threshold_text(rule.rest)}"


def rate_row(name: str, rule: Rule | None, r: Rates) -> str:
    threshold = "" if rule is None else rule_text(rule)
    return (
        f"| {name} | {threshold} | {pct(r.false_alarms)} | {pct(r.first_false_alarms)} | "
        f"{pct(r.rest_false_alarms)} | {pct(r.swaps)} | {pct(r.first_swaps)} | {pct(r.removals)} | "
        f"{pct(r.removals_by_chance)} |"
    )


RATE_HEADER = [
    "| Method | Threshold | False alarms | First letter | Other letters | Swaps caught | First-letter swaps | Removals caught | Same letters, nothing removed |",
    "|---|---|---|---|---|---|---|---|---|",
]


# Own recordings -------------------------------------------------------------------------------


# Letter mode ----------------------------------------------------------------------------------


@dataclass
class LetterTake:
    file: str
    letter: str
    target_probability: float  # median over frames, after the site's 10-frame smoothing
    margin: float  # median over frames of log(target) - log(best other letter), smoothed
    top: float  # share of smoothed frames where the target is the top letter
    rival: str  # most common best other letter


def letter_take(path: Path, letter: str, session: object) -> LetterTake | None:
    import onnxruntime  # dev dependency, only needed for this section

    assert isinstance(session, onnxruntime.InferenceSession)
    x = letter_features(settled(load_recording(path)))
    if len(x) == 0:
        return None
    probs = smooth(np.asarray(session.run(None, {"shape": x.astype(np.float32)})[0]))
    k = LETTERS.index(letter)
    others = probs.copy()
    others[:, k] = -1
    rival_index = others.argmax(axis=1)
    floor = np.finfo(np.float32).tiny
    margins = np.log(np.maximum(probs[:, k], floor)) - np.log(np.maximum(probs[np.arange(len(probs)), rival_index], floor))
    rival = LETTERS[int(np.bincount(rival_index, minlength=len(LETTERS)).argmax())]
    return LetterTake(path.name, letter, float(np.median(probs[:, k])), float(np.median(margins)),
                      float((probs.argmax(axis=1) == k).mean()), rival)


# Report ---------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gru")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("~/Datasets/asl-fingerspelling/extract"))
    parser.add_argument("--character-map", type=Path,
                        default=Path("~/Datasets/asl-fingerspelling/rerun/character_to_prediction_index.json"))
    parser.add_argument("--recordings", type=Path, default=Path("~/Datasets/own-recordings"))
    parser.add_argument("--letter-model", type=Path, default=ROOT / "models/letters.onnx")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="default results/margins-<model>.md")
    args = parser.parse_args()

    character_map = load_character_map(args.character_map.expanduser())
    decode = {index: character for character, index in character_map.items()}
    letters = [character_map[c] for c in "abcdefghijklmnopqrstuvwxyz"]
    state = torch.load(args.checkpoint.expanduser(), map_location="cpu")
    model = build_model(args.model, dropout=0.0)
    model.load_state_dict(state["model"])
    model.eval()

    def predict(features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            log_probs, lengths = model(torch.from_numpy(features).unsqueeze(0), torch.tensor([len(features)]))
        return log_probs[0, : int(lengths[0])].double().numpy()

    v = run_validation(predict, args.data.expanduser(), character_map, letters, args.seed)
    print(f"validation: {v.clips} clips, {v.letters_only_clips} letters only, {v.too_short} too short")

    def letters_only(_signer: int, only: bool) -> bool:
        return only

    def every_clip(_signer: int, _only: bool) -> bool:
        return True

    lines = [
        f"# Tutor margins: {args.model} ({date.today().isoformat()})",
        "",
        "Tutor margin check on validation clips. Generated by `scripts/margins_report.py`; numbers only, "
        "data and checkpoint stay out of git. Validation only: the test set is not touched.",
        "",
        "## Setup",
        "",
        f"- **Model:** `{args.model}`, checkpoint `{args.checkpoint.name}`"
        + (f" (epoch {state['epoch']})" if "epoch" in state else "") + ".",
        f"- **Validation clips:** {v.clips:,} kept (section 3 filter), {v.letters_only_clips:,} of them letters "
        f"only. The main set is the letters-only clips, closest to the tutor's words; all clips are a second check, "
        f"where only the letters a to z are swapped, removed or counted. {v.too_short} clips were too short to "
        "hold their own target and are left out.",
        "- **Pairings:** each clip with its true phrase, with one letter swapped for a random different letter, and "
        f"with one letter removed (positions and letters drawn at random, seed {args.seed}).",
        "- **False alarm:** a correct letter flagged on the true pairing. **Swap caught:** the swapped position is "
        "flagged. **Removal caught:** the signer made a letter the shorter target lacks, so no position is wrong "
        "as such; it counts as caught when a letter next to the gap is flagged. **Same letters, nothing removed:** "
        "how often those same letters are flagged on the true pairing, the rate a removal would be \"caught\" by "
        "chance.",
        f"- **Threshold:** flag a letter when its margin is below the threshold; chosen as the highest that keeps "
        f"false alarms at or below {MAX_RATE:.0%} on the letters-only true pairings.",
        "- **Greedy baseline:** greedy decoding, then an edit-distance line-up with the target; substituted or "
        "missing target letters are flagged, and an extra decoded letter flags the target letter after it.",
        "",
    ]

    # Mean against best frame.
    main_correct = [c for c in v.correct if c.letters_only]
    one_frame = sum(c.span == 1 for c in main_correct)
    differences = np.array([abs(c.margins["mean"] - c.margins["best"]) for c in main_correct])
    spans = np.array([c.span for c in main_correct])
    rules = {version: single_rule(v, letters_only, version) for version in VERSIONS}
    agree = sum(
        rules["mean"].flags(c.position, c.margins["mean"]) == rules["best"].flags(c.position, c.margins["best"])
        for c in main_correct
    )
    lines += [
        "## Mean against single best frame",
        "",
        f"- Aligned frames per correct letter: median {np.median(spans):.0f}, mean {spans.mean():.2f}, "
        f"max {spans.max()}; {one_frame / len(main_correct):.1%} of letters get exactly one frame, where the two "
        "versions are the same number.",
        f"- Difference between the two margins: median {np.median(differences):.3f}, 90th percentile "
        f"{np.percentile(differences, 90):.3f}.",
        f"- Each at its own {MAX_RATE:.0%} threshold, they make the same call on {agree / len(main_correct):.1%} "
        "of correct letters.",
        "",
        "## Validation, letters-only clips",
        "",
        "One threshold for every position:",
        "",
        *RATE_HEADER,
    ]
    for version in VERSIONS:
        lines.append(rate_row(f"Margin, {version}", rules[version], rates(v, letters_only, version, rules[version])))
    greedy_rates = rates(v, letters_only, None, None)
    lines.append(rate_row("Greedy baseline", None, greedy_rates))
    greedy_rate = greedy_rates.false_alarms[0] / greedy_rates.false_alarms[1]
    for version in VERSIONS:
        t = threshold_for_rate([c.margins[version] for c in main_correct], greedy_rate)
        lines.append(rate_row(f"Margin, {version}, at the greedy false alarm rate", Rule(t, t),
                              rates(v, letters_only, version, Rule(t, t))))
    detection = {version: rates(v, letters_only, version, rules[version]).swaps[0] for version in VERSIONS}
    chosen = max(VERSIONS, key=lambda version: (detection[version], version == "mean"))
    hint = rates(v, letters_only, chosen, rules[chosen]).hint_right
    lines += [
        "",
        f"Higher swap detection at the same false alarm cap: **{chosen}** (ties go to mean).",
        f"Hint check ({chosen}): of the caught swaps, the hint names the letter actually signed in {pct(hint)}.",
        "",
        "### First letters",
        "",
        "The same table for the chosen version under three rules for the first letter: one threshold for all, a "
        f"separate first-letter threshold (each group capped at {MAX_RATE:.0%}), and never flagging the first letter.",
        "",
        *RATE_HEADER,
    ]
    options = {
        "One threshold": rules[chosen],
        "Separate first threshold": split_rule(v, letters_only, chosen),
        "First letter not scored": skip_first_rule(v, letters_only, chosen),
    }
    for name, rule in options.items():
        lines.append(rate_row(name, rule, rates(v, letters_only, chosen, rule)))

    lines += [
        "",
        "### Is the threshold stable across people?",
        "",
        "The 15 validation signers split in two halves (alternating in sorted order). Each rule is chosen on one "
        "half and measured on the other.",
        "",
        "| Rule | Chosen on | Measured on | Threshold | False alarms | First letter | Swaps caught | Removals caught |",
        "|---|---|---|---|---|---|---|---|",
    ]
    halves = {"A": lambda s, o: o and s % 2 == 0, "B": lambda s, o: o and s % 2 == 1}
    for name, make in (("One threshold", single_rule), ("Separate first threshold", split_rule)):
        for fit, test in (("A", "B"), ("B", "A")):
            rule = make(v, halves[fit], chosen)
            r = rates(v, halves[test], chosen, rule)
            lines.append(
                f"| {name} | {fit} | {test} | {rule_text(rule)} | {pct(r.false_alarms)} | "
                f"{pct(r.first_false_alarms)} | {pct(r.swaps)} | {pct(r.removals)} |"
            )

    lines += [
        "",
        "## All validation clips (letters a to z only), same thresholds",
        "",
        *RATE_HEADER,
    ]
    for name, rule in options.items():
        lines.append(rate_row(f"{name} ({chosen})", rule, rates(v, every_clip, chosen, rule)))
    lines.append(rate_row("Greedy baseline", None, rates(v, every_clip, None, None)))

    # Doubles, with blank as a rival.
    doubles = [c for c in main_correct if c.double_margins is not None]
    double_threshold = (
        threshold_for_rate([c.double_margins[chosen] for c in doubles if c.double_margins], MAX_RATE)
        if doubles else None
    )
    lines += [
        "",
        "## Second letters of doubles, with blank as a rival (measured only)",
        "",
        "A double held without a bounce looks like one letter, then blank, so the plain margin (letters only) has "
        "nothing to catch. This variant lets blank be the rival for the second letter of a double.",
        "",
        f"- Correct second letters of doubles in letters-only validation: {len(doubles)}.",
    ]
    if doubles and double_threshold is not None:
        plain = [options["One threshold"].flags(c.position, c.margins[chosen]) for c in doubles]
        assert all(c.double_margins for c in doubles)
        variant = [c.double_margins[chosen] < double_threshold for c in doubles if c.double_margins]
        lines += [
            f"- Plain margin ({chosen}, one threshold): false alarms on them {pct(count(plain))}.",
            f"- With blank as a rival: threshold {double_threshold:.2f} for at most {MAX_RATE:.0%} false alarms on "
            f"them; flagged by either rule {pct(count([a or b for a, b in zip(plain, variant)]))}.",
            "- Validation has no labelled held doubles, so this cannot measure detection; only our own takes below can.",
        ]

    # Own recordings.
    recordings = args.recordings.expanduser()
    mistakes_folder = recordings / "mistakes"
    with (mistakes_folder / "labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    word_labels = [r for r in labels if r["kind"] == "word"]
    mistakes = own_words(
        [(mistakes_folder / r["file"], int(r["position"]) - 1, r["error"]) for r in word_labels],
        predict, character_map, letters, decode,
    )
    correct_paths = sorted(recordings.glob("p1_word_*.json"))
    correct_words = own_words([(p, None, "") for p in correct_paths], predict, character_map, letters, decode)
    final_rule = options["One threshold"]

    lines += [
        "",
        "## Our own recordings (test only, raw counts)",
        "",
        f"Rule: {chosen} margin, one threshold ({rule_text(final_rule)})"
        + (f"; the doubles variant adds blank as a rival below {double_threshold:.2f}." if double_threshold else ".")
        + " Positions count from 1.",
        "",
        "### Labelled beginner mistakes (p1, mistakes folder)",
        "",
        "| Word | Greedy | Mistake | Labelled | Margin there | With blank as rival there | Flagged (margin) | Flagged (with doubles variant) | Flagged (greedy) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    caught = {"margin": 0, "variant": 0, "greedy": 0}
    for w in mistakes:
        if w.scores is None or w.labelled is None:
            lines.append(f"| {w.word} | invalid clip | {w.error} | | | | | | |")
            continue
        plain_flags = flagged_positions(w, chosen, final_rule, None)
        variant_flags = flagged_positions(w, chosen, final_rule, double_threshold)
        greedy = [p for p, f in enumerate(w.greedy) if f]
        s = w.scores[w.labelled]
        margin = s.mean if chosen == "mean" else s.best
        blank = s.mean_with_blank if chosen == "mean" else s.best_with_blank
        blank_text = "not a double" if blank is None else f"{blank.value:.2f}"
        caught["margin"] += w.labelled in plain_flags
        caught["variant"] += w.labelled in variant_flags
        caught["greedy"] += w.labelled in greedy
        lines.append(
            f"| {w.word} | {w.decoded} | {w.error} | {w.labelled + 1} ({w.word[w.labelled]}) | "
            f"{margin.value:.2f} against {decode[margin.rival]} | {blank_text} | {positions_text(w.word, plain_flags)} | "
            f"{positions_text(w.word, variant_flags)} | {positions_text(w.word, greedy)} |"
        )
    lines += [
        "",
        f"Caught at the labelled position: margin {caught['margin']} of {len(mistakes)}, with doubles variant "
        f"{caught['variant']} of {len(mistakes)}, greedy {caught['greedy']} of {len(mistakes)}.",
        "",
        f"### p1's {len(correct_words)} correct words",
        "",
        "| Method | Letters flagged | First letters flagged | Other letters flagged | Words with any flag |",
        "|---|---|---|---|---|",
    ]
    valid = [w for w in correct_words if w.scores is not None]
    for name, positions_of in (
        ("Margin", lambda w: flagged_positions(w, chosen, final_rule, None)),
        ("Margin with doubles variant", lambda w: flagged_positions(w, chosen, final_rule, double_threshold)),
        ("Greedy baseline", lambda w: [p for p, f in enumerate(w.greedy) if f]),
    ):
        flags = [(w, positions_of(w)) for w in valid]
        total = sum(len(w.word) for w in valid)
        lines.append(
            f"| {name} | {pct((sum(len(f) for _, f in flags), total))} | "
            f"{pct((sum(0 in f for _, f in flags), len(valid)))} | "
            f"{pct((sum(sum(p > 0 for p in f) for _, f in flags), total - len(valid)))} | "
            f"{pct((sum(bool(f) for _, f in flags), len(valid)))} |"
        )
    lines += ["", "Flagged letters on the correct words (margin rule, with doubles variant):", ""]
    for w in valid:
        found = flagged_positions(w, chosen, final_rule, double_threshold)
        if found:
            assert w.scores is not None
            parts = []
            for p in found:
                s = w.scores[p]
                m = s.mean if chosen == "mean" else s.best
                parts.append(f"{p + 1} ({w.word[p]}, margin {m.value:.2f} against {decode[m.rival]})")
            lines.append(f"- {w.word} (greedy {w.decoded}): " + "; ".join(parts))
    first = []
    for w in valid:
        assert w.scores is not None
        first.append((w.scores[0].mean.value if chosen == "mean" else w.scores[0].best.value, w.word))
    first.sort()
    lines += [
        "",
        "First-letter margins on the correct words, lowest five: "
        + ", ".join(f"{word} {m:.2f}" for m, word in first[:5]) + ".",
    ]
    second = []
    for w in valid:
        assert w.scores is not None
        for p, s in enumerate(w.scores):
            blank = s.mean_with_blank if chosen == "mean" else s.best_with_blank
            if blank is not None:
                second.append(f"{w.word} {p + 1} ({w.word[p]}) {blank.value:.2f}")
    lines.append("Second letters of doubles on the correct words, margin with blank as a rival: " + ", ".join(second) + ".")
    if [w for w in correct_words if w.scores is None]:
        lines.append(f"- Invalid clips: {', '.join(w.word for w in correct_words if w.scores is None)}")

    # Letter mode.
    if args.letter_model.exists():
        import onnxruntime

        session = onnxruntime.InferenceSession(str(args.letter_model))
        letter_labels = [r for r in labels if r["kind"] == "letter"]
        wrong = [letter_take(mistakes_folder / r["file"], r["letter"], session) for r in letter_labels]
        take_name = re.compile(r"p1_letter_([a-z])_\d{8}-\d{6}\.json")
        right = []
        for path in sorted(recordings.glob("p1_letter_*.json")):
            match = take_name.fullmatch(path.name)
            if match:
                right.append(letter_take(path, match.group(1), session))
        right_takes = [t for t in right if t is not None]
        lines += [
            "",
            "## Letter mode (measured only)",
            "",
            f"`{args.letter_model.name}` on p1's letter takes, after the site's 10-frame smoothing and the 1.5 s "
            "settle trim. Medians over each take's frames. **Caution:** the correct takes are the model's own "
            "training data, so their numbers are better than a new take would get; the mistakes were never trained on.",
            "",
            f"- Correct takes ({len(right_takes)}): target probability median "
            f"{np.median([t.target_probability for t in right_takes]):.3f} (lowest "
            f"{min(t.target_probability for t in right_takes):.3f}); margin median "
            f"{np.median([t.margin for t in right_takes]):.2f} (lowest {min(t.margin for t in right_takes):.2f}); "
            f"takes whose median margin is below 0: {sum(t.margin < 0 for t in right_takes)}.",
            "",
            "| Mistake take | Error | Target probability | Margin | Target on top | Main rival | Same letter's correct takes: lowest margin |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, take in zip(letter_labels, wrong):
            if take is None:
                lines.append(f"| {label['letter']} | {label['error']} | no usable frames | | | | |")
                continue
            same = [x.margin for x in right_takes if x.letter == take.letter]
            lowest = f"{min(same):.2f} ({len(same)} takes)" if same else "none"
            lines.append(
                f"| {take.letter} ({take.file[-20:-5]}) | {label['error']} | {take.target_probability:.3f} | {take.margin:.2f} | "
                f"{take.top:.0%} | {take.rival} | {lowest} |"
            )

    out = args.out or ROOT / f"results/margins-{args.model}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
