"""Train the single-letter model on our own recordings.

Reads ~/Datasets/own-recordings/p<N>_letter_<l>_<time>.json (top folder only: mistakes/
holds deliberately wrong takes), evaluates, trains a final model on every take, exports
it to ONNX and rewrites results/letters.md. Run it again whenever new people are added:

    uv run python scripts/train_letters.py

The main test leaves one recording round out (still takes, first varied takes, second varied
takes): train on the others, test on it. That is still one person, so it says nothing about new
people; with 2 or more people it also runs leave-one-person-out.

When the mined letters of scripts/mine_letters.py are present, the final model also trains on
them (SHIPPED_MIX, chosen in results/letters-combined.md) and the report adds the new-person
proxy: groups of competition signers, each read by models that never saw them. --p1-only skips them.

--asl-hg also trains the final model on ASL-HG's photos (20 letters, scripts/asl_hg.py), as the shipped
model does since results/asl-hg.md; the evaluations above it are unchanged.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from lab.training import (
    BLOCKS,
    COMPARE_SEEDS,
    GAP_FRAMES,
    LETTERS,
    MAX_DEGREES,
    RECORDINGS,
    ROOT,
    SETTLE_MS,
    SHIPPED_MIX,
    SMOOTH_FRAMES,
    LetterMLP,
    OtherSigners,
    Predict,
    Scores,
    Settings,
    Take,
    export_onnx,
    fit_model,
    frame_letter_accuracy,
    leave_one_person_out,
    leave_one_round_out,
    load_exclusions,
    load_other_signers,
    load_takes,
    merge,
    per_letter,
    probabilities,
    score,
    stack,
    stranger_proxy,
    time_block_check,
    train,
    train_mixed,
)
from letters_in_words import CHARACTER_MAP, CHECKPOINT, WordLetter, letters_in_words

# Setups compared on held-out rounds: name, image-plane cap, toward-or-away cap.
SETUPS = (
    ("No turning", 0.0, 0.0),
    ("Image plane up to 35 (previous model's setup)", 35.0, 0.0),
    ("Image plane up to 60", 60.0, 0.0),
    ("Toward or away up to 30 only", 0.0, 30.0),
    ("Image plane 35, toward or away up to 15", 35.0, 15.0),
    ("Image plane 35, toward or away up to 30", 35.0, 30.0),
    ("Image plane 35, toward or away up to 45", 35.0, 45.0),
)

ROUND_NAMES = {0: "still takes", 1: "first varied take", 2: "second varied take"}

# Letters that broke in live testing, or that the take review flagged, in groups.
FOCUS = ("mn", "es", "ruv", "pq", "d", "o", "x", "g", "k", "b")


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%" if whole else "n/a"


def confusion_lines(confusions: Counter[tuple[int, int]], frames: int, top: int = 8) -> list[str]:
    if not confusions:
        return ["No frame was misread."]
    lines = ["| Signed | Read as | Frames | Share of all test frames |", "|---|---|---|---|"]
    for (true, predicted), count in confusions.most_common(top):
        lines.append(
            f"| {LETTERS[true].upper()} | {LETTERS[predicted].upper()} | {count} | {percent(count, frames)} |"
        )
    return lines


def word_letter_lines(found: Sequence[WordLetter], models: Sequence[tuple[str, LetterMLP]]) -> list[str]:
    """Each held letter inside a word, read from the mean probabilities over its aligned frames."""
    usable = [w for w in found if w.letter in LETTERS and len(w.features)]
    lines = [
        "## Letters inside own words (weak check)",
        "",
        "**Weak check.** The word model (GRU) and forced alignment (`scripts/align.py`) pick "
        "the frames of each letter in p1's own word recordings, and both letter models read "
        "them (mean probability over the letter's frames). These are different takes from "
        "the letter recordings, but the same person on the same day and seat. The GRU marks "
        "each letter on only 1 or 2 frames, which may sit early or late in the held shape, "
        "and it places dropped first letters with low confidence "
        "(`results/alignment-gru-own-words.md`), so some 'misreads' may be alignment errors. "
        f"J and Z are left out (they move). {len(usable)} letters in "
        f"{len({w.word for w in usable})} words, "
        f"{sum(len(w.features) for w in usable)} frames.",
        "",
        "| Model | Letters read right | Most common misreads (signed as read) |",
        "|---|---|---|",
    ]
    for name, model in models:
        right = 0
        wrong: Counter[str] = Counter()
        for w in usable:
            read = LETTERS[int(probabilities(model, w.features).mean(axis=0).argmax())]
            right += read == w.letter
            if read != w.letter:
                wrong[f"{w.letter.upper()} as {read.upper()}"] += 1
        misreads = ", ".join(f"{k} ({n})" for k, n in wrong.most_common(8)) or "none"
        lines.append(f"| {name} | {right} of {len(usable)} ({percent(right, len(usable))}) | {misreads} |")
    return lines


def read_as(scores: Scores, letter: int, top: int = 3) -> str:
    """The letters `letter` was most often misread as, with shares of its frames."""
    frames = scores.letter_frames[letter]
    wrong = sorted(((n, p) for (t, p), n in scores.confusions.items() if t == letter), reverse=True)
    return ", ".join(f"{LETTERS[p].upper()} {100 * n / frames:.0f}%" for n, p in wrong[:top]) or "none"


Comparison = list[tuple[str, Settings, list[dict[int, Scores]]]]


def compare_setups(takes: Sequence[Take], settings: Settings) -> Comparison:
    """Leave-one-round-out for every setup in SETUPS, once per seed in COMPARE_SEEDS."""
    rows = []
    for name, plane, depth in SETUPS:
        tried = replace(settings, max_degrees=plane, depth_degrees=depth)
        runs = [leave_one_round_out(takes, replace(tried, seed=seed)) for seed in COMPARE_SEEDS]
        rows.append((name, tried, runs))
    return rows


def comparison_lines(comparison: Comparison, chosen: Settings) -> list[str]:
    rounds = sorted({r for _, _, runs in comparison for r in runs[0]})
    lines = [
        "| Setup | " + " | ".join(f"Round {r} held out" for r in rounds) + " | All rounds | Smoothed | Lowest seed |",
        "|---|" + "---|" * (len(rounds) + 3),
    ]
    for name, tried, runs in comparison:
        cells = []
        for r in rounds:
            cells.append(f"{100 * np.mean([s[r].correct / s[r].frames for s in runs]):.1f}%")
        totals = [merge(list(s.values())) for s in runs]
        overall = [t.correct / t.frames for t in totals]
        smoothed = np.mean([t.smoothed_correct / t.frames for t in totals])
        mark = " (chosen)" if (tried.max_degrees, tried.depth_degrees) == (chosen.max_degrees, chosen.depth_degrees) else ""
        lines.append(
            f"| {name}{mark} | " + " | ".join(cells)
            + f" | {100 * np.mean(overall):.1f}% | {100 * smoothed:.1f}% | {100 * min(overall):.1f}% |"
        )
    return lines


def round_lines(takes: Sequence[Take], results: dict[int, Scores]) -> list[str]:
    lines = [
        "| Held out | What it is | Takes | Letters not in this round | Letters missing from training | Frames | Accuracy | Smoothed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r, s in results.items():
        held = {t.letter for t in takes if t.round == r}
        trained = {t.letter for t in takes if t.round != r}
        absent = "".join(LETTERS[i] for i in range(len(LETTERS)) if i not in held).upper() or "none"
        missing = "".join(LETTERS[i] for i in sorted(held - trained)).upper() or "none"
        count = sum(t.round == r for t in takes)
        lines.append(
            f"| {r} | {ROUND_NAMES.get(r, 'varied take')} | {count} | {absent} | {missing} | {s.frames} | "
            f"{percent(s.correct, s.frames)} | {percent(s.smoothed_correct, s.frames)} |"
        )
    total = merge(list(results.values()))
    lines.append(
        f"| all | | {len(takes)} | | | {total.frames} | {percent(total.correct, total.frames)} | "
        f"{percent(total.smoothed_correct, total.frames)} |"
    )
    return lines


def letter_lines(results: dict[int, Scores]) -> list[str]:
    total = merge(list(results.values()))
    by_round = {r: frame_letter_accuracy(s) for r, s in results.items()}
    overall = frame_letter_accuracy(total)
    lines = [
        "| Letter | " + " | ".join(f"Round {r}" for r in results) + " | All | Most often misread as (share of its frames) |",
        "|---|" + "---|" * (len(results) + 2),
    ]
    for i, letter in enumerate(LETTERS):
        if i not in overall:
            continue
        cells = [f"{100 * by_round[r][i]:.0f}%" if i in by_round[r] else "-" for r in results]
        lines.append(
            f"| {letter.upper()} | " + " | ".join(cells) + f" | {100 * overall[i]:.1f}% | {read_as(total, i)} |"
        )
    return lines


def focus_lines(results: dict[int, Scores]) -> list[str]:
    total = merge(list(results.values()))
    lines = [
        "| Group | Signed | Frames | Read right | Misread as (share of its frames) |",
        "|---|---|---|---|---|",
    ]
    for group in FOCUS:
        for letter in group:
            i = LETTERS.index(letter)
            frames = total.letter_frames[i]
            right = frames - sum(n for (t, _), n in total.confusions.items() if t == i)
            lines.append(
                f"| {'/'.join(group).upper()} | {letter.upper()} | {frames} | {percent(right, frames)} | {read_as(total, i)} |"
            )
    return lines


def stranger_lines(
    takes: Sequence[Take], settings: Settings, others: OtherSigners, p1_rounds: dict[int, Scores]
) -> list[str]:
    """How own-takes-only training and the shipped mix read the mined signers, each group read by
    models that never saw it; and the shipped mix on p1's held-out rounds."""
    own_x, own_y = stack([t.features for t in takes], [t.letter for t in takes])
    y = others.letters
    own_only = probabilities(train(own_x, own_y, settings), others.features).argmax(axis=1)

    def fit(x: np.ndarray, labels: np.ndarray) -> Predict:
        model = train_mixed(own_x, own_y, x, labels, SHIPPED_MIX, settings)
        return lambda frames: probabilities(model, frames)

    mixed = stranger_proxy(fit, others.features, y, others.groups)
    mixed_rounds = merge(list(leave_one_round_out(takes, settings, others).values()))
    # p1_rounds trained on p1 alone; with other people, their takes also train the own-only row.
    only_p1 = all(t.person == "p1" for t in takes)
    alone_rounds = merge(list((p1_rounds if only_p1 else leave_one_round_out(takes, settings)).values()))
    groups = np.unique(others.groups)
    own_people = " and ".join(sorted({t.person for t in takes}))

    def row(name: str, rounds: Scores, predicted: np.ndarray) -> str:
        by_group = [np.nanmean(per_letter(y[others.groups == g], predicted[others.groups == g])) for g in groups]
        return (
            f"| {name} | {percent(rounds.correct, rounds.frames)} | {percent(int((predicted == y).sum()), len(y))} | "
            f"{100 * np.nanmean(per_letter(y, predicted)):.1f}% | {100 * min(by_group):.1f}% |"
        )

    alone_letters, mixed_letters = per_letter(y, own_only), per_letter(y, mixed)
    lines = [
        "## Other signers (new-person proxy)",
        "",
        f"Letters mined from {len(np.unique(others.groups))} groups of competition signers "
        f"({len(y)} rows, `results/mined-letters.md`). For each group, a model trained on every own take "
        f"({own_people}) plus the other groups' mined rows reads the group's rows; training on own takes only never "
        "sees mined rows, so one model reads them all. 'Per-letter mean' counts every letter the same, however many "
        "rows it has. The p1 held-out rounds keep every other person's takes in training. Seed 0; the comparison of "
        "mixes, with 3 seeds and every letter, is in `results/letters-combined.md`.",
        "",
        "**What this can and cannot tell us.** It is the first measure of reading people the model has never seen "
        "(106 signers, many hands, cameras and rooms). But the labels come from the word model and forced "
        "alignment, and a shape-only model trained on other signers agrees with them on only about 88.6% of rows, so "
        "about 1 row in 9 may be mislabelled and no model should score near 100%. Models trained on mined rows also "
        "learn the competition's own style (fluent signers inside fast phrases, MediaPipe Holistic tracking), which "
        "p1-only training cannot. So read it as which training reads strangers better, not as how well the tutor "
        "will work for a new learner; only recordings of new people in the tutor answer that.",
        "",
        "| Training | p1 held-out rounds, per frame | Strangers, per frame | Strangers, per-letter mean | Strangers, worst group |",
        "|---|---|---|---|---|",
        row(f"Own takes only ({own_people}; p1 alone was the model shipped before mined letters)", alone_rounds, own_only),
        row(f"{SHIPPED_MIX.name} (shipped)", mixed_rounds, mixed),
        "",
        "Per letter (strangers; p1 held-out rounds in brackets):",
        "",
        "| Letter | Strangers rows | Own takes only | " + SHIPPED_MIX.name + " |",
        "|---|---|---|---|",
    ]
    alone_p1, mixed_p1 = frame_letter_accuracy(alone_rounds), frame_letter_accuracy(mixed_rounds)
    for i, letter in enumerate(LETTERS):
        lines.append(
            f"| {letter.upper()} | {int((y == i).sum())} | {100 * alone_letters[i]:.0f}% ({100 * alone_p1.get(i, np.nan):.0f}%) | "
            f"{100 * mixed_letters[i]:.0f}% ({100 * mixed_p1.get(i, np.nan):.0f}%) |"
        )
    return lines + [""]


def report(
    takes: Sequence[Take],
    settings: Settings,
    onnx_path: Path,
    final: LetterMLP,
    excluded_frames: int,
    words: Sequence[str] = (),
    others: OtherSigners | None = None,
) -> str:
    people = sorted({t.person for t in takes})
    rounds = sorted({t.round for t in takes})
    lines = [
        f"# Single-letter model ({date.today().isoformat()})",
        "",
        "Numbers only. The recordings stay in `~/Datasets/own-recordings/` and are never committed. "
        "Rerun with `uv run python scripts/train_letters.py`, which rewrites this file "
        "(about 3 minutes on a laptop CPU).",
        "",
        "## Data",
        "",
        "| Person | Round | What it is | Takes | Frames used | Letters |",
        "|---|---|---|---|---|---|",
    ]
    for p in people:
        for r in rounds:
            own = [t for t in takes if t.person == p and t.round == r]
            if not own:
                continue
            names = "".join(LETTERS[i] for i in sorted(t.letter for t in own)).upper()
            lines.append(
                f"| {p} | {r} | {ROUND_NAMES.get(r, 'varied take')} | {len(own)} | "
                f"{sum(len(t.features) for t in own)} | {names} |"
            )
    lines += [
        "",
        "**Still takes** (round 0) are 10 s of one letter held still. Their first "
        f"{SETTLE_MS / 1000:g} s is dropped: comparing each half second with the take's typical "
        "shape, F is still moving into shape for about 1 s and C and Q for about 1.5 to 2 s. "
        "The old still C is in `mistakes/` (fingers too straight), so C has only varied takes.",
        "",
        "**Varied takes** (rounds 1 and 2: the first and second varied take of each letter, by "
        "time) are 10 s each of deliberate variation: tilting, turning toward and away from the "
        "camera, moving nearer and further, and the natural slop of a beginner's thumb and "
        "fingers. They are in shape from the first frame, so nothing is cut from their start. "
        "Several hold a different base orientation from the still take (C, D and O palm "
        "forward, G and H palm toward the signer, K and X sideways). L and Y have one varied "
        "take each, so round 2 has no L or Y.",
        "",
        "**p3** (a second beginner) recorded one varied take each of A, D, E, M, N, R, S, T, U, V, W and X and two "
        "of O, later the same day, at about 21 frames a second (p1's at about 24). Her takes vary less "
        "than p1's (tilt mostly within 15 degrees of her usual angle, distance within about 10%). Her tracking had "
        "extra detections from her jacket; the review (`scripts/review_takes.py`) found the spec's hand choice "
        "picks her real hand except in the first 1.4 s of X, where a small partial fit scored higher, and those "
        "frames are excluded. Her new-person test, before any training on her, is in `results/p3-new-person.md`.",
        "",
        f"`exclusions.csv` (next to the recordings) removes {excluded_frames} frames from the varied "
        "takes: tracker glitches, frames the tracker fitted as a left hand, deliberate palm-toward-"
        "signer stretches, and stretches that look like another letter. Takes in `mistakes/` "
        "are not used.",
        "",
        "## Model",
        "",
        f"MLP 63 -> 128 -> 64 -> 24 with ReLU and dropout {settings.dropout}, "
        f"{sum(p.numel() for p in LetterMLP().parameters()):,} parameters. Input: one frame's 63 "
        "shape numbers (`docs/features-spec.md` section 5). Cross-entropy loss, AdamW "
        f"(learning rate {settings.learning_rate:g}, weight decay {settings.weight_decay:g}), "
        f"batch {settings.batch_size}, {settings.epochs} epochs, seed {settings.seed}, CPU. "
        f"'Smoothed' means the mean of the last {SMOOTH_FRAMES} frames' probabilities, as in the "
        "live letter mode.",
        "",
        "Training only (augmentation, meaning made-up variations of the real frames): each "
        "epoch, every frame is first turned toward or away from the camera by a fresh random "
        f"angle up to plus or minus {settings.depth_degrees:g} degrees about the image's vertical "
        "axis and, separately, about its horizontal axis, then turned in the image plane (about "
        f"the camera's line of sight) by up to plus or minus {settings.max_degrees:g} degrees. "
        "All turns are about the wrist and keep every length, so the 3D hand size is unchanged "
        "and turning the finished 63 numbers is the same as turning the landmarks. There is no "
        "scaling (each frame is divided by its own size) and no added noise.",
        "",
        "## Held-out rounds (the main test)",
        "",
        "**Still one person.** Every number below is p1, in one session, with one camera and "
        "one room. Leaving a round out tests whether the model reads this person's poses it "
        "has not seen (other tilts, turns and slop), not whether it reads a new person. "
        "The tables in this section train on p1 only; adding other signers' letters is in "
        "'Other signers' below, and other people's takes in 'Leave-one-person-out'.",
        "",
        "Each test trains on two rounds and tests on the third, so every frame is tested by a "
        "model that never saw its take. Letters missing from a round are simply not tested in "
        "that round; every letter is in at least one training round of every test.",
        "",
        "### Setups compared",
        "",
        f"Mean of {len(COMPARE_SEEDS)} trainings with different seeds (random starts), per-frame "
        "accuracy. 'Lowest seed' is the worst of those trainings on all rounds together, to "
        "show how much a single training can vary.",
        "",
    ]
    p1 = [t for t in takes if t.person == "p1"]
    comparison = compare_setups(p1, settings)
    lines += comparison_lines(comparison, settings)
    chosen = next(
        (runs[COMPARE_SEEDS.index(settings.seed)] for _, tried, runs in comparison
         if (tried.max_degrees, tried.depth_degrees) == (settings.max_degrees, settings.depth_degrees)),
        None,
    )
    results = chosen if chosen is not None else leave_one_round_out(p1, settings)
    lines += [
        "",
        "Why this setup (measured 2026-12-09 with 5 seeds per setup; the table above reruns with "
        "3, so its last digit can move):",
        "",
        "- **Turning toward or away from the camera is the clear gain**: about 2 points over "
        "image-plane turning alone (89.3% to 91.5%, against a seed-to-seed spread of about 1.2 "
        "points), mostly from R (79% to 93% of its frames), O, C and U. Turning only toward or "
        "away, without the image-plane turn, is worse (88.6%), so both are kept.",
        "- **A wider image-plane turn does not help**: 60 degrees ties 35 alone (89.3%) and is "
        "worse with toward-or-away turning added (90.7% against 91.5%), so it stays at 35.",
        "- **Toward-or-away caps of 15, 30, 45 and 60 degrees tie overall** (91.4% to 91.8%). At "
        "60, S and N start to drop (S 84% to 76%, N 73% to 70%, 3 seeds). 30 sits in the middle "
        "of the flat stretch. MediaPipe's depth (z) is its least accurate coordinate, and "
        "turning toward or away mixes z into x and y, which is a second reason not to push it.",
        "- **The letters that differ by where the hand points stay apart**: P (K pointing down) "
        "and Q (G pointing down) read at 100% at every cap.",
        "- **Old still K and G fail in every setup**: when round 0 is held out, the whole old K "
        "reads as V and the whole old G as L. Their base orientation differs from the varied "
        "K and G takes by a large turn (the take review measured 60 to 130 degrees between old "
        "and new orientations), more than any training turn makes up. The final model trains "
        "on both, so it has seen both poses; a third person's K and G will show whether that "
        "is enough.",
        "",
    ]

    fit = score(final, takes)
    lines += [
        "### Chosen setup, seed " + str(settings.seed),
        "",
        *round_lines(p1, results),
        "",
        f"Not underfitting: the final model reads {percent(fit.correct, fit.frames)} of its own "
        "training frames (unturned), far above the held-out rounds, so the gap is poses it has "
        "not seen rather than too small a model. A larger MLP was therefore not tried.",
        "",
        "### Most common confusions, all held-out rounds together",
        "",
    ]
    total = merge(list(results.values()))
    lines += confusion_lines(total.confusions, total.frames, top=12)
    lines += [
        "",
        "### Per letter",
        "",
        "Per-frame accuracy when that letter's round was held out ('-': no take in that round).",
        "",
        *letter_lines(results),
        "",
        "### Letters that broke in live testing",
        "",
        "All held-out rounds together.",
        "",
        *focus_lines(results),
        "",
    ]

    if others is not None:
        lines += stranger_lines(takes, settings, others, results)

    if len(people) >= 2:
        by_person = leave_one_person_out(takes, settings, others)
        letters_of = {p: sorted({t.letter for t in takes if t.person == p}) for p in people}
        lines += [
            "## Leave-one-person-out",
            "",
            "Train on everyone else"
            + (f" plus the mined rows ('{SHIPPED_MIX.name}')" if others is not None else "")
            + ", test on the person left out. This measures how well the model reads someone it has "
            "never seen. Letters missing from training are not tested: the mix gives mined rows only to "
            "letters with own frames, so the model never learns them. Seed 0; 3 seeds and the per-letter "
            "effect of adding p3 are in `results/p3-new-person.md`.",
            "",
            "| Held out | Letters they have | Letters missing from training (not tested) | Frames tested | Accuracy | Smoothed |",
            "|---|---|---|---|---|---|",
        ]
        for p, s in by_person.items():
            trained = {t.letter for t in takes if t.person != p}
            missing = "".join(LETTERS[i] for i in letters_of[p] if i not in trained).upper() or "none"
            lines.append(
                f"| {p} | {len(letters_of[p])} | {missing} | {s.frames} | "
                f"{percent(s.correct, s.frames)} | {percent(s.smoothed_correct, s.frames)} |"
            )
        lines += [""]

    blocks = merge(time_block_check(takes, settings))
    lines += [
        "## Within-take check (sanity only)",
        "",
        f"The old headline check: each take cut into {BLOCKS} time blocks, training on 4 blocks "
        f"of every take and testing on the fifth, with {GAP_FRAMES} frames left out each side. "
        f"With the chosen setup it reads {percent(blocks.correct, blocks.frames)} of "
        f"{blocks.frames} frames. Because the test frames come from takes the model trained on, "
        "this is much easier than the held-out rounds above, which is why it no longer is the "
        "headline: the previous model scored 100% here and still broke on small pose changes live.",
    ]

    lines += ["", *words]
    lines += [
        "",
        "## Final model",
        "",
        "Trained on every frame of every take above (all rounds), with the chosen setup"
        + (f", plus every mined row of the other signers mixed as '{SHIPPED_MIX.name}'" if others is not None else "")
        + ", and "
        f"exported to `{onnx_path.relative_to(ROOT) if onnx_path.is_relative_to(ROOT) else onnx_path.name}` "
        "(input `shape`, 63 numbers per frame; output `probabilities`, 24 letters in the order "
        + LETTERS.upper() + ").",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RECORDINGS)
    parser.add_argument("--exclusions", type=Path, default=None, help="default: exclusions.csv in --data")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "letters.md")
    parser.add_argument("--onnx", type=Path, default=ROOT / "models" / "letters.onnx")
    parser.add_argument("--epochs", type=int, default=Settings.epochs)
    parser.add_argument("--p1-only", action="store_true", help="do not mix in letters mined from other signers")
    parser.add_argument("--asl-hg", action="store_true", help="also train the final model on ASL-HG photos")
    args = parser.parse_args(argv)

    exclusions = load_exclusions(args.exclusions or args.data / "exclusions.csv")
    takes = load_takes(args.data, exclusions)
    if not takes:
        raise SystemExit(f"No letter takes in {args.data}")
    excluded = sum(len(t.features) for t in load_takes(args.data)) - sum(len(t.features) for t in takes)
    settings = Settings(epochs=args.epochs)
    others = None if args.p1_only else load_other_signers()
    x, y = stack([t.features for t in takes], [t.letter for t in takes])
    extra = None
    if args.asl_hg:
        if others is None:
            raise SystemExit("--asl-hg needs the mined letters")
        from lab.asl_hg_photos import load_photos, without_turned

        photos = without_turned(load_photos())
        extra = (photos.features, photos.letters)
    final = fit_model(x, y, settings, others, extra)
    if CHECKPOINT.exists() and CHARACTER_MAP.exists():
        still = [t for t in takes if t.round == 0]
        models = [
            (
                f"Still takes only, image plane up to {MAX_DEGREES:g} degrees (the first model)",
                train(*stack([t.features for t in still], [t.letter for t in still]), replace(settings, depth_degrees=0)),
            ),
        ]
        if others is not None:
            models.append(("Every own take, chosen setup, no mined rows", train(x, y, settings)))
        models.append((f"Every take, chosen setup{', ' + SHIPPED_MIX.name if others is not None else ''} (shipped)", final))
        words = word_letter_lines(letters_in_words(args.data), models)
    else:
        words = ["## Letters inside own words", "", "Skipped: no word model checkpoint (see `scripts/letters_in_words.py`)."]
    text = report(takes, settings, args.onnx, final, excluded, words, others)
    export_onnx(final, args.onnx)
    args.results.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
