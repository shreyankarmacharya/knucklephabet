"""Mine labelled still letters from the competition clips, for a letter model with many hands.

Each clip's known phrase is fitted onto the word model's (GRU's) frames by forced alignment
(scripts/align.py). For every still letter (not J or Z) the frame where the GRU is surest of it,
plus a few neighbours, become examples with the 63 shape numbers of features spec section 5.
Every example keeps its confidence, so a later step can choose its own cut-off:

    uv run python scripts/mine_letters.py mine     # writes ~/Datasets/asl-fingerspelling/mined-letters/
    uv run python scripts/mine_letters.py report   # checks label quality, writes results/mined-letters.md

Competition rule 7.B: the data and anything extracted from it stay outside the repo.
"""

import argparse
import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from align import Alignment, force_align
from decode import BLANK
from features import (
    COMPETITION_ASPECT,
    SHAPE,
    Clip,
    competition_clip,
    encode_label,
    letter_features,
    load_character_map,
    load_recording,
    present_frames,
    trim,
    word_features,
)
from lab.mined import CHOSEN, CUTOFFS, EXTRACT, MINED, SPLITS, Cutoff, Mined, select, signer_folds, signer_keys
from lab.training import LETTERS, NAME, RECORDINGS, LetterMLP, Settings, probabilities, settled, smooth, train
from letters_in_words import CHARACTER_MAP, CHECKPOINT, word_timeline
from models import GRUBaseline

ROOT = Path(__file__).resolve().parent.parent
# Neighbours this many frames either side of the GRU's surest frame are mined. Only +-1 is
# used by default; +-2 is mined so the report can show how far the shape has moved by then.
MINED_NEIGHBOURS = 2


@dataclass(frozen=True)
class Candidate:
    position: int  # the letter's place in the phrase with spaces removed (the alignment target)
    letter: int  # index into LETTERS
    frame: int  # on the word model's frame timeline
    offset: int  # frames from the GRU's surest frame for this letter
    p: float  # GRU probability of the letter at the surest frame
    margin: float  # p minus the most likely other non-blank class at that frame
    first: bool  # first letter of a word (after a space, digit or symbol, or at the start)
    peak_seen: bool  # the tracker saw the hand at the surest frame itself


def letter_positions(phrase: str) -> list[tuple[int, str, bool]]:
    """(place in the alignment target, letter, starts a word) for each a-z character of the phrase."""
    out = []
    position = 0
    previous = " "
    for character in phrase.lower():
        if character == " ":
            previous = character
            continue
        if "a" <= character <= "z":
            out.append((position, character, not ("a" <= previous <= "z")))
        position += 1
        previous = character
    return out


def candidates(
    phrase: str,
    alignment: Alignment,
    log_probs: np.ndarray,
    seen: np.ndarray,
    character_map: dict[str, int],
    neighbours: int = 1,
) -> list[Candidate]:
    """Frames to mine for each still letter: its surest frame and up to `neighbours` either side.

    `seen` marks frames where the tracker really found the hand (not filled in). A neighbour is
    skipped when it falls inside another letter's aligned frames.
    """
    probs = np.exp(log_probs)
    owner = np.full(len(probs), -1)
    for position, (start, end) in enumerate(alignment.spans):
        owner[start:end] = position
    out = []
    for position, character, first in letter_positions(phrase):
        if character not in LETTERS:
            continue
        index = character_map[character]
        start, end = alignment.spans[position]
        peak = start + int(np.argmax(probs[start:end, index]))
        others = probs[peak].copy()
        others[[BLANK, index]] = 0
        p = float(probs[peak, index])
        for offset in range(-neighbours, neighbours + 1):
            t = peak + offset
            if not 0 <= t < len(probs) or not seen[t] or owner[t] not in (-1, position):
                continue
            out.append(
                Candidate(
                    position, LETTERS.index(character), t, offset, p, p - float(others.max()), first, bool(seen[peak])
                )
            )
    return out


def drifts(features: np.ndarray, found: Sequence[Candidate]) -> np.ndarray:
    """Each row's distance from its letter's surest-frame shape (NaN when that frame was not seen)."""
    peaks = {c.position: features[i] for i, c in enumerate(found) if c.offset == 0}
    out = np.full(len(found), np.nan, dtype=np.float32)
    for i, c in enumerate(found):
        if c.position in peaks:
            out[i] = np.linalg.norm(features[i] - peaks[c.position])
    return out


def mine_clip(
    points: np.ndarray, hand: str, phrase: str, model: GRUBaseline, character_map: dict[str, int]
) -> tuple[np.ndarray, list[Candidate]]:
    """(rows, 63) shape numbers and the candidates they belong to, for one competition clip."""
    clip = competition_clip(points, "left" if hand == "left" else "right")
    words = word_features(clip)
    if words is None:
        return np.zeros((0, SHAPE), np.float32), []
    with torch.no_grad():
        log_probs, _ = model(torch.from_numpy(words).unsqueeze(0), torch.tensor([len(words)]))
    log_probs_np = log_probs[0].numpy()
    alignment = force_align(log_probs_np, encode_label(phrase, character_map))
    if alignment is None:
        return np.zeros((0, SHAPE), np.float32), []
    seen = present_frames(trim(clip.points))
    timeline = word_timeline(clip)
    found = candidates(phrase, alignment, log_probs_np, seen, character_map, MINED_NEIGHBOURS)
    if not found:
        return np.zeros((0, SHAPE), np.float32), []
    frames = timeline[[c.frame for c in found]]
    shapes = letter_features(Clip(frames, None, COMPETITION_ASPECT, clip.hand))
    if len(shapes) != len(found):
        # A seen frame with point 9 on the wrist has no hand size; drop the clip's rows rather than misalign.
        return np.zeros((0, SHAPE), np.float32), []
    return shapes, found


def load_model() -> GRUBaseline:
    model = GRUBaseline(dropout=0.0)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu")["model"])
    return model.eval()


def mine_split(split: str, extract: Path = EXTRACT) -> Mined:
    character_map = load_character_map(CHARACTER_MAP)
    model = load_model()
    index = pd.read_parquet(extract / f"{split}_index.parquet")
    points = np.load(extract / f"{split}.npy", mmap_mode="r")
    shapes: list[np.ndarray] = []
    rows: list[tuple[str, int, Candidate]] = []
    drift: list[np.ndarray] = []
    for n, clip in enumerate(index.itertuples()):
        found_shapes, found = mine_clip(
            np.asarray(points[clip.start : clip.start + clip.length]), str(clip.hand), str(clip.phrase), model, character_map
        )
        shapes.append(found_shapes)
        drift.append(drifts(found_shapes, found))
        rows += [(str(clip.signer), int(clip.sequence_id), c) for c in found]
        if n % 500 == 0:
            print(f"{split}: {n} of {len(index)} clips, {len(rows)} frames", flush=True)
    return Mined(
        features=np.concatenate(shapes).astype(np.float32),
        letter=np.array([c.letter for _, _, c in rows], dtype=np.int64),
        signer=np.array([s for s, _, _ in rows], dtype=str),
        split=np.full(len(rows), split),
        sequence_id=np.array([q for _, q, _ in rows], dtype=np.int64),
        position=np.array([c.position for _, _, c in rows], dtype=np.int64),
        frame=np.array([c.frame for _, _, c in rows], dtype=np.int64),
        offset=np.array([c.offset for _, _, c in rows], dtype=np.int64),
        p=np.array([c.p for _, _, c in rows], dtype=np.float32),
        margin=np.array([c.margin for _, _, c in rows], dtype=np.float32),
        first=np.array([c.first for _, _, c in rows], dtype=bool),
        peak_seen=np.array([c.peak_seen for _, _, c in rows], dtype=bool),
        drift=np.concatenate(drift).astype(np.float32),
    )


def balanced(labels: np.ndarray, per_letter: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices with `per_letter` rows of each letter present (repeating rows when a letter has fewer)."""
    out = []
    for letter in np.unique(labels):
        rows = np.flatnonzero(labels == letter)
        out.append(rng.choice(rows, per_letter, replace=len(rows) < per_letter))
    return np.concatenate(out)


def fit(x: np.ndarray, y: np.ndarray, per_letter: int, seed: int, settings: Settings) -> LetterMLP:
    rows = balanced(y, per_letter, np.random.default_rng(seed))
    return train(x[rows], y[rows], replace(settings, seed=seed))


def read_exclusions(path: Path) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["file"], []).append((float(row["start_ms"]), float(row["end_ms"])))
    return out


def kept_times(times: np.ndarray, ranges: Sequence[tuple[float, float]]) -> np.ndarray:
    """True for frames outside every excluded [start_ms, end_ms] range (both ends excluded)."""
    keep = np.ones(len(times), dtype=bool)
    for start, end in ranges:
        keep &= ~((times >= start) & (times <= end))
    return keep


@dataclass
class OwnTake:
    name: str
    letter: int
    features: np.ndarray  # (frames, 63), in time order


def load_own_takes(folder: Path = RECORDINGS) -> list[OwnTake]:
    """The user's still letter takes (top folder only), with exclusions.csv applied and the first 1.5 s cut."""
    exclusions = read_exclusions(folder / "exclusions.csv")
    takes = []
    for path in sorted(folder.glob("p*_letter_*.json")):
        match = NAME.fullmatch(path.name)
        if match is None or match[2] not in LETTERS:
            continue
        clip = load_recording(path)
        assert clip.times is not None
        keep = kept_times(clip.times, exclusions.get(path.name, []))
        clip = Clip(clip.points[keep], clip.times[keep], clip.aspect, clip.hand)
        takes.append(OwnTake(path.name, LETTERS.index(match[2]), letter_features(settled(clip))))
    return takes


@dataclass
class Transfer:
    frames: int
    correct: int
    smoothed_correct: int
    letter_frames: Counter[int]
    letter_correct: Counter[int]
    confusions: Counter[tuple[int, int]]


def transfer(model: LetterMLP, takes: Sequence[OwnTake]) -> Transfer:
    result = Transfer(0, 0, 0, Counter(), Counter(), Counter())
    for take in takes:
        probs = probabilities(model, take.features)
        predicted = probs.argmax(axis=1)
        right = int((predicted == take.letter).sum())
        result.frames += len(predicted)
        result.correct += right
        result.smoothed_correct += int((smooth(probs).argmax(axis=1) == take.letter).sum())
        result.letter_frames[take.letter] += len(predicted)
        result.letter_correct[take.letter] += right
        result.confusions.update((take.letter, int(p)) for p in predicted if p != take.letter)
    return result


def letter_accuracy(results: Sequence[Transfer]) -> np.ndarray:
    """Mean over runs of each letter's per-frame accuracy, (runs, 24)."""
    return np.array(
        [[r.letter_correct[i] / r.letter_frames[i] if r.letter_frames[i] else np.nan for i in range(len(LETTERS))] for r in results]
    )


FOLDS = 5
SEEDS = (0, 1, 2)
# Every training set is resampled to this many rows per letter, so cut-offs are compared on
# label quality and variety rather than on how many rows of common letters they keep.
PER_LETTER = 1000
# Agreement models are trained on this loose set and then judge every held-out row.
AGREEMENT_TRAINING = Cutoff("p >= 0.5", 0.5)
FOCUS = ("o", "d", "e", "s", "m", "n", "r", "u", "v", "p", "q", "g", "x")
P_BINS = (0.0, 0.1, 0.5, 0.7, 0.9, 0.97, 1.01)
MARGIN_BINS = (-1.01, 0.0, 0.3, 0.5, 0.7, 0.9, 1.01)


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def spread(values: Sequence[float]) -> str:
    """Mean over seeds, with the lowest and highest in brackets."""
    return f"{100 * np.mean(values):.1f}% ({100 * min(values):.1f} to {100 * max(values):.1f})"


def agreement_rows(mined: Mined, settings: Settings) -> np.ndarray:
    """For every row, whether a shape-only model trained on other signers reads it as its mined letter."""
    folds = signer_folds(signer_keys(mined), FOLDS)
    loose = select(mined, AGREEMENT_TRAINING)
    agree = np.zeros(len(mined), dtype=bool)
    for fold in range(FOLDS):
        rows = loose & (folds != fold)
        model = fit(mined.features[rows], mined.letter[rows], PER_LETTER, 0, settings)
        test = folds == fold
        agree[test] = probabilities(model, mined.features[test]).argmax(axis=1) == mined.letter[test]
        print(f"agreement fold {fold}: {agree[test].mean():.3f}", flush=True)
    return agree


def binned(values: np.ndarray, bins: Sequence[float], agree: np.ndarray, mask: np.ndarray) -> list[tuple[str, int, str]]:
    out = []
    for low, high in zip(bins, bins[1:]):
        rows = mask & (values >= low) & (values < high)
        label = f"{max(low, -1):g} to {min(high, 1):g}"
        out.append((label, int(rows.sum()), pct(agree[rows].sum(), rows.sum())))
    return out


def overview_lines(mined: Mined, index_sizes: dict[str, int]) -> list[str]:
    lines = [
        "| Split | Clips | Letters aligned (still letters) | Frames mined (surest +-1) | Signers |",
        "|---|---|---|---|---|",
    ]
    near = np.abs(mined.offset) <= 1
    for split in SPLITS:
        rows = mined.split == split
        letters = len({(q, p) for q, p in zip(mined.sequence_id[rows], mined.position[rows])})
        lines.append(
            f"| {split} | {index_sizes[split]} | {letters} | {int((rows & near).sum())} | {len(np.unique(mined.signer[rows]))} |"
        )
    return lines


def drift_lines(mined: Mined, rng: np.random.Generator) -> list[str]:
    sure = mined.p >= 0.9
    lines = ["| Frames from the surest frame | Rows | Median distance from its shape |", "|---|---|---|"]
    for offset in (1, 2):
        rows = sure & (np.abs(mined.offset) == offset) & ~np.isnan(mined.drift)
        lines.append(f"| {offset} | {int(rows.sum())} | {np.median(mined.drift[rows]):.2f} |")
    peaks = np.flatnonzero(sure & (mined.offset == 0))
    a, b = rng.choice(peaks, 50_000), rng.choice(peaks, 50_000)
    distance = np.linalg.norm(mined.features[a] - mined.features[b], axis=1)
    keys = signer_keys(mined)
    same_letter = mined.letter[a] == mined.letter[b]
    same_signer = keys[a] == keys[b]
    lines += [
        "",
        "For scale, random pairs of surest frames (p >= 0.9): same letter and same signer "
        f"{np.median(distance[same_letter & same_signer & (a != b)]):.2f}, same letter and different signers "
        f"{np.median(distance[same_letter & ~same_signer]):.2f}, different letters {np.median(distance[~same_letter]):.2f}.",
    ]
    return lines


def agreement_lines(mined: Mined, agree: np.ndarray) -> list[str]:
    near = np.abs(mined.offset) <= 1
    by_split = {s: binned(mined.p, P_BINS, agree, near & (mined.split == s)) for s in SPLITS}
    lines = ["### By the GRU's probability for the letter (surest frame +-1)", ""]
    lines += ["| p | " + " | ".join(f"{s} rows | {s} agree" for s in SPLITS) + " |", "|---" * (1 + 2 * len(SPLITS)) + "|"]
    for i, (label, _, _) in enumerate(by_split[SPLITS[0]]):
        lines.append(f"| {label} | " + " | ".join(f"{by_split[s][i][1]} | {by_split[s][i][2]}" for s in SPLITS) + " |")
    lines += ["", "### By margin over the next most likely letter (surest frame +-1, p >= 0.5)", ""]
    lines += ["| Margin | Rows | Agree |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in binned(mined.margin, MARGIN_BINS, agree, near & (mined.p >= 0.5))]
    sure = mined.p >= 0.9
    groups = [
        ("Surest frame", sure & (mined.offset == 0)),
        ("1 frame away", sure & (np.abs(mined.offset) == 1)),
        ("2 frames away", sure & (np.abs(mined.offset) == 2)),
        ("First letter of a word (+-1)", sure & near & mined.first),
        ("Other letters (+-1)", sure & near & ~mined.first),
        ("Surest frame seen (+-1)", sure & near & mined.peak_seen),
        ("Surest frame filled in, neighbour seen", sure & near & ~mined.peak_seen),
    ]
    lines += ["", "### By frame and position (p >= 0.9)", "", "| Rows | Count | Agree |", "|---|---|---|"]
    lines += [f"| {name} | {int(rows.sum())} | {pct(agree[rows].sum(), rows.sum())} |" for name, rows in groups]
    return lines


def count_lines(mined: Mined, agree: np.ndarray) -> list[str]:
    shown = (CUTOFFS[0], CUTOFFS[1], CUTOFFS[3], CUTOFFS[4])
    masks = [select(mined, c) for c in shown]
    chosen = select(mined, CHOSEN)
    keys = signer_keys(mined)
    lines = [
        "| Letter | " + " | ".join(c.name for c in shown) + f" | Signers ({CHOSEN.name}) | Agree ({CHOSEN.name}) |",
        "|---" * (len(shown) + 3) + "|",
    ]
    for i, letter in enumerate(LETTERS):
        is_letter = mined.letter == i
        rows = chosen & is_letter
        lines.append(
            f"| {letter.upper()} | "
            + " | ".join(str(int((m & is_letter).sum())) for m in masks)
            + f" | {len(np.unique(keys[rows]))} | {pct(agree[rows].sum(), rows.sum())} |"
        )
    lines.append(
        "| all | "
        + " | ".join(str(int(m.sum())) for m in masks)
        + f" | {len(np.unique(keys[chosen]))} | {pct(agree[chosen].sum(), chosen.sum())} |"
    )
    return lines


def signer_lines(mined: Mined) -> list[str]:
    chosen = select(mined, CHOSEN)
    lines = ["| Split | Signers | Rows per signer: least | median | most | Signers with all 24 letters |", "|---|---|---|---|---|---|"]
    for split in SPLITS:
        rows = chosen & (mined.split == split)
        names, counts = np.unique(mined.signer[rows], return_counts=True)
        full = sum(len(np.unique(mined.letter[rows & (mined.signer == n)])) == len(LETTERS) for n in names)
        lines.append(f"| {split} | {len(names)} | {counts.min()} | {int(np.median(counts))} | {counts.max()} | {full} |")
    return lines


def without_depth(x: np.ndarray) -> np.ndarray:
    out = x.reshape(len(x), -1, 3).copy()
    out[..., 2] = 0
    return out.reshape(x.shape)


def run_transfers(x: np.ndarray, y: np.ndarray, takes: Sequence[OwnTake], settings: Settings) -> list[Transfer]:
    return [transfer(fit(x, y, PER_LETTER, seed, settings), takes) for seed in SEEDS]


def transfer_summary(name: str, rows: int, signers: int, results: Sequence[Transfer]) -> str:
    accuracy = letter_accuracy(results)
    focus = " | ".join(f"{100 * np.nanmean(accuracy[:, LETTERS.index(f)]):.0f}" for f in FOCUS)
    return (
        f"| {name} | {rows} | {signers} | {spread([r.correct / r.frames for r in results])} | "
        f"{spread([r.smoothed_correct / r.frames for r in results])} | {focus} |"
    )


def transfer_header() -> list[str]:
    return [
        "| Training set | Rows | Signers | Per frame | Smoothed | " + " | ".join(f.upper() for f in FOCUS) + " |",
        "|---" * (5 + len(FOCUS)) + "|",
    ]


def detail_lines(results: Sequence[Transfer]) -> list[str]:
    accuracy = np.nanmean(letter_accuracy(results), axis=0)
    confusions: Counter[tuple[int, int]] = Counter()
    frames: Counter[int] = Counter()
    for r in results:
        confusions.update(r.confusions)
        frames.update(r.letter_frames)
    lines = ["| Letter | Frames | Read right | Most common misread |", "|---|---|---|---|"]
    for i, letter in enumerate(LETTERS):
        misreads = [(b, n) for (a, b), n in confusions.items() if a == i]
        top = max(misreads, key=lambda m: m[1]) if misreads else None
        worst = f"{LETTERS[top[0]].upper()} ({pct(top[1], frames[i])})" if top else "-"
        lines.append(f"| {letter.upper()} | {frames[i] // len(results)} | {100 * accuracy[i]:.1f}% | {worst} |")
    return lines


def report(mined: Mined, takes: Sequence[OwnTake], index_sizes: dict[str, int], settings: Settings) -> str:
    rng = np.random.default_rng(0)
    agree = agreement_rows(mined, settings)
    keys = signer_keys(mined)
    own_frames = sum(len(t.features) for t in takes)
    lines = [
        f"# Letters mined from the competition clips ({date.today().isoformat()})",
        "",
        "Numbers only. The competition data, the mined arrays and my own recordings stay outside the repo "
        "(competition rule 7.B). Rerun with `uv run python scripts/mine_letters.py mine` and then `report`, which rewrites this file.",
        "",
        "## How the letters are mined",
        "",
        "The word model (the GRU of `results/word-gru-webcam.md`) reads each clip, and forced alignment (`scripts/align.py`) fits the "
        "known phrase onto its frames. For each still letter (not J or Z; digits and symbols are skipped) the frame where the GRU is "
        "surest of that letter is taken, with its neighbours. A frame is used only if the tracker really saw the hand there (not "
        "filled in between frames), and a neighbour only if it is not inside another letter's aligned frames. Each frame becomes the "
        "63 shape numbers of `docs/features-spec.md` section 5 (spec 1.5, 3D hand size).",
        "",
        "Each row keeps: p, the GRU's probability for the letter at the surest frame; the margin, p minus the most likely other "
        "non-blank class (digits and symbols count as rivals); whether the letter starts a word; and the frame's distance from the "
        "surest frame. The GRU was trained on the train_subset clips, so its confidence there is inflated; val clips are new to it.",
        "",
        *overview_lines(mined, index_sizes),
        "",
        "## Do neighbouring frames still hold the letter?",
        "",
        "Distance is the straight-line distance between two frames' 63 shape numbers.",
        "",
        *drift_lines(mined, rng),
        "",
        "## Label check with other signers (does a shape-only model agree?)",
        "",
        f"The rows are split into {FOLDS} groups by signer. For each group, a throwaway letter model (the `train_letters.py` MLP and "
        f"settings, turned up to 35 degrees, {PER_LETTER} rows per letter resampled) is trained on the other groups' rows with "
        f"{AGREEMENT_TRAINING.name} (surest frame +-1) and reads this group's rows. 'Agree' is the share it reads as the mined letter. "
        "It never sees the GRU's scores, so a band of rows where agreement drops is a band with more wrong labels (or shapes the "
        "model has not learned). It is not a direct measure of label accuracy.",
        "",
        *agreement_lines(mined, agree),
        "",
        "## Chosen cut-off",
        "",
        f"**{CHOSEN.name}, surest frame +-1.** Agreement rises steadily with p and drops below about 66% under p 0.9, so 0.9 "
        "is the line. Margin adds nothing once p >= 0.9 (it is then at least 0.8). Frames 1 away agree almost as well as the "
        "surest frame, frames 2 away do not. Rows whose surest frame had no real hand agree less, so they are left out. First "
        "letters of words agree better than the rest here, unlike in my own words, so they are kept. Agreement in the "
        "same p band is the same for train_subset and val, so the GRU having seen train_subset does not make its labels worse "
        "at a given p. Every row is saved with its scores, so a later step can choose differently.",
        "",
        "## Rows kept per letter",
        "",
        "Unique frames (surest +-1 unless the cut-off says otherwise). Signers and agreement are for the chosen cut-off.",
        "",
        *count_lines(mined, agree),
        "",
        f"### Per signer ({CHOSEN.name})",
        "",
        *signer_lines(mined),
        "",
        "## Transfer to my own letter takes",
        "",
        f"A throwaway model is trained on mined rows only and reads p1's {len(takes)} still letter takes ({own_frames} frames: "
        "`~/Datasets/own-recordings/` top folder, rows of `exclusions.csv` removed, first 1.5 s of each take cut, as in "
        f"`train_letters.py`). Same model and settings as above, {PER_LETTER} rows per letter, {len(SEEDS)} seeds: the mean, "
        "with the lowest and highest seed in brackets. Letter columns are per-frame accuracy in percent. 'Smoothed' is the mean "
        "of the last 10 frames' probabilities, as in the live letter mode. None of p1's frames are used in training.",
        "",
        *transfer_header(),
    ]
    chosen_results: list[Transfer] = []
    for cutoff in CUTOFFS:
        rows = select(mined, cutoff)
        results = run_transfers(mined.features[rows], mined.letter[rows], takes, settings)
        if cutoff == CHOSEN:
            chosen_results = results
        lines.append(transfer_summary(cutoff.name, int(rows.sum()), len(np.unique(keys[rows])), results))
        print(lines[-1], flush=True)
    for split in SPLITS:
        rows = select(mined, CHOSEN) & (mined.split == split)
        results = run_transfers(mined.features[rows], mined.letter[rows], takes, settings)
        lines.append(transfer_summary(f"{CHOSEN.name}, {split} only", int(rows.sum()), len(np.unique(keys[rows])), results))
        print(lines[-1], flush=True)
    rows = select(mined, CHOSEN)
    flat = [replace(t, features=without_depth(t.features)) for t in takes]
    results = run_transfers(without_depth(mined.features[rows]), mined.letter[rows], flat, settings)
    lines.append(transfer_summary(f"{CHOSEN.name}, depth (z) set to 0", int(rows.sum()), len(np.unique(keys[rows])), results))
    lines += [
        "",
        "The last row checks whether the two trackers' depth values differ enough to matter: the competition hands come from "
        "MediaPipe Holistic, mine from the capture page's hand tracker. z is set to 0 in both training and test frames "
        "(after section 5 sizing).",
    ]
    lines += ["", f"### Per letter ({CHOSEN.name}, all {len(SEEDS)} seeds together)", "", *detail_lines(chosen_results), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["mine", "report"])
    parser.add_argument("--extract", type=Path, default=EXTRACT)
    parser.add_argument("--out", type=Path, default=MINED)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "mined-letters.md")
    args = parser.parse_args(argv)
    if args.step == "mine":
        args.out.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            mine_split(split, args.extract).save(args.out / f"{split}.npz")
        return
    mined = Mined.concat([Mined.load(args.out / f"{split}.npz") for split in SPLITS])
    sizes = {split: len(pd.read_parquet(args.extract / f"{split}_index.parquet")) for split in SPLITS}
    text = report(mined, load_own_takes(args.recordings), sizes, Settings())
    args.results.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
