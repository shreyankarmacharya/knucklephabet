"""The letter model and how it is trained, scored and shipped. Shared by every letter experiment; it runs nothing itself."""

import csv
import hashlib
import re
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from features import SHAPE, Clip, letter_features, load_recording
from onnx_files import clean_file

LETTERS = "abcdefghiklmnopqrstuvwxy"

# Still takes start while the hand is still moving into shape: F needs about 1 s, C and Q
# about 1.5 to 2 s, the rest are steady from the start (see results/letters.md).
SETTLE_MS = 1500

# Varied takes (deliberate turning and slop, in shape from the first frame) by person: takes
# named at or after this time. Everyone else's takes are treated as still takes.
# p2, p3 and the friends (p4 to p14, asked by their page to move the hand) recorded only varied takes.
VARIED_FROM = {
    "p1": "20261209-160000",
    "p2": "00000000-000000",
    "p3": "20261209-000000",
    **{f"p{n}": "00000000-000000" for n in range(4, 15)},
}

BLOCKS = 5

# Frames this close to a test block are left out of training, since neighbours are near copies.
GAP_FRAMES = 12

SMOOTH_FRAMES = 10

NAME = re.compile(r"(p\d{1,3})_letter_([a-z])_(\d{8}-\d{6})\.json")

# Training turns each frame by up to these many degrees, in the image plane and toward or away
# from the camera; chosen by the held-out rounds in results/letters.md.
MAX_DEGREES = 35.0

DEPTH_DEGREES = 30.0

COMPARE_SEEDS = (0, 1, 2)

ROOT = Path(__file__).resolve().parents[2]

RECORDINGS = Path("~/Datasets/own-recordings").expanduser()

EXCLUSIONS = RECORDINGS / "exclusions.csv"


@dataclass
class Take:
    person: str
    letter: int
    features: np.ndarray  # (frames, 63) float32, in time order
    # 0 for still takes; varied takes are numbered 1, 2, ... in time order per person and letter.
    round: int = 0
    # The file name's timestamp (YYYYMMDD-HHMMSS); empty for takes not read from a file.
    stamp: str = ""


@dataclass
class Settings:
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.1
    seed: int = 0
    # Training only: each frame turned by a fresh angle up to this many degrees, plus noise.
    max_degrees: float = MAX_DEGREES
    # Training only: each frame also turned toward or away from the camera, up to this many
    # degrees about the camera's vertical (y) axis and, separately, its horizontal (x) axis.
    depth_degrees: float = DEPTH_DEGREES
    jitter: float = 0.0


class LetterMLP(nn.Module):
    """63 -> 128 -> 64 -> 24, returning logits."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(SHAPE, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, len(LETTERS)),
        )

    def forward(self, shape: torch.Tensor) -> torch.Tensor:
        return self.layers(shape)


def settled(clip: Clip, settle_ms: float = SETTLE_MS) -> Clip:
    """The clip without its first `settle_ms` milliseconds."""
    if clip.times is None:
        raise ValueError("letter takes must have frame times")
    keep = clip.times >= settle_ms
    return Clip(clip.points[keep], clip.times[keep], clip.aspect, clip.hand)


Spans = dict[str, list[tuple[float, float]]]


def load_exclusions(path: Path) -> Spans:
    """Frame time spans (ms from the take's start, both ends included) to drop, by file name."""
    spans: Spans = {}
    if not path.exists():
        return spans
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            spans.setdefault(row["file"], []).append((float(row["start_ms"]), float(row["end_ms"])))
    return spans


def without_spans(clip: Clip, spans: Sequence[tuple[float, float]]) -> Clip:
    if clip.times is None:
        raise ValueError("letter takes must have frame times")
    keep = np.ones(len(clip.times), dtype=bool)
    for start, end in spans:
        keep &= ~((clip.times >= start) & (clip.times <= end))
    return Clip(clip.points[keep], clip.times[keep], clip.aspect, clip.hand)


def is_varied(person: str, stamp: str) -> bool:
    return person in VARIED_FROM and stamp >= VARIED_FROM[person]


def load_takes(folder: Path, exclusions: Spans | None = None) -> list[Take]:
    exclusions = exclusions or {}
    takes = []
    seen: Counter[tuple[str, str]] = Counter()
    for path in sorted(folder.glob("p*_letter_*.json")):
        match = NAME.fullmatch(path.name)
        if match is None or match[2] not in LETTERS:
            print(f"skipped {path.name}: not a letter take (J and Z move)")
            continue
        person, letter, stamp = match[1], match[2], match[3]
        clip = without_spans(load_recording(path), exclusions.get(path.name, []))
        number = 0
        if is_varied(person, stamp):
            # Names sort by time within a person and letter, so this counts in time order.
            seen[person, letter] += 1
            number = seen[person, letter]
        else:
            clip = settled(clip)
        takes.append(Take(person, LETTERS.index(letter), letter_features(clip), number, stamp))
    return takes


def time_blocks(frames: int, blocks: int, test: int, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Train and test indices: block `test` of `blocks` equal runs, with `gap` frames dropped each side."""
    edges = np.linspace(0, frames, blocks + 1).round().astype(int)
    start, end = edges[test], edges[test + 1]
    index = np.arange(frames)
    train = index[(index < start - gap) | (index >= end + gap)]
    return train, index[start:end]


def rotate_frames(x: np.ndarray, degrees: np.ndarray | float) -> np.ndarray:
    """Turn each frame's points about the wrist in the image (x-y) plane; z is unchanged.

    Section 5 frames are centred on the wrist, so the wrist is the origin. A positive angle
    turns the hand's up direction toward +x. The 3D hand size does not change, so turning the
    finished numbers is the same as turning the landmarks before scaling.
    """
    angle = np.deg2rad(np.broadcast_to(np.asarray(degrees, dtype=np.float32), len(x)))[:, None]
    cos, sin = np.cos(angle), np.sin(angle)
    points = x.reshape(len(x), -1, 3)
    out = points.copy()
    out[..., 0] = cos * points[..., 0] - sin * points[..., 1]
    out[..., 1] = sin * points[..., 0] + cos * points[..., 1]
    return out.reshape(x.shape)


def turn_in_depth(x: np.ndarray, about_y: np.ndarray | float, about_x: np.ndarray | float) -> np.ndarray:
    """Turn each frame's points about the wrist toward or away from the camera.

    First by `about_y` degrees about the image's vertical axis (a positive angle moves +x
    toward -z, the camera), then by `about_x` degrees about its horizontal axis (a positive
    angle moves +y, down the image, toward the camera). Lengths, and so the 3D hand size,
    are unchanged, so turning the finished numbers is the same as turning the landmarks.
    """
    def radians(degrees: np.ndarray | float) -> np.ndarray:
        return np.deg2rad(np.broadcast_to(np.asarray(degrees, dtype=np.float32), len(x)))[:, None]

    points = x.reshape(len(x), -1, 3).copy()
    a, b = radians(about_y), radians(about_x)
    px, pz = points[..., 0].copy(), points[..., 2].copy()
    points[..., 0] = np.cos(a) * px + np.sin(a) * pz
    points[..., 2] = -np.sin(a) * px + np.cos(a) * pz
    py, pz = points[..., 1].copy(), points[..., 2].copy()
    points[..., 1] = np.cos(b) * py + np.sin(b) * pz
    points[..., 2] = -np.sin(b) * py + np.cos(b) * pz
    return points.reshape(x.shape)


def augment(x: np.ndarray, settings: Settings, rng: np.random.Generator) -> np.ndarray:
    if settings.depth_degrees:
        cap = settings.depth_degrees
        x = turn_in_depth(x, rng.uniform(-cap, cap, len(x)), rng.uniform(-cap, cap, len(x)))
    turned = rotate_frames(x, rng.uniform(-settings.max_degrees, settings.max_degrees, len(x)))
    return (turned + rng.normal(0, settings.jitter, x.shape)).astype(np.float32)


def stack(parts: Sequence[np.ndarray], letters: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate([np.full(len(p), letter) for p, letter in zip(parts, letters)])
    return np.concatenate(parts).astype(np.float32), labels.astype(np.int64)


def train(x: np.ndarray, y: np.ndarray, settings: Settings) -> LetterMLP:
    torch.manual_seed(settings.seed)
    # The model is tiny, so the CPU is faster than moving batches to MPS.
    model = LetterMLP(settings.dropout)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()
    labels = torch.from_numpy(y)
    generator = torch.Generator().manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    model.train()
    for _ in range(settings.epochs):
        for batch in torch.randperm(len(x), generator=generator).split(settings.batch_size):
            inputs = augment(x[batch.numpy()], settings, rng)
            optimiser.zero_grad()
            loss_fn(model(torch.from_numpy(inputs)), labels[batch]).backward()
            optimiser.step()
    return model.eval()


@dataclass(frozen=True)
class Mix:
    name: str
    # Share of each letter's training rows that are p1's frames; None trains on p1 only.
    p1_share: float | None
    # Letters with fewer mined rows than their quota (Q, X) are repeated up to it.
    upsample: bool = False
    augment_mined: bool = True
    augment_p1: bool = True


def mined_quota(p1_counts: np.ndarray, share: float) -> np.ndarray:
    """Mined rows per letter per epoch so that p1's frames are `share` of each letter's rows."""
    return np.round(p1_counts * (1 - share) / share).astype(np.int64)


def epoch_sample(labels: np.ndarray, quota: np.ndarray, upsample: bool, rng: np.random.Generator) -> np.ndarray:
    """Fresh mined row indices for one epoch: `quota` rows of each letter, without repeats while
    a letter has enough. A letter with fewer rows gives all of them, repeated up to the quota if
    `upsample`."""
    out = []
    for letter, wanted in enumerate(quota):
        rows = np.flatnonzero(labels == letter)
        if wanted == 0 or len(rows) == 0:
            continue
        if len(rows) >= wanted:
            out.append(rng.choice(rows, wanted, replace=False))
        elif upsample:
            out.append(np.concatenate([rows, rng.choice(rows, wanted - len(rows), replace=True)]))
        else:
            out.append(rows)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def train_mixed(
    own_x: np.ndarray,
    own_y: np.ndarray,
    mined_x: np.ndarray,
    mined_y: np.ndarray,
    mix: Mix,
    settings: Settings,
    extra: tuple[np.ndarray, np.ndarray] | None = None,
) -> LetterMLP:
    """Like `train`, but every epoch adds a fresh per-letter sample of mined rows.

    `extra` rows (such as ASL-HG photos) train every epoch like own frames, but do not count toward
    the mined quota, so the mined sample stays the size own frames alone set.
    """
    if mix.p1_share is None:
        return train(own_x, own_y, settings if mix.augment_p1 else replace(settings, max_degrees=0, depth_degrees=0))
    quota = mined_quota(np.bincount(own_y, minlength=len(LETTERS)), mix.p1_share)
    if extra is not None:
        own_x, own_y = np.concatenate([own_x, extra[0]]), np.concatenate([own_y, extra[1]])
    torch.manual_seed(settings.seed)
    model = LetterMLP(settings.dropout)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    x = np.concatenate([own_x, mined_x]).astype(np.float32)
    y = torch.from_numpy(np.concatenate([own_y, mined_y]).astype(np.int64))
    turn = np.concatenate([np.full(len(own_x), mix.augment_p1), np.full(len(mined_x), mix.augment_mined)])
    rng = np.random.default_rng(settings.seed)
    model.train()
    for _ in range(settings.epochs):
        rows = np.concatenate([np.arange(len(own_x)), len(own_x) + epoch_sample(mined_y, quota, mix.upsample, rng)])
        rows = rows[rng.permutation(len(rows))]
        for start in range(0, len(rows), settings.batch_size):
            batch = rows[start : start + settings.batch_size]
            inputs = np.where(turn[batch, None], augment(x[batch], settings, rng), x[batch]).astype(np.float32)
            optimiser.zero_grad()
            loss_fn(model(torch.from_numpy(inputs)), y[batch]).backward()
            optimiser.step()
    return model.eval()


Predict = Callable[[np.ndarray], np.ndarray]

# Given the mined rows it may train on (features, letters), returns a function from frames to
# probabilities. Anything that reads the 63 shape numbers can be judged this way.
Fit = Callable[[np.ndarray, np.ndarray], Predict]


def stranger_proxy(fit: Fit, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Predicted letter for every mined row, each read by a model that never saw its signer's group."""
    predicted = np.full(len(y), -1, dtype=np.int64)
    for group in np.unique(groups):
        held = groups == group
        predict = fit(x[~held], y[~held])
        predicted[held] = predict(x[held]).argmax(axis=1)
    return predicted


def per_letter(y: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Share of each letter's rows read right (NaN for letters with no rows)."""
    right = np.bincount(y[predicted == y], minlength=len(LETTERS))
    total = np.bincount(y, minlength=len(LETTERS))
    return np.where(total > 0, right / np.maximum(total, 1), np.nan)


# Chosen in results/letters-combined.md: the mix with the most mined rows that keeps p1's held-out
# rounds (more mined rows cost p1's palm-forward C over 10 points; mined C is side-on).
SHIPPED_MIX = Mix("p1 half of each letter", 0.5)


def probabilities(model: LetterMLP, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()


def smooth(probs: np.ndarray, frames: int = SMOOTH_FRAMES) -> np.ndarray:
    """Mean of each frame's probabilities and up to `frames - 1` before it, as the site does."""
    total = np.cumsum(probs, axis=0)
    out = total.copy()
    out[frames:] -= total[:-frames]
    counts = np.minimum(np.arange(1, len(probs) + 1), frames)
    return out / counts[:, None]


@dataclass
class Scores:
    frames: int
    correct: int
    smoothed_correct: int
    confusions: Counter[tuple[int, int]]
    letter_frames: Counter[int]


def score(model: LetterMLP, takes: Sequence[Take]) -> Scores:
    """Per-frame accuracy, and accuracy after smoothing within each take."""
    result = Scores(0, 0, 0, Counter(), Counter())
    for take in takes:
        probs = probabilities(model, take.features)
        predicted = probs.argmax(axis=1)
        result.frames += len(predicted)
        result.letter_frames[take.letter] += len(predicted)
        result.correct += int((predicted == take.letter).sum())
        result.smoothed_correct += int((smooth(probs).argmax(axis=1) == take.letter).sum())
        result.confusions.update((take.letter, int(p)) for p in predicted if p != take.letter)
    return result


def merge(scores: Sequence[Scores]) -> Scores:
    confusions: Counter[tuple[int, int]] = Counter()
    letter_frames: Counter[int] = Counter()
    for s in scores:
        confusions.update(s.confusions)
        letter_frames.update(s.letter_frames)
    return Scores(
        sum(s.frames for s in scores),
        sum(s.correct for s in scores),
        sum(s.smoothed_correct for s in scores),
        confusions,
        letter_frames,
    )


@dataclass
class OtherSigners:
    """Letters mined from competition signers (scripts/mine_letters.py), at its chosen cut-off."""

    features: np.ndarray  # (rows, 63)
    letters: np.ndarray
    groups: np.ndarray  # signer group per row; every signer's rows are in one group


STRANGER_GROUPS = 5


def load_other_signers() -> OtherSigners | None:
    # Imported here because mine_letters imports this module.
    from lab.mined import CHOSEN, MINED, SPLITS, Mined, select, signer_folds, signer_keys

    if not all((MINED / f"{split}.npz").exists() for split in SPLITS):
        return None
    mined = Mined.concat([Mined.load(MINED / f"{split}.npz") for split in SPLITS])
    mined = mined.take(np.flatnonzero(select(mined, CHOSEN)))
    return OtherSigners(mined.features, mined.letter, signer_folds(signer_keys(mined), STRANGER_GROUPS))


def fit_model(
    x: np.ndarray,
    y: np.ndarray,
    settings: Settings,
    others: OtherSigners | None,
    extra: tuple[np.ndarray, np.ndarray] | None = None,
) -> LetterMLP:
    """p1-only training, or with the other signers' letters mixed in as SHIPPED_MIX (plus `extra` rows)."""
    if others is None:
        return train(x, y, settings)
    return train_mixed(x, y, others.features, others.letters, SHIPPED_MIX, settings, extra)


def leave_one_round_out(
    takes: Sequence[Take], settings: Settings, others: OtherSigners | None = None, person: str = "p1"
) -> dict[int, Scores]:
    """Hold out one of `person`'s rounds at a time and train on everything else: their other rounds,
    every other person's takes, and `others` if given. Rounds with no takes are skipped."""
    results = {}
    own = [t for t in takes if t.person == person]
    for held in sorted({t.round for t in own}):
        rest = [t for t in takes if not (t.person == person and t.round == held)]
        if not rest:
            continue
        model = fit_model(*stack([t.features for t in rest], [t.letter for t in rest]), settings, others)
        results[held] = score(model, [t for t in own if t.round == held])
    return results


def leave_one_person_out(
    takes: Sequence[Take], settings: Settings, others: OtherSigners | None = None
) -> dict[str, Scores]:
    """Train on everyone else (plus `others`), test on this person's letters that training has.

    A letter missing from the other people's takes is not tested: SHIPPED_MIX gives mined rows only
    to letters with own frames, so the model never learns it and every frame would count as wrong.
    """
    results = {}
    for person in sorted({t.person for t in takes}):
        rest = [t for t in takes if t.person != person]
        trained = {t.letter for t in rest}
        model = fit_model(*stack([t.features for t in rest], [t.letter for t in rest]), settings, others)
        results[person] = score(model, [t for t in takes if t.person == person and t.letter in trained])
    return results


BlockRuns = list[tuple[LetterMLP, list[Take]]]


def block_runs(takes: Sequence[Take], settings: Settings) -> BlockRuns:
    """For each block: a model trained on the other blocks of every take, and this block of every take."""
    runs = []
    for block in range(BLOCKS):
        splits = [time_blocks(len(t.features), BLOCKS, block, GAP_FRAMES) for t in takes]
        x, y = stack([t.features[tr] for t, (tr, _) in zip(takes, splits)], [t.letter for t in takes])
        tests = [Take(t.person, t.letter, t.features[te]) for t, (_, te) in zip(takes, splits)]
        runs.append((train(x, y, settings), tests))
    return runs


def time_block_check(takes: Sequence[Take], settings: Settings) -> list[Scores]:
    return [score(model, tests) for model, tests in block_runs(takes, settings)]


def export_onnx(model: LetterMLP, path: Path) -> None:
    """Writes `shape` (n, 63) float32 in, `probabilities` (n, 24) out, softmax included."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = nn.Sequential(model, nn.Softmax(dim=1)).eval()
    program = torch.onnx.export(
        wrapped,
        (torch.zeros(2, SHAPE),),
        input_names=["shape"],
        output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("n")},),
    )
    assert program is not None
    # One self-contained file, so the site fetches a single URL.
    program.save(str(path), external_data=False)
    clean_file(path)


# The shipped model lives in two places: models/ for the training scripts, and the site's public folder, which serves it.
SHIPPED_ONNX = (ROOT / "models" / "letters.onnx", ROOT / "public-site" / "public" / "models" / "letters.onnx")


def ship_onnx(model: LetterMLP) -> str:
    """Exports the model to every place the shipped letters.onnx lives, and returns its sha1."""
    first, *copies = SHIPPED_ONNX
    export_onnx(model, first)
    for path in copies:
        shutil.copyfile(first, path)
    return hashlib.sha1(first.read_bytes()).hexdigest()


def frame_letter_accuracy(scores: Scores) -> dict[int, float]:
    wrong: Counter[int] = Counter()
    for (true, _), count in scores.confusions.items():
        wrong[true] += count
    return {letter: 1 - wrong[letter] / frames for letter, frames in scores.letter_frames.items()}
