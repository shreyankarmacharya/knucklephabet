"""Where the shipped letter model fails: an analysis, nothing here trains a model to ship.

Every frame is read by a model trained with the shipped recipe (`asl_hg.ship`: p1 and p3 takes, mined
letters as 'p1 half of each letter', ASL-HG's 20 letters) on everything except the frame's own group, as
the ASL-HG comparison's 5 folds hold out: fold f holds out mined signer group f, ASL-HG people 2f+1 and
2f+2, and p1 round f (f < 3) or all of p3 (f = 3). So strangers, ASL-HG people, p1 and p3 are all read
as people the model never saw.

Per frame it records the probabilities and three things about the hand: how it faces the camera (roll,
tilt and palm turn, as `hand_layers.facing` in the synthetic-hands research, not merged), its size in the
frame (2D wrist-to-middle-knuckle distance over the frame height), and tracker jitter (second difference
of the wrist-centred points over 3 consecutive frames; video only, so not for ASL-HG photos).

    uv run python scripts/failure_analysis.py run      # trains 5 folds per seed, saves outside the repo
    uv run python scripts/failure_analysis.py report   # writes results/failure-analysis.md

Never read: p2's files, p3's takes of B, C, F, G, H, I, K, L, P, Q, Y (both reserved for
docs/preregistration-p2.md), and own-recordings/mistakes/. Own takes are found by file name before any
file is opened. Competition rule 7.B: landmarks, probabilities and frames stay outside the repo; only
numbers go in results/.
"""

import argparse
import pickle
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features import COMPETITION_ASPECT, MIN_SCALE, POINTS, Clip, choose_hand, letter_features, load_recording, present_frames
from lab.asl_hg_photos import LANDMARKS, TURNED, fold_of_people, hands_of, photo_features, signing_hands
from lab.mined import CHOSEN, EXTRACT, MINED, SPLITS, Mined, select, signer_folds, signer_keys
from lab.training import (
    EXCLUSIONS,
    LETTERS,
    NAME,
    RECORDINGS,
    ROOT,
    STRANGER_GROUPS,
    OtherSigners,
    Settings,
    Take,
    fit_model,
    is_varied,
    load_exclusions,
    probabilities,
    settled,
    stack,
    without_spans,
)

OUT = MINED / "failure-analysis"
RESULTS = ROOT / "results" / "failure-analysis.md"
FOLDS = 5
# Letters p3 has not recorded yet: the preregistered p3 test. Never opened here.
P3_RESERVED = "bcfghiklpqy"
OWN_PEOPLE = ("p1", "p3")
SOURCES = ("strangers", "asl-hg", "p1", "p3")


# ---------- small pure helpers (tested) ----------


def hand_axes(points: np.ndarray) -> np.ndarray:
    """(n, 21, 3) wrist-centred points -> (n, 3, 3) rotations with columns across, along, normal."""
    along = points[:, 9] / np.linalg.norm(points[:, 9], axis=1, keepdims=True)
    normal = np.cross(points[:, 5], points[:, 17])
    normal -= (normal * along).sum(axis=1, keepdims=True) * along
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    across = np.cross(along, normal)
    return np.stack([across, along, normal], axis=2)


def facing(rotation: np.ndarray) -> np.ndarray:
    """(n, 3) degrees: in-image roll of the palm's long axis (0 = fingers up), its tilt toward the
    camera, and how far the palm normal is turned from the camera's axis (0 = palm square on)."""
    along, normal = rotation[:, :, 1], rotation[:, :, 2]
    roll = np.degrees(np.arctan2(along[:, 0], -along[:, 1]))
    tilt = np.degrees(np.arcsin(np.clip(-along[:, 2], -1, 1)))
    turn = np.degrees(np.arccos(np.clip(np.abs(normal[:, 2]), 0, 1)))
    return np.stack([roll, tilt, turn], axis=1)


def wrap_degrees(angle: np.ndarray) -> np.ndarray:
    """Angles folded into [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The rotation nearest the elementwise mean (projection by SVD)."""
    u, _, vt = np.linalg.svd(rotations.mean(axis=0))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees of turn between each rotation in a (n, 3, 3) and the single rotation b (3, 3)."""
    trace = np.einsum("ij,nij->n", b, a)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


@dataclass
class Centres:
    """Each letter's typical orientation over a reference set (the strangers)."""

    rotation: np.ndarray  # (letters, 3, 3)
    roll: np.ndarray  # circular mean, degrees
    tilt: np.ndarray  # median
    turn: np.ndarray  # median


def letter_centres(rotation: np.ndarray, face: np.ndarray, letters: np.ndarray) -> Centres:
    n = len(LETTERS)
    out = Centres(np.tile(np.eye(3), (n, 1, 1)), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan))
    for i in range(n):
        rows = letters == i
        if not rows.any():
            continue
        out.rotation[i] = mean_rotation(rotation[rows])
        r = np.radians(face[rows, 0])
        out.roll[i] = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))
        out.tilt[i] = np.median(face[rows, 1])
        out.turn[i] = np.median(face[rows, 2])
    return out


def deviations(rotation: np.ndarray, face: np.ndarray, letters: np.ndarray, centres: Centres) -> np.ndarray:
    """(n, 4) degrees from the letter's centre: total turn, roll, tilt, palm turn (signed)."""
    total = np.array([rotation_angle(rotation[i : i + 1], centres.rotation[k])[0] for i, k in enumerate(letters)])
    return np.stack(
        [
            total,
            wrap_degrees(face[:, 0] - centres.roll[letters]),
            face[:, 1] - centres.tilt[letters],
            face[:, 2] - centres.turn[letters],
        ],
        axis=1,
    )


def second_difference(features: np.ndarray, instance: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Per frame: mean over the 21 points of the 2D size of x[t-1] - 2 x[t] + x[t+1], in units of the
    hand (section 5 scale). NaN where the frame and both neighbours are not consecutive steps of one
    recording. Real movement adds to it too, so it is an upper bound on tracker jitter."""
    out = np.full(len(features), np.nan)
    order = np.lexsort((step, instance))
    p = features[order].reshape(len(order), POINTS, 3)[..., :2]
    inst, st = instance[order], step[order]
    if len(order) < 3:
        return out
    ok = (inst[:-2] == inst[1:-1]) & (inst[1:-1] == inst[2:]) & (st[1:-1] - st[:-2] == 1) & (st[2:] - st[1:-1] == 1)
    second = np.linalg.norm(p[:-2] - 2 * p[1:-1] + p[2:], axis=2).mean(axis=1)
    middle = order[1:-1]
    out[middle[ok]] = second[ok]
    return out


def instance_value(values: np.ndarray, instance: np.ndarray) -> np.ndarray:
    """Each row gets the mean of its instance's non-NaN values (NaN if none)."""
    out = np.full(len(values), np.nan)
    keys, inverse = np.unique(instance, return_inverse=True)
    good = ~np.isnan(values)
    total = np.bincount(inverse[good], values[good], minlength=len(keys))
    count = np.bincount(inverse[good], minlength=len(keys))
    has = count[inverse] > 0
    out[has] = (total / np.maximum(count, 1))[inverse][has]
    return out


@dataclass
class Confusion:
    signed: int
    read: int
    frames: int
    share: float  # of the signed letter's frames


def top_confusions(y: np.ndarray, predicted: np.ndarray, top: int) -> list[Confusion]:
    """The most common (signed, read-as) pairs among wrong frames; ties broken by letter order."""
    wrong = predicted != y
    counts = Counter(zip(y[wrong].tolist(), predicted[wrong].tolist()))
    totals = np.bincount(y, minlength=len(LETTERS))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return [Confusion(s, r, n, n / totals[s]) for (s, r), n in ranked]


@dataclass
class Bin:
    label: str
    count: int
    accuracy: float  # NaN when empty
    expected: float  # accuracy predicted from the bin's letter mix alone


def bin_labels(edges: Sequence[float]) -> list[str]:
    def fmt(v: float) -> str:
        return f"{v:g}"

    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(hi):
            labels.append(f">= {fmt(lo)}")
        elif np.isinf(lo):
            labels.append(f"< {fmt(hi)}")
        else:
            labels.append(f"{fmt(lo)} to {fmt(hi)}")
    return labels


def binned(values: np.ndarray, edges: Sequence[float], correct: np.ndarray, letters: np.ndarray) -> list[Bin]:
    """Accuracy per bin [lo, hi) with counts. 'Expected' is the mean, over the bin's rows, of each row's
    letter accuracy over all rows with a value: a bin is only worse than its letters if accuracy < expected.
    Rows with NaN values are left out."""
    good = ~np.isnan(values)
    v, c, k = values[good], correct[good], letters[good]
    hits = np.bincount(k[c], minlength=len(LETTERS))
    totals = np.bincount(k, minlength=len(LETTERS))
    letter_acc = hits / np.maximum(totals, 1)
    out = []
    for label, lo, hi in zip(bin_labels(edges), edges[:-1], edges[1:]):
        rows = (v >= lo) & (v < hi)
        n = int(rows.sum())
        acc = float(c[rows].mean()) if n else float("nan")
        expected = float(letter_acc[k[rows]].mean()) if n else float("nan")
        out.append(Bin(label, n, acc, expected))
    return out


@dataclass
class Sureness:
    errors: int
    mean_top: float  # mean top probability on the wrong frames
    share_sure: float  # share of wrong frames with top probability >= SURE
    mean_true: float  # mean probability given to the signed letter on them
    true_second: float  # share of wrong frames where the signed letter is the runner-up


SURE = 0.9


def sureness(y: np.ndarray, probs: np.ndarray, rows: np.ndarray) -> Sureness:
    """How sure the model is on the frames in `rows` (meant to be wrong frames)."""
    if not rows.any():
        nan = float("nan")
        return Sureness(0, nan, nan, nan, nan)
    p, t = probs[rows], y[rows]
    top = p.max(axis=1)
    second = np.argsort(-p, axis=1)[:, 1]
    return Sureness(
        int(rows.sum()),
        float(top.mean()),
        float((top >= SURE).mean()),
        float(p[np.arange(len(t)), t].mean()),
        float((second == t).mean()),
    )


def person_letter_accuracy(
    y: np.ndarray, correct: np.ndarray, person: np.ndarray, min_rows: int
) -> dict[int, np.ndarray]:
    """For each letter, the accuracy of every person with at least `min_rows` rows of it."""
    out: dict[int, np.ndarray] = {}
    for letter in range(len(LETTERS)):
        accs = []
        for p in np.unique(person[y == letter]):
            rows = (y == letter) & (person == p)
            if rows.sum() >= min_rows:
                accs.append(correct[rows].mean())
        out[letter] = np.array(accs, dtype=np.float64)
    return out


# ---------- data ----------


@dataclass
class Frames:
    """One evaluation set, row for row: features, who, and the measured things about each frame."""

    features: np.ndarray  # (n, 63) section 5
    letter: np.ndarray
    person: np.ndarray  # str
    fold: np.ndarray  # which fold holds this row out
    size: np.ndarray  # 2D wrist-to-middle-knuckle distance / frame height, NaN unknown
    jitter: np.ndarray  # second_difference, NaN where undefined

    def take(self, rows: np.ndarray) -> "Frames":
        return Frames(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    @staticmethod
    def concat(parts: Sequence["Frames"]) -> "Frames":
        return Frames(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Frames)})


def frame_size(points: np.ndarray, aspect: float) -> np.ndarray:
    offset = (points[:, 9, :2] - points[:, 0, :2]) * np.array([aspect, 1], dtype=np.float32)
    return np.linalg.norm(offset, axis=1)


def own_paths(person: str, folder: Path = RECORDINGS) -> list[Path]:
    """The person's letter takes by name only, without p3's reserved letters. Top folder only."""
    if person not in OWN_PEOPLE:
        raise ValueError(f"only {OWN_PEOPLE} may be read here")
    out = []
    for path in sorted(folder.glob(f"{person}_letter_*.json")):
        match = NAME.fullmatch(path.name)
        if match is None or match[1] != person or match[2] not in LETTERS:
            continue
        if person == "p3" and match[2] in P3_RESERVED:
            continue
        out.append(path)
    return out


def load_own(person: str) -> tuple[list[Take], Frames]:
    """Takes cut exactly as lab.training.load_takes cuts them, and the same frames with size and jitter."""
    exclusions = load_exclusions(EXCLUSIONS)
    takes: list[Take] = []
    parts = []
    seen: Counter[str] = Counter()
    for n, path in enumerate(own_paths(person)):
        match = NAME.fullmatch(path.name)
        assert match is not None
        letter, stamp = match[2], match[3]
        clip = without_spans(load_recording(path), exclusions.get(path.name, []))
        number = 0
        if is_varied(person, stamp):
            seen[letter] += 1
            number = seen[letter]
        else:
            clip = settled(clip)
        # The frames letter_features keeps, so raw points and features stay row for row.
        scaled = (clip.points[:, 9] - clip.points[:, 0]) * np.array([clip.aspect, 1, clip.aspect], dtype=np.float32)
        keep = present_frames(clip.points) & (np.linalg.norm(scaled, axis=1) >= MIN_SCALE)
        assert clip.times is not None
        clip = Clip(clip.points[keep], clip.times[keep], clip.aspect, clip.hand)
        assert clip.times is not None
        features = letter_features(clip)
        k = len(features)
        assert k == len(clip.points)
        step = np.round((clip.times - clip.times[0]) / (1000 / 30)).astype(np.int64)
        takes.append(Take(person, LETTERS.index(letter), features, number))
        parts.append(
            Frames(
                features,
                np.full(k, LETTERS.index(letter)),
                np.full(k, person),
                np.full(k, -1),
                frame_size(clip.points, clip.aspect),
                second_difference(features, np.zeros(k, dtype=np.int64), step),
            )
        )
    frames = Frames.concat(parts)
    rounds = np.concatenate([np.full(len(t.features), t.round) for t in takes])
    frames.fold = np.where(rounds < 3, rounds, -1) if person == "p1" else np.full(len(rounds), 3)
    return takes, frames


def load_strangers() -> Frames:
    """The mined rows at the chosen cut-off (the same rows and order as load_other_signers), with size from
    the raw landmarks and jitter over each letter's 3 frames (the surest frame and its neighbours)."""
    parts = []
    for split_name in SPLITS:
        mined = Mined.load(MINED / f"{split_name}.npz")
        mined.split = mined.split.astype(str)
        keep = np.flatnonzero(select(mined, CHOSEN))
        index = pd.read_parquet(EXTRACT / f"{split_name}_index.parquet").set_index("sequence_id")
        raw = np.load(EXTRACT / f"{split_name}.npy", mmap_mode="r")
        size = np.full(len(mined), np.nan, dtype=np.float32)
        first: dict[int, int] = {}
        for row in keep:
            seq = int(mined.sequence_id[row])
            clip = index.loc[seq]
            start = int(clip["start"])
            if seq not in first:
                points = np.asarray(raw[start : start + int(clip["length"])], dtype=np.float32)
                first[seq] = int(np.argmax(present_frames(points)))
            point = np.asarray(raw[start + first[seq] + int(mined.frame[row])], dtype=np.float32)[None]
            if not np.isnan(point).any():
                size[row] = frame_size(point, COMPETITION_ASPECT)[0]
        parts.append((mined, size))
    mined = Mined.concat([m for m, _ in parts])
    size = np.concatenate([s for _, s in parts])
    keep = np.flatnonzero(select(mined, CHOSEN))
    mined, size = mined.take(keep), size[keep]
    keys = signer_keys(mined)
    instance_key = np.char.add(np.char.add(mined.split, mined.sequence_id.astype(str)), np.char.add(":", mined.position.astype(str)))
    _, instance = np.unique(instance_key, return_inverse=True)
    jitter = instance_value(second_difference(mined.features, instance, mined.frame), instance)
    return Frames(mined.features, mined.letter, keys, signer_folds(keys, STRANGER_GROUPS), size, jitter)


def load_asl_hg() -> Frames:
    """Usable ASL-HG photos of the 20 letters facing our way (as load_photos and without_turned in lab/asl_hg_photos.py)."""
    data = dict(np.load(LANDMARKS))
    person, letter, labels = data["person"], data["letter"], data["labels"]
    hand_of = signing_hands(person, labels)
    folds = fold_of_people(person)
    rows, sizes, keep = [], [], []
    for i in range(len(person)):
        hand = hand_of[str(person[i])]
        row = photo_features(data["points"][i], labels[i], data["scores"][i], data["size"][i], hand)
        if row is None or LETTERS[int(letter[i])] in TURNED:
            continue
        chosen = choose_hand(hands_of(data["points"][i], labels[i], data["scores"][i]), hand)
        aspect = float(data["size"][i][0] / data["size"][i][1])
        rows.append(row)
        sizes.append(frame_size(chosen[None], aspect)[0])
        keep.append(i)
    k = np.array(keep)
    return Frames(
        np.array(rows, dtype=np.float32).reshape(-1, 63),
        letter[k],
        person[k].astype(str),
        np.array([folds[str(p)] for p in person[k]]),
        np.array(sizes, dtype=np.float64),
        np.full(len(k), np.nan),
    )


@dataclass
class Data:
    takes: list[Take]
    sets: dict[str, Frames]


def load_data() -> Data:
    p1_takes, p1 = load_own("p1")
    p3_takes, p3 = load_own("p3")
    return Data(p1_takes + p3_takes, {"strangers": load_strangers(), "asl-hg": load_asl_hg(), "p1": p1, "p3": p3})


# ---------- training (the shipped recipe, one fold held out) ----------


DATA: Data | None = None


def _start_worker() -> None:
    global DATA
    torch.set_num_threads(1)
    DATA = load_data()


def held_takes(takes: Sequence[Take], fold: int) -> list[bool]:
    """As asl_hg.held_own: p1 round f for f < 3, all of p3 for f = 3, nothing for f = 4."""
    return [(t.person == "p1" and t.round == fold and fold < 3) or (t.person == "p3" and fold == 3) for t in takes]


Job = tuple[int, int]  # seed, fold


def run_fold(data: Data, seed: int, fold: int) -> dict[str, np.ndarray]:
    """Probabilities for every row this fold holds out, keyed by set (rows in set order, NaN elsewhere)."""
    held = held_takes(data.takes, fold)
    rest = [t for t, h in zip(data.takes, held) if not h]
    own_x, own_y = stack([t.features for t in rest], [t.letter for t in rest])
    s = data.sets["strangers"]
    others = OtherSigners(s.features[s.fold != fold], s.letter[s.fold != fold], s.fold[s.fold != fold])
    a = data.sets["asl-hg"]
    model = fit_model(own_x, own_y, Settings(seed=seed), others, (a.features[a.fold != fold], a.letter[a.fold != fold]))
    out = {}
    for name, f in data.sets.items():
        probs = np.full((len(f.letter), len(LETTERS)), np.nan, dtype=np.float32)
        rows = f.fold == fold
        if rows.any():
            probs[rows] = probabilities(model, f.features[rows])
        out[name] = probs
    return out


def run_job(job: Job) -> tuple[Job, dict[str, np.ndarray]]:
    assert DATA is not None
    return job, run_fold(DATA, *job)


def save_frames(sets: dict[str, Frames]) -> None:
    # Plain arrays, so the file reads the same whether this runs as a script or is imported.
    plain = {k: {f.name: getattr(v, f.name) for f in fields(Frames)} for k, v in sets.items()}
    (OUT / "frames.pkl").write_bytes(pickle.dumps(plain))


def load_frames() -> dict[str, Frames]:
    plain: dict[str, dict[str, np.ndarray]] = pickle.loads((OUT / "frames.pkl").read_bytes())
    return {k: Frames(**v) for k, v in plain.items()}


def raw_path(seed: int) -> Path:
    return OUT / f"probs-seed{seed}.pkl"


def run(seeds: Sequence[int], workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    save_frames(data.sets)
    jobs = [(s, f) for s in seeds for f in range(FOLDS)]
    done: dict[Job, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(workers, initializer=_start_worker) as pool:
        for job, result in pool.map(run_job, jobs):
            done[job] = result
            print("done", job, flush=True)
    for seed in seeds:
        merged = {}
        for name in SOURCES:
            probs = done[seed, 0][name].copy()
            for f in range(1, FOLDS):
                rows = ~np.isnan(done[seed, f][name][:, 0])
                probs[rows] = done[seed, f][name][rows]
            merged[name] = probs
        raw_path(seed).write_bytes(pickle.dumps(merged))


# ---------- report ----------


def pct(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{100 * value:.1f}%"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *["| " + " | ".join(r) + " |" for r in rows]]


@dataclass
class Scored:
    frames: Frames
    probs: np.ndarray
    predicted: np.ndarray
    correct: np.ndarray
    dev: np.ndarray  # (n, 4) from deviations
    face: np.ndarray  # (n, 3) from facing


def scored_sets(sets: dict[str, Frames], probs: dict[str, np.ndarray]) -> dict[str, Scored]:
    rot = {k: hand_axes(f.features.reshape(-1, POINTS, 3).astype(np.float64)) for k, f in sets.items()}
    face = {k: facing(r) for k, r in rot.items()}
    centres = letter_centres(rot["strangers"], face["strangers"], sets["strangers"].letter)
    out = {}
    for k, f in sets.items():
        p = probs[k]
        tested = ~np.isnan(p[:, 0])
        f, p = f.take(np.flatnonzero(tested)), p[tested]
        r, fc = rot[k][tested], face[k][tested]
        predicted = p.argmax(axis=1)
        out[k] = Scored(f, p, predicted, predicted == f.letter, deviations(r, fc, f.letter, centres), fc)
    return out


def letter_mean(s: Scored) -> float:
    acc = [s.correct[s.frames.letter == i].mean() for i in range(len(LETTERS)) if (s.frames.letter == i).any()]
    return float(np.mean(acc))


def overview_lines(sc: dict[str, Scored]) -> list[str]:
    rows = []
    for k, s in sc.items():
        rows.append([
            k, str(len(s.correct)), str(len(np.unique(s.frames.person))), str(len(np.unique(s.frames.letter))),
            pct(float(s.correct.mean())), pct(letter_mean(s)),
        ])
    return table(["Set", "Frames", "People", "Letters", "Per frame", "Per-letter mean"], rows)


def confusion_lines(sc: dict[str, Scored], top: int = 12) -> list[str]:
    lines: list[str] = []
    for k, s in sc.items():
        conf = top_confusions(s.frames.letter, s.predicted, top)
        wrong = int((~s.correct).sum())
        lines += [f"**{k}** ({wrong} wrong frames of {len(s.correct)}):", ""]
        lines += table(
            ["Signed", "Read as", "Frames", "Share of signed letter", "Share of all errors"],
            [[LETTERS[c.signed].upper(), LETTERS[c.read].upper(), str(c.frames), pct(c.share), pct(c.frames / wrong)] for c in conf],
        )
        lines.append("")
    return lines


def pair_key(c: Confusion) -> str:
    return f"{LETTERS[c.signed].upper()}>{LETTERS[c.read].upper()}"


def shared_pair_lines(sc: dict[str, Scored], top: int = 12) -> list[str]:
    """Which top pairs recur across sets: each set's share of the signed letter for the union of top pairs."""
    union: dict[tuple[int, int], None] = {}
    for s in sc.values():
        for c in top_confusions(s.frames.letter, s.predicted, top)[:8]:
            union[c.signed, c.read] = None
    rows = []
    for signed, read in union:
        cells = []
        for s in sc.values():
            letter_rows = s.frames.letter == signed
            if not letter_rows.any():
                cells.append("not recorded")
            else:
                cells.append(pct(float((s.predicted[letter_rows] == read).mean())))
        rows.append([f"{LETTERS[signed].upper()} read as {LETTERS[read].upper()}", *cells])
    return table(["Pair (share of the signed letter's frames)", *sc.keys()], rows)


def seed_pair_lines(per_seed: dict[str, dict[str, Scored]], top: int = 5) -> list[str]:
    """Each set's top pairs (first seed) with their share of the signed letter under every seed."""
    names = list(per_seed)
    first = per_seed[names[0]]
    rows = []
    for k, s in first.items():
        for c in top_confusions(s.frames.letter, s.predicted, top):
            cells = []
            for name in names:
                o = per_seed[name][k]
                letter_rows = o.frames.letter == c.signed
                cells.append(pct(float((o.predicted[letter_rows] == c.read).mean())))
            rows.append([k, f"{LETTERS[c.signed].upper()} read as {LETTERS[c.read].upper()}", *cells])
    return table(["Set", "Pair", *names], rows)


ANGLE_EDGES: dict[str, list[float]] = {
    "total turn from the letter's usual orientation": [0, 15, 30, 45, 60, 90, 181],
    "roll from usual (absolute)": [0, 10, 20, 30, 45, 181],
    "tilt toward camera from usual (absolute)": [0, 10, 20, 30, 45, 181],
    "palm turn from usual (absolute)": [0, 10, 20, 30, 45, 91],
}
PALM_EDGES = [0, 30, 60, 91]
SIZE_EDGES = [0, 0.11, 0.14, 0.17, 0.2, 0.25, 0.3, 0.35, float("inf")]
JITTER_EDGES = [0, 0.02, 0.04, 0.08, 0.16, float("inf")]


def bin_rows(bins: Sequence[Bin]) -> list[list[str]]:
    return [[b.label, str(b.count), pct(b.accuracy), pct(b.expected)] for b in bins]


def factor_lines(sc: dict[str, Scored]) -> list[str]:
    header = ["Bin", "Frames", "Accuracy", "Expected from letter mix"]
    lines: list[str] = []
    for (name, edges), col in zip(ANGLE_EDGES.items(), range(4)):
        lines += [f"### Orientation: {name} (degrees)", ""]
        for k, s in sc.items():
            values = s.dev[:, col] if col == 0 else np.abs(s.dev[:, col])
            lines += [f"{k}:", "", *table(header, bin_rows(binned(values, edges, s.correct, s.frames.letter))), ""]
    lines += ["### Orientation: palm turn from the camera (absolute, degrees; 0 = palm square on)", ""]
    for k, s in sc.items():
        lines += [f"{k}:", "", *table(header, bin_rows(binned(s.face[:, 2], PALM_EDGES, s.correct, s.frames.letter))), ""]
    lines += ["### Hand size in the frame (wrist to middle knuckle, share of frame height)", ""]
    for k, s in sc.items():
        size = s.frames.size
        q = np.nanpercentile(size, [10, 50, 90])
        lines += [
            f"{k} (10th, 50th, 90th percentile: {q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}):", "",
            *table(header, bin_rows(binned(size, SIZE_EDGES, s.correct, s.frames.letter))), "",
        ]
    lines += ["### Tracker jitter (second difference, hand units; video only)", ""]
    for k, s in sc.items():
        if np.isnan(s.frames.jitter).all():
            continue
        q = np.nanpercentile(s.frames.jitter, [10, 50, 90])
        lines += [
            f"{k} (10th, 50th, 90th percentile: {q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}):", "",
            *table(header, bin_rows(binned(s.frames.jitter, JITTER_EDGES, s.correct, s.frames.letter))), "",
        ]
    return lines


def sureness_lines(sc: dict[str, Scored], top: int = 8) -> list[str]:
    lines: list[str] = []
    for k, s in sc.items():
        y = s.frames.letter
        right = sureness(y, s.probs, s.correct)
        wrong = sureness(y, s.probs, ~s.correct)
        lines += [
            f"**{k}**: right frames mean top probability {pct(right.mean_top)}; wrong frames {pct(wrong.mean_top)}, "
            f"{pct(wrong.share_sure)} of them at {SURE:g} or above, signed letter runner-up on {pct(wrong.true_second)}.",
            "",
        ]
        rows = []
        for c in top_confusions(y, s.predicted, top):
            r = sureness(y, s.probs, (y == c.signed) & (s.predicted == c.read))
            rows.append([pair_key(c), str(r.errors), pct(r.mean_top), pct(r.share_sure), pct(r.mean_true), pct(r.true_second)])
        lines += table(
            ["Signed>Read", "Frames", "Mean top probability", f"Share at >= {SURE:g}", "Mean probability of signed letter",
             "Signed letter is runner-up"],
            rows,
        )
        lines.append("")
    return lines


def calibration_lines(sc: dict[str, Scored]) -> list[str]:
    edges = [0, 0.5, 0.7, 0.9, 0.97, 1.01]
    rows = []
    for k, s in sc.items():
        top = s.probs.max(axis=1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            r = (top >= lo) & (top < hi)
            rows.append([k, f"{lo:g} to {min(hi, 1):g}", str(int(r.sum())), pct(float(r.mean())),
                         pct(float(s.correct[r].mean()) if r.any() else float("nan"))])
    return table(["Set", "Top probability", "Frames", "Share of frames", "Accuracy"], rows)


MIN_STRANGER_ROWS = 9  # 3 letters of 3 frames each


def spread_lines(sc: dict[str, Scored]) -> list[str]:
    s, a = sc["strangers"], sc["asl-hg"]
    by_signer = person_letter_accuracy(s.frames.letter, s.correct, s.frames.person, MIN_STRANGER_ROWS)
    by_group = person_letter_accuracy(s.frames.letter, s.correct, s.frames.fold.astype(str), 1)
    by_hg = person_letter_accuracy(a.frames.letter, a.correct, a.frames.person, 1)
    rows = []
    for i, letter in enumerate(LETTERS):
        sig = by_signer[i]
        grp = by_group[i]
        hg = by_hg[i]
        cells = [letter.upper(), pct(float(s.correct[s.frames.letter == i].mean()))]
        if len(sig):
            cells += [str(len(sig)), pct(float(np.median(sig))), pct(float(np.percentile(sig, 10))), pct(float((sig < 0.5).mean()))]
        else:
            cells += ["0", "n/a", "n/a", "n/a"]
        cells.append(f"{100 * grp.min():.0f} to {100 * grp.max():.0f}" if len(grp) else "n/a")
        cells.append(f"{100 * np.median(hg):.0f} ({100 * hg.min():.0f} to {100 * hg.max():.0f})" if len(hg) else "not used")
        for k in ("p1", "p3"):
            rows_k = sc[k].frames.letter == i
            cells.append(pct(float(sc[k].correct[rows_k].mean())) if rows_k.any() else "not recorded")
        rows.append(cells)
    return table(
        ["Letter", "Strangers pooled", "Signers with >= 9 rows", "Signer median", "Signer 10th percentile",
         "Signers below 50%", "5 groups (min to max)", "ASL-HG median (min to max of 10)", "p1", "p3"],
        rows,
    )


def classify(sc: dict[str, Scored], weak: float = 0.85, low: float = 0.6) -> tuple[list[str], list[str]]:
    """Weak for everyone: below `weak` in every set that has the letter (strangers pooled, ASL-HG median,
    p1, p3). Weak for some: not that, but strangers' 10th-percentile signer, the lowest ASL-HG person, p1
    or p3 below `low`."""
    s, a = sc["strangers"], sc["asl-hg"]
    by_signer = person_letter_accuracy(s.frames.letter, s.correct, s.frames.person, MIN_STRANGER_ROWS)
    by_hg = person_letter_accuracy(a.frames.letter, a.correct, a.frames.person, 1)
    everyone, some = [], []
    for i, letter in enumerate(LETTERS):
        if not (s.frames.letter == i).any():
            continue
        central = [float(s.correct[s.frames.letter == i].mean())]
        lows = [float(np.percentile(by_signer[i], 10))] if len(by_signer[i]) else []
        if len(by_hg[i]):
            central.append(float(np.median(by_hg[i])))
            lows.append(float(by_hg[i].min()))
        for k in ("p1", "p3"):
            r = sc[k].frames.letter == i
            if r.any():
                v = float(sc[k].correct[r].mean())
                central.append(v)
                lows.append(v)
        if all(c < weak for c in central):
            everyone.append(letter.upper())
        elif any(v < low for v in lows):
            some.append(letter.upper())
    return everyone, some


FINDINGS = """\
Hand-written from the tables above (seed 0 unless stated).

1. **Confusions are mostly not shared between groups.** Strangers lose most on R read as U (14.6% of R),
   E read as C or O (9.0% and 7.1% of E), Y read as I (14.5%) and I as Y (5.8%). ASL-HG people lose
   almost only inside the closed-fist group: T as N (9.8%), S as N (9.6%), N as M (8.0%). p1's own weak
   pairs are K read as V (29.7%) and C read as E (26.4%), plus S as E (12.2%). p3's errors are N read
   as S or T (27.7% and 21.5%) and X read as D (15.5%). The seed check shows the same pairs under every
   seed, though their sizes move (p3's N read as S: 28 to 60%, as T: 0 to 22%). Pairs that show up in three or four sets:
   N as T (3.0%, 1.4%, 3.9%, 21.5%), M as N, T as N and C as O. So each new person brings a few
   letters of their own, and they fall in the same families: the fist letters (A, E, M, N, S, T),
   R / U / V / K, C / E / O, I / Y and X / D.
2. **Angle matters for strangers, not (yet) for p1 or p3; distance a little; jitter not on a webcam.**
   Strangers whose hand is turned from the letter's usual way by 30 to 45 degrees score 79.3% against
   89.1% expected from the letters, 54.8% at 60 to 90 degrees. Tilt toward or away from the camera is the
   strongest single part (88.9% within 10 degrees of usual, 79.7% at 10 to 20, 72.2% at 20 to 30),
   then palm turn (80.9% at 20 to 30, 73.3% at 30 to 45); in-image roll matters least (still 86.1% at
   10 to 20). p1 and p3 show no such drop over the angles they recorded, but p3 has only 28 frames
   beyond 60 degrees (3.6% right) and both have few frames far from usual. Some of the strangers' drop is
   likely mined frames caught mid-movement, where the label is less sure (the mined labels agree with a
   reference about 88.6% of the time). Far hands do worse for strangers (81.3% below 0.11 of frame
   height, 90.5% at 0.20 to 0.25), but p1 and p3 sit at 0.27 and 0.28 (median) and ASL-HG at 0.33,
   where size makes no difference. Jitter only matters for the competition videos (77.8% at 0.16 and
   above, where hands are moving between letters); webcam takes have a median of 0.022 and no trend.
3. **Mostly unsure, not confidently wrong.** Wrong frames have a mean top probability of 66 to 70% in
   every set, and the signed letter is the runner-up on 60% (strangers), 85% (p1) and 99.5% (ASL-HG) of
   them. Frames read at 0.9 or above are 93 to 100% right. Two exceptions are confidently wrong, and
   both are one person's habit: p1's S read as E (90.1% of those frames at 0.9 or above, S given 3.9%)
   and p3's X read as D (89.3%, X given 1.8%). p3's N errors are unsure but far: N is the runner-up on
   only 27 to 31% of them, so her N looks like neither N nor its neighbours to the model.
4. **No letter is weak for everyone; E, M, N, R, S, T, U and Y are weak for some.** By the rule above,
   every letter is fine somewhere. The spread is the problem: one ASL-HG person scores 4% on S, another
   2% on T, 29% on N, 58% on M and 62% on Y, while the median is 100%. Among strangers the weakest
   letters (pooled) are E 75.4%, R 77.7%, Y 78.8% and U 82.7%, with 6 to 15% of signers below 50% on
   E, R, U, K and Y. Q has only 36 mined frames from 12 signers (63.9%) and X 440 frames from 57 signers,
   and ASL-HG gives no G, H, P or Q, so for G, H, P and Q the model has seen real hands only from p1, p3
   and the mined signers. p1 is weak on K (70.3%) and C (70.7%), p3 on N (50.8%) and X (79.0%).

Seed spread: per-letter means move by 0.4 points for strangers, 1.4 for ASL-HG and p1, and 4.4 for p3
(her 14 takes are few). ASL-HG's 97.8% is high because the 8 training people share its setup
(`results/asl-hg.md`); p1 is held out by round, so p1 is not a new person.
"""


ADVICE = """\
## Recording advice for tonight (hand-written from the numbers above)

The preregistered takes are recorded exactly as planned: p2's 24 letters as varied takes, p3's 11
new letters. Everything below is extra, recorded after the planned takes and saved for training later.

**Where to keep the extras:** `scripts/run_preregistered.sh` reads every `p2_letter_*.json` (and p3's
reserved letters) in the top of `~/Datasets/own-recordings/`, so an extra take saved there would enter
the preregistered test. Save every extra take in a separate folder (for example
`~/Datasets/own-recordings-extra/`) and move it in only after `results/p2-new-person.md` and
`results/p3-new-letters.md` are committed.

Why: a new person's errors come from a few letters of their own, in known families, and the model
usually knows it is unsure. More real people signing those families, at the angles that hurt strangers,
is what the tables say would help.

**For p2, extra takes (after the planned 24):**

1. **Letters to repeat (2 more varied takes each), most needed first:**
   - The fist letters **E, S, T, N, M, A**: the one group where whole people fail (single ASL-HG people
     at 2 to 58% on S, T, N, M; p3's N 50.8%; p1's S read confidently as E).
   - **R, U, V, K**: strangers' biggest pair is R read as U (14.6%), then U as R (9.8%); p1 reads K as V
     (29.7%).
   - **C, E, O** and **I, Y**: strangers read E as C or O, Y as I (14.5%); p1 reads C as E (26.4%).
   - **Q and X**, then **G, H, P**: almost no real data (Q 36 mined frames, X 440; ASL-HG has no G, H, P,
     Q).
2. **Angles, in those extra takes:** hold the letter, then slowly tip the fingertips toward the camera
   and away from it (about 20 to 30 degrees each way), then turn the palm sideways (about 20 to 45
   degrees) and back, holding each position about a second. Tilt and palm turn are where strangers drop
   (to 72 to 80%); in-image roll matters least, and training already rolls frames up to 35 degrees, so
   rolling needs little extra. Keep it natural: a beginner's real range, not contortions.
3. **Distance:** record most takes at the normal seat. If there is time, one extra pass over the fist
   letters and R, U, V sitting back so the hand is about half as tall on screen (wrist to middle knuckle
   about 0.15 of the frame height, the strangers' median). Our own takes have medians of 0.27 and 0.28, and far
   hands are the strangers' weaker end (81.3% below 0.11).
4. **Not needed:** extra B, F, H, L, W (strangers pooled at or above 90%, and p1 at 99 to 100%). Jitter does not
   need any special effort beyond good light and a steady camera.

**For p3 (after her planned 11):** 1 or 2 extra varied takes of **N** (50.8%, read as S or T in every seed) and **X**
(79.0%, read confidently as D), with the same tilt and palm turn as above. N and X are not among her
reserved letters, so these can be recorded and kept for training.

Every extra take stays in the separate folder until both preregistered results are committed.
"""


def report(seed: int) -> str:
    sets = load_frames()
    probs: dict[str, np.ndarray] = pickle.loads(raw_path(seed).read_bytes())
    sc = scored_sets(sets, probs)
    everyone, some = classify(sc)
    others = sorted(p for p in OUT.glob("probs-seed*.pkl") if p != raw_path(seed))
    seed_lines: list[str] = []
    per_seed = {f"seed {seed}": sc}
    for path in others:
        other = scored_sets(sets, pickle.loads(path.read_bytes()))
        per_seed[path.stem.replace("probs-seed", "seed ")] = other
        seed_lines.append(
            f"- {path.stem}: " + ", ".join(f"{k} per-letter mean {pct(letter_mean(v))}" for k, v in other.items())
        )
    lines = [
        "# Where the shipped letter model fails",
        "",
        "Analysis only: nothing here is shipped and no model file changed. Numbers only (competition rule 7.B); "
        "rerun with `uv run python scripts/failure_analysis.py run` then `report`.",
        "",
        "## Setup",
        "",
        "The shipped file (`site/public/models/letters.onnx`, sha1 `426b1382`) trained on every group below, so it "
        "cannot be scored on them. Instead, every frame is read by a model trained with the same recipe "
        "(`asl_hg.ship`: p1 and p3 takes, mined letters as 'p1 half of each letter', ASL-HG's 20 letters) on "
        "everything except that frame's group, using the ASL-HG comparison's 5 folds: fold f holds out mined "
        "signer group f, ASL-HG people 2f+1 and 2f+2, and p1 round f (f < 3) or all of p3 (f = 3). "
        f"Seed {seed}; the figures are per frame (no 10-frame smoothing).",
        "",
        "- strangers: the 106 mined competition signers at the chosen cut-off (surest frame and its neighbours).",
        "- asl-hg: the 10 ASL-HG people's usable photos of the 20 letters that face our way (no G, H, P, Q).",
        "- p1: p1's three held-out rounds (still takes, first and second varied take).",
        "- p3: p3's 13 recorded letters. Her takes of B, C, F, G, H, I, K, L, P, Q, Y and all of p2's "
        "files are reserved for docs/preregistration-p2.md and were never opened.",
        "",
        *overview_lines(sc),
        "",
    ]
    if seed_lines:
        lines += ["Other seeds, same folds (for spread):", "", *seed_lines, ""]
    lines += [
        "## 1. Which letters are confused",
        "",
        *confusion_lines(sc),
        "The same pairs across sets (share of the signed letter's frames read as the other letter; the union of each "
        "set's top 8):",
        "",
        *shared_pair_lines(sc),
        "",
        *(
            ["Seed check: each set's top 5 pairs under every seed (share of the signed letter's frames):", "",
             *seed_pair_lines(per_seed), ""]
            if len(per_seed) > 1 else []
        ),
        "## 2. Does accuracy depend on angle, distance or jitter?",
        "",
        "Orientation is measured on the 63 features (after mirroring to a right hand): roll is the palm's long axis "
        "in the image (0 = fingers up), tilt is how far it leans toward or away from the camera, palm turn is the "
        "angle between the palm's normal and the camera axis. 'From usual' is the difference from that letter's "
        "centre over all strangers (circular mean for roll, median for tilt and palm turn); 'total turn' is the "
        "single 3D angle between the hand's axes and the strangers' mean axes for the letter. 'Expected from letter "
        "mix' is the accuracy the bin would have if every frame scored its letter's overall accuracy in that set: a "
        "bin is worse than its letters only when accuracy is below it.",
        "",
        *factor_lines(sc),
        "## 3. Confidently wrong or unsure?",
        "",
        *sureness_lines(sc),
        "Accuracy by top probability:",
        "",
        *calibration_lines(sc),
        "",
        "## 4. Weak for everyone or for some people?",
        "",
        "Strangers: per-signer accuracy for signers with at least 9 frames of the letter, and per signer group. "
        "ASL-HG: per person (all 10 have every letter).",
        "",
        *spread_lines(sc),
        "",
        "Rule (fixed before reading the table): weak for everyone = below 85% in every set that has the letter "
        "(strangers pooled, ASL-HG median, p1, p3). Weak for some = not that, but below 60% for the strangers' "
        "10th-percentile signer, the lowest ASL-HG person, p1 or p3.",
        "",
        f"- Weak for everyone: {', '.join(everyone) or 'none'}.",
        f"- Weak for some people: {', '.join(some) or 'none'}.",
        "",
        "## What the numbers say",
        "",
        FINDINGS,
        "",
        ADVICE,
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("run", "report"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    if args.step == "run":
        run(args.seeds, args.workers)
    else:
        RESULTS.write_text(report(args.seeds[0]))


if __name__ == "__main__":
    main()
