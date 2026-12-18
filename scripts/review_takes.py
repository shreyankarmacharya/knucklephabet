"""Review varied letter takes and list the stretches unfit for training. Local only.

A varied take is 10 seconds of one letter with deliberate tilting, turning, moving
nearer and farther, and natural slop. The slop is wanted; this drops only frames the
tracker got wrong and stretches where the hand stops being the letter. It prints a line
per take, can draw skeleton snapshots for a person to check, and can write the drops to
exclusions.csv (columns file,start_ms,end_ms,reason; frames with start_ms <= t <= end_ms).

    uv run python scripts/review_takes.py ~/Downloads/p2_letter_*.json \
        --snapshots /tmp/snaps --exclusions ~/Datasets/own-recordings/exclusions.csv

Pose, in image space with x and z in units of the frame height, against the person's
first take of the letter in --clean (only for the printout; no rule uses it):
- tilt: in-plane angle of wrist to point 9 (positive is clockwise as the camera sees it).
- turn: angle between palm normals after undoing the tilt, so it only counts turning
  toward or away from the camera.
- palm: 2D signed area of points 0, 5, 17 over the squared 2D hand size. Negative means
  the palm faces the camera, positive that it faces the signer.
- size: 2D wrist to point 9 distance over the reference's (bigger is nearer).

Hand shape is measured in the hand's own frame (x across the knuckles, y wrist to point 9,
z out of the palm), so it does not change with tilt or turn. See RULES for what is dropped.
"""

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import Recording, fix_aspect, mirror, present_frames, recording_clip
from lab.jumps import FINGERS, JUMP, JUMP_PAD_MS, LEFT_PAD_MS, NAME, grow, hand_size, jumps, label_counts, smaller_pick


@dataclass
class Tracking:
    frames: int
    with_hand: int  # the signing hand, as features.choose_hand would pick it
    two_or_more: int  # frames where the tracker returned more than one hand
    duplicates: int  # frames with two or more hands carrying the signing hand's label
    wrong_label: int  # frames with hands but none carrying the signing hand's label


@dataclass
class Pose:
    times: np.ndarray  # ms, present frames only
    tilt: np.ndarray  # degrees
    turn: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    palm: np.ndarray
    size: np.ndarray
    labels: np.ndarray  # label_counts for these frames: 0 means the hand was labelled the other side
    points: np.ndarray  # (frames, 21, 3) after aspect fix and mirroring, for drawing


def tracking(recording: Recording) -> Tracking:
    label = str(recording["signingHand"]).capitalize()
    frames = recording["frames"]
    counts = [sum(h["handedness"] == label for h in f["hands"]) for f in frames]
    return Tracking(
        frames=len(frames),
        with_hand=sum(bool(f["hands"]) for f in frames),
        two_or_more=sum(len(f["hands"]) > 1 for f in frames),
        duplicates=sum(c > 1 for c in counts),
        wrong_label=sum(bool(f["hands"]) and c == 0 for f, c in zip(frames, counts)),
    )


def angle_up(points: np.ndarray) -> np.ndarray:
    """Degrees of wrist to point 9 from straight up, clockwise positive (image y points down)."""
    d = points[:, 9, :2] - points[:, 0, :2]
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


def wrap(degrees: np.ndarray) -> np.ndarray:
    return (degrees + 180.0) % 360.0 - 180.0


def untilt(points: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """Turn each frame about the camera axis by -degrees, so wrist to point 9 points up."""
    a = np.radians(-degrees)
    c, s = np.cos(a), np.sin(a)
    out = points.copy()
    x, y = points[..., 0], points[..., 1]
    # Clockwise on screen with y down is the usual counter-clockwise formula.
    out[..., 0] = c[:, None] * x - s[:, None] * y
    out[..., 1] = s[:, None] * x + c[:, None] * y
    return out


def palm_normal(points: np.ndarray) -> np.ndarray:
    n = np.cross(points[:, 5] - points[:, 0], points[:, 17] - points[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def palm_area(points: np.ndarray) -> np.ndarray:
    """2D signed area of the 0-5-17 triangle over squared hand size; sign gives the palm side."""
    a = points[:, 5, :2] - points[:, 0, :2]
    b = points[:, 17, :2] - points[:, 0, :2]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    size = np.linalg.norm(points[:, 9, :2] - points[:, 0, :2], axis=1)
    return 0.5 * cross / size**2


def upright(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wrist-centred points with the tilt undone, and the tilt itself."""
    centred = points - points[:, :1]
    tilt = angle_up(centred)
    return untilt(centred, tilt), tilt


@dataclass
class Reference:
    tilt: float
    normal: np.ndarray  # (3,) unit palm normal of the upright hand
    size: float


def reference(points: np.ndarray) -> Reference:
    straight, tilt = upright(points)
    normal = np.median(palm_normal(straight), axis=0)
    return Reference(
        tilt=float(np.median(tilt)),
        normal=normal / np.linalg.norm(normal),
        size=float(np.median(hand_size(points))),
    )


def pose(points: np.ndarray, times: np.ndarray, labels: np.ndarray, ref: Reference) -> Pose:
    """points: (frames, 21, 3) present frames only, after aspect fix and mirroring."""
    straight, tilt = upright(points)
    normal = palm_normal(straight)
    turn = np.degrees(np.arccos(np.clip(normal @ ref.normal, -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(normal[:, 0], -normal[:, 2]) - np.arctan2(ref.normal[0], -ref.normal[2]))
    pitch = np.degrees(np.arcsin(np.clip(normal[:, 1], -1, 1)) - np.arcsin(ref.normal[1]))
    return Pose(
        times=times,
        tilt=wrap(tilt - ref.tilt),
        turn=turn,
        yaw=wrap(yaw),
        pitch=wrap(pitch),
        palm=palm_area(points),
        size=hand_size(points) / ref.size,
        labels=labels,
        points=points,
    )


def prepared(path: Path, settle_ms: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Present frames of a take, aspect-fixed and mirrored, with their times and label counts."""
    recording = json.loads(path.read_text())
    clip = recording_clip(recording)
    assert clip.times is not None
    keep = present_frames(clip.points) & (clip.times >= settle_ms)
    points = mirror(fix_aspect(clip.points[keep], clip.aspect), clip.hand)
    return points, clip.times[keep], label_counts(recording)[keep]


def clean_take(folder: Path, person: str, letter: str) -> Path | None:
    found = sorted(folder.glob(f"{person}_letter_{letter}_*.json"))
    return found[0] if found else None


def ranges(times: np.ndarray, bad: np.ndarray, gap_ms: float = 200.0) -> list[tuple[int, int]]:
    """Merge flagged frames into (start_ms, end_ms) ranges, joining flags closer than gap_ms."""
    out: list[tuple[int, int]] = []
    for t in times[bad]:
        if out and t - out[-1][1] <= gap_ms:
            out[-1] = (out[-1][0], int(np.ceil(t)))
        else:
            out.append((int(np.floor(t)), int(np.ceil(t))))
    return out


def hand_frame(points: np.ndarray) -> np.ndarray:
    """Wrist-centred points in the hand's own axes, in units of the 3D wrist to point 9 length.

    x runs from the pinky knuckle toward the index knuckle, y from the wrist to point 9,
    z out of the palm. Tilt, turn and distance drop out, leaving only the hand's shape.
    """
    c = points - points[:, :1]
    y = c[:, 9] / np.linalg.norm(c[:, 9], axis=1, keepdims=True)
    x = c[:, 5] - c[:, 17]
    x = x - (x * y).sum(axis=1, keepdims=True) * y
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    axes = np.stack([x, y, np.cross(x, y)], axis=2)
    return np.einsum("fpi,fij->fpj", c, axes) / np.linalg.norm(c[:, 9], axis=1)[:, None, None]


KNUCKLES = (5, 9, 13, 17)
TIPS = (8, 12, 16, 20)


def straightness(points: np.ndarray) -> np.ndarray:
    """(frames, 4) wrist to fingertip over wrist to knuckle, index to pinky: about 1.9 straight, under 1 curled."""
    c = points - points[:, :1]
    return np.stack(
        [np.linalg.norm(c[:, t], axis=1) / np.linalg.norm(c[:, k], axis=1) for k, t in zip(KNUCKLES, TIPS)], axis=1
    )


def thumb_line(local: np.ndarray) -> np.ndarray:
    """Where the thumb tip sits across the knuckles: 1 index, 2 middle, 3 ring, 4 pinky.

    Below 1 is out past the index side. A sits near 0.5 and S near 2.5; a tucked thumb
    (M, N) is only a rough guess by the tracker.
    """
    index, pinky, tip = local[:, 5, 0], local[:, 17, 0], local[:, 4, 0]
    return 1 + 3 * (index - tip) / (index - pinky)


def thumb_reach(local: np.ndarray) -> np.ndarray:
    """Thumb tip to index knuckle, in hand lengths."""
    return np.linalg.norm(local[:, 4] - local[:, 5], axis=1)


def pointing(points: np.ndarray, knuckle: int, tip: int) -> np.ndarray:
    """Degrees between a finger's on-screen direction and straight up: 0 up, 90 sideways, 180 down."""
    d = points[:, tip, :2] - points[:, knuckle, :2]
    return np.abs(np.degrees(np.arctan2(d[:, 0], -d[:, 1])))


def smoothed(values: np.ndarray, frames: int = 5) -> np.ndarray:
    """Running median skipping NaN, so a rule does not flicker on one noisy frame. NaN stays NaN."""
    half = frames // 2
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        window = values[max(0, i - half) : i + half + 1]
        if not np.isnan(values[i]) and not np.isnan(window).all():
            out[i] = np.nanmedian(window)
    return out


@dataclass
class Measures:
    times: np.ndarray
    labels: np.ndarray
    jump: np.ndarray
    palm: np.ndarray
    tilt: np.ndarray  # against the take's own median
    straight: np.ndarray  # (frames, 4)
    thumb_line: np.ndarray
    thumb_reach: np.ndarray
    index_points: np.ndarray
    middle_points: np.ndarray
    smaller_pick: np.ndarray


def measures(
    points: np.ndarray, times: np.ndarray, labels: np.ndarray, smaller: np.ndarray | None = None
) -> Measures:
    """Shape and pose per frame; NaN where the tracker is already known to be wrong."""
    smaller = np.zeros(len(points), dtype=bool) if smaller is None else smaller
    jump = jumps(points)
    trusted = (labels != 0) & (jump <= JUMP) & ~smaller

    def clean(values: np.ndarray) -> np.ndarray:
        return smoothed(np.where(trusted, values, np.nan))

    local = hand_frame(points)
    tilt = angle_up(points - points[:, :1])
    centre = np.median(tilt[trusted]) if trusted.any() else 0.0
    straight = straightness(points)
    return Measures(
        times=times,
        labels=labels,
        jump=jump,
        palm=np.where(trusted, palm_area(points), np.nan),
        tilt=np.where(trusted, wrap(tilt - centre), np.nan),
        straight=np.stack([clean(straight[:, k]) for k in range(4)], axis=1),
        thumb_line=clean(thumb_line(local)),
        thumb_reach=clean(thumb_reach(local)),
        index_points=clean(pointing(points, 5, 8)),
        middle_points=clean(pointing(points, 9, 12)),
        smaller_pick=smaller,
    )


PALM_TO_SIGNER = 0.2  # palm-forward letters sit near -0.3, palm-toward-signer takes near +0.4
TILT_LIMIT = 45.0  # beyond the +-35 degree turning the letter training already adds
STRAIGHT_BELOW = 1.35
CURLED_ABOVE = 1.55
# Index, middle, ring, pinky: s straight, c curled, - not checked (thumb-touching or
# half-bent fingers, or decided by a pair rule below).
FINGER_STATES = {
    "a": "cccc", "b": "ssss", "c": "----", "d": "sc--", "e": "cccc", "f": "-sss",
    "g": "sc--", "h": "sscc", "i": "cccs", "k": "sscc", "l": "sccc", "m": "cccc",
    "n": "cccc", "o": "----", "p": "s---", "q": "s-cc", "r": "sscc", "s": "cccc",
    "t": "-ccc", "u": "sscc", "v": "sscc", "w": "sssc", "x": "-ccc", "y": "cccs",
}  # fmt: skip
FINGER_NAMES = ("index", "middle", "ring", "pinky")
# Letters whose palm faces the signer or that point down, so the palm check does not apply;
# their in-plane direction is checked by the pair rules instead of the tilt limit.
DIRECTION_LETTERS = "ghpq"


def thumb_out(m: Measures) -> np.ndarray:
    return (m.thumb_reach > 0.5) & (m.thumb_line < 0.5)


Rule = Callable[[Measures], np.ndarray]
# Pairs told apart by one feature: drop frames past the halfway point toward the partner
# (with a small margin where the training turns frames in-plane).
PAIR_RULES: dict[str, list[tuple[Rule, str]]] = {
    "a": [(lambda m: m.thumb_line > 1.5, "thumb across the fingers, looks like S")],
    "s": [(lambda m: m.thumb_line < 1.5, "thumb at the side of the fist, looks like A")],
    # No M or N rule: under curled fingers the tracker misplaces the thumb tip. p1's correct
    # M reads 2.5 to 3.7 and correct N 2.6 to 3.3, so thumb_line cannot tell them apart.
    "i": [(thumb_out, "thumb out to the side, looks like Y")],
    "y": [(lambda m: ~thumb_out(m), "thumb pulled in, looks like I")],
    "u": [(lambda m: m.index_points > 40, "fingers point sideways, looks like H")],
    "h": [(lambda m: m.index_points < 50, "fingers point up, looks like U")],
    "k": [(lambda m: m.middle_points > 100, "middle finger points down, looks like P")],
    "p": [
        (lambda m: m.middle_points < 120, "middle finger points up, looks like K"),
        (lambda m: m.straight[:, 1] < 1.55, "middle finger curled, looks like Q"),
    ],
    "g": [(lambda m: m.index_points > 120, "index points down, looks like Q")],
    "q": [
        (lambda m: m.index_points < 145, "index points sideways, looks like G"),
        (lambda m: m.straight[:, 1] > 1.55, "middle finger out, looks like P"),
    ],
}


def rule_flags(letter: str, m: Measures) -> list[tuple[str, np.ndarray]]:
    """Each reason with the frames it drops."""
    out = [
        ("tracker labelled the hand Left (mirror-image fit)", grow(m.labels == 0, m.times, LEFT_PAD_MS)),
        ("tracking glitch (shape jumps for a frame)", grow(m.jump > JUMP, m.times, JUMP_PAD_MS)),
        ("spec 1.4 picked a smaller duplicate hand", grow(m.smaller_pick, m.times, JUMP_PAD_MS)),
    ]
    if letter not in DIRECTION_LETTERS:
        out.append(("palm_toward_signer (back of the hand to the camera)", m.palm > PALM_TO_SIGNER))
        out.append((f"tilted more than {TILT_LIMIT:.0f} degrees from the take's usual angle", np.abs(m.tilt) > TILT_LIMIT))
    for k, state in enumerate(FINGER_STATES[letter]):
        if state == "s":
            out.append((f"{FINGER_NAMES[k]} finger bent, should be straight", m.straight[:, k] < STRAIGHT_BELOW))
        elif state == "c":
            out.append((f"{FINGER_NAMES[k]} finger out, should be curled", m.straight[:, k] > CURLED_ABOVE))
    out.extend((reason, rule(m)) for rule, reason in PAIR_RULES.get(letter, []))
    return [(reason, flags) for reason, flags in out if flags.any()]


def exclusion_rows(
    file: str, times: np.ndarray, flags: Sequence[tuple[str, np.ndarray]], gap_ms: float = 200.0
) -> list[tuple[str, int, int, str]]:
    """Merge flagged frames closer than gap_ms into ranges, listing every reason inside a range."""
    if not flags:
        return []
    any_flag = np.any([f for _, f in flags], axis=0)
    rows = []
    for start, end in ranges(times, any_flag, gap_ms):
        inside = (times >= start) & (times <= end)
        reasons = [reason for reason, f in flags if (f & inside).any()]
        rows.append((file, start, end, "; ".join(reasons)))
    return rows


def kept_share(times: np.ndarray, rows: Sequence[tuple[str, int, int, str]]) -> float:
    dropped = np.zeros(len(times), dtype=bool)
    for _, start, end, _ in rows:
        dropped |= (times >= start) & (times <= end)
    return float(1 - dropped.mean()) if len(times) else 0.0


def write_exclusions(path: Path, reviewed: set[str], rows: Sequence[tuple[str, int, int, str]]) -> None:
    """Replace every row for the reviewed files, even those now with nothing to drop, and keep the rest."""
    files = reviewed | {r[0] for r in rows}
    kept: list[list[str]] = []
    if path.exists():
        with path.open(newline="") as f:
            kept = [r for r in csv.reader(f)][1:]
        kept = [r for r in kept if r[0] not in files]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "start_ms", "end_ms", "reason"])
        writer.writerows(kept)
        writer.writerows(rows)


def summary_line(name: str, track: Tracking, p: Pose) -> str:
    def span(v: np.ndarray) -> str:
        return f"{v.min():+5.0f}..{v.max():+4.0f}"

    return (
        f"{name}: frames {track.frames}, hand {track.with_hand / track.frames:.0%}, "
        f"two+ {track.two_or_more}, dup {track.duplicates}, wrong label {track.wrong_label} | "
        f"tilt {span(p.tilt)} turn {p.turn.max():3.0f} yaw {span(p.yaw)} pitch {span(p.pitch)} "
        f"palm>0 {np.mean(p.palm > 0):.0%} size {p.size.min():.2f}..{p.size.max():.2f}"
    )


FINGER_COLOURS = ["tab:red", "tab:orange", "tab:green", "tab:blue", "tab:purple"]


def draw(clean: np.ndarray, name: str, p: Pose, chosen: Sequence[int], out: Path, per_row: int = 7) -> None:
    """The clean frame first, then the picked frames; each panel is a front view over a side view."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = [("clean take", clean)] + [
        (
            f"{p.times[i] / 1000:.1f}s tilt {p.tilt[i]:+.0f} turn {p.turn[i]:.0f}\n"
            f"size {p.size[i]:.2f}{' palm to signer' if p.palm[i] > 0 else ''}"
            f"{' LEFT LABEL' if p.labels[i] == 0 else ''}",
            p.points[i],
        )
        for i in chosen
    ]
    rows = -(-len(frames) // per_row)
    figure, axes = plt.subplots(2 * rows, per_row, figsize=(2.6 * per_row, 4.4 * rows), height_ratios=[3, 1.6] * rows)
    for axis in axes.flat:
        axis.axis("off")
    for k, (title, hand) in enumerate(frames):
        hand = hand - hand[0]
        row, column = divmod(k, per_row)
        for view, (a, b) in enumerate(((0, 1), (2, 1))):
            axis = axes[2 * row + view, column]
            for chain, colour in zip(FINGERS, FINGER_COLOURS):
                axis.plot(hand[chain, a], hand[chain, b], color=colour, linewidth=2.2)
                axis.scatter(hand[chain[-1], a], hand[chain[-1], b], s=14, color=colour, zorder=3)
            axis.plot(hand[[5, 9, 13, 17], a], hand[[5, 9, 13, 17], b], color="0.6", linewidth=1)
            axis.scatter(hand[0, a], hand[0, b], s=24, color="black", zorder=3)
            axis.set_aspect("equal", adjustable="datalim")
            axis.invert_yaxis()
            if view == 0:
                axis.set_title(title, fontsize=9)
    figure.suptitle(f"{name}  (thumb red, index orange, middle green, ring blue, pinky purple; side view below)", fontsize=10)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=80)
    plt.close(figure)


def picks_for(p: Pose, panels: int) -> list[int]:
    """Evenly spaced frames plus the most extreme tilts, turn and sizes, in time order."""
    even = np.linspace(0, len(p.times) - 1, panels).round().astype(int).tolist()
    extreme = [p.tilt.argmin(), p.tilt.argmax(), p.turn.argmax(), p.size.argmin(), p.size.argmax()]
    return sorted(set(even) | {int(i) for i in extreme})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("takes", nargs="+", type=Path)
    parser.add_argument("--clean", type=Path, default=Path("~/Datasets/own-recordings"))
    parser.add_argument("--settle-ms", type=float, default=1500.0, help="skipped at the start of clean takes")
    parser.add_argument("--snapshots", type=Path, help="folder for one image per take (keep out of the repo)")
    parser.add_argument("--panels", type=int, default=14)
    parser.add_argument("--exclusions", type=Path, help="exclusions.csv to update with these takes' rows")
    args = parser.parse_args(argv)

    all_rows: list[tuple[str, int, int, str]] = []
    reviewed: set[str] = set()
    for path in sorted(p.expanduser() for p in args.takes):
        match = NAME.fullmatch(path.name)
        if match is None:
            print(f"skipped {path.name}: not a letter take")
            continue
        person, letter = match[1], match[2]
        reviewed.add(path.name)
        points, times, labels = prepared(path)
        clean = clean_take(args.clean.expanduser(), person, letter)
        clean_points = prepared(clean, args.settle_ms)[0] if clean is not None and clean != path else points
        p = pose(points, times, labels, reference(clean_points))
        recording = json.loads(path.read_text())
        smaller = smaller_pick(recording)[label_counts(recording) != -1]
        rows = exclusion_rows(path.name, times, rule_flags(letter, measures(points, times, labels, smaller)))
        all_rows.extend(rows)
        print(summary_line(path.name, tracking(recording), p) + f" | kept {kept_share(times, rows):.0%}")
        for _, start, end, reason in rows:
            print(f"    drop {start / 1000:5.2f}-{end / 1000:5.2f}s  {reason}")
        if args.snapshots:
            out = args.snapshots.expanduser() / f"{path.stem}.png"
            draw(clean_points[len(clean_points) // 2], path.name, p, picks_for(p, args.panels), out)
    if args.exclusions:
        write_exclusions(args.exclusions.expanduser(), reviewed, all_rows)
        print(f"wrote {len(all_rows)} rows to {args.exclusions}")


if __name__ == "__main__":
    main()
