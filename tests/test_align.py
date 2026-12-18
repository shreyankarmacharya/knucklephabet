import itertools

import numpy as np
import pytest
import torch
import torchaudio.functional as torchaudio_f

from align import Alignment, force_align, frames_needed
from decode import greedy_collapse

_ = 0
A, B, C = 1, 2, 3


def log_probs_from(rows: list[list[float]]) -> np.ndarray:
    probs = np.array(rows, dtype=np.float64)
    return np.log(probs / probs.sum(axis=1, keepdims=True))


def random_log_probs(rng: np.random.Generator, frames: int, classes: int) -> np.ndarray:
    logits = rng.normal(size=(frames, classes)) * 3
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def brute_force(log_probs: np.ndarray, target: list[int]) -> tuple[list[int], float]:
    """Try every possible path and keep the best one that collapses to the target."""
    frames, classes = log_probs.shape
    best_path, best_score = None, -np.inf
    for path in itertools.product(range(classes), repeat=frames):
        if greedy_collapse(path) != target:
            continue
        score = float(sum(log_probs[t, c] for t, c in enumerate(path)))
        if score > best_score:
            best_path, best_score = list(path), score
    assert best_path is not None
    return best_path, best_score


def check_spans(alignment: Alignment, target: list[int]) -> None:
    assert len(alignment.spans) == len(target)
    previous_end = 0
    for (start, end), letter in zip(alignment.spans, target):
        assert previous_end <= start < end
        assert all(alignment.path[t] == letter for t in range(start, end))
        previous_end = end


def test_follows_the_obvious_path() -> None:
    #            blank   A    B
    rows = [[0.1, 0.8, 0.1],
            [0.1, 0.8, 0.1],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8]]
    alignment = force_align(log_probs_from(rows), [A, B])
    assert alignment is not None
    assert alignment.path == [A, A, _, B]
    assert alignment.spans == [(0, 2), (3, 4)]
    assert alignment.score == pytest.approx(np.log(0.8) * 4)


def test_target_overrides_what_the_model_prefers() -> None:
    # The model says A everywhere, but we ask for B then A: the first frame has to be B.
    rows = [[0.1, 0.8, 0.1]] * 3
    alignment = force_align(log_probs_from(rows), [B, A])
    assert alignment is not None
    assert alignment.path == [B, A, A]
    assert alignment.spans == [(0, 1), (1, 3)]


def test_doubled_letter_gets_a_blank_between() -> None:
    # The model never wants blank, yet AA needs one to keep the two A's apart.
    rows = [[0.01, 0.98, 0.01]] * 3
    alignment = force_align(log_probs_from(rows), [A, A])
    assert alignment is not None
    assert alignment.path == [A, _, A]
    assert alignment.spans == [(0, 1), (2, 3)]


def test_different_letters_may_skip_the_blank() -> None:
    rows = [[0.01, 0.98, 0.01], [0.01, 0.01, 0.98]]
    alignment = force_align(log_probs_from(rows), [A, B])
    assert alignment is not None
    assert alignment.path == [A, B]


@pytest.mark.parametrize(
    ("target", "frames"),
    [([A, B, C], 2), ([A, A], 1), ([A, A], 0), ([A, B, B, C], 4), ([A], 0)],
)
def test_too_short_clip_gives_none(target: list[int], frames: int) -> None:
    assert force_align(np.zeros((frames, 4)), target) is None


def test_frames_needed_counts_doubles() -> None:
    assert frames_needed([]) == 0
    assert frames_needed([A, B, C]) == 3
    assert frames_needed([A, B, B, C]) == 5  # like "book": b, o, blank, o, k
    assert frames_needed([B, A, A, B, B]) == 7


def test_exactly_long_enough_clip_works() -> None:
    alignment = force_align(np.zeros((5, 4)), [A, B, B, C])
    assert alignment is not None
    assert alignment.path == [A, B, _, B, C]


def test_empty_target_is_all_blank() -> None:
    alignment = force_align(np.zeros((3, 4)), [])
    assert alignment is not None
    assert alignment.path == [_, _, _]
    assert alignment.spans == []


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force_on_tiny_cases(seed: int) -> None:
    rng = np.random.default_rng(seed)
    frames = int(rng.integers(1, 7))
    target = [int(x) for x in rng.integers(1, 4, size=int(rng.integers(1, 4)))]
    log_probs = random_log_probs(rng, frames, 4)
    alignment = force_align(log_probs, target)
    if frames < frames_needed(target):
        assert alignment is None
        return
    assert alignment is not None
    path, score = brute_force(log_probs, target)
    assert alignment.path == path
    assert alignment.score == pytest.approx(score)
    check_spans(alignment, target)


@pytest.mark.parametrize("seed", range(40))
def test_matches_torchaudio(seed: int) -> None:
    rng = np.random.default_rng(seed)
    classes = 59
    target = [int(x) for x in rng.integers(1, 6, size=int(rng.integers(1, 8)))]  # few letters, so doubles happen
    frames = frames_needed(target) + int(rng.integers(0, 40))
    log_probs = random_log_probs(rng, frames, classes)
    alignment = force_align(log_probs, target)
    assert alignment is not None
    labels, scores = torchaudio_f.forced_align(
        torch.from_numpy(log_probs).float().unsqueeze(0), torch.tensor([target], dtype=torch.int32), blank=_
    )
    assert alignment.path == labels[0].tolist()
    assert alignment.score == pytest.approx(scores[0].sum().item(), abs=1e-3)
    check_spans(alignment, target)
