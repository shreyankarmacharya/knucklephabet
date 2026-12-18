import math

import numpy as np
import pytest

from margins import edit_flags, flag_letters, removed, score_letters, span_margins, swapped, threshold_for_rate

_ = 0
A, B, C = 1, 2, 3
LETTERS = [A, B, C]


def log_probs_from(rows: list[list[float]]) -> np.ndarray:
    probs = np.array(rows, dtype=np.float64)
    return np.log(probs / probs.sum(axis=1, keepdims=True))


def test_span_margins_by_hand() -> None:
    #            _    A    B    C
    lp = log_probs_from([
        [0.1, 0.6, 0.2, 0.1],
        [0.1, 0.3, 0.1, 0.5],
    ])
    mean, best = span_margins(lp, 0, 2, A, LETTERS)
    # Averages: B (log .2 + log .1) / 2, C (log .1 + log .5) / 2; C is the higher one.
    assert mean.rival == C
    assert mean.value == pytest.approx((math.log(0.6) + math.log(0.3)) / 2 - (math.log(0.1) + math.log(0.5)) / 2)
    # Frame 0: A against B is log(.6/.2); frame 1: A against C is log(.3/.5). Frame 0 wins.
    assert best.rival == B
    assert best.value == pytest.approx(math.log(3))


def test_blank_is_never_a_rival_unless_asked() -> None:
    lp = log_probs_from([[0.7, 0.2, 0.05, 0.05]])
    mean, best = span_margins(lp, 0, 1, A, LETTERS)
    assert mean.rival == best.rival == B
    assert best.value == pytest.approx(math.log(0.2 / 0.05))
    _mean, with_blank = span_margins(lp, 0, 1, A, [*LETTERS, _])
    assert with_blank.rival == _
    assert with_blank.value == pytest.approx(math.log(0.2 / 0.7))


def test_the_target_is_not_its_own_rival() -> None:
    lp = log_probs_from([[0.1, 0.1, 0.7, 0.1]])
    mean, _best = span_margins(lp, 0, 1, B, LETTERS)
    assert mean.rival in (A, C)
    assert mean.value == pytest.approx(math.log(7))


def test_score_letters_flags_the_letter_that_looks_like_something_else() -> None:
    # The clip shows A, then C. Fitting the target A B puts B on the C frame.
    lp = log_probs_from([
        [0.05, 0.85, 0.05, 0.05],
        [0.80, 0.10, 0.05, 0.05],
        [0.05, 0.05, 0.10, 0.80],
        [0.80, 0.05, 0.05, 0.10],
    ])
    scores = score_letters(lp, [A, B], LETTERS)
    assert scores is not None
    assert scores[0].best.value > 0
    assert scores[1].best.value < 0 and scores[1].best.rival == C
    assert scores[0].best_with_blank is None and scores[1].best_with_blank is None


def test_score_letters_measures_doubles_against_blank() -> None:
    # A held once, then blank where the second A should be.
    lp = log_probs_from([
        [0.05, 0.85, 0.05, 0.05],
        [0.80, 0.10, 0.05, 0.05],
        [0.60, 0.30, 0.05, 0.05],
    ])
    scores = score_letters(lp, [A, A], LETTERS)
    assert scores is not None
    second = scores[1]
    assert second.best.value > 0  # letters only: A still beats B and C
    assert second.best_with_blank is not None and second.best_with_blank.value < 0


def test_score_letters_too_short() -> None:
    assert score_letters(log_probs_from([[0.5, 0.5, 0.0001, 0.0001]]), [A, A], LETTERS) is None


@pytest.mark.parametrize(
    ("decoded", "target", "flags"),
    [
        ([A, B, C], [A, B, C], [False, False, False]),
        ([A, C, C], [A, B, C], [False, True, False]),  # substituted
        ([A, C], [A, B, C], [False, True, False]),  # dropped
        ([A, C, B, C], [A, B, C], [False, True, False]),  # extra C after A flags the B after it
        ([A, B, C, C], [A, B, C], [False, False, True]),  # extra at the end flags the last letter
        ([], [A, B], [True, True]),
    ],
)
def test_edit_flags(decoded: list[int], target: list[int], flags: list[bool]) -> None:
    assert edit_flags(decoded, target) == flags


def test_edit_flags_marks_exactly_the_edit_distance_on_substitutions() -> None:
    rng = np.random.default_rng(0)
    for _trial in range(50):
        target = list(rng.integers(1, 6, size=int(rng.integers(1, 8))))
        decoded = [t if rng.random() < 0.7 else int(rng.integers(1, 6)) for t in target]
        mismatches = sum(t != d for t, d in zip(target, decoded))
        # With the same length, the cheapest alignment never costs more than the substitutions.
        assert sum(edit_flags(decoded, target)) <= mismatches


def test_threshold_for_rate() -> None:
    margins = [float(m) for m in range(10)]  # 0 to 9
    threshold = threshold_for_rate(margins, 0.1)
    assert sum(m < threshold for m in margins) == 1
    assert threshold_for_rate(margins, 0.0) == 0.0
    assert threshold_for_rate(margins, 1.0) == math.inf
    with pytest.raises(ValueError):
        threshold_for_rate([], 0.1)


def test_threshold_with_ties_stays_under_the_rate() -> None:
    margins = [0.0, 0.0, 0.0, 1.0, 2.0]
    threshold = threshold_for_rate(margins, 0.4)
    assert sum(m < threshold for m in margins) <= 2


def test_swapped_and_removed() -> None:
    assert swapped([A, B, C], 1, C) == [A, C, C]
    with pytest.raises(ValueError):
        swapped([A, B, C], 1, B)
    assert removed([A, B, C], 1) == ([A, C], [0, 1])
    assert removed([A, B, C], 0) == ([B, C], [0])
    assert removed([A, B, C], 2) == ([A, B], [1])


def test_flag_letters_uses_the_mean_margin_strictly_below_the_threshold() -> None:
    lp = log_probs_from([[0.1, 0.6, 0.2, 0.1], [0.1, 0.1, 0.2, 0.6]])
    scores = score_letters(lp, [A, B], LETTERS)
    assert scores is not None
    a, b = scores[0].mean.value, scores[1].mean.value
    assert flag_letters(scores, threshold=0.0) == [False, True]
    assert flag_letters(scores, threshold=b) == [False, False]
    assert flag_letters(scores, threshold=a + 1) == [True, True]


def test_removal_check_reads_unchanged_letters_on_the_true_word() -> None:
    # The swap check runs first; its scores belong to the swapped word and must not leak into the removal check.
    from margins_report import Validation, margin_dict, score_clip

    target = [A, B, C, A, B]
    checked = 0
    for seed in range(12):
        lp = log_probs_from(np.random.default_rng(seed).random((60, 4)).tolist())
        out = Validation()
        score_clip(lp, target, 1, True, LETTERS, np.random.default_rng(seed), out)
        true = score_letters(lp, target, LETTERS)
        assert true is not None
        for removal in out.removals:
            for p, margins in removal.unchanged:
                assert margins == margin_dict(true[p]), seed
                checked += 1
    assert checked
