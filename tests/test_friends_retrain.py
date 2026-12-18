"""Made-up takes and numbers only: nothing here trains on, reads or scores real recordings."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import friends_retrain as fr
import lab.training
from features import SHAPE
from friends_retrain import Measures, checks, new_person_cells, readiness_problems, self_check_problems, ship_allowed
from lab.asl_hg_photos import Photos
from lab.friends import DECISION_FAIL, DECISION_PASS, check_own_codes, first_takes, friend_folds, left_out, take_names, training_takes
from lab.takes import TakeReading
from lab.training import LETTERS, OtherSigners, Settings, Take


def take(person: str, letter: str, round: int = 1, stamp: str = "20261210-120000", frames: int = 4) -> Take:
    return Take(person, LETTERS.index(letter), np.zeros((frames, SHAPE), np.float32), round, stamp)


def test_friends_are_folded_by_code_number_not_by_name() -> None:
    folds = friend_folds(["p12", "p7", "p8", "p11", "p5", "p10", "p13"])
    assert folds == {"p5": 0, "p7": 1, "p8": 2, "p10": 3, "p11": 4, "p12": 0, "p13": 1}


def test_first_takes_keep_the_earliest_stamp_of_each_letter() -> None:
    late_c = take("p7", "c", 2, "20261210-130000")
    early_c = take("p7", "c", 1, "20261210-120000")
    a = take("p7", "a", 1, "20261210-140000")
    other = take("p8", "c", 1, "20261210-150000")
    chosen = first_takes([late_c, a, early_c, other])
    assert [c is t for c, t in zip(chosen, [a, early_c, other])] == [True, True, True]


def test_take_names_never_open_a_file(tmp_path: Path) -> None:
    for name in ("p6_letter_c_20261210-120500.json", "p6_letter_c_20261210-120000.json", "p6_letter_j_20261210-120000.json"):
        (tmp_path / name).write_text("not json: opening this would fail")
    names = take_names(tmp_path)
    assert [(n.person, LETTERS[n.letter], n.stamp) for n in names] == [
        ("p6", "c", "20261210-120000"),
        ("p6", "c", "20261210-120500"),
    ]
    assert [n.stamp for n in first_takes(names)] == ["20261210-120000"]


@pytest.mark.parametrize("code", ["p4", "p6", "p9", "p15", "p2"])
def test_own_recordings_may_hold_only_p1_p3_and_training_friends(code: str) -> None:
    check_own_codes(["p1", "p3", "p7", "p12"])
    with pytest.raises(SystemExit):
        check_own_codes(["p1", "p3", code])


def own_and_friends() -> list[Take]:
    takes = [take("p1", "a", r) for r in (0, 1, 2)] + [take("p3", "a")]
    return takes + [take(code, "a") for code in ("p5", "p7", "p8", "p10", "p11", "p12")]


def who(takes: list[Take]) -> list[tuple[str, int]]:
    return [(t.person, t.round) for t in takes]


def test_training_takes_follow_the_fold_table() -> None:
    takes = own_and_friends()
    assert left_out(takes, 0) == ["p5", "p12"]
    assert left_out(takes, 4) == ["p11"]
    # Fold 0: p1 round 0 held out; the baseline never trains on a friend code.
    assert who(training_takes(takes, "baseline", 0)) == [("p1", 1), ("p1", 2), ("p3", 1)]
    assert who(training_takes(takes, "candidate", 0)) == [
        ("p1", 1), ("p1", 2), ("p3", 1), ("p7", 1), ("p8", 1), ("p10", 1), ("p11", 1)
    ]
    # Fold 3: all of p3 held out, friend 3 (p10) left out.
    assert [t.person for t in training_takes(takes, "candidate", 3)] == ["p1", "p1", "p1", "p5", "p7", "p8", "p11", "p12"]
    # Fold 4: no own data held out, friend 4 (p11) left out.
    assert [t.person for t in training_takes(takes, "candidate", 4)] == ["p1", "p1", "p1", "p3", "p5", "p7", "p8", "p10", "p12"]
    # Everything: baseline p1 and p3 only; candidate every friend too.
    assert [t.person for t in training_takes(takes, "baseline", None)] == ["p1", "p1", "p1", "p3"]
    assert len(training_takes(takes, "candidate", None)) == len(takes)


def test_the_mined_sample_grows_with_the_friends_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    quotas: list[np.ndarray] = []
    real = lab.training.epoch_sample

    def spy(labels: np.ndarray, quota: np.ndarray, upsample: bool, rng: np.random.Generator) -> np.ndarray:
        quotas.append(quota.copy())
        return real(labels, quota, upsample, rng)

    monkeypatch.setattr(lab.training, "epoch_sample", spy)
    rng = np.random.default_rng(0)
    mined_y = np.repeat(np.arange(len(LETTERS)), 20)
    others = OtherSigners(rng.normal(size=(len(mined_y), SHAPE)).astype(np.float32), mined_y, mined_y % 5)
    n = 6
    photos = Photos(
        rng.normal(size=(n, SHAPE)).astype(np.float32), np.arange(n), np.array(["P1"] * n),
        np.array(["P1"] * n), np.arange(n), np.ones(n, bool), np.zeros(n, bool), {"P1": "right"},
    )
    takes = [take("p1", "a", 1, frames=4), take("p12", "a", 1, frames=6)]
    settings = Settings(epochs=1)
    fr.fit_takes(training_takes(takes, "baseline", None), others, photos, settings)
    fr.fit_takes(training_takes(takes, "candidate", None), others, photos, settings)
    # Half of each letter's rows are own frames: 4 then 4 + 6; the ASL-HG rows do not count.
    assert quotas[0][0] == 4 and quotas[1][0] == 10


def measures(new: float = 0.80, held: float = 0.80, p6: float = 0.85, p4: float = 0.75, gap: float = 0.0) -> Measures:
    """Made-up values, one per seed: `gap` is half the seed spread around each value."""

    def seeds(v: float) -> list[float]:
        return [v - gap, v, v + gap]

    return Measures(
        seeds(new), seeds(held), {"p6": seeds(p6), "p4": seeds(p4)}, seeds(0.70), seeds(0.90), seeds(0.92),
        np.full((3, len(LETTERS)), 0.9), seeds(0.85), seeds(0.88),
    )


def passed(base: Measures, cand: Measures, tests: bool = True) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for c in checks(base, cand, tests):
        out[c.name] = out.get(c.name, True) and c.passed
    return out


def test_every_check_passes_on_a_clear_gain() -> None:
    result = passed(measures(gap=0.002), measures(new=0.83, gap=0.002))
    assert all(result.values()) and len(checks(measures(), measures(), True)) == 11


def test_check_1_needs_more_than_the_spread_and_at_least_one_point() -> None:
    name = "1. New webcam people, mean over people of the per-letter mean per frame (must gain)"
    # No spread: a 0.9 point gain is below the 1.0 point floor, 1.01 points is above it.
    assert not passed(measures(), measures(new=0.809))[name]
    assert passed(measures(), measures(new=0.8101))[name]
    # 1.5 points against a spread of 2.0 points.
    assert not passed(measures(gap=0.01), measures(new=0.815))[name]
    assert passed(measures(gap=0.005), measures(new=0.815))[name]


def test_check_2_fails_on_a_two_point_loss_for_one_held_out_person() -> None:
    base = measures()
    assert not passed(base, measures(new=0.85, p4=0.73))["2. Held-out stranger p4, per-letter mean per frame"]
    assert passed(base, measures(new=0.85, p4=0.7501 - 0.019))["2. Held-out stranger p4, per-letter mean per frame"]
    # The mean over held-out people may fall by its spread (2 points here), not more.
    assert passed(measures(gap=0.01), measures(new=0.85, held=0.781))["2. Held-out strangers, mean over people"]
    assert not passed(measures(gap=0.01), measures(new=0.85, held=0.779))["2. Held-out strangers, mean over people"]


def test_check_4_fails_when_one_p1_letter_falls_more_than_10_points() -> None:
    base = measures()
    cand = replace(measures(new=0.85), p1_letters=np.full((3, len(LETTERS)), 0.9))
    cand.p1_letters[:, LETTERS.index("c")] = 0.799
    names = [c.name for c in checks(base, cand, True) if not c.passed]
    assert names == ["4. p1 worst letter (C), per frame"]
    cand.p1_letters[:, LETTERS.index("c")] = 0.81
    assert all(c.passed for c in checks(base, cand, True))


def test_checks_3_5_and_6_allow_the_spread_and_need_the_tests() -> None:
    base, cand = measures(gap=0.01), measures(new=0.85, gap=0.01)
    cand.strangers = [v - 0.021 for v in base.strangers]
    cand.p3_smoothed = [v - 0.019 for v in base.p3_smoothed]
    result = passed(base, cand, tests=False)
    assert not result["3. Stranger proxy (mined signer groups), per-letter mean"]
    assert result["5. p3 held out, smoothed"]
    assert not result["6. Python tests pass"]


def test_ship_refuses_unless_the_report_passed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: object) -> None:
        raise AssertionError("trained although a check failed")

    monkeypatch.setattr(fr, "train_everything", never)
    monkeypatch.setattr(fr, "load_data", never)
    monkeypatch.setattr(fr, "RESULTS", tmp_path / "friends-retrain.md")
    with pytest.raises(SystemExit):
        fr.ship()
    fr.RESULTS.write_text(f"| 1. x | 80.0% | 85.0% | | no |\n\n{DECISION_FAIL}\n")
    with pytest.raises(SystemExit):
        fr.ship()
    assert not ship_allowed(f"{DECISION_PASS}\n{DECISION_FAIL}\n")
    assert ship_allowed(f"text\n\n{DECISION_PASS}\n")


def reading(letter: str, predicted: list[str], smoothed: list[str]) -> TakeReading:
    return TakeReading(
        LETTERS.index(letter), np.array([LETTERS.index(c) for c in predicted]), np.array([LETTERS.index(c) for c in smoothed])
    )


def test_self_check_compares_with_the_new_person_row(tmp_path: Path) -> None:
    readings = [reading("a", ["a", "a", "b", "a"], ["a"] * 4), reading("b", ["b", "c"], ["c", "c"])]
    # 4 of 6 per frame, 4 of 6 smoothed, per-letter means 62.5% and 50.0%.
    assert new_person_cells(readings) == ["66.7% (4/6)", "66.7% (4/6)", "62.5%", "50.0%"]
    page = tmp_path / "p4-new-person.md"
    page.write_text(
        "| Model | Per frame | Smoothed | Per-letter mean (per frame) | Per-letter mean (smoothed) |\n"
        "|---|---|---|---|---|\n"
        "| before ASL-HG (preregistered) | 1.0% (1/6) | 1.0% (1/6) | 1.0% | 1.0% |\n"
        "| ASL-HG, shipped | 66.7% (4/6) | 66.7% (4/6) | 62.5% | 50.0% |\n"
    )
    assert self_check_problems({"p4": readings}, {"p4": page}) == []
    page.write_text(page.read_text().replace("| 62.5% | 50.0% |", "| 62.4% | 50.0% |"))
    assert len(self_check_problems({"p4": readings}, {"p4": page})) == 1
    assert self_check_problems({}, {"p4": page}) == ["p4 has no takes in the held-out folder"]


def test_the_run_needs_a_friend_with_12_letters_and_their_committed_result(tmp_path: Path) -> None:
    short = [take("p1", "a")] + [take("p7", letter) for letter in LETTERS[:11]]
    problems = readiness_problems(short, [], root=tmp_path)
    assert "no training friend has 12 or more letters" in problems
    assert any("results/p7-new-person.md" in p for p in problems)
    enough = [take("p7", letter) for letter in LETTERS[:12]]
    assert not any("12 or more" in p for p in readiness_problems(enough, [], root=tmp_path))


def test_report_reads_a_complete_made_up_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import Counter

    from friends_retrain import report
    from lab.friends import EverythingResult, FoldResult, all_jobs
    from lab.training import Scores

    monkeypatch.setattr(fr, "SELF_CHECK", tmp_path / "self-check.txt")
    groups = np.repeat(np.arange(5), 4)
    others = OtherSigners(np.zeros((20, SHAPE), np.float32), np.arange(20) % 3, groups)

    def scores(right: int) -> Scores:
        return Scores(10, right, right, Counter({(0, 1): 10 - right}), Counter({0: 10}))

    raw: dict[fr.Job, fr.Result] = {}
    for kind, seed, fold in all_jobs():
        good = kind == "candidate"
        hit = ["a", "a", "a", "a"] if good else ["a", "a", "a", "b"]
        people = {"p6": [reading("a", hit, hit), reading("c", ["c", "e"], ["c", "c"])], "p4": [reading("a", hit, hit)]}
        if fold is None:
            raw[kind, seed, fold] = EverythingResult(people)
            continue
        rows = np.flatnonzero(groups == fold)
        friends = {"p12": [reading("b", hit, hit)]} if fold == 0 else {}
        own = scores(9) if fold < 4 else None
        raw[kind, seed, fold] = FoldResult(friends, rows, others.letters[rows], own, ["p1 round 0", "p1 round 1", "p1 round 2", "p3", "none"][fold])
    text = report(raw, [take("p12", "b")], others, tests_passed=True)
    assert DECISION_PASS in text.splitlines()
    assert "| p12 | training friend, fold 0 | 1 | B |" in text
    assert "| p6 | held-out stranger | - | AC |" in text
    # p6's per-letter mean without C is A alone: 75% for the baseline, 100% for the candidate.
    assert "without C, O and E: baseline 75.0%, candidate 100.0%" in text
    del raw["candidate", 2, 4]
    with pytest.raises(SystemExit):
        report(raw, [take("p12", "b")], others, tests_passed=True)


def test_onnx_self_check_agrees_exactly_with_new_person(tmp_path: Path) -> None:
    import hashlib

    import torch

    import new_person
    from friends_retrain import onnx_self_check
    from lab.friends import exported
    from lab.training import LetterMLP, load_takes
    from test_train_letters import write_take

    torch.manual_seed(0)
    model = LetterMLP().eval()
    data = tmp_path / "data"
    for letter in "abc":
        write_take(data, f"p4_letter_{letter}_20261210-12000{LETTERS.index(letter)}.json")
    shipped = exported(model, tmp_path)
    page = tmp_path / "p4-new-person.md"
    new_person.main(["--person", "p4", "--model", f"ASL-HG, shipped={shipped}", "--data", str(data), "--out", str(page)])
    sha, problems = onnx_self_check(model, {"p4": load_takes(data)}, {"p4": page})
    assert problems == []
    assert sha == hashlib.sha1(shipped.read_bytes()).hexdigest()
    page.write_text(page.read_text().replace("| ASL-HG, shipped |", "| ASL-HG, shipped | 0.0% (0/1) |"))
    assert len(onnx_self_check(model, {"p4": load_takes(data)}, {"p4": page})[1]) == 1
