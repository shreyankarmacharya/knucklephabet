"""Made-up takes, photos and numbers only: nothing here trains on, reads or scores real data."""

import hashlib
import subprocess
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

import asl_hands_retrain as ah
import lab.friends as fr
import lab.training
from asl_hands_retrain import (
    ASL_HG_SHA1,
    DECISION_FAIL,
    DECISION_PASS,
    Context,
    DropList,
    EverythingResult,
    FoldResult,
    Measures,
    agreement_problems,
    all_jobs,
    baseline_line,
    candidate_extra,
    checks,
    collect,
    data_problems,
    friends_decision,
    hands_folds,
    hands_people,
    hands_rows,
    measures,
    own_training,
    parse_drop_list,
    readiness_problems,
    report,
    scored_friends,
    ship_allowed,
    with_letter_rule,
)
from features import SHAPE
from lab.asl_hg_photos import Photos
from lab.takes import TakeReading
from lab.training import LETTERS, OtherSigners, Scores, Settings, Take

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = [f"H{n:02d}" for n in range(16)]
FRIENDS_SHA = "f" * 40


def take(person: str, letter: str, round: int = 1, stamp: str = "20261210-120000", frames: int = 4) -> Take:
    return Take(person, LETTERS.index(letter), np.zeros((frames, SHAPE), np.float32), round, stamp)


def k(letter: str) -> int:
    return LETTERS.index(letter)


# ---------- ASL Hands people, folds and the drop list ----------


def test_folder_8_is_skipped_and_the_rest_fold_by_folder_order() -> None:
    shuffled = [FOLDERS[i] for i in (15, 2, 10, 8, 0, 1, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14)]
    people = hands_people(shuffled)
    assert len(people) == 15 and "H08" not in people
    assert people[:9] == ["H00", "H01", "H02", "H03", "H04", "H05", "H06", "H07", "H09"]
    folds = hands_folds(shuffled)
    assert folds["H07"] == 2 and folds["H09"] == 3 and folds["H10"] == 4 and folds["H15"] == 4
    assert Counter(folds.values()) == {0: 3, 1: 3, 2: 3, 3: 3, 4: 3}


def test_hands_rows_leave_out_folder_8_and_both_kinds_of_drop() -> None:
    person = np.array(["H00", "H08", "H03", "H03", "H09", "H09", "H15"])
    letters = np.array([k("a"), k("a"), k("g"), k("b"), k("g"), k("n"), k("n")])
    features = np.arange(len(person) * SHAPE, dtype=np.float32).reshape(len(person), SHAPE)
    drops = DropList(frozenset({("H03", k("g"))}), frozenset({k("n")}))
    rows = hands_rows(features, letters, person, FOLDERS, drops)
    assert rows.person.tolist() == ["H00", "H03", "H09"]
    assert [LETTERS[x] for x in rows.letters] == ["a", "b", "g"]
    assert rows.fold.tolist() == [0, 3, 3]
    assert rows.features[1, 0] == 3 * SHAPE
    nothing = hands_rows(features, letters, person, FOLDERS, DropList())
    assert nothing.person.tolist() == ["H00", "H03", "H03", "H09", "H09", "H15"]


def test_the_committed_sign_check_drops_nothing() -> None:
    assert parse_drop_list((ROOT / "docs" / "asl-hands-sign-check.md").read_text()) == DropList()


def section(*lines: str) -> str:
    return "# Sign check\n\n## Verdicts\n\n- H01 A wrong elsewhere\n\n## Drop list\n\n" + "\n".join(lines) + "\n\n## Caveats\n\n- H02 B\n"


def test_drop_list_reads_both_kinds_and_only_its_own_section() -> None:
    drops = parse_drop_list(section("Two drops:", "", "- H03 G", "- H12 T", "- N for everyone"))
    assert drops == DropList(frozenset({("H03", k("g")), ("H12", k("t"))}), frozenset({k("n")}))
    assert parse_drop_list(section("**None.** Nothing was judged wrong.")) == DropList()


@pytest.mark.parametrize(
    "lines",
    [
        ("Nothing to say.",),
        (),
        ("**None.**", "- H03 G"),
        ("- H03 J",),
        ("- H3 G",),
        ("- G for some",),
        ("- Z for everyone",),
    ],
)
def test_drop_list_refuses_what_it_cannot_read(lines: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit):
        parse_drop_list(section(*lines))
    with pytest.raises(SystemExit):
        parse_drop_list("# no drop list section\n")


def test_a_letter_wrong_for_half_of_the_people_is_dropped_for_everyone() -> None:
    people = hands_people(FOLDERS)  # 15 people: at least 8 needed
    seven = DropList(frozenset((p, k("t")) for p in people[:7]))
    assert with_letter_rule(seven, people).letters == frozenset()
    eight = DropList(frozenset((p, k("t")) for p in people[:8]) | {("H01", k("a"))})
    assert with_letter_rule(eight, people).letters == frozenset({k("t")})
    assert with_letter_rule(DropList(letters=frozenset({k("g")})), people).letters == frozenset({k("g")})
    assert with_letter_rule(DropList(), people) == DropList()
    with pytest.raises(SystemExit):
        with_letter_rule(DropList(frozenset({("H08", k("a"))})), people)


# ---------- friends under both baselines ----------


def own_and_friends() -> list[Take]:
    takes = [take("p1", "a", r) for r in (0, 1, 2)] + [take("p3", "a")]
    return takes + [take(code, "a") for code in ("p5", "p7", "p8", "p10", "p11", "p12")]


def who(takes: list[Take]) -> list[str]:
    return [t.person for t in takes]


def test_under_the_asl_hg_recipe_no_model_trains_on_a_friend_and_every_fold_reads_them_all() -> None:
    takes = own_and_friends()
    assert who(own_training(takes, "asl-hg", 0)) == ["p1", "p1", "p3"]
    assert who(own_training(takes, "asl-hg", 3)) == ["p1", "p1", "p1"]
    assert who(own_training(takes, "asl-hg", None)) == ["p1", "p1", "p1", "p3"]
    for fold in range(5):
        assert scored_friends(takes, "asl-hg", fold) == ["p5", "p7", "p8", "p10", "p11", "p12"]


def test_under_the_friends_recipe_each_friend_is_left_out_of_both_models_in_their_fold() -> None:
    takes = own_and_friends()
    assert scored_friends(takes, "friends", 0) == ["p5", "p12"]
    assert scored_friends(takes, "friends", 4) == ["p11"]
    assert who(own_training(takes, "friends", 0)) == ["p1", "p1", "p3", "p7", "p8", "p10", "p11"]
    assert who(own_training(takes, "friends", 3)) == ["p1", "p1", "p1", "p5", "p7", "p8", "p11", "p12"]
    assert len(own_training(takes, "friends", None)) == len(takes)


def test_the_run_needs_a_friend_and_keeps_p7s_x_out() -> None:
    assert data_problems([take("p1", "a")]) == ["no training friend has takes in own-recordings"]
    assert data_problems([take("p1", "a"), take("p7", "a")]) == []
    assert len(data_problems([take("p1", "a"), take("p7", "x")])) == 1


def photos(n: int, rng: np.random.Generator) -> Photos:
    return Photos(
        rng.normal(size=(n, SHAPE)).astype(np.float32), np.arange(n) % len(LETTERS), np.array(["P1"] * n),
        np.array(["P1"] * n), np.arange(n), np.ones(n, bool), np.zeros(n, bool), {"P1": "right"},
    )


def tiny_data(rng: np.random.Generator) -> ah.Data:
    mined_y = np.repeat(np.arange(len(LETTERS)), 20)
    others = OtherSigners(rng.normal(size=(len(mined_y), SHAPE)).astype(np.float32), mined_y, mined_y % 5)
    person = np.array(["H00", "H01", "H02", "H03", "H04", "H05"])
    hands = hands_rows(rng.normal(size=(6, SHAPE)).astype(np.float32), np.arange(6), person, FOLDERS, DropList())
    takes = [take("p1", "a", 0, frames=4), take("p1", "b", 1, frames=3), take("p12", "a", 1, frames=6)]
    return ah.Data(takes, others, photos(5, rng), hands, {})


def test_candidate_adds_asl_hands_as_extra_rows_and_keeps_the_mined_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[np.ndarray, int, np.ndarray]] = []
    quotas: list[np.ndarray] = []
    real_sample, real_mixed = lab.training.epoch_sample, lab.training.train_mixed

    def sample(labels: np.ndarray, quota: np.ndarray, upsample: bool, rng: np.random.Generator) -> np.ndarray:
        quotas.append(quota.copy())
        return real_sample(labels, quota, upsample, rng)

    def mixed(own_x: np.ndarray, own_y: np.ndarray, *args: object, **kwargs: object) -> object:
        extra = args[4] if len(args) > 4 else kwargs.get("extra")
        assert isinstance(extra, tuple)
        seen.append((own_y.copy(), len(extra[1]), extra[0]))
        return real_mixed(own_x, own_y, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(lab.training, "epoch_sample", sample)
    monkeypatch.setattr(lab.training, "train_mixed", mixed)
    monkeypatch.setattr(ah, "Settings", lambda seed: Settings(epochs=1, seed=seed))
    data = tiny_data(np.random.default_rng(0))
    for baseline in ("asl-hg", "friends"):
        seen.clear()
        quotas.clear()
        ah.fit(data, baseline, "baseline", 0, 1, data.others)
        ah.fit(data, baseline, "candidate", 0, 1, data.others)
        ah.train_everything(data, baseline, "candidate", 0)
        (base_y, base_n, _), (cand_y, cand_n, cand_x), (_, all_n, _) = seen
        # Same own rows, so the same mined quota; extra rows add the ASL Hands people fold 1 does not hold out.
        assert np.array_equal(base_y, cand_y) and np.array_equal(quotas[0], quotas[1])
        assert base_n == 5 and cand_n == 5 + 5 and all_n == 5 + 6
        assert np.array_equal(cand_x[:5], data.photos.features)
    # Fold 1 holds out p1 round 1; p12 is friend 0 (fold 0), so the friends recipe trains on p12 in fold 1.
    assert ah.own_training(data.takes, "friends", 1)[-1].person == "p12"
    assert [t.person for t in ah.own_training(data.takes, "asl-hg", 1)] == ["p1"]


def test_candidate_extra_holds_out_the_folds_people_only() -> None:
    data = tiny_data(np.random.default_rng(1))
    x, y = candidate_extra(data.photos, data.hands, 0)
    assert len(y) == 5 + 4 and y[5:].tolist() == [1, 2, 3, 4]
    assert len(candidate_extra(data.photos, data.hands, None)[1]) == 11


# ---------- baseline and sha1 agreement, readiness ----------


def friends_text(decision: str, shipped: str | None = None) -> str:
    text = f"# Retraining\n\n| check | x |\n\n{decision}\n"
    if shipped:
        text += f"\nShipped: the candidate recipe on everything, seed 0, `models/letters.onnx` sha1 `{shipped}`.\n"
    return text


def test_the_baseline_choice_must_agree_with_the_friends_result_and_the_file() -> None:
    failed, passed = friends_text(fr.DECISION_FAIL), friends_text(fr.DECISION_PASS, FRIENDS_SHA)
    assert friends_decision(failed) == "asl-hg" and friends_decision(passed) == "friends"
    assert agreement_problems("asl-hg", failed, ASL_HG_SHA1) == (ASL_HG_SHA1, [])
    assert agreement_problems("friends", passed, FRIENDS_SHA) == (FRIENDS_SHA, [])


@pytest.mark.parametrize(
    "baseline, text, onnx",
    [
        ("friends", friends_text(fr.DECISION_FAIL), ASL_HG_SHA1),  # wrong choice
        ("asl-hg", friends_text(fr.DECISION_PASS, FRIENDS_SHA), FRIENDS_SHA),  # wrong choice
        ("asl-hg", friends_text(fr.DECISION_FAIL), FRIENDS_SHA),  # file is not the ASL-HG model
        ("friends", friends_text(fr.DECISION_PASS, FRIENDS_SHA), ASL_HG_SHA1),  # passed but not shipped
        ("friends", friends_text(fr.DECISION_PASS), ASL_HG_SHA1),  # no Shipped line yet
        ("friends", friends_text(fr.DECISION_PASS, FRIENDS_SHA) + f"Shipped: again sha1 `{'e' * 40}`.\n", FRIENDS_SHA),
        ("asl-hg", friends_text(fr.DECISION_FAIL, ASL_HG_SHA1), ASL_HG_SHA1),  # Shipped line under a fail
        ("asl-hg", "no decision\n", ASL_HG_SHA1),
        ("asl-hg", friends_text(fr.DECISION_FAIL) + fr.DECISION_PASS + "\n", ASL_HG_SHA1),  # both lines
    ],
)
def test_every_disagreement_stops(baseline: str, text: str, onnx: str) -> None:
    assert agreement_problems(baseline, text, onnx)[1]


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True, capture_output=True)


def repo(root: Path, text: str, onnx: bytes) -> None:
    git(root, "init", "-q")
    for path, content in (
        (ah.FRIENDS_RESULTS, text.encode()), (ah.SIGN_CHECK, b"## Drop list\n\n**None.**\n"), (ah.ONNX, onnx)
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)


def test_readiness_needs_the_three_files_committed_and_unchanged(tmp_path: Path) -> None:
    onnx = b"model bytes"
    repo(tmp_path, friends_text(fr.DECISION_FAIL), onnx)
    assert len(readiness_problems(tmp_path)) == 3
    git(tmp_path, "add", str(ah.SIGN_CHECK), str(ah.ONNX))
    git(tmp_path, "commit", "-q", "-m", "x")
    assert readiness_problems(tmp_path) == [f"{ah.FRIENDS_RESULTS} is not committed"]
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "y")
    assert readiness_problems(tmp_path) == []
    (tmp_path / ah.SIGN_CHECK).write_text("## Drop list\n\n- H03 G\n")
    assert readiness_problems(tmp_path) == [f"{ah.SIGN_CHECK} has changes that are not committed"]


def test_hard_checks_stop_before_anything_else(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    onnx = b"model bytes"
    sha = hashlib.sha1(onnx).hexdigest()
    repo(tmp_path, friends_text(fr.DECISION_PASS, sha), onnx)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "x")
    assert ah.hard_checks("friends", tmp_path) == sha
    with pytest.raises(SystemExit):
        ah.hard_checks("asl-hg", tmp_path)

    def never(*args: object) -> None:
        raise AssertionError("loaded data although the checks failed")

    monkeypatch.setattr(ah, "load_data", never)
    monkeypatch.setattr(ah, "ROOT", tmp_path)
    monkeypatch.setattr(ah, "hard_checks", lambda baseline: (_ for _ in ()).throw(SystemExit("stopped")))
    for step in (lambda: ah.selfcheck("asl-hg"), lambda: ah.run("asl-hg", 1), lambda: ah.dry_run("asl-hg")):
        with pytest.raises(SystemExit):
            step()


def test_selfcheck_stops_when_the_trained_baseline_is_not_the_shipped_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ah, "hard_checks", lambda baseline: FRIENDS_SHA)
    monkeypatch.setattr(ah, "load_data", lambda with_held_out: None)
    monkeypatch.setattr(ah, "train_everything", lambda data, baseline, kind, seed: (baseline, kind, seed))
    monkeypatch.setattr(ah, "sha1_of", lambda model: "0" * 40)
    with pytest.raises(SystemExit):
        ah.selfcheck("friends")
    monkeypatch.setattr(ah, "sha1_of", lambda model: FRIENDS_SHA if model == ("friends", "baseline", 0) else "0")
    ah.selfcheck("friends")


# ---------- checks at their edges ----------


def made_up(friends: float = 0.80, gap: float = 0.0) -> Measures:
    """Made-up values, one per seed: `gap` is half the seed spread around each value."""

    def seeds(v: float) -> list[float]:
        return [v - gap, v, v + gap]

    return Measures(seeds(friends), seeds(0.70), seeds(0.90), seeds(0.92), np.full((3, len(LETTERS)), 0.9),
                    seeds(0.85), seeds(0.88))


def passed(base: Measures, cand: Measures, tests: bool = True) -> dict[str, bool]:
    return {c.name: c.passed for c in checks(base, cand, tests)}


CHECK_1 = "1. Training friends, mean over friends of the per-letter mean per frame (must gain)"


def test_every_check_passes_on_a_clear_gain_and_there_are_eight_rows() -> None:
    result = passed(made_up(gap=0.002), made_up(friends=0.83, gap=0.002))
    assert all(result.values()) and len(result) == 8


def test_check_1_needs_more_than_the_spread_and_at_least_one_point() -> None:
    assert not passed(made_up(), made_up(friends=0.809))[CHECK_1]
    assert passed(made_up(), made_up(friends=0.8101))[CHECK_1]
    # 1.5 points against a spread of 2.0 points, then of 1.0 point.
    assert not passed(made_up(gap=0.01), made_up(friends=0.815))[CHECK_1]
    assert passed(made_up(gap=0.005), made_up(friends=0.815))[CHECK_1]
    # Exactly the spread is not more than the spread.
    assert not passed(made_up(gap=0.01), made_up(friends=0.82))[CHECK_1]


def test_checks_2_to_4_allow_the_spread_and_check_5_needs_the_tests() -> None:
    base, cand = made_up(gap=0.01), made_up(friends=0.85, gap=0.01)
    cand.strangers = [v - 0.021 for v in base.strangers]
    cand.p1_smoothed = [v - 0.019 for v in base.p1_smoothed]
    cand.p3_frame = [v - 0.0201 for v in base.p3_frame]
    cand.p3_smoothed = [v - 0.0199 for v in base.p3_smoothed]
    result = passed(base, cand, tests=False)
    assert not result["2. Stranger proxy (mined signer groups), per-letter mean"]
    assert result["3. p1 held-out rounds, smoothed"] and result["3. p1 held-out rounds, per frame"]
    assert not result["4. p3 held out, per frame"] and result["4. p3 held out, smoothed"]
    assert not result["5. Python tests pass"]


def test_check_3_fails_when_one_p1_letter_falls_more_than_10_points() -> None:
    base = made_up()
    cand = replace(made_up(friends=0.85), p1_letters=np.full((3, len(LETTERS)), 0.9))
    cand.p1_letters[:, k("n")] = 0.799
    assert [c.name for c in checks(base, cand, True) if not c.passed] == ["3. p1 worst letter (N), per frame"]
    cand.p1_letters[:, k("n")] = 0.81
    assert all(c.passed for c in checks(base, cand, True))


def test_the_decision_measures_hold_nothing_context_only() -> None:
    names = {f.name for f in fields(Measures)} | {f.name for f in fields(ah.Collected)}
    assert not any("hands" in n or "held" in n for n in names)


# ---------- a whole made-up run: context never changes the decision ----------


def reading(letter: str, predicted: list[str]) -> TakeReading:
    values = np.array([k(c) for c in predicted])
    return TakeReading(k(letter), values, values)


def made_up_run(baseline: str, takes: list[Take], context_good: str) -> tuple[dict[ah.Job, ah.Result], OtherSigners]:
    """Candidate better on the rule's measures; `context_good` says which kind does well on context."""
    groups = np.repeat(np.arange(5), 4)
    others = OtherSigners(np.zeros((20, SHAPE), np.float32), np.arange(20) % 3, groups)
    people = hands_people(FOLDERS)
    folds = hands_folds(people)
    raw: dict[ah.Job, ah.Result] = {}
    for kind, seed, fold in all_jobs():
        good = ["a"] * 4 if kind == "candidate" else ["a", "a", "a", "b"]
        context = ["a"] * 4 if kind == context_good else ["b"] * 4
        if fold is None:
            raw[kind, seed, fold] = EverythingResult({"p4": [reading("a", context)], "p6": [reading("a", context[:2])]})
            continue
        friends = {c: [reading("a", good)] for c in scored_friends(takes, baseline, fold)}
        own = Scores(10, 9, 9, Counter({(0, 1): 1}), Counter({0: 10})) if fold < 4 else None
        rows = np.flatnonzero(groups == fold)
        held = [p for p in people if folds[p] == fold]
        hand_letters = np.array([k("a"), k("n")] * len(held))
        hand_predicted = hand_letters if kind == context_good else np.full(len(hand_letters), k("b"))
        raw[kind, seed, fold] = FoldResult(
            friends, rows, others.letters[rows], own, ["p1 round 0", "p1 round 1", "p1 round 2", "p3", "none"][fold],
            np.repeat(np.array(held), 2), hand_letters, hand_predicted,
        )
    return raw, others


def rule_part(text: str) -> str:
    return text[text.index("## Rule"): text.index("## Context only")]


@pytest.mark.parametrize("baseline", ["asl-hg", "friends"])
def test_context_measures_never_change_the_decision(baseline: str) -> None:
    takes = [take("p1", "a")] + [take(c, "a") for c in ("p5", "p7", "p12")]
    people = hands_people(FOLDERS)
    texts = []
    for context_good in ("candidate", "baseline"):
        raw, others = made_up_run(baseline, takes, context_good)
        texts.append(report(raw, baseline, takes, others, people, DropList(), True, "Self-check passed."))
    assert DECISION_PASS in texts[0].splitlines() and DECISION_PASS in texts[1].splitlines()
    assert rule_part(texts[0]) == rule_part(texts[1])
    # The context sections themselves do differ.
    assert "| H00 | 2 | 0.0% | 100.0% |" in texts[0] and "| H00 | 2 | 100.0% | 0.0% |" in texts[1]
    assert "| p4 | A | 0.0% | 100.0% |" in texts[0]
    assert baseline_line(baseline) in texts[0].splitlines()
    assert ah.NOTICE in texts[0]
    assert "| N (noted) |" in texts[0]


def test_under_the_asl_hg_recipe_each_friend_counts_from_their_own_fold_only() -> None:
    takes = [take("p1", "a")] + [take(c, "a") for c in ("p5", "p7")]
    raw, others = made_up_run("asl-hg", takes, "candidate")
    # Fold 0 reads p5 at 100%, every other fold reads p5 at 0%; p5 is friend 0, so 100% counts.
    for seed in ah.SEEDS:
        for fold in range(5):
            r = raw["baseline", seed, fold]
            assert isinstance(r, FoldResult)
            r.friends["p5"] = [reading("a", ["a"] * 4 if fold == 0 else ["b"] * 4)]
    c = collect(raw, "baseline", len(others.letters), fr.friend_folds(["p5", "p7"]))
    assert measures(c, others.letters).friends == [0.875, 0.875, 0.875]


def test_a_failed_check_writes_the_fail_line_without_the_notice() -> None:
    takes = [take("p1", "a"), take("p5", "a")]
    raw, others = made_up_run("asl-hg", takes, "candidate")
    text = report(raw, "asl-hg", takes, others, hands_people(FOLDERS), DropList(), False, "")
    assert DECISION_FAIL in text.splitlines() and ah.NOTICE not in text
    del raw["candidate", 2, None]
    with pytest.raises(SystemExit):
        report(raw, "asl-hg", takes, others, hands_people(FOLDERS), DropList(), True, "")


def test_context_holds_only_context_fields() -> None:
    assert {f.name for f in fields(Context)} == {"hands_person", "hands_letters", "hands_predicted", "held_out"}


# ---------- ship ----------


def test_ship_refuses_unless_the_report_passed_with_this_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: object) -> None:
        raise AssertionError("trained although the report did not pass")

    monkeypatch.setattr(ah, "train_everything", never)
    monkeypatch.setattr(ah, "load_data", never)
    monkeypatch.setattr(ah, "ship_onnx", never)
    monkeypatch.setattr(ah, "RESULTS", tmp_path / "asl-hands.md")
    with pytest.raises(SystemExit):
        ah.ship("asl-hg")
    ah.RESULTS.write_text(f"{baseline_line('asl-hg')}\n\n{DECISION_FAIL}\n")
    with pytest.raises(SystemExit):
        ah.ship("asl-hg")
    ah.RESULTS.write_text(f"{baseline_line('friends')}\n\n{DECISION_PASS}\n")
    with pytest.raises(SystemExit):
        ah.ship("asl-hg")
    assert ship_allowed(f"{baseline_line('asl-hg')}\n\n{DECISION_PASS}\n", "asl-hg")
    assert not ship_allowed(f"{baseline_line('asl-hg')}\n{DECISION_PASS}\n{DECISION_FAIL}\n", "asl-hg")
    # A pass is still stopped by the hard checks before any training.
    ah.RESULTS.write_text(f"{baseline_line('asl-hg')}\n\n{DECISION_PASS}\n")
    monkeypatch.setattr(ah, "hard_checks", lambda baseline: (_ for _ in ()).throw(SystemExit("stopped")))
    with pytest.raises(SystemExit):
        ah.ship("asl-hg")


def test_the_shipped_line_matches_what_friends_retrain_ship_writes() -> None:
    assert ah.SHIPPED_LINE.match(friends_text(fr.DECISION_PASS, FRIENDS_SHA).splitlines()[-1])
