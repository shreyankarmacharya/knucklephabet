import numpy as np
import pytest
import torch

from combine_letters import Summary, choose, rule_checks
from features import SHAPE
from lab.training import LETTERS, Mix, Settings, epoch_sample, mined_quota, per_letter, stranger_proxy, train_mixed


def test_mined_quota_gives_p1_the_asked_share_of_each_letter() -> None:
    counts = np.zeros(len(LETTERS), dtype=np.int64)
    counts[:3] = [400, 100, 0]
    quota = mined_quota(counts, 0.25)
    assert quota[:3].tolist() == [1200, 300, 0]
    assert mined_quota(counts, 0.5)[:2].tolist() == [400, 100]


def test_epoch_sample_takes_the_quota_without_repeats_while_a_letter_has_enough() -> None:
    labels = np.array([0] * 50 + [1] * 5 + [2] * 10)
    quota = np.zeros(len(LETTERS), dtype=np.int64)
    quota[:3] = [20, 12, 0]
    rows = epoch_sample(labels, quota, upsample=False, rng=np.random.default_rng(0))
    assert np.bincount(labels[rows], minlength=3).tolist() == [20, 5, 0]
    assert len(np.unique(rows[labels[rows] == 0])) == 20
    # A scarce letter gives all its rows, and repeats up to the quota only when asked.
    upsampled = epoch_sample(labels, quota, upsample=True, rng=np.random.default_rng(0))
    scarce = upsampled[labels[upsampled] == 1]
    assert len(scarce) == 12
    assert set(scarce.tolist()) == set(range(50, 55))


def test_epoch_sample_draws_fresh_rows_each_time() -> None:
    labels = np.zeros(1000, dtype=np.int64)
    quota = np.zeros(len(LETTERS), dtype=np.int64)
    quota[0] = 100
    rng = np.random.default_rng(0)
    first, second = epoch_sample(labels, quota, False, rng), epoch_sample(labels, quota, False, rng)
    assert set(first.tolist()) != set(second.tolist())


def test_stranger_proxy_reads_each_group_with_a_model_that_never_saw_it() -> None:
    x = np.arange(12, dtype=np.float32)[:, None]
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    groups = np.repeat([0, 1, 2], 4)
    seen: list[set[float]] = []

    def fit(train_x: np.ndarray, train_y: np.ndarray) -> object:
        seen.append(set(train_x[:, 0].tolist()))

        def predict(frames: np.ndarray) -> np.ndarray:
            assert not set(frames[:, 0].tolist()) & seen[-1]
            out = np.zeros((len(frames), len(LETTERS)))
            out[np.arange(len(frames)), frames[:, 0].astype(int) % 3] = 1
            return out

        return predict

    predicted = stranger_proxy(fit, x, y, groups)  # type: ignore[arg-type]
    assert len(seen) == 3
    assert predicted.tolist() == y.tolist()


def test_per_letter_uses_each_letter_s_own_rows() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    predicted = np.array([0, 0, 0, 1, 0, 1])
    accuracy = per_letter(y, predicted)
    assert accuracy[:2] == pytest.approx([0.75, 0.5])
    assert np.isnan(accuracy[2:]).all()


def test_train_mixed_samples_mined_rows_only_for_letters_p1_has() -> None:
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 1, (len(LETTERS), SHAPE)).astype(np.float32)
    own_y = np.repeat([0, 1], 50)
    mined_y = np.repeat([0, 1, 2], 50)
    own_x = centres[own_y] + rng.normal(0, 0.05, (len(own_y), SHAPE)).astype(np.float32)
    mined_x = centres[mined_y] + rng.normal(0, 0.05, (len(mined_y), SHAPE)).astype(np.float32)
    settings = Settings(epochs=30, max_degrees=0, depth_degrees=0)
    model = train_mixed(own_x, own_y, mined_x, mined_y, Mix("test", 0.5), settings)
    with torch.no_grad():
        read = model(torch.from_numpy(centres[:3])).argmax(dim=1).tolist()
    # Letter 2 has no p1 frames, so its quota is 0 and it is never sampled.
    assert read[:2] == [0, 1]
    assert read[2] != 2


def summary(p1: float, letters: list[float], proxy: float, groups: list[float]) -> Summary:
    return Summary(p1, p1, np.array(letters), proxy, np.array(groups))


def test_rule_checks_need_a_clear_gain_on_strangers_and_no_real_loss_on_p1() -> None:
    base = summary(0.915, [0.9, 0.6], 0.50, [0.5, 0.5])
    good = summary(0.908, [0.85, 0.65], 0.56, [0.55, 0.57])
    assert all(ok for _, ok in rule_checks(base, good))
    small_gain = summary(0.915, [0.9, 0.6], 0.54, [0.55, 0.53])
    assert [ok for _, ok in rule_checks(base, small_gain)] == [False, True, True, True, True]
    one_group_worse = summary(0.915, [0.9, 0.6], 0.60, [0.49, 0.7])
    assert not rule_checks(base, one_group_worse)[1][1]
    p1_drop = summary(0.90, [0.9, 0.6], 0.60, [0.6, 0.6])
    assert not rule_checks(base, p1_drop)[2][1]
    letter_drop = summary(0.915, [0.79, 0.7], 0.60, [0.6, 0.6])
    assert not rule_checks(base, letter_drop)[4][1]


def test_choose_prefers_mixes_that_keep_p1_then_the_best_on_strangers() -> None:
    base = summary(0.915, [0.9], 0.50, [0.5])
    mixes = {
        "base": base,
        "best strangers, hurts p1": summary(0.85, [0.9], 0.70, [0.7]),
        "keeps p1": summary(0.91, [0.9], 0.60, [0.6]),
        "keeps p1, weaker": summary(0.92, [0.9], 0.55, [0.55]),
    }
    assert choose(mixes, "base") == "keeps p1"
    del mixes["keeps p1"], mixes["keeps p1, weaker"]
    assert choose(mixes, "base") == "best strangers, hurts p1"
