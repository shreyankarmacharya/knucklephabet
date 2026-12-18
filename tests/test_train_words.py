import pytest

from train_words import warmup_cosine


def test_warmup_then_cosine_to_floor() -> None:
    total = 200  # warmup is the first 10 steps
    assert warmup_cosine(0, total) == pytest.approx(0.1)
    assert warmup_cosine(9, total) == pytest.approx(1.0)
    assert warmup_cosine(10, total) == pytest.approx(1.0)
    assert warmup_cosine(105, total) == pytest.approx(0.55)
    assert warmup_cosine(200, total) == pytest.approx(0.1)
    assert warmup_cosine(500, total) == pytest.approx(0.1)
    values = [warmup_cosine(s, total) for s in range(10, 200)]
    assert values == sorted(values, reverse=True)


def test_floor_zero_reaches_zero() -> None:
    assert warmup_cosine(105, 200, floor=0.0) == pytest.approx(0.5)
    assert warmup_cosine(200, 200, floor=0.0) == pytest.approx(0.0)
