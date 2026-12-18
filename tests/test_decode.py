import pytest

from decode import character_error_rate, edit_distance, greedy_collapse

_ = 0
C, A, T, L = 3, 1, 20, 12


def test_merges_repeats_then_removes_blanks() -> None:
    assert greedy_collapse([C, C, _, _, A, A, _, T, T]) == [C, A, T]


def test_blank_between_keeps_a_double_letter() -> None:
    assert greedy_collapse([L, _, L]) == [L, L]


def test_repeat_without_blank_is_one_letter() -> None:
    assert greedy_collapse([L, L]) == [L]


def test_all_blanks_and_empty_give_nothing() -> None:
    assert greedy_collapse([_, _, _]) == []
    assert greedy_collapse([]) == []


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [
        ("", "", 0),
        ("abc", "abc", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("cat", "cut", 1),
        ("intention", "execution", 5),
    ],
)
def test_edit_distance_known_pairs(a: str, b: str, distance: int) -> None:
    assert edit_distance(a, b) == distance
    assert edit_distance(b, a) == distance


def test_edit_distance_works_on_indices() -> None:
    assert edit_distance([C, A, T], [C, T]) == 1


def test_cer_is_total_errors_over_total_reference_length() -> None:
    # 3 errors over 7 reference characters, then 0 over 3: (3 + 0) / (7 + 3).
    assert character_error_rate(["kitten", "cat"], ["sitting", "cat"]) == pytest.approx(0.3)


def test_cer_can_exceed_one() -> None:
    assert character_error_rate(["abcd"], ["a"]) == 3.0


def test_cer_rejects_mismatched_or_empty_references() -> None:
    with pytest.raises(ValueError):
        character_error_rate(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        character_error_rate([""], [""])
