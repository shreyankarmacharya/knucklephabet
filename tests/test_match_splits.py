"""Tests use made-up phrases and signers only: no competition data may be committed."""

import pandas as pd
import pytest

from match_splits import SplitError, assign_by_phrase, check_splits, link_signers


def fsboard(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["phrase", "signer", "split"])


def clips(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["signer", "phrase", "split"])


REFERENCE = fsboard(
    ("red fox", "aaaa", "train"),
    ("blue jay", "bbbb", "train"),
    ("shared", "aaaa", "train"),
    ("shared", "bbbb", "train"),
    ("only val", "vvvv", "val"),
    ("only val", "vvvv", "val"),
    ("only test", "tttt", "test"),
    ("two signers", "vvvv", "val"),
    ("two signers", "wwww", "val"),
    ("two splits", "vvvv", "val"),
    ("two splits", "tttt", "test"),
)


def test_assigns_only_phrases_with_one_signer_and_split() -> None:
    phrases = ["only val", "only test", "two signers", "two splits", "nowhere", "red fox"]
    out = assign_by_phrase(pd.DataFrame({"phrase": [*phrases, "only val"]}), REFERENCE)
    assert out["phrase"].tolist() == [*phrases, "only val"]
    assert out["signer"].fillna("-").tolist() == ["vvvv", "tttt", "-", "-", "-", "-", "vvvv"]
    assert out["split"].fillna("-").tolist() == ["val", "test", "-", "-", "-", "-", "val"]


def test_links_signers_through_phrases_only_one_of_them_spelled() -> None:
    train = clips(("1", "red fox", "train"), ("1", "shared", "train"), ("2", "blue jay", "train"))
    assert link_signers(train, REFERENCE) == {"1": "aaaa", "2": "bbbb"}


def test_does_not_link_a_signer_without_a_clear_winner() -> None:
    train = clips(
        ("1", "red fox", "train"), ("1", "blue jay", "train"), ("2", "shared", "train")
    )
    assert link_signers(train, REFERENCE) == {}


GOOD = [
    ("1", "red fox", "train"),
    ("9", "shared", "supplemental"),
    ("vvvv", "only val", "val"),
    ("tttt", "only test", "test"),
]
LINKS = {"1": "aaaa"}


def test_accepts_clean_splits() -> None:
    check_splits(clips(*GOOD), LINKS, REFERENCE)


@pytest.mark.parametrize(
    ("rows", "links", "message"),
    [
        (GOOD, {}, "no FSboard code"),
        (GOOD, {"1": "vvvv"}, "both training and val/test"),
        ([*GOOD, ("vvvv", "extra", "supplemental")], LINKS, "both training and val/test"),
        ([*GOOD, ("vvvv", "extra", "test")], LINKS, "both val and test"),
        ([*GOOD, ("vvvv", "red fox", "val")], LINKS, "phrases are in both"),
        ([*GOOD, ("9", "only test", "supplemental")], LINKS, "phrases are in both"),
        ([*GOOD, ("9", "made up", "supplemental")], LINKS, "not in FSboard's training set"),
        ([*GOOD, ("2", "blue jay", "train")], {"1": "aaaa", "2": "aaaa"}, "same FSboard code"),
    ],
)
def test_rejects_leaks(
    rows: list[tuple[str, str, str]], links: dict[str, str], message: str
) -> None:
    with pytest.raises(SplitError, match=message):
        check_splits(clips(*rows), links, REFERENCE)
