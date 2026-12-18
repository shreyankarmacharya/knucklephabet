"""Match published-test clips to FSboard signers by phrase, and check the splits are clean.

"clips" tables have one row per competition clip. "fsboard" tables have one row per
FSboard clip, with columns phrase, signer (FSboard's anonymous code) and split.
"""

from collections.abc import Mapping

import pandas as pd

HELD_OUT = ("val", "test")


class SplitError(Exception):
    """A split rule is broken, so the extract must not be used."""


def assign_by_phrase(clips: pd.DataFrame, fsboard: pd.DataFrame) -> pd.DataFrame:
    """Add signer and split to clips whose phrase points to exactly one held-out signer.

    Everything else is left missing rather than guessed.
    """
    held_out = fsboard[fsboard["split"].isin(HELD_OUT)]
    pairs = held_out[["phrase", "signer", "split"]].drop_duplicates()
    unique = pairs[~pairs["phrase"].duplicated(keep=False)]
    return clips.merge(unique, on="phrase", how="left", validate="many_to_one")


def link_signers(clips: pd.DataFrame, fsboard: pd.DataFrame) -> dict[str, str]:
    """Find the FSboard code of each training signer.

    The competition numbers signers and FSboard uses letter codes, so the two can only
    be compared through the phrases. Only phrases that one FSboard signer spelled count.
    """
    train = fsboard[fsboard["split"] == "train"]
    pairs = train[["phrase", "signer"]].drop_duplicates()
    unique = pairs[~pairs["phrase"].duplicated(keep=False)].rename(columns={"signer": "code"})
    votes = clips[["signer", "phrase"]].merge(unique, on="phrase")

    links: dict[str, str] = {}
    for signer, codes in votes.groupby("signer")["code"]:
        share = codes.value_counts(normalize=True)
        if share.iloc[0] > 0.5:
            links[str(signer)] = str(share.index[0])
    return links


def check_splits(clips: pd.DataFrame, links: Mapping[str, str], fsboard: pd.DataFrame) -> None:
    """Raise SplitError if anyone, or any phrase, is on both sides of a split.

    clips needs columns signer, phrase and split (train, supplemental, val or test).
    """
    by_split = {split: group for split, group in clips.groupby("split")}
    empty = clips.iloc[0:0]
    train, supplemental, val, test = (
        by_split.get(split, empty) for split in ("train", "supplemental", *HELD_OUT)
    )
    seen = pd.concat([train, supplemental])
    held = pd.concat([val, test])

    unlinked = set(train["signer"]) - set(links)
    if unlinked:
        raise SplitError(f"{len(unlinked)} training signers have no FSboard code")
    train_codes = [links[signer] for signer in set(train["signer"])]
    if len(train_codes) != len(set(train_codes)):
        raise SplitError("two training signers link to the same FSboard code")

    fs_train = fsboard[fsboard["split"] == "train"]
    fs_held = fsboard[fsboard["split"].isin(HELD_OUT)]
    held_signers = set(held["signer"]) | set(fs_held["signer"])
    seen_signers = {links.get(signer, signer) for signer in seen["signer"]} | set(fs_train["signer"])
    if shared := seen_signers & held_signers:
        raise SplitError(f"{len(shared)} signers are in both training and val/test")
    if shared := set(val["signer"]) & set(test["signer"]):
        raise SplitError(f"{len(shared)} signers are in both val and test")
    if shared := set(seen["phrase"]) & set(held["phrase"]):
        raise SplitError(f"{len(shared)} phrases are in both training and val/test")

    # Supplemental signers cannot all be linked (everyone spells the same sentences), so
    # their separation rests on these clips being FSboard's training recordings.
    unknown = set(supplemental["phrase"]) - set(fs_train["phrase"])
    if unknown:
        raise SplitError(f"{len(unknown)} supplemental phrases are not in FSboard's training set")
