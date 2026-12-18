from pathlib import Path

import pytest

from lab.friends import HELD_OUT_FOLDER
from pull_friends import INCOMING_FOLDER, pull, route


def take(code: str, letter: str = "a", folder: str | None = None) -> str:
    return f"recordings/{folder or code}/{code}_letter_{letter}_20261210-120000.json"


@pytest.mark.parametrize("code", ["p4", "p6", "p9"])
def test_held_out_codes_go_to_the_held_out_folder(code: str) -> None:
    assert route(take(code)).folder == HELD_OUT_FOLDER


@pytest.mark.parametrize("code", ["p5", "p7", "p8", "p10", "p11", "p12", "p13", "p14"])
def test_other_friends_wait_for_review(code: str) -> None:
    assert route(take(code)).folder == INCOMING_FOLDER


@pytest.mark.parametrize("code", ["p15", "p1", "p2", "p3", "p16", "p0", "p04", "p999"])
def test_test_code_and_unknown_codes_are_skipped(code: str) -> None:
    where = route(take(code))
    assert (where.code, where.folder) == (code, None)
    assert where.reason


@pytest.mark.parametrize(
    "path",
    [
        "recordings/p4/notes.txt",
        "recordings/p4/p4_word_book_20261210-120000.json",
        "recordings/p4/p4_letter_a_20261210.json",
        "recordings/p4/p4_letter_a_20261210-120000 (1).json",
        "recordings/p4/p4_letter_a_20261210-120000.json.bak",
        "recordings/p4/extra/p4_letter_a_20261210-120000.json",
        "recordings/p4_letter_a_20261210-120000.json",
        # A take in another code's folder must not be routed by either code.
        take("p4", folder="p5"),
        take("p5", folder="p4"),
    ],
)
def test_paths_that_are_not_a_take_are_skipped(path: str) -> None:
    where = route(path)
    assert (where.code, where.folder) == (None, None)


def written(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


FILES = {take("p4"): "four", take("p5"): "five", take("p5", "b"): "moved", take("p15"): "test"}
MOVED = f"own-recordings/{take('p5', 'b').rsplit('/', 1)[1]}"


def test_pull_writes_only_the_two_folders_and_never_overwrites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "own-recordings").mkdir()
    (tmp_path / MOVED).write_bytes(b"reviewed")
    fetched: list[str] = []

    def fetch(blob: str) -> bytes:
        fetched.append(blob)
        return blob.encode()

    pull(FILES, fetch, tmp_path, dry_run=False)
    expected = {
        MOVED: b"reviewed",
        f"held-out-recordings/{take('p4').rsplit('/', 1)[1]}": b"four",
        f"friends-incoming/{take('p5').rsplit('/', 1)[1]}": b"five",
    }
    assert written(tmp_path) == expected
    assert fetched == ["four", "five"]
    assert f"skipped {take('p15')}: the owner's test code" in capsys.readouterr().out

    pull({take("p4"): "changed"}, fetch, tmp_path, dry_run=False)
    assert written(tmp_path) == expected
    assert fetched == ["four", "five"]


def test_dry_run_writes_and_downloads_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def fetch(blob: str) -> bytes:
        raise AssertionError("dry run downloaded a file")

    pull(FILES, fetch, tmp_path, dry_run=True)
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "p4 -> held-out-recordings/: 1 takes, 1 new, 0 already here" in out
    assert "p5 -> friends-incoming/: 2 takes, 2 new, 0 already here" in out
    assert "p15: 1 skipped" in out
