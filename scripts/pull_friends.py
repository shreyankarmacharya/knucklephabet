"""Download friends' takes from the private data repository and sort them by code. Local only.

Who may train was fixed in docs/preregistration-friends.md. p4, p6 (the same person as p2 of
docs/preregistration-p2.md) and p9 are held out and go to ~/Datasets/held-out-recordings/. The
other friends (p5, p7, p8, p10 to p14) go to ~/Datasets/friends-incoming/, to be moved into
own-recordings by hand after review. p15 (the owner's test code) and every other code are
skipped. Nothing is overwritten, and nothing is written into own-recordings. Uses the logged-in
`gh` command, so no token is handled here.

    uv run python scripts/pull_friends.py --dry-run
"""

import argparse
import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from lab.friends import DATASETS, HELD_OUT, HELD_OUT_FOLDER, TRAINING

REPO = "shreyankarmacharya/fingerspelling-data"
TEST_CODE = "p15"
INCOMING_FOLDER = "friends-incoming"
OWN_FOLDER = "own-recordings"
TAKE = re.compile(r"recordings/(p\d{1,3})/((p\d{1,3})_letter_[a-z]_\d{8}-\d{6}\.json)")


@dataclass(frozen=True)
class Route:
    code: str | None
    folder: str | None  # None means skipped
    reason: str = ""


def route(path: str) -> Route:
    """Where one file of the data repository belongs, by its path alone."""
    match = TAKE.fullmatch(path)
    if match is None:
        return Route(None, None, "not a letter take name")
    folder_code, code = match[1], match[3]
    if folder_code != code:
        return Route(None, None, f"a {code} file in the {folder_code} folder")
    if code in HELD_OUT:
        return Route(code, HELD_OUT_FOLDER)
    if code in TRAINING:
        return Route(code, INCOMING_FOLDER)
    if code == TEST_CODE:
        return Route(code, None, "the owner's test code")
    return Route(code, None, "not a friend's code (p4 to p14)")


def gh_api(*args: str) -> bytes:
    return subprocess.run(["gh", "api", *args], check=True, stdout=subprocess.PIPE).stdout


def list_files() -> dict[str, str]:
    """Blob id by path, for every file under recordings/."""
    tree = json.loads(gh_api(f"repos/{REPO}/git/trees/HEAD?recursive=1"))
    if tree["truncated"]:
        raise SystemExit("GitHub cut the file list short, so some takes would be missed.")
    return {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob" and e["path"].startswith("recordings/")}


def download(blob: str) -> bytes:
    return gh_api(f"repos/{REPO}/git/blobs/{blob}", "-H", "Accept: application/vnd.github.raw+json")


def pull(files: dict[str, str], fetch: Callable[[str], bytes], datasets: Path, dry_run: bool) -> None:
    found: Counter[tuple[str, str]] = Counter()
    new: Counter[tuple[str, str]] = Counter()
    skipped: Counter[str] = Counter()
    for path, blob in sorted(files.items()):
        where = route(path)
        if where.code is None or where.folder is None:
            print(f"skipped {path}: {where.reason}")
            skipped[where.code or "unrecognised"] += 1
            continue
        key = (where.code, where.folder)
        found[key] += 1
        name = path.rsplit("/", 1)[1]
        target = datasets / where.folder / name
        # A reviewed take has been moved on, so do not bring it back into the waiting folder.
        moved = where.folder == INCOMING_FOLDER and (datasets / OWN_FOLDER / name).exists()
        if moved or target.exists():
            continue
        new[key] += 1
        print(f"{'would download' if dry_run else 'downloading'} {name} -> {where.folder}/")
        if dry_run:
            continue
        data = fetch(blob)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)

    print(f"\nIn {datasets}{' (dry run, nothing written)' if dry_run else ''}:")
    for code, folder in sorted(found, key=lambda k: int(k[0][1:])):
        n, fresh = found[code, folder], new[code, folder]
        print(f"  {code} -> {folder}/: {n} takes, {fresh} new, {n - fresh} already here")
    for code, n in sorted(skipped.items()):
        print(f"  {code}: {n} skipped")
    if not found and not skipped:
        print("  no recordings in the repository")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="list what would be downloaded; write nothing")
    args = parser.parse_args(argv)
    pull(list_files(), download, DATASETS, args.dry_run)


if __name__ == "__main__":
    main()
