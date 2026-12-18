"""Where the ASL Hands photos live and whose each one is."""

from pathlib import Path

DATA_DIR = Path("~/Datasets/asl-hands").expanduser()


def person_id(folder: int) -> str:
    return f"H{folder:02d}"
