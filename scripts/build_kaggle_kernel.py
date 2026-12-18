"""Make the folder that `kaggle kernels push` needs to run the extraction privately.

A Kaggle script is a single file, so the two modules are packed into one.
"""

import argparse
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
MODULES = ("match_splits", "extract_competition")
SLUG = "fingerspelling-extract-hands"

KERNEL = """import sys
from pathlib import Path

SOURCES = {sources!r}

folder = Path("/tmp/extract_src")
folder.mkdir(exist_ok=True)
for name, text in SOURCES.items():
    (folder / f"{{name}}.py").write_text(text)
sys.path.insert(0, str(folder))

import extract_competition

extract_competition.main(sys.argv[1:])
"""


def build(out: Path, username: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sources = {name: (SCRIPTS / f"{name}.py").read_text() for name in MODULES}
    (out / "kernel.py").write_text(KERNEL.format(sources=sources))
    metadata = {
        "id": f"{username}/{SLUG}",
        "title": SLUG,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": ["asl-fingerspelling"],
        "dataset_sources": ["sohier/529505295052950", "googleai/fsboard"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--username", required=True, help="your Kaggle username")
    args = parser.parse_args()
    build(args.out, args.username)
    print(f"Ready: {args.out}")


if __name__ == "__main__":
    main()
