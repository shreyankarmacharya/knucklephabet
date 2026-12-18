"""Make the folder that `kaggle kernels push` needs to train a word model privately on a GPU.

Like build_kaggle_kernel.py, the modules are packed into the one script file Kaggle runs.
Arguments after `--` go to train_words.py; the kernel adds --data, --character-map and --out.

    uv run python scripts/build_training_kernel.py ~/Datasets/asl-fingerspelling/train-kernel \\
        --username YOUR_KAGGLE_NAME -- --train train supplemental --epochs 20 --augment --workers 4
"""

import argparse
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
MODULES = ("features", "augment", "dataset", "decode", "models", "train_words")
SLUG = "fingerspelling-train-words"

KERNEL = """import os
import sys
from pathlib import Path

SOURCES = {sources!r}
TRAIN_ARGS = {train_args!r}

folder = Path("/tmp/train_src")
folder.mkdir(exist_ok=True)
for name, text in SOURCES.items():
    (folder / f"{{name}}.py").write_text(text)
sys.path.insert(0, str(folder))


def find(name: str) -> Path:
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if name in files:
            return Path(root) / name
    raise SystemExit(f"{{name}} not found under /kaggle/input")


data = find("val_index.parquet").parent
character_map = find("character_to_prediction_index.json")
print(f"data {{data}}, character map {{character_map}}", flush=True)

import train_words

sys.argv = ["train_words.py", "--data", str(data), "--character-map", str(character_map),
            "--out", "/kaggle/working/words", *TRAIN_ARGS]
train_words.main()
"""


def build(out: Path, username: str, train_args: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sources = {name: (SCRIPTS / f"{name}.py").read_text() for name in MODULES}
    (out / "kernel.py").write_text(KERNEL.format(sources=sources, train_args=train_args))
    metadata = {
        "id": f"{username}/{SLUG}",
        "title": SLUG,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": ["asl-fingerspelling"],
        "dataset_sources": [f"{username}/fingerspelling-hands"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--username", required=True, help="your Kaggle username")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    build(args.out, args.username, argv[split + 1 :])
    print(f"Ready: {args.out}")


if __name__ == "__main__":
    main()
