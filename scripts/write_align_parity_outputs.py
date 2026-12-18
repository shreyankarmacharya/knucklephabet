"""Write the GRU's log-probabilities on our own p1 words and align.py's alignment of each, for
the TypeScript parity test.

Local only: the outputs come from real recordings, so they go next to them in
~/Datasets/own-recordings/align-parity/ and never into the repo. Run this again after changing
align.py, features.py or the checkpoint, or the test compares against old numbers.
"""

import argparse
import json
from pathlib import Path

import torch

from align import force_align
from features import encode_label, load_character_map, load_recording, word_features
from models import GRUBaseline

RECORDINGS = Path("~/Datasets/own-recordings").expanduser()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("~/Datasets/asl-fingerspelling/gru-run/words/best.pt"))
    parser.add_argument("--character-map", type=Path,
                        default=Path("~/Datasets/asl-fingerspelling/rerun/character_to_prediction_index.json"))
    args = parser.parse_args(argv)
    files = sorted(RECORDINGS.glob("p1_word_*.json"))
    if not files:
        print(f"No p1 word recordings in {RECORDINGS}; nothing to write.")
        return

    character_map = load_character_map(args.character_map.expanduser())
    state = torch.load(args.checkpoint.expanduser(), map_location="cpu")
    model = GRUBaseline(dropout=0.0)
    model.load_state_dict(state["model"])
    model.eval()

    out = RECORDINGS / "align-parity"
    out.mkdir(exist_ok=True)
    for path in files:
        features = word_features(load_recording(path))
        if features is None:
            print(f"skipped {path.name}: no usable frames")
            continue
        with torch.no_grad():
            output, _ = model(torch.from_numpy(features).unsqueeze(0), torch.tensor([len(features)]))
        log_probs = output[0].double().numpy()
        target = encode_label(json.loads(path.read_text())["label"], character_map)
        alignment = force_align(log_probs, target)
        expected = None if alignment is None else {
            "path": alignment.path,
            "spans": [list(span) for span in alignment.spans],
            "score": alignment.score,
        }
        fixture = {"target": target, "log_probs": log_probs.tolist(), "expected": expected}
        (out / path.name).write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        print(f"wrote {out / path.name}")


if __name__ == "__main__":
    main()
