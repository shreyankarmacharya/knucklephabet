"""Find the held letters inside our own word recordings, for a weak check of the letter model.

The word model (GRU) plus forced alignment (scripts/align.py) says which 30 fps frames
belong to each letter of the known word. Those frames, run through section 5 of the
features spec, are letters signed in different takes from the letter recordings. Local
only: recordings and the checkpoint stay out of git.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from align import force_align
from features import (
    Clip,
    encode_label,
    fill_gaps,
    letter_features,
    load_character_map,
    load_recording,
    resample,
    trim,
    word_features,
)
from models import GRUBaseline

CHECKPOINT = Path("~/Datasets/asl-fingerspelling/gru-run/words/best.pt").expanduser()
CHARACTER_MAP = Path("~/Datasets/asl-fingerspelling/rerun/character_to_prediction_index.json").expanduser()


@dataclass
class WordLetter:
    word: str
    letter: str
    features: np.ndarray  # (aligned frames with a usable hand, 63), section 5


def word_timeline(clip: Clip) -> np.ndarray:
    """Points on the frame timeline word_features uses: steps 2 to 4."""
    points = clip.points if clip.times is None else resample(clip.points, clip.times)
    return fill_gaps(trim(points))


def letters_in_words(recordings: Path, person: str = "p1") -> list[WordLetter]:
    character_map = load_character_map(CHARACTER_MAP)
    model = GRUBaseline(dropout=0.0)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu")["model"])
    model.eval()
    found = []
    for path in sorted(recordings.glob(f"{person}_word_*.json")):
        word: str = json.loads(path.read_text())["label"]
        clip = load_recording(path)
        features = word_features(clip)
        if features is None:
            continue
        with torch.no_grad():
            log_probs, _ = model(torch.from_numpy(features).unsqueeze(0), torch.tensor([len(features)]))
        alignment = force_align(log_probs[0].numpy(), encode_label(word, character_map))
        if alignment is None:
            continue
        points = word_timeline(clip)
        for letter, (start, end) in zip(word, alignment.spans):
            frames = letter_features(Clip(points[start:end], None, clip.aspect, clip.hand))
            found.append(WordLetter(word, letter, frames))
    return found
