import json
from pathlib import Path

import numpy as np
import pytest

from features import SHAPE, center_on_wrist, fix_aspect, mirror, recording_clip, word_features
from letters_in_words import word_timeline

RECORDINGS = sorted(
    p
    for p in (Path(__file__).parent / "fixtures" / "features").glob("recording_*.json")
    if word_features(recording_clip(json.loads(p.read_text())["input"]["recording"])) is not None
)


@pytest.mark.parametrize("path", RECORDINGS, ids=[p.stem for p in RECORDINGS])
def test_word_timeline_matches_the_word_model_frames(path: Path) -> None:
    clip = recording_clip(json.loads(path.read_text())["input"]["recording"])
    words = word_features(clip)
    assert words is not None
    points = word_timeline(clip)
    assert len(points) == len(words)
    # Frame t of the timeline gives the shape numbers of word frame t, up to the hand size.
    shape = center_on_wrist(mirror(fix_aspect(points, clip.aspect), clip.hand)).reshape(len(points), SHAPE)
    present = ~np.isnan(shape).any(axis=1)
    ratio = words[present, :SHAPE][:, 27:29] / shape[present][:, 27:29]
    assert ratio[np.isfinite(ratio)] == pytest.approx(ratio[np.isfinite(ratio)].flat[0], rel=1e-4)
