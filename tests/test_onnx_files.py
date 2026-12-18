from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from torch import nn

from lab.training import SHIPPED_ONNX, LetterMLP, export_onnx
from onnx_files import clean_file

ROOT = Path(__file__).resolve().parent.parent


def has_build_info(model: onnx.ModelProto) -> bool:
    nodes = list(model.graph.node) + [n for f in model.functions for n in f.node]
    return bool(model.metadata_props or model.graph.metadata_props or any(n.metadata_props or n.doc_string for n in nodes))


def test_exported_letter_model_has_no_build_paths(tmp_path: Path) -> None:
    torch.manual_seed(0)
    path = tmp_path / "letters.onnx"
    export_onnx(LetterMLP().eval(), path)
    assert b"/Users/" not in path.read_bytes() and str(ROOT).encode() not in path.read_bytes()
    assert not has_build_info(onnx.load(str(path)))


def test_cleaning_keeps_weights_and_outputs(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)).eval()
    raw = tmp_path / "raw.onnx"
    program = torch.onnx.export(model, (torch.zeros(1, 4),), input_names=["x"], output_names=["y"])
    assert program is not None
    program.save(str(raw), external_data=False)
    cleaned = tmp_path / "clean.onnx"
    cleaned.write_bytes(raw.read_bytes())
    clean_file(cleaned)
    assert has_build_info(onnx.load(str(raw)))
    assert not has_build_info(onnx.load(str(cleaned)))
    x = np.random.default_rng(0).normal(size=(1, 4)).astype(np.float32)
    outputs = [onnxruntime.InferenceSession(str(p)).run(["y"], {"x": x})[0] for p in (raw, cleaned)]
    assert np.array_equal(outputs[0], outputs[1])


def test_shipped_models_have_no_build_paths() -> None:
    for path in SHIPPED_ONNX:
        assert b"/Users/" not in path.read_bytes(), path


def test_the_site_serves_the_shipped_model() -> None:
    first, *copies = SHIPPED_ONNX
    for path in copies:
        assert path.read_bytes() == first.read_bytes(), f"{path} differs from {first}: ship with ship_onnx, which writes both"
