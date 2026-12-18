import torch

from features import FEATURES
from models import OUTPUTS, GRUBaseline


def test_gru_outputs_log_probabilities_per_frame() -> None:
    model = GRUBaseline(dropout=0.0).eval()
    log_probs, lengths = model(torch.randn(2, 7, FEATURES), torch.tensor([7, 4]))
    assert log_probs.shape == (2, 7, OUTPUTS)
    assert lengths.tolist() == [7, 4]
    assert torch.allclose(log_probs.exp().sum(dim=-1), torch.ones(2, 7), atol=1e-5)


def test_gru_ignores_padding() -> None:
    torch.manual_seed(0)
    model = GRUBaseline(dropout=0.0).eval()
    clip = torch.randn(1, 4, FEATURES)
    alone, _ = model(clip, torch.tensor([4]))
    padded = torch.cat([clip, torch.full((1, 6, FEATURES), 9.0)], dim=1)
    in_batch, _ = model(padded, torch.tensor([4]))
    assert torch.allclose(alone, in_batch[:, :4], atol=1e-5)
