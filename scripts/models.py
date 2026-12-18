"""Word models: (clips, frames, 129) features in, per-frame character log-probabilities out.

Every model takes (features, input_lengths) and returns (log_probs, output_lengths), with
log_probs shaped (clips, frames, 59). Output lengths differ from input lengths only for a
model that shortens time (for example a stride 2 convolution).
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from features import FEATURES

OUTPUTS = 59


class GRUBaseline(nn.Module):
    """Bidirectional GRU, the baseline word model."""

    def __init__(
        self,
        inputs: int = FEATURES,
        hidden: int = 128,
        layers: int = 2,
        outputs: int = OUTPUTS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            inputs,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden, outputs)

    def forward(
        self, features: torch.Tensor, input_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Packing makes the backward direction start at each clip's last real frame,
        # not at the zero padding after it.
        packed = pack_padded_sequence(
            features, input_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=features.shape[1])
        return self.head(out).log_softmax(dim=-1), input_lengths


MODELS: dict[str, type[nn.Module]] = {"gru": GRUBaseline}


def build_model(name: str, dropout: float) -> nn.Module:
    return MODELS[name](dropout=dropout)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
