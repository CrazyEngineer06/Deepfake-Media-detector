"""Small models that read the saved features of a clip's frames in order.

Each one gives a score to every frame, like the frame model does, but may look at other frames too.
"""

import numpy as np
import torch
from torch import nn

FEATURES = 384  # size of the frame model's features


def combine(frame: np.ndarray, temporal: np.ndarray, parts: dict) -> np.ndarray:
    """The stronger of the two signs, for every frame."""
    return np.maximum(
        (frame - parts["frame_limit"]) / parts["frame_scale"],
        (temporal - parts["temporal_limit"]) / parts["temporal_scale"],
    )


class FrameOnly(nn.Module):
    """Control: sees one frame at a time, so it can't use movement or order."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Dropout(0.3), nn.Linear(width, width), nn.GELU()
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Recurrent(nn.Module):
    def __init__(self, width: int = 128) -> None:
        super().__init__()
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        return nn.utils.rnn.pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=x.shape[1]
        )[0]


class Attention(nn.Module):
    """A small transformer. Sines of the position tell it the order of the frames."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, 0.2, "gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        rates = torch.exp(torch.arange(0, width, 2) * (-4.0 / width))
        self.register_buffer("rates", rates, persistent=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        angles = torch.arange(x.shape[1], device=x.device)[:, None] * self.rates
        x = x + torch.stack([angles.sin(), angles.cos()], -1).flatten(1)
        return self.encoder(x, src_key_padding_mask=~mask)


KINDS = {"frame_only": FrameOnly, "gru": Recurrent, "transformer": Attention}


class TemporalHead(nn.Module):
    """Features and frame score (batch x time x 385) to one logit per frame."""

    def __init__(self, kind: str, width: int = 128) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURES + 1))
        self.register_buffer("std", torch.ones(FEATURES + 1))
        self.enter = nn.Sequential(
            nn.Linear(FEATURES + 1, width), nn.LayerNorm(width), nn.Dropout(0.3)
        )
        self.body = KINDS[kind](width)
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.enter((x - self.mean) / self.std) * mask[..., None]
        return self.leave(x + self.body(x, mask)).squeeze(-1)
