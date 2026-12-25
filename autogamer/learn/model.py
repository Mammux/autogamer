"""Shared per-cell encoder with place / move / swap policy heads and a value head."""

from __future__ import annotations

import torch
import torch.nn as nn


def default_model_config(
    width: int, height: int, in_channels: int = 5, scalar_dim: int = 3
) -> dict:
    return {
        "width": width,
        "height": height,
        "in_channels": in_channels,
        "scalar_dim": scalar_dim,
        "channels": 32,
        "emb": 32,
        "hidden": 64,
        "qk_dim": 16,
    }


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        width: int,
        height: int,
        in_channels: int = 5,
        channels: int = 32,
        emb: int = 32,
        hidden: int = 64,
        qk_dim: int = 16,
        scalar_dim: int = 3,
    ):
        super().__init__()
        self.width = width
        self.height = height
        self.n = width * height
        self.config = {
            "width": width,
            "height": height,
            "in_channels": in_channels,
            "scalar_dim": scalar_dim,
            "channels": channels,
            "emb": emb,
            "hidden": hidden,
            "qk_dim": qk_dim,
        }
        self.action_space = self.n + self.n * self.n + 1
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
        )
        self.cell_proj = nn.Linear(channels, emb)
        self.context_proj = nn.Linear(scalar_dim, emb)
        self.place_head = nn.Linear(emb, 1)
        self.q_proj = nn.Linear(emb, qk_dim, bias=False)
        self.k_proj = nn.Linear(emb, qk_dim, bias=False)
        self.src_bias = nn.Linear(emb, 1)
        self.dst_bias = nn.Linear(emb, 1)
        self.type_bias = nn.Parameter(torch.zeros(3))
        self.value_head = nn.Sequential(
            nn.Linear(emb + scalar_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # start near a uniform policy and a neutral value
        nn.init.orthogonal_(self.place_head.weight, gain=0.01)
        nn.init.orthogonal_(self.q_proj.weight, gain=0.01)
        nn.init.orthogonal_(self.k_proj.weight, gain=0.01)
        nn.init.orthogonal_(self.src_bias.weight, gain=0.01)
        nn.init.orthogonal_(self.dst_bias.weight, gain=0.01)
        nn.init.orthogonal_(self.context_proj.weight, gain=0.01)
        nn.init.zeros_(self.context_proj.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.type_bias)

    @classmethod
    def from_config(cls, config: dict) -> "PolicyValueNet":
        return cls(**config)

    def forward(self, x: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = self.encoder(x)  # (B, C, H, W)
        c = h.shape[1]
        cells = h.permute(0, 2, 3, 1).reshape(b, self.n, c)
        emb = self.cell_proj(cells)  # (B, N, D)
        context = self.context_proj(scalars).unsqueeze(1)
        emb = emb + context
        place = self.place_head(emb).squeeze(-1) + self.type_bias[0]  # (B, N)
        q = self.q_proj(emb)  # (B, N, K)
        k = self.k_proj(emb)  # (B, N, K)
        move = torch.einsum("bsk,btk->bst", q, k) / (q.shape[-1] ** 0.5)
        move = move + self.src_bias(emb) + self.dst_bias(emb).transpose(1, 2)
        move = move + self.type_bias[1]
        move = move.reshape(b, self.n * self.n)
        swap = self.type_bias[2].expand(b, 1)
        logits = torch.cat([place, move, swap], dim=1)
        pooled = emb.mean(dim=1)
        value = torch.tanh(self.value_head(torch.cat([pooled, scalars], dim=1)).squeeze(-1))
        return logits, value
