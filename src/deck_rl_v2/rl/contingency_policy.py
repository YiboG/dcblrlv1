"""Action-scoring policies for the contingency families.

One network shape for all families: a per-option scorer with a masked softmax,
plus a value head on the pooled option features.  What differs between
families is the number of steps (``slot`` is one-shot, ``order`` is a
permutation) and the option features supplied by ``rl.contingency``, not the
network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class PolicyConfig:
    feature_dim: int
    hidden: int = 64
    context_dim: int = 4


class ActionScorer(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.feature_dim + config.context_dim, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.ReLU(),
        )
        self.score = nn.Linear(config.hidden, 1)
        self.value = nn.Linear(config.hidden, 1)

    def forward(
        self, features: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``features`` is (batch, options, dim); ``context`` is (batch, ctx)."""

        batch, options, _dim = features.shape
        ctx = context.unsqueeze(1).expand(batch, options, self.config.context_dim)
        hidden = self.encoder(torch.cat([features, ctx], dim=-1))
        logits = self.score(hidden).squeeze(-1)
        pooled = hidden.mean(dim=1)
        value = self.value(pooled).squeeze(-1)
        return logits, value


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(mask <= 0, float("-inf"))
    return torch.softmax(masked, dim=-1)


def save_policy(path: str | Path, policy: ActionScorer, meta: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": policy.config.__dict__,
            "meta": meta,
        },
        destination,
    )


def load_policy(path: str | Path) -> tuple[ActionScorer, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    policy = ActionScorer(PolicyConfig(**payload["config"]))
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("meta", {}))
