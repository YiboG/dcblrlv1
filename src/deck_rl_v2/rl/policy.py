"""Small masked actor-critic for the A-stage recovery-slot policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

from .observation import AIRCRAFT_DIM, GLOBAL_DIM, SLOT_DIM, SlotObservation


def resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class SlotActorCritic(nn.Module):
    """Score each legal slot and estimate the state value.

    The policy is intentionally small: it is a candidate generator for the
    deterministic V2 solver, not a replacement for the path and collision
    checks.  Candidate actions are already constrained by the environment mask,
    so the network receives only legal slots.
    """

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden_dim),
            nn.Tanh(),
        )
        self.aircraft_encoder = nn.Sequential(
            nn.Linear(AIRCRAFT_DIM, hidden_dim),
            nn.Tanh(),
        )
        self.slot_encoder = nn.Sequential(
            nn.Linear(SLOT_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        observation: SlotObservation,
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resolved = resolve_device(device)
        global_features = torch.as_tensor(
            observation.global_features, dtype=torch.float32, device=resolved
        )
        aircraft_features = torch.as_tensor(
            observation.aircraft_features, dtype=torch.float32, device=resolved
        )
        slot_features = torch.as_tensor(
            observation.slot_features, dtype=torch.float32, device=resolved
        )
        if slot_features.shape[0] == 0:
            raise ValueError("policy received an empty action set")
        global_h = self.global_encoder(global_features)
        aircraft_h = self.aircraft_encoder(aircraft_features)
        slot_h = self.slot_encoder(slot_features)
        count = slot_h.shape[0]
        context = torch.cat(
            [
                global_h.unsqueeze(0).expand(count, -1),
                aircraft_h.unsqueeze(0).expand(count, -1),
                slot_h,
            ],
            dim=-1,
        )
        scores = self.score_head(context).squeeze(-1)
        pooled = torch.cat(
            [global_h, aircraft_h, slot_h.mean(dim=0)],
            dim=-1,
        )
        value = self.value_head(pooled).squeeze(-1)
        return scores, value

    def act(
        self,
        observation: SlotObservation,
        *,
        deterministic: bool = False,
        device: torch.device | str = "cpu",
    ) -> tuple[int, float, float]:
        scores, value = self.forward(observation, device=device)
        distribution = Categorical(logits=scores)
        if deterministic:
            action = torch.argmax(scores)
        else:
            action = distribution.sample()
        return (
            int(action.item()),
            float(distribution.log_prob(action).item()),
            float(value.item()),
        )


def save_policy(
    policy: SlotActorCritic,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "deck-v2-slot-policy/1",
            "state_dict": policy.state_dict(),
            "metadata": metadata or {},
        },
        target,
    )


def load_policy(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[SlotActorCritic, dict[str, Any]]:
    resolved = resolve_device(device)
    payload = torch.load(Path(path), map_location=resolved, weights_only=False)
    hidden_dim = int(payload.get("metadata", {}).get("hidden_dim", 96))
    policy = SlotActorCritic(hidden_dim=hidden_dim).to(resolved)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("metadata", {}))
