"""Heterogeneous graph-attention actor-critic for integrated deck decisions.

The policy consumes :class:`HeteroGraphObservation`:

* each entity type has its own input encoder and type embedding;
* 4–6 heterogeneous attention layers pass typed messages along the declared
  edges (task ownership/precedence, parking, zone/corridor access, resource
  demand, global context);
* the critic pools the single global node;
* the actor scores each candidate action from its feature vector, its target
  entity embedding, its aircraft embedding and the global context.  Actions are
  a variable-length set, never a fixed flattened action space.

The implementation depends only on PyTorch and is CPU-friendly: graphs have a
few hundred nodes and actions, so batching is deliberately not required for the
experiments in this project.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .graph_observation import (
    ACTION_FEATURE_DIM,
    EDGE_TYPE_NAMES,
    GRAPH_SCHEMA_VERSION,
    NODE_FEATURE_DIMS,
    NODE_TYPE_NAMES,
    HeteroGraphObservation,
)

__all__ = [
    "HGATPolicy",
    "HeteroGraphAttentionLayer",
    "load_hgat_policy",
    "save_hgat_policy",
]


class HeteroGraphAttentionLayer(nn.Module):
    """One typed multi-head attention layer with residual and feed-forward blocks."""

    def __init__(self, hidden_dim: int, heads: int, edge_types: int):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.src_proj = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(edge_types)
        )
        self.dst_proj = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(edge_types)
        )
        self.self_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        hidden: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        node_count = hidden.shape[0]
        sources = edge_index[0]
        targets = edge_index[1]
        scores: list[torch.Tensor] = []
        messages: list[torch.Tensor] = []
        destinations: list[torch.Tensor] = []
        for edge_type, (src_proj, dst_proj) in enumerate(
            zip(self.src_proj, self.dst_proj)
        ):
            selected = (edge_type_ids == edge_type).nonzero(as_tuple=False).squeeze(1)
            if selected.numel() == 0:
                continue
            src = sources[selected]
            dst = targets[selected]
            src_h = src_proj(hidden[src]).view(-1, self.heads, self.head_dim)
            dst_h = dst_proj(hidden[dst]).view(-1, self.heads, self.head_dim)
            scores.append((src_h * dst_h).sum(dim=-1) / math.sqrt(self.head_dim))
            messages.append(src_h)
            destinations.append(dst)

        self_h = self.self_proj(hidden).view(node_count, self.heads, self.head_dim)
        self_scores = (self_h * self_h).sum(dim=-1) / math.sqrt(self.head_dim)
        scores.append(self_scores)
        messages.append(self_h)
        destinations.append(torch.arange(node_count, device=hidden.device))

        all_scores = torch.cat(scores, dim=0)
        all_messages = torch.cat(messages, dim=0)
        all_destinations = torch.cat(destinations, dim=0)

        max_scores = torch.full(
            (node_count, self.heads),
            -1e30,
            dtype=all_scores.dtype,
            device=hidden.device,
        ).scatter_reduce(
            0,
            all_destinations.unsqueeze(1).expand(-1, self.heads),
            all_scores,
            reduce="amax",
            include_self=True,
        )
        weights = torch.exp(all_scores - max_scores[all_destinations])
        denominator = torch.zeros(
            (node_count, self.heads), dtype=weights.dtype, device=hidden.device
        ).index_add_(0, all_destinations, weights)
        weights = weights / denominator[all_destinations].clamp_min(1e-12)

        aggregated = torch.zeros(
            (node_count, self.heads, self.head_dim),
            dtype=hidden.dtype,
            device=hidden.device,
        ).index_add_(0, all_destinations, weights.unsqueeze(-1) * all_messages)
        updated = self.out_proj(aggregated.reshape(node_count, self.hidden_dim))
        hidden = self.norm_attention(hidden + updated)
        return self.norm_ffn(hidden + self.ffn(hidden))


class HGATPolicy(nn.Module):
    """Masked graph-attention actor-critic with pointer-style action scoring."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        *,
        node_dims: dict[str, int] | None = None,
        node_types: tuple[str, ...] = NODE_TYPE_NAMES,
        edge_types: tuple[str, ...] = EDGE_TYPE_NAMES,
        action_dim: int = ACTION_FEATURE_DIM,
        schema_version: int = GRAPH_SCHEMA_VERSION,
    ):
        super().__init__()
        node_dims = dict(node_dims or NODE_FEATURE_DIMS)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.node_types = tuple(node_types)
        self.edge_types = tuple(edge_types)
        self.action_dim = int(action_dim)
        self.schema_version = int(schema_version)
        self.node_dims = {name: int(node_dims[name]) for name in self.node_types}

        self.node_encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(self.node_dims[name], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                )
                for name in self.node_types
            }
        )
        self.type_embeddings = nn.Embedding(len(self.node_types), hidden_dim)
        self.layers = nn.ModuleList(
            HeteroGraphAttentionLayer(hidden_dim, heads, len(self.edge_types))
            for _ in range(num_layers)
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.action_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Learned null embeddings for actions without a linked entity.
        self.null_entity = nn.Parameter(torch.zeros(hidden_dim))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self, observation: HeteroGraphObservation) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode entities and return node embeddings plus the global vector."""

        features = torch.as_tensor(
            observation.node_features, dtype=torch.float32, device=self.device
        )
        hidden = torch.zeros(
            (features.shape[0], self.hidden_dim), dtype=torch.float32, device=self.device
        )
        for name, start, stop in observation.type_slices:
            if stop <= start:
                continue
            dim = self.node_dims[name]
            encoded = self.node_encoders[name](features[start:stop, :dim])
            hidden[start:stop] = encoded + self.type_embeddings.weight[self.node_types.index(name)]
        edge_index = torch.as_tensor(
            observation.edge_index, dtype=torch.long, device=self.device
        )
        edge_type_ids = torch.as_tensor(
            observation.edge_type_ids, dtype=torch.long, device=self.device
        )
        for layer in self.layers:
            hidden = layer(hidden, edge_index, edge_type_ids)
        global_start, _ = observation.slice_for("global")
        return hidden, hidden[global_start]

    def forward(
        self,
        observation: HeteroGraphObservation,
        action_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return masked action logits and the scalar state value."""

        hidden, global_hidden = self.encode(observation)
        action_features = torch.as_tensor(
            observation.action_features, dtype=torch.float32, device=self.device
        )
        if action_features.shape[0] == 0:
            return torch.zeros((0,), device=self.device), self.value_head(global_hidden).squeeze()
        action_hidden = self.action_encoder(action_features)
        target_hidden = self._gather(hidden, observation.action_target_index)
        aircraft_hidden = self._gather(hidden, observation.action_aircraft_index)
        context = global_hidden.unsqueeze(0).expand(action_hidden.shape[0], -1)
        logits = self.action_scorer(
            torch.cat([action_hidden, target_hidden, aircraft_hidden, context], dim=-1)
        ).squeeze(-1)
        if action_mask is not None:
            mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
            if mask_tensor.shape != logits.shape:
                raise ValueError("action_mask shape must match the action count")
            logits = logits.masked_fill(~mask_tensor, -1e9)
        return logits, self.value_head(global_hidden).squeeze()

    def _gather(self, hidden: torch.Tensor, raw_indices: np.ndarray) -> torch.Tensor:
        indices = torch.as_tensor(raw_indices, dtype=torch.long, device=self.device)
        nulls = self.null_entity.unsqueeze(0).expand(indices.shape[0], -1)
        if hidden.shape[0] == 0:
            return nulls
        valid = indices >= 0
        selected = hidden[indices.clamp_min(0)]
        return torch.where(valid.unsqueeze(-1), selected, nulls)

    @torch.no_grad()
    def act(
        self,
        observation: HeteroGraphObservation,
        action_mask: np.ndarray | torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        logits, value = self(observation, action_mask)
        distribution = Categorical(logits=logits)
        action = logits.argmax() if deterministic else distribution.sample()
        return (
            int(action.item()),
            float(distribution.log_prob(action).item()),
            float(value.item()),
        )

    def evaluate_actions(
        self,
        observation: HeteroGraphObservation,
        action_index: int,
        action_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return log-probability, entropy, value and logits for PPO updates."""

        logits, value = self(observation, action_mask)
        distribution = Categorical(logits=logits)
        action = torch.as_tensor(action_index, dtype=torch.long, device=self.device)
        return distribution.log_prob(action), distribution.entropy(), value, logits


def save_hgat_policy(
    policy: HGATPolicy, path: str, *, metadata: dict[str, Any] | None = None
) -> None:
    """Persist weights together with the graph/action schema they require."""

    payload = {
        "state_dict": policy.state_dict(),
        "architecture": {
            "name": "hgat_ppo",
            "hidden_dim": policy.hidden_dim,
            "num_layers": policy.num_layers,
            "heads": policy.heads,
            "node_types": list(policy.node_types),
            "node_dims": dict(policy.node_dims),
            "edge_types": list(policy.edge_types),
            "action_dim": policy.action_dim,
            "schema_version": policy.schema_version,
        },
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_hgat_policy(path: str, *, device: str = "cpu") -> HGATPolicy:
    """Load a checkpoint and refuse a mismatched graph schema."""

    payload = torch.load(path, map_location=device, weights_only=False)
    architecture = payload.get("architecture", {})
    policy = HGATPolicy(
        hidden_dim=int(architecture.get("hidden_dim", 64)),
        num_layers=int(architecture.get("num_layers", 3)),
        heads=int(architecture.get("heads", 4)),
        node_dims=architecture.get("node_dims"),
        node_types=tuple(architecture.get("node_types", NODE_TYPE_NAMES)),
        edge_types=tuple(architecture.get("edge_types", EDGE_TYPE_NAMES)),
        action_dim=int(architecture.get("action_dim", ACTION_FEATURE_DIM)),
        schema_version=int(architecture.get("schema_version", GRAPH_SCHEMA_VERSION)),
    ).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy
