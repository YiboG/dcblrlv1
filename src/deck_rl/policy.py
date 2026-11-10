from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .observation import (
    ACTION_FEATURE_DIM,
    AIRCRAFT_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    RESOURCE_FEATURE_DIM,
    RUNWAY_FEATURE_DIM,
    SITE_FEATURE_DIM,
    TASK_FEATURE_DIM,
    GraphObservation,
)


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
        nn.Tanh(),
    )


class HeterogeneousGraphEncoder(nn.Module):
    """Relation-aware heterogeneous encoder without a torch-geometric dependency."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.aircraft_encoder = _mlp(AIRCRAFT_FEATURE_DIM, hidden_dim, hidden_dim)
        self.task_encoder = _mlp(TASK_FEATURE_DIM, hidden_dim, hidden_dim)
        self.resource_encoder = _mlp(RESOURCE_FEATURE_DIM, hidden_dim, hidden_dim)
        self.site_encoder = _mlp(SITE_FEATURE_DIM, hidden_dim, hidden_dim)
        self.runway_encoder = _mlp(RUNWAY_FEATURE_DIM, hidden_dim, hidden_dim)
        self.aircraft_task_update = _mlp(hidden_dim * 2, hidden_dim, hidden_dim)
        self.pool_scorers = nn.ModuleList(nn.Linear(hidden_dim, 1) for _ in range(5))
        self.context = _mlp(hidden_dim * 5 + GLOBAL_FEATURE_DIM, hidden_dim * 2, hidden_dim)

    def forward(self, observation: GraphObservation, device: torch.device) -> torch.Tensor:
        """Return the pooled global graph context used by the critic."""

        return self.encode_entities(observation, device)[0]

    def encode_entities(
        self,
        observation: GraphObservation,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the graph while retaining entity identities for action scoring."""

        aircraft = torch.as_tensor(observation.aircraft, dtype=torch.float32, device=device)
        tasks = torch.as_tensor(observation.tasks, dtype=torch.float32, device=device)
        resources = torch.as_tensor(observation.resources, dtype=torch.float32, device=device)
        sites = torch.as_tensor(observation.sites, dtype=torch.float32, device=device)
        runways = torch.as_tensor(observation.runways, dtype=torch.float32, device=device)
        owners = torch.as_tensor(observation.task_owner, dtype=torch.long, device=device)
        global_features = torch.as_tensor(observation.global_features, dtype=torch.float32, device=device)

        aircraft_h = self.aircraft_encoder(aircraft)
        task_h = self.task_encoder(tasks) if tasks.shape[0] else torch.zeros((0, self.hidden_dim), device=device)
        task_message = torch.zeros_like(aircraft_h)
        task_counts = torch.zeros((aircraft_h.shape[0], 1), device=device)
        if task_h.shape[0]:
            task_message.index_add_(0, owners, task_h)
            task_counts.index_add_(0, owners, torch.ones((owners.shape[0], 1), device=device))
        task_message = task_message / task_counts.clamp_min(1.0)
        aircraft_h = self.aircraft_task_update(torch.cat([aircraft_h, task_message], dim=-1))

        resource_h = self.resource_encoder(resources)
        site_h = self.site_encoder(sites)
        runway_h = self.runway_encoder(runways)
        entity_sets = [aircraft_h, task_h, resource_h, site_h, runway_h]
        pools = [
            self._pool(tensor, scorer, device)
            for tensor, scorer in zip(entity_sets, self.pool_scorers)
        ]
        context = self.context(torch.cat(pools + [global_features], dim=-1))
        return context, aircraft_h, task_h, resource_h, site_h, runway_h

    def _pool(
        self,
        tensor: torch.Tensor,
        scorer: nn.Linear,
        device: torch.device,
    ) -> torch.Tensor:
        """Learn which entities matter instead of erasing them by uniform mean."""

        if tensor.shape[0] == 0:
            return torch.zeros(self.hidden_dim, device=device)
        weights = torch.softmax(scorer(tensor).squeeze(-1), dim=0)
        return torch.sum(tensor * weights.unsqueeze(-1), dim=0)


class MaskedPPOPolicy(nn.Module):
    """Masked actor-critic with explicit action-to-entity relation scoring."""

    def __init__(self, hidden_dim: int = 96, *, relation_aware: bool = True):
        super().__init__()
        self.relation_aware = bool(relation_aware)
        self.encoder = HeterogeneousGraphEncoder(hidden_dim)
        self.action_encoder = _mlp(ACTION_FEATURE_DIM, hidden_dim, hidden_dim)
        if self.relation_aware:
            self.null_aircraft = nn.Parameter(torch.zeros(hidden_dim))
            self.null_task = nn.Parameter(torch.zeros(hidden_dim))
            self.null_site = nn.Parameter(torch.zeros(hidden_dim))
            self.null_runway = nn.Parameter(torch.zeros(hidden_dim))
            self.action_scorer = nn.Sequential(
                nn.Linear(hidden_dim * 6, hidden_dim * 2),
                nn.Tanh(),
                nn.Linear(hidden_dim * 2, 1),
            )
        else:
            # Exact legacy actor shape, retained so v1-v3 checkpoints remain loadable.
            self.action_scorer = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        self.value_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, observation: GraphObservation) -> tuple[torch.Tensor, torch.Tensor]:
        context, aircraft_h, task_h, _, site_h, runway_h = self.encoder.encode_entities(
            observation,
            self.device,
        )
        action_features = torch.as_tensor(observation.action_features, dtype=torch.float32, device=self.device)
        action_h = self.action_encoder(action_features)
        expanded = context.unsqueeze(0).expand(action_h.shape[0], -1)
        if self.relation_aware:
            actor = self._gather_or_null(
                aircraft_h,
                observation.action_aircraft_index,
                self.null_aircraft,
            )
            task = self._gather_or_null(task_h, observation.action_task_index, self.null_task)
            site = self._gather_or_null(site_h, observation.action_site_index, self.null_site)
            runway = self._gather_or_null(runway_h, observation.action_runway_index, self.null_runway)
            scorer_input = torch.cat([expanded, action_h, actor, task, site, runway], dim=-1)
        else:
            scorer_input = torch.cat([expanded, action_h], dim=-1)
        logits = self.action_scorer(scorer_input).squeeze(-1)
        value = self.value_head(context).squeeze(-1)
        return logits, value

    def _gather_or_null(
        self,
        entities: torch.Tensor,
        raw_indices: np.ndarray,
        null_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Gather action-linked entity rows and mask non-applicable relations."""

        indices = torch.as_tensor(raw_indices, dtype=torch.long, device=self.device)
        nulls = null_embedding.unsqueeze(0).expand(indices.shape[0], -1)
        if entities.shape[0] == 0:
            return nulls
        valid = indices >= 0
        selected = entities[indices.clamp_min(0)]
        return torch.where(valid.unsqueeze(-1), selected, nulls)

    @torch.no_grad()
    def act(self, observation: GraphObservation, *, deterministic: bool = False) -> tuple[int, float, float]:
        logits, value = self(observation)
        distribution = Categorical(logits=logits)
        action = logits.argmax() if deterministic else distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def evaluate_action(self, observation: GraphObservation, action_index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self(observation)
        distribution = Categorical(logits=logits)
        action = torch.as_tensor(action_index, dtype=torch.long, device=self.device)
        return distribution.log_prob(action), distribution.entropy(), value

    def evaluate_action_with_logits(
        self,
        observation: GraphObservation,
        action_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return PPO terms plus logits used by the expert-preservation loss."""

        logits, value = self(observation)
        distribution = Categorical(logits=logits)
        action = torch.as_tensor(action_index, dtype=torch.long, device=self.device)
        return distribution.log_prob(action), distribution.entropy(), value, logits


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        # Each decision contains a small, differently sized graph and action set.
        # Until rollouts are truly batched, repeated host-to-device transfers and
        # tiny CUDA kernels are slower than CPU execution on this workload.
        return torch.device("cpu")
    return torch.device(requested)


def load_policy(
    path: str,
    *,
    device: str = "auto",
    upgrade_relations: bool = False,
) -> MaskedPPOPolicy:
    """Load a policy, optionally migrating a legacy actor to the relation head.

    Legacy checkpoints remain byte-for-byte loadable for evaluation. During new
    training, ``upgrade_relations=True`` reuses their graph encoder, action
    encoder and critic while intentionally reinitializing the incompatible actor.
    """

    target = choose_device(device)
    payload = torch.load(path, map_location=target, weights_only=False)
    architecture = payload.get("architecture", {})
    state_dict = payload["state_dict"]
    relation_aware = bool(
        architecture.get(
            "relation_aware",
            "null_aircraft" in state_dict,
        )
    )
    target_relation_aware = relation_aware or upgrade_relations
    policy = MaskedPPOPolicy(
        hidden_dim=int(payload.get("hidden_dim", 96)),
        relation_aware=target_relation_aware,
    ).to(target)
    if upgrade_relations and not relation_aware:
        transferable = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("action_scorer.")
        }
        policy.load_state_dict(transferable, strict=False)
    else:
        policy.load_state_dict(state_dict)
    policy.eval()
    return policy


def save_policy(policy: MaskedPPOPolicy, path: str, *, metadata: dict | None = None) -> None:
    payload = {
        "state_dict": policy.state_dict(),
        "hidden_dim": policy.encoder.hidden_dim,
        "architecture": {
            "name": "explicit_action_entity_relations" if policy.relation_aware else "legacy_flat_action",
            "relation_aware": policy.relation_aware,
        },
        "metadata": metadata or {},
    }
    torch.save(payload, path)
