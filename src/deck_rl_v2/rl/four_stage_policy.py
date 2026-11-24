"""Deterministic and learned drivers for the four-stage environment.

The deterministic rule remains the P0-P2 compatibility driver.  P3 adds an
independent heterogeneous-graph actor-critic which only scores the immutable
``EnvironmentFrame`` and its current candidate catalogue.  Neither driver can
bypass environment-side candidate revalidation or the independent audits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from deck_rl.hgat_policy import HeteroGraphAttentionLayer

from .four_stage_contracts import (
    ActionCandidate,
    ActionType,
    EpisodeArtifact,
    TruncationReason,
    contract_fingerprint,
)
from .four_stage_env import FourStageEventEnv
from .four_stage_observation import (
    ACTION_FEATURE_DIM,
    ACTION_SCHEMA_VERSION,
    EDGE_TYPE_NAMES,
    GRAPH_SCHEMA_VERSION,
    NODE_FEATURE_DIMS,
    NODE_TYPE_NAMES,
    FourStageGraphObservation,
    FourStageNormalizationSpec,
    build_four_stage_observation,
)


FOUR_STAGE_POLICY_CHECKPOINT_VERSION = 1


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or Inf")


def masked_softmax(
    logits: torch.Tensor,
    action_mask: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize one non-empty variable candidate set with strict checks."""

    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("masked_softmax requires a non-empty rank-one tensor")
    _require_finite("masked_softmax logits", logits)
    masked = logits
    if action_mask is not None:
        mask = torch.as_tensor(
            action_mask, dtype=torch.bool, device=logits.device
        )
        if mask.shape != logits.shape:
            raise ValueError("action_mask shape must match candidate count")
        if not bool(mask.any()):
            raise ValueError("action_mask must enable at least one candidate")
        masked = logits.masked_fill(~mask, -torch.finfo(logits.dtype).max)
    probabilities = torch.softmax(masked, dim=-1)
    _require_finite("masked_softmax probabilities", probabilities)
    if not torch.isclose(
        probabilities.sum(),
        torch.ones((), device=logits.device),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError("actor probabilities do not sum to one")
    return probabilities


def _normalization_payload(
    normalization: FourStageNormalizationSpec,
) -> dict[str, Any]:
    if hasattr(normalization, "as_dict"):
        raw = normalization.as_dict()
    elif is_dataclass(normalization):
        raw = asdict(normalization)
    else:  # pragma: no cover - defensive public-boundary guard
        raise TypeError("normalization must be FourStageNormalizationSpec")
    if not isinstance(raw, Mapping):
        raise TypeError("normalization serialization must be a mapping")
    return {str(key): raw[key] for key in sorted(raw)}


def _normalization_fingerprint(
    normalization: FourStageNormalizationSpec,
) -> str:
    if hasattr(normalization, "fingerprint"):
        value = normalization.fingerprint()
        if isinstance(value, str) and value:
            return value
    encoded = json.dumps(
        _normalization_payload(normalization),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FourStageNetworkConfig:
    """Architecture parameters that do not depend on entity counts."""

    hidden_dim: int = 32
    num_layers: int = 2
    heads: int = 2
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be a positive integer")
        if (
            isinstance(self.num_layers, bool)
            or not isinstance(self.num_layers, int)
            or self.num_layers < 1
        ):
            raise ValueError("num_layers must be a positive integer")
        if (
            isinstance(self.heads, bool)
            or not isinstance(self.heads, int)
            or self.heads < 1
        ):
            raise ValueError("heads must be a positive integer")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if not np.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class FourStageGraphActorCritic(nn.Module):
    """Relation-aware variable-candidate actor-critic for P3.

    Each entity type owns its input projection.  The actor combines the
    current action row with all explicitly linked entities; multi-valued
    resource/reservation/conflict-zone links are mean pooled.  The critic
    pools every node type independently, including explicit learned empty
    values so zero-count types have stable semantics.
    """

    def __init__(
        self,
        config: FourStageNetworkConfig | None = None,
        *,
        node_dims: Mapping[str, int] = NODE_FEATURE_DIMS,
        action_dim: int = ACTION_FEATURE_DIM,
        graph_schema_version: int = GRAPH_SCHEMA_VERSION,
        action_schema_version: int = ACTION_SCHEMA_VERSION,
    ):
        super().__init__()
        self.config = config or FourStageNetworkConfig()
        hidden = self.config.hidden_dim
        self.graph_schema_version = int(graph_schema_version)
        self.action_schema_version = int(action_schema_version)
        self.node_types = tuple(NODE_TYPE_NAMES)
        self.edge_types = tuple(EDGE_TYPE_NAMES)
        if set(node_dims) != set(self.node_types):
            raise ValueError("node_dims must cover exactly the P3 node types")
        if any(
            isinstance(node_dims[name], bool)
            or not isinstance(node_dims[name], int)
            or node_dims[name] < 1
            for name in self.node_types
        ):
            raise ValueError("every node feature dimension must be positive")
        self.node_dims = {name: node_dims[name] for name in self.node_types}
        if (
            isinstance(action_dim, bool)
            or not isinstance(action_dim, int)
            or action_dim < 1
        ):
            raise ValueError("action_dim must be positive")
        self.action_dim = action_dim

        self.node_encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(self.node_dims[name], hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(self.config.dropout),
                )
                for name in self.node_types
            }
        )
        self.type_embeddings = nn.Embedding(len(self.node_types), hidden)
        self.empty_type_embeddings = nn.Embedding(len(self.node_types), hidden)
        self.layers = nn.ModuleList(
            HeteroGraphAttentionLayer(
                hidden, self.config.heads, len(self.edge_types)
            )
            for _ in range(self.config.num_layers)
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(self.action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # action + aircraft + task + target site + resource pool + vehicle +
        # launch site + reservation pool + conflict-zone pool + global.
        self.action_scorer = nn.Sequential(
            nn.Linear(hidden * 10, hidden * 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden * len(self.node_types), hidden * 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.null_entity = nn.Parameter(torch.zeros(hidden))
        self.checkpoint_metadata: dict[str, Any] | None = None

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def _slice_bounds(raw_slice: Any) -> tuple[int, int]:
        if isinstance(raw_slice, slice):
            return int(raw_slice.start or 0), int(raw_slice.stop or 0)
        if isinstance(raw_slice, tuple) and len(raw_slice) == 2:
            return int(raw_slice[0]), int(raw_slice[1])
        raise TypeError("observation slice_for() must return slice or (start, stop)")

    def _validate_observation(
        self, observation: FourStageGraphObservation
    ) -> None:
        graph_version = int(
            getattr(
                observation,
                "graph_schema_version",
                getattr(observation, "schema_version", -1),
            )
        )
        action_version = int(
            getattr(observation, "action_schema_version", -1)
        )
        if graph_version != self.graph_schema_version:
            raise ValueError(
                "graph schema mismatch: "
                f"observation={graph_version}, policy={self.graph_schema_version}"
            )
        if action_version != self.action_schema_version:
            raise ValueError(
                "action schema mismatch: "
                f"observation={action_version}, policy={self.action_schema_version}"
            )
        node_features = np.asarray(observation.node_features)
        action_features = np.asarray(observation.action_features)
        if node_features.ndim != 2:
            raise ValueError("node_features must be a rank-two array")
        if action_features.shape != (
            len(observation.action_ids),
            self.action_dim,
        ):
            raise ValueError(
                "action feature shape does not match action IDs/schema"
            )
        if len(observation.action_links) != len(observation.action_ids):
            raise ValueError("action links must map one-to-one to action rows")
        if not np.isfinite(node_features).all():
            raise ValueError("node_features contain NaN or Inf")
        if not np.isfinite(action_features).all():
            raise ValueError("action_features contain NaN or Inf")
        edge_index = np.asarray(observation.edge_index)
        edge_types = np.asarray(observation.edge_type_ids)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if edge_types.shape != (edge_index.shape[1],):
            raise ValueError("edge type count must match edge count")
        if edge_types.size and (
            edge_types.min() < 0 or edge_types.max() >= len(self.edge_types)
        ):
            raise ValueError("edge_type_ids contain an unknown relation")
        if edge_index.size and (
            edge_index.min() < 0 or edge_index.max() >= node_features.shape[0]
        ):
            raise ValueError("edge_index references an unknown node")
        for name in self.node_types:
            start, stop = self._slice_bounds(observation.slice_for(name))
            if not (0 <= start <= stop <= node_features.shape[0]):
                raise ValueError(f"invalid node slice for {name}")
            if node_features.shape[1] < self.node_dims[name]:
                raise ValueError(f"node feature width is too small for {name}")

    def encode(
        self, observation: FourStageGraphObservation
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._validate_observation(observation)
        features = torch.tensor(
            observation.node_features,
            dtype=torch.float32,
            device=self.device,
        )
        _require_finite("node feature tensor", features)
        hidden = torch.zeros(
            (features.shape[0], self.config.hidden_dim),
            dtype=torch.float32,
            device=self.device,
        )
        for type_index, name in enumerate(self.node_types):
            start, stop = self._slice_bounds(observation.slice_for(name))
            if stop <= start:
                continue
            encoded = self.node_encoders[name](
                features[start:stop, : self.node_dims[name]]
            )
            hidden[start:stop] = encoded + self.type_embeddings.weight[type_index]
        edge_index = torch.tensor(
            observation.edge_index, dtype=torch.long, device=self.device
        )
        edge_type_ids = torch.tensor(
            observation.edge_type_ids, dtype=torch.long, device=self.device
        )
        for layer in self.layers:
            hidden = layer(hidden, edge_index, edge_type_ids)
            _require_finite("graph hidden state", hidden)

        pooled: dict[str, torch.Tensor] = {}
        for type_index, name in enumerate(self.node_types):
            start, stop = self._slice_bounds(observation.slice_for(name))
            pooled[name] = (
                hidden[start:stop].mean(dim=0)
                if stop > start
                else self.empty_type_embeddings.weight[type_index]
            )
        return hidden, pooled

    def _gather(
        self, hidden: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        raw = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        result = self.null_entity.unsqueeze(0).expand(len(indices), -1).clone()
        if not indices or hidden.shape[0] == 0:
            return result
        valid = raw >= 0
        if valid.any():
            if int(raw[valid].max()) >= hidden.shape[0]:
                raise ValueError("action link references an unknown node")
            result[valid] = hidden[raw[valid]]
        return result

    def _pool_links(
        self,
        hidden: torch.Tensor,
        links: tuple[tuple[int, ...], ...],
    ) -> torch.Tensor:
        rows: list[torch.Tensor] = []
        for indices in links:
            if not indices:
                rows.append(self.null_entity)
                continue
            raw = torch.as_tensor(indices, dtype=torch.long, device=self.device)
            if (raw < 0).any() or int(raw.max()) >= hidden.shape[0]:
                raise ValueError("pooled action link references an unknown node")
            rows.append(hidden[raw].mean(dim=0))
        return torch.stack(rows, dim=0)

    def forward(
        self,
        observation: FourStageGraphObservation,
        action_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return finite masked logits and one finite scalar value."""

        action_count = len(observation.action_ids)
        if action_count == 0:
            raise ValueError(
                "empty candidate catalogue is an environment terminal/deadlock concern"
            )
        hidden, pooled = self.encode(observation)
        action_features = torch.tensor(
            observation.action_features,
            dtype=torch.float32,
            device=self.device,
        )
        _require_finite("action feature tensor", action_features)
        action_hidden = self.action_encoder(action_features)
        links = observation.action_links
        aircraft = self._gather(
            hidden, [int(item.aircraft_index) for item in links]
        )
        task = self._gather(hidden, [int(item.task_index) for item in links])
        target = self._gather(
            hidden, [int(item.target_site_index) for item in links]
        )
        vehicle = self._gather(
            hidden, [int(item.vehicle_index) for item in links]
        )
        launch = self._gather(
            hidden, [int(item.launch_site_index) for item in links]
        )
        resources = self._pool_links(
            hidden, tuple(tuple(item.resource_indices) for item in links)
        )
        reservations = self._pool_links(
            hidden, tuple(tuple(item.reservation_indices) for item in links)
        )
        zones = self._pool_links(
            hidden, tuple(tuple(item.conflict_zone_indices) for item in links)
        )
        global_context = pooled["global"].unsqueeze(0).expand(action_count, -1)
        logits = self.action_scorer(
            torch.cat(
                [
                    action_hidden,
                    aircraft,
                    task,
                    target,
                    resources,
                    vehicle,
                    launch,
                    reservations,
                    zones,
                    global_context,
                ],
                dim=-1,
            )
        ).squeeze(-1)
        _require_finite("actor logits", logits)

        if action_mask is not None:
            mask = torch.as_tensor(
                action_mask, dtype=torch.bool, device=self.device
            )
            if mask.shape != logits.shape:
                raise ValueError("action_mask shape must match candidate count")
            if not bool(mask.any()):
                raise ValueError("action_mask must enable at least one candidate")
            logits = logits.masked_fill(~mask, -torch.finfo(logits.dtype).max)

        critic_input = torch.cat(
            [pooled[name] for name in self.node_types], dim=-1
        )
        value = self.value_head(critic_input).squeeze(-1)
        _require_finite("masked actor logits", logits)
        _require_finite("critic value", value)
        return logits, value

    def probabilities(
        self,
        observation: FourStageGraphObservation,
        action_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self(observation, action_mask)
        return masked_softmax(logits), value

    @torch.no_grad()
    def act(
        self,
        observation: FourStageGraphObservation,
        action_mask: np.ndarray | torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        probabilities, value = self.probabilities(observation, action_mask)
        distribution = Categorical(probs=probabilities)
        action = probabilities.argmax() if deterministic else distribution.sample()
        log_probability = distribution.log_prob(action)
        _require_finite("chosen action log probability", log_probability)
        return int(action.item()), float(log_probability.item()), float(value.item())

    def evaluate_actions(
        self,
        observation: FourStageGraphObservation,
        action_index: int,
        action_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self(observation, action_mask)
        if not 0 <= int(action_index) < logits.shape[0]:
            raise IndexError("action_index is outside the candidate catalogue")
        if action_mask is not None:
            mask = torch.as_tensor(
                action_mask, dtype=torch.bool, device=self.device
            )
            if not bool(mask[int(action_index)]):
                raise ValueError("action_index is masked out")
        distribution = Categorical(logits=logits)
        action = torch.as_tensor(
            int(action_index), dtype=torch.long, device=self.device
        )
        log_probability = distribution.log_prob(action)
        entropy = distribution.entropy()
        _require_finite("action log probability", log_probability)
        _require_finite("action entropy", entropy)
        return log_probability, entropy, value, logits


def _current_code_identity() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def save_four_stage_policy(
    policy: FourStageGraphActorCritic,
    path: str | Path,
    *,
    normalization: FourStageNormalizationSpec,
    training_config: Mapping[str, Any],
    dataset_identity: str,
    scenario_identities: tuple[str, ...] | list[str],
    training_metrics: Mapping[str, Any] | None = None,
    code_identity: str | None = None,
) -> Path:
    """Persist one strict P3 checkpoint without touching legacy weights."""

    if not dataset_identity or dataset_identity.strip() != dataset_identity:
        raise ValueError("dataset_identity must be a non-empty trimmed value")
    if policy.graph_schema_version != GRAPH_SCHEMA_VERSION:
        raise ValueError("cannot save a non-current graph schema")
    if policy.action_schema_version != ACTION_SCHEMA_VERSION:
        raise ValueError("cannot save a non-current action schema")
    if policy.node_dims != {
        name: int(NODE_FEATURE_DIMS[name]) for name in NODE_TYPE_NAMES
    }:
        raise ValueError("cannot save mismatched node feature dimensions")
    if policy.action_dim != ACTION_FEATURE_DIM:
        raise ValueError("cannot save a mismatched action feature dimension")
    for name, parameter in policy.state_dict().items():
        if torch.is_tensor(parameter):
            _require_finite(f"checkpoint parameter {name}", parameter)
    scenario_ids = tuple(str(item) for item in scenario_identities)
    if any(not item or item.strip() != item for item in scenario_ids):
        raise ValueError("scenario identities must be non-empty trimmed values")
    resolved_code_identity = code_identity or _current_code_identity()
    if not resolved_code_identity or resolved_code_identity.strip() != resolved_code_identity:
        raise ValueError("code_identity must be a non-empty trimmed value")
    normalization_payload = _normalization_payload(normalization)
    payload = {
        "checkpoint_version": FOUR_STAGE_POLICY_CHECKPOINT_VERSION,
        "architecture": "four_stage_graph_actor_critic",
        "graph_schema_version": policy.graph_schema_version,
        "action_schema_version": policy.action_schema_version,
        "node_types": list(policy.node_types),
        "edge_types": list(policy.edge_types),
        "node_feature_dims": dict(policy.node_dims),
        "action_feature_dim": policy.action_dim,
        "normalization": normalization_payload,
        "normalization_fingerprint": _normalization_fingerprint(normalization),
        "network_config": policy.config.as_dict(),
        "training_config": dict(training_config),
        "dataset_identity": dataset_identity,
        "scenario_identities": list(scenario_ids),
        "training_metrics": dict(training_metrics or {}),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_identity": resolved_code_identity,
        "state_dict": policy.state_dict(),
    }
    # Validate all non-tensor metadata before any filesystem mutation.
    json.dumps(
        {key: value for key, value in payload.items() if key != "state_dict"},
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    return target


def load_four_stage_policy(
    path: str | Path,
    *,
    normalization: FourStageNormalizationSpec,
    device: str | torch.device = "cpu",
) -> FourStageGraphActorCritic:
    """Load a P3 checkpoint only when every public schema identity matches."""

    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("four-stage checkpoint payload must be a mapping")
    required = {
        "checkpoint_version",
        "architecture",
        "graph_schema_version",
        "action_schema_version",
        "node_types",
        "edge_types",
        "node_feature_dims",
        "action_feature_dim",
        "normalization",
        "normalization_fingerprint",
        "network_config",
        "training_config",
        "dataset_identity",
        "scenario_identities",
        "created_at",
        "code_identity",
        "state_dict",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"four-stage checkpoint is missing fields: {sorted(missing)!r}"
        )
    expected = {
        "checkpoint_version": FOUR_STAGE_POLICY_CHECKPOINT_VERSION,
        "architecture": "four_stage_graph_actor_critic",
        "graph_schema_version": GRAPH_SCHEMA_VERSION,
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "node_types": list(NODE_TYPE_NAMES),
        "edge_types": list(EDGE_TYPE_NAMES),
        "node_feature_dims": {
            name: int(NODE_FEATURE_DIMS[name]) for name in NODE_TYPE_NAMES
        },
        "action_feature_dim": ACTION_FEATURE_DIM,
        "normalization_fingerprint": _normalization_fingerprint(normalization),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"four-stage checkpoint {key} mismatch: "
                f"expected {value!r}, found {payload.get(key)!r}"
            )
    if payload.get("normalization") != _normalization_payload(normalization):
        raise ValueError("four-stage checkpoint normalization payload mismatch")
    if not str(payload.get("dataset_identity", "")).strip():
        raise ValueError("four-stage checkpoint has no dataset identity")
    if not str(payload.get("created_at", "")).strip():
        raise ValueError("four-stage checkpoint has no creation time")
    if not str(payload.get("code_identity", "")).strip():
        raise ValueError("four-stage checkpoint has no code identity")
    try:
        config = FourStageNetworkConfig(**dict(payload["network_config"]))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid four-stage network configuration: {error}") from error
    policy = FourStageGraphActorCritic(
        config,
        node_dims=expected["node_feature_dims"],
        action_dim=ACTION_FEATURE_DIM,
        graph_schema_version=GRAPH_SCHEMA_VERSION,
        action_schema_version=ACTION_SCHEMA_VERSION,
    ).to(device)
    try:
        policy.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"four-stage checkpoint parameters are incompatible: {error}"
        ) from error
    for name, parameter in policy.state_dict().items():
        if torch.is_tensor(parameter):
            _require_finite(f"loaded checkpoint parameter {name}", parameter)
    policy.checkpoint_metadata = {
        key: value for key, value in payload.items() if key != "state_dict"
    }
    policy.eval()
    return policy


@dataclass(frozen=True)
class LearnedEpisodeResult:
    """Auditable evidence for one graph-policy environment rollout."""

    artifact: EpisodeArtifact
    action_indices: tuple[int, ...]
    action_ids: tuple[str, ...]
    candidate_action_ids: tuple[tuple[str, ...], ...]
    candidate_catalog_fingerprints: tuple[str, ...]
    observation_fingerprints: tuple[str, ...]
    plan: Mapping[str, Any]

    @property
    def success(self) -> bool:
        return self.artifact.success

    @property
    def makespan_min(self) -> float | None:
        return self.artifact.makespan_min

    @property
    def business_audit(self) -> Mapping[str, Any]:
        return self.plan.get("business_audit_results", {})

    @property
    def physical_audit(self) -> Mapping[str, Any]:
        return self.plan.get("physical_audit_results", {})


def run_learned_episode(
    env: FourStageEventEnv,
    policy: FourStageGraphActorCritic,
    normalization: FourStageNormalizationSpec,
    *,
    reset: bool = True,
    deterministic: bool = True,
    max_decisions: int = 10_000,
    layout_family: str = "default",
) -> LearnedEpisodeResult:
    """Drive a complete episode using only candidate indices from each frame."""

    if max_decisions < 1:
        raise ValueError("max_decisions must be positive")
    if policy.checkpoint_metadata is not None:
        saved = policy.checkpoint_metadata.get("normalization_fingerprint")
        current = _normalization_fingerprint(normalization)
        if saved != current:
            raise ValueError("runtime normalization does not match the checkpoint")
    frame = env.reset() if reset else env.frame()
    indices: list[int] = []
    selected_ids: list[str] = []
    catalog_ids: list[tuple[str, ...]] = []
    catalog_fingerprints: list[str] = []
    observation_fingerprints: list[str] = []
    prior_training = policy.training
    policy.eval()
    try:
        while not env.done:
            if len(indices) >= max_decisions:
                env.truncate(
                    TruncationReason.EXTERNAL_STEP_LIMIT,
                    detail=(
                        "learned four-stage rollout reached "
                        f"{max_decisions} decisions"
                    ),
                )
                break
            candidates = frame.candidate_actions
            if not candidates:
                raise RuntimeError(
                    "active environment exposed an empty candidate catalogue"
                )
            observation = build_four_stage_observation(
                env.scenario,
                frame,
                normalization=normalization,
                layout_family=layout_family,
            )
            action_ids = tuple(item.action_id for item in candidates)
            action_fingerprints = tuple(item.fingerprint() for item in candidates)
            if tuple(observation.action_ids) != action_ids:
                raise RuntimeError(
                    "graph action rows do not match the environment catalogue"
                )
            if tuple(observation.action_fingerprints) != action_fingerprints:
                raise RuntimeError(
                    "graph action fingerprints do not match the environment catalogue"
                )
            index, _log_probability, _value = policy.act(
                observation, deterministic=deterministic
            )
            if not 0 <= index < len(candidates):  # pragma: no cover - model guard
                raise RuntimeError("policy returned an invalid candidate index")
            selected = candidates[index]
            indices.append(index)
            selected_ids.append(selected.action_id)
            catalog_ids.append(action_ids)
            catalog_fingerprints.append(
                contract_fingerprint(action_fingerprints)
            )
            observation_fingerprints.append(observation.fingerprint())
            result = env.step(candidates[index])
            frame = result.frame
    finally:
        policy.train(prior_training)

    artifact = env.episode_artifact()
    plan = env.export_plan()
    if artifact.success:
        business_status = plan["business_audit_results"]["status"]
        physical_status = plan["physical_audit_results"]["status"]
        if business_status != "PASS":
            raise RuntimeError("successful learned rollout failed business audit")
        if (
            env.scenario.physical_model is not None
            and physical_status != "PASS"
        ) or (
            env.scenario.physical_model is None
            and physical_status not in {"PASS", "NOT_APPLICABLE"}
        ):
            raise RuntimeError("successful learned rollout failed physical audit")
    return LearnedEpisodeResult(
        artifact=artifact,
        action_indices=tuple(indices),
        action_ids=tuple(selected_ids),
        candidate_action_ids=tuple(catalog_ids),
        candidate_catalog_fingerprints=tuple(catalog_fingerprints),
        observation_fingerprints=tuple(observation_fingerprints),
        plan=plan,
    )


@dataclass(frozen=True)
class DeterministicFourStagePolicy:
    """Stable rule policy used to validate environment semantics before PPO.

    Every zero-time start that is currently useful is selected before
    ``ADVANCE``.  Recovery and launch order remain environment hard constraints;
    the policy merely uses a stable priority within the current legal catalogue.
    """

    def choose(
        self,
        actions: tuple[ActionCandidate, ...],
    ) -> ActionCandidate:
        if not actions:
            raise ValueError("cannot choose from an empty action catalogue")
        priority = {
            ActionType.RECOVER: 0,
            ActionType.LAUNCH: 1,
            ActionType.CHANGE_STATE: 2,
            ActionType.START_TASK: 3,
            ActionType.MOVE: 4,
            ActionType.ADVANCE: 5,
        }
        return min(actions, key=lambda item: (priority[item.action_type], item.action_id))


def run_deterministic_episode(
    env: FourStageEventEnv,
    *,
    reset: bool = True,
    max_decisions: int = 10_000,
) -> EpisodeArtifact:
    """Run one complete rule-policy episode or externally truncate at the limit."""

    if reset:
        env.reset()
    policy = DeterministicFourStagePolicy()
    decisions = 0
    while not env.done:
        if decisions >= max_decisions:
            env.truncate(
                TruncationReason.EXTERNAL_STEP_LIMIT,
                detail=f"deterministic rollout reached {max_decisions} decisions",
            )
            break
        actions = env.candidate_actions()
        if not actions:
            # The environment classifies a no-action/no-event state at every
            # transition boundary. Reaching this guard signals an invariant bug.
            raise RuntimeError("active episode exposed an empty action catalogue")
        env.step(policy.choose(actions))
        decisions += 1
    return env.episode_artifact()


__all__ = [
    "FOUR_STAGE_POLICY_CHECKPOINT_VERSION",
    "masked_softmax",
    "FourStageNetworkConfig",
    "FourStageGraphActorCritic",
    "save_four_stage_policy",
    "load_four_stage_policy",
    "LearnedEpisodeResult",
    "run_learned_episode",
    "DeterministicFourStagePolicy",
    "run_deterministic_episode",
]
