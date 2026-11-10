"""B2 dispatch-order policy on top of the deterministic two-phase scheduler.

B2 keeps the recovery/launch assignment fixed and learns which currently
eligible recovery, relocation or launch event to execute next.  The candidate
list and all timing constraints come from ``greedy_two_phase``; the policy is a
candidate ranker, not a replacement for the scheduler or the geometry checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..scenario import ScenarioV2
from ..two_phase import AllocationResult, TwoPhaseTravel, _load_travel, greedy_two_phase

DISPATCH_GLOBAL_DIM = 12
DISPATCH_CANDIDATE_DIM = 24
KIND_NAMES = ("recovery", "relocate", "launch")
TYPE_NAMES = ("J15", "F35C", "E2C")
ROW_NAMES = ("R1", "R2", "BW", "SP", "SQ")


def resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(frozen=True)
class DispatchObservation:
    global_features: np.ndarray
    candidate_features: np.ndarray
    candidate_kinds: tuple[str, ...]
    candidate_aircraft: tuple[str, ...]


def build_dispatch_observation(
    scenario: ScenarioV2,
    snapshot: dict[str, Any],
) -> DispatchObservation:
    choices = tuple(snapshot["candidates"])
    details = snapshot["details"]
    max_time = max(scenario.max_time_min, 1.0)
    n_aircraft = max(1, len(scenario.fleet))
    time_min = float(snapshot["time_min"])
    global_features = np.asarray(
        [
            time_min / max_time,
            float(snapshot["movement_free"]) / max_time,
            float(snapshot["runway_free"]) / max_time,
            len(snapshot["pending_recovery"]) / n_aircraft,
            len(snapshot["ready_relocate"]) / n_aircraft,
            len(snapshot["ready_launch"]) / n_aircraft,
            len(snapshot["assignment"]) / n_aircraft,
            len(snapshot["launch_assignment"]) / max(1, len(scenario.fleet)),
            len(choices) / max(1, n_aircraft),
            n_aircraft / 20.0,
            len(scenario.slots) / 20.0,
            1.0,
        ],
        dtype=np.float32,
    )
    rows: list[list[float]] = []
    kinds: list[str] = []
    aircraft_ids: list[str] = []
    for start, kind, aircraft_id in choices:
        detail = details[(kind, aircraft_id)]
        kind_name = KIND_NAMES[kind]
        kinds.append(kind_name)
        aircraft_ids.append(aircraft_id)
        aircraft = scenario.aircraft_by_id[aircraft_id]
        target_slot_id = detail.get("launch_slot") or detail.get("slot_id")
        target_slot = scenario.slot_by_id[str(target_slot_id)]
        source_slot_id = detail.get("recovery_slot")
        source_slot = (
            scenario.slot_by_id[str(source_slot_id)]
            if source_slot_id is not None
            else None
        )
        row_features = [
            float(target_slot.row == row) for row in ROW_NAMES
        ]
        source_row_features = (
            [float(source_slot.row == row) for row in ROW_NAMES]
            if source_slot is not None
            else [0.0] * len(ROW_NAMES)
        )
        type_features = [float(aircraft.type_name == name) for name in TYPE_NAMES]
        target_row = scenario.row_by_id[target_slot.row]
        target_index = target_row.slot_ids.index(target_slot.id) / max(
            1, len(target_row.slot_ids) - 1
        )
        if source_slot is not None:
            source_row = scenario.row_by_id[source_slot.row]
            source_index = source_row.slot_ids.index(source_slot.id) / max(
                1, len(source_row.slot_ids) - 1
            )
        else:
            source_index = 0.0
        rows.append(
            [
                *[float(kind_name == name) for name in KIND_NAMES],
                float(start) / max_time,
                float(detail["duration"]) / 5.0,
                max(0.0, float(start) - time_min) / max_time,
                scenario.fleet.index(aircraft) / n_aircraft
                if aircraft in scenario.fleet
                else 0.0,
                *type_features,
                *row_features,
                target_index,
                *source_row_features,
                source_index,
                float(aircraft.launch_required),
                0.0,
            ]
        )
    candidate_features = np.asarray(rows, dtype=np.float32).reshape(
        -1, DISPATCH_CANDIDATE_DIM
    )
    return DispatchObservation(
        global_features=global_features[:DISPATCH_GLOBAL_DIM],
        candidate_features=candidate_features[:, :DISPATCH_CANDIDATE_DIM],
        candidate_kinds=tuple(kinds),
        candidate_aircraft=tuple(aircraft_ids),
    )


class DispatchActorCritic(nn.Module):
    """Score the current dispatch candidates and estimate their state value."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.global_encoder = nn.Sequential(
            nn.Linear(DISPATCH_GLOBAL_DIM, hidden_dim),
            nn.Tanh(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(DISPATCH_CANDIDATE_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        observation: DispatchObservation,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resolved = resolve_device(device)
        global_features = torch.as_tensor(
            observation.global_features, dtype=torch.float32, device=resolved
        )
        candidates = torch.as_tensor(
            observation.candidate_features, dtype=torch.float32, device=resolved
        )
        global_h = self.global_encoder(global_features)
        candidate_h = self.candidate_encoder(candidates)
        count = candidate_h.shape[0]
        context = torch.cat(
            [
                global_h.unsqueeze(0).expand(count, -1),
                candidate_h,
            ],
            dim=-1,
        )
        scores = self.score_head(context).squeeze(-1)
        pooled = torch.cat([global_h, candidate_h.mean(dim=0)], dim=-1)
        value = self.value_head(pooled).squeeze(-1)
        return scores, value

    def act(
        self,
        observation: DispatchObservation,
        *,
        deterministic: bool = False,
        device: str | torch.device = "cpu",
    ) -> tuple[int, float, float]:
        scores, value = self.forward(observation, device=device)
        distribution = Categorical(logits=scores)
        action = torch.argmax(scores) if deterministic else distribution.sample()
        return (
            int(action.item()),
            float(distribution.log_prob(action).item()),
            float(value.item()),
        )


def save_policy(policy: DispatchActorCritic, path: str | Path, *, metadata=None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "deck-v2-dispatch-policy/1",
            "state_dict": policy.state_dict(),
            "metadata": metadata or {},
        },
        target,
    )


def load_policy(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[DispatchActorCritic, dict[str, Any]]:
    resolved = resolve_device(device)
    payload = torch.load(Path(path), map_location=resolved, weights_only=False)
    hidden_dim = int(payload.get("metadata", {}).get("hidden_dim", 64))
    policy = DispatchActorCritic(hidden_dim=hidden_dim).to(resolved)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("metadata", {}))


@dataclass
class DispatchTransition:
    observation: DispatchObservation
    action_index: int
    log_prob: float
    value: float
    reward: float = 0.0
    done: bool = False


def collect_dispatch(
    scenario: ScenarioV2,
    policy: DispatchActorCritic,
    *,
    travel: TwoPhaseTravel | None = None,
    fixed_recovery: dict[str, str] | None = None,
    fixed_launch: dict[str, str] | None = None,
    device: str | torch.device = "cpu",
    deterministic: bool = False,
) -> tuple[AllocationResult, list[DispatchTransition], float | None]:
    """Run one dispatch policy rollout and return allocation + transitions."""

    travel = travel or _load_travel(scenario)
    baseline = greedy_two_phase(
        scenario,
        travel,
        fixed_recovery,
        fixed_launch,
    )
    baseline_makespan = baseline.makespan_min if baseline.feasible else None
    transitions: list[DispatchTransition] = []

    def choose(snapshot):
        observation = build_dispatch_observation(scenario, snapshot)
        index, log_prob, value = policy.act(
            observation,
            deterministic=deterministic,
            device=device,
        )
        transitions.append(
            DispatchTransition(observation, index, log_prob, value)
        )
        return index

    allocation = greedy_two_phase(
        scenario,
        travel,
        fixed_recovery,
        fixed_launch,
        dispatch_policy=choose,
    )
    makespan = allocation.makespan_min
    reward = -1.0
    if (
        allocation.feasible
        and makespan is not None
        and baseline_makespan is not None
        and makespan > 0
    ):
        reward = max(-1.0, min(1.0, baseline_makespan / makespan - 1.0))
    if transitions:
        transitions[-1].reward = reward
        transitions[-1].done = True
    return allocation, transitions, baseline_makespan
