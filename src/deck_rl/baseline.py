from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .domain import Action, ActionKind
from .geometry import distance
from .interface import EnvState


@dataclass
class HeuristicPolicy:
    """Deterministic critical-path/space-aware baseline for generating feasible rollouts."""

    def choose(self, state: EnvState, actions: Sequence[Action]) -> int:
        """Choose an action using only the public immutable environment state."""

        if not actions:
            raise ValueError("cannot choose from an empty action set")

        return self.rank(state, actions)[0]

    def rank(self, state: EnvState, actions: Sequence[Action]) -> tuple[int, ...]:
        """Return every action index in deterministic rule-preference order."""

        return tuple(sorted(range(len(actions)), key=lambda index: self.score(state, actions[index])))

    def score(self, state: EnvState, action: Action) -> tuple[float | str, ...]:
        """Return the lexicographic rule score used by rollout and search."""

        if action.kind == ActionKind.START_TASK:
            assert action.aircraft_id and action.task_type
            aircraft = state.aircraft_by_id(action.aircraft_id)
            launch_priority = 0.0 if aircraft.launch_required else 1.0
            task_priority = {"fuel": 0.0, "arm": 0.0, "disarm": 0.1, "ins": 1.0}[action.task_type]
            remaining = self._remaining_support(state, action.aircraft_id)
            return (0.0, launch_priority, -remaining, task_priority, action.aircraft_id)

        if action.kind == ActionKind.PARK:
            assert action.aircraft_id and action.target_id
            aircraft = state.aircraft_by_id(action.aircraft_id)
            site = state.site_by_id(action.target_id)
            target_pose = action.target_pose or site.pose
            transition_distance = self._nearest_transition_distance(
                state,
                target_pose.x,
                target_pose.y,
            )
            # Every recovered aircraft now has one required transport task, so
            # choose a position that remains tow-accessible rather than packing
            # non-launch aircraft into the far bow first.
            placement_priority = (
                transition_distance
                if aircraft.recovery_order is not None or aircraft.launch_required
                else -target_pose.x
            )
            return (
                1.0,
                placement_priority,
                -target_pose.x,
                action.duration_min,
                action.label,
            )

        if action.kind == ActionKind.RELOCATE:
            assert action.aircraft_id and action.target_id
            aircraft = state.aircraft_by_id(action.aircraft_id)
            site = state.site_by_id(action.target_id)
            target_pose = action.target_pose or site.pose
            runway_distance = min(
                distance((target_pose.x, target_pose.y), (runway.entry_pose.x, runway.entry_pose.y))
                for runway in state.runways
            )
            # Drain the far-bow edge first.  This keeps towing corridors open
            # for aircraft packed closer to the transition areas.
            source_x = aircraft.pose.x if aircraft.pose else 0.0
            return (3.0, -source_x, runway_distance, action.duration_min, action.label)

        if action.kind == ActionKind.LAUNCH:
            assert action.aircraft_id
            recovered = state.aircraft_by_id(action.aircraft_id).recovered_at or 0.0
            return (2.0, recovered, action.duration_min, action.aircraft_id)

        return (4.0,)

    @staticmethod
    def _remaining_support(state: EnvState, aircraft_id: str) -> float:
        total = 0.0
        for task in state.tasks:
            if task.aircraft_id == aircraft_id and task.finished_at is None:
                total += task.duration_min
        return total

    @staticmethod
    def _nearest_transition_distance(state: EnvState, x: float, y: float) -> float:
        return min(
            distance((x, y), (site.pose.x, site.pose.y))
            for site in state.sites
            if site.zone in {"stern_transition", "starboard_transition"}
        )

@dataclass
class RandomMaskedPolicy:
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def choose(self, state: EnvState, actions: Sequence[Action]) -> int:
        del state
        return int(self.rng.integers(0, len(actions)))
