"""Sequential recovery-slot allocation environment for V2.

Action space: the current aircraft (ordered by arrival) selects one unused
recovery slot.  The action mask enforces slot type compatibility, row access
order, deck occupants and precomputed path reachability.  Launch slots,
scheduling, path shapes and collision checks remain in the deterministic V2
solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from ..scenario import AircraftSpecV2, ScenarioV2
from ..two_phase import (
    TwoPhaseTravel,
    _load_travel,
    assign_two_phase_slots,
    greedy_two_phase,
)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Terminal information returned by :class:`SlotAllocationEnv`."""

    valid: bool
    feasible: bool
    makespan_min: float | None
    baseline_makespan_min: float | None
    reward: float
    assignment: dict[str, str]
    launch_assignment: dict[str, str] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "feasible": self.feasible,
            "makespan_min": self.makespan_min,
            "baseline_makespan_min": self.baseline_makespan_min,
            "reward": self.reward,
            "assignment": dict(sorted(self.assignment.items())),
            "launch_assignment": dict(sorted(self.launch_assignment.items())),
            "reason": self.reason,
        }


class SlotAllocationEnv:
    """One episode of recovery-slot assignment.

    The reward uses the two-phase allocation makespan as a fast training proxy;
    final candidate selection and audit always rebuild the full mission plan.
    """

    def __init__(
        self,
        scenario: ScenarioV2,
        *,
        travel: TwoPhaseTravel | None = None,
        launch_actions: bool = False,
    ):
        self.scenario = scenario
        self.travel = travel or _load_travel(scenario)
        self.launch_actions = bool(launch_actions)
        self.order = tuple(
            sorted(
                scenario.fleet,
                key=lambda aircraft: (aircraft.arrival_time_min, aircraft.id),
            )
        )
        self._expert = assign_two_phase_slots(scenario)
        self._expert_launch: dict[str, str] = {}
        self._baseline_makespan = self._baseline_allocation()
        self.reset()

    def _baseline_allocation(self) -> float | None:
        if self._expert is None:
            return None
        allocation = greedy_two_phase(self.scenario, self.travel, self._expert)
        if not allocation.feasible:
            return None
        self._expert_launch = dict(allocation.launch_assignments)
        return allocation.makespan_min

    def reset(self) -> None:
        self.index = 0
        self.phase = "recovery"
        self.assignment: dict[str, str] = {}
        self.launch_assignment: dict[str, str] = {}
        self.used_slots: set[str] = set()
        self.done = False
        self.dead_end = False
        self.outcome: EpisodeOutcome | None = None

    @property
    def aircraft(self) -> AircraftSpecV2 | None:
        if self.index >= len(self.order):
            return None
        return self.order[self.index]

    def _row_order_ok(self, slot_id: str) -> bool:
        slot = self.scenario.slot_by_id[slot_id]
        row = self.scenario.row_by_id[slot.row]
        assigned = [
            self.scenario.slot_by_id[other]
            for other in self.assignment.values()
            if self.scenario.slot_by_id[other].row == slot.row
        ]
        if not assigned:
            return True
        candidate_index = row.slot_ids.index(slot_id)
        nearest_assigned = min(
            row.slot_ids.index(other.id) for other in assigned
        )
        return candidate_index < nearest_assigned

    def candidate_slots(self) -> tuple[str, ...]:
        aircraft = self.aircraft
        if aircraft is None or self.done:
            return ()
        if self.phase == "launch":
            slots = [
                slot_id
                for slot_id in self.travel.launch.get(aircraft.id, {})
                if slot_id not in self.scenario.deck_slot_ids
            ]
        else:
            slots = []
            for slot_id in self.travel.recovery.get(aircraft.id, {}):
                if (
                    slot_id in self.used_slots
                    or slot_id in self.scenario.deck_slot_ids
                ):
                    continue
                slot = self.scenario.slot_by_id[slot_id]
                if not aircraft.launch_required and slot.row != "R2":
                    continue
                if not self._row_order_ok(slot_id):
                    continue
                slots.append(slot_id)
        slots.sort(
            key=lambda slot_id: (
                self.scenario.slot_by_id[slot_id].row,
                self.scenario.slot_by_id[slot_id].index_in_row,
                slot_id,
            )
        )
        return tuple(slots)

    def expert_slot(self) -> str | None:
        aircraft = self.aircraft
        if aircraft is None or self._expert is None:
            return None
        if self.phase == "launch":
            return self._expert_launch.get(aircraft.id)
        return self._expert.get(aircraft.id)

    def expert_action_index(self) -> int | None:
        candidates = self.candidate_slots()
        slot = self.expert_slot()
        if slot is None or slot not in candidates:
            return None
        return candidates.index(slot)

    def step(self, slot_id: str) -> tuple[float, bool, dict[str, object]]:
        if self.done:
            raise RuntimeError("episode is already finished")
        candidates = self.candidate_slots()
        if slot_id not in candidates:
            raise ValueError(f"slot {slot_id!r} is not in the current action mask")
        aircraft = self.aircraft
        assert aircraft is not None
        if self.phase == "recovery":
            self.assignment[aircraft.id] = slot_id
            self.used_slots.add(slot_id)
            if self.launch_actions and aircraft.launch_required:
                self.phase = "launch"
                if not self.candidate_slots():
                    self.dead_end = True
                    return self._finish()
                return 0.0, False, {}
            self.index += 1
        else:
            self.launch_assignment[aircraft.id] = slot_id
            self.phase = "recovery"
            self.index += 1
        if self.index >= len(self.order):
            return self._finish()
        if not self.candidate_slots():
            self.dead_end = True
            return self._finish()
        return 0.0, False, {}

    def _finish(self) -> tuple[float, bool, dict[str, object]]:
        self.done = True
        needs_launch = [
            aircraft.id for aircraft in self.order if aircraft.launch_required
        ]
        launch_complete = all(
            aircraft_id in self.launch_assignment
            for aircraft_id in needs_launch
        )
        if self.launch_actions and not launch_complete:
            self.dead_end = True
        if self.dead_end or len(self.assignment) != len(self.order):
            outcome = EpisodeOutcome(
                valid=False,
                feasible=False,
                makespan_min=None,
                baseline_makespan_min=self._baseline_makespan,
                reward=-1.0,
                assignment=dict(self.assignment),
                launch_assignment=dict(self.launch_assignment),
                reason="dead_end",
            )
        else:
            allocation = greedy_two_phase(
                self.scenario,
                self.travel,
                self.assignment,
                self.launch_assignment if self.launch_actions else None,
            )
            feasible = allocation.feasible and allocation.makespan_min is not None
            if not feasible:
                outcome = EpisodeOutcome(
                    valid=True,
                    feasible=False,
                    makespan_min=None,
                    baseline_makespan_min=self._baseline_makespan,
                    reward=-1.0,
                    assignment=dict(self.assignment),
                    launch_assignment=dict(self.launch_assignment),
                    reason="allocation_infeasible",
                )
            else:
                makespan = float(allocation.makespan_min)
                baseline = self._baseline_makespan
                reward = (
                    1.0
                    if baseline is None
                    else max(-1.0, min(1.0, baseline / makespan - 1.0))
                )
                outcome = EpisodeOutcome(
                    valid=True,
                    feasible=True,
                    makespan_min=makespan,
                    baseline_makespan_min=baseline,
                    reward=reward,
                    assignment=dict(self.assignment),
                    launch_assignment=dict(self.launch_assignment),
                )
        self.outcome = outcome
        return outcome.reward, True, outcome.as_dict()

    def rollout(
        self,
        policy,
        *,
        deterministic: bool = True,
        device: str = "cpu",
    ) -> EpisodeOutcome:
        """Run one policy rollout and return the terminal outcome."""

        self.reset()
        while not self.done:
            candidates = self.candidate_slots()
            if not candidates:
                self.dead_end = True
                self._finish()
                break
            obs = self.observation()
            action_index = policy.act(
                obs, deterministic=deterministic, device=device
            )[0]
            self.step(candidates[action_index])
        assert self.outcome is not None
        return self.outcome

    def observation(self):
        from .observation import build_observation

        return build_observation(self)


def make_training_scenario(
    base: ScenarioV2,
    seed: int,
    *,
    arrival_jitter_min: float = 1.5,
    task_dropout_prob: float = 0.15,
) -> ScenarioV2:
    """Create a deterministic training variant of a base scenario.

    The deck, slots, row order and runway geometry stay fixed.  Arrival times
    and optional support tasks vary so the policy does not memorize one
    timetable.  All aircraft remain launch-required in the A-policy.
    """

    rng = np.random.default_rng(seed)
    tasks = ("fuel", "disarm", "arm", "ins")
    fleet: list[AircraftSpecV2] = []
    for aircraft in base.fleet:
        jitter = float(rng.uniform(-arrival_jitter_min, arrival_jitter_min))
        selected_tasks = tuple(
            task
            for task in tasks
            if rng.random() >= task_dropout_prob or task == "ins"
        )
        fleet.append(
            replace(
                aircraft,
                arrival_time_min=max(0.0, aircraft.arrival_time_min + jitter),
                tasks=selected_tasks,
                launch_required=True,
            )
        )
    return replace(base, fleet=tuple(fleet))


def sample_training_scenarios(
    base: ScenarioV2,
    seeds: Iterable[int],
) -> tuple[ScenarioV2, ...]:
    return tuple(make_training_scenario(base, seed) for seed in seeds)
