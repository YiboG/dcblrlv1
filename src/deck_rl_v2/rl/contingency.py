"""Contingency families and the action spaces their policies act on.

Every contingency in this project reduces to one of two structured decisions,
each with its own action space, observation, mask and checkpoint:

``slot``
    Which recovery slot the affected aircraft takes — an urgent arrival, a lost
    spot, an aircraft that must be re-spotted.  One-shot action.

``order``
    Which aircraft launches next — retasking with deadlines, a lost catapult,
    clearing a corridor.  Sequential permutation action, masked by row
    precedence.

Sharing this framework does not mean sharing one network.  The judged pipeline
never changes either: a policy action is only an input to the same
``greedy_two_phase`` / ``build_two_phase_mission`` / ``audit_plan`` /
``build_clearance_report`` chain, and a candidate that fails the audit, the
clearance check or the freeze gate is rejected in favour of the deterministic
plan.

Rewards are computed from the schedule the same pipeline produces, so training
and judging cannot drift apart:

``cost = 1000 * weighted_missed + 10 * weighted_tardiness + makespan``

and the reward is ``(baseline_cost - cost) / max(1, baseline_cost)`` — positive
only when the action beats the deterministic plan on that instance.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from deck_rl_v2.scenario import (
    AircraftSpecV2,
    ScenarioV2,
    apply_mission_input,
)

#: family -> action space.  ``blocked`` (a lost recovery spot) needs movable
#: deck aircraft to express the re-spotting decision and is not enabled yet.
FAMILY_ACTION_SPACE = {
    "insert": "slot",
    "deadline": "order",
    "corridor": "order",
}

FAMILIES = tuple(FAMILY_ACTION_SPACE)
ACTION_SPACES = ("slot", "order")

MISS_PENALTY = 1000.0
TARDINESS_WEIGHT = 10.0


@dataclass(frozen=True)
class ContingencyInstance:
    family: str
    action_space: str
    scenario: ScenarioV2
    seed: int
    freeze_min: float = 0.0
    context: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionOption:
    label: str
    features: tuple[float, ...]


# ---------------------------------------------------------------------------
# instances
# ---------------------------------------------------------------------------


_NOMINAL: dict[str, tuple[float, dict[str, float], dict[str, int]]] = {}


def nominal_times(
    scenario: ScenarioV2,
) -> tuple[float, dict[str, float], dict[str, int]]:
    """Makespan, per-aircraft launch completion and runway usage of the
    deterministic plan.  Cached per scenario name; used only to sample
    realistic contingencies, never as a reward.
    """

    key = scenario.name
    cached = _NOMINAL.get(key)
    if cached is not None:
        return cached
    from deck_rl_v2.two_phase import greedy_two_phase

    allocation = greedy_two_phase(scenario)
    launches = {
        aircraft_id: (row.launch_end_min or row.finish_min)
        for aircraft_id, row in allocation.schedules.items()
    }
    usage: dict[str, int] = {}
    for row in allocation.schedules.values():
        if row.runway_id:
            usage[row.runway_id] = usage.get(row.runway_id, 0) + 1
    value = (float(allocation.makespan_min or 0.0), launches, usage)
    if allocation.feasible:
        _NOMINAL[key] = value
    return value


def sample_instance(
    family: str, base: ScenarioV2, *, seed: int
) -> ContingencyInstance:
    if family not in FAMILY_ACTION_SPACE:
        raise ValueError(f"unknown family {family}")
    rng = random.Random(seed)
    if family == "insert":
        return _insert_instance(base, rng, seed)
    if family == "deadline":
        return _deadline_instance(base, rng, seed)
    return _corridor_instance(base, rng, seed)


def _insert_instance(base, rng, seed) -> ContingencyInstance:
    types = sorted({aircraft.type_name for aircraft in base.fleet})
    type_name = rng.choice(types)
    makespan, _launches, _usage = nominal_times(base)
    reference = max(1.0, makespan)
    landing = round(rng.uniform(0.15, 0.55) * reference, 2)
    tasks = rng.choice(
        [("fuel",), ("fuel", "ins"), ("fuel", "disarm", "arm", "ins")]
    )
    fuel_tons = round(rng.uniform(2.0, 4.0), 1)
    weapon_type = rng.choice(["A", "B", "C"])
    probe = AircraftSpecV2(
        id="probe",
        type_name=type_name,
        recovery_order=0,
        arrival_time_min=0.0,
        launch_required=True,
        tasks=tuple(tasks),
        fuel_tons=fuel_tons,
        weapon_type=weapon_type,
    )
    support = sum(
        base.task_rules.duration(task, probe) for task in tasks
    )
    deadline = round(landing + support + rng.uniform(4.0, 16.0), 2)
    flight = {
        "aircraft": f"X{seed % 1000:03d}",
        "type": type_name,
        "landing_time_min": landing,
        "takeoff_time_min": round(landing + 1.0, 2),
        "launch_deadline_min": deadline,
        "priority": rng.choice([1, 2]),
        "tasks": list(tasks),
        "fuel_tons": fuel_tons,
        "weapon_type": weapon_type,
        "recovery_order": max(
            (aircraft.recovery_order for aircraft in base.fleet), default=0
        )
        + 1,
    }
    return ContingencyInstance(
        family="insert",
        action_space="slot",
        scenario=apply_mission_input(base, flights=[flight]),
        seed=seed,
        freeze_min=landing,
        context={"flight": flight, "new_aircraft": flight["aircraft"]},
    )


def _deadline_instance(base, rng, seed) -> ContingencyInstance:
    launch_ids = [
        aircraft.id for aircraft in base.fleet if aircraft.launch_required
    ]
    if not launch_ids:
        raise ValueError("deadline family needs launch-required aircraft")
    count = max(1, min(len(launch_ids), rng.randint(1, 3)))
    chosen = set(rng.sample(launch_ids, count))
    fleet = []
    for aircraft in base.fleet:
        if aircraft.id in chosen:
            _makespan, launches, _usage = nominal_times(base)
            nominal = launches.get(aircraft.id, base.max_time_min * 0.5)
            fleet.append(
                replace(
                    aircraft,
                    launch_deadline_min=round(
                        nominal * rng.uniform(0.85, 1.10), 2
                    ),
                    priority=rng.choice([1, 2]),
                )
            )
        else:
            fleet.append(aircraft)
    scenario = replace(base, fleet=tuple(fleet))
    return ContingencyInstance(
        family="deadline",
        action_space="order",
        scenario=scenario,
        seed=seed,
        context={
            "deadlined": {
                aircraft.id: aircraft.launch_deadline_min
                for aircraft in scenario.fleet
                if aircraft.launch_deadline_min is not None
            }
        },
    )


def _corridor_instance(base, rng, seed) -> ContingencyInstance:
    if len(base.runways) < 2:
        raise ValueError("corridor family needs at least two runways")
    _makespan, _launches, usage = nominal_times(base)
    # Losing the most-used catapult is the case that actually bites; losing a
    # runway the plan barely uses would not create a real decision.
    ranked = sorted(usage, key=lambda key: (-usage[key], key))
    lost_id = ranked[0] if ranked else rng.choice(
        [item.id for item in base.runways]
    )
    lost = next(item for item in base.runways if item.id == lost_id)
    return ContingencyInstance(
        family="corridor",
        action_space="order",
        scenario=replace(
            base, runways=tuple(item for item in base.runways if item.id != lost.id)
        ),
        seed=seed,
        context={"lost_runway": lost.id},
    )


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------


_TRAVEL: dict[tuple, Any] = {}


def travel_for(scenario: ScenarioV2) -> Any:
    """Two-phase travel matrix, cached by the scenario's structure.

    ``_load_travel`` rebuilds the taxi and tow networks, which costs about a
    second; an episode queries it in several places, so it is cached by the
    structural key that actually changes its contents.
    """

    key = (
        scenario.name,
        tuple(aircraft.id for aircraft in scenario.fleet),
        tuple(runway.id for runway in scenario.runways),
        tuple(slot.id for slot in scenario.slots),
        len(scenario.deck_slot_ids),
    )
    cached = _TRAVEL.get(key)
    if cached is None:
        from deck_rl_v2.two_phase import _load_travel

        cached = _load_travel(scenario)
        _TRAVEL[key] = cached
    return cached


def slot_options(instance: ContingencyInstance) -> list[ActionOption]:
    from deck_rl_v2.insertion import _slot_choices

    scenario = instance.scenario
    new_id = instance.context["new_aircraft"]
    reachable = set(travel_for(scenario).recovery.get(new_id, {}))
    slots = [
        slot_id
        for slot_id in _slot_choices(scenario, new_id, 0)
        if slot_id in reachable
    ]
    counts: dict[str, int] = {}
    for aircraft in scenario.fleet:
        if aircraft.initial_slot is not None:
            counts[aircraft.initial_slot] = counts.get(aircraft.initial_slot, 0) + 1
    options: list[ActionOption] = []
    for slot_id in slots:
        slot = scenario.slot_by_id[slot_id]
        row = scenario.row_by_id[slot.row]
        index = row.slot_ids.index(slot_id)
        options.append(
            ActionOption(
                label=slot_id,
                features=(
                    index / max(1, len(row.slot_ids) - 1),
                    len(row.slot_ids) / 6.0,
                    1.0 if slot_id in scenario.deck_slot_ids else 0.0,
                    slot.pose.x / max(1.0, scenario.max_time_min),
                    slot.pose.y / 100.0,
                    math.sin(math.radians(slot.pose.heading_deg)),
                    math.cos(math.radians(slot.pose.heading_deg)),
                    counts.get(slot_id, 0) / 2.0,
                ),
            )
        )
    return options


def order_options(
    instance: ContingencyInstance, placed: Iterable[str]
) -> tuple[list[ActionOption], list[int]]:
    """Legal next aircraft (row head only) with a mask over all remaining."""

    from deck_rl_v2.two_phase import assign_two_phase_slots

    scenario = instance.scenario
    assignment = assign_two_phase_slots(scenario) or {}
    placed_set = set(placed)
    remaining = [
        aircraft.id
        for aircraft in scenario.fleet
        if aircraft.launch_required and aircraft.id not in placed_set
    ]
    head: dict[str, str] = {}
    for aircraft_id in remaining:
        slot_id = assignment.get(aircraft_id)
        if slot_id is None:
            continue
        row_id = scenario.slot_by_id[slot_id].row
        index = scenario.row_by_id[row_id].slot_ids.index(slot_id)
        current = head.get(row_id)
        if current is None:
            head[row_id] = aircraft_id
        else:
            current_index = scenario.row_by_id[row_id].slot_ids.index(
                assignment[current]
            )
            if index < current_index:
                head[row_id] = aircraft_id
    legal = set(head.values())
    horizon = max(1.0, scenario.max_time_min)
    options: list[ActionOption] = []
    mask: list[int] = []
    for aircraft_id in remaining:
        aircraft = scenario.aircraft_by_id[aircraft_id]
        deadline = aircraft.launch_deadline_min
        options.append(
            ActionOption(
                label=aircraft_id,
                features=(
                    1.0 if aircraft_id in legal else 0.0,
                    0.0 if deadline is None else 1.0,
                    0.0
                    if deadline is None
                    else min(1.0, max(0.0, deadline / horizon)),
                    aircraft.priority / 3.0,
                    aircraft.arrival_time_min / horizon,
                    len(remaining) / max(1, len(scenario.fleet)),
                    len(placed_set) / max(1, len(scenario.fleet)),
                ),
            )
        )
        mask.append(1 if aircraft_id in legal else 0)
    if not any(mask):
        mask = [1] * len(options)
    return options, mask


def order_from_actions(labels: list[str], instance: ContingencyInstance) -> list[str]:
    """Append any aircraft the policy never picked (safety completion)."""

    placed = list(labels)
    pending = [
        aircraft.id
        for aircraft in instance.scenario.fleet
        if aircraft.launch_required and aircraft.id not in placed
    ]
    return placed + pending


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


#: The list scheduler commits one candidate at a time and advances the shared
#: movement lane to that candidate's end, so picking a much later candidate
#: would idle the lane.  A policy may therefore only reorder candidates that
#: are ready within this window; earlier work is never skipped.
ORDER_TIE_WINDOW_MIN = 0.5


def _dispatch_from_order(order: list[str]) -> Callable[[dict], int]:
    rank = {aircraft_id: index for index, aircraft_id in enumerate(order)}

    def policy(snapshot: dict) -> int:
        choices = snapshot["candidates"]
        earliest = min(choice[0] for choice in choices)
        eligible = [
            index
            for index, choice in enumerate(choices)
            if choice[0] <= earliest + ORDER_TIE_WINDOW_MIN
        ]
        return min(
            eligible,
            key=lambda index: (
                rank.get(choices[index][2], len(rank)),
                choices[index][0],
                index,
            ),
        )

    return policy


def _assignment_for(instance: ContingencyInstance, slot_id: str | None) -> dict:
    """Recovery assignment with the action's slot forced.

    The action only decides the new aircraft's slot; everyone else is matched
    into the rest of the pool in the deterministic order, so a swap can never
    put an aircraft into a slot its type cannot use.
    """

    from deck_rl_v2.two_phase import assign_two_phase_slots, recovery_slot_ids

    scenario = instance.scenario
    if instance.action_space != "slot":
        assignment = assign_two_phase_slots(scenario)
        if assignment is None:
            raise ValueError(f"{instance.family}: no feasible recovery assignment")
        return assignment

    if slot_id is None:
        raise ValueError("slot action requires a slot id")
    new_id = instance.context["new_aircraft"]
    pool = [
        item
        for item in recovery_slot_ids(scenario)
        if item in scenario.slot_by_id and item not in scenario.deck_slot_ids
    ]
    assignment = {new_id: slot_id}
    others = sorted(
        (aircraft for aircraft in scenario.fleet if aircraft.id != new_id),
        key=lambda aircraft: (aircraft.arrival_time_min, aircraft.id),
    )
    for aircraft in others:
        choice = next(
            (
                item
                for item in pool
                if item not in assignment.values()
                and aircraft.type_name
                in scenario.slot_by_id[item].supported_types
            ),
            None,
        )
        if choice is None:
            raise ValueError(f"{aircraft.id}: no recovery slot left after forcing {slot_id}")
        assignment[aircraft.id] = choice
    return assignment


def cost_from_allocation(scenario: ScenarioV2, allocation) -> float:
    from deck_rl_v2.deadlines import assess_deadlines

    if allocation is None or not allocation.feasible:
        return math.inf
    report = assess_deadlines(scenario, allocation)
    missed = sum(
        (1 + entry.priority) for entry in report.entries if not entry.met
    )
    return (
        MISS_PENALTY * missed
        + TARDINESS_WEIGHT * report.weighted_tardiness_min
        + float(allocation.makespan_min or 0.0)
    )


def baseline_action(instance: ContingencyInstance) -> dict[str, Any]:
    """The deterministic answer for this instance."""

    if instance.action_space == "slot":
        from deck_rl_v2.two_phase import assign_two_phase_slots

        assignment = assign_two_phase_slots(instance.scenario) or {}
        return {"slot_id": assignment.get(instance.context["new_aircraft"])}
    from deck_rl_v2.two_phase import _launch_phase_order, assign_two_phase_slots

    scenario = instance.scenario
    assignment = assign_two_phase_slots(scenario) or {}
    aircraft = [item for item in scenario.fleet if item.launch_required]
    support_end = {item.id: item.arrival_time_min for item in aircraft}
    return {
        "order": _launch_phase_order(
            scenario, aircraft, assignment, support_end, deadline_aware=True
        )
    }


def evaluate(
    instance: ContingencyInstance,
    *,
    slot_id: str | None = None,
    order: list[str] | None = None,
    exact: bool = False,
) -> dict[str, Any]:
    """Score one action; ``exact`` runs the full replay, audit and clearance."""

    from deck_rl_v2.allocator import _runway_duration
    from deck_rl_v2.deadlines import assess_deadlines
    from deck_rl_v2.two_phase import greedy_two_phase

    scenario = instance.scenario
    assignment = _assignment_for(instance, slot_id)
    allocation = greedy_two_phase(
        scenario,
        travel_for(scenario),
        assignment,
        dispatch_policy=_dispatch_from_order(order) if order else None,
    )
    cost = cost_from_allocation(scenario, allocation)
    payload: dict[str, Any] = {
        "cost": cost,
        "makespan_min": None if allocation is None else allocation.makespan_min,
        "deadlines": (
            None
            if allocation is None or not allocation.feasible
            else assess_deadlines(scenario, allocation)
        ),
        "feasible": bool(allocation is not None and allocation.feasible),
        "reason": "",
        "plan": None,
        "audit": None,
        "clearance": None,
    }
    if not exact or not payload["feasible"]:
        return payload

    from deck_rl_v2.clearance import build_clearance_report
    from deck_rl_v2.mission import PlanBuildFailure
    from deck_rl_v2.pipeline import audit_plan
    from deck_rl_v2.two_phase import build_two_phase_mission

    plan = build_two_phase_mission(
        scenario, allocation, launch_order=order if order else None
    )
    if isinstance(plan, PlanBuildFailure):
        payload.update(feasible=False, reason=f"path replay: {plan.reason}")
        return payload
    audit = audit_plan(scenario, plan, dt_min=scenario.dt_min)
    clearance = build_clearance_report(scenario, plan)
    ok = plan.valid and audit.ok and clearance.ok
    payload.update(
        feasible=ok,
        plan=plan,
        audit=audit,
        clearance=clearance,
        makespan_min=plan.makespan_min,
        deadlines=plan.deadlines,
        cost=(
            MISS_PENALTY
            * sum(
                (1 + entry.priority)
                for entry in (plan.deadlines.entries if plan.deadlines else ())
                if not entry.met
            )
            + TARDINESS_WEIGHT
            * (plan.deadlines.weighted_tardiness_min if plan.deadlines else 0.0)
            + plan.makespan_min
        ),
        reason=""
        if ok
        else (audit.issues[:1] or clearance.violations[:1] or ["invalid"])[0],
    )
    return payload
