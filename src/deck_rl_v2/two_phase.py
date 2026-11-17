"""Two-phase parking: recovery park -> support -> tow -> launch park -> launch.

The one-phase allocator assigns a single slot for the whole cycle.  This module
adds recovery, support, relocation and launch phases. Site roles or explicit
business pools select candidate positions; row names/indexes never establish
accessibility. Occupied footprints and concrete curves decide physical access.

The CP-SAT model schedules recovery, support, relocation and launch with
optional slot-occupancy intervals, so a recovery slot is free as soon as the
relocation starts and a launch slot is free again after the launch. Inputs with
a global recovery barrier cannot reuse a support site within that batch.
"""

from __future__ import annotations

from .algorithms import algorithm_entry

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ortools.sat.python import cp_model

from deck_rl.domain import Pose

from .allocator import (
    SCALE,
    AircraftSchedule,
    AllocationResult,
    TravelOption,
    _runway_duration,
    _scaled,
    _task_pairs,
    _unscaled,
    schedule_support_tasks,
    add_instance_resource_constraints,
    add_task_mutex_constraints,
)
from .mission import _deadline_report
from .path_network import (
    build_takeoff_track,
    build_taxi_network,
    build_tow_network,
    runway_node,
    slot_node,
)
from .scenario import ScenarioV2



@dataclass(frozen=True)
class TwoPhaseTravel:
    recovery: dict[str, dict[str, float]]
    relocation: dict[tuple[str, str], float]
    launch: dict[str, dict[str, tuple[float, str]]]
    #: aircraft -> launch slot -> runway -> taxi duration.  Every reachable
    #: combination is kept so the scheduler can spread take-offs over the four
    #: catapults instead of queueing every aircraft behind the shortest one.
    launch_by_runway: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=dict
    )
    relocation_by_type: dict[str, dict[tuple[str, str], float]] = field(default_factory=dict)

    def relocation_time(self, type_name: str, left: str, right: str) -> float | None:
        if self.relocation_by_type:
            return self.relocation_by_type.get(type_name, {}).get((left, right))
        return self.relocation.get((left, right))

    def launch_options(self, aircraft_id: str, slot_id: str) -> dict[str, float]:
        """Taxi duration per runway for one aircraft/slot, best first."""

        options = self.launch_by_runway.get(aircraft_id, {}).get(slot_id)
        if options:
            return dict(options)
        primary = self.launch.get(aircraft_id, {}).get(slot_id)
        if primary is None:
            return {}
        return {primary[1]: primary[0]}


def _configured_two_phase_slots(scenario: ScenarioV2) -> dict[str, tuple[str, ...]] | None:
    """Optional explicit pools for layouts whose IDs differ from the legacy demo."""
    raw = scenario.metadata.get("two_phase_slots")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("metadata.two_phase_slots must be a mapping")
    result = {}
    for key in ("recovery", "launch"):
        values = raw.get(key)
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"metadata.two_phase_slots.{key} must be a nonempty list")
        values = tuple(str(value) for value in values)
        if len(values) != len(set(values)):
            raise ValueError(f"metadata.two_phase_slots.{key} contains duplicate slot IDs")
        missing = set(values) - set(scenario.slot_by_id)
        if missing:
            raise ValueError(f"metadata.two_phase_slots.{key}: unknown slots {sorted(missing)}")
        result[key] = values
    return result


def recovery_slot_ids(scenario: ScenarioV2) -> tuple[str, ...]:
    configured = _configured_two_phase_slots(scenario)
    if configured is not None:
        return configured["recovery"]
    return tuple(slot.id for slot in scenario.slots
                 if {"recovery_slot", "support_slot"}.intersection(slot.roles))


def launch_slot_ids(scenario: ScenarioV2) -> tuple[str, ...]:
    configured = _configured_two_phase_slots(scenario)
    if configured is not None:
        return configured["launch"]
    explicit = tuple(slot.id for slot in scenario.slots
                     if {"launch_staging", "relocation_target"}.intersection(slot.roles))
    # Legacy inputs did not distinguish staging roles. Their support positions
    # may serve either phase; physical occupancy, not a naming convention,
    # decides whether any proposed use is currently possible.
    return explicit or tuple(slot.id for slot in scenario.slots)


def recovery_entry_blockers(scenario: ScenarioV2) -> dict[str, frozenset[str]]:
    """Sites whose parked footprint blocks a later actual recovery aircraft.

    Under the BaseData batch barrier, recovered aircraft cannot move out until
    every recovery finishes. Protect the physical entry and its mandatory
    straight segment, independent of site labels or grouping rows.
    """
    if not scenario.metadata.get('basedata'):
        return {}
    from deck_rl.domain import Pose
    from .geometry import aircraft_polygon, collision_form_for_movement
    from .mission import SWEEP_MARGIN_M
    from shapely.ops import unary_union

    entry = next(p.pose for p in scenario.keypoints if p.id == 'recovery_entry')
    length = scenario.recovery_initial_straight_m
    steps = max(1, int(math.ceil(length / .25)))
    theta = math.radians(entry.heading_deg)
    poses = [Pose(entry.x + length*i/steps*math.cos(theta),
                  entry.y + length*i/steps*math.sin(theta), entry.heading_deg)
             for i in range(steps+1)]
    # Translation sweeps of every outline edge are exact for a straight leg.
    from shapely.geometry import Polygon
    form = collision_form_for_movement('recovery', scenario.collision_wings)
    entry_shapes = {}
    for kind in {a.type_name for a in scenario.fleet}:
        first = aircraft_polygon(scenario.aircraft_types[kind], poses[0], form=form)
        last = aircraft_polygon(scenario.aircraft_types[kind], poses[-1], form=form)
        edges = [first, last]
        a, b = list(first.exterior.coords), list(last.exterior.coords)
        for i in range(len(a)-1):
            quad = Polygon([a[i], a[i+1], b[i+1], b[i]])
            if quad.area > 1e-12:
                edges.append(quad)
        entry_shapes[kind] = unary_union(edges)
    order = sorted(scenario.fleet, key=lambda a: (a.recovery_order, a.id))
    result = {}
    for index, aircraft in enumerate(order):
        later_types = {a.type_name for a in order[index+1:]}
        blocked = set()
        for sid in recovery_slot_ids(scenario):
            parked = aircraft_polygon(scenario.aircraft_types[aircraft.type_name], scenario.slot_by_id[sid].pose)
            if any(parked.distance(entry_shapes[kind]) < scenario.clearance_m + SWEEP_MARGIN_M - 1e-6
                   for kind in later_types):
                blocked.add(sid)
        result[aircraft.id] = frozenset(blocked)
    return result


def _load_travel(scenario: ScenarioV2) -> TwoPhaseTravel:
    from .geometry import aircraft_polygon
    from .mission import SWEEP_MARGIN_M

    static_obstacles = tuple(
        aircraft_polygon(scenario.aircraft_types[a.type_name], scenario.slot_by_id[a.slot_id].pose,
                         margin_m=scenario.clearance_m + SWEEP_MARGIN_M, form=a.wings)
        for a in scenario.deck_aircraft
    )
    taxi = {
        type_name: build_taxi_network(scenario, type_name, wings=scenario.collision_wings)
        for type_name in scenario.aircraft_types
    }
    tow = {
        type_name: build_tow_network(scenario, type_name)
        for type_name in scenario.aircraft_types
    }
    entry_pose = next(
        point.pose for point in scenario.keypoints if point.id == "recovery_entry"
    )
    recovery: dict[str, dict[str, float]] = {}
    launch: dict[str, dict[str, tuple[float, str]]] = {}
    launch_by_runway: dict[str, dict[str, dict[str, float]]] = {}
    relocation: dict[tuple[str, str], float] = {}
    recovery_ids = recovery_slot_ids(scenario)
    launch_ids = launch_slot_ids(scenario)
    entry_protected = recovery_entry_blockers(scenario)
    for aircraft in scenario.fleet:
        network = taxi[aircraft.type_name]
        recovery[aircraft.id] = {}
        for slot_id in recovery_ids:
            if slot_id in entry_protected.get(aircraft.id, ()):
                continue
            if any(scenario.sites_conflict(slot_id, occupied) for occupied in scenario.deck_slot_ids):
                continue
            slot = scenario.slot_by_id[slot_id]
            if aircraft.type_name not in slot.supported_types:
                continue
            if not scenario.task_rules.supports(aircraft.tasks, slot_id):
                continue
            path = network.plan_recovery(
                entry_pose,
                slot.pose,
                initial_straight_m=scenario.recovery_initial_straight_m,
                obstacles=static_obstacles,
            )
            if path is not None:
                recovery[aircraft.id][slot_id] = path.duration_min
        launch[aircraft.id] = {}
        launch_by_runway[aircraft.id] = {}
        if aircraft.launch_required:
            for slot_id in launch_ids:
                if any(scenario.sites_conflict(slot_id, occupied) for occupied in scenario.deck_slot_ids):
                    continue
                slot = scenario.slot_by_id[slot_id]
                if aircraft.type_name not in slot.supported_types:
                    continue
                per_runway: dict[str, float] = {}
                for runway in scenario.runways:
                    if not scenario.runway_allowed(aircraft.id, runway.id):
                        continue
                    if scenario.metadata.get('basedata') and runway.id != slot_id:
                        continue
                    path = network.plan_launch(
                        slot.pose,
                        runway.entry_pose,
                        runway.heading_deg,
                        final_straight_m=scenario.launch_final_straight_m,
                        obstacles=static_obstacles,
                    )
                    if path is None:
                        continue
                    per_runway[runway.id] = path.duration_min
                if not per_runway:
                    continue
                launch_by_runway[aircraft.id][slot_id] = per_runway
                runway_id, duration = min(
                    per_runway.items(), key=lambda item: (item[1], item[0])
                )
                launch[aircraft.id][slot_id] = (duration, runway_id)

    relocation_by_type = {}
    for type_name in {aircraft.type_name for aircraft in scenario.fleet}:
        network = tow[type_name]
        relocation_by_type[type_name] = {}
        for left in recovery_ids:
            for right in launch_ids:
                path = network.shortest_path(
                    slot_node(left), slot_node(right), obstacles=static_obstacles
                )
                if path is not None:
                    relocation_by_type[type_name][(left, right)] = path.duration_min
                    relocation.setdefault((left, right), path.duration_min)

    return TwoPhaseTravel(
        recovery=recovery,
        relocation=relocation,
        launch=launch,
        launch_by_runway=launch_by_runway,
        relocation_by_type=relocation_by_type,
    )


def allocate_two_phase(
    scenario: ScenarioV2,
    *,
    max_time_seconds: float = 60.0,
    seed: int = 7,
    forbidden: tuple[tuple[str, str], ...] = (),
) -> AllocationResult:
    from .algorithms import validate_selection
    validate_selection(scenario,'two_phase_cp')
    started = time.perf_counter()
    travel = _load_travel(scenario)
    # A forbidden pair must also be absent from the deterministic fallback.
    # Otherwise a timed-out CP repair can return precisely the failed route.
    for aircraft_id, slot_id in forbidden:
        travel.recovery.get(aircraft_id, {}).pop(slot_id, None)
        travel.launch.get(aircraft_id, {}).pop(slot_id, None)
        travel.launch_by_runway.get(aircraft_id, {}).pop(slot_id, None)
    if scenario.metadata.get('basedata'):
        distinct = set().union(*(set(options) for options in travel.recovery.values()))
        if len(distinct) < len(scenario.fleet):
            # A necessary counting bound under the replay's recovery barrier;
            # this is not a claim that rolling recovery/launch is impossible.
            return AllocationResult(
                status='model_infeasible', assignments={}, schedules={},
                makespan_min=None, objective=None, best_bound=None,
                solver='two-phase-support-capacity-bound',
                wall_seconds=time.perf_counter() - started, travel={},
                notes=(f'{len(scenario.fleet)} aircraft require distinct recovery/support sites '
                       f'under the current replay barrier, but only {len(distinct)} '
                       'resource-compatible reachable sites are available.',),
            )
    greedy = greedy_two_phase(scenario, travel)
    recovery_ids = recovery_slot_ids(scenario)
    launch_ids = launch_slot_ids(scenario)
    horizon = _scaled(scenario.max_time_min)
    aircraft_list = list(scenario.fleet)

    for aircraft in aircraft_list:
        if not travel.recovery.get(aircraft.id):
            return AllocationResult(
                status="model_infeasible",
                assignments={},
                schedules={},
                makespan_min=None,
                objective=None,
                best_bound=None,
                solver="cp-sat-two-phase",
                wall_seconds=time.perf_counter() - started,
                travel={},
                notes=(f"{aircraft.id}: no reachable recovery slot",),
            )
        if aircraft.launch_required and not travel.launch.get(aircraft.id):
            return AllocationResult(
                status="model_infeasible",
                assignments={},
                schedules={},
                makespan_min=None,
                objective=None,
                best_bound=None,
                solver="cp-sat-two-phase",
                wall_seconds=time.perf_counter() - started,
                travel={},
                notes=(f"{aircraft.id}: no reachable launch slot",),
            )

    model = cp_model.CpModel()
    x: dict[tuple[str, str], cp_model.IntVar] = {}
    y: dict[tuple[str, str], cp_model.IntVar] = {}
    z: dict[tuple[str, str, str], cp_model.IntVar] = {}
    # Catapult choice: every launch slot reaches several runways, and each
    # runway queues independently, so the model selects a runway per aircraft
    # instead of forcing one global take-off sequence.
    w: dict[tuple[str, str], cp_model.IntVar] = {}
    v: dict[tuple[str, str, str], cp_model.IntVar] = {}
    runway_ids = [runway.id for runway in scenario.runways]
    for aircraft in aircraft_list:
        for slot_id in travel.recovery[aircraft.id]:
            x[(aircraft.id, slot_id)] = model.NewBoolVar(
                f"x_{aircraft.id}_{slot_id}"
            )
        if aircraft.launch_required:
            for slot_id in travel.launch[aircraft.id]:
                y[(aircraft.id, slot_id)] = model.NewBoolVar(
                    f"y_{aircraft.id}_{slot_id}"
                )
            reachable_runways = [
                runway_id
                for runway_id in runway_ids
                if any(
                    runway_id in travel.launch_options(aircraft.id, slot_id)
                    for slot_id in travel.launch[aircraft.id]
                )
            ]
            for runway_id in reachable_runways:
                w[(aircraft.id, runway_id)] = model.NewBoolVar(
                    f"w_{aircraft.id}_{runway_id}"
                )
            model.Add(
                sum(w[(aircraft.id, runway_id)] for runway_id in reachable_runways)
                == 1
            )
            for slot_id in travel.launch[aircraft.id]:
                for runway_id in reachable_runways:
                    if runway_id not in travel.launch_options(aircraft.id, slot_id):
                        model.Add(
                            y[(aircraft.id, slot_id)]
                            + w[(aircraft.id, runway_id)]
                            <= 1
                        )
                        continue
                    variable = model.NewBoolVar(
                        f"v_{aircraft.id}_{slot_id}_{runway_id}"
                    )
                    v[(aircraft.id, slot_id, runway_id)] = variable
                    model.AddMultiplicationEquality(
                        variable,
                        [
                            y[(aircraft.id, slot_id)],
                            w[(aircraft.id, runway_id)],
                        ],
                    )
                model.Add(
                    sum(
                        v[(aircraft.id, slot_id, runway_id)]
                        for runway_id in reachable_runways
                        if (aircraft.id, slot_id, runway_id) in v
                    )
                    == y[(aircraft.id, slot_id)]
                )
        model.Add(
            sum(
                x[(aircraft.id, slot_id)]
                for slot_id in travel.recovery[aircraft.id]
            )
            == 1
        )
        if aircraft.launch_required:
            model.Add(
                sum(
                    y[(aircraft.id, slot_id)]
                    for slot_id in travel.launch[aircraft.id]
                )
                == 1
            )
            for recovery_id in travel.recovery[aircraft.id]:
                for launch_id in travel.launch[aircraft.id]:
                    if travel.relocation_time(aircraft.type_name, recovery_id, launch_id) is None:
                        model.Add(
                            x[(aircraft.id, recovery_id)]
                            + y[(aircraft.id, launch_id)]
                            <= 1
                        )
                        continue
                    variable = model.NewBoolVar(
                        f"z_{aircraft.id}_{recovery_id}_{launch_id}"
                    )
                    z[(aircraft.id, recovery_id, launch_id)] = variable
                    model.AddMultiplicationEquality(
                        variable,
                        [x[(aircraft.id, recovery_id)], y[(aircraft.id, launch_id)]],
                    )
            model.Add(sum(z[(aircraft.id, recovery_id, launch_id)]
                          for (aid, recovery_id, launch_id) in z
                          if aid == aircraft.id) == 1)

    if scenario.metadata.get('basedata'):
        # Replay currently keeps a global recovery/support barrier before
        # relocation. Under that contract no recovery site can be time-shared.
        for slot_id in recovery_ids:
            model.Add(sum(value for (aid, sid), value in x.items() if sid == slot_id) <= 1)

    for aircraft_id, slot_id in forbidden:
        if (aircraft_id, slot_id) in x:
            model.Add(x[(aircraft_id, slot_id)] == 0)
        if (aircraft_id, slot_id) in y:
            model.Add(y[(aircraft_id, slot_id)] == 0)

    if scenario.metadata.get('basedata'):
        from .geometry import aircraft_polygon, collision_form_for_movement
        from .mission import SWEEP_MARGIN_M
        ordered = sorted(aircraft_list, key=lambda a: (a.recovery_order, a.id))
        parked_shapes, arriving_shapes = {}, {}
        form = collision_form_for_movement('recovery', scenario.collision_wings)
        for aircraft in ordered:
            for sid in travel.recovery[aircraft.id]:
                key = (aircraft.type_name, sid)
                if key not in parked_shapes:
                    parked_shapes[key] = aircraft_polygon(scenario.aircraft_types[aircraft.type_name], scenario.slot_by_id[sid].pose)
                    arriving_shapes[key] = aircraft_polygon(scenario.aircraft_types[aircraft.type_name], scenario.slot_by_id[sid].pose, form=form)
        for index, earlier in enumerate(ordered):
            for later in ordered[index+1:]:
                for left in travel.recovery[earlier.id]:
                    for right in travel.recovery[later.id]:
                        if parked_shapes[earlier.type_name, left].distance(arriving_shapes[later.type_name, right]) < scenario.clearance_m + SWEEP_MARGIN_M - 1e-6:
                            # Every earlier recovered aircraft is still parked
                            # when this later aircraft arrives with wings open.
                            model.Add(x[earlier.id, left] + x[later.id, right] <= 1)

    recovery_start: dict[str, cp_model.IntVar] = {}
    recovery_duration: dict[str, cp_model.IntVar] = {}
    recovery_end: dict[str, cp_model.IntVar] = {}
    support_end: dict[str, cp_model.IntVar] = {}
    task_starts: dict[tuple[str, str], cp_model.IntVar] = {}
    task_ends: dict[tuple[str, str], cp_model.IntVar] = {}
    resource_intervals: dict[str, list[cp_model.IntervalVar]] = {}

    for aircraft in aircraft_list:
        arrival = _scaled(aircraft.arrival_time_min)
        start = model.NewIntVar(arrival, horizon, f"rs_{aircraft.id}")
        duration = model.NewIntVar(0, horizon, f"rd_{aircraft.id}")
        model.Add(
            duration
            == sum(
                _scaled(value) * x[(aircraft.id, slot_id)]
                for slot_id, value in travel.recovery[aircraft.id].items()
            )
        )
        end = model.NewIntVar(0, horizon, f"re_{aircraft.id}")
        model.Add(end == start + duration)
        recovery_start[aircraft.id] = start
        recovery_duration[aircraft.id] = duration
        recovery_end[aircraft.id] = end

        pairs = _task_pairs(scenario, aircraft)
        support_end[aircraft.id] = model.NewIntVar(
            0, horizon, f"se_{aircraft.id}"
        )
        if not pairs:
            model.Add(support_end[aircraft.id] == end)
            continue
        for task, task_duration, resource in pairs:
            task_start = model.NewIntVar(
                0, horizon, f"ts_{aircraft.id}_{task}"
            )
            task_end = model.NewIntVar(0, horizon, f"te_{aircraft.id}_{task}")
            model.Add(task_end == task_start + _scaled(task_duration))
            model.Add(task_start >= end)
            task_starts[(aircraft.id, task)] = task_start
            task_ends[(aircraft.id, task)] = task_end
            model.Add(support_end[aircraft.id] >= task_end)
            add_instance_resource_constraints(
                model, scenario, aircraft, task, task_start, task_end, task_duration,
                {sid: x[(aircraft.id, sid)] for sid in travel.recovery[aircraft.id]}, resource_intervals,
            )
        add_task_mutex_constraints(model, scenario, aircraft, task_starts, task_ends)
        for task, _, _ in pairs:
            for predecessor in scenario.task_rules.predecessors(
                task, aircraft.tasks
            ):
                model.Add(
                    task_starts[(aircraft.id, task)]
                    >= task_ends[(aircraft.id, predecessor)]
                )

    for resource, intervals in resource_intervals.items():
        capacity = (1 if scenario.task_rules.fixed_resources else scenario.task_rules.capacities.get(resource, 1))
        model.AddCumulative(intervals, [1] * len(intervals), int(capacity))

    relocation_start: dict[str, cp_model.IntVar] = {}
    relocation_duration: dict[str, cp_model.IntVar] = {}
    relocation_end: dict[str, cp_model.IntVar] = {}
    park_end: dict[str, cp_model.IntVar] = {}
    launch_move_start: dict[str, cp_model.IntVar] = {}
    launch_move_duration: dict[str, cp_model.IntVar] = {}
    launch_move_end: dict[str, cp_model.IntVar] = {}
    launch_start: dict[str, cp_model.IntVar] = {}
    launch_end: dict[str, cp_model.IntVar] = {}
    launch_window: dict[str, cp_model.IntVar] = {}
    finish: dict[str, cp_model.IntVar] = {}
    deadline_tardiness: dict[str, cp_model.IntVar] = {}

    if scenario.metadata.get('layout_input'):
        arrival_order = sorted(aircraft_list, key=lambda a: (a.recovery_order, a.id))
        for previous, current in zip(arrival_order, arrival_order[1:]):
            model.Add(recovery_start[current.id] >= recovery_start[previous.id]
                      + _scaled(scenario.recovery_interval_min))

    for aircraft in aircraft_list:
        park_end[aircraft.id] = model.NewIntVar(
            0, horizon, f"pe_{aircraft.id}"
        )
        if not aircraft.launch_required:
            model.Add(park_end[aircraft.id] == horizon)
            finish[aircraft.id] = support_end[aircraft.id]
            continue

        relocation_start[aircraft.id] = model.NewIntVar(
            0, horizon, f"rels_{aircraft.id}"
        )
        relocation_duration[aircraft.id] = model.NewIntVar(
            0, horizon, f"reld_{aircraft.id}"
        )
        relocation_end[aircraft.id] = model.NewIntVar(
            0, horizon, f"rele_{aircraft.id}"
        )
        model.Add(relocation_start[aircraft.id] >= support_end[aircraft.id])
        model.Add(
            relocation_duration[aircraft.id]
            == sum(
                _scaled(travel.relocation_time(aircraft.type_name, recovery_id, launch_id))
                * z[(aircraft.id, recovery_id, launch_id)]
                for (aid, recovery_id, launch_id) in z
                if aid == aircraft.id
            )
        )
        model.Add(
            relocation_end[aircraft.id]
            == relocation_start[aircraft.id] + relocation_duration[aircraft.id]
        )
        model.Add(park_end[aircraft.id] == relocation_start[aircraft.id])

        launch_move_start[aircraft.id] = model.NewIntVar(
            0, horizon, f"lms_{aircraft.id}"
        )
        launch_move_duration[aircraft.id] = model.NewIntVar(
            0, horizon, f"lmd_{aircraft.id}"
        )
        launch_move_end[aircraft.id] = model.NewIntVar(
            0, horizon, f"lme_{aircraft.id}"
        )
        model.Add(launch_move_start[aircraft.id] >= relocation_end[aircraft.id])
        model.Add(
            launch_move_duration[aircraft.id]
            == sum(
                _scaled(duration) * v[(aircraft.id, launch_id, runway_id)]
                for launch_id in travel.launch[aircraft.id]
                for runway_id, duration in travel.launch_options(
                    aircraft.id, launch_id
                ).items()
                if (aircraft.id, launch_id, runway_id) in v
            )
        )
        model.Add(
            launch_move_end[aircraft.id]
            == launch_move_start[aircraft.id] + launch_move_duration[aircraft.id]
        )
        launch_start[aircraft.id] = model.NewIntVar(
            0, horizon, f"ls_{aircraft.id}"
        )
        launch_end[aircraft.id] = model.NewIntVar(
            0, horizon, f"le_{aircraft.id}"
        )
        launch_window[aircraft.id] = model.NewIntVar(
            0, horizon, f"lw_{aircraft.id}"
        )
        model.Add(
            launch_window[aircraft.id]
            == sum(
                _scaled(_runway_duration(scenario, runway_id))
                * w[(aircraft.id, runway_id)]
                for runway_id in runway_ids
                if (aircraft.id, runway_id) in w
            )
        )
        model.Add(launch_start[aircraft.id] >= launch_move_end[aircraft.id])
        if aircraft.takeoff_time_min is not None:
            model.Add(
                launch_start[aircraft.id]
                >= _scaled(aircraft.takeoff_time_min)
            )
        model.Add(
            launch_end[aircraft.id]
            == launch_start[aircraft.id] + launch_window[aircraft.id]
        )
        finish[aircraft.id] = launch_end[aircraft.id]
        if aircraft.launch_deadline_min is not None:
            tardy = model.NewIntVar(0, horizon, f"tardy_{aircraft.id}")
            model.Add(
                tardy
                >= launch_end[aircraft.id]
                - _scaled(aircraft.launch_deadline_min)
            )
            deadline_tardiness[aircraft.id] = tardy

    # Recovery-slot occupancy: recovery end -> relocation start (or support end
    # for a non-launch aircraft).  A slot can be reused after the tow starts.
    recovery_slot_intervals: dict[str, list[cp_model.IntervalVar]] = {}
    typed_site_intervals: dict[tuple[str, str], list[cp_model.IntervalVar]] = {}
    for aircraft in aircraft_list:
        for recovery_id in travel.recovery[aircraft.id]:
            size = model.NewIntVar(0, horizon, f"ps_{aircraft.id}_{recovery_id}")
            model.Add(size == park_end[aircraft.id] - recovery_end[aircraft.id])
            interval = model.NewOptionalIntervalVar(
                recovery_end[aircraft.id],
                size,
                park_end[aircraft.id],
                x[(aircraft.id, recovery_id)],
                f"park_{aircraft.id}_{recovery_id}",
            )
            recovery_slot_intervals.setdefault(recovery_id, []).append(interval)
            typed_site_intervals.setdefault((recovery_id, aircraft.type_name), []).append(interval)
    for intervals in recovery_slot_intervals.values():
        model.AddNoOverlap(intervals)

    # Launch-slot occupancy: relocation end -> launch end.
    launch_slot_intervals: dict[str, list[cp_model.IntervalVar]] = {}
    for aircraft in aircraft_list:
        if not aircraft.launch_required:
            continue
        for launch_id in travel.launch[aircraft.id]:
            size = model.NewIntVar(0, horizon, f"lh_{aircraft.id}_{launch_id}")
            model.Add(
                size
                == launch_end[aircraft.id] - relocation_end[aircraft.id]
            )
            interval = model.NewOptionalIntervalVar(
                relocation_end[aircraft.id],
                size,
                launch_end[aircraft.id],
                y[(aircraft.id, launch_id)],
                f"hold_{aircraft.id}_{launch_id}",
            )
            launch_slot_intervals.setdefault(launch_id, []).append(interval)
            typed_site_intervals.setdefault((launch_id, aircraft.type_name), []).append(interval)
    for slot_id in set(recovery_slot_intervals) | set(launch_slot_intervals):
        # A shared physical slot has one occupancy calendar across both phases.
        model.AddNoOverlap(recovery_slot_intervals.get(slot_id, [])
                           + launch_slot_intervals.get(slot_id, []))

    # Distinct catalogue IDs can describe geometrically conflicting parking
    # alternatives. Keep both candidates, but never occupy their silhouettes
    # simultaneously. This constraint follows geometry, not row membership.
    from .geometry import aircraft_polygon
    occupied_slots = sorted(set(recovery_slot_intervals) | set(launch_slot_intervals))
    footprints = {(sid, kind): aircraft_polygon(scenario.aircraft_types[kind], scenario.slot_by_id[sid].pose)
                  for sid, kind in typed_site_intervals}
    for index, left_id in enumerate(occupied_slots):
        left = scenario.slot_by_id[left_id]
        for right_id in occupied_slots[index + 1:]:
            right = scenario.slot_by_id[right_id]
            for left_type in left.supported_types:
                left_intervals = typed_site_intervals.get((left_id, left_type), [])
                if not left_intervals:
                    continue
                for right_type in right.supported_types:
                    right_intervals = typed_site_intervals.get((right_id, right_type), [])
                    if (right_intervals and footprints[left_id, left_type].distance(
                            footprints[right_id, right_type]) < scenario.clearance_m - 1e-6):
                        # The optional intervals already encode the aircraft
                        # assignment. A wider *unused* compatible type must not
                        # forbid two actually smaller parked aircraft.
                        model.AddNoOverlap(left_intervals + right_intervals)

    # One movement lane: recovery, relocation and launch taxi cannot overlap.
    movement_intervals = [
        model.NewIntervalVar(
            recovery_start[aircraft.id],
            recovery_duration[aircraft.id],
            recovery_end[aircraft.id],
            f"rec_iv_{aircraft.id}",
        )
        for aircraft in aircraft_list
    ]
    movement_intervals.extend(
        model.NewIntervalVar(
            relocation_start[aircraft.id],
            relocation_duration[aircraft.id],
            relocation_end[aircraft.id],
            f"rel_iv_{aircraft.id}",
        )
        for aircraft in aircraft_list
        if aircraft.launch_required
    )
    movement_intervals.extend(
        model.NewIntervalVar(
            launch_move_start[aircraft.id],
            launch_move_duration[aircraft.id],
            launch_move_end[aircraft.id],
            f"lm_iv_{aircraft.id}",
        )
        for aircraft in aircraft_list
        if aircraft.launch_required
    )
    model.AddNoOverlap(movement_intervals)

    launch_aircraft = [
        aircraft for aircraft in aircraft_list if aircraft.launch_required
    ]

    # Geometric access is checked against actual occupied positions by the
    # route builder. Row labels and row order impose no access precedence.

    # Requirement gates: no relocation before every recovery taxi finishes,
    # and no launch taxi before every launch-required aircraft is serviced.
    recovery_gate = model.NewIntVar(0, horizon, "recovery_gate")
    model.AddMaxEquality(
        recovery_gate, [recovery_end[aircraft.id] for aircraft in aircraft_list]
    )
    for aircraft in launch_aircraft:
        model.Add(relocation_start[aircraft.id] >= recovery_gate)
    if launch_aircraft:
        launch_barrier = model.NewIntVar(0, horizon, "launch_barrier")
        model.AddMaxEquality(
            launch_barrier,
            [support_end[aircraft.id] for aircraft in launch_aircraft],
        )
        for aircraft in launch_aircraft:
            model.Add(launch_move_start[aircraft.id] >= launch_barrier)

    # Catapult occupancy: one take-off at a time per runway, but the four
    # catapults queue independently.
    for runway_id in runway_ids:
        intervals = [
            model.NewOptionalIntervalVar(
                launch_start[aircraft.id],
                launch_window[aircraft.id],
                launch_end[aircraft.id],
                w[(aircraft.id, runway_id)],
                f"launch_iv_{aircraft.id}_{runway_id}",
            )
            for aircraft in launch_aircraft
            if (aircraft.id, runway_id) in w
        ]
        if intervals:
            model.AddNoOverlap(intervals)

    makespan = model.NewIntVar(0, horizon, "makespan")
    for aircraft in aircraft_list:
        model.Add(makespan >= finish[aircraft.id])

    objective_terms = [makespan * 10000]
    for aircraft in aircraft_list:
        objective_terms.append(
            (recovery_start[aircraft.id] - _scaled(aircraft.arrival_time_min))
            * 10
        )
        objective_terms.append(
            sum(
                _scaled(value) * x[(aircraft.id, slot_id)]
                for slot_id, value in travel.recovery[aircraft.id].items()
            )
        )
        if aircraft.launch_required:
            objective_terms.append(relocation_duration[aircraft.id])
            objective_terms.append(launch_move_duration[aircraft.id])
    for aircraft_id, tardy in deadline_tardiness.items():
        # Meeting a deadline dominates the makespan, and a higher priority
        # class dominates a lower one.
        weight = 1_000_000 * (1 + scenario.aircraft_by_id[aircraft_id].priority)
        objective_terms.append(tardy * weight)
    model.Minimize(sum(objective_terms))

    # Warm start from the deterministic list schedule so a time-limited search
    # Greedy schedules seed CP hints only; they are never returned as CP results.
    if greedy.feasible:
        for aircraft in aircraft_list:
            greedy_row = greedy.schedules.get(aircraft.id)
            if greedy_row is None:
                continue
            if (aircraft.id, greedy_row.slot_id) in x:
                model.AddHint(x[(aircraft.id, greedy_row.slot_id)], 1)
            launch_slot = greedy_row.launch_slot_id
            if launch_slot is not None and (aircraft.id, launch_slot) in y:
                model.AddHint(y[(aircraft.id, launch_slot)], 1)
            runway = greedy_row.runway_id
            if runway and (aircraft.id, runway) in w:
                model.AddHint(w[(aircraft.id, runway)], 1)
            for variable, value in (
                (recovery_start.get(aircraft.id), greedy_row.recovery_start_min),
                (recovery_end.get(aircraft.id), greedy_row.recovery_end_min),
                (support_end.get(aircraft.id), greedy_row.support_end_min),
                (launch_move_start.get(aircraft.id), greedy_row.launch_move_start_min),
                (launch_move_end.get(aircraft.id), greedy_row.launch_move_end_min),
                (launch_start.get(aircraft.id), greedy_row.launch_start_min),
                (launch_end.get(aircraft.id), greedy_row.launch_end_min),
            ):
                if variable is not None and value is not None:
                    model.AddHint(variable, _scaled(float(value)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_time_seconds
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    wall = time.perf_counter() - started
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return AllocationResult(
            status=(
                "model_infeasible"
                if status == cp_model.INFEASIBLE
                else "budget_exhausted"
            ),
            assignments={},
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver=f"cp-sat-two-phase:{status_name}",
            wall_seconds=wall,
            travel={},
            notes=(f"CP-SAT status {status_name}",),
        )

    assignments: dict[str, str] = {}
    launch_assignments: dict[str, str] = {}
    schedules: dict[str, AircraftSchedule] = {}
    for aircraft in aircraft_list:
        recovery_choice = [
            slot_id
            for slot_id in travel.recovery[aircraft.id]
            if solver.Value(x[(aircraft.id, slot_id)]) > 0
        ]
        if len(recovery_choice) != 1:
            raise RuntimeError(
                f"{aircraft.id}: CP-SAT returned recovery slots {recovery_choice}"
            )
        recovery_id = recovery_choice[0]
        assignments[aircraft.id] = recovery_id
        launch_id = None
        if aircraft.launch_required:
            launch_choice = [
                slot_id
                for slot_id in travel.launch[aircraft.id]
                if solver.Value(y[(aircraft.id, slot_id)]) > 0
            ]
            if len(launch_choice) != 1:
                raise RuntimeError(
                    f"{aircraft.id}: CP-SAT returned launch slots {launch_choice}"
                )
            launch_id = launch_choice[0]
            launch_assignments[aircraft.id] = launch_id

        task_start_values = {
            task: _unscaled(solver.Value(task_starts[(aircraft.id, task)]))
            for task in aircraft.tasks
        }
        task_end_values = {
            task: _unscaled(solver.Value(task_ends[(aircraft.id, task)]))
            for task in aircraft.tasks
        }
        runway_id = ""
        launch_min = 0.0
        if launch_id is not None:
            runway_choice = [
                runway_id
                for runway_id in runway_ids
                if (aircraft.id, runway_id) in w
                and solver.Value(w[(aircraft.id, runway_id)]) > 0
            ]
            default_duration, default_runway = travel.launch[aircraft.id][
                launch_id
            ]
            runway_id = runway_choice[0] if runway_choice else default_runway
            launch_min = travel.launch_options(aircraft.id, launch_id).get(
                runway_id, default_duration
            )
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id,
            slot_id=recovery_id,
            runway_id=runway_id,
            recovery_start_min=_unscaled(
                solver.Value(recovery_start[aircraft.id])
            ),
            recovery_end_min=_unscaled(
                solver.Value(recovery_end[aircraft.id])
            ),
            task_starts=task_start_values,
            task_ends=task_end_values,
            support_end_min=_unscaled(
                solver.Value(support_end[aircraft.id])
            ),
            launch_move_start_min=(
                _unscaled(solver.Value(launch_move_start[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
            launch_move_end_min=(
                _unscaled(solver.Value(launch_move_end[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
            launch_start_min=(
                _unscaled(solver.Value(launch_start[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
            launch_end_min=(
                _unscaled(solver.Value(launch_end[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
            finish_min=_unscaled(solver.Value(finish[aircraft.id])),
            launch_slot_id=launch_id,
            relocation_start_min=(
                _unscaled(solver.Value(relocation_start[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
            relocation_end_min=(
                _unscaled(solver.Value(relocation_end[aircraft.id]))
                if aircraft.launch_required
                else None
            ),
        )

    travel_payload: dict[str, dict[str, TravelOption]] = {}
    for aircraft in aircraft_list:
        chosen_launch = launch_assignments.get(aircraft.id)
        chosen_runway = schedules[aircraft.id].runway_id if chosen_launch else ""
        chosen_launch_min = (
            travel.launch_options(aircraft.id, chosen_launch).get(
                chosen_runway, travel.launch[aircraft.id][chosen_launch][0]
            )
            if chosen_launch is not None
            else 0.0
        )
        travel_payload[aircraft.id] = {
            slot_id: TravelOption(
                slot_id=slot_id,
                recovery_min=value,
                launch_min=chosen_launch_min,
                runway_id=chosen_runway,
            )
            for slot_id, value in travel.recovery[aircraft.id].items()
        }

    result = AllocationResult(
        status="optimal" if status == cp_model.OPTIMAL else "feasible",
        assignments=assignments,
        schedules=schedules,
        makespan_min=_unscaled(solver.Value(makespan)),
        objective=float(solver.ObjectiveValue()),
        best_bound=(
            float(solver.BestObjectiveBound())
            if status == cp_model.OPTIMAL
            else None
        ),
        solver=f"cp-sat-two-phase:{status_name}",
        wall_seconds=wall,
        travel=travel_payload,
        launch_assignments=launch_assignments,
    )
    return result


def assign_two_phase_slots(scenario: ScenarioV2, travel: TwoPhaseTravel | None = None) -> dict[str, str] | None:
    """Choose compatible distinct positions, using real paths instead of rows.

    This is only an incumbent. A failed finite choice does not prove that the
    deck has no feasible assignment; CP-SAT can try other combinations.
    """
    travel = travel or _load_travel(scenario)
    assignment = {}
    available = set(recovery_slot_ids(scenario)) - set(scenario.deck_slot_ids)
    for aircraft in sorted(scenario.fleet, key=lambda a: (a.arrival_time_min, a.id)):
        options = [sid for sid in available if sid in travel.recovery.get(aircraft.id, {})
                   and aircraft.type_name in scenario.slot_by_id[sid].supported_types
                   and scenario.task_rules.supports(aircraft.tasks, sid)]
        if not options:
            return None
        # Longer empty-deck travel first is a heuristic, never a blocking rule.
        chosen = min(options, key=lambda sid: (-travel.recovery[aircraft.id][sid], sid))
        assignment[aircraft.id] = chosen
        available.remove(chosen)
    return assignment


def greedy_two_phase(
    scenario: ScenarioV2,
    travel: TwoPhaseTravel | None = None,
    fixed_recovery: dict[str, str] | None = None,
    fixed_launch: dict[str, str] | None = None,
    dispatch_policy: Callable[[dict[str, Any]], int] | None = None,
) -> AllocationResult:
    """Deterministic two-phase list scheduler used as a fallback.

    Recovery slots are blocked from the recovery end until the tow starts;
    launch slots are blocked from the tow end until the launch ends.  The
    movement lane and the runway queue are shared by all aircraft.  When
    ``fixed_launch`` is supplied, a launch aircraft must use the listed launch
    slot; an unreachable or incompatible entry makes the allocation
    infeasible instead of being silently replaced.  ``dispatch_policy`` is an
    optional candidate-order policy used by the B2 RL experiment; the default
    remains the deterministic earliest-start order.
    """

    started = time.perf_counter()
    travel = travel or _load_travel(scenario)
    recovery_ids = [
        slot_id
        for slot_id in recovery_slot_ids(scenario)
        if slot_id not in scenario.deck_slot_ids
        and any(slot_id in travel.recovery[aircraft.id] for aircraft in scenario.fleet)
    ]
    launch_ids = [
        slot_id
        for slot_id in launch_slot_ids(scenario)
        if slot_id not in scenario.deck_slot_ids
        and any(slot_id in travel.launch.get(aircraft.id, {}) for aircraft in scenario.fleet)
    ]
    if not recovery_ids or (any(a.launch_required for a in scenario.fleet) and not launch_ids):
        return AllocationResult(
            status="model_infeasible",
            assignments={},
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver="two-phase-greedy",
            wall_seconds=time.perf_counter() - started,
            travel={},
            notes=("no recovery or launch slot available",),
        )

    # One calendar per physical position, including positions usable in both
    # phases. Separate dictionaries would let two aircraft occupy one site.
    physical_free = {slot_id: 0.0 for slot_id in set(recovery_ids) | set(launch_ids)}
    recovery_free = launch_free = physical_free
    launch_load: dict[str, int] = {slot_id: 0 for slot_id in launch_ids}

    movement_free = 0.0
    # One occupancy clock per catapult: four launch lanes queue independently.
    runway_free: dict[str, float] = {runway.id: 0.0 for runway in scenario.runways}
    resource_intervals: dict[str, list[tuple[float, float]]] = {}
    assignment: dict[str, str] = {}
    launch_assignment: dict[str, str] = {}
    records: dict[str, dict[str, object]] = {}
    arrival_order = sorted(scenario.fleet, key=lambda a: (a.recovery_order, a.id))
    previous_arrival = {current.id: previous.id for previous, current in zip(arrival_order, arrival_order[1:])}
    pending_recovery = set(aircraft.id for aircraft in scenario.fleet)
    ready_relocate: set[str] = set()
    ready_launch: set[str] = set()
    done: set[str] = set()
    gap = 0.05
    fixed = fixed_recovery or assign_two_phase_slots(scenario, travel)
    if fixed is None:
        return AllocationResult(
            status="model_infeasible",
            assignments={},
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver="two-phase-greedy",
            wall_seconds=time.perf_counter() - started,
            travel={},
            notes=("no fixed two-phase recovery assignment",),
        )
    if scenario.metadata.get('basedata') and len(set(fixed.values())) != len(fixed):
        return AllocationResult(
            status='model_infeasible', assignments={}, schedules={}, makespan_min=None,
            objective=None, best_bound=None, solver='two-phase-greedy',
            wall_seconds=time.perf_counter()-started, travel={},
            notes=('BaseData recovery sites cannot be reused across the replay support barrier.',),
        )
    from .geometry import aircraft_polygon
    from .mission import SWEEP_MARGIN_M
    taxi = {kind: build_taxi_network(scenario, kind, wings=scenario.collision_wings)
            for kind in {a.type_name for a in scenario.fleet}}
    tow = {kind: build_tow_network(scenario, kind) for kind in taxi}
    entry = next(p.pose for p in scenario.keypoints if p.id == 'recovery_entry')
    # Prefer waiting positions outside actual departure corridors. This is a
    # geometric ranking only: no historical row or slot name is privileged,
    # and candidates are still tested against actual occupied footprints.
    from shapely.geometry import LineString
    corridor_radius = max((.5 * math.hypot(t.outline_length_m,
                                         max(t.outline_width_m, t.unfolded_outline_width_m))
                           for t in scenario.aircraft_types.values()), default=0.) + scenario.clearance_m
    departure_tracks = {r.id: build_takeoff_track(r)[0] for r in scenario.runways}
    departure_corridors = [LineString([(p.x,p.y) for p in poses]).buffer(corridor_radius)
                           for poses in departure_tracks.values()]
    staging_penalty = {sid: sum(aircraft_polygon(scenario.aircraft_types[kind],
                                                scenario.slot_by_id[sid].pose).intersects(corridor)
                               for corridor in departure_corridors)
                       for sid in launch_ids
                       for kind in [scenario.slot_by_id[sid].supported_types[0]]}

    def occupied_positions(time_min, exclude):
        positions = []
        for occupant in scenario.deck_aircraft:
            if occupant.id != exclude:
                positions.append((occupant.id, occupant.slot_id, occupant.type_name, occupant.wings,
                                  scenario.slot_by_id[occupant.slot_id].pose))
        for aid, record in records.items():
            if aid == exclude or time_min < float(record['recovery_end']) - 1e-9:
                continue
            if 'launch_move_start' in record and time_min >= float(record['launch_move_start']) - 1e-9:
                # An aircraft is not absent merely because it left staging.
                # Conservatively reserve the actual runway entry through the
                # recorded departure window; final replay uses its moving
                # takeoff track and checks all simultaneous footprints.
                if (time_min >= float(record['launch_move_end']) - 1e-9
                        and time_min < float(record['launch_end']) - 1e-9):
                    runway = next(r for r in scenario.runways if r.id == record['runway_id'])
                    positions.append((aid, runway.id, scenario.aircraft_by_id[aid].type_name,
                                      scenario.collision_wings, runway.entry_pose))
                continue
            sid = str(record['recovery_slot'])
            if 'relocation_end' in record and time_min >= float(record['relocation_end']) - 1e-9:
                sid = str(record['launch_slot'])
            elif 'relocation_start' in record and time_min >= float(record['relocation_start']) - 1e-9:
                continue
            positions.append((aid, sid, scenario.aircraft_by_id[aid].type_name, 'folded',
                              scenario.slot_by_id[sid].pose))
        return positions

    def checked_obstacles(time_min, exclude, destination=None):
        positions = occupied_positions(time_min, exclude)
        if destination is not None and any(scenario.sites_conflict(sid, destination) for _, sid, _, _, _ in positions):
            return None
        return tuple(aircraft_polygon(scenario.aircraft_types[kind], pose,
                                      margin_m=scenario.clearance_m + SWEEP_MARGIN_M, form=form)
                     for _, sid, kind, form, pose in positions)

    def recovery_candidate(aircraft_id: str):
        aircraft = scenario.aircraft_by_id[aircraft_id]
        previous = previous_arrival.get(aircraft_id) if scenario.metadata.get('layout_input') else None
        if previous and previous not in records:
            return None
        preferred = fixed.get(aircraft_id)
        options = ([preferred] if fixed_recovery is not None else
                   sorted(travel.recovery[aircraft_id],
                          key=lambda sid: (sid != preferred, -travel.recovery[aircraft_id][sid], sid)))
        for slot_id in options:
            if slot_id not in travel.recovery[aircraft_id] or math.isinf(recovery_free[slot_id]):
                continue
            if scenario.metadata.get('basedata') and slot_id in assignment.values():
                continue
            start = max(aircraft.arrival_time_min, movement_free, recovery_free[slot_id])
            if previous:
                start = max(start, float(records[previous]['recovery_start']) + scenario.recovery_interval_min)
            obstacles = checked_obstacles(start, aircraft_id, slot_id)
            if obstacles is None:
                continue
            path = taxi[aircraft.type_name].plan_recovery(
                entry, scenario.slot_by_id[slot_id].pose,
                initial_straight_m=scenario.recovery_initial_straight_m,
                obstacles=obstacles, start_id='recovery_entry', goal_id=slot_node(slot_id))
            if path is not None:
                return (start, 0.0, path.duration_min, slot_id)
        return None

    def relocation_candidate(aircraft_id: str):
        record = records[aircraft_id]
        recovery_slot = str(record["recovery_slot"])
        best = None
        launch_options = travel.launch[aircraft_id]
        forced = None if fixed_launch is None else fixed_launch.get(aircraft_id)
        if forced is not None:
            if forced not in launch_options:
                return None
            launch_options = {forced: launch_options[forced]}
        # Rank by physical availability and empty-deck travel, then accept the
        # first candidate whose actual occupied-deck route succeeds. This is a
        # greedy incumbent, not an optimality claim; a blocked first choice
        # never prevents trying the remaining positions.
        ordered_slots = sorted(launch_options, key=lambda sid: (
            max(float(record['support_end']), movement_free,
                0.0 if sid == recovery_slot else launch_free[sid]),
            staging_penalty.get(sid, 0),
            launch_load.get(sid, 0),
            travel.relocation_time(scenario.aircraft_by_id[aircraft_id].type_name,
                                   recovery_slot, sid) or 0.0,
            sid,
        ))
        for slot_id in ordered_slots:
            if math.isinf(launch_free[slot_id]) and slot_id != recovery_slot:
                continue
            if travel.relocation_time(scenario.aircraft_by_id[aircraft_id].type_name, recovery_slot, slot_id) is None:
                continue
            start = max(float(record["support_end"]), movement_free,
                        0.0 if slot_id == recovery_slot else launch_free[slot_id])
            obstacles = checked_obstacles(start, aircraft_id, slot_id)
            if obstacles is None:
                continue
            path = _route_two_phase(tow[scenario.aircraft_by_id[aircraft_id].type_name],
                                    slot_node(recovery_slot), slot_node(slot_id),
                                    scenario.slot_by_id[recovery_slot].pose,
                                    scenario.slot_by_id[slot_id].pose, obstacles)
            if path is None:
                continue
            duration = path.duration_min
            candidate = (
                round(start, 6),
                launch_load.get(slot_id, 0),
                0,
                duration,
                slot_id,
            )
            return candidate
        return best

    def launch_candidate(aircraft_id: str):
        """Earliest take-off completion across the free catapults.

        Every runway reachable from the launch slot is considered; the one that
        completes this take-off soonest wins, so a long queue on the waist
        catapult no longer starves the bow catapults.
        """

        record = records[aircraft_id]
        slot_id = str(record["launch_slot"])
        release = scenario.aircraft_by_id[aircraft_id].takeoff_time_min or 0.0
        options = travel.launch_options(aircraft_id, slot_id)
        if not options:
            return None
        best = None
        for runway_id, duration in options.items():
            free = runway_free.get(runway_id, 0.0)
            if math.isinf(free):
                continue
            start = max(
                float(record["relocation_end"]),
                movement_free,
                free,
                release - duration,
            )
            obstacles = checked_obstacles(start, aircraft_id)
            runway = next(r for r in scenario.runways if r.id == runway_id)
            path = taxi[scenario.aircraft_by_id[aircraft_id].type_name].plan_launch(
                scenario.slot_by_id[slot_id].pose, runway.entry_pose, runway.heading_deg,
                final_straight_m=scenario.launch_final_straight_m, obstacles=obstacles,
                start_id=slot_node(slot_id), goal_id=runway_node(runway_id))
            if path is None:
                continue
            # Reaching a runway entry does not prove that the takeoff sweep
            # clears aircraft still parked farther along that corridor.
            if not taxi[scenario.aircraft_by_id[aircraft_id].type_name]._poses_clear(
                    departure_tracks[runway_id], obstacles):
                continue
            duration = path.duration_min
            end = start + duration + _runway_duration(scenario, runway_id)
            candidate = (end, start, duration, runway_id)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        # Sorted by start for the earliest-start list scheduling rule.
        return (best[1], best[2], best[3], best[0])

    while pending_recovery or ready_relocate or ready_launch:
        candidates: list[tuple[float, int, str]] = []
        details: dict[tuple[int, str], dict[str, Any]] = {}
        for aircraft_id in pending_recovery:
            candidate = recovery_candidate(aircraft_id)
            if candidate is not None:
                candidates.append((candidate[0], 0, aircraft_id))
                details[(0, aircraft_id)] = {
                    "start": candidate[0],
                    "duration": candidate[2],
                    "slot_id": candidate[3],
                }
        for aircraft_id in ready_relocate:
            candidate = relocation_candidate(aircraft_id)
            if candidate is not None:
                candidates.append((candidate[0], 1, aircraft_id))
                details[(1, aircraft_id)] = {
                    "start": candidate[0],
                    "duration": candidate[3],
                    "launch_slot": candidate[4],
                    "recovery_slot": records[aircraft_id]["recovery_slot"],
                }
        for aircraft_id in ready_launch:
            candidate = launch_candidate(aircraft_id)
            if candidate is None:
                continue
            candidates.append((candidate[0], 2, aircraft_id))
            details[(2, aircraft_id)] = {
                "start": candidate[0],
                "duration": candidate[1],
                "launch_slot": records[aircraft_id]["launch_slot"],
                "runway_id": candidate[2],
                "launch_end": candidate[3],
            }
        if not candidates:
            break
        if dispatch_policy is None:
            # No idling: earliest start first, then priority class, then the
            # earliest launch deadline, then the stable (kind, id) order.
            start, kind, aircraft_id = min(
                candidates,
                key=lambda item: (
                    item[0],
                    -scenario.aircraft_by_id[item[2]].priority,
                    scenario.aircraft_by_id[item[2]].launch_deadline_min
                    if scenario.aircraft_by_id[item[2]].launch_deadline_min
                    is not None
                    else math.inf,
                    item[1],
                    item[2],
                ),
            )
        else:
            choices = sorted(candidates, key=lambda item: (item[0], item[1], item[2]))
            snapshot = {
                "time_min": min(item[0] for item in choices),
                "movement_free": movement_free,
                "runway_free": min(runway_free.values(), default=0.0),
                "runway_free_by_id": dict(runway_free),
                "pending_recovery": tuple(sorted(pending_recovery)),
                "ready_relocate": tuple(sorted(ready_relocate)),
                "ready_launch": tuple(sorted(ready_launch)),
                "candidates": tuple(choices),
                "details": details,
                "assignment": dict(assignment),
                "launch_assignment": dict(launch_assignment),
            }
            selected = dispatch_policy(snapshot)
            if not isinstance(selected, int) or not 0 <= selected < len(choices):
                selected = 0
            start, kind, aircraft_id = choices[selected]

        if kind == 0:
            candidate = recovery_candidate(aircraft_id)
            assert candidate is not None
            _, _, duration, slot_id = candidate
            end = start + duration
            assignment[aircraft_id] = slot_id
            recovery_free[slot_id] = math.inf
            movement_free = end + gap
            pending_recovery.remove(aircraft_id)
            starts, ends, support_end = schedule_support_tasks(
                scenario,
                scenario.aircraft_by_id[aircraft_id],
                end,
                resource_intervals,
                slot_id=slot_id,
            )
            records[aircraft_id] = {
                "recovery_slot": slot_id,
                "recovery_start": start,
                "recovery_end": end,
                "task_starts": starts,
                "task_ends": ends,
                "support_end": support_end,
            }
            if scenario.aircraft_by_id[aircraft_id].launch_required:
                ready_relocate.add(aircraft_id)
            else:
                done.add(aircraft_id)
                recovery_free[slot_id] = math.inf
        elif kind == 1:
            candidate = relocation_candidate(aircraft_id)
            assert candidate is not None
            _, _, _, duration, slot_id = candidate
            end = start + duration
            record = records[aircraft_id]
            recovery_free[str(record["recovery_slot"])] = start
            launch_free[slot_id] = math.inf
            launch_load[slot_id] = launch_load.get(slot_id, 0) + 1
            movement_free = end + gap
            ready_relocate.remove(aircraft_id)
            ready_launch.add(aircraft_id)
            record["launch_slot"] = slot_id
            record["relocation_start"] = start
            record["relocation_end"] = end
            launch_assignment[aircraft_id] = slot_id
        else:
            record = records[aircraft_id]
            candidate = launch_candidate(aircraft_id)
            assert candidate is not None
            _, launch_min, runway_id, launch_end = candidate
            move_start = start
            move_end = start + launch_min
            movement_free = launch_end + gap
            runway_free[runway_id] = launch_end
            launch_free[str(record["launch_slot"])] = launch_end
            record["runway_id"] = runway_id
            record["launch_move_start"] = move_start
            record["launch_move_end"] = move_end
            record["launch_start"] = move_end
            record["launch_end"] = launch_end
            ready_launch.remove(aircraft_id)
            done.add(aircraft_id)

    if len(done) != len(scenario.fleet):
        return AllocationResult(
            status="budget_exhausted",
            assignments=assignment,
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver="two-phase-greedy",
            wall_seconds=time.perf_counter() - started,
            travel={},
            notes=(
                f"greedy stalled with {len(done)}/{len(scenario.fleet)} aircraft",
            ),
        )

    schedules: dict[str, AircraftSchedule] = {}
    for aircraft in scenario.fleet:
        record = records[aircraft.id]
        launch_slot = launch_assignment.get(aircraft.id)
        finish = (
            float(record["launch_end"])
            if launch_slot is not None
            else float(record["support_end"])
        )
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id,
            slot_id=str(record["recovery_slot"]),
            runway_id=(
                str(record["runway_id"])
                if launch_slot is not None and "runway_id" in record
                else (
                    travel.launch[aircraft.id][launch_slot][1]
                    if launch_slot is not None
                    else ""
                )
            ),
            recovery_start_min=float(record["recovery_start"]),
            recovery_end_min=float(record["recovery_end"]),
            task_starts=dict(record["task_starts"]),
            task_ends=dict(record["task_ends"]),
            support_end_min=float(record["support_end"]),
            launch_move_start_min=(
                float(record["launch_move_start"])
                if launch_slot is not None
                else None
            ),
            launch_move_end_min=(
                float(record["launch_move_end"])
                if launch_slot is not None
                else None
            ),
            launch_start_min=(
                float(record["launch_start"])
                if launch_slot is not None
                else None
            ),
            launch_end_min=(
                float(record["launch_end"])
                if launch_slot is not None
                else None
            ),
            finish_min=finish,
            launch_slot_id=launch_slot,
            relocation_start_min=(
                float(record["relocation_start"])
                if launch_slot is not None
                else None
            ),
            relocation_end_min=(
                float(record["relocation_end"])
                if launch_slot is not None
                else None
            ),
        )

    makespan = max(schedule.finish_min for schedule in schedules.values())
    return AllocationResult(
        status="feasible",
        assignments=assignment,
        schedules=schedules,
        makespan_min=makespan,
        objective=None,
        best_bound=None,
        solver="two-phase-greedy",
        wall_seconds=time.perf_counter() - started,
        travel={},
        launch_assignments=launch_assignment,
        notes=("deterministic two-phase list schedule",),
    )

def _parked_positions(
    scenario: ScenarioV2,
    schedule: AllocationResult,
    time_min: float,
    *,
    exclude: str,
):
    from shapely.geometry import Polygon

    from .geometry import aircraft_polygon
    from .mission import MOVEMENT_GAP_MIN, SWEEP_MARGIN_M

    positions: list[tuple[str, Polygon]] = []
    for occupant in scenario.deck_aircraft:
        slot = scenario.slot_by_id[occupant.slot_id]
        positions.append(
            (
                occupant.id,
                aircraft_polygon(
                    scenario.aircraft_types[occupant.type_name],
                    slot.pose,
                    margin_m=scenario.clearance_m + SWEEP_MARGIN_M,
                    form=occupant.wings,
                ),
            )
        )
    for aircraft in scenario.fleet:
        if aircraft.id == exclude:
            continue
        row = schedule.schedules[aircraft.id]
        if time_min + MOVEMENT_GAP_MIN < row.recovery_end_min:
            continue
        slot_id = row.slot_id
        if aircraft.launch_required:
            if row.relocation_start_min is None or row.relocation_end_min is None:
                continue
            if time_min < row.relocation_start_min - MOVEMENT_GAP_MIN:
                slot_id = row.slot_id
            elif time_min < row.relocation_end_min - MOVEMENT_GAP_MIN:
                continue
            elif (
                row.launch_move_start_min is not None
                and time_min >= row.launch_move_start_min - MOVEMENT_GAP_MIN
            ):
                if (row.launch_move_end_min is not None
                        and time_min >= row.launch_move_end_min - MOVEMENT_GAP_MIN
                        and row.launch_end_min is not None
                        and time_min < row.launch_end_min - MOVEMENT_GAP_MIN):
                    runway = next(r for r in scenario.runways if r.id == row.runway_id)
                    pose = runway.entry_pose
                    if row.launch_start_min is not None and time_min >= row.launch_start_min:
                        from .concurrency import MoveTrack, cumulative_distances
                        poses, _ = build_takeoff_track(runway)
                        pose = MoveTrack(aircraft.id, 'takeoff', poses,
                                         cumulative_distances(poses)[-1],
                                         row.launch_start_min, row.launch_end_min).pose_at(time_min)
                    positions.append((aircraft.id, aircraft_polygon(
                        scenario.aircraft_types[aircraft.type_name], pose,
                        margin_m=scenario.clearance_m + SWEEP_MARGIN_M,
                        form=scenario.collision_wings,
                    )))
                continue
            else:
                slot_id = row.launch_slot_id or row.slot_id
        else:
            slot_id = row.slot_id
        slot = scenario.slot_by_id[slot_id]
        positions.append(
            (
                aircraft.id,
                aircraft_polygon(
                    scenario.aircraft_types[aircraft.type_name],
                    slot.pose,
                    margin_m=scenario.clearance_m + SWEEP_MARGIN_M,
                ),
            )
        )
    return tuple(positions)


def _launch_phase_order(
    scenario: ScenarioV2,
    launch_aircraft: list,
    assignment: dict[str, str],
    support_end: dict[str, float],
    *,
    deadline_aware: bool = True,
) -> list[str]:
    """Deadline/support ordering; geometric checks decide actual access."""
    if deadline_aware:
        key = lambda item: (item.launch_deadline_min if item.launch_deadline_min is not None else math.inf,
                            -item.priority, support_end[item.id], item.id)
    else:
        key = lambda item: (support_end[item.id], -item.priority, item.id)
    return [aircraft.id for aircraft in sorted(launch_aircraft, key=key)]


def _reschedule_two_phase(
    scenario: ScenarioV2,
    assignment: dict[str, str],
    launch_assignment: dict[str, str],
    recovery_duration: dict[str, float],
    relocation_duration: dict[str, float],
    launch_move_duration: dict[str, float],
    base: AllocationResult,
    travel: dict[str, dict[str, TravelOption]],
    *,
    paths: dict[tuple[str, str], object] | None = None,
    launch_bank: dict[str, dict[str, object]] | None = None,
    max_concurrent: int = 1,
    launch_order: list[str] | None = None,
) -> AllocationResult:
    from .allocator import schedule_support_tasks
    from .concurrency import MoveTrack, schedule_launch_phase
    from .mission import MOVEMENT_GAP_MIN

    if scenario.metadata.get('basedata') and len(set(assignment.values())) != len(assignment):
        return replace(base, status='model_infeasible', schedules={}, makespan_min=None,
                       notes=base.notes + ('BaseData replay has a global recovery/support barrier; recovery-site reuse is not executable.',))

    order = sorted(
        scenario.fleet,
        key=lambda aircraft: (
            base.schedules[aircraft.id].recovery_start_min,
            aircraft.arrival_time_min,
            aircraft.id,
        ),
    )
    clock = 0.0
    slot_free = {slot.id: 0.0 for slot in scenario.slots}
    recovery_start: dict[str, float] = {}
    recovery_end: dict[str, float] = {}
    for aircraft in order:
        slot_id = assignment[aircraft.id]
        start = max(aircraft.arrival_time_min, clock, slot_free[slot_id])
        end = start + recovery_duration[aircraft.id]
        recovery_start[aircraft.id] = start
        recovery_end[aircraft.id] = end
        clock = max(end + MOVEMENT_GAP_MIN,
                    start + scenario.recovery_interval_min if scenario.metadata.get('layout_input') else 0.0)
        base_row = base.schedules[aircraft.id]
        slot_free[slot_id] = (
            base_row.relocation_start_min
            if aircraft.launch_required and base_row.relocation_start_min is not None
            else end
        )

    resource_intervals: dict[str, list[tuple[float, float]]] = {}
    task_start: dict[tuple[str, str], float] = {}
    task_end: dict[tuple[str, str], float] = {}
    support_end: dict[str, float] = {}
    for aircraft in scenario.fleet:
        starts, ends, end_of_support = schedule_support_tasks(
            scenario,
            aircraft,
            recovery_end[aircraft.id],
            resource_intervals,
            slot_id=assignment[aircraft.id],
        )
        for task in aircraft.tasks:
            task_start[(aircraft.id, task)] = starts[task]
            task_end[(aircraft.id, task)] = ends[task]
        support_end[aircraft.id] = end_of_support

    launch_slot_free = {slot.id: 0.0 for slot in scenario.slots}
    launch_aircraft = [
        aircraft for aircraft in scenario.fleet if aircraft.launch_required
    ]
    # Requirement: no relocation before every recovery taxi has finished.
    recovery_gate = clock
    # Requirement: the launch process cannot start before every to-be-launched
    # aircraft has completed all support tasks (including INS alignment).
    launch_barrier = max(
        (support_end[aircraft.id] for aircraft in launch_aircraft),
        default=0.0,
    )

    if paths is not None and max_concurrent > 1 and launch_aircraft:
        launch_ids = [aircraft.id for aircraft in launch_aircraft]
        tracks = {}
        for (kind, aircraft_id), path in paths.items():
            if kind in {"relocate", "launch"} and aircraft_id in launch_ids:
                tracks[(kind, aircraft_id)] = MoveTrack(
                    aircraft_id,
                    kind,
                    tuple(path.poses),
                    path.length_m,
                    0.0,
                    path.duration_min,
                )
        bank_paths = {
            aircraft_id: dict((launch_bank or {}).get(aircraft_id, {}))
            for aircraft_id in launch_ids
        }
        if any(not options for options in bank_paths.values()):
            bank_paths = {
                aircraft_id: {
                    travel[aircraft_id][assignment[aircraft_id]].runway_id: paths[
                        ("launch", aircraft_id)
                    ]
                }
                for aircraft_id in launch_ids
            }
        bank_tracks = {
            aircraft_id: {
                runway_id: MoveTrack(
                    aircraft_id,
                    "launch",
                    tuple(path.poses),
                    path.length_m,
                    0.0,
                    path.duration_min,
                )
                for runway_id, path in options.items()
            }
            for aircraft_id, options in bank_paths.items()
        }
        bank_poses = {
            aircraft_id: {
                runway_id: path.poses[-1] for runway_id, path in options.items()
            }
            for aircraft_id, options in bank_paths.items()
        }
        if len(tracks) == 2 * len(launch_ids):
            def _deadline_rank(schedules: dict[str, AircraftSchedule]) -> tuple:
                missed = 0
                tardy = 0.0
                for aircraft in scenario.fleet:
                    deadline = aircraft.launch_deadline_min
                    if deadline is None:
                        continue
                    row = schedules.get(aircraft.id)
                    finish = row.launch_end_min if row is not None else None
                    if finish is None or finish > deadline + 1e-9:
                        missed += 1
                        if finish is not None:
                            tardy += (finish - deadline) * (1 + aircraft.priority)
                return (missed, tardy)

            has_deadline = any(
                aircraft.launch_deadline_min is not None
                for aircraft in launch_aircraft
            )
            forced_order = None
            if launch_order is not None and set(launch_order) == set(launch_ids):
                forced_order = list(launch_order)
                has_deadline = False
            # Nominal order first: it is the minimal-disruption order and it
            # normally meets every deadline.  The earliest-deadline order is a
            # repair that is only kept when it strictly reduces misses or
            # weighted tardiness.
            attempts = (False, True) if has_deadline else (False,)
            best: tuple[tuple, dict[str, AircraftSchedule], float] | None = None
            for deadline_aware in attempts:
                order = (
                    forced_order
                    if forced_order is not None
                    else _launch_phase_order(
                        scenario,
                        launch_aircraft,
                        assignment,
                        support_end,
                        deadline_aware=deadline_aware,
                    )
                )
                concurrent = schedule_launch_phase(
                    scenario,
                    order=order,
                    recovery_end=recovery_end,
                    support_end=support_end,
                    recovery_slot_id=assignment,
                    launch_slot_id=launch_assignment,
                    launch_bank=bank_tracks,
                    runway_poses=bank_poses,
                    takeoff_release_min={
                        aircraft_id: (
                            scenario.aircraft_by_id[aircraft_id].takeoff_time_min
                            or 0.0
                        )
                        for aircraft_id in launch_ids
                    },
                    tracks=tracks,
                    row_ready={},  # Retained API argument; no row-access lock.
                    barrier_min=launch_barrier,
                    gate_min=recovery_gate,
                    limit=max_concurrent,
                )
                if concurrent is None:
                    continue
                schedules: dict[str, AircraftSchedule] = {}
                for aircraft in scenario.fleet:
                    aircraft_id = aircraft.id
                    if aircraft.launch_required:
                        schedules[aircraft_id] = AircraftSchedule(
                            aircraft_id=aircraft_id,
                            slot_id=assignment[aircraft_id],
                            runway_id=concurrent.runway_id.get(
                                aircraft_id,
                                travel[aircraft_id][
                                    assignment[aircraft_id]
                                ].runway_id,
                            ),
                            recovery_start_min=recovery_start[aircraft_id],
                            recovery_end_min=recovery_end[aircraft_id],
                            task_starts={
                                task: task_start[(aircraft_id, task)]
                                for task in aircraft.tasks
                            },
                            task_ends={
                                task: task_end[(aircraft_id, task)]
                                for task in aircraft.tasks
                            },
                            support_end_min=support_end[aircraft_id],
                            launch_move_start_min=concurrent.launch_move_start[aircraft_id],
                            launch_move_end_min=concurrent.launch_move_end[aircraft_id],
                            launch_start_min=concurrent.launch_start[aircraft_id],
                            launch_end_min=concurrent.launch_end[aircraft_id],
                            finish_min=concurrent.launch_end[aircraft_id],
                            launch_slot_id=launch_assignment[aircraft_id],
                            relocation_start_min=concurrent.relocation_start[aircraft_id],
                            relocation_end_min=concurrent.relocation_end[aircraft_id],
                        )
                    else:
                        schedules[aircraft_id] = AircraftSchedule(
                            aircraft_id=aircraft_id,
                            slot_id=assignment[aircraft_id],
                            runway_id="",
                            recovery_start_min=recovery_start[aircraft_id],
                            recovery_end_min=recovery_end[aircraft_id],
                            task_starts={
                                task: task_start[(aircraft_id, task)]
                                for task in aircraft.tasks
                            },
                            task_ends={
                                task: task_end[(aircraft_id, task)]
                                for task in aircraft.tasks
                            },
                            support_end_min=support_end[aircraft_id],
                            launch_move_start_min=None,
                            launch_move_end_min=None,
                            launch_start_min=None,
                            launch_end_min=None,
                            finish_min=support_end[aircraft_id],
                            launch_slot_id=None,
                            relocation_start_min=None,
                            relocation_end_min=None,
                        )
                makespan = max(row.finish_min for row in schedules.values())
                rank = _deadline_rank(schedules)
                if best is None or rank < best[0]:
                    best = (rank, schedules, makespan)
                if rank[0] == 0 and rank[1] == 0.0:
                    break
            if best is not None:
                _rank, schedules, makespan = best
                return AllocationResult(
                    status="feasible",
                    assignments=dict(assignment),
                    schedules=schedules,
                    makespan_min=makespan,
                    objective=None,
                    best_bound=None,
                    solver="two-phase-replay",
                    wall_seconds=0.0,
                    travel=travel,
                    launch_assignments=dict(launch_assignment),
                    notes=(
                        "replayed two-phase plan",
                        f"concurrent launch phase, limit {max_concurrent}",
                    )
                    + (
                        ("deadline-aware launch order",)
                        if has_deadline
                        else ()
                    ),
                )

    relocation_start: dict[str, float] = {}
    relocation_end: dict[str, float] = {}
    launch_move_start: dict[str, float] = {}
    launch_move_end: dict[str, float] = {}
    launch_start: dict[str, float] = {}
    launch_end: dict[str, float] = {}
    order = _launch_phase_order(scenario, launch_aircraft, assignment, support_end)
    for aircraft_id in order:
        aircraft = scenario.aircraft_by_id[aircraft_id]
        start = max(
            support_end[aircraft.id],
            recovery_gate,
            clock,
            launch_slot_free[launch_assignment[aircraft.id]],
        )
        end = start + relocation_duration[aircraft.id]
        relocation_start[aircraft.id] = start
        relocation_end[aircraft.id] = end
        clock = end + MOVEMENT_GAP_MIN
        takeoff_release = aircraft.takeoff_time_min or 0.0
        move_start = max(
            relocation_end[aircraft.id],
            clock,
            launch_barrier,
            takeoff_release - launch_move_duration[aircraft.id],
        )
        move_end = move_start + launch_move_duration[aircraft.id]
        launch_move_start[aircraft.id] = move_start
        launch_move_end[aircraft.id] = move_end
        launch_start[aircraft.id] = move_end
        runway_id = travel[aircraft.id][assignment[aircraft.id]].runway_id
        launch_end[aircraft.id] = move_end + _runway_duration(scenario, runway_id)
        launch_slot_free[launch_assignment[aircraft.id]] = launch_end[aircraft.id]
        clock = launch_end[aircraft.id] + MOVEMENT_GAP_MIN

    schedules: dict[str, AircraftSchedule] = {}
    for aircraft in scenario.fleet:
        launch_slot = (
            launch_assignment.get(aircraft.id)
            if aircraft.launch_required
            else None
        )
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id,
            slot_id=assignment[aircraft.id],
            runway_id=(
                travel[aircraft.id][assignment[aircraft.id]].runway_id
                if launch_slot is not None
                else ""
            ),
            recovery_start_min=recovery_start[aircraft.id],
            recovery_end_min=recovery_end[aircraft.id],
            task_starts={
                task: task_start[(aircraft.id, task)] for task in aircraft.tasks
            },
            task_ends={
                task: task_end[(aircraft.id, task)] for task in aircraft.tasks
            },
            support_end_min=support_end[aircraft.id],
            launch_move_start_min=launch_move_start.get(aircraft.id),
            launch_move_end_min=launch_move_end.get(aircraft.id),
            launch_start_min=launch_start.get(aircraft.id),
            launch_end_min=launch_end.get(aircraft.id),
            finish_min=(
                launch_end[aircraft.id]
                if launch_slot is not None
                else support_end[aircraft.id]
            ),
            launch_slot_id=launch_slot,
            relocation_start_min=relocation_start.get(aircraft.id),
            relocation_end_min=relocation_end.get(aircraft.id),
        )
    makespan = max(row.finish_min for row in schedules.values())
    return AllocationResult(
        status="feasible",
        assignments=dict(assignment),
        schedules=schedules,
        makespan_min=makespan,
        objective=None,
        best_bound=None,
        solver="two-phase-replay",
        wall_seconds=0.0,
        travel=travel,
        launch_assignments=dict(launch_assignment),
        notes=("replayed two-phase plan",),
    )


def _route_two_phase(network, start_id, goal_id, start_pose, goal_pose, obstacles):
    path = network.shortest_path(start_id, goal_id, obstacles=obstacles)
    if path is not None:
        return path
    return network.plan_between(start_pose, goal_pose, obstacles=obstacles)


def build_two_phase_mission(
    scenario: ScenarioV2,
    allocation: AllocationResult,
    *,
    max_iterations: int = 3,
    launch_order: list[str] | None = None,
):
    from .allocator import _runway_duration
    from .mission import (
        MOVEMENT_GAP_MIN,
        MissionPlan,
        PlanBuildFailure,
        PlannedMovement,
    )
    from .geometry import aircraft_polygon
    from .path_network import (
    build_takeoff_track,
    build_taxi_network,
    build_tow_network,
    runway_node,
    slot_node,
)

    if not allocation.feasible:
        return PlanBuildFailure((), f"allocation not feasible: {allocation.status}", "allocation")
    if scenario.metadata.get('basedata') and len(set(allocation.assignments.values())) != len(allocation.assignments):
        return PlanBuildFailure((), 'BaseData replay cannot reuse a recovery site across the global recovery/support barrier', 'schedule')
    started = time.perf_counter()
    assignment = dict(allocation.assignments)
    launch_assignment = dict(allocation.launch_assignments)
    taxi_networks = {
        type_name: build_taxi_network(scenario, type_name, wings=scenario.collision_wings)
        for type_name in scenario.aircraft_types
    }
    tow_networks = {
        type_name: build_tow_network(scenario, type_name)
        for type_name in scenario.aircraft_types
    }
    entry_pose = next(
        point.pose for point in scenario.keypoints if point.id == "recovery_entry"
    )
    travel = {
        aircraft_id: {
            slot_id: TravelOption(
                slot_id=option.slot_id,
                recovery_min=option.recovery_min,
                launch_min=option.launch_min,
                runway_id=option.runway_id,
            )
            for slot_id, option in options.items()
        }
        for aircraft_id, options in allocation.travel.items()
    }
    missing = [
        aircraft_id
        for aircraft_id, slot_id in assignment.items()
        if slot_id not in travel.get(aircraft_id, {})
    ]
    if missing or len(travel) != len(scenario.fleet):
        two_phase_travel = _load_travel(scenario)
        travel = {}
        for aircraft in scenario.fleet:
            aircraft_id = aircraft.id
            launch_slot = launch_assignment.get(aircraft_id)
            launch_min = 0.0
            runway_id = ""
            if aircraft.launch_required:
                options = two_phase_travel.launch.get(aircraft_id, {})
                if launch_slot not in options:
                    if not options:
                        return PlanBuildFailure(
                            ((aircraft_id, assignment[aircraft_id]),),
                            f"{aircraft_id}: no launch path for "
                            f"{assignment[aircraft_id]}",
                            "launch",
                        )
                    launch_slot = next(iter(options))
                    launch_assignment[aircraft_id] = launch_slot
                launch_min, runway_id = options[launch_slot]
            travel[aircraft_id] = {
                slot_id: TravelOption(
                    slot_id=slot_id,
                    recovery_min=duration,
                    launch_min=launch_min,
                    runway_id=runway_id,
                )
                for slot_id, duration in two_phase_travel.recovery.get(
                    aircraft_id, {}
                ).items()
            }
            if assignment[aircraft_id] not in travel[aircraft_id]:
                return PlanBuildFailure(
                    ((aircraft_id, assignment[aircraft_id]),),
                    f"{aircraft_id}: no recovery path to "
                    f"{assignment[aircraft_id]}",
                    "recovery",
                )

    initial_recovery = {
        aircraft.id: (
            allocation.schedules[aircraft.id].recovery_end_min
            - allocation.schedules[aircraft.id].recovery_start_min
        )
        for aircraft in scenario.fleet
    }
    initial_relocation = {
        aircraft.id: (
            (allocation.schedules[aircraft.id].relocation_end_min or 0.0)
            - (allocation.schedules[aircraft.id].relocation_start_min or 0.0)
            if aircraft.launch_required
            else 0.0
        )
        for aircraft in scenario.fleet
    }
    initial_launch = {
        aircraft.id: (
            (allocation.schedules[aircraft.id].launch_move_end_min or 0.0)
            - (allocation.schedules[aircraft.id].launch_move_start_min or 0.0)
            if aircraft.launch_required
            else 0.0
        )
        for aircraft in scenario.fleet
    }
    schedule = _reschedule_two_phase(
        scenario,
        assignment,
        launch_assignment,
        initial_recovery,
        initial_relocation,
        initial_launch,
        allocation,
        travel,
    )

    recovery_paths: dict[str, object] = {}
    relocation_paths: dict[str, object] = {}
    launch_paths: dict[str, object] = {}
    repair_notes: list[str] = []
    iterations = 0
    def failed_route(aid, slot_id, stage, time_min):
        from .mission import diagnostic_plan
        reason = f'{aid}: no {stage} route at {time_min:.2f} min'
        partial = diagnostic_plan(scenario, allocation, schedule,
            {'recovery': recovery_paths, 'relocate': relocation_paths, 'launch': launch_paths},
            reason=reason, stop_min=time_min)
        return PlanBuildFailure(((aid, slot_id),), reason, stage, partial)
    for iteration in range(max_iterations):
        iterations = iteration + 1
        recovery_paths, relocation_paths, launch_paths = {}, {}, {}
        recovery = {}
        for aircraft in sorted(
            scenario.fleet,
            key=lambda item: schedule.schedules[item.id].recovery_start_min,
        ):
            time_min = schedule.schedules[aircraft.id].recovery_start_min
            obstacles = _parked_positions(
                scenario, schedule, time_min, exclude=aircraft.id
            )
            slot_id = assignment[aircraft.id]

            def recovery_path_for(candidate_slot: str):
                return taxi_networks[aircraft.type_name].plan_recovery(
                    entry_pose,
                    scenario.slot_by_id[candidate_slot].pose,
                    initial_straight_m=scenario.recovery_initial_straight_m,
                    obstacles=tuple(poly for _, poly in obstacles),
                    start_id="recovery_entry",
                    goal_id=slot_node(candidate_slot),
                )

            path = recovery_path_for(slot_id)
            if path is None:
                # The target/path is blocked by actual aircraft footprints.
                # Try another currently unassigned compatible destination.
                taken = set(assignment.values())
                alternatives = [
                    candidate.id
                    for candidate in sorted(
                        scenario.slots, key=lambda item: item.id
                    )
                    if candidate.id != slot_id
                    and candidate.id not in scenario.deck_slot_ids
                    and candidate.id not in taken
                    and aircraft.type_name in candidate.supported_types
                    and scenario.task_rules.supports(aircraft.tasks, candidate.id)
                ]
                original_slot = slot_id
                for alternative in alternatives:
                    candidate_path = recovery_path_for(alternative)
                    if candidate_path is None:
                        continue
                    path = candidate_path
                    slot_id = alternative
                    assignment[aircraft.id] = alternative
                    allocation.assignments[aircraft.id] = alternative
                    repaired = getattr(allocation, "schedules", {}).get(
                        aircraft.id
                    )
                    if repaired is not None:
                        allocation.schedules[aircraft.id] = replace(
                            repaired, slot_id=alternative
                        )
                    repair_notes.append(
                        f"{aircraft.id}: 回收位改为 {alternative}"
                        f"（原 {original_slot} 不可达）"
                    )
                    break
            if path is None:
                return failed_route(aircraft.id, slot_id, 'recovery', time_min)
            recovery_paths[aircraft.id] = path
            recovery[aircraft.id] = path.duration_min

        relocation = {}
        for aircraft in scenario.fleet:
            if not aircraft.launch_required:
                continue
            time_min = schedule.schedules[aircraft.id].relocation_start_min or 0.0
            obstacles = _parked_positions(
                scenario, schedule, time_min, exclude=aircraft.id
            )
            path = _route_two_phase(
                tow_networks[aircraft.type_name],
                slot_node(assignment[aircraft.id]),
                slot_node(launch_assignment[aircraft.id]),
                scenario.slot_by_id[assignment[aircraft.id]].pose,
                scenario.slot_by_id[launch_assignment[aircraft.id]].pose,
                tuple(poly for _, poly in obstacles),
            )
            if path is None:
                alternatives = [
                    slot_id
                    for slot_id in launch_slot_ids(scenario)
                    if slot_id != launch_assignment[aircraft.id]
                    and aircraft.type_name in scenario.slot_by_id[slot_id].supported_types
                    and slot_id not in scenario.deck_slot_ids
                ]
                for alternative in alternatives:
                    candidate = _route_two_phase(
                        tow_networks[aircraft.type_name],
                        slot_node(assignment[aircraft.id]),
                        slot_node(alternative),
                        scenario.slot_by_id[assignment[aircraft.id]].pose,
                        scenario.slot_by_id[alternative].pose,
                        tuple(poly for _, poly in obstacles),
                    )
                    if candidate is not None:
                        path = candidate
                        launch_assignment[aircraft.id] = alternative
                        break
            if path is None:
                return failed_route(aircraft.id, assignment[aircraft.id], 'relocate', time_min)
            relocation_paths[aircraft.id] = path
            relocation[aircraft.id] = path.duration_min

        launch_moves = {}
        final_launch_paths = {}
        launch_bank: dict[str, dict[str, object]] = {}
        for aircraft in scenario.fleet:
            if not aircraft.launch_required:
                continue
            time_min = schedule.schedules[aircraft.id].launch_move_start_min or 0.0
            obstacles = _parked_positions(
                scenario, schedule, time_min, exclude=aircraft.id
            )
            slot_id = launch_assignment[aircraft.id]
            per_runway: dict[str, object] = {}
            for runway in scenario.runways:
                if not scenario.runway_allowed(aircraft.id, runway.id):
                    continue
                if scenario.metadata.get('basedata') and runway.id != slot_id:
                    continue
                path = taxi_networks[aircraft.type_name].plan_launch(
                    scenario.slot_by_id[slot_id].pose,
                    runway.entry_pose,
                    runway.heading_deg,
                    final_straight_m=scenario.launch_final_straight_m,
                    obstacles=tuple(poly for _, poly in obstacles),
                    start_id=slot_node(slot_id),
                    goal_id=runway_node(runway.id),
                )
                if path is not None:
                    per_runway[runway.id] = path
            if not per_runway:
                return failed_route(aircraft.id, launch_assignment[aircraft.id], 'launch', time_min)
            launch_bank[aircraft.id] = per_runway
            runway_id, best = min(
                per_runway.items(), key=lambda item: (item[1].duration_min, item[0])
            )
            launch_paths[aircraft.id] = best
            final_launch_paths[aircraft.id] = (best, runway_id)
            launch_moves[aircraft.id] = best.duration_min
            travel[aircraft.id][assignment[aircraft.id]] = TravelOption(
                slot_id=assignment[aircraft.id],
                recovery_min=travel[aircraft.id][assignment[aircraft.id]].recovery_min,
                launch_min=best.duration_min,
                runway_id=runway_id,
            )

        path_map: dict[tuple[str, str], object] = {}
        for aircraft_id, path in recovery_paths.items():
            path_map[("recovery", aircraft_id)] = path
        for aircraft_id, path in relocation_paths.items():
            path_map[("relocate", aircraft_id)] = path
        for aircraft_id, path in launch_paths.items():
            path_map[("launch", aircraft_id)] = path
        updated = _reschedule_two_phase(
            scenario,
            assignment,
            launch_assignment,
            recovery,
            relocation,
            launch_moves,
            schedule,
            travel,
            paths=path_map,
            launch_bank=launch_bank,
            max_concurrent=scenario.max_concurrent_movements,
            launch_order=launch_order,
        )
        if _schedule_close(schedule, updated):
            schedule = updated
            break
        schedule = updated

    # The movements reuse the paths the final schedule was computed with.  A
    # fresh re-plan against the final obstacle set can change a path geometry
    # without changing its time window, which is exactly how a cleared pair
    # turns into a 0 m overlap after the schedule has converged.
    final_recovery: dict[str, object] = dict(recovery_paths)
    final_relocation: dict[str, object] = dict(relocation_paths)
    final_launch: dict[str, object] = {}
    for aircraft in scenario.fleet:
        if not aircraft.launch_required:
            continue
        scheduled_runway = schedule.schedules[aircraft.id].runway_id
        path = launch_bank.get(aircraft.id, {}).get(scheduled_runway)
        if path is None:
            path = launch_paths.get(aircraft.id)
        if path is None:
            return failed_route(aircraft.id, launch_assignment[aircraft.id], 'launch',
                                schedule.schedules[aircraft.id].launch_move_start_min or 0.0)
        final_launch[aircraft.id] = path
        runway_used = scheduled_runway or final_launch_paths.get(
            aircraft.id, (None, None)
        )[1]
        if runway_used:
            schedule.schedules[aircraft.id] = replace(
                schedule.schedules[aircraft.id],
                runway_id=runway_used,
            )

    movements: dict[str, PlannedMovement] = {}
    for aircraft in scenario.fleet:
        row = schedule.schedules[aircraft.id]
        path = final_recovery[aircraft.id]
        movements[f"recovery:{aircraft.id}"] = PlannedMovement(
            aircraft_id=aircraft.id,
            kind="recovery",
            start_min=row.recovery_start_min,
            end_min=row.recovery_end_min,
            poses=path.poses,
            length_m=path.length_m,
            node_ids=path.node_ids,
        )
        if aircraft.launch_required:
            path = final_relocation[aircraft.id]
            movements[f"relocate:{aircraft.id}"] = PlannedMovement(
                aircraft_id=aircraft.id,
                kind="relocate",
                start_min=row.relocation_start_min or 0.0,
                end_min=row.relocation_end_min or 0.0,
                poses=path.poses,
                length_m=path.length_m,
                node_ids=path.node_ids,
            )
            path = final_launch[aircraft.id]
            movements[f"launch:{aircraft.id}"] = PlannedMovement(
                aircraft_id=aircraft.id,
                kind="launch",
                start_min=row.launch_move_start_min or 0.0,
                end_min=row.launch_move_end_min or 0.0,
                poses=path.poses,
                length_m=path.length_m,
                node_ids=path.node_ids,
                runway_id=row.runway_id,
            )

    takeoff_tracks: dict[str, tuple[Pose, ...]] = {}
    takeoff_roll_fraction: dict[str, float] = {}
    for aircraft in scenario.fleet:
        if not aircraft.launch_required:
            continue
        runway_id = schedule.schedules[aircraft.id].runway_id
        runway = next(
            (item for item in scenario.runways if item.id == runway_id), None
        )
        if runway is None:
            continue
        track, fraction = build_takeoff_track(runway)
        takeoff_tracks[aircraft.id] = track
        takeoff_roll_fraction[aircraft.id] = fraction

    issues, _overlap_checks = _validate_two_phase_windows(scenario, movements)
    makespan = max(row.finish_min for row in schedule.schedules.values())
    if repair_notes:
        allocation.notes = tuple(allocation.notes) + tuple(repaired_note for repaired_note in repair_notes)
    return MissionPlan(
        scenario=scenario,
        allocation=allocation,
        schedule=schedule,
        movements=movements,
        makespan_min=makespan,
        valid=not issues,
        issues=tuple(issues),
        iterations=iterations,
        wall_seconds=time.perf_counter() - started,
        takeoff_tracks=takeoff_tracks,
        takeoff_roll_fraction=takeoff_roll_fraction,
        deadlines=_deadline_report(scenario, schedule),
    )


def complete_mobile_dispatch(plan, *, progress=None):
    """Apply the explicitly requested physical vehicle model once per plan."""
    requested = plan.scenario.metadata.get('layout_input', {}).get('source_payload', {}).get(
        'baseData', {}).get('geometry', {}).get('simulation', {}).get('mobile_dispatch', False)
    if not requested or plan.mobile_tracks or plan.diagnostic_only or not plan.valid:
        return plan
    from .mobile_dispatch import dispatch_mobile_resources, MobileDispatchFailure
    dispatched = dispatch_mobile_resources(plan, progress=progress)
    if isinstance(dispatched, MobileDispatchFailure):
        return replace(plan, valid=False, issues=plan.issues + (f'独立牵引车调度失败：{dispatched.reason}',))
    return dispatched


@algorithm_entry('two_phase_cp')
def solve_two_phase_scenario(
    scenario: ScenarioV2,
    *,
    scenario_path: str = "<memory>",
    time_limit_seconds: float = 60.0,
    seed: int = 7,
    progress=None,
    algorithm: str = 'two_phase_cp',
):
    from .clearance import build_clearance_report
    from .mission import PlanBuildFailure
    from .pipeline import ScenarioReport, audit_plan

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    emit("两阶段算法·第一阶段：CP-SAT停位分配与作业排程")
    attempts = 1
    allocation = allocate_two_phase(
        scenario, max_time_seconds=time_limit_seconds, seed=seed
    )
    if not allocation.feasible:
        return ScenarioReport(
            scenario_path=scenario_path,
            scenario=scenario,
            allocation=allocation,
            plan=None,
            failure=None,
            audit=None,
            clearance=None,
            forbidden=(),
            attempts=attempts,
            wall_seconds=allocation.wall_seconds,
            notes=allocation.notes,
        )
    emit(f"分配结果：{allocation.status}，makespan {allocation.makespan_min}")
    emit("两阶段算法·第二阶段：真实路径构造与按实际耗时重排")
    plan = build_two_phase_mission(scenario, allocation)
    selection_notes: list[str] = []
    if isinstance(plan, PlanBuildFailure):
        return ScenarioReport(scenario_path,scenario,allocation,plan.partial_plan,plan,None,None,
            plan.forbidden,attempts,allocation.wall_seconds,notes=(plan.reason,))
    mobile_requested = scenario.metadata.get('layout_input', {}).get('source_payload', {}).get(
        'baseData', {}).get('geometry', {}).get('simulation', {}).get('mobile_dispatch', False)
    if mobile_requested:
        emit('规划独立牵引车：初始避让、空驶、接驳、牵引与脱离')
        plan = complete_mobile_dispatch(plan, progress=emit)
        scenario = plan.scenario
        if plan.mobile_tracks:
            selection_notes.append('独立牵引车轨迹已生成并通过连续扫掠认证。')
    emit("验收：逐帧审计与连续净空检查")
    audit = audit_plan(scenario, plan, dt_min=scenario.dt_min)
    clearance = build_clearance_report(scenario, plan)
    notes = (
        list(allocation.notes)
        + list(getattr(plan.schedule, "notes", ()))
        + selection_notes
    )
    if (
        scenario.max_concurrent_movements > 1
        and not mobile_requested
        and (not audit.ok or not clearance.ok)
    ):
        emit("并发计划未通过最终逐帧审计，回退串行移动通道")
        serial_scenario = replace(scenario, max_concurrent_movements=1)
        serial_plan = build_two_phase_mission(serial_scenario, allocation)
        if not isinstance(serial_plan, PlanBuildFailure):
            serial_audit = audit_plan(
                serial_scenario, serial_plan, dt_min=serial_scenario.dt_min
            )
            serial_clearance = build_clearance_report(
                serial_scenario, serial_plan
            )
            if serial_audit.ok and serial_clearance.ok:
                notes.append(
                    "concurrent plan failed the final audit; serial lane used"
                )
                scenario = serial_scenario
                plan = serial_plan
                audit = serial_audit
                clearance = serial_clearance
    return ScenarioReport(
        scenario_path=scenario_path,
        scenario=scenario,
        allocation=allocation,
        plan=plan,
        failure=None,
        audit=audit,
        clearance=clearance,
        forbidden=(),
        attempts=attempts,
        wall_seconds=allocation.wall_seconds + plan.wall_seconds,
        notes=tuple(notes),
        deadlines=plan.deadlines,
    )


def _validate_two_phase_windows(scenario, movements):
    from .concurrency import validate_planned_movements

    return validate_planned_movements(scenario, movements)


def _schedule_close(left: AllocationResult, right: AllocationResult) -> bool:
    for aircraft_id, row in left.schedules.items():
        other = right.schedules[aircraft_id]
        for name in (
            "recovery_start_min",
            "recovery_end_min",
            "support_end_min",
            "relocation_start_min",
            "relocation_end_min",
            "launch_move_start_min",
            "launch_move_end_min",
        ):
            a = getattr(row, name)
            b = getattr(other, name)
            if a is None or b is None:
                continue
            if abs(a - b) > 0.01:
                return False
    return True
