"""Makespan-oriented finite-slot layout allocation with transfer interference.

The model assigns each aircraft a recovery/support slot and a launch runway,
then schedules recovery moves, in-place support tasks and launch moves.
Historical YAML retains its one-entrance row-stack discipline. Unified JSON
uses declared recovery order and minimum actual start intervals; row labels
are grouping annotations. Actual paths and occupancy are checked during
mission construction and auditing.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

from ortools.sat.python import cp_model

from .path_network import PathNetwork, build_taxi_network
from .scenario import AircraftSpecV2, ScenarioV2

SCALE = 100  # centi-minutes


@dataclass(frozen=True)
class TravelOption:
    slot_id: str
    recovery_min: float
    launch_min: float
    runway_id: str


@dataclass(frozen=True)
class AircraftSchedule:
    aircraft_id: str
    slot_id: str
    runway_id: str
    recovery_start_min: float
    recovery_end_min: float
    task_starts: dict[str, float]
    task_ends: dict[str, float]
    support_end_min: float
    launch_move_start_min: float | None
    launch_move_end_min: float | None
    launch_start_min: float | None
    launch_end_min: float | None
    finish_min: float
    launch_slot_id: str | None = None
    relocation_start_min: float | None = None
    relocation_end_min: float | None = None


@dataclass
class AllocationResult:
    status: str
    assignments: dict[str, str]
    schedules: dict[str, AircraftSchedule]
    makespan_min: float | None
    objective: float | None
    best_bound: float | None
    solver: str
    wall_seconds: float
    travel: dict[str, dict[str, TravelOption]]
    notes: tuple[str, ...] = ()
    forbidden: tuple[tuple[str, str], ...] = ()
    launch_assignments: dict[str, str] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.status in {"optimal", "feasible"}


def _scaled(minutes: float) -> int:
    return int(math.ceil(minutes * SCALE - 1e-9))


def _unscaled(value: int) -> float:
    return value / SCALE


def _travel_matrix(
    scenario: ScenarioV2,
    network: PathNetwork,
) -> dict[str, dict[str, TravelOption]]:
    matrix: dict[str, dict[str, TravelOption]] = {}
    entry_pose = network.nodes["recovery_entry"]
    for aircraft in scenario.fleet:
        options: dict[str, TravelOption] = {}
        for slot in scenario.slots:
            if aircraft.type_name not in slot.supported_types:
                continue
            recovery = network.plan_recovery(
                entry_pose,
                slot.pose,
                initial_straight_m=scenario.recovery_initial_straight_m,
            )
            if recovery is None:
                continue
            best: tuple[float, str] | None = None
            for runway in scenario.runways:
                if not scenario.runway_allowed(aircraft.id, runway.id):
                    continue
                path = network.plan_launch(
                    slot.pose,
                    runway.entry_pose,
                    runway.heading_deg,
                    final_straight_m=scenario.launch_final_straight_m,
                )
                if path is None:
                    continue
                if best is None or path.duration_min < best[0]:
                    best = (path.duration_min, runway.id)
            if best is None:
                continue
            options[slot.id] = TravelOption(
                slot_id=slot.id,
                recovery_min=recovery.duration_min,
                launch_min=best[0],
                runway_id=best[1],
            )
        matrix[aircraft.id] = options
    return matrix


def _task_pairs(scenario: ScenarioV2, aircraft: AircraftSpecV2) -> list[tuple[str, float, str]]:
    result: list[tuple[str, float, str]] = []
    for task in aircraft.tasks:
        result.append((task, scenario.task_rules.duration(task, aircraft), scenario.task_rules.resource(task)))
    return result


def _runway_duration(scenario: ScenarioV2, runway_id: str | None) -> float:
    for runway in scenario.runways:
        if runway.id == runway_id:
            return runway.launch_duration_min
    return 1.0


def schedule_support_tasks(
    scenario: ScenarioV2,
    aircraft: AircraftSpecV2,
    earliest: float,
    resource_intervals: dict[str, list[tuple[float, float]]],
    slot_id: str | None = None,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Earliest-start support schedule under precedence and resource capacity.

    Only declared precedence edges order tasks; tasks without an edge may run
    in parallel, as in the V1 task contract.  The function mutates
    ``resource_intervals`` so a caller can schedule several aircraft against the
    same crews.
    """

    pairs = {
        task: (duration, resource)
        for task, duration, resource in _task_pairs(scenario, aircraft)
    }
    task_start: dict[str, float] = {}
    task_end: dict[str, float] = {}
    pending = set(pairs)
    while pending:
        ready = [
            task
            for task in pending
            if all(
                predecessor in task_end
                for predecessor in scenario.task_rules.predecessors(task, aircraft.tasks)
            )
        ]
        if not ready:
            raise ValueError(f"{aircraft.id}: cyclic or unknown support precedence")
        ready.sort(key=lambda task: aircraft.tasks.index(task))
        for task in ready:
            duration, resource = pairs[task]
            capacity = scenario.task_rules.capacities.get(resource, 1)
            predecessors = scenario.task_rules.predecessors(task, aircraft.tasks)
            start_at = max([earliest] + [task_end[item] for item in predecessors])
            for other in scenario.task_rules.mutex.get(task, ()):
                if other in task_end:
                    start_at = max(start_at, task_end[other])
            # Mutex declarations need not be symmetric in external inputs.
            for other in task_end:
                if task in scenario.task_rules.mutex.get(other, ()):
                    start_at = max(start_at, task_end[other])
            if task in scenario.task_rules.required_resource_types:
                if slot_id is None:
                    raise ValueError(f'{aircraft.id}: a support slot is required for BaseData tasks')
                groups = scenario.task_rules.resources_for(task, slot_id)
                if not all(groups):
                    raise ValueError(f'{aircraft.id}/{task}: required fixed resource unavailable at {slot_id}')
                start, selected = _earliest_instance_start(groups, resource_intervals, start_at, duration)
                end = start + duration
                for resource_id in selected:
                    resource_intervals.setdefault(resource_id, []).append((start, end))
                task_start[task], task_end[task] = start, end
                pending.remove(task)
                continue
            start = _earliest_resource_start(
                resource_intervals.setdefault(resource, []),
                start_at,
                duration,
                capacity,
            )
            end = start + duration
            resource_intervals[resource].append((start, end))
            task_start[task] = start
            task_end[task] = end
            pending.remove(task)
    support_end = max([earliest] + list(task_end.values()))
    return task_start, task_end, support_end


def _earliest_instance_start(groups, calendars, earliest, duration):
    """Reserve one physical instance per required type simultaneously."""
    start = earliest
    while True:
        choices = [min((_earliest_resource_start(calendars.get(rid, []), start, duration, 1), rid)
                       for rid in group) for group in groups]
        next_start = max([start] + [time for time, _ in choices])
        if next_start <= start + 1e-9:
            return start, tuple(rid for _, rid in choices)
        start = next_start


def add_instance_resource_constraints(model, scenario, aircraft, task, start, end,
                                      duration, slot_choices, calendars):
    """Link physical resource reservations to the selected support site."""
    rules = scenario.task_rules
    if task not in rules.required_resource_types:
        interval = model.NewIntervalVar(start, _scaled(duration), end, f'iv_{aircraft.id}_{task}')
        calendars.setdefault(rules.resource(task), []).append(interval)
        return {}
    choices = {}
    for slot_id, selected_slot in slot_choices.items():
        for index, candidates in enumerate(rules.resources_for(task, slot_id)):
            alternatives = []
            for rid in candidates:
                selected = model.NewBoolVar(f'res_{aircraft.id}_{task}_{slot_id}_{index}_{rid}')
                interval = model.NewOptionalIntervalVar(start, _scaled(duration), end, selected,
                                                       f'iv_{aircraft.id}_{task}_{slot_id}_{index}_{rid}')
                calendars.setdefault(rid, []).append(interval)
                alternatives.append(selected)
                choices[slot_id, index, rid] = selected
            model.Add(sum(alternatives) == selected_slot)
    return choices


def add_task_mutex_constraints(model, scenario, aircraft, starts, ends):
    seen = set()
    for task in aircraft.tasks:
        for other in scenario.task_rules.mutex.get(task, ()):
            pair = tuple(sorted((task, other)))
            if other not in aircraft.tasks or pair in seen or task == other:
                continue
            seen.add(pair)
            before = model.NewBoolVar(f'mutex_{aircraft.id}_{task}_{other}')
            model.Add(starts[(aircraft.id, task)] >= ends[(aircraft.id, other)]).OnlyEnforceIf(before)
            model.Add(starts[(aircraft.id, other)] >= ends[(aircraft.id, task)]).OnlyEnforceIf(before.Not())


def _build_travel(
    scenario: ScenarioV2,
    forbidden: set[tuple[str, str]],
) -> dict[str, dict[str, TravelOption]]:
    networks: dict[str, PathNetwork] = {}
    for aircraft in scenario.fleet:
        if aircraft.type_name not in networks:
            networks[aircraft.type_name] = build_taxi_network(
                scenario,
                aircraft.type_name,
                wings=scenario.collision_wings,
            )
    matrix_by_type = {
        type_name: _travel_matrix(scenario, network)
        for type_name, network in networks.items()
    }
    travel: dict[str, dict[str, TravelOption]] = {}
    for aircraft in scenario.fleet:
        options = matrix_by_type[aircraft.type_name][aircraft.id]
        travel[aircraft.id] = {
            slot_id: option
            for slot_id, option in options.items()
            if (aircraft.id, slot_id) not in forbidden
            and slot_id not in scenario.deck_slot_ids
            and scenario.task_rules.supports(aircraft.tasks, slot_id)
        }
    return travel


def allocate_layout(
    scenario: ScenarioV2,
    *,
    max_time_seconds: float = 30.0,
    seed: int = 7,
    forbidden: Iterable[tuple[str, str]] = (),
    path_validator: Callable[["AllocationResult"], list[tuple[str, str]]] | None = None,
    max_repairs: int = 3,
) -> AllocationResult:
    """Solve the finite-slot assignment and schedule.

    A deterministic row-respecting incumbent is always constructed first, so a
    CP-SAT time-out cannot turn a solvable layout into a "no plan" result.  The
    CP-SAT model replaces it only when it returns a feasible schedule with a
    shorter makespan.  ``path_validator`` returns forbidden (aircraft, slot)
    pairs for assignments whose route is blocked by a parked aircraft; the
    model is then re-solved without those pairs.
    """

    started = time.perf_counter()
    forbidden_set = set(forbidden)
    notes: list[str] = []
    last_result: AllocationResult | None = None
    for attempt in range(max_repairs + 1):
        travel = _build_travel(scenario, forbidden_set)
        incumbent = greedy_allocate(scenario, travel)
        result = _solve_once(
            scenario,
            max_time_seconds=max_time_seconds,
            seed=seed + attempt,
            forbidden=forbidden_set,
            notes=tuple(notes),
            travel=travel,
            hint=incumbent if incumbent.feasible else None,
        )
        candidates = [item for item in (result, incumbent) if item.feasible]
        if not candidates:
            if last_result is None:
                return result
            return AllocationResult(
                status="budget_exhausted",
                assignments=last_result.assignments,
                schedules=last_result.schedules,
                makespan_min=last_result.makespan_min,
                objective=last_result.objective,
                best_bound=last_result.best_bound,
                solver=last_result.solver,
                wall_seconds=time.perf_counter() - started,
                travel=last_result.travel,
                notes=tuple(
                    notes
                    + [f"no feasible schedule after route repair ({result.status})"]
                ),
                forbidden=tuple(sorted(forbidden_set)),
            )
        best = min(
            candidates,
            key=lambda item: (
                item.makespan_min if item.makespan_min is not None else math.inf,
                0 if item.status == "optimal" else 1,
            ),
        )
        last_result = best
        if best is incumbent and result.status not in {"optimal", "feasible"}:
            incumbent.notes = incumbent.notes + (f"CP-SAT fallback: {result.status}",)
        if path_validator is None:
            return best
        new_forbidden = [
            pair
            for pair in path_validator(best)
            if pair not in forbidden_set
        ]
        if not new_forbidden:
            return best
        notes.append(
            "route repair removed " + ", ".join(f"{aircraft}->{slot}" for aircraft, slot in new_forbidden)
        )
        forbidden_set.update(new_forbidden)
    assert last_result is not None
    return AllocationResult(
        status="budget_exhausted",
        assignments=last_result.assignments,
        schedules=last_result.schedules,
        makespan_min=last_result.makespan_min,
        objective=last_result.objective,
        best_bound=last_result.best_bound,
        solver=last_result.solver,
        wall_seconds=time.perf_counter() - started,
        travel=last_result.travel,
        notes=tuple(notes + ["route repair budget exhausted"]),
        forbidden=tuple(sorted(forbidden_set)),
    )


def _solve_once(
    scenario: ScenarioV2,
    *,
    max_time_seconds: float,
    seed: int,
    forbidden: set[tuple[str, str]],
    notes: tuple[str, ...],
    travel: dict[str, dict[str, TravelOption]] | None = None,
    hint: AllocationResult | None = None,
) -> AllocationResult:
    started = time.perf_counter()
    if travel is None:
        travel = _build_travel(scenario, forbidden)
    unified_input = bool(scenario.metadata.get('layout_input'))
    if unified_input:
        travel = {
            aircraft.id: {sid: option for sid, option in travel.get(aircraft.id, {}).items()
                          if sid not in scenario.deck_slot_ids
                          and scenario.task_rules.supports(aircraft.tasks, sid)
                          and (not aircraft.launch_required
                               or scenario.runway_allowed(aircraft.id, option.runway_id))}
            for aircraft in scenario.fleet
        }
    for aircraft in scenario.fleet:
        if not travel.get(aircraft.id):
            return AllocationResult(
                status="model_infeasible",
                assignments={},
                schedules={},
                makespan_min=None,
                objective=None,
                best_bound=None,
                solver="cp-sat",
                wall_seconds=time.perf_counter() - started,
                travel=travel,
                notes=notes + (f"{aircraft.id}: no reachable compatible slot after pruning",),
                forbidden=tuple(sorted(forbidden)),
            )

    model = cp_model.CpModel()
    horizon = _scaled(scenario.max_time_min)
    aircraft_list = list(scenario.fleet)
    slot_ids = [slot.id for slot in scenario.slots]

    x: dict[tuple[str, str], cp_model.IntVar] = {}
    for aircraft in aircraft_list:
        for slot_id in travel[aircraft.id]:
            x[(aircraft.id, slot_id)] = model.NewBoolVar(f"x_{aircraft.id}_{slot_id}")
    for aircraft in aircraft_list:
        model.Add(sum(x[(aircraft.id, slot_id)] for slot_id in travel[aircraft.id]) == 1)
    for slot_id in slot_ids:
        occupants = [
            x[(aircraft.id, slot_id)]
            for aircraft in aircraft_list
            if slot_id in travel[aircraft.id]
        ]
        if occupants:
            model.Add(sum(occupants) <= 1)

    recovery_start: dict[str, cp_model.IntVar] = {}
    recovery_duration: dict[str, cp_model.IntVar] = {}
    recovery_end: dict[str, cp_model.LinearExpr] = {}
    for aircraft in aircraft_list:
        arrival = _scaled(aircraft.arrival_time_min)
        recovery_start[aircraft.id] = model.NewIntVar(arrival, horizon, f"rs_{aircraft.id}")
        recovery_duration[aircraft.id] = model.NewIntVar(0, horizon, f"rd_{aircraft.id}")
        model.Add(
            recovery_duration[aircraft.id]
            == sum(
                _scaled(travel[aircraft.id][slot_id].recovery_min) * x[(aircraft.id, slot_id)]
                for slot_id in travel[aircraft.id]
            )
        )
        recovery_end_var = model.NewIntVar(0, horizon, f"re_{aircraft.id}")
        model.Add(recovery_end_var == recovery_start[aircraft.id] + recovery_duration[aircraft.id])
        recovery_end[aircraft.id] = recovery_end_var

    if unified_input:
        ordered = sorted(aircraft_list, key=lambda a: (a.recovery_order, a.id))
        for previous, following in zip(ordered, ordered[1:]):
            model.Add(recovery_start[following.id] >= recovery_start[previous.id]
                      + _scaled(scenario.recovery_interval_min))

    task_starts: dict[tuple[str, str], cp_model.IntVar] = {}
    task_ends: dict[tuple[str, str], cp_model.IntVar] = {}
    support_end: dict[str, cp_model.IntVar] = {}
    resource_intervals: dict[str, list[cp_model.IntervalVar]] = {}
    for aircraft in aircraft_list:
        pairs = _task_pairs(scenario, aircraft)
        support_end[aircraft.id] = model.NewIntVar(0, horizon, f"se_{aircraft.id}")
        if not pairs:
            model.Add(support_end[aircraft.id] == recovery_end[aircraft.id])
            continue
        for task, duration, resource in pairs:
            start = model.NewIntVar(0, horizon, f"ts_{aircraft.id}_{task}")
            end = model.NewIntVar(0, horizon, f"te_{aircraft.id}_{task}")
            model.Add(end == start + _scaled(duration))
            model.Add(start >= recovery_end[aircraft.id])
            task_starts[(aircraft.id, task)] = start
            task_ends[(aircraft.id, task)] = end
            model.Add(support_end[aircraft.id] >= end)
            add_instance_resource_constraints(
                model, scenario, aircraft, task, start, end, duration,
                {sid: x[(aircraft.id, sid)] for sid in travel[aircraft.id]}, resource_intervals,
            )
        add_task_mutex_constraints(model, scenario, aircraft, task_starts, task_ends)
        for task, _, _ in pairs:
            for predecessor in scenario.task_rules.predecessors(task, aircraft.tasks):
                model.Add(task_starts[(aircraft.id, task)] >= task_ends[(aircraft.id, predecessor)])

    for resource, intervals in resource_intervals.items():
        capacity = (1 if scenario.task_rules.fixed_resources else scenario.task_rules.capacities.get(resource, 1))
        model.AddCumulative(intervals, [1] * len(intervals), int(capacity))

    # Recovery taxi moves share one movement corridor in this baseline.
    model.AddNoOverlap(
        [
            model.NewIntervalVar(
                recovery_start[aircraft.id],
                recovery_duration[aircraft.id],
                recovery_end[aircraft.id],
                f"rec_iv_{aircraft.id}",
            )
            for aircraft in aircraft_list
        ]
    )

    launch_move_start: dict[str, cp_model.IntVar] = {}
    launch_move_duration: dict[str, cp_model.IntVar] = {}
    launch_move_end: dict[str, cp_model.LinearExpr] = {}
    launch_duration: dict[str, cp_model.IntVar] = {}
    launch_start: dict[str, cp_model.IntVar] = {}
    launch_end: dict[str, cp_model.IntVar] = {}
    finish: dict[str, cp_model.IntVar] = {}
    for aircraft in aircraft_list:
        if not aircraft.launch_required:
            finish[aircraft.id] = model.NewIntVar(0, horizon, f"fin_{aircraft.id}")
            model.Add(finish[aircraft.id] == support_end[aircraft.id])
            continue
        move_start = model.NewIntVar(0, horizon, f"lms_{aircraft.id}")
        move_duration = model.NewIntVar(0, horizon, f"lmd_{aircraft.id}")
        model.Add(
            move_duration
            == sum(
                _scaled(travel[aircraft.id][slot_id].launch_min) * x[(aircraft.id, slot_id)]
                for slot_id in travel[aircraft.id]
            )
        )
        move_end = model.NewIntVar(0, horizon, f"lme_{aircraft.id}")
        model.Add(move_end == move_start + move_duration)
        model.Add(move_start >= support_end[aircraft.id])
        launch_move_start[aircraft.id] = move_start
        launch_move_duration[aircraft.id] = move_duration
        launch_move_end[aircraft.id] = move_end

        start = model.NewIntVar(0, horizon, f"ls_{aircraft.id}")
        end = model.NewIntVar(0, horizon, f"le_{aircraft.id}")
        # The launch interval keeps the runway-specific duration from the
        # scenario; all runways share one queue, which is conservative and
        # runway agnostic.  The slot-specific runway is recorded for replay.
        duration_var = model.NewIntVar(0, horizon, f"ld_{aircraft.id}")
        model.Add(
            duration_var
            == sum(
                _scaled(_runway_duration(scenario, travel[aircraft.id][slot_id].runway_id))
                * x[(aircraft.id, slot_id)]
                for slot_id in travel[aircraft.id]
            )
        )
        model.Add(start >= move_end)
        if aircraft.takeoff_time_min is not None:
            model.Add(start >= _scaled(aircraft.takeoff_time_min))
        model.Add(end == start + duration_var)
        launch_duration[aircraft.id] = duration_var
        launch_start[aircraft.id] = start
        launch_end[aircraft.id] = end
        finish[aircraft.id] = end

    launch_aircraft = [aircraft for aircraft in aircraft_list if aircraft.launch_required]
    if launch_aircraft:
        model.AddNoOverlap(
            [
                model.NewIntervalVar(
                    launch_move_start[aircraft.id],
                    launch_move_duration[aircraft.id],
                    launch_move_end[aircraft.id],
                    f"lm_iv_{aircraft.id}",
                )
                for aircraft in launch_aircraft
            ]
        )
        model.AddNoOverlap(
            [
                model.NewIntervalVar(
                    launch_start[aircraft.id],
                    launch_duration[aircraft.id],
                    launch_end[aircraft.id],
                    f"launch_iv_{aircraft.id}",
                )
                for aircraft in launch_aircraft
            ]
        )

    makespan = model.NewIntVar(0, horizon, "makespan")
    for aircraft in aircraft_list:
        model.Add(makespan >= finish[aircraft.id])

    # Historical scenarios describe physical row stacks. Unified inputs use
    # actual occupancy and paths; their row labels are grouping annotations.
    for row in (() if unified_input else scenario.rows):
        for near_index, near_id in enumerate(row.slot_ids):
            for far_id in row.slot_ids[near_index + 1 :]:
                for far_aircraft in aircraft_list:
                    if far_id not in travel[far_aircraft.id]:
                        continue
                    for near_aircraft in aircraft_list:
                        if near_aircraft.id == far_aircraft.id:
                            continue
                        if near_id not in travel[near_aircraft.id]:
                            continue
                        if far_aircraft.launch_required and not near_aircraft.launch_required:
                            model.Add(
                                x[(far_aircraft.id, far_id)]
                                + x[(near_aircraft.id, near_id)]
                                <= 1
                            )
                        both = model.NewBoolVar(
                            f"both_{row.id}_{near_id}_{far_id}_{far_aircraft.id}_{near_aircraft.id}"
                        )
                        model.Add(both <= x[(far_aircraft.id, far_id)])
                        model.Add(both <= x[(near_aircraft.id, near_id)])
                        model.Add(
                            both
                            >= x[(far_aircraft.id, far_id)]
                            + x[(near_aircraft.id, near_id)]
                            - 1
                        )
                        # Far aircraft must be in its slot before the near one
                        # starts its recovery move.
                        model.Add(recovery_end[far_aircraft.id] <= recovery_start[near_aircraft.id]).OnlyEnforceIf(both)
                        if far_aircraft.launch_required and near_aircraft.launch_required:
                            # Near launch clears before the far aircraft taxis out.
                            model.Add(launch_end[near_aircraft.id] <= launch_move_start[far_aircraft.id]).OnlyEnforceIf(both)

    objective_terms = [makespan * 10000]
    for aircraft in aircraft_list:
        objective_terms.append((recovery_start[aircraft.id] - _scaled(aircraft.arrival_time_min)) * 10)
        objective_terms.append(
            sum(
                (_scaled(travel[aircraft.id][slot_id].recovery_min) + _scaled(travel[aircraft.id][slot_id].launch_min))
                * x[(aircraft.id, slot_id)]
                for slot_id in travel[aircraft.id]
            )
        )
    model.Minimize(sum(objective_terms))

    if hint is not None and hint.feasible:
        _apply_full_hint(
            model,
            hint,
            x,
            recovery_start,
            task_starts,
            task_ends,
            support_end,
            launch_move_start,
            launch_move_end,
            launch_start,
            launch_end,
            makespan,
        )
    else:
        _add_greedy_hint(model, scenario, travel, x, recovery_start)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_time_seconds
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.log_search_progress = False
    status = solver.Solve(model)
    wall = time.perf_counter() - started
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return AllocationResult(
            status="model_infeasible" if status == cp_model.INFEASIBLE else "budget_exhausted",
            assignments={},
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver=f"cp-sat:{status_name}",
            wall_seconds=wall,
            travel=travel,
            notes=notes + (f"CP-SAT status {status_name}",),
            forbidden=tuple(sorted(forbidden)),
        )

    assignments: dict[str, str] = {}
    for aircraft in aircraft_list:
        chosen = [
            slot_id
            for slot_id in travel[aircraft.id]
            if solver.Value(x[(aircraft.id, slot_id)]) > 0
        ]
        if len(chosen) != 1:
            raise RuntimeError(f"{aircraft.id}: CP-SAT returned {chosen}")
        assignments[aircraft.id] = chosen[0]

    schedules: dict[str, AircraftSchedule] = {}
    for aircraft in aircraft_list:
        slot_id = assignments[aircraft.id]
        option = travel[aircraft.id][slot_id]
        task_start_values = {
            task: _unscaled(solver.Value(task_starts[(aircraft.id, task)]))
            for task in aircraft.tasks
        }
        task_end_values = {
            task: _unscaled(solver.Value(task_ends[(aircraft.id, task)]))
            for task in aircraft.tasks
        }
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id,
            slot_id=slot_id,
            runway_id=option.runway_id,
            recovery_start_min=_unscaled(solver.Value(recovery_start[aircraft.id])),
            recovery_end_min=_unscaled(solver.Value(recovery_end[aircraft.id])),
            task_starts=task_start_values,
            task_ends=task_end_values,
            support_end_min=_unscaled(solver.Value(support_end[aircraft.id])),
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
        )

    return AllocationResult(
        status="optimal" if status == cp_model.OPTIMAL else "feasible",
        assignments=assignments,
        schedules=schedules,
        makespan_min=_unscaled(solver.Value(makespan)),
        objective=float(solver.ObjectiveValue()),
        best_bound=float(solver.BestObjectiveBound()) if status == cp_model.OPTIMAL else None,
        solver=f"cp-sat:{status_name}",
        wall_seconds=wall,
        travel=travel,
        notes=notes,
        forbidden=tuple(sorted(forbidden)),
    )


def _add_greedy_hint(
    model: cp_model.CpModel,
    scenario: ScenarioV2,
    travel: dict[str, dict[str, TravelOption]],
    x: dict[tuple[str, str], cp_model.IntVar],
    recovery_start: dict[str, cp_model.IntVar],
) -> None:
    """Seed CP-SAT with a row-respecting layout to cut search time."""

    launch = [aircraft for aircraft in scenario.fleet if aircraft.launch_required]
    stay = [aircraft for aircraft in scenario.fleet if not aircraft.launch_required]
    slots_by_row: dict[str, list[str]] = {}
    for row in scenario.rows:
        slots_by_row[row.id] = list(row.slot_ids)

    assigned: set[str] = set()
    hint: dict[str, str] = {}
    # Launch aircraft take the near end of each row; stay aircraft take the far end.
    for aircraft in launch:
        for row in scenario.rows:
            for slot_id in slots_by_row[row.id]:
                if slot_id in assigned or slot_id not in travel[aircraft.id]:
                    continue
                hint[aircraft.id] = slot_id
                assigned.add(slot_id)
                break
            if aircraft.id in hint:
                break
    for aircraft in stay:
        for row in reversed(scenario.rows):
            for slot_id in reversed(slots_by_row[row.id]):
                if slot_id in assigned or slot_id not in travel[aircraft.id]:
                    continue
                hint[aircraft.id] = slot_id
                assigned.add(slot_id)
                break
            if aircraft.id in hint:
                break

    for aircraft in scenario.fleet:
        slot_id = hint.get(aircraft.id)
        if slot_id is None:
            continue
        for candidate in travel[aircraft.id]:
            model.AddHint(x[(aircraft.id, candidate)], 1 if candidate == slot_id else 0)
        model.AddHint(recovery_start[aircraft.id], _scaled(aircraft.arrival_time_min))


def greedy_allocate(
    scenario: ScenarioV2,
    travel: dict[str, dict[str, TravelOption]],
) -> AllocationResult:
    """Deterministic incumbent used as a hint and fallback.

    Historical inputs retain their row discipline. Unified input schedules
    actual recovery starts in the declared order with its minimum interval,
    including when an earlier aircraft has been delayed.
    """

    started = time.perf_counter()
    unified_input = bool(scenario.metadata.get('layout_input'))
    # Callers may supply a travel matrix directly (RL candidates and tests do
    # this), so physical coverage must be enforced at this boundary as well.
    travel = {
        aircraft.id: {sid: option for sid, option in travel.get(aircraft.id, {}).items()
                      if scenario.task_rules.supports(aircraft.tasks, sid)
                      and (not unified_input or (
                          sid not in scenario.deck_slot_ids
                          and (not aircraft.launch_required
                               or scenario.runway_allowed(aircraft.id, option.runway_id))))}
        for aircraft in scenario.fleet
    }
    launches = [aircraft for aircraft in scenario.fleet if aircraft.launch_required]
    stays = [aircraft for aircraft in scenario.fleet if not aircraft.launch_required]
    launch_rows = [row for row in scenario.rows if row.zone != "stern"]
    stay_rows = [row for row in scenario.rows if row.zone == "stern"]
    if not launch_rows:
        launch_rows = list(scenario.rows)
    if not stay_rows:
        stay_rows = list(scenario.rows)

    def slot_order(rows: Iterable[object]) -> list[str]:
        return [slot_id for row in rows for slot_id in reversed(row.slot_ids)]

    launch_slots = [
        slot_id
        for slot_id in slot_order(launch_rows)
        if any(slot_id in travel[aircraft.id] for aircraft in launches)
    ]
    stay_slots = [
        slot_id
        for slot_id in slot_order(stay_rows)
        if any(slot_id in travel[aircraft.id] for aircraft in stays)
    ]
    assignment: dict[str, str] = {}
    used: set[str] = set()

    def place(aircraft_list: list[AircraftSpecV2], slots: list[str]) -> None:
        for aircraft in sorted(aircraft_list, key=lambda item: item.arrival_time_min):
            for slot_id in slots:
                if slot_id in used or slot_id not in travel[aircraft.id]:
                    continue
                assignment[aircraft.id] = slot_id
                used.add(slot_id)
                break

    place(launches, launch_slots)
    place(stays, stay_slots)
    missing = [aircraft.id for aircraft in scenario.fleet if aircraft.id not in assignment]
    if missing:
        remaining = [slot.id for slot in scenario.slots if slot.id not in used]
        for aircraft_id in missing:
            for slot_id in remaining:
                if slot_id in used or slot_id not in travel[aircraft_id]:
                    continue
                assignment[aircraft_id] = slot_id
                used.add(slot_id)
                break
    if len(assignment) != len(scenario.fleet):
        return AllocationResult(
            status="model_infeasible",
            assignments=assignment,
            schedules={},
            makespan_min=None,
            objective=None,
            best_bound=None,
            solver="greedy",
            wall_seconds=time.perf_counter() - started,
            travel=travel,
            notes=("greedy assignment could not place every aircraft",),
        )

    # Recovery order: far before near inside each row.
    row_precedence: dict[str, set[str]] = {aircraft.id: set() for aircraft in scenario.fleet}
    for row in (() if unified_input else scenario.rows):
        occupied = [slot for slot in row.slot_ids if slot in assignment.values()]
        occupied.sort(key=row.slot_ids.index)
        for near_slot, far_slot in zip(occupied, occupied[1:]):
            near_aircraft = next(aid for aid, sid in assignment.items() if sid == near_slot)
            far_aircraft = next(aid for aid, sid in assignment.items() if sid == far_slot)
            row_precedence[near_aircraft].add(far_aircraft)
    if unified_input:
        ordered = sorted(scenario.fleet, key=lambda a: (a.recovery_order, a.id))
        for previous, following in zip(ordered, ordered[1:]):
            row_precedence[following.id].add(previous.id)

    unscheduled = {aircraft.id for aircraft in scenario.fleet}
    recovery_start: dict[str, float] = {}
    recovery_end: dict[str, float] = {}
    clock = 0.0
    previous_start = None
    while unscheduled:
        ready = [
            aircraft_id
            for aircraft_id in unscheduled
            if not (row_precedence[aircraft_id] & unscheduled)
        ]
        if not ready:
            return AllocationResult(
                status="model_infeasible",
                assignments=assignment,
                schedules={},
                makespan_min=None,
                objective=None,
                best_bound=None,
                solver="greedy",
                wall_seconds=time.perf_counter() - started,
                travel=travel,
                notes=("greedy recovery order has a cycle",),
            )
        ready.sort(key=lambda aid: (scenario.aircraft_by_id[aid].arrival_time_min, aid))
        aircraft_id = ready[0]
        aircraft = scenario.aircraft_by_id[aircraft_id]
        slot_id = assignment[aircraft_id]
        start = max(aircraft.arrival_time_min, clock)
        if unified_input and previous_start is not None:
            start = max(start, previous_start + scenario.recovery_interval_min)
        end = start + travel[aircraft_id][slot_id].recovery_min
        recovery_start[aircraft_id] = start
        recovery_end[aircraft_id] = end
        previous_start = start
        clock = end + 0.05
        unscheduled.remove(aircraft_id)

    # Simple resource calendars; precedence allows parallel tasks per aircraft.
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

    # Launch taxi and launch, near-before-far inside each row.
    launch_precedence: dict[str, set[str]] = {aircraft.id: set() for aircraft in scenario.fleet}
    for row in (() if unified_input else scenario.rows):
        sequence: list[str] = []
        for slot_id in row.slot_ids:
            aircraft_id = next((aid for aid, sid in assignment.items() if sid == slot_id), None)
            if aircraft_id and scenario.aircraft_by_id[aircraft_id].launch_required:
                sequence.append(aircraft_id)
        for near_aircraft, far_aircraft in zip(sequence, sequence[1:]):
            launch_precedence[far_aircraft].add(near_aircraft)

    pending = {aircraft.id for aircraft in scenario.fleet if aircraft.launch_required}
    launch_move_start: dict[str, float] = {}
    launch_move_end: dict[str, float] = {}
    launch_start: dict[str, float] = {}
    launch_end: dict[str, float] = {}
    clock = 0.0
    while pending:
        ready = [aid for aid in pending if not (launch_precedence[aid] & pending)]
        if not ready:
            return AllocationResult(
                status="model_infeasible",
                assignments=assignment,
                schedules={},
                makespan_min=None,
                objective=None,
                best_bound=None,
                solver="greedy",
                wall_seconds=time.perf_counter() - started,
                travel=travel,
                notes=("greedy launch order has a cycle",),
            )
        ready.sort(key=lambda aid: (support_end[aid], scenario.aircraft_by_id[aid].arrival_time_min, aid))
        aircraft_id = ready[0]
        slot_id = assignment[aircraft_id]
        option = travel[aircraft_id][slot_id]
        release = scenario.aircraft_by_id[aircraft_id].takeoff_time_min or 0.0
        move_start = max(
            support_end[aircraft_id],
            clock,
            release - option.launch_min,
        )
        move_end = move_start + option.launch_min
        start = move_end
        end = start + _runway_duration(scenario, option.runway_id)
        launch_move_start[aircraft_id] = move_start
        launch_move_end[aircraft_id] = move_end
        launch_start[aircraft_id] = start
        launch_end[aircraft_id] = end
        clock = end + 0.05
        pending.remove(aircraft_id)

    schedules: dict[str, AircraftSchedule] = {}
    for aircraft in scenario.fleet:
        finish = launch_end[aircraft.id] if aircraft.launch_required else support_end[aircraft.id]
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id,
            slot_id=assignment[aircraft.id],
            runway_id=travel[aircraft.id][assignment[aircraft.id]].runway_id,
            recovery_start_min=recovery_start[aircraft.id],
            recovery_end_min=recovery_end[aircraft.id],
            task_starts={task: task_start[(aircraft.id, task)] for task in aircraft.tasks},
            task_ends={task: task_end[(aircraft.id, task)] for task in aircraft.tasks},
            support_end_min=support_end[aircraft.id],
            launch_move_start_min=launch_move_start.get(aircraft.id),
            launch_move_end_min=launch_move_end.get(aircraft.id),
            launch_start_min=launch_start.get(aircraft.id),
            launch_end_min=launch_end.get(aircraft.id),
            finish_min=finish,
        )
    makespan = max(schedule.finish_min for schedule in schedules.values())
    return AllocationResult(
        status="feasible",
        assignments=assignment,
        schedules=schedules,
        makespan_min=makespan,
        objective=None,
        best_bound=None,
        solver="greedy",
        wall_seconds=time.perf_counter() - started,
        travel=travel,
        notes=("deterministic row-respecting incumbent",),
    )


def _earliest_resource_start(
    intervals: list[tuple[float, float]],
    earliest: float,
    duration: float,
    capacity: int,
) -> float:
    candidate = earliest
    for _ in range(len(intervals) + 1):
        active = [
            (start, end)
            for start, end in intervals
            if end > candidate + 1e-12 and start < candidate + duration - 1e-12
        ]
        if len(active) < capacity:
            return candidate
        candidate = min(end for _, end in active)
    return candidate

def _apply_full_hint(
    model: cp_model.CpModel,
    hint: AllocationResult,
    x: dict[tuple[str, str], cp_model.IntVar],
    recovery_start: dict[str, cp_model.IntVar],
    task_starts: dict[tuple[str, str], cp_model.IntVar],
    task_ends: dict[tuple[str, str], cp_model.IntVar],
    support_end: dict[str, cp_model.IntVar],
    launch_move_start: dict[str, cp_model.IntVar],
    launch_move_end: dict[str, cp_model.IntVar],
    launch_start: dict[str, cp_model.IntVar],
    launch_end: dict[str, cp_model.IntVar],
    makespan: cp_model.IntVar,
) -> None:
    for (aircraft_id, slot_id), variable in x.items():
        model.AddHint(variable, 1 if hint.assignments.get(aircraft_id) == slot_id else 0)
    for aircraft_id, schedule in hint.schedules.items():
        model.AddHint(recovery_start[aircraft_id], _scaled(schedule.recovery_start_min))
        model.AddHint(support_end[aircraft_id], _scaled(schedule.support_end_min))
        for task, start in schedule.task_starts.items():
            if (aircraft_id, task) in task_starts:
                model.AddHint(task_starts[(aircraft_id, task)], _scaled(start))
        for task, end in schedule.task_ends.items():
            if (aircraft_id, task) in task_ends:
                model.AddHint(task_ends[(aircraft_id, task)], _scaled(end))
        if aircraft_id in launch_move_start and schedule.launch_move_start_min is not None:
            model.AddHint(launch_move_start[aircraft_id], _scaled(schedule.launch_move_start_min))
            model.AddHint(launch_move_end[aircraft_id], _scaled(schedule.launch_move_end_min or 0.0))
            model.AddHint(launch_start[aircraft_id], _scaled(schedule.launch_start_min or 0.0))
            model.AddHint(launch_end[aircraft_id], _scaled(schedule.launch_end_min or 0.0))
    if hint.makespan_min is not None:
        model.AddHint(makespan, _scaled(hint.makespan_min))
