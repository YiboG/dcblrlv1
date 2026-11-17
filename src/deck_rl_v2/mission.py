"""Replay a finite-slot allocation as executable keypoint movements.

The CP-SAT allocator produces an assignment and a nominal schedule.  This
module turns that assignment into concrete Reeds-Shepp paths, replans them
against the aircraft that are actually parked at each movement time, and
reschedules with the achieved travel times.  The fixed point is the plan that
the fixed-step simulator replays.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from shapely.geometry import Polygon

from deck_rl.domain import Pose

from .allocator import (
    AircraftSchedule,
    AllocationResult,
    TravelOption,
    _runway_duration,
    schedule_support_tasks,
)
from .geometry import aircraft_polygon
from .path_network import (
    PathResult,
    build_takeoff_track,
    build_taxi_network,
    runway_node,
    slot_node,
)
from .scenario import ScenarioV2

MOVEMENT_GAP_MIN = 1e-6
# The route is validated on 1 m polyline samples.  A parked obstacle is
# inflated by the required silhouette gap plus this sweep allowance, so a
# pose between two samples cannot silently dip below the gap.
SWEEP_MARGIN_M = 0.1


@dataclass(frozen=True)
class PlannedMovement:
    aircraft_id: str
    kind: str
    start_min: float
    end_min: float
    poses: tuple[Pose, ...]
    length_m: float
    node_ids: tuple[str, ...]
    runway_id: str | None = None
    #: Explicit batch kinematics; legacy plans leave these unset.
    wing_form: str | None = None
    motion_model: str | None = None
    engine_on: bool | None = None
    tractor_id: str | None = None
    #: Exact time/control/state history for the document model; legacy unset.
    dynamics_trace: dict[str, Any] | None = None

    @property
    def duration_min(self) -> float:
        return self.end_min - self.start_min


@dataclass(frozen=True)
class WingTask:
    """A stationary, resource-free folding/unfolding operation."""
    aircraft_id: str
    operation: str
    start_min: float
    end_min: float
    pose: Pose
    from_form: str
    to_form: str
    resource_ids: tuple[str, ...] = ()
    predecessors: tuple[str, ...] = ()
    task_id: str | None = None
    job_id: str | None = None


@dataclass
class MissionPlan:
    scenario: ScenarioV2
    allocation: AllocationResult
    schedule: AllocationResult
    movements: dict[str, PlannedMovement]
    makespan_min: float
    valid: bool
    issues: tuple[str, ...]
    iterations: int
    wall_seconds: float
    takeoff_tracks: dict[str, tuple[Pose, ...]] = field(default_factory=dict)
    takeoff_roll_fraction: dict[str, float] = field(default_factory=dict)
    #: Deadline attainment of this schedule; ``None`` when no aircraft carries
    #: a launch deadline.
    deadlines: Any = None
    diagnostic_only: bool = False
    mobile_tracks: list[dict] = field(default_factory=list)
    mobile_initial_positions: dict[str, Pose] = field(default_factory=dict)
    wing_tasks: tuple[WingTask, ...] = ()
    batch_context: dict[str, Any] = field(default_factory=dict)

    def movement(self, aircraft_id: str, kind: str) -> PlannedMovement | None:
        return self.movements.get(f"{kind}:{aircraft_id}")


def _deadline_report(scenario: ScenarioV2, schedule) -> Any:
    """Deadline attainment, or ``None`` when nobody carries a deadline."""

    from .deadlines import assess_deadlines

    if not any(
        aircraft.launch_deadline_min is not None for aircraft in scenario.fleet
    ):
        return None
    return assess_deadlines(scenario, schedule)


@dataclass(frozen=True)
class PlanBuildFailure:
    forbidden: tuple[tuple[str, str], ...]
    reason: str
    stage: str
    partial_plan: MissionPlan | None = None


def diagnostic_plan(scenario, allocation, schedule=None, paths=None, *, reason, stop_min=0.0):
    """Retain generated candidate paths, never manufacture missing movements."""
    schedule = schedule or allocation
    movements = {}
    for kind, bank in (paths or {}).items():
        for aid, path in bank.items():
            row = schedule.schedules.get(aid)
            if row is None:
                continue
            start = {'recovery': row.recovery_start_min, 'relocate': row.relocation_start_min,
                     'launch': row.launch_move_start_min}[kind]
            if start is None or start > stop_min:
                continue
            movements[f'{kind}:{aid}'] = PlannedMovement(aid, kind, start, start + path.duration_min,
                tuple(path.poses), path.length_m, tuple(path.node_ids), row.runway_id)
    return MissionPlan(scenario, allocation, schedule, movements, max(0.0, stop_min),
                       False, (reason,), 0, 0.0, diagnostic_only=True)


def build_mission_plan(
    scenario: ScenarioV2,
    allocation: AllocationResult,
    *,
    max_iterations: int = 3,
) -> MissionPlan | PlanBuildFailure:
    if not allocation.feasible:
        return PlanBuildFailure((), f"allocation not feasible: {allocation.status}", "allocation")

    started = time.perf_counter()
    networks = {
        type_name: build_taxi_network(scenario, type_name, wings=scenario.collision_wings)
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
    schedule = _reschedule(scenario, allocation.assignments, travel)
    if not schedule.feasible:
        return PlanBuildFailure((), "replay scheduler failed", "schedule")

    recovery_paths: dict[str, PathResult] = {}
    launch_paths: dict[str, PathResult] = {}
    iterations = 0
    def failed_route(aid, slot_id, stage, time_min):
        reason = f'{aid}: no {stage} route at {time_min:.2f} min'
        return PlanBuildFailure(((aid, slot_id),), reason, stage,
            diagnostic_plan(scenario, allocation, schedule,
                {'recovery': recovery_paths, 'launch': launch_paths}, reason=reason, stop_min=time_min))
    for iteration in range(max_iterations):
        iterations = iteration + 1
        recovery_paths = {}
        launch_paths = {}
        for aircraft in _recovery_order(scenario, allocation.assignments):
            movement_time = schedule.schedules[aircraft.id].recovery_start_min
            obstacles = _parked_obstacles(scenario, schedule, movement_time, exclude=aircraft.id)
            slot_id = allocation.assignments[aircraft.id]
            path = networks[aircraft.type_name].plan_recovery(
                entry_pose,
                scenario.slot_by_id[slot_id].pose,
                initial_straight_m=scenario.recovery_initial_straight_m,
                obstacles=obstacles,
                start_id="recovery_entry",
                goal_id=slot_node(slot_id),
            )
            if path is None:
                return failed_route(aircraft.id, slot_id, 'recovery', movement_time)
            recovery_paths[aircraft.id] = path

        launch_paths = {}
        for aircraft in scenario.fleet:
            if not aircraft.launch_required:
                continue
            movement_time = schedule.schedules[aircraft.id].launch_move_start_min or 0.0
            obstacles = _parked_obstacles(scenario, schedule, movement_time, exclude=aircraft.id)
            path, runway_id = _best_launch_path(
                scenario,
                networks[aircraft.type_name],
                allocation.assignments[aircraft.id],
                obstacles,
                aircraft_id=aircraft.id,
            )
            if path is None:
                return failed_route(aircraft.id, allocation.assignments[aircraft.id], 'launch', movement_time)
            launch_paths[aircraft.id] = path
            travel[aircraft.id][allocation.assignments[aircraft.id]] = TravelOption(
                slot_id=allocation.assignments[aircraft.id],
                recovery_min=travel[aircraft.id][allocation.assignments[aircraft.id]].recovery_min,
                launch_min=path.duration_min,
                runway_id=runway_id,
            )

        for aircraft in scenario.fleet:
            slot_id = allocation.assignments[aircraft.id]
            option = travel[aircraft.id][slot_id]
            travel[aircraft.id][slot_id] = TravelOption(
                slot_id=slot_id,
                recovery_min=recovery_paths[aircraft.id].duration_min,
                launch_min=option.launch_min,
                runway_id=option.runway_id,
            )

        updated = _reschedule(scenario, allocation.assignments, travel)
        if not updated.feasible:
            return PlanBuildFailure((), "replay scheduler failed after path planning", "schedule")
        if _schedule_close(schedule, updated):
            schedule = updated
            break
        schedule = updated

    # Final path set must match the final schedule.
    final_recovery: dict[str, PathResult] = {}
    for aircraft in _recovery_order(scenario, allocation.assignments):
        movement_time = schedule.schedules[aircraft.id].recovery_start_min
        obstacles = _parked_obstacles(scenario, schedule, movement_time, exclude=aircraft.id)
        slot_id = allocation.assignments[aircraft.id]
        path = networks[aircraft.type_name].plan_recovery(
            entry_pose,
            scenario.slot_by_id[slot_id].pose,
            initial_straight_m=scenario.recovery_initial_straight_m,
            obstacles=obstacles,
            start_id="recovery_entry",
            goal_id=slot_node(slot_id),
        )
        if path is None:
            return failed_route(aircraft.id, slot_id, 'recovery', movement_time)
        final_recovery[aircraft.id] = path

    final_launch: dict[str, PathResult] = {}
    final_launch_runway: dict[str, str] = {}
    for aircraft in scenario.fleet:
        if not aircraft.launch_required:
            continue
        movement_time = schedule.schedules[aircraft.id].launch_move_start_min or 0.0
        obstacles = _parked_obstacles(scenario, schedule, movement_time, exclude=aircraft.id)
        slot_id = allocation.assignments[aircraft.id]
        path, runway_id = _best_launch_path(
            scenario,
            networks[aircraft.type_name],
            slot_id,
            obstacles,
            aircraft_id=aircraft.id,
        )
        if path is None:
            return failed_route(aircraft.id, slot_id, 'launch', movement_time)
        final_launch[aircraft.id] = path
        final_launch_runway[aircraft.id] = runway_id or ""

    movements: dict[str, PlannedMovement] = {}
    for aircraft in scenario.fleet:
        schedule_row = schedule.schedules[aircraft.id]
        path = final_recovery[aircraft.id]
        movements[f"recovery:{aircraft.id}"] = PlannedMovement(
            aircraft_id=aircraft.id,
            kind="recovery",
            start_min=schedule_row.recovery_start_min,
            end_min=schedule_row.recovery_end_min,
            poses=path.poses,
            length_m=path.length_m,
            node_ids=path.node_ids,
        )
        if aircraft.launch_required:
            path = final_launch[aircraft.id]
            movements[f"launch:{aircraft.id}"] = PlannedMovement(
                aircraft_id=aircraft.id,
                kind="launch",
                start_min=schedule_row.launch_move_start_min or 0.0,
                end_min=schedule_row.launch_move_end_min or 0.0,
                poses=path.poses,
                length_m=path.length_m,
                node_ids=path.node_ids,
                runway_id=final_launch_runway.get(aircraft.id),
            )

    takeoff_tracks: dict[str, tuple[Pose, ...]] = {}
    takeoff_roll_fraction: dict[str, float] = {}
    for aircraft in scenario.fleet:
        if not aircraft.launch_required:
            continue
        runway_id = final_launch_runway.get(aircraft.id) or schedule.schedules[
            aircraft.id
        ].runway_id
        runway = next(
            (item for item in scenario.runways if item.id == runway_id), None
        )
        if runway is None:
            continue
        track, fraction = build_takeoff_track(runway)
        takeoff_tracks[aircraft.id] = track
        takeoff_roll_fraction[aircraft.id] = fraction

    issues = _validate_movement_windows(scenario, movements)
    makespan = max(row.finish_min for row in schedule.schedules.values())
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


def _recovery_order(scenario: ScenarioV2, assignment: dict[str, str]) -> list:
    if scenario.metadata.get('layout_input'):
        return sorted(scenario.fleet, key=lambda a: (a.recovery_order, a.id))
    precedence: dict[str, set[str]] = {aircraft.id: set() for aircraft in scenario.fleet}
    for row in scenario.rows:
        occupied = [slot for slot in row.slot_ids if slot in assignment.values()]
        occupied.sort(key=row.slot_ids.index)
        for near_slot, far_slot in zip(occupied, occupied[1:]):
            near_aircraft = next(aid for aid, sid in assignment.items() if sid == near_slot)
            far_aircraft = next(aid for aid, sid in assignment.items() if sid == far_slot)
            precedence[near_aircraft].add(far_aircraft)
    pending = {aircraft.id for aircraft in scenario.fleet}
    order: list = []
    while pending:
        ready = [aid for aid in pending if not (precedence[aid] & pending)]
        if not ready:
            break
        ready.sort(key=lambda aid: (scenario.aircraft_by_id[aid].arrival_time_min, aid))
        aircraft_id = ready[0]
        order.append(scenario.aircraft_by_id[aircraft_id])
        pending.remove(aircraft_id)
    return order


def _parked_obstacles(
    scenario: ScenarioV2,
    schedule: AllocationResult,
    time_min: float,
    *,
    exclude: str,
) -> tuple[Polygon, ...]:
    obstacles: list[Polygon] = []
    for occupant in scenario.deck_aircraft:
        slot = scenario.slot_by_id[occupant.slot_id]
        obstacles.append(
            aircraft_polygon(
                scenario.aircraft_types[occupant.type_name],
                slot.pose,
                margin_m=scenario.clearance_m + SWEEP_MARGIN_M,
                form=occupant.wings,
            )
        )
    for aircraft in scenario.fleet:
        if aircraft.id == exclude:
            continue
        row = schedule.schedules[aircraft.id]
        if time_min + MOVEMENT_GAP_MIN < row.recovery_end_min:
            continue
        if aircraft.launch_required:
            if row.launch_move_start_min is not None and time_min >= row.launch_move_start_min - MOVEMENT_GAP_MIN:
                continue
        slot = scenario.slot_by_id[row.slot_id]
        obstacles.append(
            aircraft_polygon(
                scenario.aircraft_types[aircraft.type_name],
                slot.pose,
                margin_m=scenario.clearance_m + SWEEP_MARGIN_M,
            )
        )
    return tuple(obstacles)


def _best_launch_path(
    scenario: ScenarioV2,
    network,
    slot_id: str,
    obstacles: tuple[Polygon, ...],
    aircraft_id: str | None = None,
) -> tuple[PathResult | None, str | None]:
    best: tuple[PathResult, str] | None = None
    slot_pose = scenario.slot_by_id[slot_id].pose
    for runway in scenario.runways:
        if aircraft_id is not None and not scenario.runway_allowed(aircraft_id, runway.id):
            continue
        path = network.plan_launch(
            slot_pose,
            runway.entry_pose,
            runway.heading_deg,
            final_straight_m=scenario.launch_final_straight_m,
            obstacles=obstacles,
            start_id=slot_node(slot_id),
            goal_id=runway_node(runway.id),
        )
        if path is None:
            continue
        if best is None or path.duration_min < best[0].duration_min:
            best = (path, runway.id)
    if best is None:
        return None, None
    return best


def _reschedule(
    scenario: ScenarioV2,
    assignment: dict[str, str],
    travel: dict[str, dict[str, TravelOption]],
) -> AllocationResult:
    recovery_order = _recovery_order(scenario, assignment)
    recovery_start: dict[str, float] = {}
    recovery_end: dict[str, float] = {}
    clock = 0.0
    previous_start = None
    for aircraft in recovery_order:
        option = travel[aircraft.id][assignment[aircraft.id]]
        start = max(aircraft.arrival_time_min, clock)
        if scenario.metadata.get('layout_input') and previous_start is not None:
            start = max(start, previous_start + scenario.recovery_interval_min)
        end = start + option.recovery_min
        recovery_start[aircraft.id] = start
        recovery_end[aircraft.id] = end
        previous_start = start
        clock = end + 0.05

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

    launch_precedence: dict[str, set[str]] = {aircraft.id: set() for aircraft in scenario.fleet}
    for row in (() if scenario.metadata.get('layout_input') else scenario.rows):
        sequence: list[str] = []
        for slot_id in row.slot_ids:
            aircraft_id = next((aid for aid, sid in assignment.items() if sid == slot_id), None)
            if aircraft_id and scenario.aircraft_by_id[aircraft_id].launch_required:
                sequence.append(aircraft_id)
        for near_aircraft, far_aircraft in zip(sequence, sequence[1:]):
            launch_precedence[far_aircraft].add(near_aircraft)

    recovery_intervals = [
        (recovery_start[aircraft.id], recovery_end[aircraft.id]) for aircraft in recovery_order
    ]
    pending = {aircraft.id for aircraft in scenario.fleet if aircraft.launch_required}
    launch_move_start: dict[str, float] = {}
    launch_move_end: dict[str, float] = {}
    launch_start: dict[str, float] = {}
    launch_end: dict[str, float] = {}
    occupied_intervals = list(recovery_intervals)
    while pending:
        ready = [aid for aid in pending if not (launch_precedence[aid] & pending)]
        if not ready:
            break
        ready.sort(key=lambda aid: (support_end[aid], scenario.aircraft_by_id[aid].arrival_time_min, aid))
        aircraft_id = ready[0]
        option = travel[aircraft_id][assignment[aircraft_id]]
        duration = option.launch_min + _runway_duration(scenario, option.runway_id)
        takeoff_release = scenario.aircraft_by_id[aircraft_id].takeoff_time_min or 0.0
        earliest = max(support_end[aircraft_id], takeoff_release - option.launch_min)
        for predecessor in launch_precedence[aircraft_id]:
            if predecessor in launch_end:
                earliest = max(earliest, launch_end[predecessor])
        start = _earliest_gap(occupied_intervals, earliest, duration)
        end = start + duration
        launch_move_start[aircraft_id] = start
        launch_move_end[aircraft_id] = start + option.launch_min
        launch_start[aircraft_id] = launch_move_end[aircraft_id]
        launch_end[aircraft_id] = end
        occupied_intervals.append((start, end))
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
        assignments=dict(assignment),
        schedules=schedules,
        makespan_min=makespan,
        objective=None,
        best_bound=None,
        solver="replay",
        wall_seconds=0.0,
        travel=travel,
        notes=("replayed with achieved movement durations",),
    )


def _earliest_gap(
    intervals: list[tuple[float, float]],
    earliest: float,
    duration: float,
) -> float:
    candidate = earliest
    for _ in range(len(intervals) + 1):
        overlapping = [
            (start, end)
            for start, end in intervals
            if end > candidate + 1e-12 and start < candidate + duration - 1e-12
        ]
        if not overlapping:
            return candidate
        candidate = min(end for _, end in overlapping)
    return candidate


def _schedule_close(left: AllocationResult, right: AllocationResult) -> bool:
    for aircraft_id, row in left.schedules.items():
        other = right.schedules[aircraft_id]
        if abs(row.recovery_start_min - other.recovery_start_min) > 0.01:
            return False
        if abs(row.recovery_end_min - other.recovery_end_min) > 0.01:
            return False
        if abs(row.support_end_min - other.support_end_min) > 0.01:
            return False
        left_launch = row.launch_move_start_min if row.launch_move_start_min is not None else 0.0
        right_launch = other.launch_move_start_min if other.launch_move_start_min is not None else 0.0
        if abs(left_launch - right_launch) > 0.01:
            return False
    return True


def _validate_movement_windows(
    scenario: ScenarioV2,
    movements: dict[str, PlannedMovement],
) -> list[str]:
    from .concurrency import validate_planned_movements

    issues, _checks = validate_planned_movements(scenario, movements)
    return issues
