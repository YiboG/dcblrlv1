"""Small-scale Conflict-Based Search with accumulated per-agent constraints."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .domain import MovementReservation, Pose, TimedPose
from .planner import (
    CircularObstacle,
    MotionRequest,
    MotionPlan,
    SIPPMotionPlanner,
    TimedTrajectory,
    _point_at_time,
    _reservation_trajectory,
    _stationary_reservation,
    _trajectory_segments,
)


@dataclass(frozen=True)
class Conflict:
    agent_a: str
    agent_b: str
    location: Pose
    start_time: float
    end_time: float


@dataclass(frozen=True)
class CBSResult:
    plans: Mapping[str, MotionPlan]
    reservations: tuple[MovementReservation, ...]
    makespan_min: float | None
    expanded_nodes: int
    low_level_expanded_nodes: int
    status: str
    conflict: Conflict | None = None


def _motion_reservation(request: MotionRequest, plan: MotionPlan) -> MovementReservation:
    return MovementReservation(
        request.aircraft_id,
        plan.trajectory.start_time_min,
        plan.trajectory.end_time_min,
        plan.path,
        request.clearance_m,
        request.purpose,
        trajectory=plan.trajectory.points,
    )


def _reservations_from_plan(
    request: MotionRequest,
    plan: MotionPlan,
    horizon_end: float,
) -> tuple[MovementReservation, ...]:
    return (
        _motion_reservation(request, plan),
        _stationary_reservation(
            request.aircraft_id,
            plan.path[0],
            0.0,
            plan.trajectory.start_time_min,
            request.clearance_m,
            "stationary",
        ),
        _stationary_reservation(
            request.aircraft_id,
            plan.path[-1],
            plan.trajectory.end_time_min,
            horizon_end,
            request.clearance_m,
            "stationary",
        ),
    )


def _joint_reservations(
    plans: Mapping[str, MotionPlan],
    requests: Mapping[str, MotionRequest],
    initial: tuple[MovementReservation, ...],
    horizon_end: float,
) -> tuple[MovementReservation, ...]:
    reservations = list(initial)
    for aircraft_id, plan in plans.items():
        reservations.extend(_reservations_from_plan(requests[aircraft_id], plan, horizon_end))
    return tuple(reservations)


def _reservation_key(reservation: MovementReservation) -> tuple[object, ...]:
    return (
        reservation.aircraft_id,
        reservation.purpose,
        reservation.start_time,
        reservation.end_time,
        tuple((pose.x, pose.y, pose.heading_deg) for pose in reservation.path),
        tuple(
            (point.x, point.y, point.heading_deg, point.time_min)
            for point in reservation.trajectory
        ),
    )


def _constraints_key(
    constraints: Mapping[str, tuple[MovementReservation, ...]],
) -> tuple[object, ...]:
    return tuple(
        (
            aircraft_id,
            tuple(sorted(_reservation_key(reservation) for reservation in reservations)),
        )
        for aircraft_id, reservations in sorted(constraints.items())
    )


def _conflict_details(
    first: MovementReservation,
    second: MovementReservation,
) -> tuple[tuple[float, float], float, float] | None:
    threshold = first.clearance_m + second.clearance_m
    first_segments = _trajectory_segments(_reservation_trajectory(first))
    second_segments = _trajectory_segments(_reservation_trajectory(second))
    for first_left, first_right in first_segments:
        for second_left, second_right in second_segments:
            overlap_start = max(first_left.time_min, second_left.time_min)
            overlap_end = min(first_right.time_min, second_right.time_min)
            if overlap_end < overlap_start - 1e-9:
                continue
            first_start = _point_at_time(first_left, first_right, overlap_start)
            first_end = _point_at_time(first_left, first_right, overlap_end)
            second_start = _point_at_time(second_left, second_right, overlap_start)
            second_end = _point_at_time(second_left, second_right, overlap_end)
            relative_start = (
                first_start[0] - second_start[0],
                first_start[1] - second_start[1],
            )
            relative_end = (
                first_end[0] - second_end[0],
                first_end[1] - second_end[1],
            )
            velocity = (
                relative_end[0] - relative_start[0],
                relative_end[1] - relative_start[1],
            )
            quadratic = velocity[0] ** 2 + velocity[1] ** 2
            linear = 2.0 * (
                relative_start[0] * velocity[0]
                + relative_start[1] * velocity[1]
            )
            constant = (
                relative_start[0] ** 2
                + relative_start[1] ** 2
                - threshold**2
            )
            if quadratic <= 1e-18:
                if constant > 1e-12:
                    continue
                lower, upper = 0.0, 1.0
            else:
                discriminant = linear * linear - 4.0 * quadratic * constant
                if discriminant < -1e-12:
                    continue
                root = math.sqrt(max(0.0, discriminant))
                lower = max(0.0, (-linear - root) / (2.0 * quadratic))
                upper = min(1.0, (-linear + root) / (2.0 * quadratic))
                if lower > upper + 1e-12:
                    continue
            duration = overlap_end - overlap_start
            location = (
                first_start[0] + (first_end[0] - first_start[0]) * lower,
                first_start[1] + (first_end[1] - first_start[1]) * lower,
            )
            return location, overlap_start + lower * duration, overlap_start + upper * duration
    return None


def _first_conflict(
    plans: Mapping[str, MotionPlan],
    requests: Mapping[str, MotionRequest],
    initial: tuple[MovementReservation, ...],
    horizon_end: float,
) -> Conflict | None:
    reservations = _joint_reservations(plans, requests, initial, horizon_end)
    selected: tuple[tuple[float, float, float, int, int], Conflict] | None = None
    for index, first in enumerate(reservations):
        for second_index, second in enumerate(reservations[index + 1:], index + 1):
            if first.aircraft_id == second.aircraft_id:
                continue
            details = _conflict_details(first, second)
            if details is None:
                continue
            location, start_time, end_time = details
            goal_conflict = any(
                aircraft_id in requests
                and (requests[aircraft_id].goal.x, requests[aircraft_id].goal.y) == location
                for aircraft_id in (first.aircraft_id, second.aircraft_id)
            )
            conflict = Conflict(
                first.aircraft_id,
                second.aircraft_id,
                Pose(*location),
                start_time,
                end_time,
            )
            key = (0.0 if goal_conflict else 1.0, start_time, end_time, index, second_index)
            if selected is None or key < selected[0]:
                selected = (key, conflict)
    return None if selected is None else selected[1]


def _makespan(plans: Mapping[str, MotionPlan]) -> float:
    return max(plan.trajectory.end_time_min for plan in plans.values())


def _conflict_constraint(
    conflict: Conflict,
    other_id: str,
    plans: Mapping[str, MotionPlan],
    requests: Mapping[str, MotionRequest],
    initial: tuple[MovementReservation, ...],
    horizon_end: float,
) -> MovementReservation | None:
    other = plans.get(other_id)
    if other is not None:
        clearance = requests[other_id].clearance_m
        end_time = (
            horizon_end
            if other.path and conflict.location == other.path[-1]
            else conflict.end_time
        )
    else:
        external = next(
            (reservation for reservation in initial if reservation.aircraft_id == other_id),
            None,
        )
        if external is None:
            return None
        clearance = external.clearance_m
        end_time = (
            horizon_end
            if external.path and conflict.location == external.path[-1]
            else conflict.end_time
        )
    return MovementReservation(
        other_id,
        conflict.start_time,
        end_time,
        (conflict.location, conflict.location),
        clearance,
        "constraint",
        trajectory=(
            TimedPose(conflict.location.x, conflict.location.y, conflict.location.heading_deg, conflict.start_time),
            TimedPose(conflict.location.x, conflict.location.y, conflict.location.heading_deg, end_time),
        ),
    )


def _plan_satisfies_constraints(
    request: MotionRequest,
    plan: MotionPlan,
    constraints: tuple[MovementReservation, ...],
    horizon_end: float,
) -> bool:
    own_reservations = _reservations_from_plan(request, plan, horizon_end)
    for own in own_reservations:
        for other in constraints:
            if own.aircraft_id == other.aircraft_id:
                continue
            if _conflict_details(own, other) is not None:
                return False
    return True


class ConflictBasedSearch:
    """Best-first CBS with accumulated constraints and joint-makespan ordering."""

    def __init__(self, planner: SIPPMotionPlanner, *, max_iterations: int = 100):
        if max_iterations < 0:
            raise ValueError("max_iterations cannot be negative")
        self.planner = planner
        self.max_iterations = int(max_iterations)

    def _plan_agent(
        self,
        request: MotionRequest,
        circular_obstacles: tuple[CircularObstacle, ...],
        reservations: tuple[MovementReservation, ...],
    ) -> MotionPlan | None:
        return self.planner.plan_motion(
            request.start,
            request.goal,
            clearance_m=request.clearance_m,
            circular_obstacles=circular_obstacles,
            dynamic_reservations=reservations,
            earliest_start_time_min=request.earliest_start_time_min,
            speed_mps=request.speed_mps,
            allow_reverse=request.allow_reverse,
            max_turn_deg=request.max_turn_deg,
            final_heading_deg=request.final_heading_deg,
            wheelbase_m=request.wheelbase_m,
        )

    def solve(
        self,
        requests: Sequence[MotionRequest],
        *,
        circular_obstacles: tuple[CircularObstacle, ...] = (),
        dynamic_reservations: tuple[MovementReservation, ...] = (),
    ) -> CBSResult:
        if not requests:
            raise ValueError("CBS requests cannot be empty")
        requests_by_id = {request.aircraft_id: request for request in requests}
        if len(requests_by_id) != len(requests):
            raise ValueError("duplicate aircraft_id in CBS requests")
        if self.planner.heuristic_weight != 1.0:
            raise ValueError("CBS requires heuristic_weight=1.0 for discrete optimality")
        horizon_end = self.planner.max_time_ticks * self.planner.time_step_min
        low_level_expanded = 0
        low_level_budget = False
        constraints: dict[str, tuple[MovementReservation, ...]] = {}
        plans: dict[str, MotionPlan] = {}
        for request in requests:
            plan = self._plan_agent(request, circular_obstacles, dynamic_reservations)
            if plan is None:
                low_level_expanded += self.planner.last_expanded_nodes
                status = (
                    "low_level_budget_exhausted"
                    if self.planner.last_failure_reason == "search_budget_exhausted"
                    else "no_solution"
                )
                return CBSResult({}, (), None, 0, low_level_expanded, status)
            plans[request.aircraft_id] = plan
            low_level_expanded += plan.expanded_nodes

        queue: list[tuple[float, int, int, dict[str, MotionPlan], dict[str, tuple[MovementReservation, ...]]]] = [
            (_makespan(plans), 0, 0, plans, constraints)
        ]
        tie_breaker = 1
        seen: set[tuple[object, ...]] = set()
        expanded = 0
        while queue:
            _, _, _, plans, constraints = heapq.heappop(queue)
            key = _constraints_key(constraints)
            if key in seen:
                continue
            seen.add(key)
            conflict = _first_conflict(plans, requests_by_id, dynamic_reservations, horizon_end)
            if conflict is None:
                return CBSResult(
                    plans=plans,
                    reservations=_joint_reservations(plans, requests_by_id, dynamic_reservations, horizon_end),
                    makespan_min=_makespan(plans),
                    expanded_nodes=expanded,
                    low_level_expanded_nodes=low_level_expanded,
                    status="low_level_budget_exhausted" if low_level_budget else "optimal",
                )
            controllable = [
                agent_id
                for agent_id in (conflict.agent_a, conflict.agent_b)
                if agent_id in requests_by_id
            ]
            if not controllable:
                return CBSResult({}, (), None, expanded, low_level_expanded, "external_conflict", conflict)
            if expanded >= self.max_iterations:
                return CBSResult({}, (), None, expanded, low_level_expanded, "budget_exhausted")
            expanded += 1
            for agent_id in controllable:
                other_id = conflict.agent_b if agent_id == conflict.agent_a else conflict.agent_a
                added_constraint = _conflict_constraint(
                    conflict,
                    other_id,
                    plans,
                    requests_by_id,
                    dynamic_reservations,
                    horizon_end,
                )
                if added_constraint is None:
                    continue
                branch_constraints = {
                    agent: tuple(reservations)
                    for agent, reservations in constraints.items()
                }
                existing_keys = {
                    _reservation_key(reservation)
                    for reservation in branch_constraints.get(agent_id, ())
                }
                if _reservation_key(added_constraint) not in existing_keys:
                    branch_constraints[agent_id] = (
                        branch_constraints.get(agent_id, ()) + (added_constraint,)
                    )
                reservations = dynamic_reservations + branch_constraints[agent_id]
                new_plan = self._plan_agent(requests_by_id[agent_id], circular_obstacles, reservations)
                if new_plan is None:
                    low_level_expanded += self.planner.last_expanded_nodes
                    if self.planner.last_failure_reason == "search_budget_exhausted":
                        low_level_budget = True
                    continue
                if not _plan_satisfies_constraints(
                    requests_by_id[agent_id],
                    new_plan,
                    branch_constraints[agent_id],
                    horizon_end,
                ):
                    continue
                low_level_expanded += new_plan.expanded_nodes
                branch_plans = dict(plans)
                branch_plans[agent_id] = new_plan
                heapq.heappush(
                    queue,
                    (_makespan(branch_plans), expanded, tie_breaker, branch_plans, branch_constraints),
                )
                tie_breaker += 1
        return CBSResult(
            {},
            (),
            None,
            expanded,
            low_level_expanded,
            "low_level_budget_exhausted" if low_level_budget else "no_solution",
        )
