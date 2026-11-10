"""Deterministic Dubins/Reeds-Shepp RRT for carrier-deck motion."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .curves import CurvePath, dubins_path, minimum_turn_radius_m, reeds_shepp_path, truncate_curve
from .domain import MovementReservation, Pose, TimedPose
from .planner import (
    CircularObstacle,
    DeterministicMotionPlanner,
    MotionPlan,
    TimedTrajectory,
    _timed_path_with_distances,
    timed_trajectory_conflicts,
)


@dataclass(frozen=True)
class _RRTNode:
    pose: Pose
    parent: int | None
    curve: CurvePath | None


class CurveRRTMotionPlanner(DeterministicMotionPlanner):
    """Seeded RRT whose local connections satisfy a minimum turn radius."""

    def __init__(
        self,
        *args: object,
        max_iterations: int,
        expansion_step_m: float,
        curve_step_m: float = 0.25,
        goal_connection_interval: int = 10,
        goal_sample_rate: float = 0.1,
        seed: int = 0,
        time_step_min: float = 1.0 / 60.0,
        max_time_min: float = 240.0,
        **kwargs: object,
    ):
        super().__init__(*args, **kwargs)
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if not math.isfinite(expansion_step_m) or expansion_step_m <= 0.0:
            raise ValueError("expansion_step_m must be positive and finite")
        if not math.isfinite(curve_step_m) or curve_step_m <= 0.0:
            raise ValueError("curve_step_m must be positive and finite")
        if goal_connection_interval <= 0:
            raise ValueError("goal_connection_interval must be positive")
        if not 0.0 <= goal_sample_rate <= 1.0:
            raise ValueError("goal_sample_rate must be in [0, 1]")
        if not math.isfinite(time_step_min) or time_step_min <= 0.0:
            raise ValueError("time_step_min must be positive and finite")
        if not math.isfinite(max_time_min) or max_time_min <= 0.0:
            raise ValueError("max_time_min must be positive and finite")
        self.max_iterations = int(max_iterations)
        self.expansion_step_m = float(expansion_step_m)
        self.curve_step_m = float(curve_step_m)
        self.goal_connection_interval = int(goal_connection_interval)
        self.goal_sample_rate = float(goal_sample_rate)
        self.seed = int(seed)
        self.time_step_min = float(time_step_min)
        self.max_time_min = float(max_time_min)
        self.expanded_nodes = 0

    def _curve(self, start: Pose, goal: Pose, radius: float, allow_reverse: bool) -> CurvePath:
        connector = reeds_shepp_path if allow_reverse else dubins_path
        return connector(start, goal, radius, self.curve_step_m)

    @staticmethod
    def _nearest(nodes: list[_RRTNode], sample: Pose) -> int:
        return min(
            range(len(nodes)),
            key=lambda index: (
                (nodes[index].pose.x - sample.x) ** 2
                + (nodes[index].pose.y - sample.y) ** 2
            ),
        )

    def _sample(self, rng: random.Random, goal: Pose) -> Pose:
        if rng.random() < self.goal_sample_rate:
            return goal
        min_x = min(point[0] for point in self.deck_polygon)
        max_x = max(point[0] for point in self.deck_polygon)
        min_y = min(point[1] for point in self.deck_polygon)
        max_y = max(point[1] for point in self.deck_polygon)
        return Pose(
            rng.uniform(min_x, max_x),
            rng.uniform(min_y, max_y),
            rng.uniform(0.0, 360.0),
        )

    @staticmethod
    def _reconstruct(
        nodes: list[_RRTNode],
        index: int,
        connector: CurvePath | None = None,
    ) -> tuple[tuple[Pose, ...], tuple[float, ...]]:
        chain: list[int] = []
        current = index
        while True:
            chain.append(current)
            parent = nodes[current].parent
            if parent is None:
                break
            current = parent
        chain.reverse()
        poses = [nodes[chain[0]].pose]
        distances = [0.0]
        for node_index in chain[1:]:
            curve = nodes[node_index].curve
            assert curve is not None
            poses.extend(curve.poses[1:])
            base = distances[-1]
            distances.extend(base + value for value in curve.sample_distances_m[1:])
        if connector is not None:
            poses.extend(connector.poses[1:])
            base = distances[-1]
            distances.extend(base + value for value in connector.sample_distances_m[1:])
        return tuple(poses), tuple(distances)

    def _timed_plan(
        self,
        poses: tuple[Pose, ...],
        distances: tuple[float, ...],
        *,
        clearance_m: float,
        earliest_start_time_min: float,
        speed_mps: float,
        dynamic_reservations: tuple[MovementReservation, ...],
        planner_name: str,
    ) -> MotionPlan | None:
        duration_min = distances[-1] / (speed_mps * 60.0)
        departure = earliest_start_time_min
        latest_departure = self.max_time_min - duration_min
        while departure <= latest_departure + 1e-9:
            points = _timed_path_with_distances(
                poses,
                distances,
                departure,
                speed_mps,
            )
            if departure > earliest_start_time_min + 1e-9:
                points = (TimedPose(
                    poses[0].x,
                    poses[0].y,
                    poses[0].heading_deg,
                    earliest_start_time_min,
                ),) + points
            trajectory = TimedTrajectory(tuple(points))
            if not timed_trajectory_conflicts(
                trajectory,
                clearance_m,
                dynamic_reservations,
            ):
                return MotionPlan(trajectory, self.expanded_nodes, planner_name)
            departure += self.time_step_min
        return None

    def plan_motion(
        self,
        start: Pose,
        goal: Pose,
        *,
        clearance_m: float,
        circular_obstacles: tuple[CircularObstacle, ...],
        dynamic_reservations: tuple[MovementReservation, ...],
        earliest_start_time_min: float,
        speed_mps: float,
        allow_reverse: bool,
        max_turn_deg: float,
        initial_straight_m: float = 0.0,
        final_straight_m: float = 0.0,
        final_heading_deg: float | None = None,
        wheelbase_m: float = 0.0,
    ) -> MotionPlan | None:
        self.expanded_nodes = 0
        if initial_straight_m or final_straight_m or speed_mps <= 0.0:
            return None
        try:
            radius = minimum_turn_radius_m(wheelbase_m, max_turn_deg)
        except ValueError:
            return None
        target = Pose(
            goal.x,
            goal.y,
            goal.heading_deg if final_heading_deg is None else final_heading_deg,
        )
        rng = random.Random(self.seed)
        nodes = [_RRTNode(start, None, None)]
        planner_name = "reeds_shepp_rrt" if allow_reverse else "dubins_rrt"

        def attempt_goal(index: int) -> MotionPlan | None:
            connector = self._curve(nodes[index].pose, target, radius, allow_reverse)
            if connector.length_m <= 1e-9:
                poses, distances = self._reconstruct(nodes, index)
            else:
                if not self._path_clear(connector.poses, clearance_m, circular_obstacles):
                    return None
                poses, distances = self._reconstruct(nodes, index, connector)
            return self._timed_plan(
                poses,
                distances,
                clearance_m=clearance_m,
                earliest_start_time_min=earliest_start_time_min,
                speed_mps=speed_mps,
                dynamic_reservations=dynamic_reservations,
                planner_name=planner_name,
            )

        direct = attempt_goal(0)
        if direct is not None:
            return direct

        for _ in range(self.max_iterations):
            sample = self._sample(rng, target)
            nearest = self._nearest(nodes, sample)
            full_curve = self._curve(nodes[nearest].pose, sample, radius, allow_reverse)
            prefix = (
                full_curve
                if full_curve.length_m <= self.expansion_step_m
                else truncate_curve(full_curve, self.expansion_step_m, self.curve_step_m)
            )
            if prefix.length_m <= 1e-9 or not self._path_clear(
                prefix.poses,
                clearance_m,
                circular_obstacles,
            ):
                continue
            nodes.append(_RRTNode(prefix.poses[-1], nearest, prefix))
            self.expanded_nodes = len(nodes) - 1
            index = len(nodes) - 1
            if index == 1 or index % self.goal_connection_interval == 0:
                plan = attempt_goal(index)
                if plan is not None:
                    return plan
        return None
