from __future__ import annotations

import math
import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .domain import MovementReservation, Pose, TimedPose
from .curves import (
    CurvePath,
    dubins_path,
    minimum_turn_radius_m,
    reeds_shepp_path,
)
from .geometry import (
    distance,
    heading_between,
    normalize_angle_deg,
    path_turns_valid,
    point_to_segment_distance,
    polyline_length,
    segment_distance,
)
from .geometry_shapely import ShapelyMotionCollisionChecker


Point = tuple[float, float]


@dataclass(frozen=True)
class TimedTrajectory:
    """Deterministic continuous motion samples for one aircraft action."""

    points: tuple[TimedPose, ...]

    @property
    def path(self) -> tuple[Pose, ...]:
        return tuple(Pose(point.x, point.y, point.heading_deg) for point in self.points)

    @property
    def start_time_min(self) -> float:
        return self.points[0].time_min

    @property
    def end_time_min(self) -> float:
        return self.points[-1].time_min


@dataclass(frozen=True)
class MotionPlan:
    """A kinematically generated candidate before environment hull validation."""

    trajectory: TimedTrajectory
    expanded_nodes: int
    planner_name: str

    @property
    def path(self) -> tuple[Pose, ...]:
        return self.trajectory.path

    @property
    def duration_min(self) -> float:
        return self.trajectory.end_time_min - self.trajectory.start_time_min


@dataclass
class ReservationTable:
    """Copyable deterministic store of active aircraft time-space occupancy.

    Parking-site/runway/resource reservations remain in the environment's
    existing typed stores; this table is the common trajectory layer used by
    every movement kind and included in fork/state replay.
    """

    movements: list[MovementReservation]

    def __init__(self, movements: tuple[MovementReservation, ...] = ()):
        self.movements = list(movements)

    def copy(self) -> "ReservationTable":
        return ReservationTable(tuple(self.movements))

    def reserve(self, reservation: MovementReservation) -> None:
        self.movements.append(reservation)

    def release_through(self, time_min: float) -> None:
        self.movements = [
            reservation
            for reservation in self.movements
            if reservation.end_time > time_min + 1e-9
        ]

    def active(self) -> tuple[MovementReservation, ...]:
        return tuple(self.movements)

    def conflicts(
        self,
        trajectory: TimedTrajectory,
        clearance_m: float,
    ) -> bool:
        """Return whether a proposed trajectory overlaps an active reservation.

        This is deliberately a conservative centre-clearance pre-gate.  The
        environment subsequently performs the authoritative full-aircraft
        swept-polygon check, using the very same time stamps.
        """

        return timed_trajectory_conflicts(
            trajectory,
            clearance_m,
            self.active(),
        )

    def state_key(self) -> tuple[tuple[object, ...], ...]:
        return tuple(
            (
                item.aircraft_id,
                round(item.start_time, 8),
                round(item.end_time, 8),
                item.purpose,
                tuple(
                    (
                        round(point.x, 8),
                        round(point.y, 8),
                        round(point.heading_deg, 8),
                        round(point.time_min, 8),
                    )
                    for point in item.trajectory
                ),
            )
            for item in sorted(
                self.movements,
                key=lambda item: (item.end_time, item.aircraft_id, item.purpose),
            )
        )


@dataclass(frozen=True)
class CircularObstacle:
    center: Point
    radius_m: float
    owner: str


class DeterministicMotionPlanner:
    """Small deterministic visibility planner used as the v1 hard-constraint engine.

    It searches a bounded set of direct/dog-leg polylines, then rejects paths that
    violate the configured deck, turn, clearance, or time-reservation constraints.
    The interface is intentionally replaceable by Hybrid A*/SIPP in a later stage.
    """

    def __init__(
        self,
        deck_polygon: tuple[Point, ...],
        fixed_obstacles: tuple[tuple[Point, ...], ...],
        *,
        dogleg_offsets_m: tuple[float, ...],
        final_heading_tolerance_deg: float,
        tow_grid_resolution_m: float,
        tow_grid_max_expansions: int,
        tow_grid_goal_tolerance_factor: float,
    ):
        self.deck_polygon = deck_polygon
        self.fixed_obstacles = fixed_obstacles
        self._collision_checker = ShapelyMotionCollisionChecker(
            deck_polygon,
            fixed_obstacles,
        )
        self.dogleg_offsets_m = dogleg_offsets_m
        self.final_heading_tolerance_deg = final_heading_tolerance_deg
        self.tow_grid_resolution_m = tow_grid_resolution_m
        self.tow_grid_max_expansions = tow_grid_max_expansions
        self.tow_grid_goal_tolerance_factor = tow_grid_goal_tolerance_factor
        # ``None`` means the last request succeeded (or none was made).  This
        # diagnostic never relaxes a hard constraint; callers use it to
        # distinguish "no geometric path" from "search budget exhausted".
        self.last_failure_reason: str | None = None
        self.last_expanded_nodes = 0

    def plan(
        self,
        start: Pose,
        goal: Pose,
        *,
        clearance_m: float,
        circular_obstacles: tuple[CircularObstacle, ...],
        allow_reverse: bool,
        max_turn_deg: float,
        initial_straight_m: float = 0.0,
        final_straight_m: float = 0.0,
        final_heading_deg: float | None = None,
    ) -> tuple[Pose, ...] | None:
        candidates: list[tuple[Pose, ...]] = []
        start_anchor = start
        prefix: list[Pose] = [start]
        if initial_straight_m > 0:
            theta = math.radians(start.heading_deg)
            start_anchor = Pose(
                start.x + initial_straight_m * math.cos(theta),
                start.y + initial_straight_m * math.sin(theta),
                start.heading_deg,
            )
            prefix.append(start_anchor)

        end_anchor = goal
        suffix: list[Pose] = [goal]
        if final_straight_m > 0:
            heading = goal.heading_deg if final_heading_deg is None else final_heading_deg
            theta = math.radians(heading)
            end_anchor = Pose(goal.x - final_straight_m * math.cos(theta), goal.y - final_straight_m * math.sin(theta), heading)
            suffix = [end_anchor, goal]

        candidates.append(tuple(prefix + [end_anchor] + suffix[1:]))
        mid_x = 0.5 * (start_anchor.x + end_anchor.x)
        mid_y = 0.5 * (start_anchor.y + end_anchor.y)
        for offset in self.dogleg_offsets_m:
            candidates.append(tuple(prefix + [Pose(mid_x, mid_y + offset), end_anchor] + suffix[1:]))
            candidates.append(tuple(prefix + [Pose(mid_x + offset, mid_y), end_anchor] + suffix[1:]))

        valid: list[tuple[Pose, ...]] = []
        for path in candidates:
            if not allow_reverse and not path_turns_valid(path, max_turn_deg, start.heading_deg):
                continue
            if final_heading_deg is not None and len(path) >= 2:
                last_heading = heading_between(path[-2], path[-1])
                if (
                    abs(normalize_angle_deg(last_heading - final_heading_deg))
                    > self.final_heading_tolerance_deg
                ):
                    continue
            if self._path_clear(path, clearance_m, circular_obstacles):
                valid.append(path)
        if valid:
            return min(valid, key=polyline_length)
        if allow_reverse:
            return self._grid_plan(start, goal, clearance_m, circular_obstacles)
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
        """Legacy-compatible timed wrapper for the frozen V1 planner."""

        del wheelbase_m
        self.last_failure_reason = None
        self.last_expanded_nodes = 0
        path = self.plan(
            start,
            goal,
            clearance_m=clearance_m,
            circular_obstacles=circular_obstacles,
            allow_reverse=allow_reverse,
            max_turn_deg=max_turn_deg,
            initial_straight_m=initial_straight_m,
            final_straight_m=final_straight_m,
            final_heading_deg=final_heading_deg,
        )
        if path is None:
            self.last_failure_reason = "no_path"
            return None
        trajectory = TimedTrajectory(
            _timed_path(path, earliest_start_time_min, speed_mps)
        )
        # Preserve the frozen V1 planner's historical conservative geometric
        # reservation rule.  Physical-v2 selects Hybrid A* below and uses the
        # time-aligned rule; changing this branch would silently alter legacy
        # schedules and their contract fingerprints.
        if self._legacy_conflicts_with_reservations(
            path,
            earliest_start_time_min,
            earliest_start_time_min + trajectory.end_time_min - trajectory.start_time_min,
            clearance_m,
            dynamic_reservations,
        ):
            self.last_failure_reason = "reservation_conflict"
            return None
        return MotionPlan(trajectory, expanded_nodes=0, planner_name="legacy_visibility")

    def _grid_plan(
        self,
        start: Pose,
        goal: Pose,
        clearance_m: float,
        circular_obstacles: tuple[CircularObstacle, ...],
    ) -> tuple[Pose, ...] | None:
        """A* fallback for towing, where reverse motion makes a 2-D grid admissible."""
        resolution_m = self.tow_grid_resolution_m
        min_x = min(point[0] for point in self.deck_polygon)
        max_x = max(point[0] for point in self.deck_polygon)
        min_y = min(point[1] for point in self.deck_polygon)
        max_y = max(point[1] for point in self.deck_polygon)
        goal_node = (
            round((goal.x - start.x) / resolution_m),
            round((goal.y - start.y) / resolution_m),
        )

        def pose_for(node: tuple[int, int]) -> Pose:
            return Pose(start.x + node[0] * resolution_m, start.y + node[1] * resolution_m)

        def heuristic(node: tuple[int, int]) -> float:
            pose = pose_for(node)
            return distance((pose.x, pose.y), (goal.x, goal.y))

        open_heap: list[tuple[float, float, tuple[int, int]]] = [(heuristic((0, 0)), 0.0, (0, 0))]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        costs = {(0, 0): 0.0}
        visited: set[tuple[int, int]] = set()
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        reached: tuple[int, int] | None = None

        while open_heap and len(visited) < self.tow_grid_max_expansions:
            _, current_cost, current = heapq.heappop(open_heap)
            if current in visited:
                continue
            visited.add(current)
            current_pose = pose_for(current)
            if (
                distance((current_pose.x, current_pose.y), (goal.x, goal.y))
                <= resolution_m * self.tow_grid_goal_tolerance_factor
            ):
                if self._path_clear((current_pose, goal), clearance_m, circular_obstacles):
                    reached = current
                    break
            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)
                neighbor_pose = pose_for(neighbor)
                if not (min_x <= neighbor_pose.x <= max_x and min_y <= neighbor_pose.y <= max_y):
                    continue
                if not self._path_clear((current_pose, neighbor_pose), clearance_m, circular_obstacles):
                    continue
                step_cost = resolution_m * (2**0.5 if dx and dy else 1.0)
                new_cost = current_cost + step_cost
                if new_cost + 1e-9 >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(open_heap, (new_cost + heuristic(neighbor), new_cost, neighbor))

        if reached is None:
            return None
        nodes = [reached]
        while nodes[-1] != (0, 0):
            nodes.append(came_from[nodes[-1]])
        nodes.reverse()
        raw = [start] + [pose_for(node) for node in nodes[1:]] + [goal]
        simplified: list[Pose] = [raw[0]]
        index = 0
        while index < len(raw) - 1:
            next_index = len(raw) - 1
            while next_index > index + 1:
                if self._path_clear((raw[index], raw[next_index]), clearance_m, circular_obstacles):
                    break
                next_index -= 1
            simplified.append(raw[next_index])
            index = next_index
        return tuple(simplified)

    def _path_clear(
        self,
        path: tuple[Pose, ...],
        clearance_m: float,
        circular_obstacles: tuple[CircularObstacle, ...],
    ) -> bool:
        return self._collision_checker.path_clear(path, clearance_m, circular_obstacles)

    @staticmethod
    def conflicts_with_reservations(
        path: tuple[Pose, ...],
        start_time: float,
        end_time: float,
        clearance_m: float,
        reservations: tuple[MovementReservation, ...],
    ) -> bool:
        return timed_trajectory_conflicts(
            TimedTrajectory(_timed_path_for_interval(path, start_time, end_time)),
            clearance_m,
            reservations,
        )

    @staticmethod
    def _legacy_conflicts_with_reservations(
        path: tuple[Pose, ...],
        start_time: float,
        end_time: float,
        clearance_m: float,
        reservations: tuple[MovementReservation, ...],
    ) -> bool:
        """The old V1 space-only reservation predicate, kept for compatibility."""

        for reservation in reservations:
            if end_time <= reservation.start_time or start_time >= reservation.end_time:
                continue
            threshold = clearance_m + reservation.clearance_m
            for a, b in zip(path, path[1:]):
                for c, d in zip(reservation.path, reservation.path[1:]):
                    if (
                        segment_distance((a.x, a.y), (b.x, b.y), (c.x, c.y), (d.x, d.y))
                        < threshold
                    ):
                        return True
        return False


class HybridAStarMotionPlanner(DeterministicMotionPlanner):
    """Source-spec Hybrid A* with deterministic time-parameterized output.

    The inherited visibility/grid planner remains available only as a fallback
    for explicitly reverse-capable towing.  Recovery and launch use the bicycle
    model with the source's independent 16 px path grid and 10 degree heading
    grid.  The environment still performs the authoritative full-aircraft
    swept-volume validation on the returned trajectory.
    """

    def __init__(
        self,
        *args: object,
        path_grid_resolution_m: float,
        heading_resolution_deg: float,
        motion_primitive_length_m: float,
        steer_angles_deg: tuple[float, ...],
        max_expansions: int,
        goal_position_tolerance_m: float,
        goal_heading_tolerance_deg: float,
        heuristic_weight: float = 1.0,
        curve_model: str | None = None,
        curve_step_m: float = 0.25,
        **kwargs: object,
    ):
        super().__init__(*args, **kwargs)
        if heuristic_weight < 1.0:
            raise ValueError("heuristic_weight must be at least 1.0")
        if curve_model not in {None, "dubins", "reeds_shepp"}:
            raise ValueError("curve_model must be dubins or reeds_shepp")
        if curve_step_m <= 0.0:
            raise ValueError("curve_step_m must be positive")
        self.path_grid_resolution_m = path_grid_resolution_m
        self.heading_resolution_deg = heading_resolution_deg
        self.motion_primitive_length_m = motion_primitive_length_m
        self.steer_angles_deg = steer_angles_deg
        self.max_expansions = max_expansions
        self.goal_position_tolerance_m = goal_position_tolerance_m
        self.goal_heading_tolerance_deg = goal_heading_tolerance_deg
        self.heuristic_weight = float(heuristic_weight)
        self.curve_model = curve_model
        self.curve_step_m = float(curve_step_m)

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
        self.last_failure_reason = None
        self.last_expanded_nodes = 0
        if wheelbase_m <= 0:
            self.last_failure_reason = "invalid_request"
            return None
        if initial_straight_m or final_straight_m:
            # The physical-v2 profile explicitly sets both to zero.  Retaining
            # this guard prevents hidden legacy staging segments from being
            # mistaken for Hybrid A* motion primitives.
            self.last_failure_reason = "invalid_request"
            return None
        min_radius = None
        if self.curve_model is not None:
            expected_model = "reeds_shepp" if allow_reverse else "dubins"
            if self.curve_model != expected_model:
                self.last_failure_reason = "invalid_request"
                return None
            try:
                min_radius = minimum_turn_radius_m(wheelbase_m, max_turn_deg)
            except ValueError:
                self.last_failure_reason = "invalid_request"
                return None
        target_heading = goal.heading_deg if final_heading_deg is None else final_heading_deg
        result = self._hybrid_path(
            start,
            goal,
            target_heading,
            clearance_m=clearance_m,
            circular_obstacles=circular_obstacles,
            allow_reverse=allow_reverse,
            max_turn_deg=max_turn_deg,
            wheelbase_m=wheelbase_m,
            min_radius_m=min_radius,
        )
        if result is None:
            if self.last_failure_reason is None:
                self.last_failure_reason = "no_path"
            return None
        path, expanded_nodes, sample_distances = result
        self.last_expanded_nodes = expanded_nodes
        trajectory = TimedTrajectory(
            _timed_path(path, earliest_start_time_min, speed_mps)
            if sample_distances is None
            else _timed_path_with_distances(path, sample_distances, earliest_start_time_min, speed_mps)
        )
        if timed_trajectory_conflicts(trajectory, clearance_m, dynamic_reservations):
            self.last_failure_reason = "reservation_conflict"
            return None
        planner_name = "hybrid_astar"
        if self.curve_model is not None:
            planner_name += f"_{self.curve_model}"
        return MotionPlan(
            trajectory,
            expanded_nodes=expanded_nodes,
            planner_name=planner_name,
        )

    def _hybrid_path(
        self,
        start: Pose,
        goal: Pose,
        target_heading_deg: float,
        *,
        clearance_m: float,
        circular_obstacles: tuple[CircularObstacle, ...],
        allow_reverse: bool,
        max_turn_deg: float,
        wheelbase_m: float,
        min_radius_m: float | None = None,
    ) -> tuple[tuple[Pose, ...], int, tuple[float, ...] | None] | None:
        resolution = self.path_grid_resolution_m
        heading_resolution = self.heading_resolution_deg
        heading_bins = int(round(360.0 / heading_resolution))

        def heading_index(heading: float) -> int:
            return int(round((heading % 360.0) / heading_resolution)) % heading_bins

        def state_key(pose: Pose) -> tuple[int, int, int]:
            return (
                int(math.floor(pose.x / resolution)),
                int(math.floor(pose.y / resolution)),
                heading_index(pose.heading_deg),
            )

        def heuristic(pose: Pose) -> float:
            position = distance((pose.x, pose.y), (goal.x, goal.y))
            heading_delta = abs(normalize_angle_deg(pose.heading_deg - target_heading_deg))
            return position + self.motion_primitive_length_m * 0.1 * (
                heading_delta / heading_resolution
            )

        start_key = state_key(start)
        queue: list[tuple[float, float, int, tuple[int, int, int], Pose]] = [
            (self.heuristic_weight * heuristic(start), 0.0, 0, start_key, start)
        ]
        costs: dict[tuple[int, int, int], float] = {start_key: 0.0}
        parents: dict[tuple[int, int, int], tuple[tuple[int, int, int], tuple[Pose, ...]]] = {}
        poses: dict[tuple[int, int, int], Pose] = {start_key: start}
        tie_breaker = 1
        expansions = 0

        travel_directions = (1.0, -1.0) if allow_reverse else (1.0,)
        while queue and expansions < self.max_expansions:
            _, cost, _, current_key, current = heapq.heappop(queue)
            if cost > costs.get(current_key, float("inf")) + 1e-9:
                continue
            expansions += 1
            analytic = None
            if self.curve_model is not None and min_radius_m is not None:
                exact_goal = Pose(goal.x, goal.y, target_heading_deg)
                connector = dubins_path if self.curve_model == "dubins" else reeds_shepp_path
                analytic = connector(current, exact_goal, min_radius_m, self.curve_step_m)
            connection = analytic.poses if analytic is not None else (
                None if self.curve_model is not None else self._terminal_connection(
                    current,
                    goal,
                    target_heading_deg,
                    max_turn_deg=max_turn_deg,
                )
            )
            if connection is not None and self._path_clear(
                connection,
                clearance_m,
                circular_obstacles,
            ):
                nodes = [current_key]
                while nodes[-1] in parents:
                    nodes.append(parents[nodes[-1]][0])
                nodes.reverse()
                path: list[Pose] = [poses[nodes[0]]]
                distances: list[float] = [0.0]
                for node in nodes[1:]:
                    primitive = parents[node][1]
                    path.extend(primitive)
                    substep = self.motion_primitive_length_m / 2.0
                    base_distance = distances[-1]
                    distances.extend(base_distance + substep * index for index in range(1, len(primitive) + 1))
                if analytic is not None:
                    path.extend(analytic.poses[1:])
                    base_distance = distances[-1]
                    distances.extend(
                        base_distance + value
                        for value in analytic.sample_distances_m[1:]
                    )
                else:
                    path.extend(connection[1:])
                if self.curve_model is not None:
                    dense_path, dense_distances = self._densify_with_distances(
                        tuple(path), tuple(distances)
                    )
                    return dense_path, expansions, dense_distances
                return self._densify_kinematic_path(tuple(path)), expansions, None

            for direction in travel_directions:
                for steer_deg in self.steer_angles_deg:
                    if abs(steer_deg) > max_turn_deg + 1e-9:
                        continue
                    primitive = self._bicycle_primitive(
                        current,
                        steer_deg=steer_deg,
                        direction=direction,
                        wheelbase_m=wheelbase_m,
                    )
                    end = primitive[-1]
                    if not self._path_clear(
                        (current,) + primitive,
                        clearance_m,
                        circular_obstacles,
                    ):
                        continue
                    next_key = state_key(end)
                    primitive_cost = self.motion_primitive_length_m * (1.0 + 0.01 * abs(steer_deg))
                    new_cost = cost + primitive_cost
                    if new_cost + 1e-9 >= costs.get(next_key, float("inf")):
                        continue
                    costs[next_key] = new_cost
                    poses[next_key] = end
                    parents[next_key] = (current_key, primitive)
                    heapq.heappush(
                        queue,
                        (new_cost + self.heuristic_weight * heuristic(end), new_cost, tie_breaker, next_key, end),
                    )
                    tie_breaker += 1
        if queue and expansions >= self.max_expansions:
            self.last_failure_reason = "search_budget_exhausted"
        return None

    def _bicycle_primitive(
        self,
        start: Pose,
        *,
        steer_deg: float,
        direction: float,
        wheelbase_m: float,
    ) -> tuple[Pose, ...]:
        # Source integrates every 64 px primitive in two deterministic bicycle
        # substeps.  Keep the same integration count after metric conversion.
        segment_length = direction * self.motion_primitive_length_m / 2.0
        steer = math.radians(steer_deg)
        theta = math.radians(start.heading_deg)
        x, y = start.x, start.y
        points: list[Pose] = []
        for _ in range(2):
            delta = (segment_length / wheelbase_m) * math.tan(steer)
            midpoint = theta + delta / 2.0
            x += segment_length * math.cos(midpoint)
            y += segment_length * math.sin(midpoint)
            theta += delta
            points.append(Pose(x, y, math.degrees(theta) % 360.0))
        return tuple(points)

    def _densify_with_distances(
        self,
        path: tuple[Pose, ...],
        distances: tuple[float, ...],
    ) -> tuple[tuple[Pose, ...], tuple[float, ...]]:
        if len(path) < 2:
            return path, distances
        result: list[Pose] = [path[0]]
        result_distances: list[float] = [distances[0]]
        for index, (left, right) in enumerate(zip(path, path[1:])):
            arc_length = distances[index + 1] - distances[index]
            if arc_length <= 1e-12:
                continue
            dx, dy = right.x - left.x, right.y - left.y
            heading_rad = math.radians(left.heading_deg)
            forward_projection = dx * math.cos(heading_rad) + dy * math.sin(heading_rad)
            signed_length = arc_length if forward_projection >= 0.0 else -arc_length
            heading_delta = math.radians(normalize_angle_deg(right.heading_deg - left.heading_deg))
            curvature = heading_delta / signed_length
            subdivisions = max(1, int(math.ceil(arc_length / 0.25)))
            for subdivision in range(1, subdivisions + 1):
                if subdivision == subdivisions:
                    result.append(right)
                else:
                    signed_distance = signed_length * subdivision / subdivisions
                    theta = heading_rad + curvature * signed_distance
                    if abs(curvature) <= 1e-12:
                        x = left.x + signed_distance * math.cos(heading_rad)
                        y = left.y + signed_distance * math.sin(heading_rad)
                    else:
                        x = left.x + (math.sin(theta) - math.sin(heading_rad)) / curvature
                        y = left.y - (math.cos(theta) - math.cos(heading_rad)) / curvature
                    result.append(Pose(x, y, math.degrees(theta) % 360.0))
                result_distances.append(distances[index] + arc_length * subdivision / subdivisions)
        return tuple(result), tuple(result_distances)

    def _densify_kinematic_path(self, path: tuple[Pose, ...]) -> tuple[Pose, ...]:
        """Materialize source primitive arcs at the full-body sweep resolution.

        Search state successors intentionally remain the source's two
        midpoint-integrated substeps.  The returned trajectory is denser: each
        source substep is reconstructed as a constant-curvature arc at no more
        than 0.25 m spacing, then anchored to the exact source successor.  This
        prevents a chord between two valid samples from cutting through an
        obstacle during the final aircraft-envelope validation.
        """

        if len(path) < 2:
            return path
        max_spacing = 0.25
        source_substep = self.motion_primitive_length_m / 2.0
        result: list[Pose] = [path[0]]
        for left, right in zip(path, path[1:]):
            dx, dy = right.x - left.x, right.y - left.y
            displacement = math.hypot(dx, dy)
            if displacement <= 1e-12:
                result.append(right)
                continue
            heading_rad = math.radians(left.heading_deg)
            forward_projection = dx * math.cos(heading_rad) + dy * math.sin(heading_rad)
            signed_length = source_substep if forward_projection >= 0 else -source_substep
            heading_delta_deg = normalize_angle_deg(right.heading_deg - left.heading_deg)
            heading_delta_rad = math.radians(heading_delta_deg)
            curvature = heading_delta_rad / signed_length
            subdivisions = max(1, int(math.ceil(abs(signed_length) / max_spacing)))
            for index in range(1, subdivisions + 1):
                fraction = index / subdivisions
                if index == subdivisions:
                    # Preserve the source midpoint-integrated successor
                    # exactly; no derived floating point value replaces it.
                    result.append(right)
                    continue
                arc_length = signed_length * fraction
                theta = heading_rad + curvature * arc_length
                if abs(curvature) <= 1e-12:
                    x = left.x + arc_length * math.cos(heading_rad)
                    y = left.y + arc_length * math.sin(heading_rad)
                else:
                    x = left.x + (math.sin(theta) - math.sin(heading_rad)) / curvature
                    y = left.y - (math.cos(theta) - math.cos(heading_rad)) / curvature
                result.append(Pose(x, y, math.degrees(theta) % 360.0))
        return tuple(result)

    def _terminal_connection(
        self,
        current: Pose,
        goal: Pose,
        target_heading_deg: float,
        *,
        max_turn_deg: float,
    ) -> tuple[Pose, ...] | None:
        heading_delta = abs(normalize_angle_deg(current.heading_deg - target_heading_deg))
        if distance((current.x, current.y), (goal.x, goal.y)) > self.goal_position_tolerance_m:
            return None
        if heading_delta > self.goal_heading_tolerance_deg:
            return None
        # Match the source's grid/tolerance termination.  Crucially, return the
        # actual kinematic state rather than appending an exact target pose: an
        # appended pose would be an unvalidated short teleport and can create a
        # heading discontinuity at a parking or catapult endpoint.
        del max_turn_deg
        return (current,)


def movement_duration_min(path: tuple[Pose, ...], speed_mps: float) -> float:
    if speed_mps <= 0:
        raise ValueError("speed_mps must be positive")
    return polyline_length(path) / (speed_mps * 60.0)


def _timed_curve_for_interval(
    path: CurvePath,
    start_time_min: float,
    end_time_min: float,
) -> tuple[TimedPose, ...]:
    if path.length_m <= 1e-12:
        return tuple(
            TimedPose(pose.x, pose.y, pose.heading_deg, start_time_min)
            for pose in path.poses
        )
    scale = (end_time_min - start_time_min) / path.length_m
    return tuple(
        TimedPose(pose.x, pose.y, pose.heading_deg, start_time_min + distance * scale)
        for pose, distance in zip(path.poses, path.sample_distances_m)
    )


def _timed_path_with_distances(
    path: tuple[Pose, ...],
    distances: tuple[float, ...],
    start_time_min: float,
    speed_mps: float,
) -> tuple[TimedPose, ...]:
    if speed_mps <= 0.0:
        raise ValueError("speed_mps must be positive")
    if len(path) != len(distances):
        raise ValueError("path and arc-length samples must have the same length")
    return tuple(
        TimedPose(pose.x, pose.y, pose.heading_deg, start_time_min + distance / (speed_mps * 60.0))
        for pose, distance in zip(path, distances)
    )


def _timed_path(
    path: tuple[Pose, ...],
    start_time_min: float,
    speed_mps: float,
) -> tuple[TimedPose, ...]:
    """Attach monotonic simulation times to a geometric path."""

    if not path:
        return ()
    result = [TimedPose(path[0].x, path[0].y, path[0].heading_deg, start_time_min)]
    elapsed = 0.0
    for previous, current in zip(path, path[1:]):
        elapsed += distance((previous.x, previous.y), (current.x, current.y)) / (speed_mps * 60.0)
        result.append(TimedPose(current.x, current.y, current.heading_deg, start_time_min + elapsed))
    return tuple(result)


def _timed_path_for_interval(
    path: tuple[Pose, ...],
    start_time_min: float,
    end_time_min: float,
) -> tuple[TimedPose, ...]:
    """Time a legacy polyline over an explicit interval by arc length."""

    if not path:
        return ()
    if end_time_min < start_time_min - 1e-9:
        raise ValueError("reservation end_time must not precede start_time")
    total = polyline_length(path)
    if total <= 1e-12:
        if end_time_min - start_time_min <= 1e-12:
            return (TimedPose(path[0].x, path[0].y, path[0].heading_deg, start_time_min),)
        return (
            TimedPose(path[0].x, path[0].y, path[0].heading_deg, start_time_min),
            TimedPose(path[-1].x, path[-1].y, path[-1].heading_deg, end_time_min),
        )
    duration = max(0.0, end_time_min - start_time_min)
    elapsed = 0.0
    result = [TimedPose(path[0].x, path[0].y, path[0].heading_deg, start_time_min)]
    for previous, current in zip(path, path[1:]):
        elapsed += distance((previous.x, previous.y), (current.x, current.y))
        result.append(
            TimedPose(
                current.x,
                current.y,
                current.heading_deg,
                start_time_min + duration * elapsed / total,
            )
        )
    return tuple(result)


def _trajectory_segments(
    trajectory: tuple[TimedPose, ...],
) -> tuple[tuple[TimedPose, TimedPose], ...]:
    if any(
        right.time_min < left.time_min - 1e-9
        for left, right in zip(trajectory, trajectory[1:])
    ):
        raise ValueError("trajectory times must be non-decreasing")
    return tuple(zip(trajectory, trajectory[1:]))


def _point_at_time(left: TimedPose, right: TimedPose, time_min: float) -> Point:
    interval = right.time_min - left.time_min
    fraction = 0.0 if interval <= 1e-12 else (time_min - left.time_min) / interval
    return (
        left.x + (right.x - left.x) * fraction,
        left.y + (right.y - left.y) * fraction,
    )


def _reservation_trajectory(reservation: MovementReservation) -> tuple[TimedPose, ...]:
    if reservation.trajectory:
        return reservation.trajectory
    return _timed_path_for_interval(
        reservation.path,
        reservation.start_time,
        reservation.end_time,
    )


def timed_trajectory_conflicts(
    trajectory: TimedTrajectory,
    clearance_m: float,
    reservations: tuple[MovementReservation, ...],
) -> bool:
    """Detect same-time, same-place, head-on, and tailgating centre conflicts."""

    return _trajectory_conflicts_with_data(
        trajectory,
        clearance_m,
        _reservation_conflict_data(reservations),
    )


@dataclass(frozen=True)
class _ReservationConflictData:
    clearance_m: float
    segments: tuple[tuple[TimedPose, TimedPose], ...]


def _reservation_conflict_data(
    reservations: tuple[MovementReservation, ...],
) -> tuple[_ReservationConflictData, ...]:
    return tuple(
        _ReservationConflictData(
            reservation.clearance_m,
            _trajectory_segments(_reservation_trajectory(reservation)),
        )
        for reservation in reservations
    )


def _trajectory_conflicts_with_data(
    trajectory: TimedTrajectory,
    clearance_m: float,
    reservation_data: tuple[_ReservationConflictData, ...],
) -> bool:
    """Detect same-time, same-place, head-on, and tailgating centre conflicts.

    On every pair of overlapping linear time segments, relative aircraft
    displacement is also linear.  Its distance to the origin therefore finds
    the exact closest approach over that interval, avoiding the common error
    of comparing two geometrically intersecting paths at different times.
    Full polygon sweeps remain the final, stronger legality check in ``env``.
    """

    candidate_segments = _trajectory_segments(trajectory.points)
    if not candidate_segments:
        return False
    for reservation in reservation_data:
        threshold = clearance_m + reservation.clearance_m
        for candidate_left, candidate_right in candidate_segments:
            for reserved_left, reserved_right in reservation.segments:
                overlap_start = max(candidate_left.time_min, reserved_left.time_min)
                overlap_end = min(candidate_right.time_min, reserved_right.time_min)
                if overlap_end < overlap_start - 1e-9:
                    continue
                candidate_start = _point_at_time(
                    candidate_left, candidate_right, overlap_start
                )
                candidate_end = _point_at_time(
                    candidate_left, candidate_right, overlap_end
                )
                reserved_start = _point_at_time(
                    reserved_left, reserved_right, overlap_start
                )
                reserved_end = _point_at_time(
                    reserved_left, reserved_right, overlap_end
                )
                relative_start = (
                    candidate_start[0] - reserved_start[0],
                    candidate_start[1] - reserved_start[1],
                )
                relative_end = (
                    candidate_end[0] - reserved_end[0],
                    candidate_end[1] - reserved_end[1],
                )
                if (
                    point_to_segment_distance((0.0, 0.0), relative_start, relative_end)
                    <= threshold + 1e-9
                ):
                    return True
    return False


@dataclass(frozen=True)
class _SafeInterval:
    start: float
    end: float


@dataclass(frozen=True)
class MotionRequest:
    aircraft_id: str
    start: Pose
    goal: Pose
    clearance_m: float
    speed_mps: float
    earliest_start_time_min: float = 0.0
    allow_reverse: bool = True
    max_turn_deg: float = 180.0
    final_heading_deg: float | None = None
    purpose: str = "relocate"
    wheelbase_m: float = 0.0


@dataclass(frozen=True)
class PrioritizedMotionPlan:
    plans: Mapping[str, MotionPlan]
    reservations: tuple[MovementReservation, ...]
    expanded_nodes: int
    planner_name: str = "prioritized_sipp_grid"


def _stationary_reservation(
    aircraft_id: str,
    pose: Pose,
    start_time: float,
    end_time: float,
    clearance_m: float,
    purpose: str,
) -> MovementReservation:
    points = (
        TimedPose(pose.x, pose.y, pose.heading_deg, start_time),
        TimedPose(pose.x, pose.y, pose.heading_deg, end_time),
    ) if end_time > start_time else (
        TimedPose(pose.x, pose.y, pose.heading_deg, start_time),
    )
    return MovementReservation(
        aircraft_id,
        start_time,
        end_time,
        (pose, pose),
        clearance_m,
        purpose,
        trajectory=points,
    )


@dataclass(frozen=True)
class _SIPPContext:
    start: Pose
    resolution_m: float
    speed_mps: float
    clearance_m: float
    circular_obstacles: tuple[CircularObstacle, ...]
    conflict_data: tuple[_ReservationConflictData, ...]
    max_time_ticks: int
    time_step_min: float
    min_radius_m: float | None


def _segment_time_within_circle(
    left: TimedPose,
    right: TimedPose,
    center: Point,
    radius_m: float,
) -> tuple[float, float] | None:
    dx = right.x - left.x
    dy = right.y - left.y
    a = dx * dx + dy * dy
    ox = left.x - center[0]
    oy = left.y - center[1]
    if a <= 1e-18:
        if ox * ox + oy * oy <= radius_m * radius_m + 1e-12:
            return (left.time_min, right.time_min)
        return None
    b = 2.0 * (dx * ox + dy * oy)
    c = ox * ox + oy * oy - radius_m * radius_m
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    root = math.sqrt(max(0.0, discriminant))
    first = (-b - root) / (2.0 * a)
    second = (-b + root) / (2.0 * a)
    lower = max(0.0, min(first, second))
    upper = min(1.0, max(first, second))
    if lower > upper + 1e-12:
        return None
    duration = right.time_min - left.time_min
    return (left.time_min + lower * duration, left.time_min + upper * duration)


class SIPPMotionPlanner(DeterministicMotionPlanner):
    """Integer-time safe-interval A* for reverse-capable 2-D towing.

    The search is deliberately limited to a grid approximation.  Returned
    trajectories are checked again with the continuous time-aligned conflict
    predicate, so discretization can cause conservative failure, not an
    unchecked collision or a continuous-optimality claim.
    """

    def __init__(
        self,
        *args: object,
        time_step_min: float,
        max_time_min: float,
        heuristic_weight: float = 1.0,
        rotation_speed_deg_s: float = 30.0,
        curve_model: str | None = None,
        curve_step_m: float = 0.25,
        **kwargs: object,
    ):
        super().__init__(*args, **kwargs)
        if time_step_min <= 0.0:
            raise ValueError("time_step_min must be positive")
        if max_time_min < time_step_min:
            raise ValueError("max_time_min must be at least time_step_min")
        if heuristic_weight < 1.0:
            raise ValueError("heuristic_weight must be at least 1.0")
        if rotation_speed_deg_s <= 0.0:
            raise ValueError("rotation_speed_deg_s must be positive")
        if curve_model not in {None, "reeds_shepp"}:
            raise ValueError("SIPP curve_model must be reeds_shepp")
        if curve_step_m <= 0.0:
            raise ValueError("curve_step_m must be positive")
        self.time_step_min = float(time_step_min)
        self.max_time_ticks = int(math.floor(max_time_min / time_step_min + 1e-9))
        self.heuristic_weight = float(heuristic_weight)
        self.rotation_speed_deg_s = float(rotation_speed_deg_s)
        self.curve_model = curve_model
        self.curve_step_m = float(curve_step_m)

    @staticmethod
    def _pose_for(node: tuple[int, int], context: _SIPPContext) -> Pose:
        return Pose(
            context.start.x + node[0] * context.resolution_m,
            context.start.y + node[1] * context.resolution_m,
        )

    @staticmethod
    def _pose_for_state(
        state: tuple[tuple[int, int], int, int],
        context: _SIPPContext,
        start_heading_deg: float | None = None,
    ) -> Pose:
        node, _, direction = state
        pose = SIPPMotionPlanner._pose_for(node, context)
        heading = (
            start_heading_deg
            if start_heading_deg is not None and node == (0, 0)
            else direction * 45.0
        )
        return Pose(pose.x, pose.y, heading)

    @staticmethod
    def _duration_ticks(a: Pose, b: Pose, context: _SIPPContext) -> int:
        travel_distance = distance((a.x, a.y), (b.x, b.y))
        if travel_distance <= 1e-12:
            return 0
        seconds = travel_distance / context.speed_mps
        return max(1, int(math.ceil(seconds / (60.0 * context.time_step_min) - 1e-9)))

    def _curve_connector(
        self,
        a: Pose,
        b: Pose,
        context: _SIPPContext,
        cache: dict[tuple[Pose, Pose], CurvePath],
    ) -> CurvePath:
        key = (a, b)
        if key not in cache:
            if context.min_radius_m is None:
                raise ValueError("curve connector requires a minimum radius")
            cache[key] = reeds_shepp_path(a, b, context.min_radius_m, self.curve_step_m)
        return cache[key]

    def _curve_duration_ticks(self, path: CurvePath, context: _SIPPContext) -> int:
        if path.length_m <= 1e-12:
            return 0
        return max(1, int(math.ceil(
            path.length_m / context.speed_mps / (60.0 * context.time_step_min) - 1e-9
        )))

    def _safe_intervals(
        self,
        node: tuple[int, int],
        context: _SIPPContext,
        cache: dict[tuple[int, int], tuple[_SafeInterval, ...]],
    ) -> tuple[_SafeInterval, ...]:
        if node in cache:
            return cache[node]
        center_pose = self._pose_for(node, context)
        center = (center_pose.x, center_pose.y)
        unsafe: list[tuple[float, float]] = []
        for reservation in context.conflict_data:
            threshold = context.clearance_m + reservation.clearance_m
            for left, right in reservation.segments:
                interval = _segment_time_within_circle(left, right, center, threshold)
                if interval is None:
                    continue
                start = max(0.0, interval[0] / context.time_step_min)
                end = min(
                    float(context.max_time_ticks),
                    interval[1] / context.time_step_min,
                )
                if end >= start:
                    unsafe.append((start, end))
        unsafe.sort()
        safe: list[_SafeInterval] = []
        cursor = 0.0
        margin = 1e-9
        for start, end in unsafe:
            if start > cursor:
                safe_end = start - margin
                if safe_end >= cursor:
                    safe.append(_SafeInterval(cursor, safe_end))
            cursor = max(cursor, min(float(context.max_time_ticks), end + margin))
            if cursor >= context.max_time_ticks:
                break
        if cursor < context.max_time_ticks:
            safe.append(_SafeInterval(cursor, float(context.max_time_ticks)))
        result = tuple(safe)
        cache[node] = result
        return result

    @staticmethod
    def _interval_containing(
        intervals: tuple[_SafeInterval, ...],
        time_tick: float,
    ) -> int | None:
        for index, interval in enumerate(intervals):
            if interval.start - 1e-9 <= time_tick <= interval.end + 1e-9:
                return index
        return None

    def _fail(self, reason: str, expanded_nodes: int) -> None:
        self.last_failure_reason = reason
        self.last_expanded_nodes = expanded_nodes

    def _path_clear_cached(
        self,
        a: Pose,
        b: Pose,
        context: _SIPPContext,
        cache: dict[tuple[Point, Point], bool],
    ) -> bool:
        endpoints = ((a.x, a.y), (b.x, b.y))
        key = tuple(sorted(endpoints))
        if key not in cache:
            cache[key] = self._path_clear(
                (a, b),
                context.clearance_m,
                context.circular_obstacles,
            )
        return cache[key]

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
        self.last_failure_reason = None
        self.last_expanded_nodes = 0
        if self.curve_model is not None and not allow_reverse:
            self._fail("invalid_request", 0)
            return None
        if not allow_reverse:
            return super().plan_motion(
                start,
                goal,
                clearance_m=clearance_m,
                circular_obstacles=circular_obstacles,
                dynamic_reservations=dynamic_reservations,
                earliest_start_time_min=earliest_start_time_min,
                speed_mps=speed_mps,
                allow_reverse=allow_reverse,
                max_turn_deg=max_turn_deg,
                initial_straight_m=initial_straight_m,
                final_straight_m=final_straight_m,
                final_heading_deg=final_heading_deg,
                wheelbase_m=wheelbase_m,
            )
        if initial_straight_m or final_straight_m or speed_mps <= 0.0:
            self._fail("invalid_request", 0)
            return None
        min_radius = None
        if self.curve_model is not None:
            try:
                min_radius = minimum_turn_radius_m(wheelbase_m, max_turn_deg)
            except ValueError:
                self._fail("invalid_request", 0)
                return None
        context = _SIPPContext(
            start=start,
            resolution_m=self.tow_grid_resolution_m,
            speed_mps=speed_mps,
            clearance_m=clearance_m,
            circular_obstacles=circular_obstacles,
            conflict_data=_reservation_conflict_data(dynamic_reservations),
            max_time_ticks=self.max_time_ticks,
            time_step_min=self.time_step_min,
            min_radius_m=min_radius,
        )
        start_node = (0, 0)
        goal_node = (
            round((goal.x - start.x) / context.resolution_m),
            round((goal.y - start.y) / context.resolution_m),
        )
        start_tick = earliest_start_time_min / context.time_step_min
        interval_cache: dict[tuple[int, int], tuple[_SafeInterval, ...]] = {}
        edge_clearance_cache: dict[tuple[Point, Point], bool] = {}
        curve_cache: dict[tuple[Pose, Pose], CurvePath] = {}
        start_intervals = self._safe_intervals(start_node, context, interval_cache)
        start_interval = self._interval_containing(start_intervals, start_tick)
        if start_interval is None:
            self._fail("no_safe_start", 0)
            return None
        best_plan: MotionPlan | None = None
        best_arrival = float("inf")
        if self.curve_model is not None:
            direct = self._curve_connector(start, goal, context, curve_cache)
            direct_heading_ok = final_heading_deg is None or abs(
                normalize_angle_deg(goal.heading_deg - final_heading_deg)
            ) <= self.final_heading_tolerance_deg
            if direct_heading_ok and self._path_clear(direct.poses, clearance_m, circular_obstacles):
                duration = self._curve_duration_ticks(direct, context)
                interval = start_intervals[start_interval]
                departure = math.ceil(start_tick - 1e-9)
                latest_departure = interval.end - duration
                while departure <= latest_departure + 1e-9:
                    arrival = departure + duration
                    candidate = TimedTrajectory(_timed_curve_for_interval(
                        direct,
                        departure * context.time_step_min,
                        arrival * context.time_step_min,
                    ))
                    if not _trajectory_conflicts_with_data(candidate, clearance_m, context.conflict_data):
                        if candidate.start_time_min > earliest_start_time_min + 1e-9:
                            candidate = TimedTrajectory((
                                TimedPose(start.x, start.y, start.heading_deg, earliest_start_time_min),
                            ) + candidate.points)
                        best_plan = MotionPlan(candidate, 0, f"sipp_grid_{self.curve_model}")
                        best_arrival = arrival
                        break
                    departure += 1
        start_state = (
            start_node,
            start_interval,
            int(round(start.heading_deg / 45.0)) % 8,
        )
        heuristic = lambda node: self._duration_ticks(
            self._pose_for(node, context),
            goal,
            context,
        )
        queue: list[tuple[float, float, int, tuple[tuple[int, int], int, int]]] = [
            (self.heuristic_weight * heuristic(start_node), start_tick, 0, start_state)
        ]
        costs = {start_state: start_tick}
        parents: dict[
            tuple[tuple[int, int], int, int],
            tuple[tuple[tuple[int, int], int, int], float],
        ] = {}
        tie_breaker = 1
        expansions = 0
        directions = (
            (1, 0, 0.0),
            (1, -1, -45.0),
            (0, -1, -90.0),
            (-1, -1, -135.0),
            (-1, 0, 180.0),
            (-1, 1, 135.0),
            (0, 1, 90.0),
            (1, 1, 45.0),
        )
        min_x = min(point[0] for point in self.deck_polygon)
        max_x = max(point[0] for point in self.deck_polygon)
        min_y = min(point[1] for point in self.deck_polygon)
        max_y = max(point[1] for point in self.deck_polygon)

        while queue and expansions < self.tow_grid_max_expansions:
            _, current_cost, _, current_state = heapq.heappop(queue)
            if current_cost > costs.get(current_state, float("inf")) + 1e-9:
                continue
            if best_plan is not None and current_cost >= best_arrival - 1e-9:
                return MotionPlan(best_plan.trajectory, expansions, best_plan.planner_name)
            expansions += 1
            node, interval_index, current_direction = current_state
            current_pose = self._pose_for_state(current_state, context, start.heading_deg)
            current_heading = (
                start.heading_deg
                if current_state == start_state
                else current_direction * 45.0
            )
            current_interval = self._safe_intervals(node, context, interval_cache)[interval_index]
            goal_curve = None
            if node == goal_node and self.curve_model is not None:
                goal_curve = self._curve_connector(current_pose, goal, context, curve_cache)
            goal_clear = (
                self._path_clear(goal_curve.poses, clearance_m, circular_obstacles)
                if goal_curve is not None
                else node == goal_node and self._path_clear_cached(
                    current_pose, goal, context, edge_clearance_cache
                )
            )
            if goal_clear:
                final_distance = distance((current_pose.x, current_pose.y), (goal.x, goal.y))
                if goal_curve is not None:
                    final_duration = self._curve_duration_ticks(goal_curve, context)
                    rotation_time_min = 0.0
                    rotation_time_ticks = 0.0
                    heading_ok = final_heading_deg is None or abs(
                        normalize_angle_deg(goal.heading_deg - final_heading_deg)
                    ) <= self.final_heading_tolerance_deg
                else:
                    final_duration = self._duration_ticks(current_pose, goal, context)
                    rotation_time_min = (
                        abs(normalize_angle_deg(goal.heading_deg - current_pose.heading_deg))
                        / self.rotation_speed_deg_s
                        / 60.0
                        if final_distance <= 1e-12
                        else 0.0
                    )
                    rotation_time_ticks = rotation_time_min / context.time_step_min
                    final_motion_heading = (
                        heading_between(current_pose, goal)
                        if final_distance > 1e-12
                        else current_pose.heading_deg
                    )
                    turn_ok = abs(
                        normalize_angle_deg(final_motion_heading - current_heading)
                    ) <= max_turn_deg + 1e-9
                    heading_ok = turn_ok and (
                        final_heading_deg is None or abs(
                            normalize_angle_deg(final_motion_heading - final_heading_deg)
                        ) <= self.final_heading_tolerance_deg
                    )
                departure = math.ceil(current_cost - 1e-9)
                latest_departure = current_interval.end - final_duration - rotation_time_ticks
                accepted_goal = None
                while departure <= latest_departure + 1e-9:
                    arrival = departure + final_duration + rotation_time_ticks
                    if goal_curve is not None:
                        candidate = TimedTrajectory(_timed_curve_for_interval(
                            goal_curve,
                            departure * context.time_step_min,
                            arrival * context.time_step_min,
                        ))
                    else:
                        candidate = TimedTrajectory((
                            TimedPose(
                                current_pose.x,
                                current_pose.y,
                                current_pose.heading_deg,
                                departure * context.time_step_min,
                            ),
                            TimedPose(
                                goal.x,
                                goal.y,
                                goal.heading_deg,
                                arrival * context.time_step_min,
                            ),
                        ))
                    if heading_ok and not _trajectory_conflicts_with_data(
                        candidate,
                        clearance_m,
                        context.conflict_data,
                    ):
                        accepted_goal = (departure, arrival, goal_curve)
                        break
                    departure += 1
                if accepted_goal is not None:
                    states = [current_state]
                    while states[-1] in parents:
                        states.append(parents[states[-1]][0])
                    states.reverse()
                    points = [TimedPose(start.x, start.y, start.heading_deg, earliest_start_time_min)]
                    for previous, current in zip(states, states[1:]):
                        transition_departure = parents[current][1]
                        previous_pose = self._pose_for_state(previous, context, start.heading_deg)
                        if transition_departure > costs[previous] + 1e-9:
                            points.append(TimedPose(
                                previous_pose.x,
                                previous_pose.y,
                                previous_pose.heading_deg,
                                transition_departure * context.time_step_min,
                            ))
                        pose = self._pose_for_state(current, context, start.heading_deg)
                        if self.curve_model is not None:
                            connector = self._curve_connector(previous_pose, pose, context, curve_cache)
                            points.extend(_timed_curve_for_interval(
                                connector,
                                transition_departure * context.time_step_min,
                                costs[current] * context.time_step_min,
                            )[1:])
                        else:
                            points.append(TimedPose(
                                pose.x,
                                pose.y,
                                pose.heading_deg,
                                costs[current] * context.time_step_min,
                            ))
                    goal_departure, goal_arrival, accepted_curve = accepted_goal
                    if goal_departure > current_cost + 1e-9:
                        points.append(TimedPose(
                            current_pose.x,
                            current_pose.y,
                            current_pose.heading_deg,
                            goal_departure * context.time_step_min,
                        ))
                    if accepted_curve is not None:
                        points.extend(_timed_curve_for_interval(
                            accepted_curve,
                            goal_departure * context.time_step_min,
                            goal_arrival * context.time_step_min,
                        )[1:])
                    elif final_distance > 1e-12 or rotation_time_min > 1e-12:
                        points.append(TimedPose(
                            goal.x,
                            goal.y,
                            goal.heading_deg,
                            goal_arrival * context.time_step_min,
                        ))
                    trajectory = TimedTrajectory(tuple(points))
                    turns_valid = self.curve_model is not None or path_turns_valid(
                        trajectory.path, max_turn_deg, start.heading_deg
                    )
                    if not _trajectory_conflicts_with_data(
                        trajectory,
                        clearance_m,
                        context.conflict_data,
                    ) and turns_valid:
                        name = "sipp_grid" if self.curve_model is None else f"sipp_grid_{self.curve_model}"
                        if goal_arrival < best_arrival - 1e-9:
                            best_plan = MotionPlan(trajectory, expansions, name)
                            best_arrival = goal_arrival
                        continue

            for dx, dy, move_heading in directions:
                if self.curve_model is None:
                    turn = abs(normalize_angle_deg(move_heading - current_heading))
                    if turn > max_turn_deg + 1e-9:
                        continue
                move_bin = int(round(move_heading / 45.0)) % 8
                neighbor = (node[0] + dx, node[1] + dy)
                grid_neighbor_pose = self._pose_for(neighbor, context)
                neighbor_pose = Pose(
                    grid_neighbor_pose.x,
                    grid_neighbor_pose.y,
                    move_heading,
                )
                if not (min_x <= neighbor_pose.x <= max_x and min_y <= neighbor_pose.y <= max_y):
                    continue
                connector = None
                if self.curve_model is not None:
                    connector = self._curve_connector(current_pose, neighbor_pose, context, curve_cache)
                    edge_clear = self._path_clear(connector.poses, clearance_m, circular_obstacles)
                    duration = self._curve_duration_ticks(connector, context)
                else:
                    edge_clear = self._path_clear_cached(
                        current_pose, neighbor_pose, context, edge_clearance_cache
                    )
                    duration = self._duration_ticks(current_pose, neighbor_pose, context)
                if not edge_clear:
                    continue
                for next_index, next_interval in enumerate(
                    self._safe_intervals(neighbor, context, interval_cache)
                ):
                    earliest_departure = max(
                        current_cost,
                        next_interval.start - duration,
                        start_tick,
                    )
                    latest_departure = min(
                        current_interval.end,
                        next_interval.end - duration,
                    )
                    departure = math.ceil(earliest_departure - 1e-9)
                    next_state = (neighbor, next_index, move_bin)
                    while departure <= latest_departure + 1e-9:
                        arrival = departure + duration
                        if connector is not None:
                            segment = TimedTrajectory(_timed_curve_for_interval(
                                connector,
                                departure * context.time_step_min,
                                arrival * context.time_step_min,
                            ))
                        else:
                            segment = TimedTrajectory((
                                TimedPose(
                                    current_pose.x,
                                    current_pose.y,
                                    current_pose.heading_deg,
                                    departure * context.time_step_min,
                                ),
                                TimedPose(
                                    neighbor_pose.x,
                                    neighbor_pose.y,
                                    neighbor_pose.heading_deg,
                                    arrival * context.time_step_min,
                                ),
                            ))
                        if not _trajectory_conflicts_with_data(
                            segment,
                            clearance_m,
                            context.conflict_data,
                        ):
                            break
                        departure += 1
                    else:
                        continue
                    if arrival >= costs.get(next_state, float("inf")) - 1e-9:
                        continue
                    costs[next_state] = arrival
                    parents[next_state] = (current_state, departure)
                    heapq.heappush(
                        queue,
                        (arrival + self.heuristic_weight * heuristic(neighbor), arrival, tie_breaker, next_state),
                    )
                    tie_breaker += 1
        if best_plan is not None and not queue:
            return MotionPlan(best_plan.trajectory, expansions, best_plan.planner_name)
        self._fail(
            "no_path" if not queue else "search_budget_exhausted",
            expansions,
        )
        return None

    def plan_prioritized(
        self,
        requests: Sequence[MotionRequest],
        *,
        circular_obstacles: tuple[CircularObstacle, ...] = (),
        dynamic_reservations: tuple[MovementReservation, ...] = (),
    ) -> PrioritizedMotionPlan | None:
        plans: dict[str, MotionPlan] = {}
        completed_reservations = list(dynamic_reservations)
        expanded_nodes = 0
        horizon_end = self.max_time_ticks * self.time_step_min
        for index, request in enumerate(requests):
            if request.aircraft_id in plans:
                raise ValueError(f"duplicate aircraft_id: {request.aircraft_id}")
            reservations = list(completed_reservations)
            for future in requests[index + 1:]:
                reservations.append(_stationary_reservation(
                    future.aircraft_id,
                    future.start,
                    0.0,
                    future.earliest_start_time_min,
                    future.clearance_m,
                    "stationary",
                ))
            plan = self.plan_motion(
                request.start,
                request.goal,
                clearance_m=request.clearance_m,
                circular_obstacles=circular_obstacles,
                dynamic_reservations=tuple(reservations),
                earliest_start_time_min=request.earliest_start_time_min,
                speed_mps=request.speed_mps,
                allow_reverse=request.allow_reverse,
                max_turn_deg=request.max_turn_deg,
                final_heading_deg=request.final_heading_deg,
                wheelbase_m=request.wheelbase_m,
            )
            if plan is None:
                return None
            goal_reservation = _stationary_reservation(
                request.aircraft_id,
                request.goal,
                plan.trajectory.end_time_min,
                horizon_end,
                request.clearance_m,
                "stationary",
            )
            if _trajectory_conflicts_with_data(
                TimedTrajectory(goal_reservation.trajectory),
                request.clearance_m,
                _reservation_conflict_data(tuple(reservations)),
            ):
                return None
            plans[request.aircraft_id] = plan
            expanded_nodes += plan.expanded_nodes
            completed_reservations.append(_stationary_reservation(
                request.aircraft_id,
                request.start,
                0.0,
                request.earliest_start_time_min,
                request.clearance_m,
                "stationary",
            ))
            completed_reservations.append(MovementReservation(
                request.aircraft_id,
                plan.trajectory.start_time_min,
                plan.trajectory.end_time_min,
                plan.path,
                request.clearance_m,
                request.purpose,
                trajectory=plan.trajectory.points,
            ))
            completed_reservations.append(goal_reservation)
        return PrioritizedMotionPlan(
            plans=plans,
            reservations=tuple(completed_reservations),
            expanded_nodes=expanded_nodes,
        )


class CompositeMotionPlanner:
    """Route reverse-capable towing and forward-only motion to separate planners."""

    def __init__(
        self,
        towing_planner: SIPPMotionPlanner,
        forward_planner: DeterministicMotionPlanner,
    ):
        self.towing_planner = towing_planner
        self.forward_planner = forward_planner
        self.last_failure_reason: str | None = None
        self.last_expanded_nodes = 0

    def plan_motion(self, *args: object, **kwargs: object) -> MotionPlan | None:
        allow_reverse = bool(kwargs.get("allow_reverse", False))
        planner = self.towing_planner if allow_reverse else self.forward_planner
        plan = planner.plan_motion(*args, **kwargs)
        self.last_failure_reason = getattr(planner, "last_failure_reason", None)
        self.last_expanded_nodes = getattr(planner, "last_expanded_nodes", 0)
        return plan
