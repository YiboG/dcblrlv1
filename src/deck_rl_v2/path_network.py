"""Keypoint routing network with Reeds-Shepp connectors.

Every keypoint, finite slot and runway entry is a graph node with an explicit
heading.  Edges are analytic Reeds-Shepp curves sampled at 1 m; an edge is kept
only when the aircraft's folded silhouette stays inside the deck, clear of the
island, for every sample.  Parked aircraft are supplied as dynamic obstacles at
query time, so the same network serves layout validation and mission replay.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import shapely
from shapely.geometry import Polygon
from shapely.prepared import prep

from deck_rl.curves import (
    CurvePath,
    dubins_path,
    reeds_shepp_path,
    validate_curvature,
)
from deck_rl.domain import Pose

from .geometry import aircraft_polygon, deck_polygon, island_polygon, tow_polygon, _rectangle, _rotated_outline
from .scenario import AircraftTypeV2, ScenarioV2


@dataclass(frozen=True)
class NetworkEdge:
    start: str
    goal: str
    poses: tuple[Pose, ...]
    length_m: float


@dataclass(frozen=True)
class PathResult:
    node_ids: tuple[str, ...]
    poses: tuple[Pose, ...]
    length_m: float
    duration_min: float
    direct: bool = False


class _PreparedObstacleCache(list):
    """Per-query prepared geometries with matching cached AABBs."""

    def __init__(self):
        super().__init__()
        self.bounds = []

    def extend(self, obstacles):
        prepared = list(obstacles)
        super().extend(prepared)
        self.bounds.extend(item.context.bounds for item in prepared)


class PathNetwork:
    """Static keypoint graph for one aircraft type."""

    def __init__(
        self,
        scenario: ScenarioV2,
        aircraft_type: AircraftTypeV2,
        *,
        max_edge_m: float = 90.0,
        sample_step_m: float = 1.0,
        curve_model: str = "reeds_shepp",
        tow_radius_m: float = 0.0,
        tow_shape: str = "circle",
        wings: str = "folded",
        adaptive_sampling: bool = False,
        build_edges: bool = True,
    ) -> None:
        if curve_model not in {"dubins", "reeds_shepp"}:
            raise ValueError("curve_model must be 'dubins' or 'reeds_shepp'")
        if wings not in {"folded", "unfolded"}:
            raise ValueError("wings must be 'folded' or 'unfolded'")
        if tow_radius_m < 0.0:
            raise ValueError("tow_radius_m cannot be negative")
        if tow_shape not in {"circle", "square"}:
            raise ValueError("tow_shape must be 'circle' or 'square'")
        self.scenario = scenario
        self.aircraft_type = aircraft_type
        self.curve_model = curve_model
        self.allow_reverse = curve_model == "reeds_shepp"
        self.tow_radius_m = tow_radius_m
        self.tow_shape = tow_shape
        self.wings = wings
        self.adaptive_sampling = adaptive_sampling
        self.speed_mps = aircraft_type.speed_mps
        self.margin_m = 0.5 * scenario.clearance_m
        self.nodes: dict[str, Pose] = {}
        for slot in scenario.slots:
            self.nodes[f"slot:{slot.id}"] = slot.pose
        for keypoint in scenario.keypoints:
            self.nodes[keypoint.id] = keypoint.pose
        for runway in scenario.runways:
            self.nodes[f"runway:{runway.id}"] = runway.entry_pose
        self._max_edge_m = max_edge_m
        self._sample_step_m = sample_step_m

        deck = deck_polygon(scenario).buffer(-self.margin_m)
        island = island_polygon(scenario).buffer(scenario.clearance_m)
        # A real obstacle may split the free deck into disconnected pieces.
        # Shapely already returns the appropriate Polygon/MultiPolygon; wrapping
        # a MultiPolygon as a one-item sequence raises instead of reporting a
        # genuinely blocked route.
        self._allowed = prep(deck.difference(island))
        self._cached_static_connector = lru_cache(maxsize=2048)(self._static_connector)
        self._open_areas = {}

        self.edges: dict[str, list[NetworkEdge]] = {node_id: [] for node_id in self.nodes}
        # Sampling planners use the same nodes and connectors, but not graph edges.
        if build_edges:
            self._build_edges()

    def _open_area(self):
        """``(core, reach)`` for the current wings; ``core`` is None with an attached tractor.

        Whatever the heading, the footprint lies within ``reach`` of its pose.
        A pose inside ``core``, the allowed region eroded by that reach, is
        therefore on deck.
        """
        cached = self._open_areas.get(self.wings)
        if cached is None:
            outline = aircraft_polygon(self.aircraft_type, Pose(0., 0., 0.), form=self.wings)
            reach = max(math.hypot(x, y) for x, y in outline.exterior.coords)
            core = None
            if self.tow_radius_m <= 0.:
                scene = self.scenario
                allowed = (deck_polygon(scene).buffer(-self.margin_m)
                           .difference(island_polygon(scene).buffer(scene.clearance_m)))
                core = allowed.buffer(-reach-0.05)
                shapely.prepare(core)
            cached = core, reach
            self._open_areas[self.wings] = cached
        return cached

    @staticmethod
    def _open_pose(core, reach, x, y, obstacle_aabbs):
        """Whether the footprint at ``(x, y)`` is on deck and clear of every obstacle, any heading."""
        if not shapely.contains_xy(core, x, y):
            return False
        left, right, low, high = x-reach, x+reach, y-reach, y+reach
        return not any(left < b[2] and right > b[0] and low < b[3] and high > b[1] for b in obstacle_aabbs)

    def _footprint_bounds(self, pose: Pose):
        """The footprint's bounds at ``pose``, without building the polygon."""
        definition = self.aircraft_type
        points_source = definition.outline_points(self.wings)
        if points_source:
            points = _rotated_outline(points_source, pose)
        elif self.wings == "unfolded":
            points = _rectangle(pose, definition.length_m, definition.unfolded_span_m or definition.width_m)
        else:
            points = _rectangle(pose, definition.length_m, definition.width_m)
        xs, ys = zip(*points)
        return min(xs), min(ys), max(xs), max(ys)

    def _pose_clear(self, pose: Pose) -> bool:
        if not self._allowed.covers(
            aircraft_polygon(self.aircraft_type, pose, form=self.wings)
        ):
            return False
        if self.tow_radius_m > 0.0:
            tractor = tow_polygon(
                self.aircraft_type,
                pose,
                self.tow_radius_m,
                self.tow_shape,
            )
            if not self._allowed.covers(tractor):
                return False
        return True

    def _curve(self, start: Pose, goal: Pose, truncate_m: float | None = None) -> CurvePath:
        if self.curve_model == "dubins":
            return dubins_path(
                start,
                goal,
                self.aircraft_type.min_turn_radius_m,
                step_m=self._sample_step_m,
                adaptive_sampling=self.adaptive_sampling,
                truncate_m=truncate_m,
            )
        return reeds_shepp_path(
            start,
            goal,
            self.aircraft_type.min_turn_radius_m,
            step_m=self._sample_step_m,
            adaptive_sampling=self.adaptive_sampling,
            truncate_m=truncate_m,
        )

    def _curve_clear(self, poses: Iterable[Pose]) -> bool:
        for pose in poses:
            if not self._pose_clear(pose):
                return False
        return True

    def _build_edges(self) -> None:
        node_items = list(self.nodes.items())
        for left_index, (left_id, left_pose) in enumerate(node_items):
            for right_id, right_pose in node_items[left_index + 1 :]:
                span = math.hypot(right_pose.x - left_pose.x, right_pose.y - left_pose.y)
                if span > self._max_edge_m:
                    continue
                for start_id, start_pose, goal_id, goal_pose in (
                    (left_id, left_pose, right_id, right_pose),
                    (right_id, right_pose, left_id, left_pose),
                ):
                    curve = self._curve(start_pose, goal_pose)
                    if not validate_curvature(
                        curve,
                        self.aircraft_type.min_turn_radius_m,
                        allow_reverse=self.allow_reverse,
                    ):
                        continue
                    if not self._curve_clear(curve.poses):
                        continue
                    if curve.length_m > self._max_edge_m * 1.6:
                        continue
                    self.edges[start_id].append(
                        NetworkEdge(
                            start=start_id,
                            goal=goal_id,
                            poses=curve.poses,
                            length_m=curve.length_m,
                        )
                    )

    def edge_time(self, edge: NetworkEdge) -> float:
        return edge.length_m / self.speed_mps / 60.0

    def _edge_clear(self, edge: NetworkEdge, obstacles: tuple[Polygon, ...]) -> bool:
        if not obstacles:
            return True
        prepared = [prep(item) for item in obstacles]
        for pose in edge.poses:
            footprint = aircraft_polygon(
                self.aircraft_type, pose, form=self.wings
            )
            if any(item.intersects(footprint) for item in prepared):
                return False
            if self.tow_radius_m > 0.0:
                tractor = tow_polygon(
                    self.aircraft_type,
                    pose,
                    self.tow_radius_m,
                    self.tow_shape,
                )
                if any(item.intersects(tractor) for item in prepared):
                    return False
        return True

    def _poses_clear(self, poses: Iterable[Pose], obstacles: tuple[Polygon, ...]) -> bool:
        if not obstacles:
            return True
        prepared = [prep(item) for item in obstacles]
        for pose in poses:
            footprint = aircraft_polygon(
                self.aircraft_type, pose, form=self.wings
            )
            if any(item.intersects(footprint) for item in prepared):
                return False
            if self.tow_radius_m > 0.0:
                tractor = tow_polygon(
                    self.aircraft_type,
                    pose,
                    self.tow_radius_m,
                    self.tow_shape,
                )
                if any(item.intersects(tractor) for item in prepared):
                    return False
        return True

    def _curve_samples_clear(self, poses: Iterable[Pose], obstacles: tuple[Polygon, ...], *,
                             _footprints=None, _prepared_obstacles=None) -> bool:
        if not obstacles and _footprints is None:
            return self._curve_clear(poses)
        if _prepared_obstacles is None:
            prepared = [prep(item) for item in obstacles]
        else:
            if not _prepared_obstacles:
                _prepared_obstacles.extend(prep(item) for item in obstacles)
            prepared = _prepared_obstacles
        obstacle_aabbs = getattr(_prepared_obstacles, "bounds", None)
        if obstacle_aabbs is None or len(obstacle_aabbs) != len(prepared):
            obstacle_aabbs = [item.context.bounds for item in prepared]
        obstacle_pairs = tuple(zip(prepared, obstacle_aabbs))
        core, reach = self._open_area()
        # Reject at the first blocked pose; only successful curves reuse all bodies.
        for pose in poses:
            if core is not None and self._open_pose(core, reach, pose.x, pose.y, obstacle_aabbs):
                # On deck and clear of every obstacle whatever the heading.
                if _footprints is not None:
                    _footprints.append(None)
                continue
            footprint = aircraft_polygon(self.aircraft_type, pose, form=self.wings)
            outlines = [footprint]
            if self.tow_radius_m > 0.0:
                outlines.append(tow_polygon(self.aircraft_type, pose, self.tow_radius_m, self.tow_shape))
            for outline in outlines:
                if not self._allowed.covers(outline):
                    return False
                if obstacle_pairs:
                    outline_aabb = outline.bounds
                    for item, obstacle_aabb in obstacle_pairs:
                        if (
                            outline_aabb[2] < obstacle_aabb[0]
                            or outline_aabb[0] > obstacle_aabb[2]
                            or outline_aabb[3] < obstacle_aabb[1]
                            or outline_aabb[1] > obstacle_aabb[3]
                        ):
                            continue
                        if item.intersects(outline):
                            return False
            if _footprints is not None:
                _footprints.append(footprint)
        return True

    def _curve_ok(self, curve: CurvePath, obstacles: tuple[Polygon, ...], *, collision_stats=None,
                  _footprints=None, _prepared_obstacles=None) -> bool:
        if curve.length_m > 1e-12 and not validate_curvature(
            curve,
            self.aircraft_type.min_turn_radius_m,
            allow_reverse=self.allow_reverse,
        ):
            return False
        if collision_stats is None:
            return self._curve_samples_clear(curve.poses, obstacles,
                _footprints=_footprints, _prepared_obstacles=_prepared_obstacles)
        began = time.perf_counter()
        try:
            return self._curve_samples_clear(curve.poses, obstacles,
                _footprints=_footprints, _prepared_obstacles=_prepared_obstacles)
        finally:
            elapsed = round((time.perf_counter()-began)*1e6)
            collision_stats['collision_sample_checks'] += 1
            collision_stats['collision_sample_microseconds'] += elapsed
            collision_stats['collision_checks'] += 1
            collision_stats['collision_microseconds'] += elapsed

    def _zero_curve(self, pose: Pose) -> CurvePath:
        return CurvePath(
            poses=(pose,),
            segments=(),
            length_m=0.0,
            word="",
            sample_distances_m=(0.0,),
            min_radius_m=self.aircraft_type.min_turn_radius_m,
        )

    def _connector(self, start: Pose, goal: Pose, truncate_m: float | None = None) -> CurvePath:
        if _same_pose(start, goal):
            return self._zero_curve(start)
        return self._curve(start, goal, truncate_m)

    def _static_connector(self, start: Pose, goal: Pose) -> CurvePath | None:
        curve = self._connector(start, goal)
        return curve if self._curve_ok(curve, ()) else None

    def _usable_connector(self, start: Pose, goal: Pose, obstacles: tuple[Polygon, ...]) -> CurvePath | None:
        curve = self._cached_static_connector(start, goal)
        return curve if curve is not None and self._poses_clear(curve.poses, obstacles) else None

    def shortest_path(
        self,
        start_id: str,
        goal_id: str,
        *,
        obstacles: tuple[Polygon, ...] = (),
    ) -> PathResult | None:
        """A* on the keypoint graph; Euclidean distance is the heuristic."""

        if start_id not in self.nodes or goal_id not in self.nodes:
            return None
        # Endpoint occupancy is a geometric condition, even for a zero-length
        # request (e.g. two phase roles referring to the same physical site).
        # Never treat matching IDs as proof that an occupied target is usable.
        endpoints = (self.nodes[start_id], self.nodes[goal_id])
        if not all(self._pose_clear(pose) for pose in endpoints):
            return None
        if not self._poses_clear(endpoints, obstacles):
            return None
        if start_id == goal_id:
            pose = self.nodes[start_id]
            return PathResult((start_id,), (pose,), 0.0, 0.0, direct=True)

        goal_pose = self.nodes[goal_id]

        def heuristic(node_id: str) -> float:
            pose = self.nodes[node_id]
            return math.hypot(pose.x - goal_pose.x, pose.y - goal_pose.y)

        distances: dict[str, float] = {start_id: 0.0}
        previous: dict[str, tuple[str, NetworkEdge]] = {}
        queue: list[tuple[float, float, str]] = [
            (heuristic(start_id), 0.0, start_id)
        ]
        visited: set[str] = set()
        while queue:
            _, cost, node_id = heapq.heappop(queue)
            if node_id in visited:
                continue
            if cost > distances.get(node_id, math.inf) + 1e-9:
                continue
            visited.add(node_id)
            if node_id == goal_id:
                break
            for edge in self.edges.get(node_id, ()):
                if edge.goal in visited:
                    continue
                if not self._edge_clear(edge, obstacles):
                    continue
                candidate = cost + edge.length_m
                if candidate + 1e-9 < distances.get(edge.goal, math.inf):
                    distances[edge.goal] = candidate
                    previous[edge.goal] = (node_id, edge)
                    heapq.heappush(
                        queue,
                        (candidate + heuristic(edge.goal), candidate, edge.goal),
                    )

        if goal_id not in distances:
            return None
        node_ids: list[str] = [goal_id]
        poses: list[Pose] = []
        cursor = goal_id
        while cursor != start_id:
            parent, edge = previous[cursor]
            node_ids.append(parent)
            poses = list(edge.poses) + poses
            cursor = parent
        node_ids.reverse()
        # Remove duplicated joint poses from consecutive edges.
        deduped: list[Pose] = []
        for pose in poses:
            if deduped and _same_pose(deduped[-1], pose):
                continue
            deduped.append(pose)
        length = distances[goal_id]
        return PathResult(
            tuple(node_ids),
            tuple(deduped),
            length,
            length / self.speed_mps / 60.0,
            direct=len(node_ids) == 2,
        )

    def plan_between(
        self,
        start_pose: Pose,
        goal_pose: Pose,
        *,
        obstacles: tuple[Polygon, ...] = (),
    ) -> PathResult | None:
        """Plan from an arbitrary pose to an arbitrary pose.

        A direct Reeds–Shepp curve is tried first.  If it is blocked, the start
        and goal are connected to every graph node that has a clear connector
        and A* runs over that virtual graph.
        """

        endpoints = (start_pose, goal_pose)
        if not all(self._pose_clear(pose) for pose in endpoints):
            return None
        if not self._poses_clear(endpoints, obstacles):
            return None
        if _same_pose(start_pose, goal_pose):
            return PathResult(("pose:start",), (start_pose,), 0.0, 0.0, direct=True)

        direct = self._usable_connector(start_pose, goal_pose, obstacles)
        if direct is not None:
            return PathResult(
                ("pose:start", "pose:goal"),
                direct.poses,
                direct.length_m,
                direct.length_m / self.speed_mps / 60.0,
                direct=True,
            )

        start_curves: dict[str, CurvePath] = {}
        goal_curves: dict[str, CurvePath] = {}
        for node_id, node_pose in self.nodes.items():
            start_curve = self._usable_connector(start_pose, node_pose, obstacles)
            if start_curve is not None:
                start_curves[node_id] = start_curve
            goal_curve = self._usable_connector(node_pose, goal_pose, obstacles)
            if goal_curve is not None:
                goal_curves[node_id] = goal_curve
        if not start_curves or not goal_curves:
            return None

        def heuristic(node_id: str) -> float:
            pose = self.nodes[node_id]
            return math.hypot(pose.x - goal_pose.x, pose.y - goal_pose.y)

        distances: dict[str, float] = {}
        previous: dict[str, tuple[str, NetworkEdge | None]] = {}
        queue: list[tuple[float, float, str]] = []
        for node_id, curve in start_curves.items():
            distances[node_id] = curve.length_m
            previous[node_id] = ("__start__", None)
            heapq.heappush(
                queue,
                (curve.length_m + heuristic(node_id), curve.length_m, node_id),
            )

        best_node: str | None = None
        best_length = math.inf
        visited: set[str] = set()
        while queue:
            estimate, cost, node_id = heapq.heappop(queue)
            if estimate >= best_length - 1e-9:
                break
            if node_id in visited:
                continue
            if cost > distances.get(node_id, math.inf) + 1e-9:
                continue
            visited.add(node_id)
            if node_id in goal_curves:
                candidate = cost + goal_curves[node_id].length_m
                if candidate < best_length:
                    best_length = candidate
                    best_node = node_id
            for edge in self.edges.get(node_id, ()):
                if edge.goal in visited:
                    continue
                if not self._edge_clear(edge, obstacles):
                    continue
                candidate = cost + edge.length_m
                if candidate + 1e-9 < distances.get(edge.goal, math.inf):
                    distances[edge.goal] = candidate
                    previous[edge.goal] = (node_id, edge)
                    heapq.heappush(
                        queue,
                        (candidate + heuristic(edge.goal), candidate, edge.goal),
                    )

        if best_node is None:
            return None

        path_nodes: list[str] = []
        path_edges: list[NetworkEdge] = []
        cursor = best_node
        while cursor != "__start__":
            path_nodes.append(cursor)
            parent, edge = previous[cursor]
            if edge is not None:
                path_edges.append(edge)
            cursor = parent
        path_nodes.reverse()
        path_edges.reverse()

        curves: list[CurvePath] = [start_curves[path_nodes[0]]]
        curves.extend(
            CurvePath(
                poses=edge.poses,
                segments=(),
                length_m=edge.length_m,
                word="",
                sample_distances_m=(),
                min_radius_m=self.aircraft_type.min_turn_radius_m,
            )
            for edge in path_edges
        )
        curves.append(goal_curves[best_node])

        poses: list[Pose] = []
        for curve in curves:
            for pose in curve.poses:
                if poses and _same_pose(poses[-1], pose):
                    continue
                poses.append(pose)
        return PathResult(
            tuple(["pose:start"] + path_nodes + ["pose:goal"]),
            tuple(poses),
            best_length,
            best_length / self.speed_mps / 60.0,
            direct=False,
        )

    def plan_recovery(
        self,
        entry_pose: Pose,
        slot_pose: Pose,
        *,
        initial_straight_m: float = 0.0,
        obstacles: tuple[Polygon, ...] = (),
        start_id: str = "recovery_entry",
        goal_id: str = "slot",
    ) -> PathResult | None:
        """Recovery taxi with a configurable initial straight segment.

        The aircraft leaves the hook point along its current heading for
        ``initial_straight_m`` before any turn is allowed.  The remaining route
        is planned with the network's curve model (Dubins for requirement-mode
        taxiing, so no reverse segment can appear).
        """

        if initial_straight_m < 0.0:
            raise ValueError("initial_straight_m cannot be negative")
        straight = _straight_poses(entry_pose, initial_straight_m, entry_pose.heading_deg)
        if not all(self._pose_clear(pose) for pose in straight):
            return None
        if not self._poses_clear(straight, obstacles):
            return None
        if initial_straight_m <= 0.0:
            path = self.plan_between(entry_pose, slot_pose, obstacles=obstacles)
            if path is None:
                return None
            return PathResult((start_id,) + tuple(node for node in path.node_ids
                if node not in {'pose:start', 'pose:goal'}) + (goal_id,),
                path.poses, path.length_m, path.duration_min, direct=path.direct)
        release = straight[-1]
        path = self.plan_between(release, slot_pose, obstacles=obstacles)
        if path is None:
            return None
        poses = _dedupe_poses(straight + path.poses)
        length = initial_straight_m + path.length_m
        node_ids = (
            (start_id,)
            + tuple(
                node
                for node in path.node_ids
                if node not in {"pose:start", "pose:goal"}
            )
            + (goal_id,)
        )
        return PathResult(
            node_ids,
            poses,
            length,
            length / self.speed_mps / 60.0,
            direct=False,
        )

    def plan_launch(
        self,
        slot_pose: Pose,
        runway_pose: Pose,
        runway_heading_deg: float,
        *,
        final_straight_m: float = 0.0,
        obstacles: tuple[Polygon, ...] = (),
        start_id: str = "slot",
        goal_id: str = "runway",
    ) -> PathResult | None:
        """Launch taxi with a configurable straight approach to the runway.

        The last ``final_straight_m`` before the runway entry are driven at the
        runway heading, so the aircraft is already aligned with the takeoff
        direction when it reaches the entry.
        """

        if final_straight_m < 0.0:
            raise ValueError("final_straight_m cannot be negative")
        aligned_entry = Pose(runway_pose.x, runway_pose.y, runway_heading_deg)
        if _same_pose(slot_pose, aligned_entry):
            # Already at the aligned launch entry: there is no approach left
            # to drive. Sending a forward-only aircraft to a point behind it
            # would fabricate a full loop merely to re-enter this same pose.
            if not self._pose_clear(aligned_entry) or not self._poses_clear((aligned_entry,), obstacles):
                return None
            return PathResult((start_id, goal_id), (aligned_entry,), 0.0, 0.0, direct=True)
        theta = math.radians(runway_heading_deg)
        pre_entry = Pose(
            runway_pose.x - final_straight_m * math.cos(theta),
            runway_pose.y - final_straight_m * math.sin(theta),
            runway_heading_deg,
        )
        straight = _straight_poses(pre_entry, final_straight_m, runway_heading_deg)
        if straight:
            # Force the exact runway pose at the end (no cumulative rounding).
            straight = straight[:-1] + (
                Pose(runway_pose.x, runway_pose.y, runway_heading_deg),
            )
        if not all(self._pose_clear(pose) for pose in straight):
            return None
        if not self._poses_clear(straight, obstacles):
            return None
        path = self.plan_between(slot_pose, pre_entry, obstacles=obstacles)
        if path is None:
            return None
        poses = _dedupe_poses(path.poses + straight)
        length = path.length_m + final_straight_m
        node_ids = (
            (start_id,)
            + tuple(
                node
                for node in path.node_ids
                if node not in {"pose:start", "pose:goal"}
            )
            + (goal_id,)
        )
        return PathResult(
            node_ids,
            poses,
            length,
            length / self.speed_mps / 60.0,
            direct=False,
        )

    def reachable(self, start_id: str, goal_id: str, obstacles: tuple[Polygon, ...] = ()) -> bool:
        return self.shortest_path(start_id, goal_id, obstacles=obstacles) is not None


def build_takeoff_track(runway, step_m: float = 1.0) -> tuple[tuple[Pose, ...], float]:
    """Straight takeoff roll plus climb-out along the runway heading.

    Returns the sampled poses and the fraction of the track spent on the
    ground roll.  The first pose is the runway entry pose; the last pose is
    ``takeoff_roll_m + climb_out_m`` downstream.
    """

    roll = max(0.0, float(runway.takeoff_roll_m))
    climb = max(0.0, float(runway.climb_out_m))
    total = roll + climb
    if total <= 1e-9:
        return (runway.entry_pose,), 0.0
    step = max(0.1, float(step_m))
    count = max(1, int(math.ceil(total / step)))
    theta = math.radians(runway.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    poses = []
    for index in range(count + 1):
        distance = min(total, index * step)
        poses.append(
            Pose(
                runway.entry_pose.x + distance * cos_t,
                runway.entry_pose.y + distance * sin_t,
                runway.heading_deg,
            )
        )
    return tuple(poses), roll / total


def _same_pose(left: Pose, right: Pose) -> bool:
    return (
        abs(left.x - right.x) < 1e-9
        and abs(left.y - right.y) < 1e-9
        and abs((left.heading_deg - right.heading_deg + 180.0) % 360.0 - 180.0) < 1e-9
    )


def _straight_poses(
    start: Pose,
    length_m: float,
    heading_deg: float,
) -> tuple[Pose, ...]:
    if length_m <= 0.0:
        return (start,)
    steps = max(1, int(math.ceil(length_m)))
    theta = math.radians(heading_deg)
    poses = []
    for index in range(steps + 1):
        distance = length_m * index / steps
        poses.append(
            Pose(
                start.x + distance * math.cos(theta),
                start.y + distance * math.sin(theta),
                heading_deg,
            )
        )
    return tuple(poses)


def _dedupe_poses(poses: Iterable[Pose]) -> tuple[Pose, ...]:
    result: list[Pose] = []
    for pose in poses:
        if result and _same_pose(result[-1], pose):
            continue
        result.append(pose)
    return tuple(result)


_NETWORK_CACHE: dict[tuple[object, ...], PathNetwork] = {}


def _network_key(
    scenario: ScenarioV2,
    type_name: str,
    max_edge_m: float,
    curve_model: str,
    tow_radius_m: float,
    tow_shape: str,
    wings: str,
) -> tuple[object, ...]:
    """Fingerprint everything that affects edge geometry.

    The key must not be name-only: seeded layout generation can produce several
    catalogues with the same name and counts.
    """

    aircraft_type = scenario.aircraft_types[type_name]
    return (
        scenario.name,
        type_name,
        max_edge_m,
        curve_model,
        tow_radius_m,
        tow_shape,
        wings,
        scenario.deck_polygon,
        scenario.island_polygon,
        scenario.clearance_m,
        tuple(
            (
                slot.id,
                slot.pose.x,
                slot.pose.y,
                slot.pose.heading_deg,
                slot.envelope_length_m,
                slot.envelope_width_m,
            )
            for slot in scenario.slots
        ),
        tuple(
            (keypoint.id, keypoint.pose.x, keypoint.pose.y, keypoint.pose.heading_deg)
            for keypoint in scenario.keypoints
        ),
        tuple(
            (runway.id, runway.entry_pose.x, runway.entry_pose.y, runway.entry_pose.heading_deg)
            for runway in scenario.runways
        ),
        aircraft_type.outline_points_m,
        aircraft_type.unfolded_outline_points_m,
        aircraft_type.length_m,
        aircraft_type.width_m,
        aircraft_type.min_turn_radius_m,
        aircraft_type.speed_mps,
    )


def build_network_cached(
    scenario: ScenarioV2,
    type_name: str,
    max_edge_m: float = 90.0,
    *,
    curve_model: str = "reeds_shepp",
    tow_radius_m: float = 0.0,
    tow_shape: str = "circle",
    wings: str = "folded",
) -> PathNetwork:
    key = _network_key(
        scenario,
        type_name,
        max_edge_m,
        curve_model,
        tow_radius_m,
        tow_shape,
        wings,
    )
    network = _NETWORK_CACHE.get(key)
    if network is None:
        network = PathNetwork(
            scenario,
            scenario.aircraft_types[type_name],
            max_edge_m=max_edge_m,
            curve_model=curve_model,
            tow_radius_m=tow_radius_m,
            tow_shape=tow_shape,
            wings=wings,
        )
        _NETWORK_CACHE[key] = network
    return network


def build_taxi_network(
    scenario: ScenarioV2,
    type_name: str,
    max_edge_m: float = 90.0,
    *,
    wings: str | None = None,
) -> PathNetwork:
    """Forward-only Dubins network for recovery and launch taxiing."""

    return build_network_cached(
        scenario,
        type_name,
        max_edge_m,
        curve_model="dubins",
        tow_radius_m=0.0,
        wings=scenario.collision_wings if wings is None else wings,
    )


def build_tow_network(
    scenario: ScenarioV2,
    type_name: str,
    max_edge_m: float = 90.0,
) -> PathNetwork:
    """Reeds–Shepp network with the tractor collision volume for relocation."""

    return build_network_cached(
        scenario,
        type_name,
        max_edge_m,
        curve_model="reeds_shepp",
        tow_radius_m=scenario.tow_collision_radius_m,
        tow_shape=scenario.tow_collision_shape,
        wings="folded",
    )


def slot_node(slot_id: str) -> str:
    return f"slot:{slot_id}"


def runway_node(runway_id: str) -> str:
    return f"runway:{runway_id}"
