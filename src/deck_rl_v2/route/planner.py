"""Deterministic pose-space routing independent of any deck catalogue.

This is a bounded Hybrid A* search, not a continuous-space impossibility
prover.  Each spatial/heading cell retains a representative continuous pose;
failure to find a path must not be reported as physical unreachability.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Protocol

from .motion import MotionPath, RoutePose, Segment, advance, curve_candidates


class RouteChecker(Protocol):
    bounds: tuple[float, float, float, float]

    def pose_valid(self, pose: RoutePose) -> bool: ...

    def path_valid(self, path: MotionPath) -> bool: ...


@dataclass(frozen=True)
class SearchOptions:
    resolution_m: float = 1.0
    heading_resolution_rad: float = math.pi / 18.0
    primitive_length_m: float = 2.0
    max_expansions: int = 20_000
    time_limit_seconds: float | None = 15.0
    analytic_interval: int = 8
    reverse_penalty: float = 1.05
    switch_penalty_m: float = 1.0

    def __post_init__(self) -> None:
        for name in ("resolution_m", "heading_resolution_rad", "primitive_length_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.heading_resolution_rad > math.pi:
            raise ValueError("heading_resolution_rad must not exceed pi")
        for name in ("max_expansions", "analytic_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.time_limit_seconds is not None and (
            not math.isfinite(self.time_limit_seconds) or self.time_limit_seconds <= 0.0
        ):
            raise ValueError("time_limit_seconds must be positive and finite, or None")
        if not math.isfinite(self.reverse_penalty) or self.reverse_penalty < 1.0:
            raise ValueError("reverse_penalty must be finite and at least one")
        if not math.isfinite(self.switch_penalty_m) or self.switch_penalty_m < 0.0:
            raise ValueError("switch_penalty_m must be finite and non-negative")


@dataclass(frozen=True)
class SearchResult:
    path: MotionPath | None
    status: str
    reason: str
    expanded: int = 0


@dataclass(frozen=True)
class _Node:
    pose: RoutePose
    parent: int | None
    segment: Segment | None
    cost: float
    direction: int


def _angle_distance(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _matches_goal(pose: RoutePose, goal: RoutePose) -> bool:
    return math.hypot(pose.x - goal.x, pose.y - goal.y) <= 1e-6 and (
        _angle_distance(pose.theta, goal.theta) <= 1e-7
    )


def _reconstruct(
    nodes: list[_Node], index: int, start: RoutePose, connector: MotionPath
) -> MotionPath:
    segments: list[Segment] = []
    while nodes[index].parent is not None:
        node = nodes[index]
        assert node.segment is not None and node.parent is not None
        segments.append(node.segment)
        index = node.parent
    segments.reverse()
    return MotionPath(start, tuple(segments) + connector.segments)


def search_path(
    start: RoutePose,
    goal: RoutePose,
    min_radius: float,
    allow_reverse: bool,
    checker: RouteChecker,
    options: SearchOptions | None = None,
) -> SearchResult:
    """Find an exact-endpoint path using only the supplied collision scene.

    ``checker`` may expose a writable ``deadline`` attribute (absolute monotonic
    seconds).  In that case the same budget is propagated to expensive sweep
    validation.  A checker may also raise ``TimeoutError`` itself.  The original
    deadline is restored before this function returns.
    """
    options = options or SearchOptions()
    if not math.isfinite(min_radius) or min_radius <= 0.0:
        return SearchResult(None, "INVALID_INPUT", "min_radius must be positive and finite")
    if not all(math.isfinite(value) for pose in (start, goal) for value in (pose.x, pose.y, pose.theta)):
        return SearchResult(None, "INVALID_INPUT", "start and goal must be finite")
    bounds = checker.bounds
    if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds) or (
        bounds[2] <= bounds[0] or bounds[3] <= bounds[1]
    ):
        return SearchResult(None, "INVALID_INPUT", "scene bounds must enclose a finite area")

    began = time.monotonic()
    deadline = None if options.time_limit_seconds is None else began + options.time_limit_seconds
    old_deadline = getattr(checker, "deadline", None)
    if old_deadline is not None:
        deadline = old_deadline if deadline is None else min(deadline, old_deadline)
    deadline_changed = False
    try:
        setattr(checker, "deadline", deadline)
        deadline_changed = True
    except (AttributeError, TypeError):
        pass

    expanded = 0

    def check_budget() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("route search time budget exhausted")

    def connectors(pose: RoutePose):
        check_budget()
        result = curve_candidates(pose, goal, min_radius, allow_reverse)
        check_budget()
        for candidate in result:
            check_budget()
            if not _matches_goal(candidate.end, goal):
                continue
            if any(abs(segment.curvature) > 1.0 / min_radius + 1e-10 for segment in candidate.segments):
                continue
            if not allow_reverse and any(segment.length < -1e-12 for segment in candidate.segments):
                continue
            if checker.path_valid(candidate):
                check_budget()
                yield candidate

    try:
        check_budget()
        if not checker.pose_valid(start):
            return SearchResult(None, "PROVEN_UNREACHABLE", "start footprint violates the scene constraints")
        check_budget()
        if not checker.pose_valid(goal):
            return SearchResult(None, "PROVEN_UNREACHABLE", "goal footprint violates the scene constraints")
        check_budget()

        # Even a zero-length request goes through endpoint and path validation.
        for candidate in connectors(start):
            return SearchResult(candidate, "FOUND", "validated direct curve")

        heading_bins = max(2, int(math.ceil(2.0 * math.pi / options.heading_resolution_rad)))
        heading_step = 2.0 * math.pi / heading_bins

        def key(pose: RoutePose, direction: int) -> tuple[int, int, int, int]:
            return (
                int(math.floor((pose.x - bounds[0]) / options.resolution_m)),
                int(math.floor((pose.y - bounds[1]) / options.resolution_m)),
                int(math.floor(((pose.theta - start.theta) % (2.0 * math.pi)) / heading_step)) % heading_bins,
                direction if allow_reverse else 1,
            )

        def heuristic(pose: RoutePose) -> float:
            return max(
                math.hypot(pose.x - goal.x, pose.y - goal.y),
                min_radius * _angle_distance(pose.theta, goal.theta),
            )

        nodes = [_Node(start, None, None, 0.0, 0)]
        best = {key(start, 0): (0.0, 0)}
        queue = [(heuristic(start), 0.0, 0)]
        curvatures = (0.0, 1.0 / min_radius, -1.0 / min_radius)
        directions = (1, -1) if allow_reverse else (1,)

        while queue:
            check_budget()
            if expanded >= options.max_expansions:
                return SearchResult(None, "SEARCH_LIMIT", "maximum expanded states reached", expanded)
            _, cost, node_index = heapq.heappop(queue)
            node = nodes[node_index]
            if best.get(key(node.pose, node.direction)) != (cost, node_index):
                continue
            expanded += 1

            if _matches_goal(node.pose, goal):
                path = _reconstruct(nodes, node_index, start, MotionPath(node.pose, ()))
                if checker.path_valid(path):
                    check_budget()
                    return SearchResult(path, "FOUND", "validated Hybrid A* path", expanded)

            if expanded % options.analytic_interval == 0:
                for connector in connectors(node.pose):
                    path = _reconstruct(nodes, node_index, start, connector)
                    if _matches_goal(path.end, goal) and checker.path_valid(path):
                        check_budget()
                        return SearchResult(path, "FOUND", "validated Hybrid A* path", expanded)

            for direction in directions:
                for curvature in curvatures:
                    check_budget()
                    segment = Segment(direction * options.primitive_length_m, curvature)
                    # An immediate exact retrace cannot improve a static route.
                    previous = node.segment
                    if previous is not None and previous.length * segment.length < 0.0 and (
                        math.isclose(previous.curvature, curvature, abs_tol=1e-12)
                    ):
                        continue
                    pose = advance(node.pose, segment)
                    state_key = key(pose, direction)
                    edge_cost = options.primitive_length_m * (
                        options.reverse_penalty if direction < 0 else 1.0
                    )
                    if node.direction and node.direction != direction:
                        edge_cost += options.switch_penalty_m
                    new_cost = cost + edge_cost
                    if new_cost >= best.get(state_key, (math.inf, -1))[0] - 1e-10:
                        continue
                    if not checker.path_valid(MotionPath(node.pose, (segment,))):
                        continue
                    next_index = len(nodes)
                    nodes.append(_Node(pose, node_index, segment, new_cost, direction))
                    best[state_key] = (new_cost, next_index)
                    heapq.heappush(queue, (new_cost + heuristic(pose), new_cost, next_index))

        return SearchResult(
            None,
            "NOT_FOUND",
            "representative-state search exhausted; continuous-space unreachability is not proved",
            expanded,
        )
    except TimeoutError:
        return SearchResult(None, "SEARCH_LIMIT", "route search time budget exhausted", expanded)
    finally:
        if deadline_changed:
            setattr(checker, "deadline", old_deadline)
