"""Input-driven rigid-body geometry and conservative swept-motion checks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from .contracts import Identifier, Points, RouteRequest
from .motion import MotionPath, RoutePose, Segment, advance


def transform_outline(points: Points, pose: RoutePose) -> Points:
    """Rotate about the supplied local origin, never about a bounding-box centre."""
    cosine, sine = math.cos(pose.theta), math.sin(pose.theta)
    return tuple((pose.x + x * cosine - y * sine, pose.y + x * sine + y * cosine) for x, y in points)


@dataclass(frozen=True)
class SceneObstacle:
    id: Identifier
    polygon: Polygon
    soft: bool


@dataclass(frozen=True)
class RouteScene:
    deck: Polygon
    outline: Points
    obstacles: tuple[SceneObstacle, ...]

    @classmethod
    def from_request(cls, request: RouteRequest) -> "RouteScene":
        return cls(
            Polygon(request.deck), request.aircraft.outline,
            tuple(SceneObstacle(item.id, Polygon(transform_outline(item.boundary, item.pose) if item.pose is not None else item.boundary), item.soft) for item in request.obstacles),
        )

    def checker(self, clearance: float = 1.0, *, ignore_soft: bool = False, only_ids: set[str] | None = None) -> "CollisionChecker":
        obstacles = tuple(item for item in self.obstacles if not (ignore_soft and item.soft) and (only_ids is None or str(item.id) in only_ids))
        return CollisionChecker(self.deck, self.outline, obstacles, clearance)


class CollisionChecker:
    """Certify segments using a bound on every footprint point's displacement.

    For arc distance h and curvature k, the rigid footprint moves by at most
    h * (1 + rho * abs(k)), where rho is its radius about the supplied origin.
    If midpoint clearance exceeds that bound over a half-interval, its entire
    interval is safe. Otherwise subdivide. An unresolved interval is rejected,
    not assumed safe. This avoids tunnelling through thin obstacles between
    samples; usual floating-point/GEOS precision limitations still apply.
    """

    def __init__(self, deck: Polygon, outline: Points, obstacles: tuple[SceneObstacle, ...], clearance: float = 1.0):
        if isinstance(clearance, bool) or not math.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance must be non-negative and finite")
        self.deck = deck
        self.outline = outline
        self.obstacles = obstacles
        self.clearance = clearance
        self.bounds = tuple(deck.bounds)
        self.deadline: float | None = None
        self._prepared_deck = prep(deck)
        self._prepared_obstacles = tuple(prep(item.polygon) for item in obstacles)
        self._radius = max(math.hypot(x, y) for x, y in outline)
        self._max_depth = 24
        self._min_interval = 1e-5

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("route collision-check budget exhausted")

    def footprint(self, pose: RoutePose) -> Polygon:
        return Polygon(transform_outline(self.outline, pose))

    def clearance_slack(self, pose: RoutePose) -> float:
        self._check_deadline()
        body = self.footprint(pose)
        if not self._prepared_deck.covers(body):
            return -math.inf
        slack = self.deck.boundary.distance(body) - self.clearance
        for item, prepared in zip(self.obstacles, self._prepared_obstacles):
            if prepared.intersects(body):
                return -math.inf
            slack = min(slack, item.polygon.distance(body) - self.clearance)
        return slack

    def pose_valid(self, pose: RoutePose) -> bool:
        # No epsilon is used to enlarge the legal geometry.
        return self.clearance_slack(pose) >= 0.0

    def path_valid(self, path: MotionPath) -> bool:
        self._check_deadline()
        if not self.pose_valid(path.start):
            return False
        current = path.start
        for segment in path.segments:
            end = advance(current, segment)
            if not self.pose_valid(end):
                return False
            if not self._segment_valid(current, segment):
                return False
            current = end
        return True

    def _segment_valid(self, start: RoutePose, segment: Segment) -> bool:
        length = abs(segment.length)
        if length == 0.0:
            return True
        movement_factor = 1.0 + self._radius * abs(segment.curvature)
        pending = [(0.0, length, 0)]
        while pending:
            self._check_deadline()
            left, right, depth = pending.pop()
            midpoint = 0.5 * (left + right)
            slack = self.clearance_slack(advance(start, segment, midpoint))
            if slack < 0:
                return False
            bound = movement_factor * (right - left) * 0.5
            # A small positive numerical reserve keeps nearly tangent paths
            # conservative rather than relaxing safety for termination.
            if slack > bound + 1e-9:
                continue
            if depth >= self._max_depth or right - left <= self._min_interval:
                return False
            pending.append((midpoint, right, depth + 1))
            pending.append((left, midpoint, depth + 1))
        return True

    def relaxed_disconnection_reason(self, start: RoutePose, goal: RoutePose) -> str | None:
        """A necessary-condition refutation, never a conservative-radius test.

        If the reference point is in the footprint, every true rigid-body path
        induces a point path in deck minus obstacles. Ignore heading, size,
        turning radius and clearance to obtain an optimistic relaxation.
        Disconnection in this easier geometry proves no true path exists.
        Touching components are conservatively joined to avoid overclaiming.
        """
        self._check_deadline()
        if not Polygon(self.outline).covers(Point(0, 0)):
            return None
        free = self.deck.difference(unary_union([item.polygon for item in self.obstacles]))
        if free.is_empty:
            return "even the point-reference relaxation has no free region"
        components = [free] if free.geom_type == "Polygon" else [part for part in free.geoms if part.geom_type == "Polygon"]
        starts = {i for i, part in enumerate(components) if part.covers(Point(start.x, start.y))}
        goals = {i for i, part in enumerate(components) if part.covers(Point(goal.x, goal.y))}
        if not starts or not goals:
            return "an endpoint is blocked even in the point-reference relaxation"
        reached = set(starts)
        pending = list(starts)
        while pending:
            self._check_deadline()
            index = pending.pop()
            for j, part in enumerate(components):
                if j not in reached and components[index].distance(part) <= 1e-9:
                    reached.add(j)
                    pending.append(j)
        if reached.isdisjoint(goals):
            return "start and goal are disconnected even when size, heading and turning constraints are removed"
        return None
