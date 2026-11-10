"""Shapely-backed geometry predicates with the legacy boundary semantics."""

from __future__ import annotations

from shapely import contains_xy, covers, intersects, intersects_xy
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree
import numpy as np

from .geometry import Point, point_in_polygon, point_to_segment_distance, segments_intersect


def shapely_contains_polygon(container: tuple[Point, ...], inner: tuple[Point, ...]) -> bool:
    """Check full-footprint containment, stronger than the legacy vertex-only rule."""

    return bool(covers(Polygon(container), Polygon(inner)))


def shapely_point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Check a point without constructing a Shapely Point, including boundary contact."""

    x, y = point
    if not isinstance(polygon, BaseGeometry):
        polygon = Polygon(polygon)
    return bool(
        contains_xy(polygon, x, y)
        or intersects_xy(polygon.exterior, x, y)
    )


def shapely_intersects(a: tuple[Point, ...], b: tuple[Point, ...]) -> bool:
    return bool(intersects(Polygon(a), Polygon(b)))


class ShapelyObstacleIndex:
    """Reusable STRtree for repeated footprint queries against static obstacles."""

    def __init__(self, polygons) -> None:
        self.polygons = [Polygon(polygon) for polygon in polygons]
        self.tree = STRtree(self.polygons)

    def intersects(self, polygon) -> bool:
        if not self.polygons:
            return False
        query = np.empty(1, dtype=object)
        query[0] = polygon if isinstance(polygon, BaseGeometry) else Polygon(polygon)
        return bool(self.tree.query(query, predicate="intersects").size)


class ShapelyMotionCollisionChecker:
    """GEOS-backed equivalent of the legacy static motion path checks."""

    def __init__(
        self,
        deck_polygon: tuple[Point, ...],
        fixed_obstacles,
    ) -> None:
        self.deck = Polygon(deck_polygon)
        self.deck_polygon = deck_polygon
        self.fixed_obstacle_polygons = tuple(fixed_obstacles)
        self.fixed_obstacles = ShapelyObstacleIndex(fixed_obstacles)

    def path_clear(
        self,
        path,
        clearance_m: float,
        circular_obstacles,
    ) -> bool:
        for pose in path:
            if not shapely_point_in_polygon((pose.x, pose.y), self.deck):
                return False
        for a, b in zip(path, path[1:]):
            pa, pb = (a.x, a.y), (b.x, b.y)
            midpoint = ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
            if not shapely_point_in_polygon(midpoint, self.deck):
                return False
            for polygon in self.fixed_obstacle_polygons:
                if point_in_polygon(pa, polygon) or point_in_polygon(pb, polygon):
                    return False
                for index in range(len(polygon)):
                    if segments_intersect(pa, pb, polygon[index], polygon[(index + 1) % len(polygon)]):
                        return False
            for obstacle in circular_obstacles:
                collision_radius = clearance_m + obstacle.radius_m
                if point_to_segment_distance(obstacle.center, pa, pb) < collision_radius:
                    return False
        return True
