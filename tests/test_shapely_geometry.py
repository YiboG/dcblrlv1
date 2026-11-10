from __future__ import annotations

from deck_rl.geometry import polygon_contains_polygon, polygons_intersect
from deck_rl.domain import Pose
from deck_rl.planner import CircularObstacle
from deck_rl.geometry_shapely import (
    ShapelyObstacleIndex,
    ShapelyMotionCollisionChecker,
    shapely_contains_polygon,
    shapely_intersects,
    shapely_point_in_polygon,
)


def _rect(cx: float, cy: float, half: float = 1.0):
    return (
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
    )


def test_shapely_contains_matches_vertex_boundary_semantics() -> None:
    container = _rect(0.0, 0.0, 10.0)
    inside = _rect(1.0, 1.0)
    touching = _rect(10.0, 0.0)
    outside = _rect(20.0, 0.0)

    assert shapely_contains_polygon(container, inside) == polygon_contains_polygon(container, inside)
    assert shapely_contains_polygon(container, touching) == polygon_contains_polygon(container, touching)
    assert shapely_contains_polygon(container, outside) == polygon_contains_polygon(container, outside)
    assert shapely_point_in_polygon((0.0, 0.0), container)
    assert shapely_point_in_polygon((10.0, 0.0), container)
    assert not shapely_point_in_polygon((20.0, 0.0), container)


def test_shapely_intersections_and_spatial_index_match_legacy() -> None:
    first = _rect(0.0, 0.0)
    touching = _rect(2.0, 0.0)
    contained = _rect(0.0, 0.0, 0.5)
    distant = _rect(10.0, 10.0)

    assert shapely_intersects(first, touching) == polygons_intersect(first, touching)
    assert shapely_intersects(first, contained) == polygons_intersect(first, contained)
    assert shapely_intersects(first, distant) == polygons_intersect(first, distant)

    index = ShapelyObstacleIndex((touching, contained, distant))
    assert index.intersects(first)
    assert not ShapelyObstacleIndex((distant,)).intersects(first)


def test_motion_collision_checker_matches_static_path_constraints() -> None:
    deck = _rect(0.0, 0.0, 5.0)
    fixed = _rect(1.0, 0.0, 1.0)
    checker = ShapelyMotionCollisionChecker(deck, (fixed,))

    assert checker.path_clear((Pose(-4.0, 0.0), Pose(4.0, 0.0)), 0.1, ()) is False
    assert checker.path_clear((Pose(-4.0, 4.0), Pose(4.0, 4.0)), 0.1, ()) is True

    circle = CircularObstacle(center=(3.0, 4.0), radius_m=1.0, owner="parked")
    assert checker.path_clear((Pose(-4.0, 4.0), Pose(4.0, 4.0)), 0.1, (circle,)) is False
