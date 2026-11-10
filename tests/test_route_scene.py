from __future__ import annotations

import math
import time

import pytest
from shapely.geometry import Point, Polygon, box

from deck_rl_v2.route.contracts import RouteRequest
from deck_rl_v2.route.motion import MotionPath, RoutePose, Segment, advance
from deck_rl_v2.route.scene import CollisionChecker, RouteScene, SceneObstacle, transform_outline


SMALL_OUTLINE = ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))


def test_noncentered_outline_rotates_around_its_supplied_origin() -> None:
    outline = ((2.0, 0.0), (4.0, 0.0), (4.0, 1.0), (2.0, 1.0))
    actual = transform_outline(outline, RoutePose(10.0, 20.0, math.pi / 2))
    expected = ((10.0, 22.0), (10.0, 24.0), (9.0, 24.0), (9.0, 22.0))
    for point, target in zip(actual, expected):
        assert point == pytest.approx(target)


def test_scene_uses_world_fixed_obstacles_and_local_parked_obstacles() -> None:
    payload = {
        "aircraft": {
            "boundary_0": [[-1, -2], [1, -2], [1, 2], [-1, 2]],
            "boundary_1": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
            "min_radius": 3, "max_speed": 1, "min_speed": 0, "acceleration": 1,
        },
        "anchors": [[100, -200, 0.123, 7, 1]],
        "deck": [[80, -220], [140, -220], [140, -180], [80, -180]],
        "start": [90, -210, 0], "goal": [130, -210, 0], "mode": 0,
        "obstacles": [
            {"id": "fixed-one", "boundary": [[80, -220], [82, -220], [82, -218], [80, -218]]},
            {"id": "fixed-two", "boundary": [[138, -182], [140, -182], [140, -180], [138, -180]]},
        ],
        "anchors_obstacles": [{
            "id": "parked", "ids": [7], "angle": math.pi / 2, "soft": True,
            "boundary": [[2, 0], [4, 0], [4, 1], [2, 1]],
        }],
    }
    scene = RouteScene.from_request(RouteRequest.from_dict(payload))
    assert scene.deck.equals(Polygon(payload["deck"]))
    assert len(scene.obstacles) == 3
    assert scene.obstacles[0].polygon.equals(Polygon(payload["obstacles"][0]["boundary"]))
    assert scene.obstacles[1].polygon.equals(Polygon(payload["obstacles"][1]["boundary"]))
    expected = box(99, -198, 100, -196)
    assert scene.obstacles[2].polygon.hausdorff_distance(expected) < 1e-10
    assert scene.obstacles[2].soft
    assert len(scene.checker(ignore_soft=True).obstacles) == 2
    assert [item.id for item in scene.checker(only_ids={"parked"}).obstacles] == ["parked"]
    payload["aircraft"]["wings"] = "unfolded"
    expanded = RouteScene.from_request(RouteRequest.from_dict(payload))
    assert expanded.outline == tuple(map(tuple, payload["aircraft"]["boundary_0"]))


def test_entire_aircraft_must_fit_even_when_reference_point_is_inside() -> None:
    checker = CollisionChecker(box(0, 0, 10, 10), SMALL_OUTLINE, (), 0)
    assert box(0, 0, 10, 10).contains(Point(0.05, 5))
    assert not checker.pose_valid(RoutePose(0.05, 5, 0))
    assert checker.pose_valid(RoutePose(0.2, 5, 0))


def test_clearance_is_enforced_for_deck_and_each_fixed_obstacle() -> None:
    obstacles = (
        SceneObstacle("A", box(4, 4, 5, 5), False),
        SceneObstacle("B", box(7, 7, 8, 8), False),
    )
    checker = CollisionChecker(box(0, 0, 12, 12), SMALL_OUTLINE, obstacles, 1)
    assert not checker.pose_valid(RoutePose(0.5, 2, 0))
    assert not checker.pose_valid(RoutePose(3.5, 4.5, 0))
    assert not checker.pose_valid(RoutePose(8.5, 7.5, 0))
    assert checker.pose_valid(RoutePose(2, 2, 0))


def test_soft_obstacle_is_physical_until_explicitly_ignored() -> None:
    scene = RouteScene(box(-5, -5, 5, 5), SMALL_OUTLINE, (SceneObstacle("soft", box(-1, -1, 1, 1), True),))
    pose = RoutePose(0, 0, 0)
    assert not scene.checker(0).pose_valid(pose)
    assert scene.checker(0, ignore_soft=True).pose_valid(pose)


def test_thin_obstacle_between_endpoints_and_midpoint_cannot_be_tunnelled() -> None:
    obstacle = SceneObstacle("thin", box(0.271, -1, 0.27100001, 1), False)
    checker = CollisionChecker(box(-5, -3, 5, 3), SMALL_OUTLINE, (obstacle,), 0)
    path = MotionPath(RoutePose(-4, 0, 0), (Segment(8, 0),))
    assert checker.pose_valid(path.start)
    assert checker.pose_valid(path.end)
    assert checker.pose_valid(path.pose_at(4))
    assert not checker.path_valid(path)


def test_rotating_offcenter_footprint_detects_intermediate_arc_collision() -> None:
    outline = ((1.9, -0.05), (2.1, -0.05), (2.1, 0.05), (1.9, 0.05))
    path = MotionPath(RoutePose(0, 0, 0), (Segment(math.pi, 0.5),))
    collision_pose = path.pose_at(path.length_m * 0.25)
    nose = transform_outline(((2, 0),), collision_pose)[0]
    obstacle = SceneObstacle("on-sweep", box(nose[0] - 0.01, nose[1] - 0.01, nose[0] + 0.01, nose[1] + 0.01), False)
    checker = CollisionChecker(box(-10, -10, 10, 10), outline, (obstacle,), 0)
    assert checker.pose_valid(path.start)
    assert checker.pose_valid(path.pose_at(path.length_m * 0.5))
    assert checker.pose_valid(path.end)
    assert not checker.path_valid(path)


def test_tiny_arc_distance_does_not_skip_a_large_rotation_sweep() -> None:
    # Input constrains curvature, not wheelbase: a positive tiny radius is
    # still a legal geometric model, and its tiny displacement can turn a
    # noncentred footprint by pi. Only zero motion can bypass the sweep.
    outline = ((1.9, -0.05), (2.1, -0.05), (2.1, 0.05), (1.9, 0.05))
    path = MotionPath(RoutePose(0, 0, 0), (Segment(math.pi * 1e-15, 1e15),))
    checker = CollisionChecker(
        box(-10, -10, 10, 10), outline,
        (SceneObstacle("rotation-sweep", box(-0.1, 1.9, 0.1, 2.1), False),), 0,
    )
    assert checker.pose_valid(path.start)
    assert checker.pose_valid(path.end)
    assert not checker.pose_valid(path.pose_at(path.length_m / 2))
    assert not checker.path_valid(path)


def test_safe_straight_and_reverse_arc_are_certified() -> None:
    checker = CollisionChecker(box(-20, -20, 20, 20), SMALL_OUTLINE, (), 0.5)
    path = MotionPath(RoutePose(0, 0, 0), (Segment(3, 0), Segment(-math.pi, 0.5)))
    assert checker.path_valid(path)


def test_unresolved_tangent_interval_is_rejected_conservatively() -> None:
    checker = CollisionChecker(box(0, 0, 10, 10), SMALL_OUTLINE, (), 0)
    path = MotionPath(RoutePose(1, 0.1, 0), (Segment(3, 0),))
    assert checker.pose_valid(path.start)
    assert checker.pose_valid(path.end)
    assert not checker.path_valid(path)


def test_zero_path_checks_full_footprint_instead_of_automatically_succeeding() -> None:
    checker = CollisionChecker(box(-5, -5, 5, 5), SMALL_OUTLINE, (SceneObstacle("block", box(-1, -1, 1, 1), False),), 0)
    assert not checker.path_valid(MotionPath(RoutePose(0, 0, 0), ()))


def test_point_relaxation_proves_hard_barrier_disconnection() -> None:
    checker = CollisionChecker(
        box(-5, -5, 5, 5), SMALL_OUTLINE,
        (SceneObstacle("barrier", box(-0.2, -6, 0.2, 6), False),), 0,
    )
    assert checker.relaxed_disconnection_reason(RoutePose(-3, 0, 0), RoutePose(3, 0, 0)) is not None


def test_point_relaxation_does_not_use_aircraft_size_to_claim_no_path() -> None:
    # The point has a gap, even though this wide body cannot fit through it.
    wide = ((-1, -2), (1, -2), (1, 2), (-1, 2))
    checker = CollisionChecker(
        box(-5, -5, 5, 5), wide,
        (SceneObstacle("wall", box(-0.2, -5, 0.2, 4.5), False),), 1,
    )
    assert checker.relaxed_disconnection_reason(RoutePose(-3, 0, 0), RoutePose(3, 0, 0)) is None


def test_point_relaxation_is_disabled_when_local_origin_is_outside_aircraft() -> None:
    offset = ((2, 0), (3, 0), (3, 1), (2, 1))
    checker = CollisionChecker(
        box(-5, -5, 5, 5), offset,
        (SceneObstacle("barrier", box(-0.2, -6, 0.2, 6), False),), 0,
    )
    assert checker.relaxed_disconnection_reason(RoutePose(-3, 0, 0), RoutePose(3, 0, 0)) is None


def test_scene_translation_rotation_preserves_collision_decisions() -> None:
    outline = ((-1, -0.5), (1, -0.5), (1, 0.5), (-1, 0.5))
    deck_points = ((-10, -10), (10, -10), (10, 10), (-10, 10))
    obstacle_points = ((2, -1), (4, -1), (4, 1), (2, 1))
    transform = RoutePose(1000, -500, 1.1)

    def map_pose(pose):
        x, y = transform_outline(((pose.x, pose.y),), transform)[0]
        return RoutePose(x, y, pose.theta + transform.theta)

    first = CollisionChecker(Polygon(deck_points), outline, (SceneObstacle("O", Polygon(obstacle_points), False),), 0.25)
    second = CollisionChecker(
        Polygon(transform_outline(deck_points, transform)), outline,
        (SceneObstacle("O", Polygon(transform_outline(obstacle_points, transform)), False),), 0.25,
    )
    for pose in (RoutePose(0, 0, 0), RoutePose(2, 0, 0), RoutePose(9.5, 0, 0), RoutePose(-2, 3, -0.7)):
        assert first.pose_valid(pose) == second.pose_valid(map_pose(pose))
    for path in (
        MotionPath(RoutePose(-5, -4, 0), (Segment(4, 0), Segment(math.pi, 0.5))),
        MotionPath(RoutePose(-5, 0, 0), (Segment(12, 0),)),
    ):
        assert first.path_valid(path) == second.path_valid(MotionPath(map_pose(path.start), path.segments))


def test_collision_deadline_is_honoured_during_validation() -> None:
    checker = CollisionChecker(box(-5, -5, 5, 5), SMALL_OUTLINE, (), 0)
    checker.deadline = time.monotonic() - 1
    with pytest.raises(TimeoutError):
        checker.path_valid(MotionPath(RoutePose(0, 0, 0), (Segment(1, 0),)))


@pytest.mark.parametrize("clearance", [-1, math.inf, math.nan, True])
def test_invalid_clearance_is_rejected(clearance) -> None:
    with pytest.raises(ValueError):
        CollisionChecker(box(-5, -5, 5, 5), SMALL_OUTLINE, (), clearance)
