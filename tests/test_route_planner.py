from __future__ import annotations

import math
from dataclasses import replace

import pytest

from deck_rl_v2.route.motion import MotionPath, RoutePose
from deck_rl_v2.route.planner import SearchOptions, search_path


class PointScene:
    """An inexpensive test collision oracle; production checks full outlines."""

    def __init__(self, bounds=(-5.0, -12.0, 25.0, 12.0), obstacles=()):
        self.bounds = bounds
        self.obstacles = obstacles
        self.deadline = None

    def pose_valid(self, pose):
        x0, y0, x1, y1 = self.bounds
        return x0 <= pose.x <= x1 and y0 <= pose.y <= y1 and not any(
            a <= pose.x <= c and b <= pose.y <= d for a, b, c, d in self.obstacles
        )

    def path_valid(self, path):
        count = max(1, math.ceil(path.length_m / 0.1))
        return all(self.pose_valid(path.pose_at(path.length_m * index / count)) for index in range(count + 1))


def assert_goal(path, goal):
    assert path.end.x == pytest.approx(goal.x, abs=1e-6)
    assert path.end.y == pytest.approx(goal.y, abs=1e-6)
    assert (path.end.theta - goal.theta + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0.0, abs=1e-7)


def test_direct_path_has_exact_end_and_preserves_motion_constraints():
    start, goal = RoutePose(0.0, 0.0, 0.0), RoutePose(15.0, 3.0, 0.4)
    result = search_path(start, goal, 2.0, False, PointScene())
    assert result.status == "FOUND"
    assert result.expanded == 0
    assert_goal(result.path, goal)
    assert all(segment.length >= 0 for segment in result.path.segments)
    assert all(abs(segment.curvature) <= 0.5 for segment in result.path.segments)


def test_search_routes_around_obstacle_without_any_anchors():
    scene = PointScene(obstacles=((8.0, -5.0, 12.0, 5.0),))
    start, goal = RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0)
    result = search_path(
        start, goal, 2.0, False, scene,
        SearchOptions(resolution_m=0.75, primitive_length_m=2.0, time_limit_seconds=20.0),
    )
    assert result.status == "FOUND", result
    assert result.expanded > 0
    assert_goal(result.path, goal)
    assert scene.path_valid(result.path)
    assert result.path.length_m > 20.0


def test_reverse_can_reach_goal_behind_in_narrow_corridor():
    scene = PointScene(bounds=(-5.0, -0.1, 5.0, 0.1))
    start, goal = RoutePose(0.0, 0.0, 0.0), RoutePose(-4.0, 0.0, 0.0)
    result = search_path(start, goal, 2.0, True, scene)
    assert result.status == "FOUND"
    assert_goal(result.path, goal)
    assert any(segment.length < 0.0 for segment in result.path.segments)
    forward = search_path(start, goal, 2.0, False, scene)
    assert forward.path is None
    assert forward.status == "NOT_FOUND"


def test_zero_path_does_not_bypass_collision_validation():
    scene = PointScene(obstacles=((-1.0, -1.0, 1.0, 1.0),))
    pose = RoutePose(0.0, 0.0, 0.0)
    result = search_path(pose, pose, 2.0, True, scene)
    assert result.path is None
    assert result.status == "PROVEN_UNREACHABLE"
    clear = search_path(RoutePose(3.0, 0.0, 0.0), RoutePose(3.0, 0.0, 2 * math.pi), 2.0, True, scene)
    assert clear.status == "FOUND"
    # Trigonometric reduction preserves the floating-point phase of 2*pi;
    # its difference from zero is roundoff, not a physical manoeuvre.
    assert clear.path.length_m == pytest.approx(0.0, abs=1e-12)


def test_expansion_budget_is_not_unreachability():
    scene = PointScene(obstacles=((8.0, -5.0, 12.0, 5.0),))
    result = search_path(
        RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, scene,
        SearchOptions(max_expansions=1),
    )
    assert result.path is None
    assert result.status == "SEARCH_LIMIT"
    assert result.expanded == 1


def test_checker_timeout_is_caught_and_previous_deadline_restored():
    class SlowChecker(PointScene):
        def path_valid(self, path):
            assert self.deadline is not None
            raise TimeoutError("sweep budget exhausted")

    scene = SlowChecker()
    result = search_path(RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, scene)
    assert result.status == "SEARCH_LIMIT"
    assert scene.deadline is None


def test_failed_connections_do_not_claim_continuous_unreachability():
    class NoMotionScene(PointScene):
        def path_valid(self, path):
            return False

    result = search_path(RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, NoMotionScene())
    assert result.status == "NOT_FOUND"
    assert "not proved" in result.reason


def test_translation_does_not_change_obstacle_avoidance_result():
    offset_x, offset_y = 12345.25, -9876.125
    bounds = (-5.0 + offset_x, -12.0 + offset_y, 25.0 + offset_x, 12.0 + offset_y)
    obstacle = (8.0 + offset_x, -5.0 + offset_y, 12.0 + offset_x, 5.0 + offset_y)
    original = PointScene(obstacles=((8.0, -5.0, 12.0, 5.0),))
    shifted = PointScene(bounds, (obstacle,))
    options = SearchOptions(resolution_m=0.75, primitive_length_m=2.0, time_limit_seconds=20.0)
    first = search_path(RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, original, options)
    second = search_path(
        RoutePose(offset_x, offset_y, 0.0), RoutePose(20.0 + offset_x, offset_y, 0.0),
        2.0, False, shifted, options,
    )
    assert first.status == second.status == "FOUND"
    assert second.path.length_m == pytest.approx(first.path.length_m, abs=1e-6)
    assert shifted.path_valid(second.path)


def test_rotated_direct_problem_preserves_exact_pose():
    angle = 0.73
    dx, dy = 10.0 * math.cos(angle), 10.0 * math.sin(angle)
    scene = PointScene(bounds=(-100.0, -100.0, 100.0, 100.0))
    goal = RoutePose(dx, dy, angle)
    result = search_path(RoutePose(0.0, 0.0, angle), goal, 2.0, False, scene)
    assert result.status == "FOUND"
    assert result.path.length_m == pytest.approx(10.0)
    assert_goal(result.path, goal)


@pytest.mark.parametrize("options", [
    {"resolution_m": 0.0}, {"heading_resolution_rad": math.inf},
    {"primitive_length_m": -1.0}, {"max_expansions": True},
    {"analytic_interval": 0}, {"time_limit_seconds": 0.0},
    {"reverse_penalty": 0.5}, {"switch_penalty_m": -1.0},
])
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        SearchOptions(**options)


def test_invalid_minimum_radius_is_reported():
    result = search_path(RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 0.0, False, PointScene())
    assert result.status == "INVALID_INPUT"


def test_existing_expired_deadline_is_respected_and_restored():
    scene = PointScene()
    scene.deadline = 0.0
    result = search_path(RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, scene)
    assert result.status == "SEARCH_LIMIT"
    assert scene.deadline == 0.0


def test_identical_inputs_are_deterministic():
    scene = PointScene(obstacles=((8.0, -5.0, 12.0, 5.0),))
    args = (RoutePose(0.0, 0.0, 0.0), RoutePose(20.0, 0.0, 0.0), 2.0, False, scene)
    options = replace(SearchOptions(), time_limit_seconds=None)
    a = search_path(*args, options)
    b = search_path(*args, options)
    assert a == b


def test_search_integrates_with_continuous_full_outline_checker():
    from shapely.geometry import Polygon
    from deck_rl_v2.route.scene import CollisionChecker, SceneObstacle

    scene = CollisionChecker(
        Polygon(((-5, -12), (25, -12), (25, 12), (-5, 12))),
        ((-0.4, -0.2), (0.4, -0.2), (0.4, 0.2), (-0.4, 0.2)),
        (SceneObstacle("wall", Polygon(((8, -5), (12, -5), (12, 5), (8, 5))), False),),
        0.2,
    )
    goal = RoutePose(20.0, 0.0, 0.0)
    result = search_path(RoutePose(0.0, 0.0, 0.0), goal, 2.0, False, scene)
    assert result.status == "FOUND", result
    assert result.expanded > 0
    assert_goal(result.path, goal)
    assert scene.path_valid(result.path)
