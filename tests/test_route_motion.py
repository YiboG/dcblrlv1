from __future__ import annotations

import math

import pytest

from deck_rl.curves import dubins_path, reeds_shepp_path
from deck_rl.domain import Pose
from deck_rl_v2.route.motion import (
    MotionPath,
    RoutePose,
    Segment,
    advance,
    curve_candidates,
    wrap_angle,
)


def assert_pose(actual: RoutePose, expected: RoutePose, tolerance: float = 1e-8) -> None:
    assert actual.x == pytest.approx(expected.x, abs=tolerance)
    assert actual.y == pytest.approx(expected.y, abs=tolerance)
    assert wrap_angle(actual.theta - expected.theta) == pytest.approx(0.0, abs=tolerance)


def test_exact_partial_arc_and_reverse_preserve_body_heading() -> None:
    start = RoutePose(1.0, 2.0, 0.0)
    arc = Segment(math.pi, 0.5)
    assert_pose(advance(start, arc), RoutePose(3.0, 4.0, math.pi / 2.0))
    assert_pose(
        advance(start, arc, math.pi / 2.0),
        RoutePose(1.0 + math.sqrt(2.0), 4.0 - math.sqrt(2.0), math.pi / 4.0),
    )
    assert_pose(advance(start, Segment(-3.0, 0.0)), RoutePose(-2.0, 2.0, 0.0))
    assert_pose(advance(advance(start, arc), Segment(-math.pi, 0.5)), start)


def test_gentle_arc_is_numerically_stable() -> None:
    end = advance(RoutePose(0.0, 0.0, 0.0), Segment(1.0, 1e-9))
    assert end.x == pytest.approx(1.0, abs=1e-12)
    assert end.y == pytest.approx(5e-10, abs=1e-16)


def test_path_arc_length_evaluation_crosses_reverse_cusp() -> None:
    path = MotionPath(RoutePose(0.0, 0.0, 0.0), (Segment(3.0, 0.0), Segment(-2.0, 0.0)))
    assert path.length_m == 5.0
    assert_pose(path.pose_at(0.0), path.start)
    assert_pose(path.pose_at(3.0), RoutePose(3.0, 0.0, 0.0))
    assert_pose(path.pose_at(4.0), RoutePose(2.0, 0.0, 0.0))
    assert_pose(path.pose_at(5.0), RoutePose(1.0, 0.0, 0.0))
    assert path.segment_starts == (path.start, RoutePose(3.0, 0.0, 0.0))
    assert_pose(path.end, path.pose_at(path.length_m))


@pytest.mark.parametrize("reverse", [False, True])
def test_candidates_close_and_match_existing_shortest_solver(reverse: bool) -> None:
    start = RoutePose(2.0, -3.0, 0.3)
    goals = (
        RoutePose(12.0, 4.0, 1.2),
        RoutePose(-2.0, -3.0, 0.3),
        RoutePose(2.0, -3.0, math.pi + 0.3),
        RoutePose(4.0, -7.0, -1.1),
    )
    solver = reeds_shepp_path if reverse else dubins_path
    for goal in goals:
        candidates = curve_candidates(start, goal, 2.0, reverse)
        assert candidates
        assert [path.length_m for path in candidates] == sorted(path.length_m for path in candidates)
        expected = solver(
            Pose(start.x, start.y, math.degrees(start.theta)),
            Pose(goal.x, goal.y, math.degrees(goal.theta)),
            2.0,
        )
        assert candidates[0].length_m == pytest.approx(expected.length_m, abs=1e-8)
        for path in candidates:
            assert_pose(path.end, goal)
            assert_pose(path.pose_at(path.length_m), goal)
            assert all(abs(segment.curvature) <= 0.5 + 1e-12 for segment in path.segments)
            if not reverse:
                assert all(segment.length > 0.0 for segment in path.segments)


def test_longer_dubins_connectors_are_retained_for_obstacle_search() -> None:
    paths = curve_candidates(RoutePose(0.0, 0.0, 0.0), RoutePose(8.0, 4.0, 1.0), 2.0, False)
    assert len(paths) >= 3
    assert paths[-1].length_m > paths[0].length_m + 1.0


def test_reverse_straight_has_signed_length() -> None:
    path = curve_candidates(RoutePose(0.0, 0.0, 0.0), RoutePose(-4.0, 0.0, 0.0), 2.0, True)[0]
    assert path.length_m == pytest.approx(4.0)
    assert any(segment.length < 0.0 for segment in path.segments)
    assert all(segment.curvature == 0.0 for segment in path.segments)


def test_equivalent_headings_produce_zero_path() -> None:
    start = RoutePose(5.0, 2.0, math.pi)
    paths = curve_candidates(start, RoutePose(5.0, 2.0, -math.pi), 8.0, True)
    assert paths == (MotionPath(start, ()),)
    assert paths[0].pose_at(0.0) == start


@pytest.mark.parametrize("theta", [0.0, 1e-16, -1e-16, 0.3, -0.7, math.pi / 2, -math.pi / 2])
def test_common_small_angles_preserve_value_and_physical_phase(theta: float) -> None:
    pose = RoutePose(0, 0, theta)
    assert pose.theta == pytest.approx(theta, abs=1e-17)
    assert wrap_angle(theta) == pytest.approx(theta, abs=1e-17)
    assert math.sin(pose.theta) == pytest.approx(math.sin(theta), abs=1e-17)
    assert math.cos(pose.theta) == pytest.approx(math.cos(theta), abs=1e-17)


@pytest.mark.parametrize("theta", [1e20, -1e20, 1e100, -1e100, 1e300])
def test_large_finite_headings_use_same_phase_in_geometry_and_zero_path(theta: float) -> None:
    pose = RoutePose(1, 2, theta)
    assert -math.pi <= pose.theta < math.pi
    assert math.sin(pose.theta) == pytest.approx(math.sin(theta), abs=1e-15)
    assert math.cos(pose.theta) == pytest.approx(math.cos(theta), abs=1e-15)
    path = MotionPath(pose, ())
    assert path.start == path.end == path.pose_at(0)
    assert curve_candidates(pose, RoutePose(1, 2, theta), 2, True) == (path,)
    assert math.sin(wrap_angle(path.end.theta)) == pytest.approx(math.sin(theta), abs=1e-15)


def test_tiny_radius_keeps_segments_with_significant_rotation() -> None:
    start = RoutePose(0.0, 0.0, 0.0)
    goal = RoutePose(0.0, 0.0, math.pi)
    candidates = curve_candidates(start, goal, 1e-15, True)
    assert candidates
    assert all(path.segments for path in candidates)
    shortest = candidates[0]
    assert 0.0 < shortest.length_m < 1e-13
    assert abs(shortest.pose_at(shortest.length_m / 2).theta) > 0.1
    assert abs(wrap_angle(shortest.end.theta - goal.theta)) < 1e-8


def test_tiny_nonzero_straight_and_rotation_are_not_dropped() -> None:
    start = RoutePose(0.0, 0.0, 0.0)
    straight = curve_candidates(start, RoutePose(1e-13, 0, 0), 1, False)[0]
    assert straight.length_m > 0
    assert straight.end.x == pytest.approx(1e-13, abs=1e-25)
    assert wrap_angle(1e-16) == 1e-16
    rotating = curve_candidates(start, RoutePose(0, 0, 1e-13), 1, True)
    assert rotating
    assert rotating[0].segments
    assert rotating[0].end.theta != 0


def test_tiny_arc_path_evaluation_does_not_treat_distance_as_zero() -> None:
    path = MotionPath(RoutePose(0, 0, 0), (Segment(math.pi * 1e-15, 1e15),))
    assert path.pose_at(0) == path.start
    assert path.pose_at(path.length_m / 2).theta == pytest.approx(math.pi / 2)
    assert abs(path.pose_at(path.length_m).theta) == pytest.approx(math.pi)


def test_candidate_geometry_is_equivariant_under_translation_and_rotation() -> None:
    start = RoutePose(0.0, 0.0, 0.3)
    goal = RoutePose(5.0, 4.0, -0.8)
    alpha = 1.1

    def transform(pose: RoutePose) -> RoutePose:
        return RoutePose(
            1e4 + pose.x * math.cos(alpha) - pose.y * math.sin(alpha),
            -2e4 + pose.x * math.sin(alpha) + pose.y * math.cos(alpha),
            pose.theta + alpha,
        )

    original = curve_candidates(start, goal, 2.0, True)[0]
    moved = curve_candidates(transform(start), transform(goal), 2.0, True)[0]
    assert moved.length_m == pytest.approx(original.length_m, abs=1e-8)
    assert_pose(moved.pose_at(moved.length_m / 2.0), transform(original.pose_at(original.length_m / 2.0)))


@pytest.mark.parametrize("distance", [-1.0, 2.0, math.inf, math.nan])
def test_out_of_range_arc_lengths_are_rejected(distance: float) -> None:
    path = MotionPath(RoutePose(0.0, 0.0, 0.0), (Segment(1.0, 0.0),))
    with pytest.raises(ValueError):
        path.pose_at(distance)
    with pytest.raises(ValueError):
        advance(path.start, path.segments[0], distance)


@pytest.mark.parametrize("radius", [0.0, -1.0, math.inf, math.nan])
def test_invalid_radius_is_rejected(radius: float) -> None:
    with pytest.raises(ValueError, match="min_radius"):
        curve_candidates(RoutePose(0.0, 0.0, 0.0), RoutePose(2.0, 0.0, 0.0), radius, True)
