from __future__ import annotations

import pytest

from deck_rl.curves import (
    dubins_path,
    reeds_shepp_path,
    truncate_curve,
    validate_curvature,
)
from deck_rl.domain import MovementReservation, Pose, TimedPose
from deck_rl.planner import CircularObstacle, timed_trajectory_conflicts
from deck_rl.rrt import CurveRRTMotionPlanner


def test_curve_prefix_preserves_radius_and_exact_arclength() -> None:
    full = dubins_path(Pose(0.0, 0.0, 0.0), Pose(12.0, 8.0, 90.0), 2.0, 0.1)

    prefix = truncate_curve(full, 3.0, 0.1)

    assert prefix.length_m == pytest.approx(3.0)
    assert prefix.sample_distances_m[-1] == pytest.approx(3.0)
    assert prefix.length_m < full.length_m
    assert validate_curvature(prefix, 2.0, allow_reverse=False)


def test_curve_prefix_handles_reverse_and_bounds() -> None:
    full = reeds_shepp_path(Pose(0.0, 0.0, 0.0), Pose(-4.0, 0.0, 0.0), 2.0, 0.1)

    prefix = truncate_curve(full, 2.0, 0.1)

    assert prefix.poses[-1].x == pytest.approx(-2.0)
    assert prefix.poses[-1].heading_deg == pytest.approx(0.0)
    assert truncate_curve(full, 99.0, 0.1) == full
    empty = truncate_curve(full, 0.0, 0.1)
    assert empty.poses == (full.poses[0],)
    assert empty.segments == ()
    assert empty.length_m == 0.0
    assert empty.sample_distances_m == (0.0,)
    with pytest.raises(ValueError, match="distance_m"):
        truncate_curve(full, -1.0, 0.1)
    with pytest.raises(ValueError, match="step_m"):
        truncate_curve(full, 1.0, 0.0)


def _make_rrt(seed: int = 0) -> CurveRRTMotionPlanner:
    return CurveRRTMotionPlanner(
        ((-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=1.0,
        tow_grid_max_expansions=1000,
        tow_grid_goal_tolerance_factor=1.0,
        max_iterations=5000,
        expansion_step_m=2.0,
        curve_step_m=0.1,
        goal_connection_interval=5,
        goal_sample_rate=0.2,
        seed=seed,
        time_step_min=1.0 / 60.0,
        max_time_min=2.0,
    )


def _plan_one(planner, start, goal, *, allow_reverse=False, reservations=(), obstacles=()):
    return planner.plan_motion(
        start,
        goal,
        clearance_m=0.1,
        circular_obstacles=obstacles,
        dynamic_reservations=reservations,
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=allow_reverse,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )


def test_dubins_rrt_reaches_exact_goal_and_is_reproducible() -> None:
    start, goal = Pose(0.0, 0.0, 0.0), Pose(8.0, 4.0, 90.0)

    first = _plan_one(_make_rrt(seed=7), start, goal)
    second = _plan_one(_make_rrt(seed=7), start, goal)

    assert first is not None
    assert second is not None
    assert first.planner_name == "dubins_rrt"
    assert first.path[-1].x == pytest.approx(goal.x)
    assert first.path[-1].y == pytest.approx(goal.y)
    assert first.path[-1].heading_deg % 360 == pytest.approx(goal.heading_deg % 360)
    assert first.trajectory.points == second.trajectory.points
    assert first.duration_min > (8.0**2 + 4.0**2) ** 0.5 / 60.0


def test_reeds_shepp_rrt_supports_reverse_goal() -> None:
    plan = _plan_one(
        _make_rrt(),
        Pose(0.0, 0.0, 0.0),
        Pose(-4.0, 0.0, 0.0),
        allow_reverse=True,
    )

    assert plan is not None
    assert plan.planner_name == "reeds_shepp_rrt"
    assert plan.path[-1] == Pose(-4.0, 0.0, 0.0)
    assert plan.duration_min == pytest.approx(4.0 / 60.0)


def test_rrt_avoids_central_obstacle_and_reaches_exact_goal() -> None:
    obstacle = CircularObstacle((4.0, 0.0), 1.0, "fixed")
    start, goal = Pose(0.0, 0.0, 0.0), Pose(8.0, 0.0, 0.0)

    plan = _plan_one(_make_rrt(seed=3), start, goal, obstacles=(obstacle,))

    assert plan is not None
    assert plan.planner_name == "dubins_rrt"
    assert plan.path[-1].x == pytest.approx(goal.x)
    assert plan.path[-1].y == pytest.approx(goal.y)
    assert plan.path[-1].heading_deg % 360 == pytest.approx(goal.heading_deg % 360)
    assert all(
        (point.x - 4.0) ** 2 + point.y**2 >= (1.0 + 0.1) ** 2 - 1e-6
        for point in plan.path
    )


def test_rrt_delays_for_reservation_with_explicit_wait() -> None:
    reservation = MovementReservation(
        "B",
        0.0,
        20.0 / 60.0,
        (Pose(4.0, 0.0), Pose(4.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(4.0, 0.0, 0.0, 0.0),
            TimedPose(4.0, 0.0, 0.0, 20.0 / 60.0),
        ),
    )

    plan = _plan_one(
        _make_rrt(),
        Pose(0.0, 0.0, 0.0),
        Pose(8.0, 0.0, 0.0),
        reservations=(reservation,),
    )

    assert plan is not None
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))
    assert any(
        (left.x, left.y, left.heading_deg)
        == (right.x, right.y, right.heading_deg)
        and right.time_min > left.time_min
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )
