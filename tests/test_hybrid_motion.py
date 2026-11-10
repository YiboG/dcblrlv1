from __future__ import annotations

import math

import pytest

from deck_rl.domain import MovementReservation, Pose, TimedPose
from deck_rl.planner import (
    HybridAStarMotionPlanner,
    ReservationTable,
    TimedTrajectory,
    timed_trajectory_conflicts,
)


def _planner(*, curve_model: str | None = None) -> HybridAStarMotionPlanner:
    curve_options = {} if curve_model is None else {
        "curve_model": curve_model,
        "curve_step_m": 0.1,
    }
    return HybridAStarMotionPlanner(
        ((-20.0, -20.0), (100.0, -20.0), (100.0, 100.0), (-20.0, 100.0)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=1.0,
        tow_grid_max_expansions=100,
        tow_grid_goal_tolerance_factor=1.0,
        path_grid_resolution_m=16 / 15,
        heading_resolution_deg=10.0,
        motion_primitive_length_m=64 / 15,
        steer_angles_deg=(-60.0, -30.0, 0.0, 30.0, 60.0),
        max_expansions=50_000,
        goal_position_tolerance_m=32 / 15,
        goal_heading_tolerance_deg=30.0,
        **curve_options,
    )


def test_hybrid_bicycle_primitive_matches_the_source_two_substep_integration() -> None:
    planner = _planner()
    wheelbase = 80 / 15
    primitive = planner._bicycle_primitive(
        Pose(0.0, 0.0, 0.0),
        steer_deg=30.0,
        direction=1.0,
        wheelbase_m=wheelbase,
    )

    x = y = theta = 0.0
    source_substep = (64 / 15) / 2
    delta = source_substep / wheelbase * math.tan(math.radians(30.0))
    for _ in range(2):
        x += source_substep * math.cos(theta + delta / 2)
        y += source_substep * math.sin(theta + delta / 2)
        theta += delta

    assert primitive[-1].x == pytest.approx(x)
    assert primitive[-1].y == pytest.approx(y)
    assert primitive[-1].heading_deg == pytest.approx(math.degrees(theta) % 360.0)


def test_hybrid_returns_a_dense_monotonic_trajectory_without_endpoint_snap() -> None:
    planner = _planner()
    primitive = 64 / 15
    plan = planner.plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(2 * primitive, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=3.0,
        speed_mps=1.6,
        allow_reverse=False,
        max_turn_deg=60.0,
        wheelbase_m=80 / 15,
    )

    assert plan is not None
    assert plan.planner_name == "hybrid_astar"
    assert plan.path[0] == Pose(0.0, 0.0, 0.0)
    assert plan.path[-1].x == pytest.approx(2 * primitive)
    assert plan.path[-1].y == pytest.approx(0.0)
    assert plan.path[-1].heading_deg == pytest.approx(0.0)
    assert all(
        right.time_min >= left.time_min
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )
    assert all(
        math.hypot(right.x - left.x, right.y - left.y) <= 0.25 + 1e-8
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )


def test_hybrid_uses_dubins_for_exact_forward_goal_connection() -> None:
    from deck_rl.curves import dubins_path, minimum_turn_radius_m

    planner = _planner(curve_model="dubins")
    start, goal = Pose(0.0, 0.0, 0.0), Pose(12.0, 8.0, 90.0)
    wheelbase = 6.0

    plan = planner.plan_motion(
        start,
        goal,
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=False,
        max_turn_deg=60.0,
        wheelbase_m=wheelbase,
    )

    assert plan is not None
    assert plan.planner_name == "hybrid_astar_dubins"
    assert plan.path[-1].x == pytest.approx(goal.x)
    assert plan.path[-1].y == pytest.approx(goal.y)
    assert plan.path[-1].heading_deg == pytest.approx(goal.heading_deg)
    expected = dubins_path(start, goal, minimum_turn_radius_m(wheelbase, 60.0))
    assert plan.duration_min == pytest.approx(expected.length_m / 60.0)


def test_hybrid_uses_reeds_shepp_for_reverse_capable_motion() -> None:
    planner = _planner(curve_model="reeds_shepp")

    plan = planner.plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(-4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )

    assert plan is not None
    assert plan.planner_name == "hybrid_astar_reeds_shepp"
    assert plan.duration_min == pytest.approx(4.0 / 60.0)


def test_hybrid_curve_mode_rejects_missing_wheelbase() -> None:
    planner = _planner(curve_model="dubins")

    assert planner.plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=False,
        max_turn_deg=60.0,
        wheelbase_m=0.0,
    ) is None


def test_reservation_table_uses_time_aligned_closest_approach() -> None:
    candidate = TimedTrajectory(
        (TimedPose(0.0, 0.0, 0.0, 0.0), TimedPose(10.0, 0.0, 0.0, 1.0))
    )
    opposing = MovementReservation(
        "B",
        0.0,
        1.0,
        (Pose(10.0, 0.0, 180.0), Pose(0.0, 0.0, 180.0)),
        1.0,
        "relocate",
        trajectory=(
            TimedPose(10.0, 0.0, 180.0, 0.0),
            TimedPose(0.0, 0.0, 180.0, 1.0),
        ),
    )
    later_same_route = MovementReservation(
        "C",
        2.0,
        3.0,
        opposing.path,
        1.0,
        "relocate",
        trajectory=(
            TimedPose(10.0, 0.0, 180.0, 2.0),
            TimedPose(0.0, 0.0, 180.0, 3.0),
        ),
    )

    assert timed_trajectory_conflicts(candidate, 1.0, (opposing,))
    assert not timed_trajectory_conflicts(candidate, 1.0, (later_same_route,))
    table = ReservationTable((opposing,))
    assert table.conflicts(candidate, 1.0)
    assert table.copy().state_key() == table.state_key()
    table.release_through(1.0)
    assert table.active() == ()
