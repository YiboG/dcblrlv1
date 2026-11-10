from __future__ import annotations

import pytest

from deck_rl.cbs import ConflictBasedSearch, _conflict_details
from deck_rl.domain import MovementReservation, Pose, TimedPose
from deck_rl.planner import MotionRequest, SIPPMotionPlanner, TimedTrajectory, timed_trajectory_conflicts


def _planner(*, wide: bool = True) -> SIPPMotionPlanner:
    deck = (
        ((-1.0, -2.0), (5.0, -2.0), (5.0, 2.0), (-1.0, 2.0))
        if wide
        else ((-1.0, -0.1), (5.0, -0.1), (5.0, 0.1), (-1.0, 0.1))
    )
    return SIPPMotionPlanner(
        deck,
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=1.0,
        tow_grid_max_expansions=20000,
        tow_grid_goal_tolerance_factor=1.0,
        time_step_min=1.0 / 60.0,
        max_time_min=5.0,
        heuristic_weight=1.0,
    )


def _curvature_planner() -> SIPPMotionPlanner:
    return SIPPMotionPlanner(
        ((-15.0, -15.0), (20.0, -15.0), (20.0, 20.0), (-15.0, 20.0)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=2.0,
        tow_grid_max_expansions=20000,
        tow_grid_goal_tolerance_factor=1.0,
        time_step_min=1.0 / 60.0,
        max_time_min=3.0,
        heuristic_weight=1.0,
        curve_model="reeds_shepp",
        curve_step_m=0.1,
    )


def test_cbs_reeds_shepp_staggers_crossing_aircraft() -> None:
    solver = ConflictBasedSearch(_curvature_planner())
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(8.0, 0.0), 0.1, 1.0, max_turn_deg=60.0, wheelbase_m=6.0),
        MotionRequest("B", Pose(4.0, -4.0), Pose(4.0, 4.0), 0.1, 1.0, max_turn_deg=60.0, wheelbase_m=6.0),
    )

    result = solver.solve(requests)

    assert result.status == "optimal"
    assert all(plan.planner_name == "sipp_grid_reeds_shepp" for plan in result.plans.values())
    _assert_jointly_clear(result)


def _assert_jointly_clear(result) -> None:
    reservations = list(result.reservations)
    for index, first in enumerate(reservations):
        for second in reservations[index + 1:]:
            if first.aircraft_id == second.aircraft_id:
                continue
            assert not timed_trajectory_conflicts(
                TimedTrajectory(first.trajectory),
                0.1,
                (second,),
            ), f"conflict between {first.aircraft_id} and {second.aircraft_id}"


def test_conflict_details_uses_actual_collision_interval_and_position() -> None:
    first = MovementReservation(
        "A",
        0.0,
        2.0,
        (Pose(0.0, 0.0), Pose(2.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(0.0, 0.0, 0.0, 0.0),
            TimedPose(2.0, 0.0, 0.0, 2.0),
        ),
    )
    second = MovementReservation(
        "B",
        0.0,
        2.0,
        (Pose(2.0, 0.0), Pose(0.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(2.0, 0.0, 0.0, 0.0),
            TimedPose(0.0, 0.0, 0.0, 2.0),
        ),
    )

    details = _conflict_details(first, second)

    assert details is not None
    location, start_time, end_time = details
    assert location[0] == pytest.approx(0.9)
    assert location[1] == pytest.approx(0.0)
    assert start_time == pytest.approx(0.9)
    assert end_time == pytest.approx(1.1)


def test_cbs_returns_optimal_for_independent_requests() -> None:
    solver = ConflictBasedSearch(_planner())
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(5.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status == "optimal"
    assert set(result.plans) == {"A", "B"}
    assert result.expanded_nodes >= 0
    assert result.low_level_expanded_nodes > 0
    assert result.makespan_min == max(
        plan.trajectory.end_time_min for plan in result.plans.values()
    )
    _assert_jointly_clear(result)


def test_cbs_replans_head_on_conflict_to_joint_solution() -> None:
    solver = ConflictBasedSearch(_planner())
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(0.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status == "optimal"
    assert result.expanded_nodes > 0
    _assert_jointly_clear(result)


def test_cbs_staggers_or_reroutes_crossing_aircraft() -> None:
    solver = ConflictBasedSearch(_planner())
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(2.0, -2.0), Pose(2.0, 2.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status == "optimal"
    assert result.expanded_nodes > 0
    assert result.makespan_min > 4.0 / 60.0
    _assert_jointly_clear(result)


def test_cbs_reports_no_solution_for_permanent_shared_goal() -> None:
    solver = ConflictBasedSearch(_planner(wide=False))
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(2.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(2.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status == "no_solution"


def test_cbs_narrow_head_on_corridor_never_returns_an_invalid_plan() -> None:
    solver = ConflictBasedSearch(_planner(wide=False))
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(0.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status in {"no_solution", "budget_exhausted"}
    assert not result.plans


def test_cbs_waits_for_external_moving_reservation() -> None:
    external = MovementReservation(
        "external",
        0.0,
        4.0 / 60.0,
        (Pose(2.0, -2.0), Pose(2.0, 2.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(2.0, -2.0, 90.0, 0.0),
            TimedPose(2.0, 2.0, 90.0, 4.0 / 60.0),
        ),
    )
    solver = ConflictBasedSearch(_planner())

    result = solver.solve(
        (MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),),
        dynamic_reservations=(external,),
    )

    assert result.status == "optimal"
    assert result.makespan_min == pytest.approx(5.0 / 60.0)
    _assert_jointly_clear(result)


def test_cbs_reports_budget_exhaustion_instead_of_optimal() -> None:
    solver = ConflictBasedSearch(_planner(), max_iterations=0)
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(0.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests)

    assert result.status == "budget_exhausted"
    assert result.expanded_nodes == 0


def test_cbs_rejects_empty_requests() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        ConflictBasedSearch(_planner()).solve(())


def test_cbs_reports_low_level_budget_exhaustion() -> None:
    planner = _planner()
    planner.tow_grid_max_expansions = 1
    solver = ConflictBasedSearch(planner)

    result = solver.solve((MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),))

    assert result.status == "low_level_budget_exhausted"
    assert result.low_level_expanded_nodes > 0


def test_cbs_handles_external_path_only_goal_conflict_without_keyerror() -> None:
    external = MovementReservation(
        "external",
        0.0,
        10.0,
        (Pose(4.0, 0.0), Pose(4.0, 0.0)),
        0.1,
        "relocate",
    )
    solver = ConflictBasedSearch(_planner())
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(0.0, 0.0), 0.1, 1.0),
    )

    result = solver.solve(requests, dynamic_reservations=(external,))

    assert result.status in {"no_solution", "external_conflict"}


def test_cbs_reports_external_conflict_without_branching_external_agents() -> None:
    first = MovementReservation(
        "external-a",
        0.0,
        1.0,
        (Pose(1.0, 0.0), Pose(1.0, 0.0)),
        0.1,
        "relocate",
    )
    second = MovementReservation(
        "external-b",
        0.0,
        1.0,
        (Pose(1.0, 0.0), Pose(1.0, 0.0)),
        0.1,
        "relocate",
    )
    solver = ConflictBasedSearch(_planner())

    result = solver.solve(
        (MotionRequest("A", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0),),
        dynamic_reservations=(first, second),
    )

    assert result.status == "external_conflict"
    assert result.conflict is not None


def test_cbs_rejects_weighted_low_level_search() -> None:
    planner = _planner()
    planner.heuristic_weight = 1.5
    with pytest.raises(ValueError, match="heuristic_weight=1.0"):
        ConflictBasedSearch(planner).solve(
            (MotionRequest("A", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0),)
        )
