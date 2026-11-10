from __future__ import annotations

from dataclasses import replace
import math

import pytest

from deck_rl.domain import ActionKind, MovementReservation, Pose, TimedPose
from deck_rl.cli import _run_episode
from deck_rl.config import load_scenario
from deck_rl.env import DeckOperationEnv
from deck_rl.planner import (
    MotionRequest,
    CompositeMotionPlanner,
    SIPPMotionPlanner,
    TimedTrajectory,
    timed_trajectory_conflicts,
)
from deck_rl.scenario_generator import generate_scenario


def _planner(*, max_expansions: int = 10000, max_time_min: float = 1.0) -> SIPPMotionPlanner:
    return SIPPMotionPlanner(
        ((-1.0, -0.1), (5.0, -0.1), (5.0, 0.1), (-1.0, 0.1)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=1.0,
        tow_grid_max_expansions=max_expansions,
        tow_grid_goal_tolerance_factor=1.0,
        time_step_min=1.0 / 60.0,
        max_time_min=max_time_min,
    )


def _curvature_planner() -> SIPPMotionPlanner:
    return SIPPMotionPlanner(
        ((-10.0, -10.0), (20.0, -10.0), (20.0, 20.0), (-10.0, 20.0)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=2.0,
        tow_grid_max_expansions=20000,
        tow_grid_goal_tolerance_factor=1.0,
        time_step_min=1.0 / 60.0,
        max_time_min=2.0,
        curve_model="reeds_shepp",
        curve_step_m=0.1,
    )


def test_sipp_reeds_shepp_reaches_goal_heading_without_in_place_rotation() -> None:
    planner = _curvature_planner()

    plan = planner.plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(4.0, 0.0, 90.0),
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
    assert plan.planner_name == "sipp_grid_reeds_shepp"
    assert plan.path[-1].heading_deg == pytest.approx(90.0)
    assert not any(
        (left.x, left.y) == (right.x, right.y)
        and left.heading_deg != right.heading_deg
        for left, right in zip(plan.path, plan.path[1:])
    )


def test_sipp_reeds_shepp_allows_direct_reverse() -> None:
    plan = _curvature_planner().plan_motion(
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
    assert plan.duration_min == pytest.approx(4.0 / 60.0)
    assert all(point.y == pytest.approx(0.0) for point in plan.path)
    assert all(right.x <= left.x for left, right in zip(plan.path, plan.path[1:]))


def test_sipp_reeds_shepp_preserves_dynamic_waiting() -> None:
    reservation = _crossing_reservation("B", 1.5 / 60.0, 2.5 / 60.0)

    plan = _curvature_planner().plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(reservation,),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )

    assert plan is not None
    assert plan.duration_min > 4.0 / 60.0
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))
    assert any(
        (left.x, left.y) == (right.x, right.y)
        and right.time_min > left.time_min
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )


def test_sipp_reeds_shepp_detour_can_beat_delayed_direct_path() -> None:
    reservation = MovementReservation(
        "B",
        0.0,
        20.0 / 60.0,
        (Pose(2.0, 0.0), Pose(2.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(2.0, 0.0, 0.0, 0.0),
            TimedPose(2.0, 0.0, 0.0, 20.0 / 60.0),
        ),
    )

    plan = _curvature_planner().plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(reservation,),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )

    assert plan is not None
    assert plan.trajectory.end_time_min < 22.0 / 60.0
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))


def test_sipp_reeds_shepp_continues_after_first_goal_incumbent() -> None:
    moving = MovementReservation(
        "B",
        4.0 / 60.0,
        7.0 / 60.0,
        (Pose(0.0, 2.0), Pose(0.0, 4.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(0.0, 2.0, 90.0, 4.0 / 60.0),
            TimedPose(0.0, 4.0, 90.0, 7.0 / 60.0),
        ),
    )
    stationary = MovementReservation(
        "C",
        2.0 / 60.0,
        18.0 / 60.0,
        (Pose(2.0, 0.0), Pose(2.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(2.0, 0.0, 0.0, 2.0 / 60.0),
            TimedPose(2.0, 0.0, 0.0, 18.0 / 60.0),
        ),
    )

    plan = _curvature_planner().plan_motion(
        Pose(0.0, 0.0, 90.0),
        Pose(4.0, 0.0, 90.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(moving, stationary),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )

    assert plan is not None
    assert plan.trajectory.end_time_min <= 18.0 / 60.0
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (moving, stationary))


def test_sipp_curve_mode_rejects_missing_wheelbase() -> None:
    assert _curvature_planner().plan_motion(
        Pose(0.0, 0.0, 0.0),
        Pose(4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=60.0,
        wheelbase_m=0.0,
    ) is None


def _plan(planner: SIPPMotionPlanner, start: Pose, goal: Pose, reservations=()):
    return planner.plan_motion(
        start,
        goal,
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=reservations,
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=180.0,
    )


def _crossing_reservation(aircraft_id: str, start: float, end: float) -> MovementReservation:
    path = (Pose(2.0, -1.0), Pose(2.0, 1.0))
    return MovementReservation(
        aircraft_id,
        start,
        end,
        path,
        0.1,
        "relocate",
        trajectory=(
            TimedPose(2.0, -1.0, 0.0, start),
            TimedPose(2.0, 1.0, 0.0, end),
        ),
    )


def test_sipp_static_shortest_path_matches_grid_distance() -> None:
    plan = _plan(_planner(), Pose(0.0, 0.0), Pose(4.0, 0.0))

    assert plan is not None
    assert plan.planner_name == "sipp_grid"
    assert plan.path[0] == Pose(0.0, 0.0)
    assert plan.path[-1] == Pose(4.0, 0.0)
    assert plan.duration_min == pytest.approx(4.0 / 60.0)
    assert sum(
        math.hypot(b.x - a.x, b.y - a.y)
        for a, b in zip(plan.path, plan.path[1:])
    ) == pytest.approx(4.0)
    assert plan.expanded_nodes > 0


def test_sipp_waits_for_dynamic_reservation_without_time_space_conflict() -> None:
    reservation = _crossing_reservation("B", 1.5 / 60.0, 2.5 / 60.0)

    plan = _plan(_planner(), Pose(0.0, 0.0), Pose(4.0, 0.0), (reservation,))

    assert plan is not None
    assert plan.duration_min > 4.0 / 60.0
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))
    assert any(
        (left.x, left.y) == (right.x, right.y)
        and right.time_min > left.time_min
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    ), "waiting must be an explicit dwell, not slower motion"
    assert all(
        right.time_min >= left.time_min
        for left, right in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )


def test_sipp_returns_none_when_start_has_no_safe_interval() -> None:
    reservation = MovementReservation(
        "B",
        0.0,
        1.0,
        (Pose(0.0, 0.0), Pose(0.0, 0.0)),
        0.5,
        "relocate",
        trajectory=(
            TimedPose(0.0, 0.0, 0.0, 0.0),
            TimedPose(0.0, 0.0, 0.0, 1.0),
        ),
    )

    assert _plan(
        _planner(max_time_min=0.1),
        Pose(0.0, 0.0),
        Pose(4.0, 0.0),
        (reservation,),
    ) is None


def test_sipp_honors_expansion_budget() -> None:
    assert _plan(
        _planner(max_expansions=1),
        Pose(0.0, 0.0),
        Pose(4.0, 0.0),
    ) is None


def test_prioritized_sipp_registers_previous_trajectory_for_next_aircraft() -> None:
    planner = _planner()
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(5.0, 0.0), 0.1, 1.0),
    )

    result = planner.plan_prioritized(requests)

    assert result is not None
    assert result.planner_name == "prioritized_sipp_grid"
    assert set(result.plans) == {"A", "B"}
    assert result.expanded_nodes > 0
    assert len(result.reservations) >= 2
    second = result.plans["B"]
    first_reservation = next(
        reservation
        for reservation in result.reservations
        if reservation.aircraft_id == "A" and reservation.purpose == "relocate"
    )
    assert second.trajectory.end_time_min > 0.0
    assert not timed_trajectory_conflicts(
        second.trajectory,
        0.1,
        (first_reservation,),
    )


def test_sipp_profile_loads_with_explicit_time_contract() -> None:
    config = load_scenario("configs/carrier_deck_v1_sipp.yaml")

    assert config.environment.motion_planner.planner_mode == "sipp_grid"
    assert config.environment.motion_planner.sipp_time_step_min == pytest.approx(0.1)
    assert config.environment.motion_planner.sipp_max_time_min == pytest.approx(240.0)
    assert config.environment.motion_planner.sipp_heuristic_weight == pytest.approx(1.5)
    environment = DeckOperationEnv(config)
    assert isinstance(environment.planner, CompositeMotionPlanner)


def test_sipp_profile_rejects_invalid_time_and_missing_envelope() -> None:
    config = load_scenario("configs/carrier_deck_v1_sipp.yaml")
    invalid_time = replace(
        config,
        environment=replace(
            config.environment,
            motion_planner=replace(
                config.environment.motion_planner,
                sipp_time_step_min=0.0,
            ),
        ),
    )
    with pytest.raises(ValueError, match="time parameters"):
        invalid_time.validate()

    missing_envelope = replace(
        config,
        environment=replace(
            config.environment,
            enforce_full_aircraft_envelope=False,
        ),
    )
    with pytest.raises(ValueError, match="enforce_full_aircraft_envelope"):
        missing_envelope.validate()


def test_sipp_environment_completes_generated_deck_episode() -> None:
    config = generate_scenario(
        load_scenario("configs/carrier_deck_v1_sipp.yaml"),
        seed=0,
        recovery_count=3,
        launch_count=1,
    )
    environment = DeckOperationEnv(config, seed=0)

    summary = _run_episode(environment, "heuristic", None, "cpu")

    assert summary["status"] == "complete"
    assert summary["aircraft"]
    assert summary["makespan_min"] > 0.0
    assert summary["hard_constraints"]["towing_uses_sipp_grid"] is True
    assert summary["hard_constraints"]["full_aircraft_swept_envelope_validation"] is True


def test_prioritized_sipp_respects_future_start_occupancy() -> None:
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(4.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(2.0, 0.0), Pose(2.0, 0.0), 0.1, 1.0, 10.0),
    )

    assert _planner().plan_prioritized(requests) is None


def test_prioritized_sipp_respects_goal_occupancy_after_arrival() -> None:
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(2.0, 0.0), 0.1, 1.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(2.0, 0.0), 0.1, 1.0, 10.0),
    )

    assert _planner().plan_prioritized(requests) is None


def test_sipp_delays_goal_connection_until_safe() -> None:
    reservation = MovementReservation(
        "B",
        3.0 / 60.0,
        4.0 / 60.0,
        (Pose(4.0, 0.0), Pose(4.0, 0.0)),
        0.1,
        "relocate",
        trajectory=(
            TimedPose(4.0, 0.0, 0.0, 3.0 / 60.0),
            TimedPose(4.0, 0.0, 0.0, 4.0 / 60.0),
        ),
    )

    plan = _plan(_planner(), Pose(0.0, 0.0), Pose(4.0, 0.0), (reservation,))

    assert plan is not None
    assert plan.trajectory.end_time_min > 4.0 / 60.0
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))


def test_sipp_does_not_append_duplicate_exact_goal_point() -> None:
    plan = _plan(_planner(), Pose(0.0, 0.0), Pose(4.0, 0.0))

    assert plan is not None
    points = plan.trajectory.points
    assert not any(
        (left.x, left.y, left.time_min) == (right.x, right.y, right.time_min)
        for left, right in zip(points, points[1:])
    )


def test_static_reservation_without_explicit_trajectory_covers_interval() -> None:
    reservation = MovementReservation(
        "B",
        0.0,
        1.0,
        (Pose(0.0, 0.0),),
        0.5,
        "relocate",
    )
    candidate = TimedTrajectory((
        TimedPose(0.0, 0.0, 0.0, 0.5),
        TimedPose(1.0, 0.0, 0.0, 1.0),
    ))

    assert timed_trajectory_conflicts(candidate, 0.5, (reservation,))


def test_sipp_enforces_initial_turn_constraint() -> None:
    planner = _planner()
    assert planner.plan_motion(
        Pose(0.0, 0.0, 180.0),
        Pose(4.0, 0.0, 0.0),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=30.0,
    ) is None


def test_sipp_profile_preserves_hybrid_for_forward_motion() -> None:
    config = load_scenario("configs/carrier_deck_v1_sipp.yaml")
    environment = DeckOperationEnv(config)
    start = config.ideal_recovery_pose
    primitive = config.environment.motion_planner.motion_primitive_length_m
    plan = environment.planner.plan_motion(
        start,
        Pose(start.x + 2 * primitive, start.y, start.heading_deg),
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.6,
        allow_reverse=False,
        max_turn_deg=60.0,
        wheelbase_m=5.3333333333,
    )

    assert plan is not None
    assert plan.planner_name == "hybrid_astar"


def test_legacy_summary_does_not_gain_sipp_fields() -> None:
    environment = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))

    summary = _run_episode(environment, "heuristic", None, "cpu")
    motion = summary["configured_parameters"]["environment"]["motion_planner"]

    assert "sipp_time_step_min" not in motion
    assert "sipp_max_time_min" not in motion
    assert "sipp_heuristic_weight" not in motion
    assert "sipp_rotation_speed_deg_s" not in motion


def test_prioritized_rejects_goal_occupancy_against_future_motion() -> None:
    requests = (
        MotionRequest("A", Pose(4.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0, 10.0 / 60.0),
        MotionRequest("B", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0),
    )

    assert _planner().plan_prioritized(requests) is None


def test_prioritized_result_contains_completed_start_occupancy() -> None:
    requests = (
        MotionRequest("A", Pose(0.0, 0.0), Pose(3.0, 0.0), 0.1, 1.0, 5.0 / 60.0),
        MotionRequest("B", Pose(4.0, 0.0), Pose(5.0, 0.0), 0.1, 1.0),
    )

    result = _planner().plan_prioritized(requests)

    assert result is not None
    assert any(
        reservation.aircraft_id == "A"
        and reservation.start_time == 0.0
        and reservation.end_time == 5.0 / 60.0
        and reservation.path[-1] == requests[0].start
        for reservation in result.reservations
    )


def test_sipp_exact_goal_heading_is_preserved_with_rotation_time() -> None:
    plan = _plan(_planner(), Pose(0.0, 0.0), Pose(4.0, 0.0, 90.0))

    assert plan is not None
    assert plan.path[-1].heading_deg == pytest.approx(90.0)
    assert plan.trajectory.end_time_min == pytest.approx(7.0 / 60.0)


def test_composite_recovery_event_pose_matches_validated_endpoint() -> None:
    config = generate_scenario(
        load_scenario("configs/carrier_deck_v1_sipp.yaml"),
        seed=0,
        recovery_count=3,
    )
    environment = DeckOperationEnv(config)
    aircraft_id = next(a for a in config.aircraft if a.recovery_order is not None).id
    action = None
    for _ in range(10):
        actions = environment.candidate_actions()
        action = next(
            (item for item in actions if item.kind == ActionKind.PARK and item.aircraft_id == aircraft_id),
            None,
        )
        if action is not None:
            break
        environment.step(actions[0])
    assert action is not None

    assert action is not None
    assert action.target_pose == action.path[-1]
    environment._start_parking(action)
    environment._advance_to_next_event()
    aircraft = environment.aircraft[aircraft_id]
    assert aircraft.pose == action.target_pose == action.path[-1]


def test_environment_retains_completed_goal_as_stationary_reservation() -> None:
    config = generate_scenario(
        load_scenario("configs/carrier_deck_v1_sipp.yaml"),
        seed=0,
        recovery_count=3,
    )
    environment = DeckOperationEnv(config)
    aircraft_id = next(a for a in config.aircraft if a.recovery_order is not None).id
    action = None
    for _ in range(10):
        actions = environment.candidate_actions()
        action = next(
            (item for item in actions if item.kind == ActionKind.PARK and item.aircraft_id == aircraft_id),
            None,
        )
        if action is not None:
            break
        environment.step(actions[0])
    assert action is not None

    environment._start_parking(action)
    assert any(
        reservation.aircraft_id == aircraft_id
        and reservation.path[-1] == action.path[-1]
        and reservation.end_time == config.max_time_min
        and reservation.purpose == "stationary"
        for reservation in environment.reservation_table.active()
    )

    environment._advance_to_next_event()

    assert any(
        reservation.aircraft_id == aircraft_id
        and reservation.path[-1] == action.path[-1]
        and reservation.end_time == config.max_time_min
        and reservation.purpose == "stationary"
        for reservation in environment.reservation_table.active()
    )


def test_validation_samples_include_reservation_time_boundaries() -> None:
    environment = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    path = (Pose(0.0, 0.0), Pose(1.0, 0.0))
    trajectory = (
        TimedPose(0.0, 0.0, 0.0, 0.0),
        TimedPose(1.0, 0.0, 0.0, 1.0),
    )

    samples = environment._trajectory_validation_samples(
        path,
        trajectory,
        start_time=0.0,
        end_time=1.0,
        time_boundaries=(0.5,),
    )

    assert any(time == 0.5 for _, time in samples)


def test_plan_motion_excludes_current_aircraft_old_reservations() -> None:
    config = generate_scenario(
        load_scenario("configs/carrier_deck_v1_sipp.yaml"),
        seed=0,
        recovery_count=3,
    )
    environment = DeckOperationEnv(config)
    aircraft_id = next(a for a in config.aircraft if a.recovery_order is not None).id

    class RecordingPlanner:
        def __init__(self) -> None:
            self.reservation_ids = set()

        def plan_motion(self, *args, **kwargs):
            self.reservation_ids = {
                reservation.aircraft_id
                for reservation in kwargs["dynamic_reservations"]
            }
            return None

    recorder = RecordingPlanner()
    environment.planner = recorder
    environment._plan_motion(
        aircraft_id,
        config.ideal_recovery_pose,
        next(iter(config.sites.values())).pose,
        clearance_m=0.5,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=35.0,
    )

    assert aircraft_id not in recorder.reservation_ids
