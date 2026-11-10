from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl.config import load_scenario
from deck_rl.domain import MovementReservation, Pose, TimedPose
from deck_rl.env import DeckOperationEnv
from deck_rl.planner import TimedTrajectory, timed_trajectory_conflicts
from deck_rl.rrt import CurveRRTMotionPlanner


def test_rrt_profile_builds_environment_with_both_curve_modes() -> None:
    config = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    environment = DeckOperationEnv(config, seed=11)
    start = config.ideal_recovery_pose
    forward_goal = Pose(start.x + 8.0, start.y, start.heading_deg)
    reverse_goal = Pose(start.x + 8.0, start.y, 60.0)

    forward = environment._plan_motion(
        "PROFILE_INIT",
        start,
        forward_goal,
        clearance_m=0.1,
        speed_mps=1.0,
        allow_reverse=False,
        max_turn_deg=config.recovery_max_turn_deg,
    )
    reverse = environment._plan_motion(
        "PROFILE_INIT",
        start,
        reverse_goal,
        clearance_m=0.1,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=config.tow_max_turn_deg,
    )

    assert isinstance(environment.planner, CurveRRTMotionPlanner)
    assert environment.planner.seed == 11
    assert forward is not None and forward.planner_name == "dubins_rrt"
    assert reverse is not None and reverse.planner_name == "reeds_shepp_rrt"
    assert forward.path[-1].x == pytest.approx(forward_goal.x)
    assert reverse.path[-1].x == pytest.approx(reverse_goal.x)


def test_environment_preserves_rrt_timed_trajectory_in_action() -> None:
    config = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    environment = DeckOperationEnv(config, seed=3)
    runtime = environment.aircraft["PROFILE_INIT"]
    runtime.state = runtime.state.WAITING_TO_PARK
    runtime.pose = config.ideal_recovery_pose
    site_id = next(iter(config.sites))

    action = environment._parking_action("PROFILE_INIT", site_id)

    assert action is not None
    assert len(action.trajectory) > 2
    assert action.trajectory[-1].x == pytest.approx(action.path[-1].x)
    assert action.trajectory[-1].y == pytest.approx(action.path[-1].y)


def test_environment_preserves_rrt_wait_against_recorded_blocker() -> None:
    base = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    probe = DeckOperationEnv(base, seed=5)
    probe_runtime = probe.aircraft["PROFILE_INIT"]
    probe_runtime.state = probe_runtime.state.WAITING_TO_PARK
    probe_runtime.pose = base.ideal_recovery_pose
    site_id = next(iter(base.sites))
    baseline = probe._parking_action("PROFILE_INIT", site_id)
    assert baseline is not None
    blocker_pose = baseline.path[len(baseline.path) // 2]
    blocker_definition = replace(base.aircraft[0], id="blocker", initial_pose=blocker_pose, initial_site=None)
    config = replace(base, aircraft=base.aircraft + (blocker_definition,))
    environment = DeckOperationEnv(config, seed=5)
    runtime = environment.aircraft["PROFILE_INIT"]
    runtime.state = runtime.state.WAITING_TO_PARK
    runtime.pose = config.ideal_recovery_pose
    blocker_runtime = environment.aircraft["blocker"]
    blocker_runtime.state = blocker_runtime.state.OFF_DECK
    blocker_runtime.pose = None
    blocker = MovementReservation(
        "blocker",
        0.0,
        baseline.duration_min * 0.7,
        (blocker_pose, blocker_pose),
        0.5 * config.aircraft_types["F35C"].width_m,
        "stationary",
        trajectory=(
            TimedPose(blocker_pose.x, blocker_pose.y, blocker_pose.heading_deg, 0.0),
            TimedPose(
                blocker_pose.x,
                blocker_pose.y,
                blocker_pose.heading_deg,
                baseline.duration_min * 0.7,
            ),
        ),
    )
    environment.reservation_table.reserve(blocker)

    action = environment._parking_action("PROFILE_INIT", site_id)

    assert action is not None
    assert action.trajectory
    assert not timed_trajectory_conflicts(
        TimedTrajectory(action.trajectory),
        0.5 * config.aircraft_types["F35C"].width_m,
        (blocker,),
    )


def test_reset_reseeds_rrt_planner() -> None:
    config = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    environment = DeckOperationEnv(config, seed=4)

    environment.reset(seed=99)

    assert environment.planner.seed == 99


def test_non_rrt_summary_does_not_expose_null_rrt_fields() -> None:
    config = load_scenario("configs/carrier_deck_v1_curvature.yaml")
    environment = DeckOperationEnv(config, seed=0)
    motion = environment.summary()["configured_parameters"]["environment"]["motion_planner"]

    assert not any(key.startswith("rrt_") for key in motion)


def test_rrt_requires_complete_curvature_vehicle_parameters() -> None:
    config = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    no_curve = replace(
        config,
        environment=replace(
            config.environment,
            motion_planner=replace(config.environment.motion_planner, curve_model=None),
        ),
    )
    zero_wheelbase = replace(
        config,
        aircraft_types={
            name: replace(value, wheelbase_m=0.0)
            for name, value in config.aircraft_types.items()
        },
    )
    invalid_steer = replace(config, recovery_max_turn_deg=90.0)
    invalid_time_step = replace(
        config,
        environment=replace(
            config.environment,
            motion_planner=replace(config.environment.motion_planner, sipp_time_step_min=0.0),
        ),
    )
    straight_staging = replace(
        config,
        recovery_initial_straight_m=12.0,
        launch_final_straight_m=20.0,
    )
    with pytest.raises(ValueError, match="curve_model"):
        no_curve.validate()
    with pytest.raises(ValueError, match="wheelbase"):
        zero_wheelbase.validate()
    with pytest.raises(ValueError, match="recovery_max_turn_deg"):
        invalid_steer.validate()
    with pytest.raises(ValueError, match="sipp_time_step_min"):
        invalid_time_step.validate()
    with pytest.raises(ValueError, match="straight"):
        straight_staging.validate()


def test_curvature_fixed_profile_allows_overflow_parking_zones() -> None:
    config = load_scenario("configs/ford_one_stop_curvature.yaml")

    assert config.environment.recovery_parking_zones == (
        "bow_recovery",
        "starboard_transition",
        "stern_transition",
    )
    assert config.environment.parking_reachability_check is True


def test_curvature_fixed_profile_rejects_unknown_parking_zone() -> None:
    config = load_scenario("configs/ford_one_stop_curvature.yaml")
    invalid = replace(
        config,
        environment=replace(
            config.environment,
            recovery_parking_zones=("bow_recovery", "unknown_zone"),
        ),
    )

    with pytest.raises(ValueError, match="recovery_parking_zones"):
        invalid.validate()


def test_rrt_profile_rejects_invalid_search_parameters() -> None:
    config = load_scenario("configs/carrier_deck_v1_rrt.yaml")
    invalid = replace(
        config,
        environment=replace(
            config.environment,
            motion_planner=replace(
                config.environment.motion_planner,
                rrt_max_iterations=0,
            ),
        ),
    )

    with pytest.raises(ValueError, match="rrt_max_iterations"):
        invalid.validate()
