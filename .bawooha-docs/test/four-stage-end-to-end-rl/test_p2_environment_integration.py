"""P2 physical candidates are authoritative inside the event environment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    AircraftSpec,
    ArrivalConfig,
    ArrivalMode,
    FourStageConfig,
    FourStageScenario,
    EventType,
    MotionMode,
    OperationSpec,
    RouteSpec,
    SiteSpec,
    Stage,
    StageRelationMode,
    StateChangeType,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode
from deck_rl_v2.rl.four_stage_policy import DeterministicFourStagePolicy
from deck_rl_v2.rl.four_stage_physics_audit import audit_four_stage_physics
from deck_rl_v2.rl.four_stage_physics import (
    PhysicalTrajectory,
    physical_fingerprint,
)

from p2_physics_fixtures import physical_spec
from scenario_fixtures import p1_lifecycle_scenario, single_aircraft_scenario


def physical_lifecycle_scenario():
    base = single_aircraft_scenario()
    # Replace the P1 aggregate tow intent by an autonomous physical request;
    # the dedicated towing tests exercise the full vehicle chain.
    routes = tuple(
        replace(
            item,
            motion_mode=type(item.motion_mode).TAXI_FORWARD,
            vehicle_id=None,
            vehicle_start_location_id=None,
            tow_subphases=(),
        )
        if item.origin_id == "R1" and item.destination_id == "P1"
        else item
        for item in base.routes
    )
    base = replace(base, routes=routes, vehicles=())
    model = physical_spec(
        aircraft_ids=("A1",),
        vehicle_ids=(),
        free_regions=(),
        free_sample_count=4,
        free_policy_limit=2,
    )
    return replace(base, physical_model=model)


def physical_threshold_scenario(count: int) -> FourStageScenario:
    aircraft_ids = tuple(f"A{index:02d}" for index in range(1, count + 1))
    model = physical_spec(
        aircraft_ids=aircraft_ids,
        vehicle_ids=(),
        free_sample_count=8,
        free_heading_count=8,
        free_policy_limit=4,
    )
    return FourStageScenario(
        config=FourStageConfig(
            scenario_identity=f"p2-threshold-{count}",
            recovery_order=aircraft_ids,
            launch_order=aircraft_ids,
            arrival=ArrivalConfig(
                ArrivalMode.FIXED,
                fixed_times_min=tuple((item, 0.0) for item in aircraft_ids),
            ),
            prelaunch_launch_mode=StageRelationMode.PER_AIRCRAFT_OVERLAP,
            max_time_min=100.0,
            failure_penalty=200.0,
        ),
        aircraft=tuple(
            AircraftSpec(item, require_warm_up_for_launch=False)
            for item in aircraft_ids
        ),
        sites=(
            SiteSpec(
                "R1",
                (Stage.RECOVERY, Stage.SUPPORT, Stage.PRELAUNCH),
                aircraft_ids,
            ),
        ),
        routes=(
            RouteSpec(
                "recover:A01:R1",
                "RECOVERY_ENTRY",
                "R1",
                MotionMode.TAXI_FORWARD,
                1.0,
                compatible_aircraft_ids=("A01",),
            ),
        ),
        physical_model=model,
    )


def physical_towing_scenario() -> FourStageScenario:
    base = p1_lifecycle_scenario()
    model = physical_spec(
        aircraft_ids=("A1",),
        vehicle_ids=("V1",),
        free_regions=(),
        free_sample_count=4,
        free_policy_limit=2,
    )
    model = replace(
        model,
        vehicle_bodies=(
            replace(model.vehicle_bodies[0], entity_id="TRACTOR_1"),
        ),
        vehicle_clear_location_ids=(("TRACTOR_1", "DEPOT"),),
    )
    return replace(base, physical_model=model)


def test_environment_executes_revalidated_physical_candidates_and_exports_audit():
    env = FourStageEventEnv(physical_lifecycle_scenario())
    first = next(
        item for item in env.candidate_actions() if item.action_type is ActionType.RECOVER
    )
    assert first.physical_candidate_id
    assert first.planning_result_status == "SUCCESS"
    assert first.target_pose_xyh is not None

    artifact = run_deterministic_episode(env, reset=False)
    assert artifact.success
    plan = env.export_plan()
    assert plan["movement_trajectories"]
    assert plan["physical_reservations"]
    assert plan["execution_revalidations"]
    assert all(
        row["continuous_trajectory_claim"]
        for row in plan["movement_routes"]
    )
    assert plan["business_audit_results"]["status"] == "PASS"
    assert plan["physical_audit_results"]["status"] == "PASS"


def test_environment_rejects_action_after_state_revision_changes():
    env = FourStageEventEnv(physical_lifecycle_scenario())
    stale = next(
        item for item in env.candidate_actions() if item.action_type is ActionType.RECOVER
    )
    env.step(stale)
    try:
        env.step(stale)
    except ValueError as error:
        assert "stale" in str(error) or "invalid" in str(error)
    else:  # pragma: no cover - safety assertion
        raise AssertionError("a candidate from the prior revision was accepted")


def test_physical_environment_fork_has_independent_planner_and_reservations():
    original = FourStageEventEnv(physical_lifecycle_scenario())
    action = next(
        item
        for item in original.candidate_actions()
        if item.action_type is ActionType.RECOVER
    )
    forked = original.fork()
    forked.step(action)

    assert original.time_min == 0.0
    assert original.observe().physical_state_revision == 0
    assert not original.observe().physical_trajectories
    assert forked.observe().physical_state_revision == 1
    assert forked.observe().physical_trajectories
    assert original._physical_planner is not forked._physical_planner


def test_environment_state_exposes_idle_engine_rear_zone_and_release_horizon():
    env = FourStageEventEnv(physical_lifecycle_scenario())
    recovery = next(
        item
        for item in env.candidate_actions()
        if item.action_type is ActionType.RECOVER
    )
    env.step(recovery)
    advance = next(
        item
        for item in env.candidate_actions()
        if item.action_type is ActionType.ADVANCE
    )
    env.step(advance)

    rear = [
        item
        for item in env.observe().physical_reservations
        if item.protection_type.value == "ENGINE_REAR_20M"
        and item.reservation_id.startswith("reservation:idle-engine:")
    ]
    assert len(rear) == 1
    assert rear[0].conflict_zone_ids
    assert rear[0].next_release_min == env.config.max_time_min


def test_environment_applies_twelve_aircraft_free_recovery_threshold():
    env = FourStageEventEnv(physical_threshold_scenario(12))
    recoveries = [
        item
        for item in env.candidate_actions()
        if item.action_type is ActionType.RECOVER
    ]
    assert recoveries
    assert not any(dict(item.attributes).get("free_recovery") for item in recoveries)


def test_environment_exposes_checked_free_actions_for_thirteen_aircraft():
    env = FourStageEventEnv(physical_threshold_scenario(13))
    free = [
        item
        for item in env.candidate_actions()
        if item.action_type is ActionType.RECOVER
        and dict(item.attributes).get("free_recovery")
    ]
    assert free
    assert all(item.physical_candidate_id for item in free)
    assert all(
        dict(item.attributes)["exit_reachability"]
        in {"SUCCESS", "UNKNOWN"}
        for item in free
    )
    frame = env.frame()
    assert frame.complete_legal_action_count >= len(frame.candidate_actions)


def test_physical_candidate_queries_are_idempotent_and_state_local():
    env = FourStageEventEnv(physical_threshold_scenario(13))
    first_actions = env.candidate_actions()
    first_state = env.observe()
    second_actions = env.candidate_actions()
    second_state = env.observe()

    assert [item.action_id for item in first_actions] == [
        item.action_id for item in second_actions
    ]
    assert first_state.fingerprint() == second_state.fingerprint()
    assert (
        first_state.candidate_generation_statistics
        == second_state.candidate_generation_statistics
    )


def test_free_recovery_point_allows_configured_recovery_safety_transition():
    base = physical_threshold_scenario(13)
    fold = OperationSpec(
        "A01:fold",
        "A01",
        Stage.RECOVERY,
        0.25,
        action_type=ActionType.CHANGE_STATE,
        eligible_site_ids=("R1",),
        state_change=StateChangeType.FOLD,
    )
    aircraft = (
        replace(base.aircraft[0], recovery_operation_ids=(fold.operation_id,)),
        *base.aircraft[1:],
    )
    config = replace(
        base.config,
        arrival=ArrivalConfig(
            ArrivalMode.MIN_INTERVAL,
            minimum_intervals_min=(1.0,) * 12,
        ),
    )
    env = FourStageEventEnv(
        replace(base, config=config, aircraft=aircraft, operations=(fold,))
    )
    recovery = next(
        item
        for item in env.candidate_actions()
        if item.action_type is ActionType.RECOVER
        and dict(item.attributes).get("free_recovery")
    )
    env.step(recovery)
    env.step(
        next(
            item
            for item in env.candidate_actions()
            if item.action_type is ActionType.ADVANCE
        )
    )
    fold_action = next(
        item
        for item in env.candidate_actions()
        if item.task_id == fold.operation_id
    )
    assert fold_action.target_location_id.startswith("FREE:")


def test_environment_persists_tow_phases_and_actual_vehicle_pose():
    env = FourStageEventEnv(physical_towing_scenario())
    policy = DeterministicFourStagePolicy()
    while not any(
        row["event_type"] == EventType.MOVEMENT_COMPLETED.value
        for row in env.export_event_table()
    ):
        env.step(policy.choose(env.candidate_actions()))

    plan = env.export_plan()
    assert [
        row["subphase"] for row in plan["tow_subphase_intervals"]
    ] == ["EMPTY_APPROACH", "ATTACH", "TOW", "DETACH"]
    assert all(row["trajectory_ids"] for row in plan["tow_subphase_intervals"])
    tow_route = next(
        row
        for row in plan["movement_routes"]
        if row["movement_mode"].startswith("TOW_TYPE")
    )
    assert tow_route["continuous_trajectory_claim"] is False
    assert tow_route["evidence"] == "p2_mixed_continuous_and_sampled_revalidation"
    vehicle = env.observe().vehicles[0]
    assert vehicle.location_id == "DEPOT"
    assert vehicle.pose_xyh is not None
    assert vehicle.pose_xyh == pytest.approx(
        env.scenario.physical_model.location_pose("DEPOT").as_xyh_deg(),
        abs=1e-8,
    )
    assert plan["physical_audit_results"]["status"] == "PASS"

    artifact = run_deterministic_episode(env, reset=False)
    assert artifact.success
    final_plan = env.export_plan()
    assert final_plan["business_audit_results"]["status"] == "PASS"
    assert final_plan["physical_audit_results"]["status"] == "PASS"

    tampered = deepcopy(final_plan)
    attach_id = next(
        row["trajectory_ids"][0]
        for row in tampered["tow_subphase_intervals"]
        if row["subphase"] == "ATTACH"
    )
    tampered["movement_trajectories"] = [
        row
        for row in tampered["movement_trajectories"]
        if row["trajectory_id"] != attach_id
    ]
    replay = audit_four_stage_physics(env.scenario, tampered)
    assert replay["status"] == "FAIL"
    assert "TOW_PHASE_TRAJECTORY" in {
        item["category"] for item in replay["issues"]
    }

    bad_speed = deepcopy(final_plan)
    vehicle_tow = next(
        row
        for row in bad_speed["movement_trajectories"]
        if row["motion_mode"].startswith("VEHICLE:TOW_TYPE")
    )
    for point in vehicle_tow["timed_poses"]:
        point["speed_mps"] = 0.1
    resigned = PhysicalTrajectory.from_dict(vehicle_tow)
    vehicle_tow["trajectory_sha256"] = physical_fingerprint(
        resigned.as_dict()
    )
    speed_audit = audit_four_stage_physics(env.scenario, bad_speed)
    assert "KINEMATICS_DISTANCE_SPEED" in {
        item["category"] for item in speed_audit["issues"]
    }

    bad_hitch = deepcopy(final_plan)
    vehicle_tow = next(
        row
        for row in bad_hitch["movement_trajectories"]
        if row["motion_mode"].startswith("VEHICLE:TOW_TYPE")
    )
    midpoint = vehicle_tow["timed_poses"][
        len(vehicle_tow["timed_poses"]) // 2
    ]
    midpoint["y_m"] += 5.0
    resigned = PhysicalTrajectory.from_dict(vehicle_tow)
    vehicle_tow["trajectory_sha256"] = physical_fingerprint(
        resigned.as_dict()
    )
    hitch_audit = audit_four_stage_physics(env.scenario, bad_hitch)
    assert "TOW_HITCH_TRANSFORM" in {
        item["category"] for item in hitch_audit["issues"]
    }
