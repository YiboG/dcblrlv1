from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from deck_rl_v2.rl.four_stage_audit import audit_four_stage_business
from deck_rl_v2.rl.four_stage_contracts import (
    AircraftSpec,
    ArrivalConfig,
    ArrivalMode,
    FourStageConfig,
    FourStageScenario,
    SiteSpec,
    Stage,
    StageRelationMode,
)
from deck_rl_v2.rl.four_stage_physics import (
    FourStagePhysicalPlanner,
    PhysicalTrajectory,
    PlanningStatus,
    physical_fingerprint,
)
from deck_rl_v2.rl.four_stage_physics_audit import audit_four_stage_physics

from p2_physics_fixtures import move_request, physical_spec


def _scenario_and_plan():
    spec = physical_spec(aircraft_ids=("A1",), vehicle_ids=())
    scenario = FourStageScenario(
        config=FourStageConfig(
            scenario_identity="p2-audit-minimal",
            recovery_order=("A1",),
            launch_order=("A1",),
            arrival=ArrivalConfig(
                ArrivalMode.FIXED,
                fixed_times_min=(("A1", 0.0),),
            ),
            prelaunch_launch_mode=StageRelationMode.PER_AIRCRAFT_OVERLAP,
            max_time_min=100.0,
            failure_penalty=200.0,
        ),
        aircraft=(AircraftSpec("A1", require_warm_up_for_launch=False),),
        sites=(
            SiteSpec(
                "R1",
                (Stage.RECOVERY, Stage.PRELAUNCH),
                ("A1",),
                pose_xyh=(20.0, 0.0, 0.0),
            ),
        ),
        physical_model=spec,
    )
    result = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id="recover:A1:R1",
            action_type="RECOVER",
            goal=spec.location_pose("R1"),
        )
    )
    assert result.status is PlanningStatus.SUCCESS, result.reason
    trajectory = result.trajectories[0]
    trajectory_row = {
        **trajectory.as_dict(),
        "activity_id": "activity:recover",
        "trajectory_sha256": physical_fingerprint(trajectory.as_dict()),
    }
    activity = {
        "activity_id": "activity:recover",
        "action_id": "recover:A1:R1",
        "action_type": "RECOVER",
        "aircraft_id": "A1",
        "origin_id": "RECOVERY_ENTRY",
        "destination_id": "R1",
        "movement_mode": "TAXI_FORWARD",
        "vehicle_id": None,
        "start_min": trajectory.start_min,
        "end_min": trajectory.end_min,
        "actual_end_min": trajectory.end_min,
        "status": "COMPLETED",
        "planning_status": "SUCCESS",
        "physical_candidate_id": result.candidate_id,
        "execution_validation_id": result.validation_id,
    }
    plan = {
        "movement_trajectories": [trajectory_row],
        "activity_intervals": [activity],
        "physical_reservations": [item.as_dict() for item in result.reservations],
        "site_intervals": [
            {
                "site_id": "R1",
                "aircraft_id": "A1",
                "start_min": trajectory.end_min,
                "end_min": trajectory.end_min + 1.0,
            }
        ],
        "vehicle_intervals": [],
        "state_transition_intervals": [],
        "engine_protection_intervals": [],
    }
    return scenario, plan


def _free_scenario_and_plan():
    aircraft_ids = tuple(f"A{index:02d}" for index in range(1, 14))
    spec = physical_spec(aircraft_ids=aircraft_ids, vehicle_ids=())
    scenario = FourStageScenario(
        config=FourStageConfig(
            scenario_identity="p2-audit-free",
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
            SiteSpec("R1", (Stage.SUPPORT,), aircraft_ids, pose_xyh=(20.0, 0.0, 0.0)),
        ),
        physical_model=spec,
    )
    result = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id="recover:A01:free",
            action_type="RECOVER",
            aircraft_id="A01",
            movement_mode="RECOVER",
            goal=spec.location_pose("R1"),
        )
    )
    assert result.status is PlanningStatus.SUCCESS
    track = result.trajectories[0]
    free_id = "FREE:A01:0001"
    row = {
        **track.as_dict(),
        "activity_id": "activity:free",
        "trajectory_sha256": physical_fingerprint(track.as_dict()),
    }
    activity = {
        "activity_id": "activity:free",
        "action_id": "recover:A01:free",
        "action_type": "RECOVER",
        "aircraft_id": "A01",
        "origin_id": "RECOVERY_ENTRY",
        "destination_id": free_id,
        "movement_mode": "TAXI_FORWARD",
        "vehicle_id": None,
        "start_min": track.start_min,
        "end_min": track.end_min,
        "actual_end_min": track.end_min,
        "status": "COMPLETED",
        "planning_status": "SUCCESS",
        "physical_candidate_id": result.candidate_id,
        "execution_validation_id": result.validation_id,
        "free_recovery": True,
        "free_exit_reachability": "UNKNOWN",
        "free_exit_reason": "bounded exit search not proved",
        "free_nearest_support_location_id": None,
    }
    plan = {
        "movement_trajectories": [row],
        "activity_intervals": [activity],
        "physical_reservations": [item.as_dict() for item in result.reservations],
        "dynamic_locations": {free_id: track.end_pose.as_xyh_deg()},
        "site_intervals": [
            {
                "site_id": free_id,
                "aircraft_id": "A01",
                "start_min": track.end_min,
                "end_min": track.end_min + 1.0,
            }
        ],
        "vehicle_intervals": [],
        "state_transition_intervals": [],
        "engine_protection_intervals": [],
    }
    return scenario, plan


def test_landed_physical_trajectory_is_independently_replayed() -> None:
    scenario, plan = _scenario_and_plan()
    audit = audit_four_stage_physics(scenario, plan)
    assert audit["status"] == "PASS", audit["issues"]
    assert audit["checks"]["trajectory_integrity"]
    assert audit["checks"]["static_geometry"]
    assert audit["checks"]["kinematics"]
    assert audit["checks"]["reservations"]
    assert audit["certification_boundary"]["continuous_certified"] is True


def test_physical_audit_rejects_tampered_persisted_trajectory() -> None:
    scenario, plan = _scenario_and_plan()
    tampered = deepcopy(plan)
    row = tampered["movement_trajectories"][0]
    row["timed_poses"][-1]["x_m"] += 0.5
    # Re-sign the altered payload to prove that the audit does not stop at a
    # persisted success flag or digest; it reconstructs the analytic path.
    altered = PhysicalTrajectory.from_dict(row)
    row["trajectory_sha256"] = physical_fingerprint(altered.as_dict())

    audit = audit_four_stage_physics(scenario, tampered)

    assert audit["status"] == "FAIL"
    categories = {item["category"] for item in audit["issues"]}
    assert "TRAJECTORY_DIGEST" not in categories
    assert "TRAJECTORY_ENDPOINT" in categories


def test_p1_business_audit_and_p2_physical_audit_remain_independent() -> None:
    scenario, plan = _scenario_and_plan()
    physical = audit_four_stage_physics(scenario, plan)
    business = audit_four_stage_business(scenario, plan)
    assert physical["status"] == "PASS"
    # This deliberately minimal physical replay is not a complete P1 episode;
    # the business auditor must not inherit the physical PASS label.
    assert business["status"] == "FAIL"


def test_physical_audit_rejects_resigned_zero_speed_motion() -> None:
    scenario, plan = _scenario_and_plan()
    tampered = deepcopy(plan)
    row = tampered["movement_trajectories"][0]
    for point in row["timed_poses"]:
        point["speed_mps"] = 0.0
    altered = PhysicalTrajectory.from_dict(row)
    row["trajectory_sha256"] = physical_fingerprint(altered.as_dict())

    audit = audit_four_stage_physics(scenario, tampered)
    assert audit["status"] == "FAIL"
    assert "KINEMATICS_DISTANCE_SPEED" in {
        item["category"] for item in audit["issues"]
    }


def test_physical_audit_rechecks_configured_recovery_start_pose() -> None:
    scenario, plan = _scenario_and_plan()
    changed_model = replace(
        scenario.physical_model,
        recovery_entry_pose=replace(
            scenario.physical_model.recovery_entry_pose,
            y_m=5.0,
        ),
    )
    changed = replace(scenario, physical_model=changed_model)

    audit = audit_four_stage_physics(changed, plan)
    assert audit["status"] == "FAIL"
    assert "RECOVERY_POSITION" in {
        item["category"] for item in audit["issues"]
    }


def test_physical_audit_requires_engine_rear_reservation() -> None:
    scenario, plan = _scenario_and_plan()
    tampered = deepcopy(plan)
    tampered["physical_reservations"] = [
        item
        for item in tampered["physical_reservations"]
        if item["protection_type"] != "ENGINE_REAR_20M"
    ]

    audit = audit_four_stage_physics(scenario, tampered)
    assert audit["status"] == "FAIL"
    assert "ENGINE_REAR_RESERVATION" in {
        item["category"] for item in audit["issues"]
    }


def test_physical_audit_rechecks_free_region_and_reserved_region() -> None:
    scenario, plan = _free_scenario_and_plan()
    assert audit_four_stage_physics(scenario, plan)["status"] == "PASS"

    blocked_model = replace(
        scenario.physical_model,
        reserved_regions=(
            ((17.0, -3.0), (23.0, -3.0), (23.0, 3.0), (17.0, 3.0)),
        ),
    )
    blocked = replace(scenario, physical_model=blocked_model)
    audit = audit_four_stage_physics(blocked, plan)
    assert audit["status"] == "FAIL"
    assert "FREE_RECOVERY_RESERVED_REGION" in {
        item["category"] for item in audit["issues"]
    }

