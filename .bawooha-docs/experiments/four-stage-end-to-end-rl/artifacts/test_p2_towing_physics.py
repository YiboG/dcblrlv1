from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_physics import (
    FourStagePhysicalPlanner,
    PlanningStatus,
    PhysicalPose,
)

from p2_physics_fixtures import move_request, physical_spec


def _tow(mode: str, vehicle_id: str):
    spec = physical_spec(aircraft_ids=("A1",))
    result = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id=f"tow:{mode}",
            action_type="MOVE",
            movement_mode=mode,
            start=PhysicalPose(20.0, 0.0, 0.0),
            goal=PhysicalPose(42.0, 0.0, 0.0),
            wing_state="FOLDED",
            engine_state="OFF",
            vehicle_id=vehicle_id,
            vehicle_start_pose=PhysicalPose(0.0, -12.0, 0.0),
            attach_duration_min=0.25,
            detach_duration_min=0.25,
        )
    )
    assert result.status is PlanningStatus.SUCCESS, result.reason
    return spec, result


def test_two_tow_types_bind_different_aircraft_and_vehicle_dynamics() -> None:
    _spec1, tow1 = _tow("TOW_TYPE_1", "V1")
    _spec2, tow2 = _tow("TOW_TYPE_2", "V2")

    assert tow1.kinematic_profile_ids == ("tow-1", "vehicle-1")
    assert tow2.kinematic_profile_ids == ("tow-2", "vehicle-2")
    assert tow1.duration_min != pytest.approx(tow2.duration_min)
    assert tow1.path_length_m and tow2.path_length_m


def test_tow_chain_exports_real_empty_joint_and_stationary_phase_trajectories() -> None:
    _spec, result = _tow("TOW_TYPE_1", "V1")
    phases = {item.phase: item for item in result.tow_phases}
    tracks = {item.trajectory_id: item for item in result.trajectories}

    assert tuple(item.phase for item in result.tow_phases) == (
        "EMPTY_APPROACH",
        "ATTACH",
        "TOW",
        "DETACH",
    )
    empty = tracks[phases["EMPTY_APPROACH"].trajectory_ids[0]]
    assert empty.entity_kind == "VEHICLE"
    assert empty.path_length_m > 0.0
    assert empty.start_pose == PhysicalPose(0.0, -12.0, 0.0)

    tow_ids = phases["TOW"].trajectory_ids
    assert len(tow_ids) == 2
    tow_tracks = [tracks[item] for item in tow_ids]
    assert {item.entity_kind for item in tow_tracks} == {"AIRCRAFT", "VEHICLE"}
    assert tow_tracks[0].start_min == pytest.approx(tow_tracks[1].start_min)
    assert tow_tracks[0].end_min == pytest.approx(tow_tracks[1].end_min)

    attach = tracks[phases["ATTACH"].trajectory_ids[0]]
    detach = tracks[phases["DETACH"].trajectory_ids[0]]
    assert attach.path_length_m == 0.0
    assert detach.path_length_m == 0.0
    assert attach.end_min - attach.start_min == pytest.approx(0.25)
    assert detach.end_min - detach.start_min == pytest.approx(0.25)


def test_vehicle_final_pose_follows_detach_with_a_real_clear_trajectory() -> None:
    spec, result = _tow("TOW_TYPE_2", "V2")
    phases = {item.phase: item for item in result.tow_phases}
    tracks = {item.trajectory_id: item for item in result.trajectories}
    vehicle_tow = next(
        tracks[item]
        for item in phases["TOW"].trajectory_ids
        if tracks[item].entity_kind == "VEHICLE"
    )
    detach = tracks[phases["DETACH"].trajectory_ids[0]]

    assert detach.start_pose == vehicle_tow.end_pose
    assert detach.end_pose == vehicle_tow.end_pose
    assert phases["DETACH"].destination_pose == detach.end_pose
    assert detach.end_pose != PhysicalPose(42.0, 0.0, 0.0)
    clear = next(
        item
        for item in result.trajectories
        if "POST_DETACH_CLEAR" in item.motion_mode
    )
    assert clear.start_pose == detach.end_pose
    expected = spec.location_pose("DEPOT")
    assert clear.end_pose.x_m == pytest.approx(expected.x_m, abs=1e-8)
    assert clear.end_pose.y_m == pytest.approx(expected.y_m, abs=1e-8)
    assert clear.end_pose.heading_rad == pytest.approx(
        expected.heading_rad, abs=1e-8
    )
    assert result.duration_min == pytest.approx(
        clear.end_min - result.trajectories[0].start_min
    )


def test_attached_vehicle_must_satisfy_its_own_speed_and_turning_profile() -> None:
    spec = physical_spec(aircraft_ids=("A1",))
    profiles = tuple(
        replace(
            item,
            maximum_speed_mps=0.3,
            maximum_acceleration_mps2=0.1,
            minimum_turn_radius_m=20.0,
        )
        if item.profile_id == "vehicle-1"
        else item
        for item in spec.kinematic_profiles
    )
    strict = replace(spec, kinematic_profiles=profiles)
    result = FourStagePhysicalPlanner(strict).plan(
        move_request(
            request_id="tow:strict-vehicle",
            action_type="MOVE",
            movement_mode="TOW_TYPE_1",
            start=PhysicalPose(20.0, 0.0, 0.0),
            goal=PhysicalPose(42.0, 0.0, 0.0),
            wing_state="FOLDED",
            engine_state="OFF",
            vehicle_id="V1",
            vehicle_start_pose=PhysicalPose(0.0, -12.0, 0.0),
            attach_duration_min=0.25,
            detach_duration_min=0.25,
        )
    )
    assert result.status is PlanningStatus.NO_PATH
    assert "vehicle" in result.reason

    minimum_profiles = tuple(
        replace(
            item,
            minimum_speed_mps=2.5,
            maximum_speed_mps=3.0,
        )
        if item.profile_id == "vehicle-1"
        else item
        for item in spec.kinematic_profiles
    )
    minimum = replace(spec, kinematic_profiles=minimum_profiles)
    too_slow = FourStagePhysicalPlanner(minimum).plan(
        move_request(
            request_id="tow:vehicle-minimum",
            action_type="MOVE",
            movement_mode="TOW_TYPE_1",
            start=PhysicalPose(20.0, 0.0, 0.0),
            goal=PhysicalPose(42.0, 0.0, 0.0),
            wing_state="FOLDED",
            engine_state="OFF",
            vehicle_id="V1",
            vehicle_start_pose=PhysicalPose(0.0, -12.0, 0.0),
            attach_duration_min=0.25,
            detach_duration_min=0.25,
        )
    )
    assert too_slow.status is PlanningStatus.NO_PATH
    assert "minimum cruise speed" in too_slow.reason

