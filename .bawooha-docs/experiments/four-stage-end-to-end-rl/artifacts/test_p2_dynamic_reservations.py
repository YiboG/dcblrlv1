from __future__ import annotations

import math

from deck_rl_v2.rl.four_stage_physics import (
    DynamicOccupancy,
    FourStagePhysicalPlanner,
    PlanningStatus,
    PhysicalPose,
    ProtectionType,
    StationaryOccupancy,
    rear_protection_polygon,
    reservation_zones,
    trajectories_conflict,
)

from p2_physics_fixtures import move_request, physical_spec


def _crossing_track():
    spec = physical_spec(
        deck=((-60.0, -60.0), (90.0, -60.0), (90.0, 60.0), (-60.0, 60.0))
    )
    result = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id="cross:B",
            aircraft_id="A2",
            start=PhysicalPose(10.0, -10.0, math.pi / 2.0),
            goal=PhysicalPose(10.0, 10.0, math.pi / 2.0),
            engine_state="RUNNING",
        )
    )
    assert result.status is PlanningStatus.SUCCESS, result.reason
    return spec, result.trajectories[0]


def test_simultaneous_crossing_tracks_conflict_but_time_offset_passes() -> None:
    spec, crossing = _crossing_track()
    body_b = spec.aircraft_body("A2", "UNFOLDED")
    occupancy = DynamicOccupancy("moving:A2", body_b, crossing)
    planner = FourStagePhysicalPlanner(spec)

    simultaneous = planner.plan(
        move_request(request_id="cross:A:same", dynamic_occupancies=(occupancy,))
    )
    assert simultaneous.status is PlanningStatus.NO_PATH
    assert "dynamic occupancy" in simultaneous.reason

    delayed = planner.plan(
        move_request(
            request_id="cross:A:late",
            start_time_min=crossing.end_min + 0.01,
            dynamic_occupancies=(occupancy,),
        )
    )
    assert delayed.status is PlanningStatus.SUCCESS, delayed.reason


def test_dynamic_collision_helper_recomputes_geometry_not_success_flags() -> None:
    spec, crossing = _crossing_track()
    straight = FourStagePhysicalPlanner(spec).plan(move_request()).trajectories[0]
    conflict, detail = trajectories_conflict(
        straight,
        spec.aircraft_body("A1", "UNFOLDED"),
        crossing,
        spec.aircraft_body("A2", "UNFOLDED"),
    )
    assert conflict
    assert "violation" in detail or "unresolved" in detail


def test_conflict_zone_reservations_are_derived_from_body_sweeps() -> None:
    spec = physical_spec()
    result = FourStagePhysicalPlanner(spec).plan(move_request())
    assert result.status is PlanningStatus.SUCCESS
    track = result.trajectories[0]
    motion = next(
        item for item in result.reservations if item.protection_type is ProtectionType.MOTION
    )
    expected = reservation_zones(
        track,
        spec.aircraft_body("A1", "UNFOLDED"),
        spec,
    )
    assert motion.conflict_zone_ids == expected
    assert len(expected) >= 4
    assert motion.start_min == track.start_min
    assert motion.next_release_min == track.end_min


def test_running_engine_adds_moving_rear_20m_reservation_and_off_releases_it() -> None:
    spec = physical_spec()
    planner = FourStagePhysicalPlanner(spec)
    running = planner.plan(move_request(engine_state="RUNNING"))
    off = planner.plan(move_request(request_id="off", engine_state="OFF"))

    assert running.status is PlanningStatus.SUCCESS
    assert any(
        item.protection_type is ProtectionType.ENGINE_REAR_20M
        for item in running.reservations
    )
    # After shutdown the protection window is released, but autonomous taxi is
    # independently illegal because its engine is no longer running.
    assert off.status is PlanningStatus.ERROR
    assert "running engine" in off.reason
    assert not off.reservations


def test_rear_20m_region_moves_and_rotates_with_actual_pose() -> None:
    body = physical_spec().aircraft_body("A1", "UNFOLDED")
    at_zero = rear_protection_polygon(body, PhysicalPose(10.0, 10.0, 0.0), 20.0)
    turned = rear_protection_polygon(
        body,
        PhysicalPose(10.0, 10.0, math.pi / 2.0),
        20.0,
    )
    assert at_zero.area == turned.area
    assert at_zero.bounds != turned.bounds
    # The zone lies behind the local tail, not at a fixed world location.
    assert at_zero.bounds[0] < 10.0
    assert turned.bounds[1] < 10.0


def test_running_stationary_engine_rear_zone_blocks_an_otherwise_clear_taxi() -> None:
    spec = physical_spec()
    planner = FourStagePhysicalPlanner(spec)
    parked_body = spec.aircraft_body("A2", "UNFOLDED")
    parked_pose = PhysicalPose(30.0, 0.0, 0.0)

    body_only = StationaryOccupancy(
        "parked:A2",
        parked_body,
        parked_pose,
        ProtectionType.MOTION,
    )
    rear_zone = StationaryOccupancy(
        "engine-rear:A2",
        parked_body,
        parked_pose,
        ProtectionType.ENGINE_REAR_20M,
    )
    without_engine_zone = planner.plan(
        move_request(
            request_id="rear:body-only",
            engine_state="RUNNING",
            stationary_occupancies=(body_only,),
        )
    )
    with_engine_zone = planner.plan(
        move_request(
            request_id="rear:protected",
            engine_state="RUNNING",
            stationary_occupancies=(rear_zone,),
        )
    )
    assert without_engine_zone.status is PlanningStatus.SUCCESS
    assert with_engine_zone.status is not PlanningStatus.SUCCESS


def test_moving_engine_rear_zone_is_checked_as_a_dynamic_occupancy() -> None:
    large_deck = ((-60.0, -60.0), (90.0, -60.0), (90.0, 60.0), (-60.0, 60.0))
    spec = physical_spec(deck=large_deck)
    crossing = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id="rear:moving-source",
            aircraft_id="A2",
            start=PhysicalPose(10.0, -10.0, math.pi / 2.0),
            goal=PhysicalPose(10.0, 10.0, math.pi / 2.0),
            engine_state="RUNNING",
        )
    )
    assert crossing.status is PlanningStatus.SUCCESS, crossing.reason
    protected = DynamicOccupancy(
        "moving-rear:A2",
        spec.aircraft_body("A2", "UNFOLDED"),
        crossing.trajectories[0],
        ProtectionType.ENGINE_REAR_20M,
    )
    blocked = FourStagePhysicalPlanner(spec).plan(
        move_request(
            request_id="rear:crossing-target",
            engine_state="RUNNING",
            dynamic_occupancies=(protected,),
        )
    )
    assert blocked.status is PlanningStatus.NO_PATH
    assert "dynamic occupancy" in blocked.reason

