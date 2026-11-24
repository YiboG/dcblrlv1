"""Compact metre/second/radian fixtures for the P2 physical layer."""

from __future__ import annotations

import math

from deck_rl_v2.rl.four_stage_physics import (
    KinematicProfile,
    LocationPose,
    PhysicalMoveRequest,
    PhysicalPlanningSpec,
    PhysicalPose,
    RigidBodySpec,
    StaticObstacleSpec,
)


def rectangle(length: float, width: float) -> tuple[tuple[float, float], ...]:
    return (
        (-length / 2.0, -width / 2.0),
        (length / 2.0, -width / 2.0),
        (length / 2.0, width / 2.0),
        (-length / 2.0, width / 2.0),
    )


def physical_spec(
    *,
    aircraft_ids: tuple[str, ...] = ("A1", "A2"),
    vehicle_ids: tuple[str, ...] = ("V1", "V2"),
    obstacles: tuple[StaticObstacleSpec, ...] = (),
    deck: tuple[tuple[float, float], ...] = (
        (-30.0, -30.0),
        (90.0, -30.0),
        (90.0, 30.0),
        (-30.0, 30.0),
    ),
    free_regions: tuple[tuple[tuple[float, float], ...], ...] = (
        ((8.0, -16.0), (34.0, -16.0), (34.0, 16.0), (8.0, 16.0)),
    ),
    reserved_regions: tuple[tuple[tuple[float, float], ...], ...] = (),
    planning_budget_s: float = 2.0,
    free_sample_count: int = 24,
    free_heading_count: int = 8,
    free_policy_limit: int = 8,
) -> PhysicalPlanningSpec:
    unfolded = rectangle(4.0, 4.0)
    folded = rectangle(4.0, 1.6)
    transition = rectangle(4.0, 4.0)
    aircraft = tuple(
        RigidBodySpec(
            aircraft_id,
            unfolded,
            folded_outline_xy_m=folded,
            unfolded_outline_xy_m=unfolded,
            transition_outline_xy_m=transition,
        )
        for aircraft_id in aircraft_ids
    )
    declared_vehicle_bodies = {
        "V1": RigidBodySpec("V1", rectangle(2.0, 1.2)),
        "V2": RigidBodySpec("V2", rectangle(3.0, 1.6)),
    }
    vehicle_bodies = tuple(declared_vehicle_bodies[item] for item in vehicle_ids)
    profiles = (
        KinematicProfile("taxi", 0.0, 5.0, 1.0, 3.0, False, 0.25),
        KinematicProfile("tow-1", 0.0, 2.0, 0.8, 2.0, True, 0.25),
        KinematicProfile("tow-2", 0.0, 1.2, 0.4, 5.0, True, 0.25),
        KinematicProfile("vehicle-1", 0.0, 3.0, 1.2, 1.5, True, 0.25),
        KinematicProfile("vehicle-2", 0.0, 2.0, 0.6, 3.5, True, 0.25),
    )
    locations = (
        LocationPose("R1", PhysicalPose(20.0, 0.0, 0.0)),
        LocationPose("R2", PhysicalPose(20.0, 12.0, 0.0)),
        LocationPose("P1", PhysicalPose(42.0, 0.0, 0.0)),
        LocationPose("P2", PhysicalPose(42.0, 12.0, 0.0)),
        LocationPose("DEPOT", PhysicalPose(0.0, -12.0, 0.0)),
    )
    return PhysicalPlanningSpec(
        model_id="p2-test-model",
        deck_polygon_xy_m=deck,
        aircraft_bodies=aircraft,
        vehicle_bodies=vehicle_bodies,
        location_poses=locations,
        kinematic_profiles=profiles,
        mode_profile_ids=(
            ("RECOVER", "taxi"),
            ("LAUNCH", "taxi"),
            ("TAXI_FORWARD", "taxi"),
            ("TOW_TYPE_1", "tow-1"),
            ("TOW_TYPE_2", "tow-2"),
            ("VEHICLE:TOW_TYPE_1", "vehicle-1"),
            ("VEHICLE:TOW_TYPE_2", "vehicle-2"),
        ),
        recovery_entry_pose=PhysicalPose(0.0, 0.0, 0.0),
        launch_exit_pose=PhysicalPose(65.0, 0.0, 0.0),
        vehicle_clear_location_ids=tuple(
            (vehicle_id, "DEPOT") for vehicle_id in vehicle_ids
        ),
        static_obstacles=obstacles,
        free_recovery_regions=free_regions,
        reserved_regions=reserved_regions,
        clearance_m=0.0,
        rear_clearance_m=20.0,
        conflict_zone_size_m=5.0,
        free_sample_count=free_sample_count,
        free_heading_count=free_heading_count,
        free_policy_candidate_limit=free_policy_limit,
        paths_per_goal=3,
        planner_time_limit_s=planning_budget_s,
        planner_max_expansions=4_000,
        planner_resolution_m=1.0,
        planner_heading_resolution_rad=math.pi / 12.0,
        planner_primitive_length_m=2.0,
    )


def move_request(
    *,
    request_id: str = "move:A1:R1",
    action_type: str = "MOVE",
    aircraft_id: str = "A1",
    movement_mode: str = "TAXI_FORWARD",
    start: PhysicalPose = PhysicalPose(0.0, 0.0, 0.0),
    goal: PhysicalPose = PhysicalPose(20.0, 0.0, 0.0),
    start_time_min: float = 0.0,
    wing_state: str = "UNFOLDED",
    engine_state: str = "RUNNING",
    revision: int = 1,
    fingerprint: str = "state-v1",
    **kwargs,
) -> PhysicalMoveRequest:
    return PhysicalMoveRequest(
        request_id,
        action_type,
        aircraft_id,
        movement_mode,
        start,
        goal,
        start_time_min,
        wing_state,
        engine_state,
        revision,
        fingerprint,
        **kwargs,
    )

