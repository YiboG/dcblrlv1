from __future__ import annotations

from dataclasses import replace
import math

import pytest

from deck_rl_v2.rl.four_stage_physics import (
    FourStagePhysicalPlanner,
    PlanningStatus,
    PhysicalPose,
    ReachabilityStatus,
    StationaryOccupancy,
    StaticObstacleSpec,
    body_polygon,
    planning_status_to_reachability,
)

from p2_physics_fixtures import move_request, physical_spec


def test_planning_statuses_keep_search_failure_separate_from_proof() -> None:
    assert {item.value for item in PlanningStatus} == {
        "SUCCESS",
        "NO_PATH",
        "PROVEN_INFEASIBLE",
        "TIMEOUT",
        "ERROR",
    }
    assert planning_status_to_reachability(PlanningStatus.SUCCESS) is ReachabilityStatus.SUCCESS
    assert planning_status_to_reachability(PlanningStatus.PROVEN_INFEASIBLE) is ReachabilityStatus.PROVEN_INFEASIBLE
    assert planning_status_to_reachability(PlanningStatus.NO_PATH) is ReachabilityStatus.UNKNOWN
    assert planning_status_to_reachability(PlanningStatus.TIMEOUT) is ReachabilityStatus.UNKNOWN
    assert planning_status_to_reachability(PlanningStatus.ERROR) is ReachabilityStatus.UNKNOWN


def test_recovery_result_has_exact_absolute_endpoints_and_monotone_time() -> None:
    planner = FourStagePhysicalPlanner(physical_spec())
    request = move_request(action_type="RECOVER", request_id="recover:A1")

    result = planner.plan(request)

    assert result.status is PlanningStatus.SUCCESS
    assert result.duration_min and result.duration_min > 0.0
    assert result.kinematic_profile_ids == ("taxi",)
    assert result.validation_id
    assert result.minimum_clearance_m is not None
    track = result.trajectories[0]
    assert track.start_pose == request.start_pose
    assert track.end_pose == request.goal_pose
    assert track.start_min == request.start_time_min
    assert track.end_min == pytest.approx(request.start_time_min + result.duration_min)
    assert all(left.time_min < right.time_min for left, right in zip(track.timed_poses, track.timed_poses[1:]))
    assert all(item.direction == 0 for item in track.timed_poses)
    assert result.reservations
    assert all(item.next_release_min == item.end_min for item in result.reservations)


def test_taxi_speed_acceleration_turn_radius_and_no_reverse_are_auditable() -> None:
    spec = physical_spec()
    result = FourStagePhysicalPlanner(spec).plan(
        move_request(goal=PhysicalPose(20.0, 10.0, math.pi / 2.0))
    )
    assert result.status is PlanningStatus.SUCCESS
    profile = spec.profile("taxi")
    track = result.trajectories[0]
    assert all(point.direction == 0 for point in track.timed_poses)
    assert max(point.speed_mps for point in track.timed_poses) <= profile.maximum_speed_mps + 1e-8
    for left, right in zip(track.timed_poses, track.timed_poses[1:]):
        elapsed_s = (right.time_min - left.time_min) * 60.0
        acceleration = abs(right.speed_mps - left.speed_mps) / elapsed_s
        assert acceleration <= profile.maximum_acceleration_mps2 + 1e-7
    assert all(
        abs(segment.curvature_per_m) <= 1.0 / profile.minimum_turn_radius_m + 1e-10
        for segment in track.segments
    )


def test_recovery_and_launch_reject_reverse_capable_profile() -> None:
    planner = FourStagePhysicalPlanner(physical_spec())
    result = planner.plan(
        move_request(
            action_type="LAUNCH",
            movement_mode="TAXI_FORWARD",
            kinematic_profile_id="tow-1",
        )
    )
    assert result.status is PlanningStatus.ERROR
    assert "forward-only" in result.reason

    taxi = planner.plan(
        move_request(
            action_type="MOVE",
            movement_mode="TAXI_FORWARD",
            kinematic_profile_id="tow-1",
        )
    )
    assert taxi.status is PlanningStatus.ERROR
    assert "forward-only" in taxi.reason


def test_zero_planning_budget_is_timeout_not_infeasibility() -> None:
    result = FourStagePhysicalPlanner(physical_spec(planning_budget_s=0.0)).plan(
        move_request()
    )
    assert result.status is PlanningStatus.TIMEOUT
    assert result.statistics.timed_out
    assert planning_status_to_reachability(result.status) is ReachabilityStatus.UNKNOWN
    assert not result.trajectories


def test_kinematic_profile_rejects_non_integer_frame_limit() -> None:
    with pytest.raises(ValueError, match="max_frames must be an integer"):
        replace(physical_spec().profile("taxi"), max_frames=2.5)


def test_static_cache_never_bypasses_execution_state_revalidation() -> None:
    planner = FourStagePhysicalPlanner(physical_spec())
    request = move_request()
    first = planner.plan(request)
    second = planner.plan(request)
    assert first.status is second.status is PlanningStatus.SUCCESS
    assert second.statistics.cache_hit

    stale = planner.revalidate(first, request, 2, "state-v2")
    assert stale.status is PlanningStatus.ERROR
    assert "stale" in stale.reason.lower()
    assert not stale.trajectories


def test_revalidation_preserves_the_exact_selected_alternative_path() -> None:
    planner = FourStagePhysicalPlanner(physical_spec())
    request = move_request(
        request_id="alternatives:A1",
        goal=PhysicalPose(20.0, 10.0, math.pi / 2.0),
    )
    candidates = planner.plan_candidates(request, limit=3)
    assert len(candidates) >= 2
    for selected in candidates:
        checked = planner.revalidate(
            selected,
            request,
            request.state_revision,
            request.state_fingerprint,
        )
        assert checked.status is PlanningStatus.SUCCESS
        assert checked.candidate_id == selected.candidate_id
        assert [item.fingerprint() for item in checked.trajectories] == [
            item.fingerprint() for item in selected.trajectories
        ]


def test_static_obstacle_and_stationary_aircraft_are_not_tunnelled_through() -> None:
    wall = StaticObstacleSpec(
        "wall",
        ((9.5, -30.0), (10.5, -30.0), (10.5, 30.0), (9.5, 30.0)),
    )
    blocked = FourStagePhysicalPlanner(physical_spec(obstacles=(wall,))).plan(
        move_request()
    )
    assert blocked.status is not PlanningStatus.SUCCESS

    spec = physical_spec()
    body = spec.aircraft_body("A2", "UNFOLDED")
    stationary = StationaryOccupancy("parked:A2", body, PhysicalPose(20.0, 0.0, 0.0))
    occupied_goal = FourStagePhysicalPlanner(spec).plan(
        move_request(stationary_occupancies=(stationary,))
    )
    assert occupied_goal.status is PlanningStatus.NO_PATH
    assert "permanent infeasibility is not proved" in occupied_goal.reason


def test_folded_unfolded_and_transition_outlines_are_distinct_and_conservative() -> None:
    spec = physical_spec()
    body = spec.aircraft_body("A1")
    pose = PhysicalPose(0.0, 0.0, 0.0)
    folded = body_polygon(body.for_wing("FOLDED"), pose)
    unfolded = body_polygon(body.for_wing("UNFOLDED"), pose)
    transition = body_polygon(body.for_wing("TRANSITION"), pose)

    assert folded.area < unfolded.area
    assert transition.covers(folded)
    assert transition.covers(unfolded)


def test_free_recovery_threshold_is_the_non_configurable_value_twelve() -> None:
    with pytest.raises(ValueError, match="hard threshold 12"):
        replace(physical_spec(), fixed_site_only_threshold=11)

