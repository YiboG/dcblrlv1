from __future__ import annotations

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.concurrency import (
    AircraftState,
    ConcurrencyChecker,
    MoveTrack,
    validate_planned_movements,
)
from deck_rl_v2.mission import PlannedMovement
from deck_rl_v2.two_phase import build_two_phase_mission, greedy_two_phase


def _movement(aircraft, kind, start, end, poses, length=20.0):
    return PlannedMovement(
        aircraft_id=aircraft,
        kind=kind,
        start_min=start,
        end_min=end,
        poses=tuple(poses),
        length_m=length,
        node_ids=("start", "goal"),
    )


def test_move_track_interpolates_by_arc_length() -> None:
    track = MoveTrack(
        "P01",
        "recovery",
        (Pose(0, 0, 0), Pose(10, 0, 0)),
        10.0,
        0.0,
        1.0,
    )

    middle = track.pose_at(0.5)
    assert middle.x == pytest.approx(5.0)
    assert middle.y == pytest.approx(0.0)
    assert middle.heading_deg == pytest.approx(0.0)
    assert track.pose_at(1.0).x == pytest.approx(10.0)


def test_validator_flags_same_time_crossing_and_accepts_separation(scenario_4) -> None:
    left = _movement(
        "P01", "recovery", 0.0, 1.0, (Pose(-10, 0, 0), Pose(10, 0, 0))
    )
    right = _movement(
        "P02", "launch", 0.0, 1.0, (Pose(0, -10, 90), Pose(0, 10, 90))
    )
    issues, checks = validate_planned_movements(
        scenario_4,
        {f"{item.kind}:{item.aircraft_id}": item for item in (left, right)},
    )
    assert issues
    assert checks[0]["min_distance_m"] < scenario_4.clearance_m

    shifted = _movement(
        "P02", "launch", 2.0, 3.0, (Pose(0, -10, 90), Pose(0, 10, 90))
    )
    issues, checks = validate_planned_movements(
        scenario_4,
        {f"{item.kind}:{item.aircraft_id}": item for item in (left, shifted)},
    )
    assert issues == []
    assert checks == []


def test_default_checks_catch_crossing_between_coarse_samples(scenario_4) -> None:
    """A short overlap can be clear at both ends and collide in between."""

    left = _movement(
        "P01", "launch", 0.0, 0.04,
        (Pose(-20, 0, 0), Pose(20, 0, 0)), length=40.0,
    )
    right = _movement(
        "P02", "relocate", 0.0, 0.04,
        (Pose(0, -20, 90), Pose(0, 20, 90)), length=40.0,
    )
    tracks = {
        (movement.kind, movement.aircraft_id): MoveTrack(
            movement.aircraft_id, movement.kind, movement.poses,
            movement.length_m, movement.start_min, movement.end_min,
        )
        for movement in (left, right)
    }
    states = {
        "P02": AircraftState(
            "P02", 0.0, right.poses[0],
            relocation_start_min=0.0, relocation_end_min=0.04,
            launch_pose=right.poses[-1],
        ),
    }
    candidate = tracks[("launch", "P01")]
    coarse = ConcurrencyChecker(scenario_4, tracks, states, limit=3, dt_min=0.05)
    assert coarse.check_candidate("P01", "launch", 0.0, 0.04, track=candidate).ok

    checker = ConcurrencyChecker(scenario_4, tracks, states, limit=3)
    conflict = checker.check_candidate("P01", "launch", 0.0, 0.04, track=candidate)
    assert not conflict.ok
    assert conflict.other == "P02"
    assert 0.0 < conflict.time_min < 0.04
    assert conflict.distance_m < scenario_4.clearance_m

    movements = {"launch:P01": left, "relocate:P02": right}
    coarse_issues, _ = validate_planned_movements(scenario_4, movements, dt_min=0.05)
    assert coarse_issues == []
    issues, checks = validate_planned_movements(scenario_4, movements)
    assert issues
    assert checks[0]["min_distance_m"] < scenario_4.clearance_m


def test_two_phase_plan_uses_concurrent_launch_movements(scenario_4) -> None:
    allocation = greedy_two_phase(scenario_4)
    plan = build_two_phase_mission(scenario_4, allocation)

    assert plan.valid
    assert plan.issues == ()
    movements = list(plan.movements.values())
    overlaps = 0
    for index, left in enumerate(movements):
        for right in movements[index + 1 :]:
            if left.aircraft_id == right.aircraft_id:
                continue
            start = max(left.start_min, right.start_min)
            end = min(left.end_min, right.end_min)
            if end > start + 1e-9:
                overlaps += 1
    assert overlaps > 0
