from __future__ import annotations

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.concurrency import MoveTrack, validate_planned_movements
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


def test_two_phase_plan_respects_concurrency_limit_for_geometry_selected_positions(scenario_4) -> None:
    allocation = greedy_two_phase(scenario_4)
    plan = build_two_phase_mission(scenario_4, allocation)

    assert plan.valid
    assert plan.issues == ()
    movements = list(plan.movements.values())
    # A geometry-selected plan may need no overlapping moves (or no towing
    # when a position supports both phases). Concurrent capacity is an upper
    # bound, not a requirement to overlap moves in this particular layout.
    events = []
    for move in movements:
        if move.end_min > move.start_min + 1e-9:
            events.extend(((move.start_min, 1), (move.end_min, -1)))
    peak = moving = 0
    for _, delta in sorted(events):
        moving += delta
        peak = max(peak, moving)
    assert peak <= scenario_4.max_concurrent_movements
    issues, _ = validate_planned_movements(scenario_4, plan.movements)
    assert issues == []
