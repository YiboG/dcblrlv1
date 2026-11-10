"""Catapult queues, take-off corridors and the movement concurrency cap."""

from __future__ import annotations

import math

from deck_rl.domain import Pose
from deck_rl_v2.concurrency import (
    AircraftState,
    Conflict,
    ConcurrencyChecker,
    MoveTrack,
    cumulative_distances,
)
from deck_rl_v2.path_network import build_takeoff_track
from deck_rl_v2.two_phase import build_two_phase_mission, greedy_two_phase


def _takeoff_track(scenario, runway_id: str) -> MoveTrack:
    runway = next(item for item in scenario.runways if item.id == runway_id)
    poses = tuple(build_takeoff_track(runway)[0])
    return MoveTrack(
        "P02", "takeoff", poses, cumulative_distances(poses)[-1], 0.0,
        runway.launch_duration_min,
    )


def _parked_state(scenario, aircraft_id: str, pose: Pose) -> AircraftState:
    return AircraftState(
        aircraft_id=aircraft_id,
        recovery_end_min=0.0,
        recovery_pose=pose,
    )


def test_takeoff_corridor_hits_a_parked_aircraft(scenario_4) -> None:
    """A parked aircraft inside the 200 m roll/climb corridor is a conflict."""

    runway = next(item for item in scenario_4.runways if item.id == "CAT1")
    track = _takeoff_track(scenario_4, "CAT1")
    theta = math.radians(runway.heading_deg)
    blocking = Pose(
        runway.entry_pose.x + 15 * math.cos(theta),
        runway.entry_pose.y + 15 * math.sin(theta),
        runway.heading_deg,
    )
    clear = Pose(
        runway.entry_pose.x + 15 * math.cos(theta),
        runway.entry_pose.y + 15 * math.sin(theta) + 40.0,
        runway.heading_deg,
    )
    states = {
        "P01": _parked_state(scenario_4, "P01", blocking),
        "P02": _parked_state(scenario_4, "P02", Pose(0, 0, 0)),
    }
    checker = ConcurrencyChecker(
        scenario_4, {}, states, limit=3, dt_min=0.01
    )
    conflict = checker.check_candidate("P02", "takeoff", 0.0, 1.0, track=track)
    assert not conflict.ok
    assert conflict.other == "P01"
    assert conflict.distance_m is not None
    assert conflict.distance_m < scenario_4.clearance_m

    states["P01"] = _parked_state(scenario_4, "P01", clear)
    checker = ConcurrencyChecker(
        scenario_4, {}, states, limit=3, dt_min=0.01
    )
    assert checker.check_candidate("P02", "takeoff", 0.0, 1.0, track=track).ok


def test_conflict_ok_rejects_a_broken_concurrency_cap() -> None:
    over = Conflict(None, 1.0, None, None, 2.0, 4, over_limit=True)
    assert not over.ok
    within = Conflict(None, 1.0, None, None, None, 3)
    assert within.ok


def test_two_phase_plan_uses_more_than_one_catapult(scenario_4) -> None:
    plan = build_two_phase_mission(scenario_4, greedy_two_phase(scenario_4))
    rows = [
        row
        for row in plan.schedule.schedules.values()
        if row.launch_start_min is not None
    ]
    runways = {row.runway_id for row in rows}
    assert len(runways) >= 2

    parallel_elsewhere = False
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if left.runway_id == right.runway_id:
                # One take-off at a time per catapult.
                assert (
                    right.launch_start_min >= left.launch_end_min - 1e-6
                    or left.launch_start_min >= right.launch_end_min - 1e-6
                )
            elif (
                min(left.launch_end_min, right.launch_end_min)
                > max(left.launch_start_min, right.launch_start_min) + 1e-9
            ):
                parallel_elsewhere = True
    assert parallel_elsewhere


def test_two_phase_plan_respects_the_movement_cap(scenario_4) -> None:
    plan = build_two_phase_mission(scenario_4, greedy_two_phase(scenario_4))
    intervals = []
    for aircraft_id, row in plan.schedule.schedules.items():
        if row.relocation_start_min is not None:
            intervals.append((row.relocation_start_min, row.relocation_end_min))
        if row.launch_move_start_min is not None:
            intervals.append((row.launch_move_start_min, row.launch_move_end_min))
    limit = scenario_4.max_concurrent_movements
    end = max(item[1] for item in intervals)
    time_min = 0.0
    peak = 0
    while time_min <= end:
        active = sum(
            1 for start, stop in intervals if start <= time_min < stop
        )
        peak = max(peak, active)
        time_min += 0.01
    assert peak <= limit
