from __future__ import annotations

import pytest

from deck_rl_v2.allocator import AllocationResult
from deck_rl_v2.mission import MissionPlan, PlanBuildFailure, build_mission_plan
from deck_rl_v2.pipeline import _check_movement_endpoints


def test_plan_contains_recovery_and_launch_movements(plan_4, scenario_4) -> None:
    assert isinstance(plan_4, MissionPlan)
    assert plan_4.valid
    assert plan_4.issues == ()
    assert plan_4.makespan_min > 0.0

    for aircraft in scenario_4.fleet:
        assert plan_4.movement(aircraft.id, "recovery") is not None
        launch = plan_4.movement(aircraft.id, "launch")
        if aircraft.launch_required:
            assert launch is not None
            assert launch.runway_id
        else:
            assert launch is None


def test_movement_windows_do_not_overlap(plan_4) -> None:
    movements = list(plan_4.movements.values())
    for index, left in enumerate(movements):
        for right in movements[index + 1 :]:
            if left.aircraft_id == right.aircraft_id:
                continue
            assert left.end_min <= right.start_min + 1e-9 or right.end_min <= left.start_min + 1e-9


def test_movement_endpoints_match_keypoints_and_slots(plan_4, scenario_4) -> None:
    issues: list[str] = []
    _check_movement_endpoints(scenario_4, plan_4, issues)
    assert issues == []


def test_replay_keeps_support_parallelism(plan_4, scenario_4) -> None:
    aircraft = scenario_4.fleet[0]
    schedule = plan_4.schedule.schedules[aircraft.id]
    # P01 is recovered first, so no resource contention delays its own chain.
    assert schedule.support_end_min == pytest.approx(
        schedule.recovery_end_min + 14.0, abs=1e-6
    )


def test_launch_sequence_is_near_before_far(plan_4, scenario_4) -> None:
    occupancy = {
        row.slot_id: row.aircraft_id for row in plan_4.schedule.schedules.values()
    }
    for row in scenario_4.rows:
        sequence = [
            plan_4.schedule.schedules[occupancy[slot_id]]
            for slot_id in row.slot_ids
            if slot_id in occupancy
            and scenario_4.aircraft_by_id[occupancy[slot_id]].launch_required
        ]
        for near, far in zip(sequence, sequence[1:]):
            assert near.launch_end_min is not None
            assert far.launch_move_start_min is not None
            assert near.launch_end_min <= far.launch_move_start_min + 1e-6


def test_infeasible_allocation_returns_failure(scenario_4) -> None:
    allocation = AllocationResult(
        status="model_infeasible",
        assignments={},
        schedules={},
        makespan_min=None,
        objective=None,
        best_bound=None,
        solver="cp-sat:INFEASIBLE",
        wall_seconds=0.0,
        travel={},
    )

    result = build_mission_plan(scenario_4, allocation)

    assert isinstance(result, PlanBuildFailure)
    assert result.stage == "allocation"
