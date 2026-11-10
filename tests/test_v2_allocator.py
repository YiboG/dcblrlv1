from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.allocator import (
    _build_travel,
    _solve_once,
    TravelOption,
    allocate_layout,
    greedy_allocate,
    schedule_support_tasks,
)


def _row_prefix_ok(scenario, assignments: dict[str, str]) -> bool:
    """Launch aircraft must occupy a near prefix of every row."""

    occupancy = {slot_id: aircraft_id for aircraft_id, slot_id in assignments.items()}
    for row in scenario.rows:
        flags = []
        for slot_id in row.slot_ids:
            aircraft_id = occupancy.get(slot_id)
            if aircraft_id is None:
                continue
            flags.append(scenario.aircraft_by_id[aircraft_id].launch_required)
        seen_non_launch = False
        for flag in flags:
            if not flag:
                seen_non_launch = True
            elif seen_non_launch:
                return False
    return True


def _recovery_order_ok(scenario, schedules: dict) -> bool:
    occupancy = {row.slot_id: row.aircraft_id for row in schedules.values()}
    for row in scenario.rows:
        occupied = [slot_id for slot_id in row.slot_ids if slot_id in occupancy]
        for near_slot, far_slot in zip(occupied, occupied[1:]):
            near = schedules[occupancy[near_slot]]
            far = schedules[occupancy[far_slot]]
            if far.recovery_end_min > near.recovery_start_min + 1e-6:
                return False
    return True


def _launch_order_ok(scenario, schedules: dict) -> bool:
    occupancy = {row.slot_id: row.aircraft_id for row in schedules.values()}
    for row in scenario.rows:
        sequence = [
            schedules[occupancy[slot_id]]
            for slot_id in row.slot_ids
            if slot_id in occupancy
            and scenario.aircraft_by_id[occupancy[slot_id]].launch_required
        ]
        for near, far in zip(sequence, sequence[1:]):
            if near.launch_end_min is None or far.launch_move_start_min is None:
                return False
            if near.launch_end_min > far.launch_move_start_min + 1e-6:
                return False
    return True


def test_greedy_incumbent_places_every_aircraft(scenario_4) -> None:
    travel = _build_travel(scenario_4, set())
    result = greedy_allocate(scenario_4, travel)

    assert result.feasible
    assert set(result.assignments) == {aircraft.id for aircraft in scenario_4.fleet}
    assert len(set(result.assignments.values())) == len(result.assignments)
    assert _row_prefix_ok(scenario_4, result.assignments)
    assert _recovery_order_ok(scenario_4, result.schedules)
    assert _launch_order_ok(scenario_4, result.schedules)


def test_cp_sat_four_aircraft_is_optimal(allocation_4, scenario_4) -> None:
    assert allocation_4.status == "optimal"
    assert allocation_4.feasible
    assert 20.0 < allocation_4.makespan_min < 40.0
    assert allocation_4.objective == pytest.approx(allocation_4.best_bound)
    assert len(set(allocation_4.assignments.values())) == 4
    assert _row_prefix_ok(scenario_4, allocation_4.assignments)
    assert _recovery_order_ok(scenario_4, allocation_4.schedules)
    assert _launch_order_ok(scenario_4, allocation_4.schedules)


def test_schedules_respect_task_precedence(allocation_4, scenario_4) -> None:
    for aircraft_id, schedule in allocation_4.schedules.items():
        aircraft = scenario_4.aircraft_by_id[aircraft_id]
        assert schedule.recovery_end_min <= schedule.support_end_min + 1e-9
        for task in aircraft.tasks:
            assert schedule.task_starts[task] >= schedule.recovery_end_min - 1e-9
            for predecessor in scenario_4.task_rules.predecessors(task, aircraft.tasks):
                assert schedule.task_starts[task] >= schedule.task_ends[predecessor] - 1e-9
        if aircraft.launch_required:
            assert schedule.launch_start_min is not None
            assert schedule.launch_move_end_min is not None
            assert schedule.support_end_min <= schedule.launch_start_min + 1e-9
            assert schedule.launch_end_min == pytest.approx(schedule.finish_min)
        else:
            assert schedule.finish_min == pytest.approx(schedule.support_end_min)


def test_support_tasks_run_in_parallel_when_precedence_allows(scenario_4) -> None:
    aircraft = scenario_4.fleet[0]
    starts, ends, support_end = schedule_support_tasks(
        scenario_4,
        aircraft,
        earliest=0.0,
        resource_intervals={},
    )

    # fuel 6 min, disarm 3, arm 3 after disarm, INS 8 after fuel and arm.
    assert starts["fuel"] == pytest.approx(0.0)
    assert starts["disarm"] == pytest.approx(0.0)
    assert starts["arm"] == pytest.approx(3.0)
    assert starts["ins"] == pytest.approx(6.0)
    assert support_end == pytest.approx(14.0)
    assert ends["ins"] == pytest.approx(14.0)


def test_forbidden_pair_is_not_reassigned(scenario_4) -> None:
    result = allocate_layout(
        scenario_4,
        max_time_seconds=10,
        seed=7,
        forbidden=(("P01", "R202"),),
    )

    assert result.feasible
    assert result.assignments["P01"] != "R202"


def test_route_repair_exhaustion_keeps_last_schedule(scenario_4) -> None:
    def always_forbid(result):
        return [("P01", result.assignments["P01"])]

    result = allocate_layout(
        scenario_4,
        max_time_seconds=10,
        seed=7,
        max_repairs=0,
        path_validator=always_forbid,
    )

    assert result.status == "budget_exhausted"
    assert result.schedules
    assert result.assignments
    assert any("route repair" in note for note in result.notes)


def test_unreachable_aircraft_reports_model_infeasible(scenario_4) -> None:
    travel = _build_travel(scenario_4, set())
    first = scenario_4.fleet[0].id
    travel[first] = {}

    result = _solve_once(
        scenario_4,
        max_time_seconds=1.0,
        seed=7,
        forbidden=set(),
        notes=(),
        travel=travel,
    )

    assert result.status == "model_infeasible"
    assert result.schedules == {}
    assert any(first in note for note in result.notes)


def test_travel_matrix_covers_every_aircraft(scenario_4) -> None:
    travel = _build_travel(scenario_4, set())

    for aircraft in scenario_4.fleet:
        options = travel[aircraft.id]
        assert options
        for option in options.values():
            assert option.recovery_min >= 0.0
            assert option.launch_min >= 0.0
            assert option.runway_id


@pytest.mark.parametrize("reserved_role", ["launch_slot", "corridor"])
def test_one_phase_travel_excludes_slots_reserved_for_other_roles(
    scenario_4, monkeypatch, reserved_role
) -> None:
    aircraft = scenario_4.fleet[0]
    reserved = replace(scenario_4.slot_by_id["R101"], roles=(reserved_role,))
    scenario = replace(
        scenario_4,
        fleet=(aircraft,),
        slots=tuple(reserved if slot.id == reserved.id else slot for slot in scenario_4.slots),
    )
    # Both slots have routes: only their operational role distinguishes them.
    reachable = {
        aircraft.id: {
            slot_id: TravelOption(slot_id, 1.0, 1.0, "CAT3")
            for slot_id in (reserved.id, "R102")
        }
    }
    monkeypatch.setattr("deck_rl_v2.allocator.build_taxi_network", lambda *args, **kwargs: object())
    monkeypatch.setattr("deck_rl_v2.allocator._travel_matrix", lambda *args: reachable)

    travel = _build_travel(scenario, set())

    assert reserved.id not in travel[aircraft.id]
    assert "R102" in travel[aircraft.id]
