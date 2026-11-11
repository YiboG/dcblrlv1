"""Behavioural checks for dynamic execution, using small physical crossing cases.

These plans are constructed directly: no allocation solver or GUI is needed.
"""

from __future__ import annotations

import copy
import json
import threading
from dataclasses import replace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.allocator import AircraftSchedule, AllocationResult
from deck_rl_v2.dynamic import (
    Disturbance,
    DynamicOptions,
    export_dynamic_result,
    make_preset,
    run_dynamic_experiment,
)
from deck_rl_v2.mission import MissionPlan, PlannedMovement
from deck_rl_v2.deadlines import assess_deadlines
from deck_rl_v2.scenario import (
    AircraftSpecV2,
    AircraftTypeV2,
    DeckAircraftV2,
    ScenarioV2,
    RunwayV2,
    SlotRowV2,
    SlotV2,
    TaskRulesV2,
)


def _crossing_plan(*, stop_at_crossing: bool = False, support: bool = False) -> MissionPlan:
    """A clears a crossing before B enters; a delay can remove that separation."""

    type_def = AircraftTypeV2("SMALL", 2.0, 1.0, (), 1.0, speed_mps=2 / 3)
    destinations = (Pose(20, 0, 0), Pose(0, 0 if stop_at_crossing else 20, 90))
    slots = tuple(
        SlotV2(f"S{i}", "test", f"R{i}", 0, pose, ("SMALL",), envelope_length_m=3,
               envelope_width_m=2)
        for i, pose in enumerate(destinations, 1)
    )
    fleet = tuple(
        AircraftSpecV2(f"P0{i}", "SMALL", i, float(i - 1), False,
                       ("fuel",) if support else ())
        for i in (1, 2)
    )
    scenario = ScenarioV2(
        name="dynamic_crossing",
        deck_polygon=((-50, -50), (50, -50), (50, 50), (-50, 50)),
        island_polygon=((35, 35), (40, 35), (40, 40), (35, 40)),
        nominal_dimensions_m=(100, 100),
        aircraft_types={"SMALL": type_def},
        slots=slots,
        rows=tuple(SlotRowV2(f"R{i}", "test", (slot.id,), slot.pose)
                   for i, slot in enumerate(slots, 1)),
        keypoints=(),
        runways=(),
        fleet=fleet,
        task_rules=TaskRulesV2(
            fuel_base_min=0.5, fuel_per_ton_min=0, weapon_by_type_min={"A": 0.5},
            ins_min=0.5, capacities={"fuel": 1}, task_resources={"fuel": "fuel"},
            precedence={},
        ),
        clearance_m=1,
        min_turn_radius_m=1,
        taxi_speed_mps=2 / 3,
        dt_min=1 / 120,
        max_time_min=10,
        recovery_start_min=0,
        recovery_interval_min=1,
        max_concurrent_movements=3,
    )
    movements = {}
    schedules = {}
    for index, (aircraft, slot) in enumerate(zip(fleet, slots)):
        start = float(index)
        end = start + 1
        first = Pose(-20, 0, 0) if index == 0 else Pose(0, -20, 90)
        last = slot.pose
        poses = tuple(Pose(first.x + (last.x - first.x) * j / 40,
                           first.y + (last.y - first.y) * j / 40,
                           first.heading_deg)
                      for j in range(41))
        length = ((last.x - first.x) ** 2 + (last.y - first.y) ** 2) ** 0.5
        movement = PlannedMovement(aircraft.id, "recovery", start, end,
                                   poses, length, ("start", slot.id))
        movements[f"recovery:{aircraft.id}"] = movement
        finish = end + (0.5 if support else 0)
        schedules[aircraft.id] = AircraftSchedule(
            aircraft_id=aircraft.id, slot_id=slot.id, runway_id="",
            recovery_start_min=start, recovery_end_min=end,
            task_starts={"fuel": end} if support else {},
            task_ends={"fuel": finish} if support else {},
            support_end_min=finish,
            launch_move_start_min=None, launch_move_end_min=None,
            launch_start_min=None, launch_end_min=None, finish_min=finish,
        )
    makespan = max(row.finish_min for row in schedules.values())
    allocation = AllocationResult(
        status="feasible", assignments={a.id: s.id for a, s in zip(fleet, slots)},
        schedules=schedules, makespan_min=makespan, objective=makespan,
        best_bound=None, solver="synthetic", wall_seconds=0, travel={},
    )
    return MissionPlan(scenario, allocation, copy.deepcopy(allocation), movements,
                       makespan, True, (), 1, 0)


def _options(**changes) -> DynamicOptions:
    values = dict(dt_min=1 / 120, max_delay_min=3, max_repairs=40,
                  enable_reroute=False, max_wall_seconds=10)
    values.update(changes)
    return DynamicOptions(**values)


def _minimum_replay_clearance(result) -> float:
    values = [result.frame_at(i / 120).min_separation_m
              for i in range(int(result.end_time_min * 120) + 1)]
    return min(value for value in values if value is not None)


def _launch_queue_plan() -> MissionPlan:
    """Two safe arrivals to one catapult, allowing taxi during the prior roll."""

    plan = _crossing_plan()
    slots = tuple(replace(slot, pose=Pose(-20, y, 0))
                  for slot, y in zip(plan.scenario.slots, (-10, 10)))
    runway = RunwayV2("CAT", Pose(20, 0, 0), 0, 2, 5, 20, 20)
    plan.scenario = replace(
        plan.scenario, slots=slots, runways=(runway,),
        fleet=tuple(replace(a, launch_required=True) for a in plan.scenario.fleet),
    )
    rows = {}
    movements = {}
    for index, (aircraft, slot) in enumerate(zip(plan.scenario.fleet, slots)):
        aid = aircraft.id
        original = plan.schedule.schedules[aid]
        taxi_start = 3 + index * 2
        taxi_end = taxi_start + 1
        rows[aid] = replace(
            original, runway_id="CAT", launch_move_start_min=taxi_start,
            launch_move_end_min=taxi_end, launch_start_min=taxi_end,
            launch_end_min=taxi_end + 2, finish_min=taxi_end + 2,
        )
        movements[f"recovery:{aid}"] = PlannedMovement(
            aid, "recovery", index, index + 1,
            (Pose(-30, slot.pose.y, 0), slot.pose), 10, ("entry", slot.id),
        )
        length = (40 ** 2 + slot.pose.y ** 2) ** 0.5
        movements[f"launch:{aid}"] = PlannedMovement(
            aid, "launch", taxi_start, taxi_end, (slot.pose, runway.entry_pose),
            length, (slot.id, "runway:CAT"), "CAT",
        )
        plan.takeoff_tracks[aid] = (runway.entry_pose, Pose(40, 0, 0), Pose(60, 0, 0))
        plan.takeoff_roll_fraction[aid] = 0.5
    plan.movements = movements
    plan.schedule.schedules = rows
    plan.allocation.schedules = copy.deepcopy(rows)
    plan.makespan_min = plan.schedule.makespan_min = plan.allocation.makespan_min = 8
    return plan


def test_unperturbed_plan_preserves_a_safe_execution() -> None:
    plan = _crossing_plan()
    result = run_dynamic_experiment(plan, (), options=_options())

    assert result.status == "completed"
    assert result.audit.feasible
    assert result.unresolved_count == 0
    assert result.end_time_min == pytest.approx(result.makespan_min)
    assert result.frame_at(0.5).pose("P01").x == pytest.approx(0)


def test_same_delay_produces_a_conflict_and_controlled_wait_resolves_it() -> None:
    plan = _crossing_plan()
    deviations = (Disturbance("P01", "recovery", "delay", 60),)
    unchecked = run_dynamic_experiment(plan, deviations, controlled=False, options=_options())
    controlled = run_dynamic_experiment(plan, deviations, controlled=True, options=_options())

    assert unchecked.conflicts
    assert unchecked.unresolved_count > 0
    assert unchecked.status == "unsafe"
    assert not unchecked.audit.feasible
    assert controlled.status == "completed"
    assert controlled.audit.feasible
    assert controlled.unresolved_count == 0
    assert controlled.replan_count > 0
    assert controlled.total_wait_min > 0
    assert _minimum_replay_clearance(controlled) >= plan.scenario.clearance_m - 1e-6
    # A delayed flight cannot be made on-time by silently removing its deviation.
    assert controlled.plan.movement("P01", "recovery").start_min >= 1 - 1e-9


def test_speed_change_changes_duration_instead_of_only_playback_rate() -> None:
    plan = _crossing_plan()
    # P02 remains alone on its route after P01 is parked clear of the crossing.
    result = run_dynamic_experiment(
        plan, (Disturbance("P02", "recovery", "speed", 0.5),),
        controlled=False, options=_options(),
    )

    movement = result.plan.movement("P02", "recovery")
    assert movement.duration_min == pytest.approx(2)
    assert result.frame_at(2).pose("P02").y == pytest.approx(0)


def test_original_plan_and_execution_before_a_later_deviation_are_preserved() -> None:
    plan = _crossing_plan()
    before = copy.deepcopy(plan)
    result = run_dynamic_experiment(
        plan, (Disturbance("P02", "recovery", "delay", 20),), options=_options(),
    )

    assert plan == before
    assert result.plan is not plan
    assert result.plan.movement("P01", "recovery") == before.movement("P01", "recovery")
    assert result.frame_at(0.5).pose("P01") == Pose(0, 0, 0)


def test_occupied_crossing_outside_repair_budget_stops_the_replay() -> None:
    plan = _crossing_plan()
    obstruction = SlotV2("BLOCK", "test", "BLOCK", 0, Pose(0, 0, 0), ("SMALL",))
    plan.scenario = replace(
        plan.scenario, slots=plan.scenario.slots + (obstruction,),
        deck_aircraft=(DeckAircraftV2("D01", "SMALL", "BLOCK"),),
    )
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 60),),
        options=_options(max_delay_min=0, max_repairs=0),
    )

    assert result.status == "blocked"
    assert not result.audit.feasible
    assert result.unresolved_count > 0
    assert result.end_time_min < result.makespan_min
    # Seeking beyond a failed run must not show its unverified future.
    assert result.frame_at(100).time_min == pytest.approx(result.end_time_min)


def test_aircraft_parked_at_the_crossing_keeps_occupying_space_after_its_move() -> None:
    plan = _crossing_plan(stop_at_crossing=True)
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 120),), options=_options(),
    )

    assert result.status == "completed"
    assert result.audit.feasible
    assert _minimum_replay_clearance(result) >= plan.scenario.clearance_m - 1e-6
    # B must enter the final crossing pose after A has cleared it.
    assert result.plan.movement("P02", "recovery").end_min > 2.5


def test_advance_does_not_move_an_aircraft_before_its_arrival() -> None:
    plan = _crossing_plan()
    result = run_dynamic_experiment(
        plan, (Disturbance("P02", "recovery", "advance", 120),),
        controlled=False, options=_options(),
    )

    assert result.plan.movement("P02", "recovery").start_min >= 1
    assert result.frame_at(0.5).pose("P02") is None


def test_controlled_retiming_preserves_support_precedence_and_capacity() -> None:
    plan = _crossing_plan(support=True)
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 60),), options=_options(),
    )

    assert result.status == "completed"
    rows = list(result.plan.schedule.schedules.values())
    for row in rows:
        assert row.task_starts["fuel"] >= row.recovery_end_min - 1e-9
        assert row.task_ends["fuel"] - row.task_starts["fuel"] == pytest.approx(0.5)
        assert row.finish_min >= row.task_ends["fuel"] - 1e-9
    left, right = sorted(rows, key=lambda row: row.task_starts["fuel"])
    assert left.task_ends["fuel"] <= right.task_starts["fuel"] + 1e-9


def test_conflict_preset_does_not_claim_a_conflict_with_a_single_flight() -> None:
    plan = _crossing_plan()
    plan.scenario = replace(plan.scenario, fleet=plan.scenario.fleet[:1],
                            slots=plan.scenario.slots[:1], rows=plan.scenario.rows[:1])
    plan.movements = {"recovery:P01": plan.movements["recovery:P01"]}
    plan.schedule.schedules = {"P01": plan.schedule.schedules["P01"]}
    plan.allocation.schedules = {"P01": plan.allocation.schedules["P01"]}
    plan.makespan_min = 1
    preset = make_preset(plan, "conflict")

    assert not preset.conflict_found
    assert preset.note


def test_conflict_preset_is_verified_with_the_actual_execution() -> None:
    plan = _crossing_plan()
    preset = make_preset(plan, "conflict")

    assert preset.conflict_found
    assert preset.disturbances
    execution = run_dynamic_experiment(
        plan, preset.disturbances, controlled=False, options=_options(),
    )
    assert execution.status == "unsafe"
    assert execution.conflicts


@pytest.mark.parametrize("disturbance", [
    Disturbance("unknown", "recovery", "delay", 10),
    Disturbance("P01", "unknown", "delay", 10),
    Disturbance("P01", "recovery", "delay", float("nan")),
    Disturbance("P01", "recovery", "speed", 0),
    Disturbance("P01", "recovery", "speed", 2),
    Disturbance("P01", "recovery", "delay", -10),
])
def test_invalid_disturbances_fail_before_execution(disturbance) -> None:
    with pytest.raises(ValueError):
        run_dynamic_experiment(_crossing_plan(), (disturbance,), options=_options())


def test_duplicate_stage_deviations_are_rejected_instead_of_silently_combined() -> None:
    with pytest.raises(ValueError):
        run_dynamic_experiment(
            _crossing_plan(), (Disturbance("P01", "recovery", "delay", 10),
                               Disturbance("P01", "recovery", "speed", 0.8)),
            options=_options(),
        )


def test_later_deviation_can_remove_an_uncontrolled_prediction() -> None:
    result = run_dynamic_experiment(
        _crossing_plan(), (Disturbance("P01", "recovery", "delay", 60),
                           Disturbance("P02", "recovery", "delay", 60)),
        controlled=False, options=_options(),
    )

    assert result.status == "completed"
    assert result.audit.feasible
    assert result.conflicts  # The original prediction remains in the history.
    assert result.unresolved_count == 0
    assert all(conflict.resolved for conflict in result.conflicts)


def test_uncontrolled_execution_stops_before_applying_events_beyond_a_collision() -> None:
    plan = _crossing_plan()
    late = replace(plan.scenario.fleet[0], id="P03", recovery_order=3, arrival_time_min=4)
    slot = replace(plan.scenario.slots[0], id="S3", row="R3", pose=Pose(-20, 30, 0))
    plan.scenario = replace(
        plan.scenario, fleet=plan.scenario.fleet + (late,),
        slots=plan.scenario.slots + (slot,),
        rows=plan.scenario.rows + (SlotRowV2("R3", "test", ("S3",), slot.pose),),
    )
    plan.movements["recovery:P03"] = PlannedMovement(
        "P03", "recovery", 4, 5, (Pose(-30, 30, 0), slot.pose), 10,
        ("start", "S3"),
    )
    row = replace(plan.schedule.schedules["P01"], aircraft_id="P03", slot_id="S3",
                  recovery_start_min=4, recovery_end_min=5, support_end_min=5, finish_min=5)
    plan.schedule.schedules["P03"] = row
    plan.allocation.schedules["P03"] = row
    plan.makespan_min = plan.schedule.makespan_min = plan.allocation.makespan_min = 5
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 60),
               Disturbance("P03", "recovery", "delay", 10)),
        controlled=False, options=_options(),
    )

    assert result.status == "unsafe"
    assert result.end_time_min < 2
    assert not any(event.kind == "deviation" and event.time_min > result.end_time_min
                   for event in result.events)
    assert result.plan.movement("P03", "recovery").start_min == pytest.approx(4)


def test_deadline_assessment_is_recomputed_after_retiming() -> None:
    plan = _crossing_plan()
    plan.scenario = replace(
        plan.scenario,
        fleet=(replace(plan.scenario.fleet[0], launch_deadline_min=1.1), plan.scenario.fleet[1]),
    )
    plan.deadlines = assess_deadlines(plan.scenario, plan.schedule)
    assert plan.deadlines.met == 1
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 60),), options=_options(),
    )

    assert result.status == "completed"
    assert result.plan.deadlines.met == 0
    assert result.plan.deadlines.missed == ("P01",)
    assert result.baseline.deadlines.met == 1


def test_total_wait_does_not_count_each_downstream_shift_again() -> None:
    result = run_dynamic_experiment(
        _crossing_plan(support=True), (Disturbance("P01", "recovery", "delay", 60),),
        options=_options(),
    )

    assert result.status == "completed"
    # A's direct delay is the injected disturbance. B's added pre-arrival
    # release hold is the control action; its following fuel shift is not a
    # second wait. Baseline B recovery starts at its arrival t=1.
    expected = result.plan.movement("P02", "recovery").start_min - 1
    assert result.total_wait_min == pytest.approx(expected)


@pytest.mark.parametrize("mode,value", [("delay", 0), ("speed", 1)])
def test_zero_deviation_keeps_a_legal_catapult_taxi_overlap(mode, value) -> None:
    plan = _launch_queue_plan()
    first, second = (plan.schedule.schedules[aid] for aid in ("P01", "P02"))
    assert second.launch_move_start_min < first.launch_end_min
    assert second.launch_start_min >= first.launch_end_min
    result = run_dynamic_experiment(
        plan, (Disturbance("P02", "launch", mode, value),), options=_options(),
    )

    assert result.status == "completed"
    assert result.audit.feasible
    assert result.plan.schedule.schedules == plan.schedule.schedules
    assert result.plan.movements == plan.movements
    assert result.makespan_min == pytest.approx(plan.makespan_min)
    assert result.replan_count == 0
    assert result.total_wait_min == pytest.approx(0)


def test_new_release_wait_is_counted_when_existing_later_idle_absorbs_it() -> None:
    plan = _crossing_plan(support=True)
    # B's original two-minute idle gap before fuel can absorb the new hold.
    row = replace(plan.schedule.schedules["P02"], task_starts={"fuel": 4},
                  task_ends={"fuel": 4.5}, support_end_min=4.5, finish_min=4.5)
    plan.schedule.schedules["P02"] = row
    plan.allocation.schedules["P02"] = row
    plan.makespan_min = plan.schedule.makespan_min = plan.allocation.makespan_min = 4.5
    result = run_dynamic_experiment(
        plan, (Disturbance("P01", "recovery", "delay", 60),), options=_options(),
    )

    assert result.status == "completed"
    assert result.makespan_min == pytest.approx(plan.makespan_min)
    assert result.plan.schedule.schedules["P02"].task_starts["fuel"] == pytest.approx(4)
    assert result.plan.movement("P02", "recovery").start_min == pytest.approx(2)
    assert result.total_wait_min == pytest.approx(1)


def test_a_later_event_does_not_rewrite_the_previous_repaired_history() -> None:
    plan = _crossing_plan()
    first = Disturbance("P01", "recovery", "delay", 20)
    reference = run_dynamic_experiment(plan, (first,), options=_options())
    result = run_dynamic_experiment(
        plan, (first, Disturbance("P02", "recovery", "speed", 0.5)), options=_options(),
    )

    assert reference.status == result.status == "completed"
    trigger = next(event.time_min for event in result.events
                   if event.kind == "deviation" and event.aircraft_ids == ("P02",))
    assert trigger == pytest.approx(reference.plan.movement("P02", "recovery").start_min)
    for index in range(int(trigger * 120)):
        t = index / 120
        assert result.frame_at(t).aircraft == reference.frame_at(t).aircraft


def test_an_in_progress_movement_is_not_shifted_to_hide_a_new_conflict() -> None:
    plan = _crossing_plan()
    small = replace(plan.scenario.aircraft_types["SMALL"], length_m=0.1, width_m=0.1)
    plan.scenario = replace(plan.scenario, aircraft_types={"SMALL": small}, clearance_m=0.1)
    end = 17 / 6
    plan.movements["recovery:P01"] = replace(plan.movements["recovery:P01"], end_min=end)
    row = replace(plan.schedule.schedules["P01"], recovery_end_min=end,
                  support_end_min=end, finish_min=end)
    plan.schedule.schedules["P01"] = row
    plan.allocation.schedules["P01"] = row
    plan.makespan_min = plan.schedule.makespan_min = plan.allocation.makespan_min = end
    reference = run_dynamic_experiment(plan, (), options=_options())
    assert reference.status == "completed"
    result = run_dynamic_experiment(
        plan, (Disturbance("P02", "recovery", "speed", 1.2),), options=_options(),
    )

    assert result.status == "blocked"
    assert result.unresolved_count > 0
    assert result.end_time_min == pytest.approx(1)
    assert result.plan.movement("P01", "recovery") == plan.movement("P01", "recovery")
    assert result.frame_at(100).time_min == pytest.approx(1)
    for index in range(120):
        t = index / 120
        assert result.frame_at(t).aircraft == reference.frame_at(t).aircraft


def test_cancelled_before_execution_does_not_report_completed_or_replay_future() -> None:
    cancel = threading.Event()
    cancel.set()
    result = run_dynamic_experiment(_crossing_plan(), (), cancel=cancel, options=_options())

    assert result.status == "cancelled"
    assert result.end_time_min == pytest.approx(0)
    assert result.frame_at(100).time_min == pytest.approx(0)


def test_export_records_the_experiment_without_mutating_the_baseline(tmp_path) -> None:
    plan = _crossing_plan()
    result = run_dynamic_experiment(plan, (), options=_options())
    paths = export_dynamic_result(result, tmp_path)

    assert paths
    json_paths = [path for path in paths.values() if path.suffix == ".json"]
    assert json_paths
    for path in json_paths:
        assert path.is_file()
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), (dict, list))
