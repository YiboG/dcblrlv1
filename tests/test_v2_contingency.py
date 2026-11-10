"""Deadlines, minimal-disruption insertion and the contingency families."""

from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.deadlines import assess_deadlines
from deck_rl_v2.insertion import measure_disruption, plan_insertion
from deck_rl_v2.rl import contingency
from deck_rl_v2.scenario import apply_mission_input, load_scenario_v2
from deck_rl_v2.two_phase import (
    _launch_phase_order,
    assign_two_phase_slots,
    build_two_phase_mission,
    greedy_two_phase,
)


def test_mission_input_parses_deadline_and_priority() -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    scenario = apply_mission_input(
        base,
        flights=[
            {
                "aircraft": "P01",
                "launch_deadline_min": 40.0,
                "priority": 3,
            }
        ],
    )
    aircraft = scenario.aircraft_by_id["P01"]
    assert aircraft.launch_deadline_min == pytest.approx(40.0)
    assert aircraft.priority == 3
    # An override that omits the fields keeps them.
    again = apply_mission_input(scenario, flights=[{"aircraft": "P01", "fuel_tons": 2.0}])
    assert again.aircraft_by_id["P01"].launch_deadline_min == pytest.approx(40.0)


def test_deadline_must_be_later_than_release() -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    with pytest.raises(ValueError):
        apply_mission_input(
            base,
            flights=[
                {
                    "aircraft": "P01",
                    "takeoff_time_min": 30.0,
                    "launch_deadline_min": 25.0,
                }
            ],
        )


def test_deadline_report_scores_met_and_missed() -> None:
    scenario = load_scenario_v2("configs/deck_v2_4ac.yaml")
    aircraft = scenario.aircraft_by_id["P02"]
    tight = replace(
        scenario,
        fleet=tuple(
            replace(item, launch_deadline_min=1.0) if item.id == "P02" else item
            for item in scenario.fleet
        ),
    )
    plan = build_two_phase_mission(tight, greedy_two_phase(tight))
    report = plan.deadlines
    assert report is not None
    assert report.total == 1
    assert report.met == 0
    assert report.missed == ("P02",)
    assert report.tardiness_min > 0.0
    assert report.entries[0].finish_min >= 1.0


def test_launch_order_follows_deadlines_inside_row_precedence() -> None:
    scenario = load_scenario_v2("configs/deck_v2_4ac.yaml")
    assignment = assign_two_phase_slots(scenario)
    aircraft = list(scenario.fleet)
    # Row precedence still decides who may go first: SP02 (P02) is ahead of
    # SP03 (P01) and R104 (P04) ahead of R105 (P03), so only the heads can be
    # promoted and only their deadlines matter.
    deadlines = {"P01": 30.0, "P02": 34.0, "P03": 40.0, "P04": 22.0}
    fleet = tuple(
        replace(item, launch_deadline_min=deadlines[item.id]) for item in aircraft
    )
    scenario = replace(scenario, fleet=fleet)
    support = {item.id: 0.0 for item in fleet}
    order = _launch_phase_order(
        scenario, list(fleet), assignment, support, deadline_aware=True
    )
    assert order[0] == "P04"  # earliest deadline among the row heads
    assert order.index("P02") < order.index("P01")
    assert order.index("P04") < order.index("P03")
    nominal = _launch_phase_order(
        scenario, list(fleet), assignment, support, deadline_aware=False
    )
    assert nominal != order


def test_measure_disruption_flags_a_moved_frozen_move() -> None:
    scenario = load_scenario_v2("configs/deck_v2_4ac.yaml")
    plan = build_two_phase_mission(scenario, greedy_two_phase(scenario))
    rows = plan.schedule.schedules
    shifted = {
        key: (
            replace(row, recovery_start_min=row.recovery_end_min + 5.0)
            if key == "P01"
            else row
        )
        for key, row in rows.items()
    }
    disruption = measure_disruption(rows, shifted, freeze_min=10.0)
    assert not disruption.ok
    assert any("P01" in item for item in disruption.frozen_violations)
    # After the freeze boundary the same shift is disruption, not a violation.
    relaxed = measure_disruption(rows, shifted, freeze_min=0.0)
    assert relaxed.ok
    assert "P01" in relaxed.changed


def test_plan_insertion_meets_a_deadline_without_breaking_the_audit() -> None:
    scenario = load_scenario_v2("configs/deck_v2_4ac.yaml")
    result = plan_insertion(
        scenario,
        flights=[
            {
                "aircraft": "P05",
                "type": "J15",
                "landing_time_min": 12.0,
                "takeoff_time_min": 14.0,
                "launch_deadline_min": 40.0,
                "priority": 1,
                "tasks": ["fuel"],
                "fuel_tons": 2.0,
                "weapon_type": "A",
                "recovery_order": 5,
            }
        ],
        freeze_min=12.0,
        max_candidates=3,
        time_budget_seconds=240.0,
    )
    assert result.feasible
    assert result.best is not None
    assert result.best.deadlines is not None
    assert result.best.deadlines.met == result.best.deadlines.total
    # Feasible already means the replay, frame audit and clearance all passed.
    assert result.best.feasible
    assert not result.best.plan.issues


@pytest.mark.parametrize("family", ["insert", "deadline", "corridor"])
def test_families_produce_instances_and_baselines(family: str) -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    instance = contingency.sample_instance(family, base, seed=3)
    assert instance.family == family
    assert instance.action_space == contingency.FAMILY_ACTION_SPACE[family]
    baseline = contingency.baseline_action(instance)
    outcome = contingency.evaluate(instance, **baseline)
    assert outcome["makespan_min"] is not None


def test_slot_options_exclude_unreachable_slots() -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    instance = contingency.sample_instance("insert", base, seed=5)
    labels = [option.label for option in contingency.slot_options(instance)]
    assert labels
    # R2 is reserved for non-launch aircraft while the launch pool fits.
    assert not any(label.startswith("R2") for label in labels)
    for label in labels:
        outcome = contingency.evaluate(instance, slot_id=label)
        assert outcome["feasible"]


def test_order_mask_keeps_row_precedence() -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    instance = contingency.sample_instance("deadline", base, seed=8)
    options, mask = contingency.order_options(instance, [])
    assert len(options) == len(mask)
    assert any(mask)
    legal = [option.label for option, flag in zip(options, mask) if flag]
    # One legal head per recovery row at most.
    scenario = instance.scenario
    assignment = assign_two_phase_slots(scenario)
    rows = {scenario.slot_by_id[assignment[label]].row for label in legal}
    assert len(rows) == len(legal)


def test_corridor_family_removes_the_busiest_runway() -> None:
    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    _makespan, _launches, usage = contingency.nominal_times(base)
    busiest = max(usage, key=lambda key: usage[key])
    instance = contingency.sample_instance("corridor", base, seed=1)
    assert instance.context["lost_runway"] == busiest
    assert busiest not in {runway.id for runway in instance.scenario.runways}


def test_contingencies_mutate_the_scenario() -> None:
    from deck_rl_v2.contingencies import ContingencyError, apply_contingencies

    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    scenario, notes = apply_contingencies(
        base,
        [
            {"kind": "runway_failure", "runway": "CAT4"},
            {"kind": "blocked_slot", "slot": "R105", "id": "D01"},
        ],
    )
    assert "CAT4" not in {runway.id for runway in scenario.runways}
    assert any(item.id == "D01" for item in scenario.deck_aircraft)
    assert any("CAT4" in note for note in notes)

    with pytest.raises(ContingencyError):
        apply_contingencies(base, [{"kind": "unknown"}])
    with pytest.raises(ContingencyError):
        apply_contingencies(base, [{"kind": "runway_failure", "runway": "CAT9"}])
    with pytest.raises(ContingencyError):
        apply_contingencies(
            base,
            [
                {"kind": "blocked_slot", "slot": "R105", "id": "D01"},
                {"kind": "blocked_slot", "slot": "R105", "id": "D02"},
            ],
        )


def test_request_carries_contingencies() -> None:
    from deck_rl_v2.program import ProgramRequest

    payload = {
        "scenario": "configs/deck_v2_4ac.yaml",
        "contingencies": [{"kind": "runway_failure", "runway": "CAT3"}],
    }
    request = ProgramRequest.from_dict(payload)
    assert request.contingencies[0]["runway"] == "CAT3"
    assert request.to_dict()["contingencies"][0]["kind"] == "runway_failure"


def test_contingency_solve_handles_a_late_urgent_task() -> None:
    """A late arrival behind occupied rows needs the insertion planner."""

    from deck_rl_v2.contingencies import solve_with_contingencies

    base = load_scenario_v2("configs/deck_v2_4ac.yaml")
    report, notes = solve_with_contingencies(
        base,
        [
            {
                "kind": "urgent_task",
                "freeze_min": 20.0,
                "aircraft": {
                    "aircraft": "T01",
                    "type": "J15",
                    "launch_deadline_min": 45.0,
                    "priority": 1,
                    "tasks": ["fuel"],
                },
            }
        ],
        time_limit_seconds=5.0,
        seed=7,
        max_candidates=3,
    )
    assert report.feasible
    assert report.plan is not None
    assert "T01" in {aircraft.id for aircraft in report.scenario.fleet}
    assert any("插入" in note for note in notes)
