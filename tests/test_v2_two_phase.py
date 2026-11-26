from __future__ import annotations

from pathlib import Path

import pytest

from deck_rl_v2.clearance import build_clearance_report
from deck_rl_v2.simulator import DeckSimulatorV2, STATE_RELOCATING
from deck_rl_v2.two_phase import (
    build_two_phase_mission,
    greedy_two_phase,
    launch_slot_ids,
    recovery_slot_ids,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def two_phase_4(scenario_4):
    allocation = greedy_two_phase(scenario_4)
    plan = build_two_phase_mission(scenario_4, allocation)
    assert not hasattr(plan, "reason")
    return allocation, plan


def test_two_phase_slot_roles(scenario_4) -> None:
    recovery = recovery_slot_ids(scenario_4)
    launch = launch_slot_ids(scenario_4)

    # Legacy files without explicit launch roles expose compatible positions
    # as candidates; neither row labels nor historical SP IDs decide access.
    assert set(recovery) == {s.id for s in scenario_4.slots}
    assert set(launch) == {s.id for s in scenario_4.slots}


def test_two_phase_plan_and_clearance(two_phase_4, scenario_4) -> None:
    allocation, plan = two_phase_4

    assert plan.valid
    assert plan.issues == ()
    assert any(movement.kind == "relocate" for movement in plan.movements.values())
    assert sum(
        movement.kind == "relocate" for movement in plan.movements.values()
    ) == sum(
        1 for aircraft in scenario_4.fleet if aircraft.launch_required
    )
    report = build_clearance_report(scenario_4, plan)
    assert report.ok
    assert report.path_min_m is not None and report.path_min_m >= 1.0


def test_simulator_reports_relocating_state(two_phase_4, scenario_4) -> None:
    _, plan = two_phase_4
    row = next(
        schedule
        for schedule in plan.schedule.schedules.values()
        if schedule.relocation_start_min is not None
    )
    middle = 0.5 * (
        (row.relocation_start_min or 0.0) + (row.relocation_end_min or 0.0)
    )

    frame = DeckSimulatorV2(plan).frame_at(middle)

    item = frame.aircraft[row.aircraft_id]
    assert item.state == STATE_RELOCATING
    assert item.x is not None and item.y is not None
    assert item.recovery_slot_id == row.slot_id
    assert item.launch_slot_id == row.launch_slot_id


def test_program_rejects_two_phase_input(tmp_path) -> None:
    from deck_rl_v2.algorithms import UnsupportedAlgorithmError
    from deck_rl_v2.program import DeckProgram, ProgramOptions, ProgramRequest

    request = ProgramRequest(
        scenario_path=str(CONFIGS / "deck_v2_4ac.yaml"),
        options=ProgramOptions(time_limit_seconds=10, write_viewer=False),
        output_dir=str(tmp_path),
    )
    assert request.options.algorithm == "static_deck_v1"
    with pytest.raises(UnsupportedAlgorithmError, match="static_schedule_v1"):
        DeckProgram.from_request(request).run()
