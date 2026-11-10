from __future__ import annotations

import math

import pytest

from deck_rl_v2.simulator import (
    STATE_CLIMB_OUT,
    STATE_LAUNCH_TAXI,
    STATE_LAUNCHED,
    STATE_OFF_DECK,
    STATE_PARKED,
    STATE_RECOVERING,
    STATE_TAKEOFF_ROLL,
    DeckSimulatorV2,
)


def test_advance_uses_the_scenario_dt(plan_4, scenario_4) -> None:
    simulator = DeckSimulatorV2(plan_4)

    frame = simulator.advance()

    assert frame.time_min == pytest.approx(scenario_4.dt_min)
    assert simulator.time_min == pytest.approx(scenario_4.dt_min)
    assert frame.pose("P01") is None


def test_next_poses_does_not_advance(plan_4, scenario_4) -> None:
    simulator = DeckSimulatorV2(plan_4)
    before = simulator.time_min

    frame = simulator.next_poses()

    assert simulator.time_min == before
    assert frame.time_min == pytest.approx(before + scenario_4.dt_min)


def test_frame_at_does_not_mutate_time(plan_4) -> None:
    simulator = DeckSimulatorV2(plan_4)

    simulator.frame_at(5.0)

    assert simulator.time_min == 0.0


def test_invalid_dt_is_rejected(plan_4) -> None:
    simulator = DeckSimulatorV2(plan_4)

    for value in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="dt_min"):
            simulator.advance(value)
        with pytest.raises(ValueError, match="dt_min"):
            simulator.next_poses(value)


def test_negative_frame_time_is_rejected(plan_4) -> None:
    simulator = DeckSimulatorV2(plan_4)

    with pytest.raises(ValueError, match="time_min"):
        simulator.frame_at(-1.0)


def test_initial_frame_is_off_deck(plan_4, scenario_4) -> None:
    frame = DeckSimulatorV2(plan_4).frame_at(0.0)

    assert set(frame.aircraft) == {aircraft.id for aircraft in scenario_4.fleet}
    assert all(item.state == STATE_OFF_DECK for item in frame.aircraft.values())
    assert frame.min_separation_m is None
    assert frame.events == ()


def test_recovery_state_and_pose(plan_4) -> None:
    simulator = DeckSimulatorV2(plan_4)
    row = plan_4.schedule.schedules["P01"]
    middle = 0.5 * (row.recovery_start_min + row.recovery_end_min)

    frame = simulator.frame_at(middle)

    item = frame.aircraft["P01"]
    assert item.state == STATE_RECOVERING
    assert item.x is not None and item.y is not None
    assert frame.pose("P01") is not None
    assert item.slot_id == row.slot_id


def test_launch_taxi_state_and_pose(plan_4) -> None:
    simulator = DeckSimulatorV2(plan_4)
    row = plan_4.schedule.schedules["P01"]
    assert row.launch_move_start_min is not None
    assert row.launch_move_end_min is not None
    middle = 0.5 * (row.launch_move_start_min + row.launch_move_end_min)

    frame = simulator.frame_at(middle)

    item = frame.aircraft["P01"]
    assert item.state == STATE_LAUNCH_TAXI
    assert item.x is not None and item.y is not None


def test_final_states_match_launch_requirement(plan_4, scenario_4) -> None:
    frame = DeckSimulatorV2(plan_4).frame_at(plan_4.makespan_min + 0.1)

    for aircraft in scenario_4.fleet:
        item = frame.aircraft[aircraft.id]
        if aircraft.launch_required:
            assert item.state == STATE_LAUNCHED
            assert item.x is None
        else:
            assert item.state == STATE_PARKED
            assert item.x is not None


def test_frame_separation_keeps_one_metre(plan_4, scenario_4) -> None:
    simulator = DeckSimulatorV2(plan_4)
    step = 0.1
    time_min = 0.0
    while time_min <= plan_4.makespan_min:
        frame = simulator.frame_at(time_min)
        if frame.min_separation_m is not None:
            assert frame.min_separation_m >= scenario_4.clearance_m - 1e-6
        time_min += step


def test_event_stream_contains_recovery_and_launch(plan_4, scenario_4) -> None:
    simulator = DeckSimulatorV2(plan_4)
    events: list[str] = []
    steps = int(math.ceil((plan_4.makespan_min + 0.1) / scenario_4.dt_min))
    for _ in range(steps):
        events.extend(simulator.advance().events)

    assert any(item.startswith("recovery_start:") for item in events)
    assert any(item.startswith("parked:") for item in events)
    assert any(item.startswith("launch_taxi:") for item in events)
    assert any(item.startswith("launched:") for item in events)


def test_takeoff_roll_and_climb_keep_a_pose(plan_4) -> None:
    aircraft = next(item for item in plan_4.scenario.fleet if item.launch_required)
    row = plan_4.schedule.schedules[aircraft.id]
    track = plan_4.takeoff_tracks[aircraft.id]
    fraction = plan_4.takeoff_roll_fraction[aircraft.id]
    runway = next(
        item for item in plan_4.scenario.runways if item.id == row.runway_id
    )
    start = row.launch_start_min
    end = row.launch_end_min
    roll_end = start + (end - start) * fraction

    simulator = DeckSimulatorV2(plan_4)
    roll = simulator.frame_at(0.5 * (start + roll_end)).aircraft[aircraft.id]
    climb = simulator.frame_at(0.5 * (roll_end + end)).aircraft[aircraft.id]
    after = simulator.frame_at(end + 1e-6).aircraft[aircraft.id]

    assert track[0] == runway.entry_pose
    assert math.isclose(
        math.hypot(track[-1].x - track[0].x, track[-1].y - track[0].y),
        runway.takeoff_roll_m + runway.climb_out_m,
        rel_tol=0.0,
        abs_tol=1.0,
    )
    assert roll.state == STATE_TAKEOFF_ROLL
    assert roll.x is not None and roll.y is not None
    assert climb.state == STATE_CLIMB_OUT
    assert climb.x is not None and climb.y is not None
    assert after.state == STATE_LAUNCHED
    assert after.x is None and after.y is None
