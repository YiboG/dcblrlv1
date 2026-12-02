from __future__ import annotations

import json

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    EventType,
    MotionMode,
    TerminalReason,
    contract_fingerprint,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode

from scenario_fixtures import single_aircraft_scenario, two_aircraft_scenario


def test_fork_is_independent_and_replays_identically() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    action = env.candidate_actions()[0]
    before_key = env.state_key()
    fork = env.fork()
    fork.step(action)

    assert env.state_key() == before_key
    assert fork.state_key() != before_key
    replay = env.fork()
    replay.step(action)
    assert replay.state_key() == fork.state_key()
    assert replay.export_plan() == fork.export_plan()


def test_plan_and_event_exports_are_complete_and_round_trip(tmp_path) -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    artifact = run_deterministic_episode(env)
    assert artifact.end.terminal_reason is TerminalReason.SUCCESS

    plan = env.export_plan()
    complete_plan_sha256 = plan.pop("complete_plan_sha256")
    assert contract_fingerprint(plan) == complete_plan_sha256
    assert plan["contract"] == "deck-rl-v2/four-stage-episode"
    assert plan["episode"]["makespan_min"] == 9.0
    assert plan["episode"]["cumulative_reward"] == -9.0
    assert plan["events"]
    assert plan["activity_intervals"]
    assert plan["task_intervals"]
    assert plan["site_intervals"]
    assert plan["resource_intervals"]
    assert plan["vehicle_intervals"]
    assert plan["movement_routes"]
    assert plan["audit_results"]["status"] == "PASS"
    assert all(
        row["continuous_trajectory_claim"] is False
        for row in plan["movement_routes"]
    )
    events = artifact.events
    assert list(events) == sorted(events, key=lambda item: (item.time_min, item.sequence))
    started = {
        item.activity_id
        for item in events
        if item.event_type is EventType.ACTIVITY_STARTED
    }
    completed = {
        item.activity_id
        for item in events
        if item.event_type is EventType.ACTIVITY_COMPLETED
    }
    assert started == completed
    assert {
        EventType.RECOVERY_COMPLETED,
        EventType.OPERATION_COMPLETED,
        EventType.MOVEMENT_COMPLETED,
        EventType.LAUNCH_COMPLETED,
    } <= {item.event_type for item in events}

    json_path = env.write_plan_json(tmp_path / "plan.json")
    csv_path = env.write_events_csv(tmp_path / "events.csv")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["payload_sha256"] == plan["payload_sha256"]
    assert csv_path.read_text(encoding="utf-8-sig").count("\n") > 2


def test_contract_carries_taxi_and_both_towing_classes() -> None:
    scenario = two_aircraft_scenario()
    modes = {route.motion_mode for route in scenario.routes}
    assert modes == {
        MotionMode.TAXI_FORWARD,
        MotionMode.TOW_TYPE_1,
        MotionMode.TOW_TYPE_2,
    }
    env = FourStageEventEnv(scenario)
    run_deterministic_episode(env)
    movements = env.export_plan()["movement_routes"]
    assert {row["movement_mode"] for row in movements} == {
        MotionMode.TAXI_FORWARD.value,
        MotionMode.TOW_TYPE_1.value,
        MotionMode.TOW_TYPE_2.value,
    }
    assert all(
        row["route_id"] is not None
        for row in movements
        if row["action_type"]
        in {ActionType.RECOVER.value, ActionType.MOVE.value, ActionType.LAUNCH.value}
    )
