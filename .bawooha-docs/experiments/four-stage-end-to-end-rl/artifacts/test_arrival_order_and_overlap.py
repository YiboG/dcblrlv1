from __future__ import annotations

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    ArrivalMode,
    EventType,
    TerminalReason,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode

from scenario_fixtures import two_aircraft_scenario


def _action(env: FourStageEventEnv, kind: ActionType, aircraft_id: str | None = None):
    return next(
        item
        for item in env.candidate_actions()
        if item.action_type is kind
        and (aircraft_id is None or item.aircraft_id == aircraft_id)
    )


def test_fixed_arrivals_trigger_at_input_times() -> None:
    env = FourStageEventEnv(two_aircraft_scenario(fixed_times=(0.0, 5.0)))
    env.step(_action(env, ActionType.RECOVER, "A1"))
    env.step(_action(env, ActionType.ADVANCE))
    assert env.time_min == 2.0
    assert not any(item.aircraft_id == "A2" for item in env.candidate_actions())
    env.step(_action(env, ActionType.ADVANCE))
    assert env.time_min == 5.0
    second_recovery = _action(env, ActionType.RECOVER, "A2")
    assert second_recovery.earliest_start_min == 5.0
    env.step(second_recovery)
    second_start = next(
        event
        for event in reversed(env.episode_artifact().events)
        if event.event_type is EventType.ACTIVITY_STARTED
        and event.aircraft_id == "A2"
    )
    assert second_start.time_min == 5.0


def test_minimum_interval_controls_eligibility_but_allows_later_acceptance() -> None:
    env = FourStageEventEnv(
        two_aircraft_scenario(
            arrival_mode=ArrivalMode.MIN_INTERVAL,
            minimum_gap=5.0,
        )
    )
    env.step(_action(env, ActionType.RECOVER, "A1"))
    env.step(_action(env, ActionType.ADVANCE))
    assert env.time_min == 2.0
    assert not any(item.aircraft_id == "A2" for item in env.candidate_actions())
    env.step(_action(env, ActionType.ADVANCE))
    assert env.time_min == 5.0
    assert _action(env, ActionType.RECOVER, "A2")


def test_zero_minimum_interval_exposes_next_recovery_at_same_time() -> None:
    env = FourStageEventEnv(
        two_aircraft_scenario(
            arrival_mode=ArrivalMode.MIN_INTERVAL,
            minimum_gap=0.0,
        )
    )
    env.step(_action(env, ActionType.RECOVER, "A1"))
    assert env.time_min == 0.0
    assert not env.done
    assert _action(env, ActionType.RECOVER, "A2")


def test_recovery_and_launch_orders_are_hard_constraints() -> None:
    scenario = two_aircraft_scenario(
        recovery_order=("A2", "A1"),
        launch_order=("A1", "A2"),
    )
    env = FourStageEventEnv(scenario)
    recovery = [
        item for item in env.candidate_actions() if item.action_type is ActionType.RECOVER
    ]
    assert [item.aircraft_id for item in recovery] == ["A2"]

    artifact = run_deterministic_episode(env)
    assert artifact.end.terminal_reason is TerminalReason.SUCCESS
    recovered = [
        item.aircraft_id
        for item in artifact.events
        if item.event_type is EventType.RECOVERY_COMPLETED
    ]
    launched = [
        item.aircraft_id
        for item in artifact.events
        if item.event_type is EventType.LAUNCH_COMPLETED
    ]
    assert recovered == ["A2", "A1"]
    assert launched == ["A1", "A2"]
