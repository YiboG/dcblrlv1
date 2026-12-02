from __future__ import annotations

import pytest

from deck_rl_v2.rl.four_stage_contracts import ActionType, EventType, TerminalReason
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import DeterministicFourStagePolicy

from scenario_fixtures import single_aircraft_scenario


def test_single_aircraft_full_flow_and_reward_identity() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    policy = DeterministicFourStagePolicy()
    rewards = []

    while not env.done:
        result = env.step(policy.choose(env.candidate_actions()))
        rewards.append(result.reward)

    assert env.terminal_reason is TerminalReason.SUCCESS
    assert env.makespan_min == pytest.approx(9.0)
    assert sum(rewards) == pytest.approx(-9.0)
    assert env.cumulative_reward == pytest.approx(-9.0)
    assert env.audit()["status"] == "PASS"

    completed = [
        (event.event_type, event.time_min)
        for event in env.episode_artifact().events
        if event.event_type
        in {
            EventType.RECOVERY_COMPLETED,
            EventType.OPERATION_COMPLETED,
            EventType.MOVEMENT_COMPLETED,
            EventType.LAUNCH_COMPLETED,
        }
    ]
    assert (EventType.RECOVERY_COMPLETED, 2.0) in completed
    assert (EventType.OPERATION_COMPLETED, 5.0) in completed
    assert (EventType.MOVEMENT_COMPLETED, 6.0) in completed
    assert (EventType.OPERATION_COMPLETED, 7.0) in completed
    assert (EventType.LAUNCH_COMPLETED, 9.0) in completed
    assert env.export_plan()["gate_times"] == {
        "aircraft_prepared:A1": 7.0,
        "all_recovered": 2.0,
        "batch_launch_barrier": 7.0,
        "second_stage_complete": 5.0,
    }
    assert [value for value in rewards if value == 0.0]
    assert all(value <= 0.0 for value in rewards)


def test_advance_only_charges_elapsed_time_once() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    recover = next(
        action
        for action in env.candidate_actions()
        if action.action_type is ActionType.RECOVER
    )
    start = env.step(recover)
    assert start.reward == 0.0
    advance = next(
        action
        for action in env.candidate_actions()
        if action.action_type is ActionType.ADVANCE
    )
    result = env.step(advance)
    assert result.elapsed_min == pytest.approx(2.0)
    assert result.reward == pytest.approx(-2.0)
    assert env.time_min == pytest.approx(2.0)
