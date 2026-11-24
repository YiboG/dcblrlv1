from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    TerminalReason,
    TruncationReason,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv, four_stage_td_target
from deck_rl_v2.rl.four_stage_policy import (
    DeterministicFourStagePolicy,
    run_deterministic_episode,
)

from scenario_fixtures import single_aircraft_scenario


def test_no_future_event_is_true_deadlock() -> None:
    env = FourStageEventEnv(single_aircraft_scenario(include_support_route=False))
    policy = DeterministicFourStagePolicy()
    last = None
    while not env.done:
        last = env.step(policy.choose(env.candidate_actions()))
    assert last is not None
    assert env.terminal_reason is TerminalReason.DEADLOCK
    assert last.terminated
    assert not last.truncated
    assert not last.bootstrap_required
    assert env.time_min == pytest.approx(5.0)
    assert env.cumulative_reward == pytest.approx(-105.0)


def test_forced_fixed_arrival_without_route_is_task_failure() -> None:
    scenario = single_aircraft_scenario()
    scenario = replace(
        scenario,
        routes=tuple(
            route for route in scenario.routes if route.origin_id != "RECOVERY_ENTRY"
        ),
    )
    env = FourStageEventEnv(scenario)
    assert env.terminal_reason is TerminalReason.TASK_FAILURE
    assert env.terminated
    assert not env.truncated
    assert env.cumulative_reward == -scenario.config.failure_penalty


def test_external_truncation_bootstraps_but_true_terminal_does_not() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    truncated = env.truncate(
        TruncationReason.EXTERNAL_STEP_LIMIT,
        detail="acceptance step limit",
    )
    assert truncated.end.terminal_reason is TerminalReason.EXTERNAL_TRUNCATION
    assert not truncated.terminated
    assert truncated.truncated
    assert truncated.bootstrap_required

    transition = replace(truncated, reward=-2.0)
    assert four_stage_td_target(transition, 7.0) == pytest.approx(5.0)

    terminal_env = FourStageEventEnv(single_aircraft_scenario())
    terminal = terminal_env.fail_task("injected execution failure")
    terminal = replace(terminal, reward=-2.0)
    assert terminal.terminated
    assert not terminal.bootstrap_required
    assert four_stage_td_target(terminal, 7.0) == pytest.approx(-2.0)
    assert terminal_env.audit()["status"] == "FAIL"


def test_rule_rollout_step_limit_uses_external_truncation() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    artifact = run_deterministic_episode(env, max_decisions=1)
    assert artifact.end.terminal_reason is TerminalReason.EXTERNAL_TRUNCATION
    assert not artifact.end.terminated
    assert artifact.end.truncated
    assert artifact.end.bootstrap_allowed


def test_action_contract_contains_all_six_action_families_over_episode() -> None:
    env = FourStageEventEnv(single_aircraft_scenario())
    policy = DeterministicFourStagePolicy()
    seen = set()
    while not env.done:
        action = policy.choose(env.candidate_actions())
        seen.add(action.action_type)
        env.step(action)
    assert seen == {
        ActionType.RECOVER,
        ActionType.MOVE,
        ActionType.START_TASK,
        ActionType.CHANGE_STATE,
        ActionType.LAUNCH,
        ActionType.ADVANCE,
    }
