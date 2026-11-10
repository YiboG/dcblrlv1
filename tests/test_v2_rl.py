from __future__ import annotations

from pathlib import Path

import pytest

from deck_rl_v2.program import ProgramRequest
from deck_rl_v2.rl.dispatch import collect_dispatch
from deck_rl_v2.rl.env import SlotAllocationEnv
from deck_rl_v2.rl.integration import report_from_fixed_recovery
from deck_rl_v2.rl.policy import SlotActorCritic, load_policy, save_policy
from deck_rl_v2.scenario import load_scenario_v2
from deck_rl_v2.two_phase import _load_travel, assign_two_phase_slots, greedy_two_phase

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_expert_slot_rollout_is_feasible_for_default_scenarios() -> None:
    for name in ("deck_v2_4ac", "deck_v2_15ac"):
        scenario = load_scenario_v2(CONFIGS / f"{name}.yaml")
        env = SlotAllocationEnv(scenario)
        while not env.done:
            candidates = env.candidate_slots()
            index = env.expert_action_index()
            assert candidates
            assert index is not None
            env.step(candidates[index])
        assert env.outcome is not None
        assert env.outcome.valid
        assert env.outcome.feasible
        assert len(env.outcome.assignment) == len(scenario.fleet)


def test_row_order_mask_rejects_a_nearer_slot_after_a_near_slot() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    env = SlotAllocationEnv(scenario)

    env.step("R101")

    rows = {
        scenario.slot_by_id[slot_id].row
        for slot_id in env.candidate_slots()
    }
    assert "R1" not in rows


def test_b1_expert_rollout_chooses_both_recovery_and_launch_slots() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    env = SlotAllocationEnv(scenario, launch_actions=True)
    while not env.done:
        candidates = env.candidate_slots()
        index = env.expert_action_index()
        assert candidates
        assert index is not None
        env.step(candidates[index])

    assert env.outcome is not None
    assert env.outcome.valid
    assert env.outcome.feasible
    assert len(env.outcome.launch_assignment) == len(scenario.fleet)


def test_dispatch_action_zero_reproduces_the_default_schedule() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    travel = _load_travel(scenario)
    recovery = assign_two_phase_slots(scenario)
    assert recovery is not None
    baseline = greedy_two_phase(scenario, travel, recovery)
    assert baseline.feasible

    class ZeroPolicy:
        def act(self, observation, *, deterministic=False, device="cpu"):
            return 0, 0.0, 0.0

    allocation, transitions, baseline_makespan = collect_dispatch(
        scenario,
        ZeroPolicy(),
        travel=travel,
        fixed_recovery=recovery,
        fixed_launch=baseline.launch_assignments,
        deterministic=True,
    )

    assert allocation.feasible
    assert allocation.makespan_min == pytest.approx(baseline_makespan)
    assert transitions
    assert transitions[-1].done is True


def test_expert_assignment_builds_an_audited_rl_report() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    env = SlotAllocationEnv(scenario)
    while not env.done:
        candidates = env.candidate_slots()
        index = env.expert_action_index()
        assert index is not None
        env.step(candidates[index])
    assert env.outcome is not None

    report = report_from_fixed_recovery(scenario, env.outcome.assignment)

    assert report is not None
    assert report.feasible
    assert report.plan is not None
    assert report.candidate_source == "rl"
    assert report.plan.makespan_min > 0


def test_slot_policy_checkpoint_round_trip(tmp_path) -> None:
    policy = SlotActorCritic(hidden_dim=32)
    target = tmp_path / "policy.pt"

    save_policy(policy, target, metadata={"hidden_dim": 32, "stage": "A"})
    loaded, metadata = load_policy(target)

    assert metadata["stage"] == "A"
    for left, right in zip(policy.state_dict().values(), loaded.state_dict().values()):
        assert left.shape == right.shape


def test_program_options_carry_rl_candidate_settings() -> None:
    request = ProgramRequest.from_dict(
        {
            "schema": "deck-v2-program/1",
            "scenario": "configs/deck_v2_4ac.yaml",
            "options": {
                "rl_candidate": True,
                "rl_policy_path": "output/v2/rl/policy.pt",
                "rl_device": "cpu",
                "rl_launch_actions": False,
                "rl_dispatch_actions": True,
            },
        }
    )

    assert request.options.rl_candidate is True
    assert request.options.rl_policy_path == "output/v2/rl/policy.pt"
    assert request.options.rl_dispatch_actions is True
    assert request.to_dict()["options"]["rl_candidate"] is True
    assert request.to_dict()["options"]["rl_dispatch_actions"] is True
