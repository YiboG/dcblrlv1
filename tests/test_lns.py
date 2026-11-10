from __future__ import annotations

import torch

from deck_rl import DeckOperationEnv, RelationGuidedLNSSolver, load_scenario
from deck_rl.cli import build_parser
from deck_rl.lns import ImprovementPreference
from deck_rl.observation import build_observation
from deck_rl.policy import MaskedPPOPolicy
from deck_rl.rank_training import RelationRankTrainer


CONFIG = "configs/ford_one_stop.yaml"


def test_lns_preserves_input_and_rule_incumbent_guarantee() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    initial_key = env.state_key()
    solver = RelationGuidedLNSSolver(
        iterations=1,
        neighborhoods_per_iteration=1,
        alternatives_per_neighborhood=1,
        max_steps=200,
        repair_expansions=0,
    )

    result = solver.solve(env)

    assert env.state_key() == initial_key
    assert result.guarantee_satisfied
    assert result.rule_incumbent.success
    assert result.selected.success
    assert result.selected.makespan_min <= result.rule_incumbent.makespan_min + 1e-9
    assert result.summary()["solver"]["success_and_makespan_not_worse_than_rule"]


def test_relation_rank_training_increases_accepted_action_margin() -> None:
    torch.manual_seed(7)
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    state = env.observe()
    actions = env.candidate_actions()
    assert len(actions) >= 2
    preference = ImprovementPreference(
        state=state,
        actions=actions,
        preferred_action_index=1,
        baseline_action_index=0,
        rescued_failure=False,
        makespan_gain_min=2.0,
    )
    policy = MaskedPPOPolicy(hidden_dim=16, relation_aware=True)
    observation = build_observation(state, actions)
    with torch.no_grad():
        initial_logits, _ = policy(observation)
        initial_margin = float(initial_logits[1] - initial_logits[0])

    stats = RelationRankTrainer(
        policy,
        learning_rate=5e-3,
        preferred_bc_coef=0.0,
        seed=7,
    ).fit([preference], epochs=12)

    with torch.no_grad():
        final_logits, _ = policy(observation)
        final_margin = float(final_logits[1] - final_logits[0])
    assert stats.examples == 1
    assert final_margin > initial_margin
    assert stats.final_mean_margin > stats.initial_mean_margin
    assert stats.final_pair_accuracy == 1.0


def test_cli_exposes_lns_search_evaluation_and_rank_training() -> None:
    parser = build_parser()
    lns = parser.parse_args(["lns", "--lns-iterations", "3"])
    evaluate = parser.parse_args(["evaluate-lns", "--episodes", "4"])
    train = parser.parse_args(["train-lns-ranker", "--epochs", "5"])

    assert lns.lns_iterations == 3
    assert evaluate.episodes == 4
    assert train.epochs == 5
