from __future__ import annotations

from deck_rl import BaselinePreservingBeamSolver, DeckOperationEnv, load_scenario
from deck_rl.cli import build_parser
from deck_rl.domain import Action
from deck_rl.interface import EnvState


CONFIG = "configs/ford_one_stop.yaml"


class ReverseCatalogScorer:
    """Adversarial guidance used to verify that the rule incumbent is retained."""

    def scores(self, state: EnvState, actions: tuple[Action, ...]) -> tuple[float, ...]:
        del state
        return tuple(float(index) for index in range(len(actions)))


def test_safe_beam_search_does_not_mutate_input_or_degrade_rule_solution() -> None:
    env = DeckOperationEnv(load_scenario(CONFIG), seed=0)
    initial_key = env.state_key()
    solver = BaselinePreservingBeamSolver(
        guidance=ReverseCatalogScorer(),
        beam_width=2,
        branch_width=2,
        max_steps=200,
        max_expanded_transitions=6,
        completion_rollouts=0,
    )

    result = solver.solve(env)

    assert env.state_key() == initial_key
    assert result.incumbent.success
    assert result.selected.success
    assert result.guarantee_satisfied
    assert result.selected.makespan_min is not None
    assert result.incumbent.makespan_min is not None
    assert result.selected.makespan_min <= result.incumbent.makespan_min + 1e-9
    assert result.expanded_transitions > 0
    assert result.summary()["solver"]["success_and_makespan_not_worse_than_incumbent"]


def test_default_rule_guidance_is_deterministic() -> None:
    config = load_scenario(CONFIG)
    # A bounded prefix is enough to test determinism without duplicating two
    # complete geometry-heavy rollouts in the unit suite.
    solver = BaselinePreservingBeamSolver(
        beam_width=1,
        branch_width=1,
        max_steps=5,
        max_expanded_transitions=5,
    )

    first = solver.solve(DeckOperationEnv(config, seed=0))
    second = solver.solve(DeckOperationEnv(config, seed=0))

    assert first.selected.action_labels == second.selected.action_labels
    assert first.selected.makespan_min == second.selected.makespan_min
    assert first.incumbent.action_labels == second.incumbent.action_labels


def test_search_commands_expose_explicit_anytime_budgets() -> None:
    parser = build_parser()
    search = parser.parse_args(["search", "--max-expansions", "7"])
    evaluate = parser.parse_args(["evaluate-search", "--episodes", "3", "--max-expansions", "5"])

    assert search.max_expansions == 7
    assert evaluate.episodes == 3
    assert evaluate.max_expansions == 5
