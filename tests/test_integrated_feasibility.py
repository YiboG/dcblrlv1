from __future__ import annotations

import pytest

from deck_rl import load_scenario
from deck_rl.hgat_policy import load_hgat_policy
from deck_rl.integrated_feasibility import (
    FeasibilityResult,
    heuristic_rollout,
    solve_guided,
    solve_guided_portfolio,
)
from deck_rl.integrated_training import build_training_scenario


TEMPLATE = "configs/integrated_rl_training.yaml"
CHECKPOINT = "output/integrated/checkpoints/hgat_bc.pt"


def test_heuristic_incumbent_is_returned_without_search() -> None:
    template = load_scenario(TEMPLATE)
    config = build_training_scenario(template, 4, 9000)
    result = solve_guided(config, policy=None, scenario_seed=9000)
    assert result.source == "incumbent"
    assert result.certified
    assert result.expanded_transitions == 0
    status, makespan, labels = heuristic_rollout(config, scenario_seed=9000)
    assert status == "complete"
    assert result.makespan_min == pytest.approx(makespan)
    assert result.steps == len(labels)


def test_portfolio_falls_back_when_hgat_guidance_misses(monkeypatch) -> None:
    template = load_scenario(TEMPLATE)
    config = build_training_scenario(template, 4, 5000)  # rule fails on this seed
    policy = load_hgat_policy(CHECKPOINT)
    calls: list[str] = []

    def fake_search_once(config, *, guidance, scenario_seed, **kwargs):
        name = "hgat" if guidance is not None else "heuristic"
        calls.append(name)
        if name == "hgat":
            return FeasibilityResult(
                status="deadlock",
                makespan_min=None,
                steps=12,
                source="search",
                search_success=False,
                incumbent_success=False,
                budget_exhausted=False,
                expanded_transitions=12,
                wall_seconds=0.0,
            )
        return FeasibilityResult(
            status="complete",
            makespan_min=25.0,
            steps=37,
            source="search",
            search_success=True,
            incumbent_success=False,
            budget_exhausted=False,
            expanded_transitions=20,
            wall_seconds=0.0,
        )

    monkeypatch.setattr("deck_rl.integrated_feasibility._search_once", fake_search_once)
    result = solve_guided_portfolio(config, policy=policy, scenario_seed=5000)
    assert calls == ["hgat", "heuristic"]
    assert result.certified
    assert result.source == "search:heuristic"
    assert len(result.attempts) == 2
    assert result.attempts[0]["guidance"] == "hgat"


def test_portfolio_reports_uncertified_not_infeasible(monkeypatch) -> None:
    template = load_scenario(TEMPLATE)
    config = build_training_scenario(template, 4, 5000)
    policy = load_hgat_policy(CHECKPOINT)

    def fake_search_once(config, *, guidance, scenario_seed, **kwargs):
        return FeasibilityResult(
            status="deadlock",
            makespan_min=None,
            steps=12,
            source="search",
            search_success=False,
            incumbent_success=False,
            budget_exhausted=False,
            expanded_transitions=12,
            wall_seconds=0.0,
        )

    monkeypatch.setattr("deck_rl.integrated_feasibility._search_once", fake_search_once)
    result = solve_guided_portfolio(config, policy=policy, scenario_seed=5000)
    assert not result.certified
    assert result.source == "uncertified"
    assert result.budget_exhausted is False
