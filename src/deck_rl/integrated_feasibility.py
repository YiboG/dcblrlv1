"""Feasibility certification and H-GAT-guided search for integrated scenarios.

A deadlock in :class:`DeckOperationEnv` means the hard-constraint action set is
empty.  It does **not** by itself prove that the scenario is infeasible: a
different earlier decision may still admit a complete plan.  This module makes
that distinction explicit:

* a heuristic rollout provides the incumbent (the rule plan);
* a bounded, incumbent-preserving beam search with H-GAT action scores tries to
  find a complete plan outside the rule trajectory;
* a scenario is *certified feasible* only when a complete plan is returned;
* the search reports ``budget_exhausted`` separately, so "not found within the
  budget" is never reported as "infeasible".

The guided search is the delivered feasibility guarantee: when the incumbent
succeeds it is returned unchanged; otherwise the search returns a complete plan
or a budget-limited non-witness.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .baseline import HeuristicPolicy
from .config import ScenarioConfig
from .env import DeckOperationEnv
from .graph_observation import build_graph_observation
from .hgat_policy import HGATPolicy
from .layout import LayoutGraph
from .search import BaselinePreservingBeamSolver

__all__ = [
    "FeasibilityResult",
    "HGATActionScorer",
    "heuristic_rollout",
    "solve_guided",
]


@dataclass(frozen=True)
class FeasibilityResult:
    status: str
    makespan_min: float | None
    steps: int
    source: str
    search_success: bool
    incumbent_success: bool
    budget_exhausted: bool
    expanded_transitions: int
    wall_seconds: float
    action_labels: tuple[str, ...] = ()
    attempts: tuple[dict[str, Any], ...] = ()

    @property
    def certified(self) -> bool:
        return self.status == "complete"


class HGATActionScorer:
    """Expose H-GAT logits as the beam-search action ranking."""

    def __init__(self, policy: HGATPolicy, layout: LayoutGraph):
        self.policy = policy
        self.layout = layout

    def scores(self, state, actions) -> tuple[float, ...]:
        observation = build_graph_observation(state, tuple(actions), self.layout)
        logits, _ = self.policy(observation)
        return tuple(float(value) for value in logits.detach().cpu().tolist())


def heuristic_rollout(
    config: ScenarioConfig, *, scenario_seed: int = 0
) -> tuple[str, float | None, tuple[str, ...]]:
    """Run the rule policy once and return its status, makespan and labels."""

    env = DeckOperationEnv(config, seed=scenario_seed)
    policy = HeuristicPolicy()
    labels: list[str] = []
    while not env.done:
        actions = env.candidate_actions()
        if not actions:
            break
        action = actions[policy.choose(env.observe(), actions)]
        labels.append(action.label)
        env.step(action)
    summary = env.summary()
    return str(summary["status"]), summary["makespan_min"], tuple(labels)


def solve_guided(
    config: ScenarioConfig,
    *,
    policy: HGATPolicy | None = None,
    scenario_seed: int = 0,
    beam_width: int = 20,
    branch_width: int = 5,
    max_expanded_transitions: int = 4000,
    completion_rollouts: int = 4,
    max_steps: int = 200,
) -> FeasibilityResult:
    """Return the rule incumbent when it succeeds, otherwise run guided search."""

    start = time.perf_counter()
    incumbent_status, incumbent_makespan, incumbent_labels = heuristic_rollout(
        config, scenario_seed=scenario_seed
    )
    if incumbent_status == "complete":
        return FeasibilityResult(
            status="complete",
            makespan_min=incumbent_makespan,
            steps=len(incumbent_labels),
            source="incumbent",
            search_success=False,
            incumbent_success=True,
            budget_exhausted=False,
            expanded_transitions=0,
            wall_seconds=time.perf_counter() - start,
            action_labels=incumbent_labels,
        )
    layout = LayoutGraph.from_scenario(config)
    guidance = HGATActionScorer(policy, layout) if policy is not None else None
    result = _search_once(
        config,
        guidance=guidance,
        scenario_seed=scenario_seed,
        beam_width=beam_width,
        branch_width=branch_width,
        max_expanded_transitions=max_expanded_transitions,
        completion_rollouts=completion_rollouts,
        max_steps=max_steps,
    )
    return replace(
        result,
        wall_seconds=time.perf_counter() - start,
        source=f"search:{'hgat' if policy is not None else 'heuristic'}",
    )


def solve_guided_portfolio(
    config: ScenarioConfig,
    *,
    policy: HGATPolicy | None = None,
    scenario_seed: int = 0,
    beam_width: int = 20,
    branch_width: int = 5,
    max_expanded_transitions: int = 4000,
    completion_rollouts: int = 4,
    max_steps: int = 200,
) -> FeasibilityResult:
    """Incumbent + H-GAT-guided search + heuristic-guided search.

    Guidance changes the beam order, so one guidance can miss a plan that the
    other finds.  The portfolio returns the first complete plan; a non-witness
    from every stage is reported as uncertified, never as infeasible.
    """

    start = time.perf_counter()
    incumbent_status, incumbent_makespan, incumbent_labels = heuristic_rollout(
        config, scenario_seed=scenario_seed
    )
    if incumbent_status == "complete":
        return FeasibilityResult(
            status="complete",
            makespan_min=incumbent_makespan,
            steps=len(incumbent_labels),
            source="incumbent",
            search_success=False,
            incumbent_success=True,
            budget_exhausted=False,
            expanded_transitions=0,
            wall_seconds=time.perf_counter() - start,
            action_labels=incumbent_labels,
        )
    layout = LayoutGraph.from_scenario(config)
    stages = []
    if policy is not None:
        stages.append(("hgat", HGATActionScorer(policy, layout)))
    stages.append(("heuristic", None))
    attempts: list[dict[str, Any]] = []
    best: FeasibilityResult | None = None
    for name, guidance in stages:
        result = _search_once(
            config,
            guidance=guidance,
            scenario_seed=scenario_seed,
            beam_width=beam_width,
            branch_width=branch_width,
            max_expanded_transitions=max_expanded_transitions,
            completion_rollouts=completion_rollouts,
            max_steps=max_steps,
        )
        attempts.append(
            {
                "guidance": name,
                "status": result.status,
                "expanded": result.expanded_transitions,
                "budget_exhausted": result.budget_exhausted,
            }
        )
        if result.status == "complete":
            return replace(
                result,
                wall_seconds=time.perf_counter() - start,
                source=f"search:{name}",
                attempts=tuple(attempts),
            )
        best = result
    assert best is not None
    return replace(
        best,
        wall_seconds=time.perf_counter() - start,
        source="uncertified",
        attempts=tuple(attempts),
    )


def _search_once(
    config: ScenarioConfig,
    *,
    guidance: HGATActionScorer | None,
    scenario_seed: int,
    beam_width: int,
    branch_width: int,
    max_expanded_transitions: int,
    completion_rollouts: int,
    max_steps: int,
) -> FeasibilityResult:
    start = time.perf_counter()
    solver = BaselinePreservingBeamSolver(
        guidance=guidance,
        beam_width=beam_width,
        branch_width=branch_width,
        max_steps=max_steps,
        max_expanded_transitions=max_expanded_transitions,
        completion_rollouts=completion_rollouts,
    )
    result = solver.solve(DeckOperationEnv(config, seed=scenario_seed))
    summary = result.summary()["solver"]
    selected = result.selected
    status = selected.environment.summary()["status"]
    return FeasibilityResult(
        status=str(status),
        makespan_min=selected.makespan_min,
        steps=len(selected.action_labels),
        source="search" if summary["search_success"] else "incumbent",
        search_success=bool(summary["search_success"]),
        incumbent_success=bool(summary["incumbent_success"]),
        budget_exhausted=bool(summary["budget_exhausted"]),
        expanded_transitions=int(summary["expanded_transitions"]),
        wall_seconds=time.perf_counter() - start,
        action_labels=selected.action_labels,
    )
