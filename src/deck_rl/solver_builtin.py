from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .baseline import HeuristicPolicy, RandomMaskedPolicy
from .interface import ActionSelector, DeckEnvironment
from .lns import RelationGuidedLNSSolver
from .observation import build_observation
from .policy import load_policy
from .search import BaselinePreservingBeamSolver, PolicyActionScorer
from .solver import SolverOutcome, SolverRegistry


def _integer(options: Mapping[str, Any], name: str, default: int) -> int:
    return int(options.get(name, default))


def _number(options: Mapping[str, Any], name: str, default: float) -> float:
    return float(options.get(name, default))


@dataclass
class _PolicySolver:
    name: str
    label: str
    selector: ActionSelector
    max_steps: int = 200

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

    def solve(self, environment: DeckEnvironment) -> SolverOutcome:
        state = environment.observe()
        step_count = 0
        no_candidate_actions = False
        while not state.done and step_count < self.max_steps:
            actions = environment.candidate_actions()
            if not actions:
                no_candidate_actions = True
                break
            index = self.selector.choose(state, actions)
            state = environment.step(actions[index]).state
            step_count += 1
        return SolverOutcome(
            schedule=environment.summary(),
            algorithm=self.name,
            label=self.label,
            metrics={
                "step_count": step_count,
                "step_limit": self.max_steps,
                "step_limit_reached": not state.done and step_count >= self.max_steps,
                "no_candidate_actions": no_candidate_actions,
            },
        )


class _LearnedSelector:
    def __init__(self, checkpoint: str, device: str) -> None:
        self.policy = load_policy(checkpoint, device=device)

    def choose(self, state, actions) -> int:
        observation = build_observation(state, actions)
        index, _, _ = self.policy.act(observation, deterministic=True)
        return int(index)


@dataclass
class _LegacySolverAdapter:
    name: str
    label: str
    solver: Any

    def solve(self, environment: DeckEnvironment) -> SolverOutcome:
        result = self.solver.solve(environment)
        summary = result.summary()
        metrics = dict(summary.pop("solver", {}))
        return SolverOutcome(summary, self.name, self.label, metrics)


def _policy_factory(name: str, label: str, selector_factory):
    return lambda options: _PolicySolver(
        name,
        label,
        selector_factory(options),
        _integer(options, "max_steps", 200),
    )


def _ppo_factory(options: Mapping[str, Any]) -> _PolicySolver:
    checkpoint = str(options.get("checkpoint") or "")
    if not checkpoint:
        raise ValueError("solver ppo requires option checkpoint=<path>")
    return _PolicySolver(
        "ppo",
        "Masked PPO",
        _LearnedSelector(checkpoint, str(options.get("device", "auto"))),
        _integer(options, "max_steps", 200),
    )


def _beam_factory(options: Mapping[str, Any]) -> _LegacySolverAdapter:
    checkpoint = options.get("checkpoint")
    guidance = (
        PolicyActionScorer(load_policy(str(checkpoint), device=str(options.get("device", "auto"))))
        if checkpoint
        else None
    )
    solver = BaselinePreservingBeamSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        beam_width=_integer(options, "beam_width", 8),
        branch_width=_integer(options, "branch_width", 3),
        max_steps=_integer(options, "max_steps", 200),
        max_expanded_transitions=_integer(options, "max_expansions", 128),
        completion_rollouts=_integer(options, "completion_rollouts", 1),
        guidance_weight_min=_number(options, "guidance_weight", 0.1),
    )
    return _LegacySolverAdapter("beam", "Safe Beam Search", solver)


def _lns_factory(options: Mapping[str, Any]) -> _LegacySolverAdapter:
    checkpoint = options.get("checkpoint")
    guidance = (
        PolicyActionScorer(load_policy(str(checkpoint), device=str(options.get("device", "auto"))))
        if checkpoint
        else None
    )
    solver = RelationGuidedLNSSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        iterations=_integer(options, "iterations", 2),
        neighborhoods_per_iteration=_integer(options, "neighborhoods", 4),
        alternatives_per_neighborhood=_integer(options, "alternatives", 1),
        max_steps=_integer(options, "max_steps", 200),
        repair_expansions=_integer(options, "repair_expansions", 0),
        repair_beam_width=_integer(options, "repair_beam_width", 2),
        repair_branch_width=_integer(options, "repair_branch_width", 2),
        repair_completion_rollouts=_integer(options, "repair_completion_rollouts", 1),
    )
    return _LegacySolverAdapter("lns", "Relation-guided LNS", solver)


def register_builtin_solvers(registry: SolverRegistry) -> None:
    registry.register(
        "heuristic",
        _policy_factory("heuristic", "Heuristic", lambda options: HeuristicPolicy()),
        label="Heuristic",
    )
    registry.register(
        "random",
        _policy_factory(
            "random",
            "Random masked policy",
            lambda options: RandomMaskedPolicy(seed=_integer(options, "seed", 0)),
        ),
        label="Random masked policy",
    )
    registry.register("ppo", _ppo_factory, label="Masked PPO")
    registry.register("beam", _beam_factory, label="Safe Beam Search")
    registry.register("lns", _lns_factory, label="Relation-guided LNS")
