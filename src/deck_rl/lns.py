from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .baseline import HeuristicPolicy
from .domain import Action, ActionKind
from .env import DeckOperationEnv
from .interface import EnvState
from .search import (
    ActionScoreProvider,
    BaselinePreservingBeamSolver,
    HeuristicActionScorer,
    SearchTrajectory,
)
from .solution_order import compare_solution_quality


@dataclass(frozen=True)
class LNSNeighborhood:
    """One prefix-fixed destroy neighborhood proposed from a complete plan."""

    decision_index: int
    operator: str
    aircraft_id: str | None
    incumbent_action: str
    alternative_actions: tuple[str, ...]
    relation_advantage: float
    priority: float


@dataclass(frozen=True)
class LNSIteration:
    """Auditable outcome of one destroy/repair iteration."""

    iteration: int
    neighborhoods_considered: int
    repairs_attempted: int
    successful_repairs: int
    accepted: bool
    incumbent_before_min: float | None
    incumbent_after_min: float | None
    accepted_operator: str | None
    accepted_decision_index: int | None
    accepted_action: str | None


@dataclass(frozen=True)
class ImprovementPreference:
    """Accepted local improvement used to train the relation action ranker."""

    state: EnvState
    actions: tuple[Action, ...]
    preferred_action_index: int
    baseline_action_index: int
    rescued_failure: bool
    makespan_gain_min: float | None


@dataclass(frozen=True)
class RLNSSearchResult:
    """Global rule incumbent and the safely selected RL-LNS solution."""

    selected: SearchTrajectory
    rule_incumbent: SearchTrajectory
    selected_source: str
    iterations: tuple[LNSIteration, ...]
    neighborhoods_generated: int
    repairs_attempted: int
    successful_repairs: int
    preferences: tuple[ImprovementPreference, ...]

    @property
    def guarantee_satisfied(self) -> bool:
        return compare_solution_quality(self.selected, self.rule_incumbent) <= 0

    def summary(self) -> dict:
        payload = self.selected.environment.summary()
        payload["solver"] = {
            "name": "incumbent_preserving_relation_guided_lns",
            "selected_source": self.selected_source,
            "rule_success": self.rule_incumbent.success,
            "rule_makespan_min": self.rule_incumbent.makespan_min,
            "selected_success": self.selected.success,
            "selected_makespan_min": self.selected.makespan_min,
            "success_and_makespan_not_worse_than_rule": self.guarantee_satisfied,
            "neighborhoods_generated": self.neighborhoods_generated,
            "repairs_attempted": self.repairs_attempted,
            "successful_repairs": self.successful_repairs,
            "accepted_preference_count": len(self.preferences),
            "iterations": [item.__dict__ for item in self.iterations],
        }
        return payload


class RelationGuidedLNSSolver:
    """Prefix-fixing LNS whose destroy choices are ranked by a relation policy.

    Each neighborhood freezes an accepted plan prefix, replaces one material
    parking/support/relocation/launch decision, and repairs the entire remaining
    suffix. Failed or slower repairs are discarded against the global rule
    incumbent, preserving the deployment-level safety guarantee.
    """

    _OPERATOR_WEIGHT = {
        ActionKind.PARK: 3.0,
        ActionKind.RELOCATE: 3.0,
        ActionKind.START_TASK: 2.0,
        ActionKind.LAUNCH: 2.0,
    }

    def __init__(
        self,
        *,
        baseline: HeuristicPolicy | None = None,
        guidance: ActionScoreProvider | None = None,
        iterations: int = 2,
        neighborhoods_per_iteration: int = 4,
        alternatives_per_neighborhood: int = 1,
        max_steps: int = 200,
        repair_expansions: int = 0,
        repair_beam_width: int = 2,
        repair_branch_width: int = 2,
        repair_completion_rollouts: int = 1,
    ):
        if iterations <= 0 or neighborhoods_per_iteration <= 0:
            raise ValueError("iterations and neighborhoods_per_iteration must be positive")
        if alternatives_per_neighborhood <= 0 or max_steps <= 0:
            raise ValueError("alternatives_per_neighborhood and max_steps must be positive")
        if repair_expansions < 0:
            raise ValueError("repair_expansions cannot be negative")
        self.baseline = baseline or HeuristicPolicy()
        self.guidance = guidance or HeuristicActionScorer(self.baseline)
        self.iteration_limit = int(iterations)
        self.neighborhoods_per_iteration = int(neighborhoods_per_iteration)
        self.alternatives_per_neighborhood = int(alternatives_per_neighborhood)
        self.max_steps = int(max_steps)
        self.repair_expansions = int(repair_expansions)
        self.repair_beam_width = int(repair_beam_width)
        self.repair_branch_width = int(repair_branch_width)
        self.repair_completion_rollouts = int(repair_completion_rollouts)

    def solve(self, environment: DeckOperationEnv) -> RLNSSearchResult:
        """Run LNS on independent snapshots without mutating ``environment``."""

        rule_incumbent = self._rollout(environment.fork())
        current = rule_incumbent
        iteration_records: list[LNSIteration] = []
        neighborhoods_generated = 0
        repairs_attempted = 0
        successful_repairs = 0
        seen_plans = {current.action_labels}
        preferences: list[ImprovementPreference] = []

        for iteration in range(1, self.iteration_limit + 1):
            neighborhoods = self.extract_neighborhoods(environment, current)
            neighborhoods_generated += len(neighborhoods)
            selected_neighborhoods = neighborhoods[: self.neighborhoods_per_iteration]
            before = current
            best = current
            accepted_neighborhood: LNSNeighborhood | None = None
            accepted_action: str | None = None
            accepted_preference_source: tuple[EnvState, tuple[Action, ...], str, str] | None = None
            iteration_repairs = 0
            iteration_successes = 0

            for neighborhood in selected_neighborhoods:
                prefix_env = self._replay_prefix(
                    environment,
                    current.action_labels[: neighborhood.decision_index],
                )
                if prefix_env is None:
                    continue
                actions = prefix_env.candidate_actions()
                action_by_label = {action.label: action for action in actions}
                for label in neighborhood.alternative_actions[: self.alternatives_per_neighborhood]:
                    alternative = action_by_label.get(label)
                    if alternative is None:
                        continue
                    iteration_repairs += 1
                    repairs_attempted += 1
                    candidate = self._repair(
                        prefix_env,
                        current.action_labels[: neighborhood.decision_index],
                        alternative,
                    )
                    if candidate.success:
                        iteration_successes += 1
                        successful_repairs += 1
                    if candidate.action_labels in seen_plans:
                        continue
                    seen_plans.add(candidate.action_labels)
                    if self._strictly_better(candidate, best):
                        best = candidate
                        accepted_neighborhood = neighborhood
                        accepted_action = label
                        accepted_preference_source = (
                            prefix_env.observe(),
                            tuple(actions),
                            label,
                            neighborhood.incumbent_action,
                        )

            accepted = best is not current
            if accepted:
                current = best
                assert accepted_preference_source is not None
                preference_state, preference_actions, preferred_label, baseline_label = (
                    accepted_preference_source
                )
                label_to_index = {
                    action.label: index for index, action in enumerate(preference_actions)
                }
                preferences.append(
                    ImprovementPreference(
                        state=preference_state,
                        actions=preference_actions,
                        preferred_action_index=label_to_index[preferred_label],
                        baseline_action_index=label_to_index[baseline_label],
                        rescued_failure=best.success and not before.success,
                        makespan_gain_min=(
                            before.makespan_min - best.makespan_min
                            if before.makespan_min is not None and best.makespan_min is not None
                            else None
                        ),
                    )
                )
            iteration_records.append(
                LNSIteration(
                    iteration=iteration,
                    neighborhoods_considered=len(selected_neighborhoods),
                    repairs_attempted=iteration_repairs,
                    successful_repairs=iteration_successes,
                    accepted=accepted,
                    incumbent_before_min=before.makespan_min,
                    incumbent_after_min=current.makespan_min,
                    accepted_operator=accepted_neighborhood.operator if accepted_neighborhood else None,
                    accepted_decision_index=(
                        accepted_neighborhood.decision_index if accepted_neighborhood else None
                    ),
                    accepted_action=accepted_action,
                )
            )
            if not accepted:
                break

        selected_source = "lns" if current is not rule_incumbent else "rule_incumbent"
        result = RLNSSearchResult(
            selected=current,
            rule_incumbent=rule_incumbent,
            selected_source=selected_source,
            iterations=tuple(iteration_records),
            neighborhoods_generated=neighborhoods_generated,
            repairs_attempted=repairs_attempted,
            successful_repairs=successful_repairs,
            preferences=tuple(preferences),
        )
        if not result.guarantee_satisfied:
            raise AssertionError("RL-LNS incumbent-preserving invariant violated")
        return result

    def extract_neighborhoods(
        self,
        environment: DeckOperationEnv,
        trajectory: SearchTrajectory,
    ) -> tuple[LNSNeighborhood, ...]:
        """Replay a plan and rank material decision neighborhoods by RL disagreement."""

        replay = environment.fork()
        neighborhoods: list[LNSNeighborhood] = []
        for decision_index, label in enumerate(trajectory.action_labels):
            if replay.observe().done:
                break
            actions = replay.candidate_actions()
            incumbent_index = next(
                (index for index, action in enumerate(actions) if action.label == label),
                None,
            )
            if incumbent_index is None:
                break
            incumbent_action = actions[incumbent_index]
            alternative_indices = self._compatible_alternatives(incumbent_action, actions)
            if alternative_indices:
                scores = np.asarray(self.guidance.scores(replay.observe(), actions), dtype=np.float64)
                if scores.shape != (len(actions),) or not np.all(np.isfinite(scores)):
                    raise ValueError("guidance must return one finite score per candidate action")
                alternative_indices.sort(key=lambda index: (-scores[index], actions[index].label))
                best_alternative = alternative_indices[0]
                advantage = float(scores[best_alternative] - scores[incumbent_index])
                operator_weight = self._OPERATOR_WEIGHT.get(incumbent_action.kind, 0.0)
                # Earlier changes expose a larger repair neighborhood; a bounded
                # tail term breaks ties without overwhelming learned disagreement.
                tail_fraction = 1.0 - decision_index / max(1, len(trajectory.action_labels))
                neighborhoods.append(
                    LNSNeighborhood(
                        decision_index=decision_index,
                        operator=incumbent_action.kind.value,
                        aircraft_id=incumbent_action.aircraft_id,
                        incumbent_action=incumbent_action.label,
                        alternative_actions=tuple(actions[index].label for index in alternative_indices),
                        relation_advantage=advantage,
                        priority=advantage + operator_weight + 0.25 * tail_fraction,
                    )
                )
            replay.step(incumbent_action)

        neighborhoods.sort(
            key=lambda item: (-item.priority, item.decision_index, item.incumbent_action)
        )
        return tuple(neighborhoods)

    def _repair(
        self,
        prefix_env: DeckOperationEnv,
        prefix_labels: tuple[str, ...],
        alternative: Action,
    ) -> SearchTrajectory:
        child = prefix_env.fork()
        child.step(alternative)
        fixed_labels = prefix_labels + (alternative.label,)
        remaining_steps = max(1, self.max_steps - len(fixed_labels))
        if self.repair_expansions == 0:
            return self._rollout(child, prefix=fixed_labels, step_limit=remaining_steps)

        repair_solver = BaselinePreservingBeamSolver(
            baseline=self.baseline,
            guidance=self.guidance,
            beam_width=self.repair_beam_width,
            branch_width=self.repair_branch_width,
            max_steps=remaining_steps,
            max_expanded_transitions=self.repair_expansions,
            completion_rollouts=self.repair_completion_rollouts,
        )
        repair = repair_solver.solve(child)
        return SearchTrajectory(
            repair.selected.environment,
            fixed_labels + repair.selected.action_labels,
        )

    def _rollout(
        self,
        environment: DeckOperationEnv,
        *,
        prefix: tuple[str, ...] = (),
        step_limit: int | None = None,
    ) -> SearchTrajectory:
        labels = list(prefix)
        limit = self.max_steps - len(prefix) if step_limit is None else step_limit
        for _ in range(max(0, limit)):
            state = environment.observe()
            if state.done:
                break
            actions = environment.candidate_actions()
            if not actions:
                break
            index = self.baseline.choose(state, actions)
            labels.append(actions[index].label)
            environment.step(actions[index])
        return SearchTrajectory(environment, tuple(labels))

    @staticmethod
    def _compatible_alternatives(
        incumbent: Action,
        actions: Sequence[Action],
    ) -> list[int]:
        if incumbent.kind == ActionKind.ADVANCE:
            return []
        alternatives: list[int] = []
        for index, action in enumerate(actions):
            if action.label == incumbent.label or action.kind != incumbent.kind:
                continue
            if incumbent.kind == ActionKind.PARK and action.aircraft_id != incumbent.aircraft_id:
                continue
            if (
                incumbent.kind == ActionKind.START_TASK
                and action.task_type != incumbent.task_type
            ):
                continue
            # Prefer changing the same aircraft's spatial target, but admit a
            # different aircraft as a launch/relocation ordering neighborhood.
            alternatives.append(index)
        return alternatives

    @staticmethod
    def _replay_prefix(
        environment: DeckOperationEnv,
        labels: Sequence[str],
    ) -> DeckOperationEnv | None:
        replay = environment.fork()
        for label in labels:
            if replay.observe().done:
                return None
            action = next(
                (item for item in replay.candidate_actions() if item.label == label),
                None,
            )
            if action is None:
                return None
            replay.step(action)
        return replay

    @staticmethod
    def _strictly_better(candidate: SearchTrajectory, incumbent: SearchTrajectory) -> bool:
        # Stable action-label tie-breaking is deliberately excluded here: an
        # accepted LNS move becomes a preference-training example and therefore
        # must represent a real completion/makespan improvement.
        return compare_solution_quality(candidate, incumbent) < 0
