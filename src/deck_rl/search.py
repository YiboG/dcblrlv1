from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Protocol, Sequence

import numpy as np
import torch

from .baseline import HeuristicPolicy
from .domain import Action, ActionKind, TaskState
from .env import DeckOperationEnv
from .interface import EnvState
from .observation import build_observation
from .policy import MaskedPPOPolicy
from .solution_order import compare_solution_quality, select_preferred_solution


class ActionScoreProvider(Protocol):
    """Policy-neutral interface for guiding search expansion."""

    def scores(self, state: EnvState, actions: Sequence[Action]) -> Sequence[float]:
        """Return one score per action; larger values are preferred."""

        ...


@dataclass(frozen=True)
class HeuristicActionScorer:
    """Expose the deterministic rule ordering as numeric search guidance."""

    policy: HeuristicPolicy

    def scores(self, state: EnvState, actions: Sequence[Action]) -> tuple[float, ...]:
        ranking = self.policy.rank(state, actions)
        scores = [0.0] * len(actions)
        for rank, index in enumerate(ranking):
            scores[index] = -float(rank)
        return tuple(scores)


@dataclass(frozen=True)
class PolicyActionScorer:
    """Use a trained masked policy as a search ranker, not a rollout controller."""

    policy: MaskedPPOPolicy

    @torch.no_grad()
    def scores(self, state: EnvState, actions: Sequence[Action]) -> tuple[float, ...]:
        observation = build_observation(state, tuple(actions))
        logits, _ = self.policy(observation)
        return tuple(float(value) for value in logits.detach().cpu().tolist())


@dataclass
class SearchTrajectory:
    """A complete or bounded rollout together with its simulator snapshot."""

    environment: DeckOperationEnv
    action_labels: tuple[str, ...]

    @property
    def success(self) -> bool:
        state = self.environment.observe()
        return state.done and not state.deadlocked

    @property
    def makespan_min(self) -> float | None:
        return self.environment.makespan_min


@dataclass(frozen=True)
class BeamSearchResult:
    """Result of incumbent-preserving search and its auditable guarantee data."""

    selected: SearchTrajectory
    incumbent: SearchTrajectory
    best_search: SearchTrajectory | None
    selected_source: str
    expanded_transitions: int
    unique_states: int
    beam_width: int
    branch_width: int
    expansion_budget: int | None
    budget_exhausted: bool
    completion_rollouts: int
    completion_transitions: int

    @property
    def guarantee_satisfied(self) -> bool:
        """Whether the selected output is no worse than a successful incumbent."""

        return compare_solution_quality(self.selected, self.incumbent) <= 0

    def summary(self) -> dict:
        """Return the selected schedule plus search and guarantee diagnostics."""

        payload = self.selected.environment.summary()
        payload["solver"] = {
            "name": "incumbent_preserving_beam_search",
            "selected_source": self.selected_source,
            "beam_width": self.beam_width,
            "branch_width": self.branch_width,
            "expansion_budget": self.expansion_budget,
            "budget_exhausted": self.budget_exhausted,
            "completion_rollouts": self.completion_rollouts,
            "completion_transitions": self.completion_transitions,
            "expanded_transitions": self.expanded_transitions,
            "unique_states": self.unique_states,
            "incumbent_success": self.incumbent.success,
            "incumbent_makespan_min": self.incumbent.makespan_min,
            "search_success": self.best_search.success if self.best_search else False,
            "search_makespan_min": self.best_search.makespan_min if self.best_search else None,
            "success_and_makespan_not_worse_than_incumbent": self.guarantee_satisfied,
        }
        return payload


@dataclass
class _SearchNode:
    environment: DeckOperationEnv
    action_labels: tuple[str, ...]
    guidance_cost: float


class BaselinePreservingBeamSolver:
    """Anytime beam search that always retains the complete rule solution.

    The rule rollout is evaluated first and is never replaced by a failed or
    slower learned proposal. Learning only changes the order in which legal
    branches are explored; feasibility remains the environment's responsibility.
    """

    def __init__(
        self,
        *,
        baseline: HeuristicPolicy | None = None,
        guidance: ActionScoreProvider | None = None,
        beam_width: int = 8,
        branch_width: int = 3,
        max_steps: int = 200,
        max_expanded_transitions: int | None = 256,
        completion_rollouts: int = 1,
        guidance_weight_min: float = 0.1,
    ):
        if beam_width <= 0 or branch_width <= 0 or max_steps <= 0:
            raise ValueError("beam_width, branch_width and max_steps must be positive")
        if guidance_weight_min < 0.0:
            raise ValueError("guidance_weight_min cannot be negative")
        if max_expanded_transitions is not None and max_expanded_transitions <= 0:
            raise ValueError("max_expanded_transitions must be positive or None")
        if completion_rollouts < 0:
            raise ValueError("completion_rollouts cannot be negative")
        self.baseline = baseline or HeuristicPolicy()
        self.guidance = guidance or HeuristicActionScorer(self.baseline)
        self.beam_width = int(beam_width)
        self.branch_width = int(branch_width)
        self.max_steps = int(max_steps)
        self.max_expanded_transitions = max_expanded_transitions
        self.completion_rollouts = int(completion_rollouts)
        self.guidance_weight_min = float(guidance_weight_min)

    def solve(self, environment: DeckOperationEnv) -> BeamSearchResult:
        """Search without mutating ``environment`` and return the safe selection."""

        incumbent = self._rollout_baseline(environment.fork())
        root = environment.fork()
        frontier = [_SearchNode(root, (), 0.0)]
        seen_cost = {root.state_key(): 0.0}
        best_search: SearchTrajectory | None = None
        expanded_transitions = 0
        completion_transitions = 0
        budget_exhausted = False

        if self._success(root):
            best_search = SearchTrajectory(root, ())
            frontier = []

        for _ in range(self.max_steps):
            if not frontier:
                break
            children: list[_SearchNode] = []
            for node in frontier:
                state = node.environment.observe()
                actions = node.environment.candidate_actions()
                if not actions:
                    continue
                scores = np.asarray(self.guidance.scores(state, actions), dtype=np.float64)
                if scores.shape != (len(actions),) or not np.all(np.isfinite(scores)):
                    raise ValueError("guidance must return one finite score per candidate action")
                branch_indices = self._branch_indices(state, actions, scores)
                negative_log_prob = self._negative_log_probabilities(scores)

                for action_index in branch_indices:
                    if (
                        self.max_expanded_transitions is not None
                        and expanded_transitions >= self.max_expanded_transitions
                    ):
                        budget_exhausted = True
                        break
                    child_env = node.environment.fork()
                    action = actions[action_index]
                    child_env.step(action)
                    expanded_transitions += 1
                    labels = node.action_labels + (action.label,)
                    guidance_cost = node.guidance_cost + negative_log_prob[action_index]
                    trajectory = SearchTrajectory(child_env, labels)

                    if trajectory.success:
                        best_search = self._better_trajectory(best_search, trajectory)
                        continue
                    if child_env.observe().done:
                        continue

                    key = child_env.state_key()
                    previous = seen_cost.get(key)
                    if previous is not None and previous <= guidance_cost + 1e-12:
                        continue
                    seen_cost[key] = guidance_cost
                    children.append(_SearchNode(child_env, labels, guidance_cost))
                if budget_exhausted:
                    break

            if budget_exhausted:
                break

            children.sort(key=self._node_priority)
            frontier = children[: self.beam_width]

        if frontier and self.completion_rollouts:
            for node in sorted(frontier, key=self._node_priority)[: self.completion_rollouts]:
                completion = self._rollout_baseline(
                    node.environment.fork(),
                    prefix=node.action_labels,
                )
                completion_transitions += len(completion.action_labels) - len(node.action_labels)
                if completion.success:
                    best_search = self._better_trajectory(best_search, completion)

        selected, source = self._select_safe(incumbent, best_search)
        result = BeamSearchResult(
            selected=selected,
            incumbent=incumbent,
            best_search=best_search,
            selected_source=source,
            expanded_transitions=expanded_transitions,
            unique_states=len(seen_cost),
            beam_width=self.beam_width,
            branch_width=self.branch_width,
            expansion_budget=self.max_expanded_transitions,
            budget_exhausted=budget_exhausted,
            completion_rollouts=self.completion_rollouts,
            completion_transitions=completion_transitions,
        )
        if not result.guarantee_satisfied:
            raise AssertionError("incumbent-preserving selection invariant violated")
        return result

    def _rollout_baseline(
        self,
        environment: DeckOperationEnv,
        *,
        prefix: tuple[str, ...] = (),
    ) -> SearchTrajectory:
        labels = list(prefix)
        for _ in range(max(0, self.max_steps - len(prefix))):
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

    def _branch_indices(
        self,
        state: EnvState,
        actions: Sequence[Action],
        scores: np.ndarray,
    ) -> tuple[int, ...]:
        incumbent_index = self.baseline.choose(state, actions)
        if not self._has_material_choice(state, actions):
            return (incumbent_index,)

        ranked = sorted(range(len(actions)), key=lambda index: (-scores[index], index))
        chosen = ranked[: self.branch_width]
        if incumbent_index not in chosen:
            if len(chosen) >= self.branch_width:
                chosen[-1] = incumbent_index
            else:
                chosen.append(incumbent_index)
        return tuple(dict.fromkeys(chosen))

    @staticmethod
    def _has_material_choice(state: EnvState, actions: Sequence[Action]) -> bool:
        """Skip permutations of support starts that lead to the same event state.

        When every ready task fits in its resource's free capacity, starting them
        in a different zero-time order cannot change the resulting schedule.
        Resource contention, parking, relocation and runway choices remain true
        search branches.
        """

        start_actions = [action for action in actions if action.kind == ActionKind.START_TASK]
        if not start_actions:
            return len(actions) > 1
        free_capacity = {
            resource.name: max(0, resource.capacity - resource.in_use)
            for resource in state.resources
        }
        demand: dict[str, int] = {}
        for action in start_actions:
            assert action.target_id is not None
            demand[action.target_id] = demand.get(action.target_id, 0) + 1
        constrained = any(
            count > free_capacity.get(resource, 0)
            for resource, count in demand.items()
        )
        return constrained

    @staticmethod
    def _negative_log_probabilities(scores: np.ndarray) -> np.ndarray:
        shifted = scores - float(np.max(scores))
        log_normalizer = log(sum(exp(float(value)) for value in shifted))
        return -(shifted - log_normalizer)

    def _node_priority(self, node: _SearchNode) -> tuple[float, float, float, int, tuple[str, ...]]:
        lower_bound = self._remaining_time_lower_bound(node.environment.observe())
        combined = lower_bound + self.guidance_weight_min * node.guidance_cost
        return combined, lower_bound, node.guidance_cost, len(node.action_labels), node.action_labels

    @staticmethod
    def _remaining_time_lower_bound(state: EnvState) -> float:
        """Admissible support/resource lower bound on final completion time."""

        launch_ids = set(state.launch_aircraft_ids)
        remaining_by_task: dict[tuple[str, str], float] = {}
        tasks_by_aircraft: dict[str, list] = {}
        resource_work: dict[str, float] = {}
        for task in state.tasks:
            if task.aircraft_id not in launch_ids:
                continue
            if task.state == TaskState.DONE:
                remaining = 0.0
            elif task.state == TaskState.RUNNING and task.started_at is not None:
                remaining = max(0.0, task.duration_min - (state.time_min - task.started_at))
            else:
                remaining = task.duration_min
            remaining_by_task[(task.aircraft_id, task.task_type)] = remaining
            tasks_by_aircraft.setdefault(task.aircraft_id, []).append(task)
            resource_work[task.resource] = resource_work.get(task.resource, 0.0) + remaining

        critical_path = 0.0
        for aircraft_id, tasks in tasks_by_aircraft.items():
            successors: dict[str, list[str]] = {task.task_type: [] for task in tasks}
            for task in tasks:
                for predecessor in task.predecessors:
                    if predecessor in successors:
                        successors[predecessor].append(task.task_type)
            memo: dict[str, float] = {}

            def tail(task_type: str) -> float:
                cached = memo.get(task_type)
                if cached is not None:
                    return cached
                own = remaining_by_task[(aircraft_id, task_type)]
                value = own + max((tail(item) for item in successors[task_type]), default=0.0)
                memo[task_type] = value
                return value

            critical_path = max(critical_path, max((tail(task.task_type) for task in tasks), default=0.0))

        capacities = {resource.name: resource.capacity for resource in state.resources}
        resource_bound = max(
            (work / max(1, capacities.get(resource, 1)) for resource, work in resource_work.items()),
            default=0.0,
        )
        return state.time_min + max(critical_path, resource_bound)

    @staticmethod
    def _success(environment: DeckOperationEnv) -> bool:
        state = environment.observe()
        return state.done and not state.deadlocked

    @staticmethod
    def _better_trajectory(
        current: SearchTrajectory | None,
        candidate: SearchTrajectory,
    ) -> SearchTrajectory:
        return select_preferred_solution(
            current,
            candidate,
            stable_key=lambda trajectory: trajectory.action_labels,
        )

    @classmethod
    def _select_safe(
        cls,
        incumbent: SearchTrajectory,
        best_search: SearchTrajectory | None,
    ) -> tuple[SearchTrajectory, str]:
        if best_search is None:
            return incumbent, "incumbent"
        selected = cls._better_trajectory(incumbent, best_search)
        return (selected, "search") if selected is best_search else (incumbent, "incumbent")
