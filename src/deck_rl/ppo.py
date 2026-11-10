from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .domain import ActionKind, TaskState
from .interface import ActionSelector, DeckEnvironment, EnvState
from .observation import GraphObservation, build_observation
from .policy import MaskedPPOPolicy, save_policy
from .stats import paired_bootstrap_mean_ci


EnvFactory = Callable[[int, int | None, int | None, int | None], DeckEnvironment]
MIN_SUPERIORITY_PAIRS = 4


@dataclass(frozen=True)
class EvaluationCase:
    """One immutable member of a validation or test suite."""

    seed: int
    recovery_count: int | None = None
    initial_count: int | None = None
    # Total aircraft scheduled for launch, including recovered and initially
    # parked aircraft.  ``None`` preserves the configured stochastic mix.
    launch_count: int | None = None
    split: str = "unspecified"
    scenario_family: str = "default"
    replicate_index: int = 0

    def __post_init__(self) -> None:
        if not self.split.strip():
            raise ValueError("split cannot be empty")
        if not self.scenario_family.strip():
            raise ValueError("scenario_family cannot be empty")
        if self.replicate_index < 0:
            raise ValueError("replicate_index cannot be negative")

    @property
    def case_uid(self) -> str:
        return (
            f"{self.split}:{self.scenario_family}:{self.replicate_index}:{self.seed}:"
            f"{self.recovery_count}:{self.initial_count}:{self.launch_count}"
        )


def balanced_evaluation_cases(
    seed_base: int,
    episodes: int,
    recovery_counts: Sequence[int] = (3, 4, 5),
    *,
    seed_offset: int = 0,
    split: str = "unspecified",
    scenario_family: str = "default",
) -> tuple[EvaluationCase, ...]:
    """Create a fixed suite balanced over configured recovery-aircraft counts."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    counts = tuple(int(value) for value in recovery_counts)
    if not counts:
        raise ValueError("recovery_counts cannot be empty")
    return tuple(
        EvaluationCase(
            seed=int(seed_offset + seed_base + index),
            recovery_count=counts[index % len(counts)],
            split=split,
            scenario_family=scenario_family,
            replicate_index=index,
        )
        for index in range(episodes)
    )


@dataclass
class Transition:
    observation: GraphObservation
    action_index: int
    old_log_prob: float
    old_value: float
    reward: float
    done: bool
    expert_action_index: int | None = None
    return_value: float = 0.0
    advantage: float = 0.0


@dataclass(frozen=True)
class EpisodeOutcome:
    success: bool
    makespan_min: float | None
    total_return: float
    candidate_action_counts: tuple[int, ...] = ()
    legal_parking_counts: tuple[int, ...] = ()
    candidate_parking_counts: tuple[int, ...] = ()


@dataclass(frozen=True)
class EvaluationStats:
    episodes: int
    successes: int
    success_rate: float
    mean_makespan_min: float | None
    median_makespan_min: float | None
    p90_makespan_min: float | None
    baseline_successes: int | None
    baseline_success_rate: float | None
    baseline_mean_makespan_min: float | None
    paired_successes: int
    mean_regret_min: float | None
    regret_ci95_low_min: float | None
    regret_ci95_high_min: float | None
    mean_improvement_pct: float | None
    win_rate: float | None
    success_constraint_satisfied: bool
    mean_candidate_actions: float | None
    mean_legal_parking_actions: float | None
    mean_candidate_parking_actions: float | None
    mean_parking_candidate_retention: float | None
    regret_ci_method: str | None = None
    regret_ci_n: int = 0
    regret_independent_unit: str = "scenario"

    @property
    def statistically_superior(self) -> bool:
        """Whether strict success and paired makespan evidence both pass."""

        return bool(
            self.paired_successes >= MIN_SUPERIORITY_PAIRS
            and self.success_constraint_satisfied
            and self.mean_regret_min is not None
            and self.mean_regret_min < 0.0
            and self.regret_ci95_high_min is not None
            and self.regret_ci95_high_min < 0.0
        )


@dataclass(frozen=True)
class TrainStats:
    update: int
    episodes: int
    curriculum_recovery_counts: tuple[int, ...]
    success_rate: float
    mean_return: float
    mean_makespan_min: float | None
    policy_loss: float
    value_loss: float
    entropy: float
    imitation_loss: float
    validation_performed: bool
    validation: EvaluationStats


class PPOTrainer:
    """Masked PPO with fixed paired evaluation and success-first selection."""

    def __init__(
        self,
        policy: MaskedPPOPolicy,
        env_factory: EnvFactory,
        *,
        baseline_policy: ActionSelector | None = None,
        learning_rate: float = 3e-4,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        reward_scale: float = 0.05,
        clip_range: float = 0.2,
        value_clip_range: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        imitation_coef: float = 0.05,
        max_grad_norm: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 32,
        max_episode_steps: int = 200,
        max_stagnant_steps: int = 200,
        seed: int = 0,
        scenario_seed_offset: int | None = None,
    ):
        self.policy = policy
        self.env_factory = env_factory
        self.baseline_policy = baseline_policy
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reward_scale = reward_scale
        self.clip_range = clip_range
        self.value_clip_range = value_clip_range
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.imitation_coef = imitation_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        self.max_episode_steps = int(max_episode_steps)
        if max_stagnant_steps <= 0:
            raise ValueError("max_stagnant_steps must be positive")
        self.max_stagnant_steps = int(max_stagnant_steps)
        self.seed = int(seed)
        self.scenario_seed_offset = seed if scenario_seed_offset is None else int(scenario_seed_offset)
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        self._baseline_cache: dict[EvaluationCase, EpisodeOutcome] = {}
        self.best_checkpoint_saved = False

    def behavior_clone(
        self,
        expert: ActionSelector,
        *,
        episodes: int = 2,
        epochs: int = 4,
        seed_base: int = 900000,
        recovery_counts: Sequence[int] = (3, 4, 5),
        cache_path: str | None = None,
        cache_tag: str | None = None,
        max_samples: int | None = 256,
    ) -> float:
        """Warm-start on a balanced set of injected-expert demonstrations."""

        counts = tuple(recovery_counts)
        cache_metadata = {
            "version": 2,
            "scenario_seed_offset": self.scenario_seed_offset,
            "seed_base": seed_base,
            "episodes": episodes,
            "recovery_counts": counts,
            "cache_tag": cache_tag,
        }
        demonstrations: list[tuple[GraphObservation, int]] | None = None
        cache = Path(cache_path) if cache_path else None
        if cache is not None and cache.exists():
            payload = torch.load(cache, map_location="cpu", weights_only=False)
            if payload.get("metadata") == cache_metadata:
                demonstrations = payload.get("demonstrations")

        if demonstrations is None:
            demonstrations = []
            for episode in range(episodes):
                recovery_count = counts[episode % len(counts)] if counts else None
                env = self.env_factory(self.scenario_seed_offset + seed_base + episode, recovery_count, None, None)
                for _ in range(self.max_episode_steps):
                    actions = env.candidate_actions()
                    if not actions:
                        break
                    state = env.observe()
                    observation = build_observation(state, actions)
                    action_index = expert.choose(state, actions)
                    demonstrations.append((observation, action_index))
                    result = env.step(actions[action_index])
                    if result.done:
                        break
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"metadata": cache_metadata, "demonstrations": demonstrations},
                    cache,
                )
        if max_samples is not None and max_samples > 0 and len(demonstrations) > max_samples:
            selected = self.rng.choice(len(demonstrations), size=max_samples, replace=False)
            demonstrations = [demonstrations[int(index)] for index in selected]
        if not demonstrations:
            return 0.0
        losses: list[float] = []
        indices = np.arange(len(demonstrations))
        self.policy.train()
        for _ in range(epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch_size):
                batch = indices[start : start + self.minibatch_size]
                self.optimizer.zero_grad(set_to_none=True)
                batch_losses: list[float] = []
                for index in batch:
                    observation, action_index = demonstrations[int(index)]
                    logits, _ = self.policy(observation)
                    loss = -torch.log_softmax(logits, dim=0)[action_index]
                    (loss / len(batch)).backward()
                    batch_losses.append(float(loss.detach().item()))
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                losses.append(float(np.mean(batch_losses)))
        self.policy.eval()
        return float(np.mean(losses))

    def train(
        self,
        *,
        updates: int,
        episodes_per_update: int,
        validation_cases: Sequence[EvaluationCase],
        checkpoint_path: str | None = None,
        last_checkpoint_path: str | None = None,
        train_seed_base: int = 100000,
        curriculum_counts: Sequence[int] = (3, 4, 5),
        validation_interval: int = 1,
        on_update: Callable[[TrainStats], None] | None = None,
    ) -> list[TrainStats]:
        """Train while comparing every checkpoint on one fixed validation suite."""

        if updates <= 0 or episodes_per_update <= 0:
            raise ValueError("updates and episodes_per_update must be positive")
        if validation_interval <= 0:
            raise ValueError("validation_interval must be positive")
        counts = tuple(int(value) for value in curriculum_counts)
        if not counts:
            raise ValueError("curriculum_counts cannot be empty")
        fixed_validation = tuple(validation_cases)
        if not fixed_validation:
            raise ValueError("validation_cases cannot be empty")

        history: list[TrainStats] = []
        initial_validation = self.evaluate(fixed_validation)
        last_validation = initial_validation
        best_score = self._eligible_score(initial_validation)
        if best_score is not None and checkpoint_path:
            self._save_checkpoint(
                checkpoint_path,
                update=0,
                selection="initial_validation",
                validation=initial_validation,
            )
            self.best_checkpoint_saved = True

        for update in range(1, updates + 1):
            unlocked = self._curriculum_stage(update, updates, counts)
            transitions: list[Transition] = []
            episode_returns: list[float] = []
            makespans: list[float] = []
            successes = 0
            for episode in range(episodes_per_update):
                recovery_count = unlocked[(update + episode - 1) % len(unlocked)]
                episode_seed = self.scenario_seed_offset + train_seed_base + (update - 1) * episodes_per_update + episode
                env = self.env_factory(episode_seed, recovery_count, None, None)
                rollout, outcome, _ = self._collect_episode(env)
                transitions.extend(rollout)
                episode_returns.append(outcome.total_return)
                if outcome.success:
                    successes += 1
                    if outcome.makespan_min is not None:
                        makespans.append(outcome.makespan_min)

            policy_loss, value_loss, entropy, imitation_loss = self._update(transitions)
            validation_performed = update % validation_interval == 0 or update == updates
            if validation_performed:
                last_validation = self.evaluate(fixed_validation)
            validation = last_validation
            stats = TrainStats(
                update=update,
                episodes=episodes_per_update,
                curriculum_recovery_counts=unlocked,
                success_rate=successes / episodes_per_update,
                mean_return=float(np.mean(episode_returns)),
                mean_makespan_min=float(np.mean(makespans)) if makespans else None,
                policy_loss=policy_loss,
                value_loss=value_loss,
                entropy=entropy,
                imitation_loss=imitation_loss,
                validation_performed=validation_performed,
                validation=validation,
            )
            history.append(stats)
            if last_checkpoint_path:
                self._save_checkpoint(
                    last_checkpoint_path,
                    update=update,
                    selection="last_update",
                    validation=validation,
                    train_stats=stats,
                )
            score = self._eligible_score(validation) if validation_performed else None
            if checkpoint_path and score is not None and (best_score is None or score > best_score):
                self._save_checkpoint(
                    checkpoint_path,
                    update=update,
                    selection="best_success_preserving_validation",
                    validation=validation,
                    train_stats=stats,
                )
                best_score = score
                self.best_checkpoint_saved = True
            if on_update:
                on_update(stats)
        return history

    @torch.no_grad()
    def evaluate(
        self,
        cases: Sequence[EvaluationCase],
        *,
        collect_catalog_stats: bool = False,
    ) -> EvaluationStats:
        """Evaluate policy and injected baseline on exactly the same fixed cases."""

        cases = tuple(cases)
        if not cases:
            raise ValueError("evaluation cases cannot be empty")
        self.policy.eval()
        policy_outcomes = [
            self._run_policy(case, collect_catalog_stats=collect_catalog_stats)
            for case in cases
        ]
        baseline_outcomes = (
            [self._baseline_outcome(case) for case in cases]
            if self.baseline_policy is not None
            else None
        )
        return self._evaluation_stats(policy_outcomes, baseline_outcomes)

    def _run_policy(
        self,
        case: EvaluationCase,
        *,
        collect_catalog_stats: bool,
    ) -> EpisodeOutcome:
        env = self.env_factory(case.seed, case.recovery_count, case.initial_count, case.launch_count)
        candidate_counts: list[int] = []
        legal_parking_counts: list[int] = []
        candidate_parking_counts: list[int] = []
        progress = self._progress_signature(env.observe())
        stagnant_steps = 0
        for _ in range(self.max_episode_steps):
            actions = env.candidate_actions()
            if not actions:
                break
            if collect_catalog_stats:
                candidate_counts.append(len(actions))
            parking_count = sum(action.kind == ActionKind.PARK for action in actions)
            if collect_catalog_stats and parking_count:
                candidate_parking_counts.append(parking_count)
                legal_parking_counts.append(
                    sum(action.kind == ActionKind.PARK for action in env.legal_actions())
                )
            observation = build_observation(env.observe(), actions)
            action_index, _, _ = self.policy.act(observation, deterministic=True)
            result = env.step(actions[action_index])
            next_progress = self._progress_signature(result.state)
            stagnant_steps = stagnant_steps + 1 if next_progress == progress else 0
            progress = next_progress
            if result.done:
                break
            if stagnant_steps >= self.max_stagnant_steps:
                break
        state = env.observe()
        return EpisodeOutcome(
            success=state.done and not state.deadlocked,
            makespan_min=state.makespan_min,
            total_return=-(state.makespan_min or state.time_min),
            candidate_action_counts=tuple(candidate_counts),
            legal_parking_counts=tuple(legal_parking_counts),
            candidate_parking_counts=tuple(candidate_parking_counts),
        )

    def _baseline_outcome(self, case: EvaluationCase) -> EpisodeOutcome:
        cached = self._baseline_cache.get(case)
        if cached is not None:
            return cached
        assert self.baseline_policy is not None
        env = self.env_factory(case.seed, case.recovery_count, case.initial_count, case.launch_count)
        total_return = 0.0
        progress = self._progress_signature(env.observe())
        stagnant_steps = 0
        for _ in range(self.max_episode_steps):
            actions = env.candidate_actions()
            if not actions:
                break
            state = env.observe()
            index = self.baseline_policy.choose(state, actions)
            result = env.step(actions[index])
            total_return += result.reward
            next_progress = self._progress_signature(result.state)
            stagnant_steps = stagnant_steps + 1 if next_progress == progress else 0
            progress = next_progress
            if result.done:
                break
            if stagnant_steps >= self.max_stagnant_steps:
                break
        state = env.observe()
        outcome = EpisodeOutcome(
            success=state.done and not state.deadlocked,
            makespan_min=state.makespan_min,
            total_return=total_return,
        )
        self._baseline_cache[case] = outcome
        return outcome

    def _collect_episode(
        self,
        env: DeckEnvironment,
        max_steps: int | None = None,
    ) -> tuple[list[Transition], EpisodeOutcome, EnvState]:
        transitions: list[Transition] = []
        total_return = 0.0
        progress = self._progress_signature(env.observe())
        stagnant_steps = 0
        step_limit = self.max_episode_steps if max_steps is None else max_steps
        for _ in range(step_limit):
            actions = env.candidate_actions()
            if not actions:
                break
            observation = build_observation(env.observe(), actions)
            expert_action_index = (
                self.baseline_policy.choose(env.observe(), actions)
                if self.baseline_policy is not None
                else None
            )
            action_index, log_prob, value = self.policy.act(observation)
            result = env.step(actions[action_index])
            transitions.append(
                Transition(
                    observation=observation,
                    action_index=action_index,
                    old_log_prob=log_prob,
                    old_value=value,
                    reward=result.reward * self.reward_scale,
                    done=result.done,
                    expert_action_index=expert_action_index,
                )
            )
            total_return += result.reward
            next_progress = self._progress_signature(result.state)
            stagnant_steps = stagnant_steps + 1 if next_progress == progress else 0
            progress = next_progress
            if result.done:
                break
            if stagnant_steps >= self.max_stagnant_steps:
                break
        final_state = env.observe()
        next_value = 0.0
        if transitions and not final_state.done:
            final_actions = env.candidate_actions()
            if final_actions:
                final_observation = build_observation(final_state, final_actions)
                with torch.no_grad():
                    _, value = self.policy(final_observation)
                next_value = float(value.item())
        self._compute_gae(transitions, next_value=next_value)
        outcome = EpisodeOutcome(
            success=final_state.done and not final_state.deadlocked,
            makespan_min=final_state.makespan_min,
            total_return=total_return,
        )
        return transitions, outcome, final_state

    def _compute_gae(self, transitions: list[Transition], *, next_value: float) -> None:
        """Compute generalized advantages and value targets on scaled rewards."""

        gae = 0.0
        for transition in reversed(transitions):
            nonterminal = 0.0 if transition.done else 1.0
            delta = transition.reward + self.gamma * next_value * nonterminal - transition.old_value
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            transition.advantage = gae
            transition.return_value = gae + transition.old_value
            next_value = transition.old_value

    def _update(self, transitions: list[Transition]) -> tuple[float, float, float, float]:
        if not transitions:
            return 0.0, 0.0, 0.0, 0.0
        advantages = np.asarray([item.advantage for item in transitions], dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        for item, advantage in zip(transitions, advantages):
            item.advantage = float(advantage)

        losses: list[tuple[float, float, float, float]] = []
        indices = np.arange(len(transitions))
        self.policy.train()
        for _ in range(self.epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch_size):
                batch_indices = indices[start : start + self.minibatch_size]
                self.optimizer.zero_grad(set_to_none=True)
                batch_metrics: list[tuple[float, float, float, float]] = []
                for index in batch_indices:
                    item = transitions[int(index)]
                    log_prob, entropy, value, logits = self.policy.evaluate_action_with_logits(
                        item.observation,
                        item.action_index,
                    )
                    old_log_prob = torch.tensor(item.old_log_prob, dtype=torch.float32, device=self.policy.device)
                    ratio = torch.exp(log_prob - old_log_prob)
                    advantage = torch.tensor(item.advantage, dtype=torch.float32, device=self.policy.device)
                    unclipped = ratio * advantage
                    clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantage
                    policy_term = -torch.minimum(unclipped, clipped)

                    target = torch.tensor(item.return_value, dtype=torch.float32, device=self.policy.device)
                    old_value = torch.tensor(item.old_value, dtype=torch.float32, device=self.policy.device)
                    clipped_value = old_value + torch.clamp(
                        value - old_value,
                        -self.value_clip_range,
                        self.value_clip_range,
                    )
                    value_term = torch.maximum((value - target) ** 2, (clipped_value - target) ** 2)
                    if item.expert_action_index is not None:
                        imitation_term = -torch.log_softmax(logits, dim=0)[item.expert_action_index]
                    else:
                        imitation_term = torch.zeros((), device=self.policy.device)
                    loss = (
                        policy_term
                        + self.value_coef * value_term
                        - self.entropy_coef * entropy
                        + self.imitation_coef * imitation_term
                    )
                    (loss / len(batch_indices)).backward()
                    batch_metrics.append((
                        float(policy_term.detach().item()),
                        float(value_term.detach().item()),
                        float(entropy.detach().item()),
                        float(imitation_term.detach().item()),
                    ))
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                batch_mean = np.asarray(batch_metrics).mean(axis=0)
                losses.append(tuple(float(value) for value in batch_mean))
        self.policy.eval()
        mean = np.asarray(losses).mean(axis=0)
        return float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3])

    @staticmethod
    def _curriculum_stage(
        update: int,
        updates: int,
        counts: tuple[int, ...],
    ) -> tuple[int, ...]:
        unlocked = max(1, math.ceil(update * len(counts) / updates))
        return counts[:unlocked]

    @staticmethod
    def _progress_signature(state: EnvState) -> tuple[int, int, int]:
        """Track irreversible mission progress for safe rollout-cycle stopping."""

        recovered = sum(
            state.aircraft_by_id(aircraft_id).recovered_at is not None
            for aircraft_id in state.recovery_aircraft_ids
        )
        completed_tasks = sum(task.state == TaskState.DONE for task in state.tasks)
        launched = sum(
            state.aircraft_by_id(aircraft_id).launched_at is not None
            for aircraft_id in state.launch_aircraft_ids
        )
        return recovered, completed_tasks, launched

    @staticmethod
    def _eligible_score(stats: EvaluationStats) -> tuple[float, float] | None:
        if not stats.success_constraint_satisfied:
            return None
        efficiency = (
            -stats.mean_regret_min
            if stats.mean_regret_min is not None
            else -(stats.mean_makespan_min or float("inf"))
        )
        return stats.success_rate, efficiency

    def _save_checkpoint(
        self,
        path_value: str,
        *,
        update: int,
        selection: str,
        validation: EvaluationStats,
        train_stats: TrainStats | None = None,
    ) -> None:
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "update": update,
            "selection": selection,
            "validation": asdict(validation),
            "training": asdict(train_stats) if train_stats is not None else None,
            "objective": "success_rate_not_below_baseline_then_minimize_paired_regret",
            "reward_scale": self.reward_scale,
            "gae_lambda": self.gae_lambda,
            "imitation_coef": self.imitation_coef,
        }
        save_policy(self.policy, str(path), metadata=metadata)

    @staticmethod
    def _evaluation_stats(
        policy: Sequence[EpisodeOutcome],
        baseline: Sequence[EpisodeOutcome] | None,
    ) -> EvaluationStats:
        makespans = [item.makespan_min for item in policy if item.success and item.makespan_min is not None]
        successes = sum(item.success for item in policy)
        candidate_counts = [value for item in policy for value in item.candidate_action_counts]
        legal_parking = [value for item in policy for value in item.legal_parking_counts]
        candidate_parking = [value for item in policy for value in item.candidate_parking_counts]
        retention = [
            candidate / legal
            for candidate, legal in zip(candidate_parking, legal_parking)
            if legal > 0
        ]

        baseline_successes: int | None = None
        baseline_success_rate: float | None = None
        baseline_mean: float | None = None
        regrets: list[float] = []
        improvements: list[float] = []
        if baseline is not None:
            baseline_successes = sum(item.success for item in baseline)
            baseline_success_rate = baseline_successes / len(baseline)
            baseline_makespans = [
                item.makespan_min
                for item in baseline
                if item.success and item.makespan_min is not None
            ]
            baseline_mean = float(np.mean(baseline_makespans)) if baseline_makespans else None
            for policy_item, baseline_item in zip(policy, baseline):
                if (
                    policy_item.success
                    and baseline_item.success
                    and policy_item.makespan_min is not None
                    and baseline_item.makespan_min is not None
                ):
                    regret = policy_item.makespan_min - baseline_item.makespan_min
                    regrets.append(regret)
                    if baseline_item.makespan_min > 0:
                        improvements.append(-100.0 * regret / baseline_item.makespan_min)

        mean_regret = float(np.mean(regrets)) if regrets else None
        ci_low = ci_high = None
        ci_method = None
        if regrets:
            _, ci_low, ci_high = paired_bootstrap_mean_ci(regrets, seed=0)
            ci_method = "paired_bootstrap_percentile"
        success_constraint = baseline_successes is None or successes >= baseline_successes
        return EvaluationStats(
            episodes=len(policy),
            successes=successes,
            success_rate=successes / len(policy),
            mean_makespan_min=float(np.mean(makespans)) if makespans else None,
            median_makespan_min=float(np.median(makespans)) if makespans else None,
            p90_makespan_min=float(np.percentile(makespans, 90)) if makespans else None,
            baseline_successes=baseline_successes,
            baseline_success_rate=baseline_success_rate,
            baseline_mean_makespan_min=baseline_mean,
            paired_successes=len(regrets),
            mean_regret_min=mean_regret,
            regret_ci95_low_min=ci_low,
            regret_ci95_high_min=ci_high,
            mean_improvement_pct=float(np.mean(improvements)) if improvements else None,
            win_rate=(sum(value < 0.0 for value in regrets) / len(regrets)) if regrets else None,
            success_constraint_satisfied=success_constraint,
            mean_candidate_actions=float(np.mean(candidate_counts)) if candidate_counts else None,
            mean_legal_parking_actions=float(np.mean(legal_parking)) if legal_parking else None,
            mean_candidate_parking_actions=float(np.mean(candidate_parking)) if candidate_parking else None,
            mean_parking_candidate_retention=float(np.mean(retention)) if retention else None,
        )
