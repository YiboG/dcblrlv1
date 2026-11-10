"""Behavior cloning and masked PPO for the integrated layout decision layer.

Training is deliberately planner-agnostic: the environment supplies only
already-legal candidate actions, each produced by the configured deterministic
planner and checked by the full-envelope gate.  This module never relaxes those
checks; it learns which legal action to prefer.

Scenario variation comes from resampling the parking-site pool with a scenario
seed while keeping the deck, roles, capacities, corridors and fleet family
fixed.  Training seeds only control parameter initialization and PPO sampling,
and are recorded separately from scenario seeds.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from .baseline import HeuristicPolicy
from .config import ScenarioConfig, load_scenario, resample_parking_sites
from .env import DeckOperationEnv
from .graph_observation import ACTION_FEATURE_DIM, build_graph_observation
from .hgat_policy import HGATPolicy, save_hgat_policy
from .layout import LayoutGraph
from .layout_scenarios import require_capacity

__all__ = [
    "FLEET_VARIANTS",
    "IntegratedTrainingConfig",
    "IntegratedTrainer",
    "build_training_scenario",
    "collect_demonstrations",
    "collect_episode",
]


# Fixed variants inside the integrated eight-aircraft profile.  Every variant
# keeps recovery orders contiguous and retains at least one initial aircraft.
FLEET_VARIANTS: dict[int, tuple[str, ...]] = {
    4: ("P01", "P02", "P06", "FIXED1"),
    5: ("P01", "P02", "P03", "P06", "FIXED1"),
    6: ("P01", "P02", "P03", "P06", "BLOCK1", "FIXED1"),
}


@dataclass(frozen=True)
class IntegratedTrainingConfig:
    updates: int = 4
    episodes_per_update: int = 2
    bc_episodes: int = 4
    bc_epochs: int = 2
    bc_max_states: int = 128
    hidden_dim: int = 64
    num_layers: int = 3
    heads: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    reward_scale: float = 0.05
    max_grad_norm: float = 0.5
    max_steps: int = 160
    training_seed: int = 0
    scenario_seed_base: int = 4000
    bc_scenario_seed_base: int = 9000
    curriculum: tuple[int, ...] = (4, 5)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    scenario_seed: int
    fleet_size: int
    status: str
    makespan_min: float | None
    steps: int
    wall_seconds: float
    deadlock_reason: str | None
    terminated: bool
    truncated: bool
    last_value: float = 0.0
    candidate_action_counts: tuple[int, ...] = ()
    transitions: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self, *, include_transitions: bool = False) -> dict[str, Any]:
        payload = {
            "scenario_seed": self.scenario_seed,
            "fleet_size": self.fleet_size,
            "status": self.status,
            "makespan_min": self.makespan_min,
            "steps": self.steps,
            "wall_seconds": round(self.wall_seconds, 3),
            "deadlock_reason": self.deadlock_reason,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "candidate_action_counts": list(self.candidate_action_counts),
        }
        if include_transitions:
            payload["transitions"] = self.transitions
        return payload


def build_training_scenario(
    template: ScenarioConfig,
    fleet_size: int,
    scenario_seed: int,
) -> ScenarioConfig:
    """Return one scenario variant with a resampled parking pool."""

    if fleet_size not in FLEET_VARIANTS:
        raise KeyError(f"no fleet variant for size {fleet_size}")
    keep = set(FLEET_VARIANTS[fleet_size])
    fleet = tuple(aircraft for aircraft in template.aircraft if aircraft.id in keep)
    if len(fleet) != fleet_size:
        raise ValueError("fleet variant does not match the template")
    base = replace(template, aircraft=fleet)
    sites = resample_parking_sites(base, scenario_seed)
    return replace(base, sites=sites, generation_seed=scenario_seed)


def collect_episode(
    config: ScenarioConfig,
    policy: HGATPolicy,
    *,
    scenario_seed: int,
    fleet_size: int,
    max_steps: int,
    deterministic: bool = False,
    expert: HeuristicPolicy | None = None,
    keep_transitions: bool = True,
) -> EpisodeResult:
    """Run one episode; ``expert`` records demonstrations instead of policy actions."""

    env = DeckOperationEnv(config, seed=scenario_seed)
    layout = LayoutGraph.from_scenario(config)
    transitions: list[dict[str, Any]] = []
    action_counts: list[int] = []
    start = time.perf_counter()
    steps = 0
    while not env.done and steps < max_steps:
        actions = env.candidate_actions()
        if not actions:
            break
        state = env.observe()
        observation = build_graph_observation(state, list(actions), layout)
        mask = np.ones(len(actions), dtype=bool)
        if expert is not None:
            index = expert.choose(state, actions)
            log_probability = 0.0
            value = 0.0
        else:
            index, log_probability, value = policy.act(
                observation, mask, deterministic=deterministic
            )
        result = env.step(actions[index])
        action_counts.append(len(actions))
        if keep_transitions:
            transitions.append(
                {
                    "observation": observation,
                    "action_index": int(index),
                    "log_probability": float(log_probability),
                    "value": float(value),
                    "reward": float(result.reward),
                    "done": bool(result.done),
                }
            )
        steps += 1
    summary = env.summary()
    truncated = bool(not env.done and steps >= max_steps)
    last_value = 0.0
    if truncated:
        remaining = env.candidate_actions()
        if remaining:
            final_observation = build_graph_observation(
                env.observe(), list(remaining), layout
            )
            with torch.no_grad():
                _, final_value = policy(final_observation)
            last_value = float(final_value.item())
    return EpisodeResult(
        scenario_seed=scenario_seed,
        fleet_size=fleet_size,
        status=str(summary["status"]),
        makespan_min=summary["makespan_min"],
        steps=steps,
        wall_seconds=time.perf_counter() - start,
        deadlock_reason=summary["deadlock_reason"],
        terminated=bool(env.done),
        truncated=truncated,
        last_value=last_value,
        candidate_action_counts=tuple(action_counts),
        transitions=transitions,
    )


def collect_demonstrations(
    template: ScenarioConfig,
    policy: HGATPolicy,
    *,
    fleet_sizes: Sequence[int],
    scenario_seed_base: int,
    episodes: int,
    max_steps: int,
    max_states: int,
    expert: HeuristicPolicy | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect expert demonstrations from successful episodes only.

    A deadlocked demonstration is not safety-valid data: the candidate actions
    were legal, but the expert's resulting trajectory failed, so those states
    are excluded from behaviour cloning and retained in the diagnostics list.
    """

    expert = expert or HeuristicPolicy()
    states: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for episode_index in range(max(1, episodes)):
        fleet_size = fleet_sizes[episode_index % len(fleet_sizes)]
        scenario_seed = scenario_seed_base + episode_index
        config = build_training_scenario(template, fleet_size, scenario_seed)
        result = collect_episode(
            config,
            policy,
            scenario_seed=scenario_seed,
            fleet_size=fleet_size,
            max_steps=max_steps,
            expert=expert,
        )
        diagnostics.append(result.as_dict())
        if result.status != "complete":
            continue
        for transition in result.transitions:
            states.append(
                {
                    "observation": transition["observation"],
                    "action_index": transition["action_index"],
                }
            )
    if len(states) > max_states:
        stride = len(states) / max_states
        states = [states[int(index * stride)] for index in range(max_states)]
    return states, diagnostics


class IntegratedTrainer:
    """Run behaviour cloning followed by masked PPO on integrated scenarios."""

    def __init__(
        self,
        template_path: str | Path,
        config: IntegratedTrainingConfig,
        *,
        output_dir: str | Path = "output/integrated",
    ):
        self.template_path = str(template_path)
        self.template = load_scenario(template_path)
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.output_dir / "checkpoints" / "hgat_ppo.pt"

    def train(self) -> dict[str, Any]:
        config = self.config
        random.seed(config.training_seed)
        np.random.seed(config.training_seed)
        torch.manual_seed(config.training_seed)
        policy = HGATPolicy(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            heads=config.heads,
            action_dim=ACTION_FEATURE_DIM,
        )
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)

        bc_states, bc_diagnostics = collect_demonstrations(
            self.template,
            policy,
            fleet_sizes=config.curriculum,
            scenario_seed_base=config.bc_scenario_seed_base,
            episodes=config.bc_episodes,
            max_steps=config.max_steps,
            max_states=config.bc_max_states,
        )
        bc_losses = self._behaviour_clone(policy, optimizer, bc_states)
        print(
            f"[bc] states={len(bc_states)} losses={['%.4f' % value for value in bc_losses]}",
            flush=True,
        )

        update_reports: list[dict[str, Any]] = []
        all_episodes: list[dict[str, Any]] = []
        for update_index in range(config.updates):
            fleet_size = config.curriculum[update_index % len(config.curriculum)]
            episodes: list[EpisodeResult] = []
            for episode_index in range(config.episodes_per_update):
                scenario_seed = (
                    config.scenario_seed_base
                    + update_index * config.episodes_per_update
                    + episode_index
                )
                scenario = build_training_scenario(
                    self.template, fleet_size, scenario_seed
                )
                require_capacity(
                    scenario, LayoutGraph.from_scenario(scenario), scenario.aircraft
                )
                result = collect_episode(
                    scenario,
                    policy,
                    scenario_seed=scenario_seed,
                    fleet_size=fleet_size,
                    max_steps=config.max_steps,
                )
                episodes.append(result)
            metrics = self._ppo_update(policy, optimizer, episodes)
            all_episodes.extend(episode.as_dict() for episode in episodes)
            print(
                f"[ppo] update={update_index} fleet={fleet_size} "
                f"statuses={[episode.status for episode in episodes]} "
                f"transitions={metrics['transitions']} "
                f"policy_loss={metrics['policy_loss']} value_loss={metrics['value_loss']}",
                flush=True,
            )
            update_reports.append(
                {
                    "update": update_index,
                    "fleet_size": fleet_size,
                    "episodes": [episode.as_dict() for episode in episodes],
                    **metrics,
                }
            )

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_hgat_policy(
            policy,
            str(self.checkpoint_path),
            metadata={
                "template": self.template_path,
                "training_config": config.as_dict(),
                "behavior_cloning": {
                    "states": len(bc_states),
                    "losses": bc_losses,
                    "episodes": bc_diagnostics,
                },
                "updates": update_reports,
            },
        )
        report = {
            "contract": "deck-ops/integrated-training",
            "schema_version": 1,
            "template": self.template_path,
            "training_config": config.as_dict(),
            "behavior_cloning": {
                "states": len(bc_states),
                "losses": bc_losses,
                "episodes": bc_diagnostics,
            },
            "updates": update_reports,
            "episodes": all_episodes,
            "checkpoint": str(self.checkpoint_path),
            "successes": sum(item["status"] == "complete" for item in all_episodes),
            "episodes_total": len(all_episodes),
        }
        output = self.output_dir / "training_report.json"
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report["report_path"] = str(output)
        return report

    def _behaviour_clone(
        self,
        policy: HGATPolicy,
        optimizer: torch.optim.Optimizer,
        states: list[dict[str, Any]],
    ) -> list[float]:
        if not states:
            return []
        losses: list[float] = []
        for _ in range(self.config.bc_epochs):
            total = 0.0
            for sample in states:
                observation = sample["observation"]
                target = torch.as_tensor(
                    [sample["action_index"]], dtype=torch.long, device=policy.device
                )
                logits, _ = policy(observation)
                loss = nn.functional.cross_entropy(logits.unsqueeze(0), target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.config.max_grad_norm)
                optimizer.step()
                total += float(loss.item())
            losses.append(total / len(states))
        return losses

    def _ppo_update(
        self,
        policy: HGATPolicy,
        optimizer: torch.optim.Optimizer,
        episodes: list[EpisodeResult],
    ) -> dict[str, Any]:
        advantages: list[float] = []
        returns: list[float] = []
        flat: list[dict[str, Any]] = []
        for episode in episodes:
            episode_advantages, episode_returns = _gae(
                episode.transitions,
                gamma=self.config.gamma,
                lam=self.config.gae_lambda,
                reward_scale=self.config.reward_scale,
                last_value=episode.last_value,
            )
            advantages.extend(episode_advantages)
            returns.extend(episode_returns)
            flat.extend(episode.transitions)
        if not flat:
            return {
                "transitions": 0,
                "policy_loss": None,
                "value_loss": None,
                "entropy": None,
            }
        advantage_tensor = torch.as_tensor(advantages, dtype=torch.float32)
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
            advantage_tensor.std() + 1e-8
        )
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        for position, transition in enumerate(flat):
            log_probability, entropy, value, _ = policy.evaluate_actions(
                transition["observation"], transition["action_index"]
            )
            ratio = torch.exp(log_probability - transition["log_probability"])
            advantage = advantage_tensor[position]
            unclipped = ratio * advantage
            clipped = (
                torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                )
                * advantage
            )
            policy_loss = -torch.min(unclipped, clipped)
            value_loss = nn.functional.mse_loss(
                value, torch.as_tensor(returns[position], dtype=torch.float32)
            )
            loss = (
                policy_loss
                + self.config.value_coef * value_loss
                - self.config.entropy_coef * entropy
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), self.config.max_grad_norm)
            optimizer.step()
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropies.append(float(entropy.item()))
        return {
            "transitions": len(flat),
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
        }


def _gae(
    transitions: list[dict[str, Any]],
    *,
    gamma: float,
    lam: float,
    reward_scale: float,
    last_value: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Compute GAE inside one episode; a truncated tail uses its bootstrap value."""

    advantages = [0.0] * len(transitions)
    last_advantage = 0.0
    next_value = float(last_value)
    for index in reversed(range(len(transitions))):
        transition = transitions[index]
        nonterminal = 0.0 if transition["done"] else 1.0
        delta = (
            transition["reward"] * reward_scale
            + gamma * next_value * nonterminal
            - transition["value"]
        )
        last_advantage = delta + gamma * lam * nonterminal * last_advantage
        advantages[index] = last_advantage
        next_value = transition["value"]
    returns = [
        advantage + transition["value"]
        for advantage, transition in zip(advantages, transitions)
    ]
    return advantages, returns
