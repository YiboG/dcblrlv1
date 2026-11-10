"""Train the A-stage recovery-slot candidate policy with BC + masked PPO."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from ..scenario import ScenarioV2, load_scenario_v2
from ..two_phase import solve_two_phase_scenario
from .env import EpisodeOutcome, SlotAllocationEnv, make_training_scenario
from .integration import report_from_fixed_recovery, rollout_slot_policy
from .observation import SlotObservation
from .policy import SlotActorCritic, save_policy


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Transition:
    observation: SlotObservation
    action_index: int
    log_prob: float
    value: float
    reward: float
    done: bool


@dataclass
class Demonstration:
    observation: SlotObservation
    action_index: int


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return device


def _collect_demonstrations(
    scenarios: Sequence[ScenarioV2],
    max_samples: int,
    *,
    launch_actions: bool = False,
) -> list[Demonstration]:
    demonstrations: list[Demonstration] = []
    for scenario in scenarios:
        env = SlotAllocationEnv(scenario, launch_actions=launch_actions)
        while not env.done:
            candidates = env.candidate_slots()
            action_index = env.expert_action_index()
            if not candidates or action_index is None:
                break
            demonstrations.append(
                Demonstration(env.observation(), action_index)
            )
            env.step(candidates[action_index])
            if len(demonstrations) >= max_samples:
                return demonstrations
    return demonstrations


def _behavior_clone(
    policy: SlotActorCritic,
    demonstrations: Sequence[Demonstration],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    if not demonstrations:
        return 0.0
    policy.train()
    order = np.arange(len(demonstrations))
    losses: list[float] = []
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for index in batch:
                item = demonstrations[int(index)]
                scores, _ = policy(item.observation, device=device)
                target = torch.tensor(
                    [item.action_index], dtype=torch.long, device=device
                )
                loss = loss + F.cross_entropy(scores.unsqueeze(0), target)
            loss = loss / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
    policy.eval()
    return float(np.mean(losses)) if losses else 0.0


def _rollout_episode(
    policy: SlotActorCritic,
    scenario: ScenarioV2,
    *,
    device: torch.device,
    launch_actions: bool = False,
) -> tuple[list[Transition], EpisodeOutcome]:
    env = SlotAllocationEnv(scenario, launch_actions=launch_actions)
    transitions: list[Transition] = []
    while not env.done:
        candidates = env.candidate_slots()
        if not candidates:
            env.dead_end = True
            env._finish()
            break
        observation = env.observation()
        action_index, log_prob, value = policy.act(
            observation, deterministic=False, device=device
        )
        reward, done, _ = env.step(candidates[action_index])
        transitions.append(
            Transition(
                observation=observation,
                action_index=action_index,
                log_prob=log_prob,
                value=value,
                reward=reward,
                done=done,
            )
        )
    if env.outcome is None:
        raise RuntimeError("episode finished without an outcome")
    return transitions, env.outcome


def _advantages(
    transitions: Sequence[Transition],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[list[float], list[float]]:
    values = [item.value for item in transitions]
    advantages = [0.0] * len(transitions)
    returns = [0.0] * len(transitions)
    next_value = 0.0
    next_advantage = 0.0
    for index in range(len(transitions) - 1, -1, -1):
        item = transitions[index]
        mask = 0.0 if item.done else 1.0
        delta = item.reward + gamma * next_value * mask - item.value
        advantage = delta + gamma * gae_lambda * mask * next_advantage
        advantages[index] = advantage
        returns[index] = advantage + item.value
        next_value = item.value
        next_advantage = advantage
    return advantages, returns


def _ppo_update(
    policy: SlotActorCritic,
    transitions: Sequence[Transition],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    if not transitions:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    advantages, returns = _advantages(transitions)
    advantage_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
    advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
        advantage_tensor.std(unbiased=False) + 1e-8
    )
    return_tensor = torch.tensor(returns, dtype=torch.float32, device=device)
    old_log_probs = [item.log_prob for item in transitions]
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    indices = np.arange(len(transitions))
    metrics: list[dict[str, float]] = []
    for _ in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            policy_loss = torch.zeros((), device=device)
            value_loss = torch.zeros((), device=device)
            entropy_sum = torch.zeros((), device=device)
            for index in batch:
                item = transitions[int(index)]
                scores, value = policy(item.observation, device=device)
                distribution = Categorical(logits=scores)
                new_log_prob = distribution.log_prob(
                    torch.tensor(item.action_index, dtype=torch.long, device=device)
                )
                ratio = torch.exp(new_log_prob - old_log_probs[int(index)])
                clipped = torch.clamp(ratio, 0.8, 1.2)
                policy_loss = policy_loss - torch.minimum(
                    ratio * advantage_tensor[int(index)],
                    clipped * advantage_tensor[int(index)],
                )
                value_loss = value_loss + F.mse_loss(
                    value, return_tensor[int(index)]
                )
                entropy_sum = entropy_sum + distribution.entropy()
            count = len(batch)
            policy_loss = policy_loss / count
            value_loss = value_loss / count
            entropy = entropy_sum / count
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            metrics.append(
                {
                    "policy_loss": float(policy_loss.detach().cpu().item()),
                    "value_loss": float(value_loss.detach().cpu().item()),
                    "entropy": float(entropy.detach().cpu().item()),
                }
            )
    return {
        key: float(np.mean([item[key] for item in metrics]))
        for key in ("policy_loss", "value_loss", "entropy")
    } if metrics else {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}


def _evaluate(
    scenario: ScenarioV2,
    policy: SlotActorCritic,
    *,
    device: torch.device,
    scenario_path: str,
    launch_actions: bool = False,
) -> dict[str, object]:
    outcome = rollout_slot_policy(
        scenario,
        policy,
        device=str(device),
        launch_actions=launch_actions,
    )
    report = (
        report_from_fixed_recovery(
            scenario,
            outcome.assignment,
            scenario_path=scenario_path,
            notes=("RL policy evaluation",),
            fixed_launch=outcome.launch_assignment if launch_actions else None,
        )
        if outcome.valid and outcome.feasible
        else None
    )
    return {
        "outcome": outcome.as_dict(),
        "rl_replay_makespan_min": (
            None if report is None or report.plan is None else report.plan.makespan_min
        ),
        "rl_feasible": bool(report is not None and report.feasible),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the V2 recovery-slot RL candidate (A-stage)"
    )
    parser.add_argument("--scenario", type=int, choices=(4, 10, 15), default=4)
    parser.add_argument("--train-scenarios", type=int, default=12)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--bc-samples", type=int, default=256)
    parser.add_argument("--bc-epochs", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--launch-actions",
        action="store_true",
        help="also choose a launch slot for each aircraft (B1)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--checkpoint",
        default="output/v2/rl/deck_v2_slot_policy.pt",
    )
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--output", default="output/v2/rl/train_result.json")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    scenario_path = root / "configs" / f"deck_v2_{args.scenario}ac.yaml"
    base = load_scenario_v2(scenario_path)
    device = _device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    training_scenarios = [
        make_training_scenario(base, args.seed * 1000 + index)
        for index in range(args.train_scenarios)
    ]
    policy = SlotActorCritic(hidden_dim=args.hidden_dim).to(device)
    demonstrations = _collect_demonstrations(
        training_scenarios,
        args.bc_samples,
        launch_actions=args.launch_actions,
    )
    bc_loss = _behavior_clone(
        policy,
        demonstrations,
        device=device,
        epochs=args.bc_epochs,
        batch_size=16,
        rng=rng,
    )

    history: list[dict[str, object]] = []
    for update in range(1, args.updates + 1):
        transitions: list[Transition] = []
        outcomes: list[EpisodeOutcome] = []
        for episode in range(args.episodes):
            scenario = training_scenarios[
                (update * args.episodes + episode) % len(training_scenarios)
            ]
            episode_transitions, outcome = _rollout_episode(
                policy,
                scenario,
                device=device,
                launch_actions=args.launch_actions,
            )
            transitions.extend(episode_transitions)
            outcomes.append(outcome)
        update_metrics = _ppo_update(
            policy,
            transitions,
            device=device,
            epochs=4,
            batch_size=16,
            rng=rng,
        )
        history.append(
            {
                "update": update,
                "feasible_rate": float(
                    np.mean([outcome.feasible for outcome in outcomes])
                ),
                "mean_proxy_makespan": float(
                    np.mean(
                        [
                            outcome.makespan_min
                            for outcome in outcomes
                            if outcome.makespan_min is not None
                        ]
                    )
                )
                if any(outcome.makespan_min is not None for outcome in outcomes)
                else None,
                "mean_reward": float(
                    np.mean([outcome.reward for outcome in outcomes])
                ),
                **update_metrics,
            }
        )
        print(json.dumps(history[-1], ensure_ascii=False))

    checkpoint = root / args.checkpoint
    save_policy(
        policy,
        checkpoint,
        metadata={
            "schema": "deck-v2-slot-policy/1",
            "stage": "A",
            "hidden_dim": args.hidden_dim,
            "scenario": f"deck_v2_{args.scenario}ac",
            "stage": "B1" if args.launch_actions else "A",
            "launch_actions": args.launch_actions,
            "train_scenarios": args.train_scenarios,
            "updates": args.updates,
            "bc_loss": bc_loss,
            "history": history,
        },
    )
    result: dict[str, object] = {
        "schema": "deck-v2-rl-train/1",
        "stage": "B1" if args.launch_actions else "A",
        "scenario": f"deck_v2_{args.scenario}ac",
        "device": str(device),
        "checkpoint": str(checkpoint),
        "demonstrations": len(demonstrations),
        "bc_loss": bc_loss,
        "history": history,
    }
    if not args.no_eval:
        result["evaluation"] = _evaluate(
            base,
            policy,
            device=device,
            scenario_path=str(scenario_path),
            launch_actions=args.launch_actions,
        )
        baseline = solve_two_phase_scenario(
            base,
            scenario_path=str(scenario_path),
            time_limit_seconds=60,
            seed=args.seed,
        )
        result["baseline"] = {
            "feasible": baseline.feasible,
            "allocation_makespan_min": baseline.allocation.makespan_min,
            "replay_makespan_min": (
                None if baseline.plan is None else baseline.plan.makespan_min
            ),
            "candidate_source": baseline.candidate_source,
        }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
