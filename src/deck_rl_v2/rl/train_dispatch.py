"""Train the B2 dispatch-order candidate with BC + masked PPO."""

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
from ..two_phase import (
    _load_travel,
    assign_two_phase_slots,
    greedy_two_phase,
    solve_two_phase_scenario,
)
from .dispatch import (
    DispatchActorCritic,
    DispatchObservation,
    DispatchTransition,
    build_dispatch_observation,
    collect_dispatch,
    save_policy,
)
from .env import make_training_scenario
from .integration import report_from_fixed_recovery


@dataclass
class Demo:
    observation: DispatchObservation
    action_index: int = 0


def _collect_demonstrations(
    scenarios: Sequence[ScenarioV2],
    max_samples: int,
) -> list[Demo]:
    demos: list[Demo] = []
    for scenario in scenarios:
        travel = _load_travel(scenario)
        recovery = assign_two_phase_slots(scenario)
        if recovery is None:
            continue
        baseline = greedy_two_phase(scenario, travel, recovery)
        if not baseline.feasible:
            continue
        launch = baseline.launch_assignments

        def callback(snapshot):
            demos.append(Demo(build_dispatch_observation(scenario, snapshot), 0))
            return 0

        greedy_two_phase(
            scenario,
            travel,
            recovery,
            launch,
            dispatch_policy=callback,
        )
        if len(demos) >= max_samples:
            return demos[:max_samples]
    return demos


def _bc(
    policy: DispatchActorCritic,
    demos: Sequence[Demo],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    if not demos:
        return 0.0
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    order = np.arange(len(demos))
    losses: list[float] = []
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for index in batch:
                item = demos[int(index)]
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


def _advantages(
    transitions: Sequence[DispatchTransition],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[list[float], list[float]]:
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


def _ppo(
    policy: DispatchActorCritic,
    transitions: Sequence[DispatchTransition],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    if not transitions:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    advantages, returns = _advantages(transitions)
    adv = torch.tensor(advantages, dtype=torch.float32, device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    ret = torch.tensor(returns, dtype=torch.float32, device=device)
    old_log_probs = [item.log_prob for item in transitions]
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    order = np.arange(len(transitions))
    policy.train()
    metrics: list[dict[str, float]] = []
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            p_loss = torch.zeros((), device=device)
            v_loss = torch.zeros((), device=device)
            entropy = torch.zeros((), device=device)
            for index in batch:
                item = transitions[int(index)]
                scores, value = policy(item.observation, device=device)
                dist = Categorical(logits=scores)
                logp = dist.log_prob(
                    torch.tensor(item.action_index, dtype=torch.long, device=device)
                )
                ratio = torch.exp(logp - old_log_probs[int(index)])
                clipped = torch.clamp(ratio, 0.8, 1.2)
                p_loss = p_loss - torch.minimum(
                    ratio * adv[int(index)], clipped * adv[int(index)]
                )
                v_loss = v_loss + F.mse_loss(value, ret[int(index)])
                entropy = entropy + dist.entropy()
            count = len(batch)
            p_loss = p_loss / count
            v_loss = v_loss / count
            entropy = entropy / count
            loss = p_loss + 0.5 * v_loss - 0.01 * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            metrics.append(
                {
                    "policy_loss": float(p_loss.detach().cpu().item()),
                    "value_loss": float(v_loss.detach().cpu().item()),
                    "entropy": float(entropy.detach().cpu().item()),
                }
            )
    policy.eval()
    if not metrics:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    return {
        key: float(np.mean([item[key] for item in metrics]))
        for key in ("policy_loss", "value_loss", "entropy")
    }


def _baseline_parts(scenario: ScenarioV2):
    travel = _load_travel(scenario)
    recovery = assign_two_phase_slots(scenario)
    if recovery is None:
        return None, None, None
    allocation = greedy_two_phase(scenario, travel, recovery)
    if not allocation.feasible:
        return None, None, None
    return travel, recovery, allocation


def _evaluate(
    scenario: ScenarioV2,
    policy: DispatchActorCritic,
    *,
    device: torch.device,
    scenario_path: str,
) -> dict[str, object]:
    baseline = solve_two_phase_scenario(
        scenario,
        scenario_path=scenario_path,
        time_limit_seconds=60,
        seed=7,
    )
    if baseline.allocation.feasible:
        recovery = dict(baseline.allocation.assignments)
        launch = dict(baseline.allocation.launch_assignments)

        def choose(snapshot):
            observation = build_dispatch_observation(scenario, snapshot)
            return policy.act(
                observation, deterministic=True, device=device
            )[0]

        report = report_from_fixed_recovery(
            scenario,
            recovery,
            scenario_path=scenario_path,
            notes=("B2 dispatch evaluation",),
            fixed_launch=launch,
            dispatch_policy=choose,
        )
    else:
        report = None
    return {
        "baseline_feasible": baseline.feasible,
        "baseline_replay_makespan_min": (
            None if baseline.plan is None else baseline.plan.makespan_min
        ),
        "rl_replay_makespan_min": (
            None if report is None or report.plan is None else report.plan.makespan_min
        ),
        "rl_feasible": bool(report is not None and report.feasible),
        "selected": (
            "rl"
            if report is not None
            and baseline.plan is not None
            and report.plan is not None
            and report.plan.makespan_min < baseline.plan.makespan_min - 1e-6
            else "baseline"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the B2 dispatch candidate")
    parser.add_argument("--scenario", type=int, choices=(4, 10, 15), default=4)
    parser.add_argument("--train-scenarios", type=int, default=12)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--bc-samples", type=int, default=512)
    parser.add_argument("--bc-epochs", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--checkpoint",
        default="output/v2/rl/deck_v2_b2_dispatch_policy.pt",
    )
    parser.add_argument("--output", default="output/v2/rl/train_b2.json")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    path = root / "configs" / f"deck_v2_{args.scenario}ac.yaml"
    base = load_scenario_v2(path)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    scenarios = [
        make_training_scenario(base, args.seed * 1000 + index)
        for index in range(args.train_scenarios)
    ]
    policy = DispatchActorCritic(hidden_dim=args.hidden_dim).to(device)
    demos = _collect_demonstrations(scenarios, args.bc_samples)
    bc_loss = _bc(
        policy,
        demos,
        device=device,
        epochs=args.bc_epochs,
        batch_size=16,
        rng=rng,
    )
    history: list[dict[str, object]] = []
    for update in range(1, args.updates + 1):
        transitions: list[DispatchTransition] = []
        rewards: list[float] = []
        makespans: list[float] = []
        for episode in range(args.episodes):
            scenario = scenarios[(update * args.episodes + episode) % len(scenarios)]
            travel, recovery, allocation = _baseline_parts(scenario)
            if travel is None:
                continue
            result, episode_transitions, baseline_makespan = collect_dispatch(
                scenario,
                policy,
                travel=travel,
                fixed_recovery=recovery,
                fixed_launch=allocation.launch_assignments,
                device=device,
            )
            transitions.extend(episode_transitions)
            if episode_transitions:
                rewards.append(episode_transitions[-1].reward)
            if result.makespan_min is not None:
                makespans.append(result.makespan_min)
        metrics = _ppo(
            policy,
            transitions,
            device=device,
            epochs=4,
            batch_size=16,
            rng=rng,
        )
        record = {
            "update": update,
            "episodes": len(makespans),
            "mean_proxy_makespan": float(np.mean(makespans)) if makespans else None,
            "mean_reward": float(np.mean(rewards)) if rewards else None,
            **metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

    checkpoint = root / args.checkpoint
    save_policy(
        policy,
        checkpoint,
        metadata={
            "schema": "deck-v2-dispatch-policy/1",
            "stage": "B2",
            "hidden_dim": args.hidden_dim,
            "scenario": f"deck_v2_{args.scenario}ac",
            "train_scenarios": args.train_scenarios,
            "updates": args.updates,
            "bc_loss": bc_loss,
            "history": history,
        },
    )
    result: dict[str, object] = {
        "schema": "deck-v2-rl-train/1",
        "stage": "B2",
        "scenario": f"deck_v2_{args.scenario}ac",
        "device": str(device),
        "checkpoint": str(checkpoint),
        "demonstrations": len(demos),
        "bc_loss": bc_loss,
        "history": history,
    }
    if not args.no_eval:
        result["evaluation"] = _evaluate(
            base,
            policy,
            device=device,
            scenario_path=str(path),
        )
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
