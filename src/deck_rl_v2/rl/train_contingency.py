"""Train and evaluate the contingency policies (one checkpoint per family).

Two stages, matching the rest of the repository:

1. behaviour cloning from the deterministic action for the same instance;
2. masked PPO against the judged cost of the action, where the cost comes from
   the same scheduler the deterministic baseline uses.

The training signal is the allocation-level schedule (``exact=False``), which is
cheap enough to run hundreds of episodes; the finalists are re-scored with the
full replay, frame audit and clearance report.  The gap between the two is
reported rather than hidden.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from deck_rl_v2.scenario import load_scenario_v2

from .contingency import (
    FAMILIES,
    ContingencyInstance,
    baseline_action,
    evaluate,
    order_from_actions,
    order_options,
    sample_instance,
    slot_options,
)
from .contingency_policy import (
    ActionScorer,
    PolicyConfig,
    load_policy,
    masked_softmax,
    save_policy,
)

SLOT_FEATURES = 8
ORDER_FEATURES = 7


@dataclass
class Step:
    features: list[list[float]]
    mask: list[int]
    context: list[float]
    action: int
    log_prob: float
    value: float
    reward: float = 0.0


@dataclass
class Episode:
    instance: ContingencyInstance
    steps: list[Step] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    cost: float = math.inf
    baseline_cost: float = math.inf
    feasible: bool = True


def _context(instance: ContingencyInstance) -> list[float]:
    family_index = FAMILIES.index(instance.family) / max(1, len(FAMILIES) - 1)
    scenario = instance.scenario
    return [
        family_index,
        len([a for a in scenario.fleet if a.launch_required]) / 20.0,
        1.0 if instance.action_space == "slot" else 0.0,
        instance.freeze_min / max(1.0, scenario.max_time_min),
    ]


def _tensors(instance: ContingencyInstance, features: list[list[float]], mask: list[int], context: list[float]):
    return (
        torch.tensor([features], dtype=torch.float32),
        torch.tensor([mask], dtype=torch.float32),
        torch.tensor([context], dtype=torch.float32),
    )


def _forward(policy: ActionScorer, tensors):
    features, _mask, context = tensors
    return policy(features, context)


def run_episode(
    policy: ActionScorer,
    instance: ContingencyInstance,
    *,
    deterministic: bool = False,
    labels: list[str] | None = None,
    exact: bool = False,
) -> Episode:
    """One rollout; ``labels`` forces the deterministic action (behaviour cloning)."""

    episode = Episode(instance=instance)
    context = _context(instance)
    if instance.action_space == "slot":
        options = slot_options(instance)
        features = [list(option.features) for option in options]
        mask = [1] * len(options)
        tensors = _tensors(instance, features, mask, context)
        with torch.no_grad():
            logits, value = _forward(policy, tensors)
            probs = masked_softmax(logits, tensors[1])[0]
        if labels:
            action = next(
                (index for index, option in enumerate(options) if option.label == labels[0]),
                0,
            )
        elif deterministic:
            action = int(torch.argmax(probs).item())
        else:
            action = int(torch.multinomial(probs, 1).item())
        episode.steps.append(
            Step(
                features=features,
                mask=mask,
                context=context,
                action=action,
                log_prob=float(torch.log(probs[action] + 1e-12)),
                value=float(value.item()),
            )
        )
        outcome = evaluate(instance, slot_id=options[action].label, exact=exact)
        episode.cost = outcome["cost"]
        episode.feasible = outcome["feasible"]
        baseline = evaluate(instance, exact=exact, **baseline_action(instance))
        episode.baseline_cost = baseline["cost"]
        return episode

    placed: list[str] = []
    if labels is None:
        pending = [a.id for a in instance.scenario.fleet if a.launch_required]
    else:
        pending = list(labels)
    while pending:
        options, mask = order_options(instance, placed)
        if not options:
            break
        features = [list(option.features) for option in options]
        tensors = _tensors(instance, features, mask, context)
        with torch.no_grad():
            logits, value = _forward(policy, tensors)
            probs = masked_softmax(logits, tensors[1])[0]
        if labels is not None:
            target = pending[0]
            action = next(
                (index for index, option in enumerate(options) if option.label == target),
                int(torch.argmax(probs).item()),
            )
        elif deterministic:
            action = int(torch.argmax(probs).item())
        else:
            action = int(torch.multinomial(probs, 1).item())
        chosen = options[action].label
        episode.steps.append(
            Step(
                features=features,
                mask=mask,
                context=context,
                action=action,
                log_prob=float(torch.log(probs[action] + 1e-12)),
                value=float(value.item()),
            )
        )
        placed.append(chosen)
        pending.remove(chosen)
    final_order = order_from_actions(placed, instance)
    outcome = evaluate(instance, order=final_order, exact=exact)
    episode.cost = outcome["cost"]
    episode.feasible = outcome["feasible"]
    baseline = evaluate(instance, exact=exact, **baseline_action(instance))
    episode.baseline_cost = baseline["cost"]
    return episode


def choose_slot(policy: ActionScorer, instance: ContingencyInstance) -> str:
    """Deterministic slot choice for a slot-space instance."""

    options = slot_options(instance)
    features = [list(option.features) for option in options]
    tensors = _tensors(instance, features, [1] * len(options), _context(instance))
    with torch.no_grad():
        logits, _value = _forward(policy, tensors)
        index = int(torch.argmax(masked_softmax(logits, tensors[1])[0]).item())
    return options[index].label


def reward_of(episode: Episode) -> float:
    if not math.isfinite(episode.cost):
        return -1.0
    baseline = episode.baseline_cost
    if not math.isfinite(baseline) or baseline <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, (baseline - episode.cost) / max(1.0, baseline)))


def _bc_step(policy: ActionScorer, optimizer, episode: Episode) -> float:
    total = 0.0
    for step in episode.steps:
        tensors = _tensors(
            episode.instance, step.features, step.mask, step.context
        )
        logits, _value = _forward(policy, tensors)
        log_probs = torch.log(masked_softmax(logits, tensors[1])[0] + 1e-12)
        loss = -log_probs[step.action]
        optimizer.zero_grad()
        loss.backward()
        nn_utils_clip(policy)
        optimizer.step()
        total += float(loss.item())
    return total


def nn_utils_clip(policy: ActionScorer, value: float = 1.0) -> None:
    torch.nn.utils.clip_grad_norm_(policy.parameters(), value)


def train(
    *,
    family: str,
    scenario_path: str,
    updates: int,
    episodes_per_update: int,
    bc_instances: int,
    bc_epochs: int,
    learning_rate: float,
    seed: int,
    checkpoint: str | None,
    output: str | None,
    device: str = "cpu",
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = load_scenario_v2(scenario_path)
    feature_dim = SLOT_FEATURES if family == "insert" else ORDER_FEATURES
    policy = ActionScorer(PolicyConfig(feature_dim=feature_dim)).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    started = time.perf_counter()
    # ---- stage 1: behaviour cloning from the deterministic action
    bc_loss = 0.0
    for index in range(bc_instances):
        instance = sample_instance(family, base, seed=seed * 1000 + index)
        labels = baseline_action(instance)
        label = [labels["slot_id"]] if "slot_id" in labels else labels["order"]
        episode = run_episode(policy, instance, labels=label)
        bc_loss += _bc_step(policy, optimizer, episode)
    bc_loss = bc_loss / max(1, bc_instances)

    # ---- stage 2: masked PPO
    history: list[dict] = []
    gamma = 0.99
    for update in range(updates):
        episodes: list[Episode] = []
        for episode_index in range(episodes_per_update):
            instance = sample_instance(
                family, base, seed=seed * 100000 + update * 100 + episode_index + 5000
            )
            episode = run_episode(policy, instance)
            reward = reward_of(episode)
            episode.steps[-1].reward = reward
            episodes.append(episode)
        losses_value = 0.0
        for episode in episodes:
            returns = 0.0
            for step in reversed(episode.steps):
                returns = step.reward + gamma * returns
                tensors = _tensors(
                    episode.instance, step.features, step.mask, step.context
                )
                logits, value = _forward(policy, tensors)
                log_probs = torch.log(masked_softmax(logits, tensors[1])[0] + 1e-12)
                advantage = returns - float(value.item())
                loss = -(log_probs[step.action] * advantage) + 0.5 * (
                    value - returns
                ) ** 2
                optimizer.zero_grad()
                loss.backward()
                nn_utils_clip(policy)
                optimizer.step()
                losses_value += float(loss.item())
            episode.steps[-1].reward = reward
        history.append(
            {
                "update": update,
                "mean_reward": float(np.mean([reward_of(e) for e in episodes])),
                "mean_cost": float(np.mean([e.cost for e in episodes])),
                "mean_baseline": float(np.mean([e.baseline_cost for e in episodes])),
                "loss": losses_value / max(1, len(episodes)),
            }
        )

    # ---- held-out evaluation (cheap signal) and exact feasibility check
    held_out = []
    for index in range(8):
        instance = sample_instance(family, base, seed=900000 + index)
        episode = run_episode(policy, instance, deterministic=True)
        held_out.append(
            {
                "seed": 900000 + index,
                "cost": episode.cost,
                "baseline": episode.baseline_cost,
                "reward": reward_of(episode),
                "feasible": episode.feasible,
            }
        )
    exact_checks = []
    for index in range(2):
        instance = sample_instance(family, base, seed=950000 + index)
        episode = run_episode(policy, instance, deterministic=True, exact=True)
        exact_checks.append(
            {
                "seed": 950000 + index,
                "cost": episode.cost,
                "baseline": episode.baseline_cost,
                "feasible": episode.feasible,
            }
        )

    meta = {
        "family": family,
        "scenario": scenario_path,
        "updates": updates,
        "episodes_per_update": episodes_per_update,
        "bc_instances": bc_instances,
        "bc_epochs": bc_epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "feature_dim": feature_dim,
    }
    if checkpoint:
        save_policy(checkpoint, policy, meta)
    summary = {
        **meta,
        "bc_loss": bc_loss,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "history": history,
        "held_out": held_out,
        "exact": exact_checks,
        "mean_held_out_reward": float(np.mean([item["reward"] for item in held_out])),
        "improved": sum(
            1
            for item in held_out
            if item["feasible"] and item["cost"] < item["baseline"] - 1e-9
        ),
        "equal": sum(
            1
            for item in held_out
            if item["feasible"] and abs(item["cost"] - item["baseline"]) <= 1e-9
        ),
        "infeasible": sum(1 for item in held_out if not item["feasible"]),
    }
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary


def evaluate_checkpoint(
    *,
    family: str,
    scenario_path: str,
    checkpoint: str,
    instances: int,
    exact: bool,
) -> dict:
    base = load_scenario_v2(scenario_path)
    policy, _meta = load_policy(checkpoint)
    rows = []
    for index in range(instances):
        instance = sample_instance(family, base, seed=990000 + index)
        episode = run_episode(policy, instance, deterministic=True, exact=exact)
        rows.append(
            {
                "seed": 990000 + index,
                "cost": episode.cost,
                "baseline": episode.baseline_cost,
                "feasible": episode.feasible,
            }
        )
    return {
        "family": family,
        "exact": exact,
        "instances": instances,
        "improved": sum(
            1
            for row in rows
            if row["feasible"] and row["cost"] < row["baseline"] - 1e-9
        ),
        "equal": sum(
            1
            for row in rows
            if row["feasible"] and abs(row["cost"] - row["baseline"]) <= 1e-9
        ),
        "worse": sum(
            1
            for row in rows
            if row["feasible"] and row["cost"] > row["baseline"] + 1e-9
        ),
        "infeasible": sum(1 for row in rows if not row["feasible"]),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--scenario", default="configs/deck_v2_4ac.yaml")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=3, dest="episodes_per_update")
    parser.add_argument("--bc-instances", type=int, default=8)
    parser.add_argument("--bc-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--evaluate", default=None, help="checkpoint for a read-only evaluation")
    parser.add_argument("--instances", type=int, default=8)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args(argv)
    if args.evaluate:
        result = evaluate_checkpoint(
            family=args.family,
            scenario_path=args.scenario,
            checkpoint=args.evaluate,
            instances=args.instances,
            exact=args.exact,
        )
    else:
        result = train(
            family=args.family,
            scenario_path=args.scenario,
            updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            bc_instances=args.bc_instances,
            bc_epochs=args.bc_epochs,
            learning_rate=args.learning_rate,
            seed=args.seed,
            checkpoint=args.checkpoint,
            output=args.output,
        )
    print(json.dumps(result, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
