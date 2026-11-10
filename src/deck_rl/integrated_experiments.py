"""Evaluation, paired comparison and case generation for integrated RL.

All comparisons run the rule baseline and the learned policy on the *same*
resampled scenario.  Success is the primary metric: a faster makespan from a
failed episode is never counted as an improvement.  Regret is computed only on
scenario pairs where both agents complete, and the confidence interval uses the
existing paired percentile bootstrap.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .baseline import HeuristicPolicy, RandomMaskedPolicy
from .config import ScenarioConfig, load_scenario
from .env import DeckOperationEnv
from .graph_observation import build_graph_observation
from .hgat_policy import HGATPolicy, load_hgat_policy
from .integrated_training import build_training_scenario
from .layout import LayoutGraph
from .scenario_generator import save_scenario_manifest
from .stats import paired_bootstrap_mean_ci

__all__ = [
    "Outcome",
    "compare_rows",
    "evaluate_pairs",
    "generate_cases",
    "replay_plan",
    "run_episode",
    "write_layout_svg",
]


@dataclass(frozen=True)
class Outcome:
    agent: str
    fleet_size: int
    scenario_seed: int
    status: str
    makespan_min: float | None
    steps: int
    wall_seconds: float
    deadlock_reason: str | None
    mean_candidate_actions: float


def run_episode(
    config: ScenarioConfig,
    agent: str,
    *,
    fleet_size: int,
    scenario_seed: int,
    policy: HGATPolicy | None = None,
    heuristic: HeuristicPolicy | None = None,
    random_policy: RandomMaskedPolicy | None = None,
    max_steps: int = 160,
    deterministic: bool = True,
) -> tuple[Outcome, dict[str, Any]]:
    env = DeckOperationEnv(config, seed=scenario_seed)
    layout = LayoutGraph.from_scenario(config)
    heuristic = heuristic or HeuristicPolicy()
    random_policy = random_policy or RandomMaskedPolicy(seed=scenario_seed)
    counts: list[int] = []
    start = time.perf_counter()
    steps = 0
    while not env.done and steps < max_steps:
        actions = env.candidate_actions()
        if not actions:
            break
        state = env.observe()
        if agent == "hgat":
            if policy is None:
                raise ValueError("an HGATPolicy is required for agent='hgat'")
            observation = build_graph_observation(state, list(actions), layout)
            index, _, _ = policy.act(
                observation, np.ones(len(actions), dtype=bool), deterministic=deterministic
            )
        elif agent == "heuristic":
            index = heuristic.choose(state, actions)
        elif agent == "random":
            index = random_policy.choose(state, actions)
        else:
            raise ValueError(f"unknown agent: {agent}")
        env.step(actions[index])
        counts.append(len(actions))
        steps += 1
    summary = env.summary()
    outcome = Outcome(
        agent=agent,
        fleet_size=fleet_size,
        scenario_seed=scenario_seed,
        status=str(summary["status"]),
        makespan_min=summary["makespan_min"],
        steps=steps,
        wall_seconds=time.perf_counter() - start,
        deadlock_reason=summary["deadlock_reason"],
        mean_candidate_actions=float(np.mean(counts)) if counts else 0.0,
    )
    return outcome, summary


def replay_plan(
    config: ScenarioConfig,
    labels: Sequence[str],
    *,
    fleet_size: int,
    scenario_seed: int = 0,
    agent: str = "witness",
) -> tuple[Outcome, dict[str, Any]]:
    """Replay a witnessed action-label sequence and return its schedule."""

    env = DeckOperationEnv(config, seed=scenario_seed)
    start = time.perf_counter()
    steps = 0
    for label in labels:
        actions = env.candidate_actions()
        mapping = {action.label: action for action in actions}
        if label not in mapping:
            mapping = {action.label: action for action in env.legal_actions()}
        if label not in mapping:
            raise ValueError(f"witness action is no longer legal: {label}")
        env.step(mapping[label])
        steps += 1
    summary = env.summary()
    outcome = Outcome(
        agent=agent,
        fleet_size=fleet_size,
        scenario_seed=scenario_seed,
        status=str(summary["status"]),
        makespan_min=summary["makespan_min"],
        steps=steps,
        wall_seconds=time.perf_counter() - start,
        deadlock_reason=summary["deadlock_reason"],
        mean_candidate_actions=0.0,
    )
    return outcome, summary


def evaluate_pairs(
    template_path: str | Path,
    *,
    checkpoint: str | Path | None,
    fleet_sizes: Sequence[int],
    scenario_seeds: Sequence[int],
    max_steps: int = 160,
) -> list[dict[str, Any]]:
    """Run heuristic and H-GAT on identical scenarios and return paired rows."""

    template = load_scenario(template_path)
    policy = load_hgat_policy(str(checkpoint)) if checkpoint else None
    rows: list[dict[str, Any]] = []
    for index, scenario_seed in enumerate(scenario_seeds):
        fleet_size = fleet_sizes[index % len(fleet_sizes)]
        config = build_training_scenario(template, fleet_size, scenario_seed)
        baseline, _ = run_episode(
            config,
            "heuristic",
            fleet_size=fleet_size,
            scenario_seed=scenario_seed,
            max_steps=max_steps,
        )
        learned, _ = run_episode(
            config,
            "hgat",
            fleet_size=fleet_size,
            scenario_seed=scenario_seed,
            policy=policy,
            max_steps=max_steps,
        )
        rows.append(
            {
                "fleet_size": fleet_size,
                "scenario_seed": scenario_seed,
                "heuristic": asdict(baseline),
                "hgat": asdict(learned),
            }
        )
        print(
            f"[eval] {fleet_size}ac seed={scenario_seed} "
            f"heuristic={baseline.status}/{baseline.makespan_min} "
            f"hgat={learned.status}/{learned.makespan_min}",
            flush=True,
        )
    return rows


def compare_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarise success rates and paired makespan regret."""

    def agent_rows(agent: str) -> list[dict[str, Any]]:
        return [row[agent] for row in rows]

    summary: dict[str, Any] = {"pairs": len(rows)}
    for agent in ("heuristic", "hgat"):
        values = agent_rows(agent)
        successes = [value for value in values if value["status"] == "complete"]
        summary[agent] = {
            "successes": len(successes),
            "success_rate": len(successes) / max(1, len(values)),
            "makespan_median_min": (
                statistics.median(value["makespan_min"] for value in successes)
                if successes
                else None
            ),
            "makespan_mean_min": (
                float(np.mean([value["makespan_min"] for value in successes]))
                if successes
                else None
            ),
            "mean_wall_seconds": float(np.mean([value["wall_seconds"] for value in values])),
            "mean_candidate_actions": float(
                np.mean([value["mean_candidate_actions"] for value in values])
            ),
            "deadlock_reasons": _reason_counts(values),
        }
    regrets = [
        row["hgat"]["makespan_min"] - row["heuristic"]["makespan_min"]
        for row in rows
        if row["hgat"]["status"] == "complete"
        and row["heuristic"]["status"] == "complete"
    ]
    mean, low, high = paired_bootstrap_mean_ci(regrets, seed=17)
    summary["paired_regret"] = {
        "count": len(regrets),
        "mean_min": mean,
        "ci95_low_min": low,
        "ci95_high_min": high,
    }
    summary["claim"] = {
        "success_not_worse": summary["hgat"]["successes"]
        >= summary["heuristic"]["successes"],
        "mean_regret_negative": mean is not None and mean < 0.0,
        "ci_upper_negative": high is not None and high < 0.0,
    }
    summary["claim"]["statistically_better"] = all(summary["claim"].values())
    return summary


def generate_cases(
    *,
    checkpoint: str | Path | None,
    output_dir: str | Path = "output/integrated/cases",
) -> dict[str, Any]:
    """Write representative schedules, failures and one layout drawing."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fast_template = load_scenario("configs/integrated_layout_8_fast.yaml")
    training_template = load_scenario("configs/integrated_rl_training.yaml")
    cases: list[dict[str, Any]] = []

    def save_case(
        name: str,
        config: ScenarioConfig,
        agent: str,
        *,
        fleet_size: int,
        scenario_seed: int,
        policy: HGATPolicy | None = None,
    ) -> dict[str, Any]:
        outcome, summary = run_episode(
            config,
            agent,
            fleet_size=fleet_size,
            scenario_seed=scenario_seed,
            policy=policy,
        )
        schedule_path = output_dir / f"{name}.schedule.json"
        schedule_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        save_scenario_manifest(config, output_dir / f"{name}.scenario.json")
        record = {
            "name": name,
            "agent": agent,
            "fleet_size": fleet_size,
            "scenario_seed": scenario_seed,
            "status": outcome.status,
            "makespan_min": outcome.makespan_min,
            "steps": outcome.steps,
            "wall_seconds": round(outcome.wall_seconds, 3),
            "deadlock_reason": outcome.deadlock_reason,
            "schedule": str(schedule_path),
            "scenario": str(output_dir / f"{name}.scenario.json"),
        }
        cases.append(record)
        return record

    save_case(
        "heuristic_4ac_seed9000",
        build_training_scenario(training_template, 4, 9000),
        "heuristic",
        fleet_size=4,
        scenario_seed=9000,
    )
    save_case(
        "heuristic_5ac_seed9001",
        build_training_scenario(training_template, 5, 9001),
        "heuristic",
        fleet_size=5,
        scenario_seed=9001,
    )
    save_case(
        "heuristic_8ac_full",
        fast_template,
        "heuristic",
        fleet_size=8,
        scenario_seed=0,
    )
    if checkpoint:
        policy = load_hgat_policy(str(checkpoint))
        save_case(
            "hgat_4ac_seed5004",
            build_training_scenario(training_template, 4, 5004),
            "hgat",
            fleet_size=4,
            scenario_seed=5004,
            policy=policy,
        )
        save_case(
            "hgat_5ac_seed5007",
            build_training_scenario(training_template, 5, 5007),
            "hgat",
            fleet_size=5,
            scenario_seed=5007,
            policy=policy,
        )
    write_layout_svg(
        build_training_scenario(training_template, 4, 5000),
        output_dir / "layout_4ac_seed5000.svg",
        title="ford_one_stop deck · integrated layout · 4 aircraft · seed 5000",
    )
    report = {"cases": cases, "svg": str(output_dir / "layout_4ac_seed5000.svg")}
    (output_dir / "cases.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def write_layout_svg(
    config: ScenarioConfig, path: str | Path, *, title: str | None = None
) -> Path:
    """Draw deck, zones, corridors, runways, sites and initial aircraft."""

    path = Path(path)
    min_x, min_y, max_x, max_y = config.deck_bounds_m
    width, height = max_x - min_x, max_y - min_y
    scale = 1000.0 / max(width, height)
    left, top, margin = 20.0, 46.0, 20.0
    legend_height = 64.0
    canvas_width = 1000.0 + 2 * margin
    canvas_height = top + height * scale + 2 * margin + legend_height

    def project(x: float, y: float) -> tuple[float, float]:
        return (left + (x - min_x) * scale, top + (y - min_y) * scale)

    def polygon_points(points) -> str:
        return " ".join(
            f"{px:.2f},{py:.2f}" for px, py in (project(x, y) for x, y in points)
        )

    zone_colors = {
        "bow_recovery": "#dbeafe",
        "starboard_transition": "#dcfce7",
        "stern_transition": "#fef3c7",
    }
    title_text = title or "ford_one_stop deck · integrated layout"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width:.0f}" '
        f'height="{canvas_height:.0f}" viewBox="0 0 {canvas_width:.0f} {canvas_height:.0f}" '
        'font-family="Microsoft YaHei, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{left:.2f}" y="24" font-size="15" font-weight="bold" '
        f'fill="#0f172a">{title_text}</text>',
        f'<polygon points="{polygon_points(config.deck_polygon)}" fill="#ffffff" '
        'stroke="#334155" stroke-width="2"/>',
    ]
    for zone, polygon in config.parking_zones.items():
        parts.append(
            f'<polygon points="{polygon_points(polygon)}" '
            f'fill="{zone_colors.get(zone, "#e2e8f0")}" fill-opacity="0.65" '
            'stroke="#94a3b8" stroke-width="1"/>'
        )
        cx = sum(point[0] for point in polygon) / len(polygon)
        cy = sum(point[1] for point in polygon) / len(polygon)
        px, py = project(cx, cy)
        parts.append(
            f'<text x="{px:.2f}" y="{py:.2f}" font-size="11" fill="#475569" '
            f'text-anchor="middle">{zone}</text>'
        )
    for obstacle in config.deck_obstacles.values():
        parts.append(
            f'<polygon points="{polygon_points(obstacle)}" fill="#94a3b8" '
            'fill-opacity="0.8" stroke="#475569"/>'
        )
    if config.layout is not None:
        for corridor_id, corridor in config.layout.corridors.items():
            parts.append(
                f'<polyline points="{polygon_points(corridor.points_m)}" fill="none" '
                'stroke="#f97316" stroke-width="4" stroke-opacity="0.85"/>'
            )
            mx = sum(point[0] for point in corridor.points_m) / len(corridor.points_m)
            my = sum(point[1] for point in corridor.points_m) / len(corridor.points_m)
            px, py = project(mx, my)
            parts.append(
                f'<text x="{px:.2f}" y="{py - 6:.2f}" font-size="10" fill="#c2410c" '
                f'text-anchor="middle">{corridor_id}</text>'
            )
    for runway in config.runways.values():
        entry_x, entry_y = project(runway.entry_pose.x, runway.entry_pose.y)
        exit_x, exit_y = project(runway.pose.x, runway.pose.y)
        parts.append(
            f'<line x1="{entry_x:.2f}" y1="{entry_y:.2f}" x2="{exit_x:.2f}" '
            f'y2="{exit_y:.2f}" stroke="#0f766e" stroke-width="2" stroke-dasharray="5 3"/>'
        )
        parts.append(
            f'<circle cx="{entry_x:.2f}" cy="{entry_y:.2f}" r="3.5" fill="#0f766e"/>'
        )
        parts.append(
            f'<text x="{entry_x + 6:.2f}" y="{entry_y - 4:.2f}" font-size="10" '
            f'fill="#115e59">{runway.id}</text>'
        )
    for site in config.sites.values():
        if site.source != "sampled":
            continue
        px, py = project(site.pose.x, site.pose.y)
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.6" fill="#64748b"/>')
    for aircraft in config.aircraft:
        pose = aircraft.initial_pose
        if pose is None and aircraft.initial_site:
            pose = config.sites[aircraft.initial_site].pose
        if pose is None:
            continue
        px, py = project(pose.x, pose.y)
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="9" fill="#1d4ed8" '
            'fill-opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{px + 12:.2f}" y="{py + 4:.2f}" font-size="11" '
            f'fill="#1e3a8a">{aircraft.id}</text>'
        )
    entry = config.ideal_recovery_pose
    px, py = project(entry.x, entry.y)
    parts.append(
        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6" fill="none" '
        'stroke="#dc2626" stroke-width="2"/>'
    )

    legend_y = top + height * scale + margin + 6.0
    legend_items = (
        ("#dbeafe", "bow_recovery", "square"),
        ("#dcfce7", "starboard_transition", "square"),
        ("#fef3c7", "stern_transition", "square"),
        ("#f97316", "corridor", "line"),
        ("#64748b", "sampled site", "dot"),
        ("#1d4ed8", "initial aircraft", "circle"),
        ("#dc2626", "recovery entry", "ring"),
        ("#94a3b8", "island", "square"),
        ("#0f766e", "runway", "line"),
    )
    parts.append(
        f'<text x="{left:.2f}" y="{legend_y:.2f}" font-size="11" font-weight="bold" '
        'fill="#0f172a">图例 / legend</text>'
    )
    for index, (color, label, shape) in enumerate(legend_items):
        column = index % 5
        row = index // 5
        x = left + column * 190.0
        y = legend_y + 18.0 + row * 20.0
        if shape == "square":
            parts.append(
                f'<rect x="{x:.2f}" y="{y - 10:.2f}" width="12" height="12" '
                f'fill="{color}" stroke="#475569" stroke-width="0.8"/>'
            )
        elif shape == "line":
            parts.append(
                f'<line x1="{x:.2f}" y1="{y - 4:.2f}" x2="{x + 14:.2f}" '
                f'y2="{y - 4:.2f}" stroke="{color}" stroke-width="3"/>'
            )
        elif shape == "ring":
            parts.append(
                f'<circle cx="{x + 6:.2f}" cy="{y - 4:.2f}" r="5" fill="none" '
                f'stroke="{color}" stroke-width="2"/>'
            )
        elif shape == "dot":
            parts.append(f'<circle cx="{x + 6:.2f}" cy="{y - 4:.2f}" r="2" fill="{color}"/>')
        else:
            parts.append(f'<circle cx="{x + 6:.2f}" cy="{y - 4:.2f}" r="6" fill="{color}"/>')
        parts.append(
            f'<text x="{x + 20:.2f}" y="{y:.2f}" font-size="10" fill="#334155">{label}</text>'
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _reason_counts(values: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        reason = value["deadlock_reason"] or "complete"
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Integrated H-GAT-PPO evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser("evaluate", help="paired held-out evaluation")
    evaluate.add_argument("--template", default="configs/integrated_rl_training.yaml")
    evaluate.add_argument("--checkpoint", default="output/integrated/checkpoints/hgat_ppo.pt")
    evaluate.add_argument("--seeds", type=int, nargs="+", default=list(range(5000, 5008)))
    evaluate.add_argument("--sizes", type=int, nargs="+", default=[4, 5])
    evaluate.add_argument("--output", default="output/integrated/evaluation.json")

    cases = subparsers.add_parser("cases", help="write representative cases")
    cases.add_argument("--checkpoint", default="output/integrated/checkpoints/hgat_ppo.pt")
    cases.add_argument("--output-dir", default="output/integrated/cases")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        rows = evaluate_pairs(
            args.template,
            checkpoint=args.checkpoint,
            fleet_sizes=args.sizes,
            scenario_seeds=args.seeds,
        )
        report = {"rows": rows, "summary": compare_rows(rows)}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return 0
    if args.command == "cases":
        report = generate_cases(checkpoint=args.checkpoint, output_dir=args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
