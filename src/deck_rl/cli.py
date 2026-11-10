from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .baseline import HeuristicPolicy, RandomMaskedPolicy
from .config import ScenarioConfig, load_scenario
from .contracts import scenario_fingerprint
from .env import DeckOperationEnv
from .experiment import (
    register_materialized_manifests,
    serialize_experiment_execution,
    validate_case_collections,
    validate_materialized_manifests,
    validate_registry_case_requests,
    validate_registry_materialized_candidates,
)
from .evaluation import (
    DEFAULT_ALGORITHMS,
    evaluate_algorithms,
    write_evaluation_artifacts,
)
from .experiment_suites import (
    deck_scale_evaluation_cases,
    template_for_deck_scale_cases,
)
from .lns import RelationGuidedLNSSolver
from .observation import build_observation
from .policy import MaskedPPOPolicy, choose_device, load_policy, save_policy
from .ppo import EpisodeOutcome, EvaluationCase, PPOTrainer, balanced_evaluation_cases
from .rank_training import RelationRankTrainer
from .scenario_generator import generate_scenario, save_scenario_manifest, scenario_manifest
from .search import BaselinePreservingBeamSolver, PolicyActionScorer
from .solver import get_solver_registry


_DEFAULT_CONFIG_PATH = "configs/ford_one_stop.yaml"
_DECK_SCALE_CONFIG_PATH = "configs/carrier_deck_v1_physical_v2.yaml"
from .visualization import (
    export_benchmark_visualization_data,
    export_visualization_data,
)


def _behavior_clone_cache_tag(template: ScenarioConfig, *, fixed_scenario: bool) -> str:
    mode = "fixed" if fixed_scenario else "generated"
    return (
        f"{mode}:{scenario_fingerprint(template)}|samples={template.parking_samples_per_zone}|"
        f"parking_targets={template.max_parking_targets}|runway_features=11|"
        "action_features=34|action_relations=explicit_v1"
    )


def _run_episode(env: DeckOperationEnv, policy_name: str, checkpoint: str | None, device: str) -> dict:
    heuristic = HeuristicPolicy()
    random_policy = RandomMaskedPolicy(seed=0)
    learned = load_policy(checkpoint, device=device) if policy_name == "ppo" and checkpoint else None
    state = env.observe()
    while not state.done:
        actions = env.candidate_actions()
        if not actions:
            break
        if policy_name == "heuristic":
            index = heuristic.choose(state, actions)
        elif policy_name == "random":
            index = random_policy.choose(state, actions)
        elif learned is not None:
            observation = build_observation(state, actions)
            index, _, _ = learned.act(observation, deterministic=True)
        else:
            raise ValueError("--checkpoint is required when --policy ppo")
        state = env.step(actions[index]).state
    return env.summary()


def command_simulate(args: argparse.Namespace) -> int:
    template = load_scenario(args.config)
    config = template if args.fixed_scenario else generate_scenario(template, args.seed)
    env = DeckOperationEnv(config, seed=args.seed)
    summary = _run_episode(env, args.policy, args.checkpoint, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    scenario_output = Path(args.scenario_output) if args.scenario_output else output.with_suffix(".scenario.json")
    save_scenario_manifest(config, scenario_output)
    print(json.dumps({k: summary[k] for k in ("scenario", "status", "makespan_min", "deadlock_reason")}, ensure_ascii=False))
    print(f"schedule: {output.resolve()}")
    print(f"scenario: {scenario_output.resolve()}")
    return 0 if summary["status"] == "complete" else 2


def _solver_options(values: list[str], args: argparse.Namespace) -> dict[str, object]:
    options: dict[str, object] = {
        "seed": args.seed,
        "device": args.device,
    }
    if args.checkpoint:
        options["checkpoint"] = args.checkpoint
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"invalid --solver-option {value!r}; expected KEY=VALUE"
            )
        key, raw_value = value.split("=", 1)
        key = key.strip().replace("-", "_")
        if not key:
            raise ValueError("solver option key cannot be empty")
        try:
            options[key] = json.loads(raw_value)
        except json.JSONDecodeError:
            options[key] = raw_value
    return options


def command_solve(args: argparse.Namespace) -> int:
    """Run any registered solver through the shared CLI/result protocol."""

    template = load_scenario(args.config)
    config = (
        template
        if args.fixed_scenario
        else generate_scenario(
            template,
            args.seed,
            recovery_count=args.recovery_count,
        )
    )
    solver = get_solver_registry().create(
        args.algorithm,
        _solver_options(args.solver_option, args),
    )
    outcome = solver.solve(DeckOperationEnv(config, seed=args.seed))
    summary = outcome.summary()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    scenario_output = (
        Path(args.scenario_output)
        if args.scenario_output
        else output.with_suffix(".scenario.json")
    )
    save_scenario_manifest(config, scenario_output)
    print(json.dumps({
        "scenario": summary["scenario"],
        "status": summary["status"],
        "makespan_min": summary["makespan_min"],
        "algorithm": summary["solver"]["name"],
    }, ensure_ascii=False))
    print(f"schedule: {output.resolve()}")
    print(f"scenario: {scenario_output.resolve()}")
    return 0 if summary["status"] == "complete" else 2


def _benchmark_solver_options(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    selected = tuple(args.algorithms)
    options: dict[str, dict[str, object]] = {
        algorithm: {
            "device": args.device,
            "max_steps": args.max_episode_steps,
        }
        for algorithm in selected
    }
    for algorithm in ("ppo", "beam", "lns"):
        if algorithm in options and args.checkpoint:
            options[algorithm]["checkpoint"] = args.checkpoint
    if "beam" in options:
        options["beam"].update({
            "beam_width": args.beam_width,
            "branch_width": args.branch_width,
            "max_expansions": args.max_expansions,
            "completion_rollouts": args.completion_rollouts,
            "guidance_weight": args.guidance_weight,
        })
    if "lns" in options:
        options["lns"].update({
            "iterations": args.lns_iterations,
            "neighborhoods": args.neighborhoods,
            "alternatives": args.alternatives,
            "repair_expansions": args.repair_expansions,
            "repair_beam_width": args.repair_beam_width,
            "repair_branch_width": args.repair_branch_width,
            "repair_completion_rollouts": args.repair_completion_rollouts,
        })

    for value in args.solver_option:
        if "=" not in value or "." not in value.split("=", 1)[0]:
            raise ValueError(
                f"invalid --solver-option {value!r}; expected ALGORITHM.KEY=VALUE"
            )
        scoped_key, raw_value = value.split("=", 1)
        algorithm, key = scoped_key.split(".", 1)
        algorithm = algorithm.strip().lower()
        key = key.strip().replace("-", "_")
        if algorithm not in options:
            raise ValueError(
                f"solver option targets unselected algorithm {algorithm!r}"
            )
        if not key:
            raise ValueError("solver option key cannot be empty")
        try:
            parsed: object = json.loads(raw_value)
        except json.JSONDecodeError:
            parsed = raw_value
        options[algorithm][key] = parsed
    return options


def command_benchmark(args: argparse.Namespace) -> int:
    """Run a paired, multi-algorithm suite and materialize audit artifacts."""

    if "ppo" in args.algorithms and not args.checkpoint:
        raise ValueError("--checkpoint is required when benchmark includes ppo")
    if args.split in {"test", "lockbox"} and not args.experiment_registry:
        raise ValueError("--experiment-registry is required for test or lockbox benchmarks")
    scenario_family = args.scenario_family or (
        "deck_scale_10_to_30"
        if args.case_profile == "deck_scale_10_to_30"
        else "default"
    )
    config_path = args.config
    if args.case_profile == "deck_scale_10_to_30":
        if args.fixed_scenario:
            raise ValueError("deck_scale_10_to_30 requires generated, not fixed, scenarios")
        if config_path == _DEFAULT_CONFIG_PATH:
            config_path = _DECK_SCALE_CONFIG_PATH
        template = load_scenario(config_path)
        cases = deck_scale_evaluation_cases(
            args.seed_base,
            seed_offset=args.seed,
            repeats_per_scale=args.replicates_per_scale,
            split=args.split,
            scenario_family=scenario_family,
        )
        template = template_for_deck_scale_cases(template, cases)
    else:
        template = load_scenario(config_path)
        cases = balanced_evaluation_cases(
            args.seed_base,
            args.episodes,
            args.recovery_counts,
            seed_offset=args.seed,
            split=args.split,
            scenario_family=scenario_family,
        )
    report = evaluate_algorithms(
        template,
        cases,
        args.algorithms,
        algorithm_options=_benchmark_solver_options(args),
        fixed_scenario=args.fixed_scenario,
        baseline_algorithm=args.baseline,
        config_source=config_path,
        max_env_steps=args.max_env_steps,
        scenario_generation_retries=args.scenario_generation_retries,
        require_recovery_preflight=args.case_profile == "deck_scale_10_to_30",
        experiment_registry=args.experiment_registry,
        provenance={
            "suite": args.suite,
            "seed_offset": args.seed,
            "seed_base": args.seed_base,
            "resolved_config": config_path,
            "recovery_counts": list(args.recovery_counts),
            "case_profile": args.case_profile,
            "split": args.split,
            "scenario_family": scenario_family,
            "replicates_per_scale": args.replicates_per_scale,
            "requested_case_counts": [
                {
                    "recovery": case.recovery_count,
                    "initial": case.initial_count,
                    "launch": case.launch_count,
                }
                for case in cases
            ],
        },
        fail_fast=args.fail_fast,
    )
    paths = write_evaluation_artifacts(report, args.output_dir)
    print(json.dumps({
        "report": str(paths["markdown"]),
        "evaluation": str(paths["json"]),
        "ranking": list(report.ranking),
        "completed": {
            item["algorithm"]: f"{item['completed']}/{item['runs']}"
            for item in report.aggregates
        },
    }, ensure_ascii=False), flush=True)
    return 0


def _training_case_collections(
    args: argparse.Namespace,
    validation_cases: Sequence[EvaluationCase],
    test_cases: Sequence[EvaluationCase],
) -> dict[str, list[EvaluationCase]]:
    train_cases: list[EvaluationCase] = []
    for update in range(1, args.updates + 1):
        unlocked = PPOTrainer._curriculum_stage(
            update,
            args.updates,
            args.curriculum_counts,
        )
        for episode in range(args.episodes_per_update):
            recovery_count = unlocked[(update + episode - 1) % len(unlocked)]
            seed = (
                args.scenario_seed_offset
                + args.train_seed_base
                + (update - 1) * args.episodes_per_update
                + episode
            )
            train_cases.append(EvaluationCase(
                seed=seed,
                recovery_count=recovery_count,
                split="train",
                scenario_family="deck_operations",
                replicate_index=len(train_cases),
            ))
    if args.bc_episodes > 0 and args.bc_epochs > 0:
        for episode in range(args.bc_episodes):
            train_cases.append(EvaluationCase(
                seed=args.scenario_seed_offset + args.bc_seed_base + episode,
                recovery_count=args.curriculum_counts[episode % len(args.curriculum_counts)],
                split="train",
                scenario_family="deck_operations",
                replicate_index=len(train_cases),
            ))
    return {
        "train": train_cases,
        "validation": list(validation_cases),
        "test": list(test_cases),
    }


def _registry_case_row(case: EvaluationCase, config: ScenarioConfig) -> dict[str, object]:
    manifest = scenario_manifest(config)
    return {
        "case_uid": case.case_uid,
        "split": case.split,
        "scenario_family": case.scenario_family,
        "replicate_index": case.replicate_index,
        "requested_seed": case.seed,
        "seed": config.generation_seed if config.generation_seed is not None else case.seed,
        "recovery_count": case.recovery_count,
        "requested_initial_count": case.initial_count,
        "requested_launch_count": case.launch_count,
        "scenario": config.name,
        "scenario_fingerprint": manifest["scenario_fingerprint"],
    }


@serialize_experiment_execution
def command_train(args: argparse.Namespace) -> int:
    template = load_scenario(args.config)
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    policy = (
        load_policy(args.init_checkpoint, device=str(device), upgrade_relations=True)
        if args.init_checkpoint
        else MaskedPPOPolicy(hidden_dim=args.hidden_dim).to(device)
    )
    scenario_cache: dict[tuple[int, int | None, int | None, int | None], ScenarioConfig] = {}

    def make_env(
        seed: int,
        recovery_count: int | None = None,
        initial_count: int | None = None,
        launch_count: int | None = None,
    ) -> DeckOperationEnv:
        key = (
            seed,
            None if args.fixed_scenario else recovery_count,
            None if args.fixed_scenario else initial_count,
            None if args.fixed_scenario else launch_count,
        )
        config = scenario_cache.get(key)
        if config is None:
            config = (
                template
                if args.fixed_scenario
                else generate_scenario(
                    template,
                    seed,
                    recovery_count=recovery_count,
                    initial_count=initial_count,
                    launch_count=launch_count,
                )
            )
            scenario_cache[key] = config
        return DeckOperationEnv(config, seed=seed)

    validation_cases = balanced_evaluation_cases(
        args.validation_seed_base,
        args.validation_episodes,
        args.curriculum_counts,
        seed_offset=args.scenario_seed_offset,
        split="validation",
        scenario_family="deck_operations",
    )
    test_cases = balanced_evaluation_cases(
        args.test_seed_base,
        args.test_episodes,
        args.curriculum_counts,
        seed_offset=args.scenario_seed_offset,
        split="test",
        scenario_family="deck_operations",
    )
    case_collections = _training_case_collections(args, validation_cases, test_cases)
    validate_case_collections(
        case_collections,
        fixed_scenario=args.fixed_scenario and args.experiment_registry is not None,
    )
    if args.experiment_registry is not None:
        for split, cases in case_collections.items():
            validate_registry_case_requests(args.experiment_registry, cases, split)

    materialized = {}
    for split, cases in case_collections.items():
        materialized[split] = []
        for case in cases:
            environment = make_env(
                case.seed,
                case.recovery_count,
                case.initial_count,
                case.launch_count,
            )
            materialized[split].append(_registry_case_row(case, environment.config))
    if not (args.fixed_scenario and args.experiment_registry is None):
        validate_materialized_manifests(materialized)
    if args.experiment_registry is not None:
        validate_registry_materialized_candidates(
            args.experiment_registry,
            materialized,
        )

    baseline = HeuristicPolicy()
    trainer = PPOTrainer(
        policy,
        make_env,
        baseline_policy=baseline,
        learning_rate=args.learning_rate,
        gae_lambda=args.gae_lambda,
        reward_scale=args.reward_scale,
        value_clip_range=args.value_clip_range,
        imitation_coef=args.imitation_coef,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        max_episode_steps=args.max_episode_steps,
        max_stagnant_steps=args.max_stagnant_steps,
        seed=args.seed,
        scenario_seed_offset=args.scenario_seed_offset,
    )
    if args.bc_episodes > 0 and args.bc_epochs > 0:
        bc_loss = trainer.behavior_clone(
            baseline,
            episodes=args.bc_episodes,
            epochs=args.bc_epochs,
            seed_base=args.bc_seed_base,
            recovery_counts=args.curriculum_counts,
            cache_path=args.bc_cache,
            cache_tag=_behavior_clone_cache_tag(
                template,
                fixed_scenario=args.fixed_scenario,
            ),
            max_samples=args.bc_max_samples,
        )
        print(json.dumps({"behavior_cloning_loss": bc_loss}, ensure_ascii=False), flush=True)
    history_path = Path(args.history)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text("", encoding="utf-8")

    def record_update(stats) -> None:
        line = json.dumps(asdict(stats), ensure_ascii=False)
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    history = trainer.train(
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        validation_cases=validation_cases,
        checkpoint_path=args.checkpoint,
        last_checkpoint_path=args.last_checkpoint,
        train_seed_base=args.train_seed_base,
        curriculum_counts=args.curriculum_counts,
        validation_interval=args.validation_interval,
        on_update=record_update,
    )
    selected_checkpoint = args.checkpoint if trainer.best_checkpoint_saved else args.last_checkpoint
    selected_policy = load_policy(selected_checkpoint, device=str(device))
    test_trainer = PPOTrainer(
        selected_policy,
        make_env,
        baseline_policy=baseline,
        gae_lambda=args.gae_lambda,
        reward_scale=args.reward_scale,
        value_clip_range=args.value_clip_range,
        imitation_coef=args.imitation_coef,
        max_episode_steps=args.max_episode_steps,
        max_stagnant_steps=args.max_stagnant_steps,
        seed=args.seed,
        scenario_seed_offset=args.scenario_seed_offset,
    )
    test_stats = test_trainer.evaluate(test_cases, collect_catalog_stats=True)
    if args.experiment_registry is not None:
        register_materialized_manifests(args.experiment_registry, materialized)
    report = {
        "objective": "success_rate_not_below_rule_then_minimize_makespan",
        "randomized_variables": [
            "recovery_aircraft_count_and_types",
            "initial_aircraft_count_types_and_positions",
            "launch_aircraft_set",
        ],
        "selected_checkpoint": selected_checkpoint,
        "success_preserving_checkpoint_found": trainer.best_checkpoint_saved,
        "protocol": {
            "seed_offset": args.scenario_seed_offset,
            "training_seed": args.seed,
            "experiment_registry": args.experiment_registry,
            "train_seed_base": args.train_seed_base,
            "validation_seed_base": args.validation_seed_base,
            "validation_episodes": args.validation_episodes,
            "validation_interval": args.validation_interval,
            "test_seed_base": args.test_seed_base,
            "test_episodes": args.test_episodes,
            "curriculum_counts": list(args.curriculum_counts),
            "behavior_clone_cache": args.bc_cache,
            "parking_samples_per_zone": template.parking_samples_per_zone,
            "parking_sampling_seed": template.parking_sampling_seed,
            "max_parking_targets": template.max_parking_targets,
            "max_episode_steps": args.max_episode_steps,
            "max_stagnant_steps": args.max_stagnant_steps,
        },
        "last_validation": asdict(history[-1].validation) if history else None,
        "test": asdict(test_stats),
        "verdict": {
            "success_not_below_rule": test_stats.success_constraint_satisfied,
            "mean_makespan_better": (
                test_stats.mean_regret_min is not None and test_stats.mean_regret_min < 0.0
            ),
            "statistically_superior_95pct": test_stats.statistically_superior,
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "history": str(history_path.resolve()),
        "selected_checkpoint": selected_checkpoint,
        "report": str(report_path.resolve()),
        "test": asdict(test_stats),
        "verdict": report["verdict"],
    }, ensure_ascii=False), flush=True)
    return 0


def command_search(args: argparse.Namespace) -> int:
    """Run safe incumbent-preserving beam search on one seeded scenario."""

    template = load_scenario(args.config)
    config = (
        template
        if args.fixed_scenario
        else generate_scenario(template, args.seed, recovery_count=args.recovery_count)
    )
    environment = DeckOperationEnv(config, seed=args.seed)
    guidance = (
        PolicyActionScorer(load_policy(args.checkpoint, device=args.device))
        if args.checkpoint
        else None
    )
    solver = BaselinePreservingBeamSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        beam_width=args.beam_width,
        branch_width=args.branch_width,
        max_steps=args.max_episode_steps,
        max_expanded_transitions=args.max_expansions,
        completion_rollouts=args.completion_rollouts,
        guidance_weight_min=args.guidance_weight,
    )
    result = solver.solve(environment)
    summary = result.summary()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    scenario_output = Path(args.scenario_output) if args.scenario_output else output.with_suffix(".scenario.json")
    save_scenario_manifest(config, scenario_output)
    print(json.dumps({
        "scenario": summary["scenario"],
        "status": summary["status"],
        "makespan_min": summary["makespan_min"],
        "selected_source": result.selected_source,
        "incumbent_makespan_min": result.incumbent.makespan_min,
        "search_makespan_min": result.best_search.makespan_min if result.best_search else None,
        "guarantee_satisfied": result.guarantee_satisfied,
    }, ensure_ascii=False))
    print(f"schedule: {output.resolve()}")
    print(f"scenario: {scenario_output.resolve()}")
    return 0 if summary["status"] == "complete" else 2


def command_evaluate_search(args: argparse.Namespace) -> int:
    """Evaluate safe search and its incumbent on identical held-out scenarios."""

    template = load_scenario(args.config)
    guidance = (
        PolicyActionScorer(load_policy(args.checkpoint, device=args.device))
        if args.checkpoint
        else None
    )
    solver = BaselinePreservingBeamSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        beam_width=args.beam_width,
        branch_width=args.branch_width,
        max_steps=args.max_episode_steps,
        max_expanded_transitions=args.max_expansions,
        completion_rollouts=args.completion_rollouts,
        guidance_weight_min=args.guidance_weight,
    )
    cases = balanced_evaluation_cases(
        args.seed_base,
        args.episodes,
        args.recovery_counts,
        seed_offset=args.seed,
    )
    selected_outcomes: list[EpisodeOutcome] = []
    incumbent_outcomes: list[EpisodeOutcome] = []
    rows: list[dict] = []
    guarantees: list[bool] = []
    for case in cases:
        config = (
            template
            if args.fixed_scenario
            else generate_scenario(template, case.seed, recovery_count=case.recovery_count)
        )
        result = solver.solve(DeckOperationEnv(config, seed=case.seed))
        selected_outcomes.append(
            EpisodeOutcome(
                success=result.selected.success,
                makespan_min=result.selected.makespan_min,
                total_return=-(result.selected.makespan_min or config.max_time_min),
            )
        )
        incumbent_outcomes.append(
            EpisodeOutcome(
                success=result.incumbent.success,
                makespan_min=result.incumbent.makespan_min,
                total_return=-(result.incumbent.makespan_min or config.max_time_min),
            )
        )
        guarantees.append(result.guarantee_satisfied)
        rows.append({
            "seed": case.seed,
            "recovery_count": case.recovery_count,
            "selected_source": result.selected_source,
            "selected_success": result.selected.success,
            "selected_makespan_min": result.selected.makespan_min,
            "incumbent_success": result.incumbent.success,
            "incumbent_makespan_min": result.incumbent.makespan_min,
            "search_success": result.best_search.success if result.best_search else False,
            "search_makespan_min": result.best_search.makespan_min if result.best_search else None,
            "guarantee_satisfied": result.guarantee_satisfied,
            "expanded_transitions": result.expanded_transitions,
            "budget_exhausted": result.budget_exhausted,
            "completion_transitions": result.completion_transitions,
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    stats = PPOTrainer._evaluation_stats(selected_outcomes, incumbent_outcomes)
    report = {
        "objective": "success_not_below_rule_then_minimize_makespan",
        "method": "incumbent_preserving_relation_guided_beam_search",
        "checkpoint": args.checkpoint,
        "protocol": {
            "seed_offset": args.seed,
            "seed_base": args.seed_base,
            "episodes": args.episodes,
            "recovery_counts": list(args.recovery_counts),
            "beam_width": args.beam_width,
            "branch_width": args.branch_width,
            "max_expansions": args.max_expansions,
            "completion_rollouts": args.completion_rollouts,
            "max_episode_steps": args.max_episode_steps,
        },
        "stats": asdict(stats),
        "all_incumbent_guarantees_satisfied": all(guarantees),
        "verdict": {
            "success_not_below_rule": stats.success_constraint_satisfied,
            "mean_makespan_better": stats.mean_regret_min is not None and stats.mean_regret_min < 0.0,
            "statistically_superior_95pct": stats.statistically_superior,
        },
        "cases": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output.resolve()), **report["verdict"]}, ensure_ascii=False))
    return 0 if all(guarantees) else 2


def _build_lns_solver(args: argparse.Namespace) -> RelationGuidedLNSSolver:
    guidance = (
        PolicyActionScorer(load_policy(args.checkpoint, device=args.device))
        if args.checkpoint
        else None
    )
    return RelationGuidedLNSSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        iterations=args.lns_iterations,
        neighborhoods_per_iteration=args.neighborhoods,
        alternatives_per_neighborhood=args.alternatives,
        max_steps=args.max_episode_steps,
        repair_expansions=args.repair_expansions,
        repair_beam_width=args.repair_beam_width,
        repair_branch_width=args.repair_branch_width,
        repair_completion_rollouts=args.repair_completion_rollouts,
    )


def command_lns(args: argparse.Namespace) -> int:
    """Run one incumbent-preserving relation-guided LNS scenario."""

    template = load_scenario(args.config)
    config = (
        template
        if args.fixed_scenario
        else generate_scenario(template, args.seed, recovery_count=args.recovery_count)
    )
    result = _build_lns_solver(args).solve(DeckOperationEnv(config, seed=args.seed))
    summary = result.summary()
    summary["solver"]["guidance_checkpoint"] = args.checkpoint
    summary["solver"]["search_parameters"] = {
        "lns_iterations": args.lns_iterations,
        "neighborhoods_per_iteration": args.neighborhoods,
        "alternatives_per_neighborhood": args.alternatives,
        "repair_expansions": args.repair_expansions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    scenario_output = Path(args.scenario_output) if args.scenario_output else output.with_suffix(".scenario.json")
    save_scenario_manifest(config, scenario_output)
    print(json.dumps({
        "scenario": summary["scenario"],
        "status": summary["status"],
        "makespan_min": summary["makespan_min"],
        "selected_source": result.selected_source,
        "rule_success": result.rule_incumbent.success,
        "rule_makespan_min": result.rule_incumbent.makespan_min,
        "repairs_attempted": result.repairs_attempted,
        "successful_repairs": result.successful_repairs,
        "guarantee_satisfied": result.guarantee_satisfied,
    }, ensure_ascii=False))
    print(f"schedule: {output.resolve()}")
    print(f"scenario: {scenario_output.resolve()}")
    return 0 if summary["status"] == "complete" else 2


def command_evaluate_lns(args: argparse.Namespace) -> int:
    """Evaluate RL-LNS and the rule incumbent on identical held-out seeds."""

    template = load_scenario(args.config)
    solver = _build_lns_solver(args)
    cases = balanced_evaluation_cases(
        args.seed_base,
        args.episodes,
        args.recovery_counts,
        seed_offset=args.seed,
    )
    selected_outcomes: list[EpisodeOutcome] = []
    incumbent_outcomes: list[EpisodeOutcome] = []
    rows: list[dict] = []
    guarantees: list[bool] = []
    for case in cases:
        config = (
            template
            if args.fixed_scenario
            else generate_scenario(template, case.seed, recovery_count=case.recovery_count)
        )
        result = solver.solve(DeckOperationEnv(config, seed=case.seed))
        selected_outcomes.append(EpisodeOutcome(
            success=result.selected.success,
            makespan_min=result.selected.makespan_min,
            total_return=-(result.selected.makespan_min or config.max_time_min),
        ))
        incumbent_outcomes.append(EpisodeOutcome(
            success=result.rule_incumbent.success,
            makespan_min=result.rule_incumbent.makespan_min,
            total_return=-(result.rule_incumbent.makespan_min or config.max_time_min),
        ))
        guarantees.append(result.guarantee_satisfied)
        rows.append({
            "seed": case.seed,
            "recovery_count": case.recovery_count,
            "selected_source": result.selected_source,
            "selected_success": result.selected.success,
            "selected_makespan_min": result.selected.makespan_min,
            "rule_success": result.rule_incumbent.success,
            "rule_makespan_min": result.rule_incumbent.makespan_min,
            "guarantee_satisfied": result.guarantee_satisfied,
            "neighborhoods_generated": result.neighborhoods_generated,
            "repairs_attempted": result.repairs_attempted,
            "successful_repairs": result.successful_repairs,
            "accepted_iterations": sum(item.accepted for item in result.iterations),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    stats = PPOTrainer._evaluation_stats(selected_outcomes, incumbent_outcomes)
    report = {
        "objective": "success_not_below_rule_then_minimize_makespan",
        "method": "incumbent_preserving_relation_guided_lns",
        "checkpoint": args.checkpoint,
        "protocol": {
            "seed_offset": args.seed,
            "seed_base": args.seed_base,
            "episodes": args.episodes,
            "recovery_counts": list(args.recovery_counts),
            "lns_iterations": args.lns_iterations,
            "neighborhoods": args.neighborhoods,
            "alternatives": args.alternatives,
            "repair_expansions": args.repair_expansions,
            "repair_beam_width": args.repair_beam_width,
            "repair_branch_width": args.repair_branch_width,
            "repair_completion_rollouts": args.repair_completion_rollouts,
            "max_episode_steps": args.max_episode_steps,
        },
        "stats": asdict(stats),
        "all_incumbent_guarantees_satisfied": all(guarantees),
        "verdict": {
            "success_not_below_rule": stats.success_constraint_satisfied,
            "mean_makespan_better": stats.mean_regret_min is not None and stats.mean_regret_min < 0.0,
            "statistically_superior_95pct": stats.statistically_superior,
        },
        "cases": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output.resolve()), **report["verdict"]}, ensure_ascii=False))
    return 0 if all(guarantees) else 2


def command_train_lns_ranker(args: argparse.Namespace) -> int:
    """Mine accepted LNS repairs and teach the relation policy to rank them."""

    template = load_scenario(args.config)
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    teacher = (
        load_policy(args.teacher_checkpoint, device=str(device))
        if args.teacher_checkpoint
        else None
    )
    guidance = PolicyActionScorer(teacher) if teacher is not None else None
    init_checkpoint = args.init_checkpoint or args.teacher_checkpoint
    policy = (
        load_policy(init_checkpoint, device=str(device), upgrade_relations=True)
        if init_checkpoint
        else MaskedPPOPolicy(hidden_dim=args.hidden_dim).to(device)
    )
    solver = RelationGuidedLNSSolver(
        baseline=HeuristicPolicy(),
        guidance=guidance,
        iterations=args.lns_iterations,
        neighborhoods_per_iteration=args.neighborhoods,
        alternatives_per_neighborhood=args.alternatives,
        max_steps=args.max_episode_steps,
        repair_expansions=args.repair_expansions,
        repair_beam_width=args.repair_beam_width,
        repair_branch_width=args.repair_branch_width,
        repair_completion_rollouts=args.repair_completion_rollouts,
    )
    cases = balanced_evaluation_cases(
        args.seed_base,
        args.episodes,
        args.recovery_counts,
        seed_offset=args.seed,
    )
    preferences = []
    rows: list[dict] = []
    for case in cases:
        config = (
            template
            if args.fixed_scenario
            else generate_scenario(template, case.seed, recovery_count=case.recovery_count)
        )
        result = solver.solve(DeckOperationEnv(config, seed=case.seed))
        preferences.extend(result.preferences)
        rows.append({
            "seed": case.seed,
            "recovery_count": case.recovery_count,
            "rule_success": result.rule_incumbent.success,
            "rule_makespan_min": result.rule_incumbent.makespan_min,
            "lns_success": result.selected.success,
            "lns_makespan_min": result.selected.makespan_min,
            "accepted_preferences": len(result.preferences),
            "guarantee_satisfied": result.guarantee_satisfied,
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "method": "relation_rank_learning_from_incumbent_preserving_lns",
        "teacher_checkpoint": args.teacher_checkpoint,
        "init_checkpoint": init_checkpoint,
        "output_checkpoint": args.checkpoint,
        "protocol": {
            "seed_offset": args.seed,
            "seed_base": args.seed_base,
            "episodes": args.episodes,
            "recovery_counts": list(args.recovery_counts),
            "lns_iterations": args.lns_iterations,
            "neighborhoods": args.neighborhoods,
            "alternatives": args.alternatives,
            "repair_expansions": args.repair_expansions,
            "epochs": args.epochs,
        },
        "preference_count": len(preferences),
        "preference_cache": args.preference_cache,
        "all_incumbent_guarantees_satisfied": all(
            row["guarantee_satisfied"] for row in rows
        ),
        "cases": rows,
    }
    preference_cache = Path(args.preference_cache)
    preference_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "preferences": tuple(preferences),
        "cases": rows,
        "teacher_checkpoint": args.teacher_checkpoint,
    }, preference_cache)
    if not preferences:
        report["status"] = "no_accepted_improvements"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"report": str(report_path.resolve()), "preference_count": 0}, ensure_ascii=False))
        return 2

    trainer = RelationRankTrainer(
        policy,
        learning_rate=args.learning_rate,
        margin=args.margin,
        preferred_bc_coef=args.preferred_bc_coef,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
    )
    stats = trainer.fit(preferences, epochs=args.epochs)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_policy(policy, str(checkpoint_path), metadata={
        "training_method": report["method"],
        "preference_count": len(preferences),
        "rank_training_stats": asdict(stats),
    })
    report["status"] = "trained"
    report["rank_training"] = asdict(stats)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(checkpoint_path.resolve()),
        "report": str(report_path.resolve()),
        **asdict(stats),
    }, ensure_ascii=False))
    return 0


def command_export_visualization(args: argparse.Namespace) -> int:
    output = export_visualization_data(args.config, args.schedule, args.output)
    print(f"visualization data: {output.resolve()}")
    return 0


def command_export_benchmark_visualization(args: argparse.Namespace) -> int:
    output = export_benchmark_visualization_data(
        args.config,
        args.evaluation,
        args.output,
    )
    print(f"benchmark visualization data: {output.resolve()}")
    return 0


def command_generate_scenario(args: argparse.Namespace) -> int:
    template = load_scenario(args.config)
    config = template if args.fixed_scenario else generate_scenario(template, args.seed)
    output = save_scenario_manifest(config, args.output)
    print(f"scenario: {output.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Integrated carrier deck one-stop support RL prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulate = subparsers.add_parser("simulate", help="run one complete episode")
    simulate.add_argument("--config", default="configs/ford_one_stop.yaml")
    simulate.add_argument("--policy", choices=("heuristic", "random", "ppo"), default="heuristic")
    simulate.add_argument("--checkpoint")
    simulate.add_argument("--device", default="auto")
    simulate.add_argument("--seed", type=int, default=0)
    simulate.add_argument("--fixed-scenario", action="store_true", help="use the static aircraft list")
    simulate.add_argument("--scenario-output", help="generated scenario manifest JSON")
    simulate.add_argument("--output", default="output/schedules/ford_one_stop_schedule.json")
    simulate.set_defaults(func=command_simulate)

    registry = get_solver_registry()
    solve = subparsers.add_parser(
        "solve",
        help="run a built-in or plugin solver through the shared result protocol",
    )
    solve.add_argument("--algorithm", choices=registry.names(), required=True)
    solve.add_argument("--config", default="configs/ford_one_stop.yaml")
    solve.add_argument("--checkpoint")
    solve.add_argument("--device", default="auto")
    solve.add_argument("--seed", type=int, default=0)
    solve.add_argument("--recovery-count", type=int)
    solve.add_argument("--fixed-scenario", action="store_true")
    solve.add_argument(
        "--solver-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="algorithm-specific option; may be repeated",
    )
    solve.add_argument("--scenario-output")
    solve.add_argument("--output", default="output/schedules/solver_schedule.json")
    solve.set_defaults(func=command_solve)

    benchmark = subparsers.add_parser(
        "benchmark",
        help="paired multi-algorithm evaluation with JSON, CSV, and Markdown artifacts",
    )
    benchmark.add_argument(
        "--algorithms",
        nargs="+",
        choices=registry.names(),
        default=list(DEFAULT_ALGORITHMS),
    )
    benchmark.add_argument("--baseline", choices=registry.names(), default="heuristic")
    benchmark.add_argument("--config", default=_DEFAULT_CONFIG_PATH)
    benchmark.add_argument(
        "--checkpoint",
        default="output/checkpoints/grid_v3_constrained_best.pt",
        help="shared PPO/ranker checkpoint; override per algorithm with --solver-option",
    )
    benchmark.add_argument("--device", default="auto")
    benchmark.add_argument("--seed", type=int, default=0, help="suite seed offset")
    benchmark.add_argument("--seed-base", type=int, default=860000)
    benchmark.add_argument("--episodes", type=int, default=12)
    benchmark.add_argument("--recovery-counts", type=int, nargs="+", default=[3, 4, 5])
    benchmark.add_argument(
        "--case-profile",
        choices=("balanced", "deck_scale_10_to_30"),
        default="balanced",
        help=(
            "scenario suite: balanced uses --episodes/--recovery-counts; "
            "deck_scale_10_to_30 runs the five exact 10/15/20/25/30 recovery cases "
            "and defaults to the aligned carrier-deck-v1 physical profile"
        ),
    )
    benchmark.add_argument(
        "--replicates-per-scale",
        type=int,
        default=1,
        help="independent generated replicates for each named deck-scale case",
    )
    benchmark.add_argument(
        "--split",
        choices=("unspecified", "train", "validation", "test", "lockbox"),
        default="unspecified",
    )
    benchmark.add_argument("--scenario-family")
    benchmark.add_argument(
        "--experiment-registry",
        help="persistent JSON registry required for formal test/lockbox isolation",
    )
    benchmark.add_argument("--fixed-scenario", action="store_true")
    benchmark.add_argument(
        "--scenario-generation-retries",
        type=int,
        default=20,
        help="deterministic replacement-seed attempts for infeasible generated cases",
    )
    benchmark.add_argument(
        "--max-env-steps",
        type=int,
        default=1000,
        help="shared cap on explicit environment transitions, including solver forks",
    )
    benchmark.add_argument("--max-episode-steps", type=int, default=200)
    benchmark.add_argument("--beam-width", type=int, default=4)
    benchmark.add_argument("--branch-width", type=int, default=2)
    benchmark.add_argument("--max-expansions", type=int, default=64)
    benchmark.add_argument("--completion-rollouts", type=int, default=1)
    benchmark.add_argument("--guidance-weight", type=float, default=0.1)
    benchmark.add_argument("--lns-iterations", type=int, default=2)
    benchmark.add_argument("--neighborhoods", type=int, default=4)
    benchmark.add_argument("--alternatives", type=int, default=1)
    benchmark.add_argument("--repair-expansions", type=int, default=0)
    benchmark.add_argument("--repair-beam-width", type=int, default=2)
    benchmark.add_argument("--repair-branch-width", type=int, default=2)
    benchmark.add_argument("--repair-completion-rollouts", type=int, default=1)
    benchmark.add_argument(
        "--solver-option",
        action="append",
        default=[],
        metavar="ALGORITHM.KEY=VALUE",
        help="algorithm-scoped JSON option; may be repeated",
    )
    benchmark.add_argument("--suite", default="algorithm_baseline_v1")
    benchmark.add_argument("--fail-fast", action="store_true")
    benchmark.add_argument(
        "--output-dir",
        default="output/benchmarks/unified_baseline",
    )
    benchmark.set_defaults(func=command_benchmark)

    train = subparsers.add_parser("train", help="train the dynamic-action Masked PPO policy")
    train.add_argument("--config", default="configs/ford_one_stop.yaml")
    train.add_argument("--updates", type=int, default=20)
    train.add_argument("--episodes-per-update", type=int, default=8)
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--minibatch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--gae-lambda", type=float, default=0.95)
    train.add_argument("--reward-scale", type=float, default=0.05)
    train.add_argument("--value-clip-range", type=float, default=0.2)
    train.add_argument("--imitation-coef", type=float, default=0.05)
    train.add_argument("--hidden-dim", type=int, default=96)
    train.add_argument("--max-episode-steps", type=int, default=200)
    train.add_argument("--max-stagnant-steps", type=int, default=200)
    train.add_argument("--init-checkpoint", help="warm-start PPO from an existing policy checkpoint")
    train.add_argument("--bc-episodes", type=int, default=6)
    train.add_argument("--bc-epochs", type=int, default=2)
    train.add_argument("--bc-max-samples", type=int, default=256)
    train.add_argument("--device", default="auto")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument(
        "--scenario-seed-offset",
        type=int,
        default=0,
        help="scenario seed offset kept fixed while the training seed varies",
    )
    train.add_argument(
        "--experiment-registry",
        help="optional persistent JSON registry for formal cross-run scenario isolation",
    )
    train.add_argument("--fixed-scenario", action="store_true", help="disable per-episode generation")
    train.add_argument("--checkpoint", default="output/checkpoints/relation_ppo_grid_v4_best.pt")
    train.add_argument("--last-checkpoint", default="output/checkpoints/relation_ppo_grid_v4_last.pt")
    train.add_argument("--history", default="output/training/relation_ppo_grid_v4_history.jsonl")
    train.add_argument("--report", default="output/training/relation_ppo_grid_v4_report.json")
    train.add_argument("--train-seed-base", type=int, default=100000)
    train.add_argument("--validation-seed-base", type=int, default=700000)
    train.add_argument("--validation-episodes", type=int, default=12)
    train.add_argument("--validation-interval", type=int, default=2)
    train.add_argument("--test-seed-base", type=int, default=800000)
    train.add_argument("--test-episodes", type=int, default=30)
    train.add_argument("--bc-seed-base", type=int, default=900000)
    train.add_argument("--bc-cache", default="output/training/bc_demonstrations_relation_v4.pt")
    train.add_argument("--curriculum-counts", type=int, nargs="+", default=[3, 4, 5])
    train.set_defaults(func=command_train)

    search = subparsers.add_parser(
        "search",
        help="run rule-incumbent-preserving beam search",
    )
    search.add_argument("--config", default="configs/ford_one_stop.yaml")
    search.add_argument("--checkpoint", help="optional policy used only to rank search branches")
    search.add_argument("--device", default="auto")
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--recovery-count", type=int, choices=(3, 4, 5))
    search.add_argument("--fixed-scenario", action="store_true", help="use the static aircraft list")
    search.add_argument("--beam-width", type=int, default=8)
    search.add_argument("--branch-width", type=int, default=3)
    search.add_argument("--max-episode-steps", type=int, default=200)
    search.add_argument(
        "--max-expansions",
        type=int,
        default=128,
        help="hard anytime budget on explored state transitions",
    )
    search.add_argument("--guidance-weight", type=float, default=0.1)
    search.add_argument("--completion-rollouts", type=int, default=1)
    search.add_argument("--scenario-output", help="generated scenario manifest JSON")
    search.add_argument("--output", default="output/schedules/safe_beam_schedule.json")
    search.set_defaults(func=command_search)

    evaluate_search = subparsers.add_parser(
        "evaluate-search",
        help="paired held-out evaluation of safe beam search versus its rule incumbent",
    )
    evaluate_search.add_argument("--config", default="configs/ford_one_stop.yaml")
    evaluate_search.add_argument("--checkpoint", help="optional relation policy used as branch ranker")
    evaluate_search.add_argument("--device", default="auto")
    evaluate_search.add_argument("--seed", type=int, default=0)
    evaluate_search.add_argument("--seed-base", type=int, default=810000)
    evaluate_search.add_argument("--episodes", type=int, default=12)
    evaluate_search.add_argument("--recovery-counts", type=int, nargs="+", default=[3, 4, 5])
    evaluate_search.add_argument("--fixed-scenario", action="store_true")
    evaluate_search.add_argument("--beam-width", type=int, default=4)
    evaluate_search.add_argument("--branch-width", type=int, default=2)
    evaluate_search.add_argument("--max-episode-steps", type=int, default=200)
    evaluate_search.add_argument("--max-expansions", type=int, default=64)
    evaluate_search.add_argument("--completion-rollouts", type=int, default=1)
    evaluate_search.add_argument("--guidance-weight", type=float, default=0.1)
    evaluate_search.add_argument("--output", default="output/training/safe_beam_evaluation.json")
    evaluate_search.set_defaults(func=command_evaluate_search)

    lns = subparsers.add_parser(
        "lns",
        help="run incumbent-preserving relation-guided large-neighborhood search",
    )
    lns.add_argument("--config", default="configs/ford_one_stop.yaml")
    lns.add_argument("--checkpoint", help="optional policy used to rank destroy neighborhoods")
    lns.add_argument("--device", default="auto")
    lns.add_argument("--seed", type=int, default=0)
    lns.add_argument("--recovery-count", type=int, choices=(3, 4, 5))
    lns.add_argument("--fixed-scenario", action="store_true")
    lns.add_argument("--lns-iterations", type=int, default=2)
    lns.add_argument("--neighborhoods", type=int, default=4)
    lns.add_argument("--alternatives", type=int, default=1)
    lns.add_argument("--max-episode-steps", type=int, default=200)
    lns.add_argument("--repair-expansions", type=int, default=0)
    lns.add_argument("--repair-beam-width", type=int, default=2)
    lns.add_argument("--repair-branch-width", type=int, default=2)
    lns.add_argument("--repair-completion-rollouts", type=int, default=1)
    lns.add_argument("--scenario-output")
    lns.add_argument("--output", default="output/schedules/relation_lns_schedule.json")
    lns.set_defaults(func=command_lns)

    evaluate_lns = subparsers.add_parser(
        "evaluate-lns",
        help="paired held-out evaluation of relation-guided LNS versus rules",
    )
    evaluate_lns.add_argument("--config", default="configs/ford_one_stop.yaml")
    evaluate_lns.add_argument("--checkpoint", help="optional policy used to rank destroy neighborhoods")
    evaluate_lns.add_argument("--device", default="auto")
    evaluate_lns.add_argument("--seed", type=int, default=0)
    evaluate_lns.add_argument("--seed-base", type=int, default=830000)
    evaluate_lns.add_argument("--episodes", type=int, default=12)
    evaluate_lns.add_argument("--recovery-counts", type=int, nargs="+", default=[3, 4, 5])
    evaluate_lns.add_argument("--fixed-scenario", action="store_true")
    evaluate_lns.add_argument("--lns-iterations", type=int, default=2)
    evaluate_lns.add_argument("--neighborhoods", type=int, default=4)
    evaluate_lns.add_argument("--alternatives", type=int, default=1)
    evaluate_lns.add_argument("--max-episode-steps", type=int, default=200)
    evaluate_lns.add_argument("--repair-expansions", type=int, default=0)
    evaluate_lns.add_argument("--repair-beam-width", type=int, default=2)
    evaluate_lns.add_argument("--repair-branch-width", type=int, default=2)
    evaluate_lns.add_argument("--repair-completion-rollouts", type=int, default=1)
    evaluate_lns.add_argument("--output", default="output/training/relation_lns_evaluation.json")
    evaluate_lns.set_defaults(func=command_evaluate_lns)

    train_lns_ranker = subparsers.add_parser(
        "train-lns-ranker",
        help="mine accepted LNS repairs and train the relation action ranker",
    )
    train_lns_ranker.add_argument("--config", default="configs/ford_one_stop.yaml")
    train_lns_ranker.add_argument("--teacher-checkpoint", help="optional policy used to rank LNS neighborhoods")
    train_lns_ranker.add_argument("--init-checkpoint", help="optional policy to update; defaults to teacher checkpoint")
    train_lns_ranker.add_argument("--device", default="auto")
    train_lns_ranker.add_argument("--seed", type=int, default=0)
    train_lns_ranker.add_argument("--seed-base", type=int, default=840000)
    train_lns_ranker.add_argument("--episodes", type=int, default=6)
    train_lns_ranker.add_argument("--recovery-counts", type=int, nargs="+", default=[3, 4, 5])
    train_lns_ranker.add_argument("--fixed-scenario", action="store_true")
    train_lns_ranker.add_argument("--lns-iterations", type=int, default=2)
    train_lns_ranker.add_argument("--neighborhoods", type=int, default=4)
    train_lns_ranker.add_argument("--alternatives", type=int, default=1)
    train_lns_ranker.add_argument("--max-episode-steps", type=int, default=200)
    train_lns_ranker.add_argument("--repair-expansions", type=int, default=0)
    train_lns_ranker.add_argument("--repair-beam-width", type=int, default=2)
    train_lns_ranker.add_argument("--repair-branch-width", type=int, default=2)
    train_lns_ranker.add_argument("--repair-completion-rollouts", type=int, default=1)
    train_lns_ranker.add_argument("--hidden-dim", type=int, default=96)
    train_lns_ranker.add_argument("--epochs", type=int, default=8)
    train_lns_ranker.add_argument("--learning-rate", type=float, default=1e-4)
    train_lns_ranker.add_argument("--margin", type=float, default=0.5)
    train_lns_ranker.add_argument("--preferred-bc-coef", type=float, default=0.1)
    train_lns_ranker.add_argument("--max-grad-norm", type=float, default=0.5)
    train_lns_ranker.add_argument("--checkpoint", default="output/checkpoints/relation_lns_rank_v1.pt")
    train_lns_ranker.add_argument("--report", default="output/training/relation_lns_rank_v1_report.json")
    train_lns_ranker.add_argument("--preference-cache", default="output/training/relation_lns_preferences_v1.pt")
    train_lns_ranker.set_defaults(func=command_train_lns_ranker)

    export_vis = subparsers.add_parser("export-vis", help="export a schedule and scenario as browser visualization data")
    export_vis.add_argument("--config", default="configs/ford_one_stop.yaml")
    export_vis.add_argument("--schedule", default="output/schedules/heuristic.json")
    export_vis.add_argument("--output", default="visualization/data.js")
    export_vis.set_defaults(func=command_export_visualization)

    export_benchmark_vis = subparsers.add_parser(
        "export-benchmark-vis",
        help="export a paired algorithm evaluation as interactive browser data",
    )
    export_benchmark_vis.add_argument(
        "--config",
        default="configs/ford_one_stop.yaml",
    )
    export_benchmark_vis.add_argument(
        "--evaluation",
        default="output/benchmarks/algorithm_baseline_v1/evaluation.json",
    )
    export_benchmark_vis.add_argument("--output", default="visualization/data.js")
    export_benchmark_vis.set_defaults(func=command_export_benchmark_visualization)

    generate = subparsers.add_parser("generate", help="materialize one seeded scenario manifest")
    generate.add_argument("--config", default="configs/ford_one_stop.yaml")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--fixed-scenario", action="store_true")
    generate.add_argument("--output", default="output/scenarios/generated_scenario.json")
    generate.set_defaults(func=command_generate_scenario)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
