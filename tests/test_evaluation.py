from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path

import pytest

from deck_rl.cli import _benchmark_solver_options, build_parser, command_benchmark
from deck_rl.config import load_scenario
from deck_rl.env import DeckOperationEnv
from deck_rl.evaluation import (
    BudgetedEnvironment,
    EvaluationRun,
    TransitionBudget,
    _aggregate_algorithm,
    evaluate_algorithms,
    load_evaluation_report,
    preflight_recovery_feasibility,
    write_evaluation_artifacts,
)
from deck_rl.ppo import EvaluationCase
from deck_rl.solver import SolverOutcome, SolverRegistry, get_solver_registry


class _FakeSolver:
    def __init__(self, algorithm: str, outcomes: dict[int, float | None]) -> None:
        self.algorithm = algorithm
        self.outcomes = outcomes

    def solve(self, environment) -> SolverOutcome:
        seed = int(environment.config.generation_seed)
        makespan = self.outcomes[seed]
        summary = environment.summary()
        summary["status"] = "complete" if makespan is not None else "deadlock"
        summary["makespan_min"] = makespan
        summary["deadlock_reason"] = (
            None if makespan is not None else "synthetic deadlock"
        )
        return SolverOutcome(
            summary,
            self.algorithm,
            f"Fake {self.algorithm}",
            {"step_count": 1},
        )


def _fake_registry(outcomes: dict[str, dict[int, float | None]]) -> SolverRegistry:
    registry = SolverRegistry()
    for algorithm, values in outcomes.items():
        registry.register(
            algorithm,
            lambda options, algorithm=algorithm, values=values: _FakeSolver(
                algorithm, values
            ),
            label=f"Fake {algorithm}",
        )
    return registry


def test_paired_evaluation_ranks_completion_before_makespan_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    seeds = (991001, 991002)
    outcomes = {
        "heuristic": {seeds[0]: 10.0, seeds[1]: 12.0},
        "ppo": {seeds[0]: 5.0, seeds[1]: None},
        "beam": {seeds[0]: 9.0, seeds[1]: 11.0},
        "lns": {seeds[0]: 10.0, seeds[1]: 12.0},
    }
    ticks = iter(float(index) / 10.0 for index in range(100))
    report = evaluate_algorithms(
        load_scenario("configs/ford_one_stop.yaml"),
        tuple(
            EvaluationCase(
                seed,
                3,
                split="test",
                scenario_family="integration",
                replicate_index=index,
            )
            for index, seed in enumerate(seeds)
        ),
        tuple(outcomes),
        registry=_fake_registry(outcomes),
        max_env_steps=10,
        config_source="configs/ford_one_stop.yaml",
        clock=lambda: next(ticks),
    )

    assert report.ranking[:3] == ("beam", "heuristic", "lns")
    ppo = next(item for item in report.aggregates if item["algorithm"] == "ppo")
    assert ppo["completed"] == 1
    assert ppo["mean_completed_makespan_min"] == 5.0
    ppo_pair = next(
        item for item in report.pairwise_vs_baseline if item["algorithm"] == "ppo"
    )
    assert (ppo_pair["wins"], ppo_pair["ties"], ppo_pair["losses"]) == (1, 0, 1)
    assert ppo_pair["regressed_baseline_successes"] == 1

    for case in report.cases:
        fingerprints = {
            run.scenario_fingerprint
            for run in report.runs
            if run.case_id == case["case_id"]
        }
        assert fingerprints == {case["scenario_fingerprint"]}
        assert case["split"] == "test"
        assert case["scenario_family"] == "integration"
        assert case["case_uid"]
    assert report.protocol["case_manifest_schema_version"] == 1
    assert report.protocol["split"] == "test"
    assert all(run.split == "test" for run in report.runs)
    assert all(run.scenario_family == "integration" for run in report.runs)
    assert all(run.case_uid for run in report.runs)
    for run in report.runs:
        assert run.environment_init_sec > 0.0
        assert run.online_total_wall_time_sec == pytest.approx(
            run.environment_init_sec + run.wall_time_sec
        )

    paths = write_evaluation_artifacts(report, tmp_path / "benchmark")
    assert all(path.exists() for path in paths.values())
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["contract"] == "deck-ops/algorithm-evaluation"
    assert len(payload["runs"]) == 8
    with paths["csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        assert len(rows) == 8
        assert all(row["split"] == "test" for row in rows)
        assert all(row["case_uid"] for row in rows)
    assert len(list((tmp_path / "benchmark" / "scenarios").glob("*.json"))) == 2
    assert len(list((tmp_path / "benchmark" / "schedules").rglob("*.json"))) == 8
    assert "失败样本不进入 makespan 均值" in paths["markdown"].read_text(
        encoding="utf-8"
    )
    reloaded = load_evaluation_report(paths["json"])
    assert reloaded.ranking == report.ranking
    assert len(reloaded.stratified_aggregates) == 1
    assert reloaded.runs[0].case_uid == report.runs[0].case_uid
    assert reloaded.runs[0].split == "test"
    assert reloaded.runs[0].scenario_family == "integration"
    assert reloaded.runs[0].online_total_wall_time_sec == pytest.approx(
        report.runs[0].online_total_wall_time_sec
    )

    escaped = json.loads(paths["json"].read_text(encoding="utf-8"))
    escaped["runs"][0]["schedule_path"] = "../outside.json"
    escaped_path = tmp_path / "benchmark" / "escaped.json"
    escaped_path.write_text(json.dumps(escaped), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes the evaluation directory"):
        load_evaluation_report(escaped_path)


def test_budget_is_shared_by_environment_forks_and_never_overshoots() -> None:
    environment = DeckOperationEnv(
        load_scenario("configs/ford_one_stop.yaml"),
        seed=0,
    )
    budget = TransitionBudget(1)
    wrapped = BudgetedEnvironment(environment, budget)
    actions = wrapped.candidate_actions()
    assert actions
    first = wrapped.fork()
    first.step(actions[0])
    assert budget.used == 1
    assert wrapped.candidate_actions() == ()

    second = wrapped.fork()
    blocked = second.step(actions[0])
    assert blocked.truncated
    assert budget.used == 1
    assert budget.blocked_step_attempts == 1


def test_builtin_search_solvers_return_a_valid_partial_result_at_shared_budget() -> None:
    report = evaluate_algorithms(
        load_scenario("configs/ford_one_stop.yaml"),
        (EvaluationCase(0, None),),
        ("heuristic", "beam", "lns"),
        algorithm_options={
            "heuristic": {"max_steps": 10},
            "beam": {
                "max_steps": 10,
                "beam_width": 1,
                "branch_width": 1,
                "max_expansions": 2,
                "completion_rollouts": 0,
            },
            "lns": {
                "max_steps": 10,
                "iterations": 1,
                "neighborhoods": 1,
                "alternatives": 1,
                "repair_expansions": 0,
            },
        },
        fixed_scenario=True,
        registry=get_solver_registry(discover_plugins=False),
        max_env_steps=1,
    )

    assert len(report.runs) == 3
    assert all(run.error_type is None for run in report.runs)
    assert all(run.solver_metrics["evaluation_env_steps"] <= 1 for run in report.runs)
    assert all(run.termination_kind == "evaluation_transition_budget" for run in report.runs)


def test_benchmark_parser_and_scoped_solver_options() -> None:
    args = build_parser().parse_args([
        "benchmark",
        "--episodes",
        "3",
        "--max-env-steps",
        "77",
        "--solver-option",
        "lns.iterations=1",
        "--solver-option",
        "beam.max-expansions=8",
    ])
    options = _benchmark_solver_options(args)
    assert args.algorithms == ["heuristic", "ppo", "beam", "lns"]
    assert args.max_env_steps == 77
    assert options["lns"]["iterations"] == 1
    assert options["beam"]["max_expansions"] == 8
    assert options["ppo"]["checkpoint"].endswith("grid_v3_constrained_best.pt")


def test_benchmark_parser_accepts_the_exact_deck_scale_profile() -> None:
    args = build_parser().parse_args([
        "benchmark",
        "--case-profile",
        "deck_scale_10_to_30",
    ])

    assert args.case_profile == "deck_scale_10_to_30"


def test_recovery_preflight_is_a_physics_gate_not_an_algorithm_score() -> None:
    result = preflight_recovery_feasibility(load_scenario("configs/ford_one_stop.yaml"))

    assert result.passed
    assert result.reason is None
    assert result.recovery_taxi_started == 5
    assert result.steps > result.recovery_taxi_started


def test_solver_exception_is_recorded_without_erasing_other_runs() -> None:
    class _BrokenSolver:
        def solve(self, environment):
            raise RuntimeError("synthetic failure")

    registry = SolverRegistry()
    registry.register(
        "heuristic",
        lambda options: _FakeSolver("heuristic", {992001: 10.0}),
    )
    registry.register("ppo", lambda options: _BrokenSolver())
    report = evaluate_algorithms(
        load_scenario("configs/ford_one_stop.yaml"),
        (EvaluationCase(992001, 3),),
        ("heuristic", "ppo"),
        registry=registry,
    )

    assert len(report.runs) == 2
    failed = next(run for run in report.runs if run.algorithm == "ppo")
    assert failed.termination_kind == "exception"
    assert failed.error_type == "RuntimeError"
    assert report.ranking == ("heuristic", "ppo")


def test_benchmark_parser_accepts_manifest_and_replicate_controls() -> None:
    args = build_parser().parse_args([
        "benchmark",
        "--case-profile",
        "deck_scale_10_to_30",
        "--replicates-per-scale",
        "3",
        "--split",
        "test",
        "--scenario-family",
        "deck_test",
    ])

    assert args.replicates_per_scale == 3
    assert args.split == "test"
    assert args.scenario_family == "deck_test"


def test_formal_benchmark_requires_experiment_registry() -> None:
    args = build_parser().parse_args([
        "benchmark",
        "--algorithms",
        "heuristic",
        "--split",
        "test",
    ])

    with pytest.raises(ValueError, match="--experiment-registry is required"):
        command_benchmark(args)


def test_legacy_fixed_scenario_multiple_cases_remain_supported() -> None:
    report = evaluate_algorithms(
        load_scenario("configs/ford_one_stop.yaml"),
        (EvaluationCase(1), EvaluationCase(2)),
        ("heuristic",),
        fixed_scenario=True,
    )

    assert len(report.runs) == 2
    assert len({run.scenario_fingerprint for run in report.runs}) == 1
    assert all(run.status == "complete" for run in report.runs)


def test_evaluation_registry_blocks_cross_run_requested_collision(tmp_path: Path) -> None:
    registry = tmp_path / "experiment-registry.json"
    template = load_scenario("configs/ford_one_stop.yaml")
    train_case = EvaluationCase(991100, 3, split="train", scenario_family="registry")
    evaluate_algorithms(
        template,
        (train_case,),
        ("heuristic",),
        experiment_registry=registry,
    )

    test_case = EvaluationCase(991100, 3, split="test", scenario_family="registry")
    with pytest.raises(ValueError, match="requested scenario collision"):
        evaluate_algorithms(
            template,
            (test_case,),
            ("heuristic",),
            experiment_registry=registry,
        )


def test_materialized_collision_is_rejected_before_solver_runs() -> None:
    calls = []

    class CountingSolver:
        def solve(self, environment):
            calls.append(environment)
            summary = environment.summary()
            summary["status"] = "complete"
            summary["makespan_min"] = 1.0
            return SolverOutcome(summary, "counting", "Counting", {})

    registry = SolverRegistry()
    registry.register("counting", lambda options: CountingSolver())
    template = replace(load_scenario("configs/ford_one_stop.yaml"), generation=None)
    cases = (
        EvaluationCase(1, 3, split="test", scenario_family="family_a"),
        EvaluationCase(2, 3, split="test", scenario_family="family_b"),
    )

    with pytest.raises(ValueError, match="scenario fingerprint collision"):
        evaluate_algorithms(
            template,
            cases,
            ("counting",),
            registry=registry,
            baseline_algorithm="counting",
        )

    assert calls == []


def test_legacy_fixed_scenario_registry_preserves_compatibility(tmp_path: Path) -> None:
    report = evaluate_algorithms(
        load_scenario("configs/ford_one_stop.yaml"),
        (EvaluationCase(1), EvaluationCase(2)),
        ("heuristic",),
        fixed_scenario=True,
        experiment_registry=tmp_path / "legacy-registry.json",
    )

    assert len(report.runs) == 2
    assert len({run.scenario_fingerprint for run in report.runs}) == 1


def test_legacy_history_does_not_block_unrelated_formal_case(tmp_path: Path) -> None:
    registry = tmp_path / "mixed-registry.json"
    template = load_scenario("configs/ford_one_stop.yaml")
    evaluate_algorithms(
        template,
        (EvaluationCase(1), EvaluationCase(2)),
        ("heuristic",),
        fixed_scenario=True,
        experiment_registry=registry,
    )

    report = evaluate_algorithms(
        template,
        (EvaluationCase(991200, 3, split="test", scenario_family="new_formal"),),
        ("heuristic",),
        experiment_registry=registry,
    )

    assert len(report.runs) == 1
    assert report.runs[0].status == "complete"


def test_online_timing_includes_reset_and_excludes_not_evaluable_runs() -> None:
    common = {
        "seed": 1,
        "recovery_count": 3,
        "scenario": "synthetic",
        "scenario_fingerprint": "fingerprint",
        "algorithm": "test",
        "label": "test",
        "solver_metrics": {},
    }
    completed = EvaluationRun(
        case_index=0,
        case_id="complete",
        status="complete",
        makespan_min=10.0,
        wall_time_sec=2.0,
        environment_init_sec=1.0,
        online_total_wall_time_sec=3.0,
        **common,
    )
    not_evaluable = EvaluationRun(
        case_index=1,
        case_id="not-evaluable",
        status="not_evaluable",
        makespan_min=None,
        wall_time_sec=0.0,
        environment_init_sec=0.0,
        online_total_wall_time_sec=0.0,
        **common,
    )

    aggregate = _aggregate_algorithm("test", [completed, not_evaluable])

    assert completed.online_total_wall_time_sec == pytest.approx(
        completed.environment_init_sec + completed.wall_time_sec
    )
    assert aggregate["assigned"] == 2
    assert aggregate["evaluable"] == 1
    assert aggregate["executed"] == 1
    assert aggregate["mean_wall_time_sec"] == pytest.approx(2.0)
    assert aggregate["mean_online_total_wall_time_sec"] == pytest.approx(3.0)
    assert aggregate["mean_environment_init_sec"] == pytest.approx(1.0)
