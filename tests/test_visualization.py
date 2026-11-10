import json
from copy import deepcopy
from dataclasses import replace

import pytest

from deck_rl.baseline import HeuristicPolicy
from deck_rl.config import load_scenario
from deck_rl.env import DeckOperationEnv
from deck_rl.evaluation import (
    EvaluationReport,
    EvaluationRun,
    write_evaluation_artifacts,
)
from deck_rl.scenario_generator import scenario_manifest
from deck_rl.visualization import (
    AIRCRAFT_OUTLINES_M,
    build_benchmark_visualization_bundle,
    build_visualization_payload,
    export_benchmark_visualization_data,
    export_visualization_data,
)


def test_visualization_payload_contains_reused_geometry_and_paths():
    config = load_scenario("configs/ford_one_stop.yaml")
    env = DeckOperationEnv(config, seed=0)
    policy = HeuristicPolicy()
    while not env.done:
        actions = env.valid_actions()
        env.step(actions[policy.choose(env.observe(), actions)])

    payload = build_visualization_payload(config, env.summary())
    assert payload["contract"] == "deck-ops/visualization"
    assert payload["schemaVersion"] == 1
    assert payload["scenarioFingerprint"] == payload["schedule"]["scenario_fingerprint"]
    assert payload["provenance"]["coordinateScalePxPerM"] == 13.4414
    assert set(AIRCRAFT_OUTLINES_M) == {"J15", "F35C", "E2C"}
    assert len(payload["deck"]["polygon"]) >= 19
    assert payload["deck"]["boundsM"] == [8.853, 11.532, 334.191, 89.723]
    assert len(payload["deck"]["sites"]) > 20
    assert all(len(runway["areaPolygon"]) == 4 for runway in payload["deck"]["runways"].values())
    movement_records = [
        record
        for record in payload["schedule"]["records"]
        if record["operation"] in {"recovery_taxi", "relocate", "launch_taxi_and_takeoff"}
    ]
    assert movement_records
    assert all(len(record["path"]) >= 2 for record in movement_records)
    json.dumps(payload, ensure_ascii=False)


def test_export_replays_forced_recovery_count_from_schedule(tmp_path):
    config = load_scenario("configs/ford_one_stop.yaml")
    from deck_rl.scenario_generator import generate_scenario

    generated = generate_scenario(config, 820012, recovery_count=3)
    env = DeckOperationEnv(generated, seed=820012)
    policy = HeuristicPolicy()
    while not env.done:
        actions = env.valid_actions()
        env.step(actions[policy.choose(env.observe(), actions)])
    schedule_path = tmp_path / "schedule.json"
    schedule_path.write_text(json.dumps(env.summary(), ensure_ascii=False), encoding="utf-8")

    output = export_visualization_data("configs/ford_one_stop.yaml", schedule_path, tmp_path / "data.js")

    payload = json.loads(output.read_text(encoding="utf-8").removeprefix("window.DECK_VIS_DATA=").removesuffix(";\n"))
    assert sum(item["recoveryOrder"] is not None for item in payload["aircraft"]) == 3
    assert {item["id"] for item in payload["aircraft"]} == set(env.summary()["aircraft"])


def test_export_rejects_a_schedule_from_another_scenario(tmp_path):
    config = load_scenario("configs/ford_one_stop.yaml")
    schedule = DeckOperationEnv(config, seed=0).summary()
    schedule["scenario_fingerprint"] = "0" * 64
    schedule_path = tmp_path / "mismatched.json"
    schedule_path.write_text(json.dumps(schedule, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        export_visualization_data(
            "configs/ford_one_stop.yaml",
            schedule_path,
            tmp_path / "data.js",
        )


def _synthetic_evaluation_report():
    config = load_scenario("configs/ford_one_stop.yaml")
    fingerprint = scenario_manifest(config)["scenario_fingerprint"]
    base_summary = DeckOperationEnv(config, seed=0).summary()
    runs = []
    for algorithm, label, makespan in (
        ("heuristic", "Heuristic", 40.0),
        ("beam", "Safe Beam Search", 38.0),
    ):
        summary = deepcopy(base_summary)
        summary.update({
            "status": "complete",
            "time_min": makespan,
            "makespan_min": makespan,
            "solver": {
                "name": algorithm,
                "label": label,
                "metrics": {"step_count": 5},
            },
        })
        runs.append(EvaluationRun(
            case_index=0,
            case_id="case_000_seed_0_recovery_fixed",
            seed=0,
            recovery_count=None,
            scenario=config.name,
            scenario_fingerprint=fingerprint,
            algorithm=algorithm,
            label=label,
            status="complete",
            makespan_min=makespan,
            wall_time_sec=1.0,
            solver_metrics={
                "step_count": 5,
                "evaluation_env_steps": 5,
                "evaluation_transition_budget": 100,
            },
            summary=summary,
        ))
    case = {
        "case_index": 0,
        "case_id": "case_000_seed_0_recovery_fixed",
        "requested_seed": 0,
        "seed": 0,
        "scenario_generation_retries": 0,
        "recovery_count": None,
        "actual_recovery_count": 6,
        "actual_initial_aircraft_count": 4,
        "actual_launch_aircraft_count": 6,
        "scenario": config.name,
        "scenario_fingerprint": fingerprint,
        "manifest_path": "scenarios/case_000_seed_0_recovery_fixed.json",
        "manifest": scenario_manifest(config),
    }
    aggregates = (
        {"rank": 1, "algorithm": "beam", "label": "Safe Beam Search", "runs": 1, "completed": 1, "completion_rate": 1.0, "deadlocks": 0, "errors": 0, "mean_completed_makespan_min": 38.0, "median_completed_makespan_min": 38.0, "mean_wall_time_sec": 1.0, "p95_wall_time_sec": 1.0},
        {"rank": 2, "algorithm": "heuristic", "label": "Heuristic", "runs": 1, "completed": 1, "completion_rate": 1.0, "deadlocks": 0, "errors": 0, "mean_completed_makespan_min": 40.0, "median_completed_makespan_min": 40.0, "mean_wall_time_sec": 1.0, "p95_wall_time_sec": 1.0},
    )
    return EvaluationReport(
        generated_at_utc="2026-08-08T00:00:00+00:00",
        protocol={
            "algorithms": ["heuristic", "beam"],
            "baseline_algorithm": "heuristic",
            "case_count": 1,
        },
        cases=(case,),
        runs=tuple(runs),
        aggregates=aggregates,
        stratified_aggregates=(),
        pairwise_vs_baseline=({
            "baseline": "heuristic",
            "algorithm": "beam",
            "wins": 1,
            "ties": 0,
            "losses": 0,
            "rescued_baseline_failures": 0,
            "regressed_baseline_successes": 0,
            "mean_makespan_delta_min_on_joint_completions": -2.0,
            "not_worse_than_baseline_on_all_cases": True,
        },),
        ranking=("beam", "heuristic"),
    )


def test_export_benchmark_visualization_contains_selectable_run_matrix(tmp_path):
    report = _synthetic_evaluation_report()
    artifacts = write_evaluation_artifacts(report, tmp_path / "evaluation")

    output = export_benchmark_visualization_data(
        "configs/ford_one_stop.yaml",
        artifacts["json"],
        tmp_path / "data.js",
    )

    first_line = output.read_text(encoding="utf-8").splitlines()[0]
    bundle = json.loads(
        first_line.removeprefix("window.DECK_VIS_BENCHMARK=").removesuffix(";")
    )
    assert bundle["contract"] == "deck-ops/benchmark-visualization"
    assert bundle["schemaVersion"] == 1
    assert bundle["defaultSelection"] == {
        "caseId": "case_000_seed_0_recovery_fixed",
        "algorithm": "heuristic",
    }
    assert bundle["evaluation"]["ranking"] == ["beam", "heuristic"]
    assert len(bundle["cases"]) == 1
    assert [run["algorithm"] for run in bundle["cases"][0]["runs"]] == [
        "beam",
        "heuristic",
    ]
    assert bundle["cases"][0]["context"]
    assert all(run["available"] for run in bundle["cases"][0]["runs"])
    assert all(run["schedule"] for run in bundle["cases"][0]["runs"])
    assert {
        run["schedule"]["scenario_fingerprint"]
        for run in bundle["cases"][0]["runs"]
    } == {bundle["cases"][0]["scenarioFingerprint"]}
    assert "schedule" not in bundle["cases"][0]["context"]


def test_export_benchmark_visualization_rejects_tampered_run_fingerprint(tmp_path):
    report = _synthetic_evaluation_report()
    artifacts = write_evaluation_artifacts(report, tmp_path / "evaluation")
    payload = json.loads(artifacts["json"].read_text(encoding="utf-8"))
    payload["runs"][0]["scenario_fingerprint"] = "0" * 64
    artifacts["json"].write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fingerprint"):
        export_benchmark_visualization_data(
            "configs/ford_one_stop.yaml",
            artifacts["json"],
            tmp_path / "data.js",
        )


def test_benchmark_replays_partial_schedule_from_case_metadata():
    from deck_rl.scenario_generator import generate_scenario

    template = load_scenario("configs/ford_one_stop.yaml")
    config = generate_scenario(template, 820012, recovery_count=3)
    manifest = scenario_manifest(config)
    fingerprint = manifest["scenario_fingerprint"]
    summary = DeckOperationEnv(config, seed=820012).summary()
    assert summary["records"] == []
    run = EvaluationRun(
        case_index=0,
        case_id="case_partial_recovery",
        seed=820012,
        recovery_count=3,
        scenario=config.name,
        scenario_fingerprint=fingerprint,
        algorithm="heuristic",
        label="Heuristic",
        status="running",
        makespan_min=None,
        wall_time_sec=0.1,
        solver_metrics={"step_limit_reached": True},
        summary=summary,
    )
    report = EvaluationReport(
        generated_at_utc="2026-08-08T00:00:00+00:00",
        protocol={
            "algorithms": ["heuristic"],
            "baseline_algorithm": "heuristic",
            "case_count": 1,
        },
        cases=({
            "case_index": 0,
            "case_id": run.case_id,
            "requested_seed": run.seed,
            "seed": run.seed,
            "scenario_generation_retries": 0,
            "recovery_count": 3,
            "actual_recovery_count": 3,
            "scenario": config.name,
            "scenario_fingerprint": fingerprint,
            "manifest": manifest,
        },),
        runs=(run,),
        aggregates=(),
        stratified_aggregates=(),
        pairwise_vs_baseline=(),
        ranking=("heuristic",),
    )

    bundle = build_benchmark_visualization_bundle(template, report)

    assert bundle["cases"][0]["context"]["scenarioFingerprint"] == fingerprint
    assert bundle["cases"][0]["runs"][0]["available"] is True
    assert bundle["cases"][0]["runs"][0]["terminationKind"] == "solver_step_limit"
    assert bundle["cases"][0]["runs"][0]["budgetExhausted"] is True


def test_benchmark_rejects_schedule_and_run_makespan_mismatch():
    report = _synthetic_evaluation_report()
    runs = list(report.runs)
    runs[0] = replace(runs[0], makespan_min=float(runs[0].makespan_min) + 1.0)
    tampered = replace(report, runs=tuple(runs))

    with pytest.raises(ValueError, match="makespan does not match"):
        build_benchmark_visualization_bundle(
            load_scenario("configs/ford_one_stop.yaml"),
            tampered,
        )


def test_fixed_benchmark_builds_context_for_case_without_schedule():
    report = _synthetic_evaluation_report()
    fingerprint = report.cases[0]["scenario_fingerprint"]
    missing_case = {
        **report.cases[0],
        "case_index": 1,
        "case_id": "case_001_fixed_without_schedule",
        "requested_seed": 1,
        "seed": 1,
    }
    failed_run = EvaluationRun(
        case_index=1,
        case_id=missing_case["case_id"],
        seed=1,
        recovery_count=None,
        scenario=str(missing_case["scenario"]),
        scenario_fingerprint=fingerprint,
        algorithm="heuristic",
        label="Heuristic",
        status="error",
        makespan_min=None,
        wall_time_sec=0.1,
        solver_metrics={},
        summary=None,
        error_type="RuntimeError",
        error_message="synthetic failure",
    )
    fixed_report = replace(
        report,
        protocol={**report.protocol, "fixed_scenario": True},
        cases=(*report.cases, missing_case),
        runs=(*report.runs, failed_run),
    )

    bundle = build_benchmark_visualization_bundle(
        load_scenario("configs/ford_one_stop.yaml"),
        fixed_report,
    )

    unavailable_case = bundle["cases"][1]
    assert unavailable_case["context"]["scenarioFingerprint"] == fingerprint
    assert unavailable_case["runs"][0]["available"] is False
    assert unavailable_case["runs"][0]["errorType"] == "RuntimeError"

    bad_run = replace(failed_run, scenario_fingerprint="0" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        build_benchmark_visualization_bundle(
            load_scenario("configs/ford_one_stop.yaml"),
            replace(fixed_report, runs=(*report.runs, bad_run)),
        )


def test_export_benchmark_visualization_parser_defaults():
    from deck_rl.cli import build_parser, command_export_benchmark_visualization

    args = build_parser().parse_args(["export-benchmark-vis"])
    assert args.func is command_export_benchmark_visualization
    assert args.evaluation.endswith("algorithm_baseline_v1/evaluation.json")
    assert args.output == "visualization/data.js"
