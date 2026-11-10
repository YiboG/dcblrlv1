from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import ScenarioConfig, load_scenario
from .contracts import (
    VISUALIZATION_CONTRACT,
    VISUALIZATION_SCHEMA_VERSION,
    scenario_fingerprint,
)
from .evaluation import EvaluationReport, load_evaluation_report
from .scenario_generator import generate_scenario


BENCHMARK_VISUALIZATION_CONTRACT = "deck-ops/benchmark-visualization"
BENCHMARK_VISUALIZATION_SCHEMA_VERSION = 1


# Reused from the scaled JZJ vector resource in the 2024 reference implementation
# (path_planning/draw_plane.py). Coordinates are metres and are rotated so that
# the aircraft nose points along +x at heading 0 degrees, matching this project.
AIRCRAFT_OUTLINES_M: dict[str, tuple[tuple[float, float], ...]] = {
    "J15": tuple(
        (longitudinal, lateral)
        for lateral, longitudinal in (
            (0.0, 10.79), (0.6, 8.78), (1.12, 3.87), (7.51, -2.9),
            (7.51, -7.07), (2.31, -5.95), (4.84, -8.56), (4.24, -9.3),
            (0.45, -9.82), (0.0, -10.79), (-0.45, -9.82), (-4.24, -9.3),
            (-4.84, -8.56), (-2.31, -5.95), (-7.51, -7.07), (-7.51, -2.9),
            (-1.12, 3.87), (-0.6, 8.78), (0.0, 10.79),
        )
    ),
    "F35C": tuple(
        (longitudinal, lateral)
        for lateral, longitudinal in (
            (0.0, 7.81), (-0.45, 6.99), (-0.82, 3.87), (-1.12, 3.2),
            (-1.49, 3.57), (-1.71, 3.12), (-1.79, 0.74), (-6.55, -2.53),
            (-6.55, -3.87), (-2.23, -4.91), (-4.32, -6.4), (-4.32, -6.99),
            (-1.04, -7.81), (-0.67, -5.58), (-0.37, -6.03), (0.37, -6.03),
            (0.67, -5.58), (1.04, -7.81), (4.32, -6.99), (4.32, -6.4),
            (2.23, -4.91), (6.55, -3.87), (6.55, -2.53), (1.79, 0.74),
            (1.71, 3.12), (1.49, 3.57), (1.12, 3.2), (0.82, 3.87),
            (0.45, 6.99), (0.0, 7.81),
        )
    ),
    "E2C": tuple(
        (longitudinal, lateral)
        for lateral, longitudinal in (
            (0.0, 8.78), (-0.82, 7.51), (-0.89, 2.46), (-2.46, 2.23),
            (-3.35, 4.54), (-4.02, 2.08), (-12.28, 0.97), (-12.28, -0.3),
            (-4.39, -1.12), (-3.2, -3.57), (-0.89, -5.8), (-0.74, -6.47),
            (-4.02, -6.77), (-4.39, -7.51), (-4.39, -8.78), (4.39, -8.78),
            (4.39, -7.51), (4.02, -6.77), (0.74, -6.47), (0.89, -5.8),
            (3.2, -3.57), (4.39, -1.12), (12.28, -0.3), (12.28, 0.97),
            (4.02, 2.08), (3.35, 4.54), (2.46, 2.23), (0.89, 2.46),
            (0.82, 7.51), (0.0, 8.78),
        )
    ),
}


def _pose(pose: Any) -> list[float] | None:
    if pose is None:
        return None
    return [round(pose.x, 4), round(pose.y, 4), round(pose.heading_deg, 4)]


def build_visualization_payload(config: ScenarioConfig, schedule: dict[str, Any]) -> dict[str, Any]:
    environment_parameters = asdict(config.environment)
    if not config.environment.recovery_parking_zones:
        environment_parameters.pop("recovery_parking_zones", None)
    if not config.environment.parking_reachability_check:
        environment_parameters.pop("parking_reachability_check", None)
    if not config.environment.integrated_action_mask:
        environment_parameters.pop("integrated_action_mask", None)
    if not config.environment.enforce_full_aircraft_envelope:
        environment_parameters.pop("enforce_full_aircraft_envelope", None)
    # The visualization V1 artifact has a frozen fingerprint.  These fields
    # belong to the opt-in physical-v2 motion service and must not turn an
    # omitted legacy planner setting into an explicit collection of nulls.
    if config.environment.motion_planner.planner_mode is None:
        legacy_motion = environment_parameters["motion_planner"]
        for key in (
            "planner_mode",
            "path_grid_resolution_m",
            "heading_resolution_deg",
            "motion_primitive_length_m",
            "steer_angles_deg",
            "hybrid_max_expansions",
            "goal_position_tolerance_m",
            "goal_heading_tolerance_deg",
            "sipp_time_step_min",
            "sipp_max_time_min",
            "sipp_heuristic_weight",
            "sipp_rotation_speed_deg_s",
            "curve_model",
            "curve_step_m",
            "rrt_max_iterations",
            "rrt_expansion_step_m",
            "rrt_goal_connection_interval",
            "rrt_goal_sample_rate",
        ):
            legacy_motion.pop(key, None)
    if config.environment.motion_planner.planner_mode != "curve_rrt":
        non_rrt_motion = environment_parameters["motion_planner"]
        for key in (
            "rrt_max_iterations",
            "rrt_expansion_step_m",
            "rrt_goal_connection_interval",
            "rrt_goal_sample_rate",
        ):
            non_rrt_motion.pop(key, None)
    aircraft_definitions = []
    for aircraft in config.aircraft:
        initial_pose = aircraft.initial_pose
        if aircraft.initial_site:
            initial_pose = config.sites[aircraft.initial_site].pose
        aircraft_definitions.append(
            {
                "id": aircraft.id,
                "type": aircraft.type_name,
                "recoveryOrder": aircraft.recovery_order,
                "launchRequired": aircraft.launch_required,
                "movable": aircraft.movable,
                "fixed": aircraft.fixed,
                "initialSite": aircraft.initial_site,
                "initialPose": _pose(initial_pose),
                "tasks": list(aircraft.tasks),
                "fuelTons": aircraft.fuel_tons,
                "weaponType": aircraft.weapon_type,
                "relocationRequired": aircraft.relocation_required,
            }
        )

    return {
        "contract": VISUALIZATION_CONTRACT,
        "schemaVersion": VISUALIZATION_SCHEMA_VERSION,
        "scenarioFingerprint": scenario_fingerprint(config),
        "scenario": config.name,
        "provenance": {
            "legacyProject": "boat-240315-04091209",
            "coordinateScalePxPerM": 13.4414,
            "reusedResources": [
                "common/shape_res.py: deck outline, island, operating regions and reference points",
                "path_planning/Map.py: 13.4414 px/m scale and four takeoff points",
                "path_planning/draw_plane.py: metre-scaled J15/F35C/E2C outlines",
            ],
        },
        "deck": {
            "nominalDimensionsM": list(config.deck_nominal_dimensions_m),
            "boundsM": list(config.deck_bounds_m),
            "polygon": [list(point) for point in config.deck_polygon],
            "obstacles": {name: [list(point) for point in polygon] for name, polygon in config.deck_obstacles.items()},
            "zones": {name: [list(point) for point in polygon] for name, polygon in config.parking_zones.items()},
            "sites": {
                site_id: {"zone": site.zone, "pose": _pose(site.pose), "source": site.source}
                for site_id, site in config.sites.items()
            },
            "idealRecoveryPose": _pose(config.ideal_recovery_pose),
            "runways": {
                runway_id: {
                    "kind": runway.kind,
                    "pose": _pose(runway.pose),
                    "entryPose": _pose(runway.entry_pose),
                    "areaPolygon": [list(point) for point in runway.area_polygon],
                    "widthM": runway.width_m,
                    "launchDurationMin": runway.launch_duration_min,
                }
                for runway_id, runway in config.runways.items()
            },
        },
        "aircraftTypes": {
            type_name: {
                "lengthM": aircraft_type.length_m,
                "widthM": aircraft_type.width_m,
                "outline": [list(point) for point in AIRCRAFT_OUTLINES_M.get(type_name, ())],
            }
            for type_name, aircraft_type in config.aircraft_types.items()
        },
        "aircraft": aircraft_definitions,
        "resources": dict(config.resources),
        "modelParameters": {
            "environment": environment_parameters,
            "supportEnabledOperations": list(config.support_enabled_operations),
            "taskResources": dict(config.task_resources),
            "taskDurationRules": {
                "fuel": {
                    "baseMin": config.fuel_base_min,
                    "perTonMin": config.fuel_per_ton_min,
                },
                "weaponByTypeMin": dict(config.weapon_duration_by_type_min),
                "insFixedMin": config.ins_duration_min,
                **(
                    {"fixedByTaskMin": dict(config.task_fixed_duration_min)}
                    if config.task_fixed_duration_min
                    else {}
                ),
            },
            "supportTaskPrecedence": {
                task: list(predecessors)
                for task, predecessors in config.support_task_precedence.items()
            },
            "recoveryIntervalMin": config.recovery_interval_min,
            "recoveryMaxTurnDeg": config.recovery_max_turn_deg,
            "recoveryInitialStraightM": config.recovery_initial_straight_m,
            "launchMaxTurnDeg": config.launch_max_turn_deg,
            "launchFinalStraightM": config.launch_final_straight_m,
            "maxConcurrentLaunchTaxi": config.max_concurrent_launch_taxi,
            "parkingLookaheadDepth": config.parking_lookahead_depth,
            "parkingSamplingEnabled": config.parking_sampling_enabled,
            "parkingSamplesPerZone": config.parking_samples_per_zone,
            "parkingSamplingSeed": config.parking_sampling_seed,
            "parkingSamplingZoneHeadingsDeg": dict(config.parking_sampling_zone_headings_deg),
            "parkingSamplingZoneIdPrefixes": dict(config.parking_sampling_zone_id_prefixes),
            "maxParkingTargets": config.max_parking_targets,
            "tow": {
                "speedMps": config.tow_speed_mps,
                "collisionRadiusM": config.tow_collision_radius_m,
                "maxTurnDeg": config.tow_max_turn_deg,
            },
        },
        "schedule": schedule,
    }


def _resolve_visualization_config(
    template: ScenarioConfig,
    schedule: dict[str, Any],
    *,
    recovery_count: int | None = None,
) -> ScenarioConfig:
    config = template
    seed = schedule.get("configured_parameters", {}).get("scenario_generation_seed")
    if seed is not None:
        if recovery_count is None:
            recovery_aircraft_ids = {
                record.get("aircraft_id")
                for record in schedule.get("records", ())
                if record.get("operation") == "recovery_taxi"
            }
            # Legacy single-schedule exports do not have case metadata. A
            # completed schedule still records every recovery aircraft.
            recovery_count = len(recovery_aircraft_ids) or None
        config = generate_scenario(
            template,
            int(seed),
            recovery_count=recovery_count,
        )
    schedule_fingerprint = schedule.get("scenario_fingerprint")
    resolved_fingerprint = scenario_fingerprint(config)
    if schedule_fingerprint is not None and schedule_fingerprint != resolved_fingerprint:
        raise ValueError(
            "schedule scenario_fingerprint does not match the resolved visualization scenario"
        )
    return config


def build_benchmark_visualization_bundle(
    template: ScenarioConfig,
    report: EvaluationReport,
) -> dict[str, Any]:
    """Combine a paired evaluation suite into one browser-review bundle."""

    algorithm_order = tuple(report.ranking)
    runs_by_case = {
        str(case["case_id"]): {
            run.algorithm: run
            for run in report.runs
            if run.case_id == str(case["case_id"])
        }
        for case in report.cases
    }
    baseline_algorithm = str(report.protocol["baseline_algorithm"])
    case_rows: list[dict[str, Any]] = []
    for case in sorted(report.cases, key=lambda item: int(item["case_index"])):
        case_id = str(case["case_id"])
        indexed_runs = runs_by_case[case_id]
        baseline_run = indexed_runs.get(baseline_algorithm)
        first_schedule = next(
            (
                dict(indexed_runs[algorithm].summary)
                for algorithm in algorithm_order
                if algorithm in indexed_runs
                and indexed_runs[algorithm].summary is not None
            ),
            None,
        )
        case_recovery_count = case.get("actual_recovery_count")
        if case_recovery_count is None:
            case_recovery_count = case.get("recovery_count")
        replay_schedule = first_schedule or {
            **(
                {}
                if report.protocol.get("fixed_scenario")
                else {
                    "configured_parameters": {
                        "scenario_generation_seed": int(case["seed"]),
                    }
                }
            ),
            "records": [],
            "scenario_fingerprint": case["scenario_fingerprint"],
        }
        config = _resolve_visualization_config(
            template,
            replay_schedule,
            recovery_count=(
                int(case_recovery_count)
                if case_recovery_count is not None
                else None
            ),
        )
        resolved_fingerprint = scenario_fingerprint(config)
        if resolved_fingerprint != str(case["scenario_fingerprint"]):
            raise ValueError(
                f"case {case_id} fingerprint does not match its resolved scenario"
            )
        first_payload = build_visualization_payload(config, replay_schedule)
        context = {
            key: value
            for key, value in first_payload.items()
            if key != "schedule"
        }
        run_rows: list[dict[str, Any]] = []
        for algorithm in algorithm_order:
            run = indexed_runs.get(algorithm)
            if run is None:
                continue
            if resolved_fingerprint != run.scenario_fingerprint:
                raise ValueError(
                    f"run {run.case_id}/{run.algorithm} fingerprint does not match its scenario"
                )
            schedule = None
            if run.summary is not None:
                schedule = dict(run.summary)
                schedule_fingerprint = schedule.get("scenario_fingerprint")
                if schedule_fingerprint != run.scenario_fingerprint:
                    raise ValueError(
                        f"run {run.case_id}/{run.algorithm} fingerprint does not match its scenario"
                    )
                schedule_status = schedule.get("status")
                if schedule_status is not None and str(schedule_status) != run.status:
                    raise ValueError(
                        f"run {run.case_id}/{run.algorithm} status does not match its schedule"
                    )
                schedule_makespan = schedule.get("makespan_min")
                if run.makespan_min is None:
                    makespan_matches = schedule_makespan is None
                else:
                    try:
                        makespan_matches = (
                            schedule_makespan is not None
                            and abs(float(schedule_makespan) - run.makespan_min) <= 1e-6
                        )
                    except (TypeError, ValueError):
                        makespan_matches = False
                if not makespan_matches:
                    raise ValueError(
                        f"run {run.case_id}/{run.algorithm} makespan does not match its schedule"
                    )
            delta = None
            if (
                run.success
                and baseline_run is not None
                and baseline_run.success
                and run.makespan_min is not None
                and baseline_run.makespan_min is not None
            ):
                delta = run.makespan_min - baseline_run.makespan_min
            run_rows.append({
                "algorithm": run.algorithm,
                "label": run.label,
                "status": run.status,
                "success": run.success,
                "terminationKind": run.termination_kind,
                "makespanMin": run.makespan_min,
                "deltaVsBaselineMin": delta,
                "wallTimeSec": round(run.wall_time_sec, 6),
                "budgetExhausted": run.budget_exhausted,
                "evaluationBudgetExhausted": bool(
                    run.solver_metrics.get(
                        "evaluation_transition_budget_exhausted"
                    )
                ),
                "searchBudgetExhausted": bool(
                    run.solver_metrics.get("budget_exhausted")
                ),
                "environmentSteps": run.solver_metrics.get(
                    "evaluation_env_steps"
                ),
                "environmentStepBudget": run.solver_metrics.get(
                    "evaluation_transition_budget"
                ),
                "solverMetrics": dict(run.solver_metrics),
                "solutionMetrics": run.solution_metrics,
                "reportedHardConstraintFailures": list(
                    run.reported_hard_constraint_failures
                ),
                "errorType": run.error_type,
                "errorMessage": run.error_message,
                "available": schedule is not None,
                "schedule": schedule,
            })
        case_rows.append({
            "caseIndex": int(case["case_index"]),
            "caseId": case_id,
            "requestedSeed": int(case.get("requested_seed", case["seed"])),
            "seed": int(case["seed"]),
            "scenarioGenerationRetries": int(
                case.get("scenario_generation_retries", 0)
            ),
            "recoveryCount": case.get("recovery_count"),
            "actualRecoveryCount": case.get("actual_recovery_count"),
            "actualInitialAircraftCount": case.get(
                "actual_initial_aircraft_count"
            ),
            "actualLaunchAircraftCount": case.get(
                "actual_launch_aircraft_count"
            ),
            "scenario": case.get("scenario"),
            "scenarioFingerprint": case.get("scenario_fingerprint"),
            "context": context,
            "runs": run_rows,
        })

    default_case = next(
        (
            case
            for case in case_rows
            if any(run["available"] for run in case["runs"])
        ),
        None,
    )
    if default_case is None:
        raise ValueError("benchmark does not contain a visualizable schedule")
    default_run = next(
        (
            run
            for run in default_case["runs"]
            if run["algorithm"] == baseline_algorithm and run["available"]
        ),
        next(run for run in default_case["runs"] if run["available"]),
    )
    return {
        "contract": BENCHMARK_VISUALIZATION_CONTRACT,
        "schemaVersion": BENCHMARK_VISUALIZATION_SCHEMA_VERSION,
        "generatedAtUtc": report.generated_at_utc,
        "defaultSelection": {
            "caseId": default_case["caseId"],
            "algorithm": default_run["algorithm"],
        },
        "evaluation": {
            "contract": "deck-ops/algorithm-evaluation",
            "schemaVersion": 1,
            "baselineAlgorithm": baseline_algorithm,
            "ranking": list(report.ranking),
            "aggregates": [dict(item) for item in report.aggregates],
            "stratifiedAggregates": [
                dict(item) for item in report.stratified_aggregates
            ],
            "pairwiseVsBaseline": [
                dict(item) for item in report.pairwise_vs_baseline
            ],
            "protocol": dict(report.protocol),
        },
        "cases": case_rows,
    }


def export_visualization_data(
    config_path: str | Path,
    schedule_path: str | Path,
    output_path: str | Path,
) -> Path:
    schedule = json.loads(Path(schedule_path).read_text(encoding="utf-8"))
    template = load_scenario(config_path)
    config = _resolve_visualization_config(template, schedule)
    payload = build_visualization_payload(config, schedule)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    output.write_text(f"window.DECK_VIS_DATA={serialized};\n", encoding="utf-8")
    return output


def export_benchmark_visualization_data(
    config_path: str | Path,
    evaluation_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Export all paired benchmark schedules into one reviewable data file."""

    report = load_evaluation_report(evaluation_path)
    template = load_scenario(config_path)
    bundle = build_benchmark_visualization_bundle(template, report)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    output.write_text(
        "window.DECK_VIS_BENCHMARK="
        f"{serialized};\n"
        "window.DECK_VIS_DATA=(()=>{const suite=window.DECK_VIS_BENCHMARK;"
        "const selected=suite.defaultSelection;const caseItem=suite.cases"
        ".find((item)=>item.caseId===selected.caseId);const run=caseItem?.runs"
        ".find((item)=>item.algorithm===selected.algorithm);return caseItem?.context"
        "&&run?.schedule?{...caseItem.context,schedule:run.schedule}:null;})();\n",
        encoding="utf-8",
    )
    return output
