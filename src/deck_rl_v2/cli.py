"""Command line for the V2 finite-slot layout and path pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .figure import write_layout_svg
from .geometry import layout_warnings, validate_layout
from .program import DeckProgram, ProgramOptions, ProgramRequest
from .pipeline import export_report, solve_scenario_file
from .algorithms import (ALGORITHMS, algorithm_help, solve_with_algorithm,
                         execution_record, UnsupportedAlgorithmError)
from .scenario import load_scenario_v2


def _contingency_one(args: argparse.Namespace) -> int:
    """Exchange standalone layout JSON at an exact point in a saved replay."""
    from .layout_contingency import build_contingency_input, recommend_layout
    from .saved_report import load_saved_report

    report = None
    if args.input:
        if (args.time is not None or args.unavailable_resource or args.unavailable_site
                or args.objectives is not None):
            raise SystemExit("contingency: when using --input, put time, unavailable IDs and objectives in that JSON")
        payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        if args.control_replay_dir is not None:
            if (not isinstance(payload, dict) or payload.get("unAaliResID") != []
                    or payload.get("unAaliSiteID") != []):
                raise SystemExit("contingency: --control-replay-dir requires an event-free --input snapshot")
            report = load_saved_report(args.control_replay_dir)
    else:
        if args.control_replay_dir is not None:
            raise SystemExit("contingency: --control-replay-dir requires --input")
        if args.time is None:
            raise SystemExit("contingency: --replay-dir requires --time (minutes)")
        report = load_saved_report(args.replay_dir)
        payload = build_contingency_input(
            report, args.time,
            unavailable_resources=args.unavailable_resource,
            unavailable_sites=args.unavailable_site,
            objectives=args.objectives,
        )
    result = recommend_layout(payload, time_limit_seconds=args.time_limit, baseline_report=report)
    paths = result.write(Path(args.output_dir))
    print(json.dumps({"feasible": result.feasible, "status": result.output.get("status"),
                      "reason": result.output.get("reason"),
                      "artifacts": {key: str(value) for key, value in paths.items()}}, ensure_ascii=False))
    return 0 if result.feasible else 1


def _insert_one(args: argparse.Namespace) -> int:
    """Insert an urgent task into a solved plan with least disruption."""

    from .insertion import plan_insertion

    scenario = load_scenario_v2(args.scenario)
    flights = json.loads(Path(args.flights).read_text(encoding="utf-8"))
    slot_candidates = None
    policy_slot = None
    if args.policy:
        from .rl.contingency import ContingencyInstance
        from .rl.contingency_policy import load_policy
        from .rl.train_contingency import choose_slot
        from .scenario import apply_mission_input

        inserted = apply_mission_input(scenario, flights=flights)
        new_id = next(
            aircraft.id
            for aircraft in inserted.fleet
            if aircraft.id not in {item.id for item in scenario.fleet}
        )
        instance = ContingencyInstance(
            family="insert",
            action_space="slot",
            scenario=inserted,
            seed=0,
            freeze_min=args.freeze,
            context={"new_aircraft": new_id, "flight": flights[0]},
        )
        policy, _meta = load_policy(args.policy)
        policy_slot = choose_slot(policy, instance)
        slot_candidates = [policy_slot]
    result = plan_insertion(
        scenario,
        flights=flights,
        freeze_min=args.freeze,
        slot_candidates=slot_candidates,
        max_candidates=args.max_candidates,
        time_budget_seconds=args.time_budget,
        scenario_path=args.scenario,
    )
    payload = result.as_dict()
    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if result.feasible else 1


def _run_one(args: argparse.Namespace) -> int:
    from .layout_input import compile_layout_input
    from .execution_input import prepare_execution_scenario
    scene=compile_layout_input(args.scenario) if Path(args.scenario).suffix.lower()=='.json' else load_scenario_v2(args.scenario)
    if args.algorithm=='document_control_search':
        from .custom_config import prepare_custom_scenario
        scene=prepare_custom_scenario(scene)
    scene=prepare_execution_scenario(scene, args.algorithm)
    report=solve_with_algorithm(scene,algorithm=args.algorithm,scenario_path=args.scenario,
        time_limit_seconds=args.time_limit,seed=args.seed,
        **({'rl_policy_path': args.rl_policy} if args.algorithm == 'static_deck_rl_v1' else {}))
    paths = export_report(report, args.output_dir, dt_min=args.dt)
    if not args.no_figure:
        paths["figure"] = write_layout_svg(
            report,
            Path(args.output_dir) / f"{report.scenario.name}_layout.svg",
            include_images=not args.no_images,
        )
    audit = report.audit
    clearance = report.clearance
    print(
        json.dumps(
            {
                "scenario": report.scenario.name,
                "aircraft": len(report.scenario.fleet),
                "execution": execution_record(report),
                "feasible": report.feasible,
                "allocation_status": report.allocation.status,
                "allocation_solver": report.allocation.solver,
                "allocation_makespan_min": report.allocation.makespan_min,
                "plan_makespan_min": report.makespan_min,
                "attempts": report.attempts,
                "min_separation_m": None if audit is None else audit.min_separation_m,
                "final_min_m": None if clearance is None else clearance.final_min_m,
                "path_min_m": None if clearance is None else clearance.path_min_m,
                "clearance_violations": (
                    [] if clearance is None else list(clearance.violations)
                ),
                "audit_issues": [] if audit is None else list(audit.issues),
                "wall_seconds": round(report.wall_seconds, 2),
                "artifacts": {key: str(value) for key, value in paths.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0 if report.feasible else 1


def _program_one(args: argparse.Namespace) -> int:
    if args.request and args.algorithm is not None:
        raise SystemExit('使用--request时请在options.algorithm中指定算法，不能再叠加--algorithm')
    if args.single_phase and args.algorithm not in (None,'single_phase_hybrid'):
        raise SystemExit('--single-phase与--algorithm矛盾；请仅指定--algorithm')
    if args.request:
        if args.scenario or args.layout_input or args.batch_id is not None or args.layout_id is not None:
            raise SystemExit("program: put input and batch/layout selection in --request, or use CLI input options")
        request = ProgramRequest.from_json(args.request)
    else:
        if args.scenario and args.layout_input:
            raise SystemExit("program: choose --layout-input or the historical --scenario")
        request = ProgramRequest(
            scenario_path=args.scenario or "",
            layout_input_path=args.layout_input,
            batch_id=args.batch_id,
            layout_id=args.layout_id,
            options=ProgramOptions(
                time_limit_seconds=args.time_limit,
                seed=args.seed,
                max_repairs=args.repairs,
                dt_min=args.dt,
                include_images=not args.no_images,
                write_viewer=not args.no_viewer,
                two_phase=False if args.single_phase else None,
                algorithm=args.algorithm,
                rl_policy_path=args.rl_policy,
                rl_candidate=args.rl_candidate,
                rl_device=args.rl_device,
                rl_launch_actions=args.rl_launch_actions,
                rl_dispatch_actions=args.rl_dispatch_actions,
            ),
            output_dir=args.output_dir,
        )
    program = DeckProgram.from_request(request)
    result = program.run()
    payload = result.to_dict()
    print(json.dumps(payload, ensure_ascii=False))
    if payload.get("input"):
        return 0 if payload.get("full_basedata_execution_passed") else 1
    return 0 if result.feasible else 1


def _validate_one(args: argparse.Namespace) -> int:
    scenario = load_scenario_v2(args.scenario)
    errors = validate_layout(scenario)
    warnings = layout_warnings(scenario)
    print(
        json.dumps(
            {
                "scenario": scenario.name,
                "slots": len(scenario.slots),
                "rows": len(scenario.rows),
                "aircraft": len(scenario.fleet),
                "layout_errors": errors,
                "layout_warnings": warnings,
            },
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


def _route_one(args: argparse.Namespace) -> int:
    from .route import RouteOptions, plan_route_file
    from .route.planner import SearchOptions

    try:
        options = RouteOptions(
            clearance_m=args.clearance,
            time_limit_seconds=args.time_limit,
            max_frames=args.max_frames,
            analyze_soft=not args.no_soft_analysis,
            search=SearchOptions(
                resolution_m=args.resolution,
                primitive_length_m=args.step,
                heading_resolution_rad=args.heading_resolution,
                max_expansions=args.max_expansions,
                time_limit_seconds=args.time_limit,
            ),
        )
        result = plan_route_file(args.input, args.output, options)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "INVALID_INPUT", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    # The complete trajectory is in the output file; keep the CLI summary small.
    print(json.dumps({"status": result.status, "reason": result.reason,
        "is_path_accessible": result.is_path_accessible, "cost": result.cost,
        "soft_obstacles": result.soft_obstacles, "output": str(args.output)}, ensure_ascii=False, allow_nan=False))
    return 0 if result.is_path_accessible else 2 if result.status == "INVALID_INPUT" else 1


def _audit_exchange(args):
    from workstation_exchange.audit import audit_directory
    report = audit_directory(args.directory)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return {"pass": 0, "fail": 1, "undetermined": 2}[report["status"]]


def _audit_control(args):
    from .replay_control import audit_control
    try:
        result = audit_control(args.directory,args.source,args.at_min)
    except (OSError, ValueError, KeyError) as exc:
        result = {"status":"undetermined","reason":str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return {"pass":0,"fail":1,"undetermined":2}[result["status"]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deck_rl_v2",
        description="Finite-slot deck layout allocation and fixed-step path replay.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    control = sub.add_parser("audit-replay-control",help="compare a no-event snapshot against its saved baseline")
    control.add_argument("directory",type=Path)
    control.add_argument("--source",required=True,type=Path)
    control.add_argument("--at-min",required=True,type=float)
    control.set_defaults(handler=_audit_control)

    exchange = sub.add_parser("audit-exchange", help="check a local workstation exchange directory")
    exchange.add_argument("directory", type=Path)
    exchange.set_defaults(handler=_audit_exchange)

    route = sub.add_parser("route", help="plan one aircraft route using only an input JSON scene")
    route.add_argument("--input", required=True, help="route input JSON")
    route.add_argument("--output", required=True, help="route output JSON")
    route.add_argument("--clearance", type=float, default=1.0, help="whole-footprint safety margin in metres (default: 1)")
    route.add_argument("--time-limit", type=float, default=15.0, help="shared route computation budget in seconds")
    route.add_argument("--max-expansions", type=int, default=20000)
    route.add_argument("--resolution", type=float, default=1.0, help="search spatial resolution in metres")
    route.add_argument("--step", type=float, default=2.0, help="search motion-primitive length in metres")
    route.add_argument("--heading-resolution", type=float, default=0.17453292519943295, help="search heading resolution in radians")
    route.add_argument("--max-frames", type=int, default=1000000)
    route.add_argument("--no-soft-analysis", action="store_true")
    route.set_defaults(handler=_route_one)

    run = sub.add_parser("run", help="solve one scenario and export artifacts")
    run.add_argument("--scenario", required=True, help="V2 YAML scenario path")
    run.add_argument("--output-dir", default="output/v2")
    run.add_argument("--time-limit", type=float, default=30.0, dest="time_limit")
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--repairs", type=int, default=3)
    run.add_argument("--dt", type=float, default=None, help="frame export step in minutes")
    run.add_argument("--no-figure", action="store_true")
    run.add_argument(
        "--no-images",
        action="store_true",
        help="draw silhouettes only, without the aircraft pictures",
    )
    run.add_argument("--algorithm", choices=tuple(ALGORITHMS), default="single_phase_hybrid",
                     help="algorithm identity; " + algorithm_help())
    run.add_argument("--rl-policy", default=None,
                     help="versioned policy checkpoint required by 强化学习引导静态联合调度 (static_deck_rl_v1)")
    run.set_defaults(handler=_run_one)

    program = sub.add_parser(
        "program",
        help="run the complete program from a JSON request or CLI options",
    )
    program.add_argument("--request", help="deck-v2-program/1 JSON request")
    program.add_argument("--scenario", help="explicit historical V2 YAML scenario path")
    program.add_argument("--layout-input", help="unified layout_input.json path (default: .bawooha-docs/系统院输入输出/layout_input.json)")
    program.add_argument("--batch-id", help="batch ID in layout_input; required when it contains multiple batches")
    program.add_argument("--layout-id", help="layout ID in the selected batch; otherwise use its unique initial layout")
    program.add_argument("--output-dir", default=None)
    program.add_argument("--time-limit", type=float, default=60.0, dest="time_limit")
    program.add_argument("--seed", type=int, default=7)
    program.add_argument("--repairs", type=int, default=3)
    program.add_argument("--dt", type=float, default=None)
    program.add_argument("--no-images", action="store_true")
    program.add_argument("--no-viewer", action="store_true")
    program.add_argument(
        "--single-phase",
        action="store_true",
        help="disable the recovery-park -> launch-park relocation flow",
    )
    program.add_argument(
        "--rl-policy",
        default=None,
        help="path to the checkpoint required by the selected RL algorithm",
    )
    program.add_argument(
        "--rl-candidate",
        action="store_true",
        help="add the RL recovery-slot candidate to the deterministic portfolio",
    )
    program.add_argument(
        "--rl-device",
        default="cpu",
        choices=("cpu", "cuda", "auto"),
    )
    program.add_argument(
        "--rl-launch-actions",
        action="store_true",
        help="use the B1 policy that also chooses launch slots",
    )
    program.add_argument(
        "--rl-dispatch-actions",
        action="store_true",
        help="use the B2 dispatch-order policy with the baseline allocation",
    )
    program.add_argument("--algorithm", choices=tuple(ALGORITHMS), default=None,
                         help="algorithm identity; " + algorithm_help())
    program.set_defaults(handler=_program_one)

    contingency = sub.add_parser("contingency", help="recommend a new layout from a replay snapshot and unavailable entity IDs")
    contingency_source = contingency.add_mutually_exclusive_group(required=True)
    contingency_source.add_argument("--input", help="standalone layout-input.json snapshot exported from a replay")
    contingency_source.add_argument("--replay-dir", help="successful saved replay bundle directory")
    contingency.add_argument("--control-replay-dir", type=Path,
                             help="saved baseline to verify and retain for an event-free --input snapshot")
    contingency.add_argument("--time", type=float, help="incident time in minutes from scenario start")
    contingency.add_argument("--unavailable-resource", action="append", default=[], metavar="ID", help="fixed/mobile resource entity id; repeatable")
    contingency.add_argument("--unavailable-site", action="append", default=[], metavar="ID", help="unavailable cursite.ssitesID; repeatable")
    contingency.add_argument("--objectives", nargs="+", choices=("min_changes", "min_makespan", "min_transport"), help="objectives in priority order")
    contingency.add_argument("--time-limit", type=float, default=60.0, help="recommendation computation budget in seconds")
    contingency.add_argument("--output-dir", default=".bawooha-docs/特情处置/exports", help="directory for layout input/output and process-planning input JSON")
    contingency.set_defaults(handler=_contingency_one)

    insert = sub.add_parser(
        "insert",
        help="insert an urgent task into an existing plan with least disruption",
    )
    insert.add_argument("--scenario", required=True)
    insert.add_argument(
        "--flights",
        required=True,
        help="JSON file with the new flight objects (mission-input format)",
    )
    insert.add_argument(
        "--freeze",
        type=float,
        default=0.0,
        help="instant the task arrives; movements started before it are frozen",
    )
    insert.add_argument("--max-candidates", type=int, default=12)
    insert.add_argument("--time-budget", type=float, default=180.0)
    insert.add_argument("--output", default=None)
    insert.add_argument(
        "--policy",
        default=None,
        help="contingency slot policy checkpoint; the policy picks the slot",
    )
    insert.set_defaults(handler=_insert_one)

    validate = sub.add_parser("validate", help="validate the static layout only")
    validate.add_argument("--scenario", required=True)
    validate.set_defaults(handler=_validate_one)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except UnsupportedAlgorithmError as error:
        from .algorithms import export_rejection
        directory=getattr(args,'output_dir',None)
        artifact=str(export_rejection(error,directory)) if directory else None
        print(json.dumps(dict(status='UNSUPPORTED',execution=error.execution,error=str(error),artifact=artifact),ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
