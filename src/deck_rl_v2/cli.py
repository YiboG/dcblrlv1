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
from .scenario import load_scenario_v2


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
    report = solve_scenario_file(
        args.scenario,
        time_limit_seconds=args.time_limit,
        seed=args.seed,
        max_repairs=args.repairs,
    )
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
                two_phase=not args.single_phase,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deck_rl_v2",
        description="Finite-slot deck layout allocation and fixed-step path replay.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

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
        help="path to a deck-v2-slot-policy checkpoint",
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
    program.set_defaults(handler=_program_one)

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
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
