"""Re-render a V2 layout SVG and playback page from saved JSON artifacts.

Solving the 15-aircraft scenario takes about a minute; changing the figure or
viewer should not pay that cost again.  This tool rebuilds the in-memory
report objects from the plan/allocation JSON and calls the same writers used
by the pipeline.

Example:
    py tools/render_v2_artifacts.py --scenario configs/deck_v2_15ac.yaml \
        --allocation output/v2/deck_v2_15ac_allocation.json \
        --plan output/v2/deck_v2_15ac_plan.json \
        --summary output/v2/deck_v2_15ac_summary.json \
        --output-dir output/v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deck_rl.domain import Pose
from deck_rl_v2.allocator import AircraftSchedule, AllocationResult, TravelOption
from deck_rl_v2.clearance import ClearanceReport, build_clearance_report
from deck_rl_v2.figure import write_layout_svg
from deck_rl_v2.mission import MissionPlan, PlannedMovement
from deck_rl_v2.path_network import build_takeoff_track
from deck_rl_v2.pipeline import FrameAudit, ScenarioReport
from deck_rl_v2.scenario import load_scenario_v2
from deck_rl_v2.viewer import write_viewer


def _schedule(payload: dict) -> AircraftSchedule:
    return AircraftSchedule(
        aircraft_id=payload["aircraft_id"],
        slot_id=payload["slot_id"],
        runway_id=payload.get("runway_id", ""),
        recovery_start_min=payload["recovery_start_min"],
        recovery_end_min=payload["recovery_end_min"],
        task_starts=dict(payload.get("task_starts") or {}),
        task_ends=dict(payload.get("task_ends") or {}),
        support_end_min=payload["support_end_min"],
        launch_move_start_min=payload.get("launch_move_start_min"),
        launch_move_end_min=payload.get("launch_move_end_min"),
        launch_start_min=payload.get("launch_start_min"),
        launch_end_min=payload.get("launch_end_min"),
        finish_min=payload["finish_min"],
        launch_slot_id=payload.get("launch_slot_id"),
        relocation_start_min=payload.get("relocation_start_min"),
        relocation_end_min=payload.get("relocation_end_min"),
    )


def _movement(payload: dict) -> PlannedMovement:
    return PlannedMovement(
        aircraft_id=payload["aircraft_id"],
        kind=payload["kind"],
        start_min=payload["start_min"],
        end_min=payload["end_min"],
        poses=tuple(Pose(*pose) for pose in payload["poses"]),
        length_m=payload["length_m"],
        node_ids=tuple(payload.get("node_ids") or ()),
        runway_id=payload.get("runway_id"),
    )


def load_report(
    scenario_path: str | Path,
    allocation_path: str | Path,
    plan_path: str | Path,
    summary_path: str | Path | None = None,
) -> ScenarioReport:
    scenario = load_scenario_v2(scenario_path)
    allocation_payload = json.loads(Path(allocation_path).read_text(encoding="utf-8"))
    plan_payload = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    schedules = {
        key: _schedule(value)
        for key, value in plan_payload["schedule"].items()
    }
    travel = {
        aircraft_id: {
            slot_id: TravelOption(
                slot_id=option["slot_id"],
                recovery_min=option["recovery_min"],
                launch_min=option["launch_min"],
                runway_id=option.get("runway_id"),
            )
            for slot_id, option in options.items()
        }
        for aircraft_id, options in allocation_payload.get("travel", {}).items()
    }
    allocation = AllocationResult(
        status=allocation_payload.get("status", "feasible"),
        assignments=dict(allocation_payload.get("assignments") or {}),
        schedules=schedules,
        makespan_min=allocation_payload.get("makespan_min"),
        objective=allocation_payload.get("objective"),
        best_bound=allocation_payload.get("best_bound"),
        solver=allocation_payload.get("solver", "saved"),
        wall_seconds=0.0,
        travel=travel,
        launch_assignments=dict(allocation_payload.get("launch_assignments") or {}),
        notes=tuple(allocation_payload.get("notes") or ()),
    )
    movements = {
        key: _movement(value) for key, value in plan_payload["movements"].items()
    }
    takeoff_tracks = {}
    takeoff_roll_fraction = {}
    for aircraft in scenario.fleet:
        if not aircraft.launch_required:
            continue
        row = schedules[aircraft.id]
        runway = next(
            (item for item in scenario.runways if item.id == row.runway_id),
            None,
        )
        if runway is None:
            continue
        track, fraction = build_takeoff_track(runway)
        takeoff_tracks[aircraft.id] = track
        takeoff_roll_fraction[aircraft.id] = fraction
    plan = MissionPlan(
        scenario=scenario,
        allocation=allocation,
        schedule=allocation,
        movements=movements,
        makespan_min=plan_payload["makespan_min"],
        valid=bool(plan_payload.get("feasible", True)),
        issues=tuple(plan_payload.get("issues") or ()),
        iterations=int(plan_payload.get("iterations", 0)),
        wall_seconds=0.0,
        takeoff_tracks=takeoff_tracks,
        takeoff_roll_fraction=takeoff_roll_fraction,
    )
    clearance = build_clearance_report(scenario, plan)
    feasible = plan.valid and clearance.ok
    if summary_path is not None:
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        feasible = bool(summary.get("feasible", feasible))
    audit_payload = (summary_path and json.loads(
        Path(summary_path).read_text(encoding="utf-8")
    ).get("audit")) or None
    audit = None
    if audit_payload:
        audit = FrameAudit(
            frames=int(audit_payload.get("frames", 0)),
            moved_frames=int(audit_payload.get("moved_frames", 0)),
            min_separation_m=audit_payload.get("min_separation_m"),
            min_separation_time_min=audit_payload.get("min_separation_time_min"),
            final_states=dict(audit_payload.get("final_states") or {}),
            issues=tuple(audit_payload.get("issues") or ()),
        )
    return ScenarioReport(
        scenario_path=str(scenario_path),
        scenario=scenario,
        allocation=allocation,
        plan=plan,
        failure=None,
        audit=audit,
        clearance=clearance,
        forbidden=tuple(tuple(pair) for pair in allocation_payload.get("forbidden", [])),
        attempts=1,
        wall_seconds=0.0,
        notes=(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    report = load_report(
        args.scenario, args.allocation, args.plan, args.summary
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure = None
    if not args.no_figure:
        figure = write_layout_svg(
            report, output_dir / f"{report.scenario.name}_layout.svg"
        )
        print(figure)
    if not args.no_viewer:
        viewer = write_viewer(
            report,
            output_dir / f"{report.scenario.name}_viewer.html",
            svg_path=figure,
            dt_min=args.dt,
        )
        print(viewer)


if __name__ == "__main__":
    main()
