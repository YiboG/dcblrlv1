"""Independent time-parameterised collision audit for a saved V2 plan.

This tool is intentionally separate from ``clearance.py``.  It replays the
saved plan at a small time step and, for every movement, checks the moving
footprint (including the tractor for a relocation) against every other
on-deck aircraft at the same instant.  Moving-versus-moving pairs are
therefore covered without assuming that the schedule is serial.

Examples:
    # Saved artifacts (no re-solve)
    py tools/audit_v2_collisions.py --scenario configs/deck_v2_15ac.yaml \
        --allocation output/v2/deck_v2_15ac_allocation.json \
        --plan output/v2/deck_v2_15ac_plan.json \
        --summary output/v2/deck_v2_15ac_summary.json \
        --dt 0.01 --output output/v2/collision_audit_15ac.json

    # Solve on the fly
    py tools/audit_v2_collisions.py --scenario configs/deck_v2_15ac.yaml \
        --two-phase --time-limit 60 --dt 0.01 --output output/v2/audit.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from deck_rl.domain import Pose
from deck_rl_v2.geometry import (
    aircraft_polygon,
    collision_form_for_state,
    deck_polygon,
    island_polygon,
    tow_footprint,
)
from deck_rl_v2.pipeline import solve_scenario
from deck_rl_v2.scenario import load_scenario_v2
from deck_rl_v2.simulator import DeckSimulatorV2, STATE_RELOCATING
from deck_rl_v2.two_phase import solve_two_phase_scenario

from render_v2_artifacts import load_report

_MOVING_STATES = {"recovering", "relocating", "launch_taxi"}


def _footprint(
    scenario, type_name: str, pose: Pose, state: str, wings: str = "folded"
):
    aircraft_type = scenario.aircraft_types[type_name]
    if state == STATE_RELOCATING:
        return tow_footprint(
            aircraft_type,
            pose,
            scenario.tow_collision_radius_m,
            scenario.tow_collision_shape,
            form="folded",
        )
    return aircraft_polygon(
        aircraft_type,
        pose,
        form=collision_form_for_state(
            state, scenario.collision_wings, wings=wings
        ),
    )


def _pose(item) -> Pose | None:
    if item.x is None or item.y is None:
        return None
    return Pose(item.x, item.y, item.heading_deg or 0.0)


def _audit_movement(scenario, simulator, movement, dt_min: float) -> dict:
    samples = 0
    checked = 0
    moving_checked = 0
    best = (math.inf, None, None, None)
    issues: list[str] = []
    steps = max(1, int(math.ceil((movement.end_min - movement.start_min) / dt_min)))
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    movement_type = scenario.aircraft_by_id[movement.aircraft_id].type_name
    for index in range(steps + 1):
        time_min = movement.start_min + min(
            movement.end_min - movement.start_min, index * dt_min
        )
        frame = simulator.frame_at(time_min)
        moving_item = frame.aircraft[movement.aircraft_id]
        pose = _pose(moving_item)
        if pose is None:
            continue
        samples += 1
        footprint = _footprint(
            scenario,
            movement_type,
            pose,
            moving_item.state,
            moving_item.wings,
        )
        if not deck.covers(footprint):
            issues.append(f"{time_min:.3f} min: leaves the deck")
        if island.distance(footprint) < scenario.clearance_m - 1e-6:
            issues.append(
                f"{time_min:.3f} min: island clearance "
                f"{island.distance(footprint):.3f} m"
            )
        for other_id, other_item in frame.aircraft.items():
            if other_id == movement.aircraft_id:
                continue
            other_pose = _pose(other_item)
            if other_pose is None:
                continue
            other_type = scenario.type_name_for(other_id)
            other_footprint = _footprint(
                scenario,
                other_type,
                other_pose,
                other_item.state,
                other_item.wings,
            )
            distance = footprint.distance(other_footprint)
            checked += 1
            if other_item.state in _MOVING_STATES:
                moving_checked += 1
            if distance < best[0]:
                best = (distance, time_min, other_id, other_item.state)
        if best[0] < scenario.clearance_m - 1e-6:
            issues.append(
                f"{best[1]:.3f} min: {best[0]:.3f} m to {best[2]} "
                f"({best[3]}) < {scenario.clearance_m:g} m"
            )
        if issues:
            # One report line is enough for the same movement.
            break
    duration = movement.end_min - movement.start_min
    return {
        "key": f"{movement.kind}:{movement.aircraft_id}",
        "kind": movement.kind,
        "aircraft": movement.aircraft_id,
        "start_min": round(movement.start_min, 4),
        "end_min": round(movement.end_min, 4),
        "duration_min": round(duration, 4),
        "length_m": round(movement.length_m, 4),
        "samples": samples,
        "pair_checks": checked,
        "moving_pair_checks": moving_checked,
        "min_distance_m": None if math.isinf(best[0]) else round(best[0], 6),
        "min_time_min": None if best[1] is None else round(best[1], 4),
        "min_other": best[2],
        "min_other_state": best[3],
        "other_was_moving": best[3] in _MOVING_STATES,
        "issues": issues,
    }


def _overlap_windows(movements) -> list[dict]:
    items = list(movements)
    windows: list[dict] = []
    for index, left in enumerate(items):
        for right in items[index + 1 :]:
            if left.aircraft_id == right.aircraft_id:
                continue
            start = max(left.start_min, right.start_min)
            end = min(left.end_min, right.end_min)
            if end > start + 1e-9:
                windows.append(
                    {
                        "left": f"{left.kind}:{left.aircraft_id}",
                        "right": f"{right.kind}:{right.aircraft_id}",
                        "start_min": round(start, 4),
                        "end_min": round(end, 4),
                        "overlap_min": round(end - start, 4),
                    }
                )
    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--allocation")
    parser.add_argument("--plan")
    parser.add_argument("--summary")
    parser.add_argument("--two-phase", action="store_true")
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.allocation and args.plan:
        report = load_report(
            args.scenario, args.allocation, args.plan, args.summary
        )
    else:
        scenario = load_scenario_v2(args.scenario)
        if args.two_phase:
            report = solve_two_phase_scenario(
                scenario,
                scenario_path=args.scenario,
                time_limit_seconds=args.time_limit,
                seed=args.seed,
            )
        else:
            report = solve_scenario(
                scenario,
                scenario_path=args.scenario,
                time_limit_seconds=args.time_limit,
                seed=args.seed,
            )
    if report.plan is None:
        raise SystemExit(f"no plan: {report.notes}")

    scenario = report.scenario
    simulator = DeckSimulatorV2(report.plan)
    movement_rows = [
        _audit_movement(scenario, simulator, movement, args.dt)
        for movement in report.plan.movements.values()
    ]
    movement_rows.sort(key=lambda row: row["start_min"])
    overlaps = _overlap_windows(report.plan.movements.values())
    violations = [
        item for row in movement_rows for item in row["issues"]
    ]
    finite = [
        row for row in movement_rows if row["min_distance_m"] is not None
    ]
    overall = min(finite, key=lambda row: row["min_distance_m"]) if finite else None
    moving_pairs = [row for row in movement_rows if row["other_was_moving"]]
    payload = {
        "scenario": scenario.name,
        "mode": "saved" if args.allocation and args.plan else (
            "two-phase" if args.two_phase else "single-phase"
        ),
        "makespan_min": report.plan.makespan_min,
        "dt_min": args.dt,
        "movements": len(movement_rows),
        "movement_samples": sum(row["samples"] for row in movement_rows),
        "pair_checks": sum(row["pair_checks"] for row in movement_rows),
        "moving_pair_checks": sum(
            row["moving_pair_checks"] for row in movement_rows
        ),
        "movement_windows_overlap": overlaps,
        "moving_vs_moving_movements": len(moving_pairs),
        "overall_min_m": None if overall is None else overall["min_distance_m"],
        "overall_min_movement": None if overall is None else overall["key"],
        "overall_min_time_min": None if overall is None else overall["min_time_min"],
        "overall_min_other": None if overall is None else overall["min_other"],
        "violations": violations,
        "collision": bool(violations),
        "clearance_ok": report.clearance.ok if report.clearance else None,
        "path_min_m": report.clearance.path_min_m if report.clearance else None,
        "movement_details": movement_rows,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
