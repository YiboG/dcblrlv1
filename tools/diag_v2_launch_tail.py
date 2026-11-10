"""Diagnostic: where does the two-phase launch tail go?

Reports, for a scenario, the launch-phase start (barrier), per-aircraft
relocation/taxi/take-off windows, the chosen catapult, and the makespan when
the movement concurrency limit and the catapult count are varied.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deck_rl_v2.scenario import load_scenario_v2  # noqa: E402
from deck_rl_v2.two_phase import (  # noqa: E402
    build_two_phase_mission,
    greedy_two_phase,
)


def run(scenario_path: str, limit: int | None, runways: int | None) -> None:
    scenario = load_scenario_v2(scenario_path)
    if limit is not None:
        scenario = replace(scenario, max_concurrent_movements=limit)
    if runways is not None:
        scenario = replace(scenario, runways=scenario.runways[:runways])
    allocation = greedy_two_phase(scenario)
    plan = build_two_phase_mission(scenario, allocation)
    if not hasattr(plan, "schedule"):
        print("plan build failed:", plan)
        return
    schedules = plan.schedule.schedules
    launch_rows = [
        row for row in schedules.values() if row.launch_start_min is not None
    ]
    barrier = min(row.launch_move_start_min for row in launch_rows)
    print(
        f"limit={scenario.max_concurrent_movements} runways={len(scenario.runways)} "
        f"greedy={allocation.makespan_min:.2f} replay={plan.makespan_min:.2f} "
        f"launch_window={barrier:.2f}..{plan.makespan_min:.2f} "
        f"({plan.makespan_min - barrier:.2f} min)"
    )
    print(f"  peak concurrency note: {plan.schedule.notes}")
    for row in sorted(launch_rows, key=lambda item: item.launch_move_start_min):
        print(
            f"  {row.aircraft_id:4s} {row.slot_id:5s} -> {row.launch_slot_id:5s} "
            f"{row.runway_id:5s} tow {row.relocation_start_min:6.2f}-"
            f"{row.relocation_end_min:6.2f} taxi {row.launch_move_start_min:6.2f}-"
            f"{row.launch_move_end_min:6.2f} TO {row.launch_start_min:6.2f}-"
            f"{row.launch_end_min:6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="configs/deck_v2_15ac.yaml")
    args = parser.parse_args()
    for limit, runways in ((3, 4), (8, 4), (3, 1), (8, 1)):
        run(args.scenario, limit, runways)


if __name__ == "__main__":
    main()
