"""Build a chronological event list for any saved V2 plan.

Generalises ``build_v2_15ac_walkthrough.py``: the plan, allocation and scenario
paths are arguments, so the same event vocabulary is used for every fleet size.

Example:
    py tools/build_v2_events.py --scenario configs/deck_v2_4ac.yaml \
        --plan output/v2/deck_v2_4ac_plan.json \
        --out output/v2/deck_v2_4ac_events.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from deck_rl_v2.scenario import load_scenario_v2

TASK_LABELS = {"fuel": "加油", "disarm": "卸弹", "arm": "挂弹", "ins": "惯导对准"}
TASK_RESOURCE = {"fuel": "加油组", "arm": "武器组", "disarm": "武器组", "ins": "惯导组"}
RUNWAY_LABELS = {
    "CAT1": "一号起飞道",
    "CAT2": "二号起飞道",
    "CAT3": "三号起飞道",
    "CAT4": "四号起飞道",
}
PRIORITY = {
    "initial": -1,
    "recovery_start": 0,
    "recovery_end": 1,
    "task_start": 2,
    "task_end": 3,
    "support_end": 4,
    "relocation_start": 5,
    "relocation_end": 6,
    "launch_move_start": 7,
    "launch_move_end": 8,
    "launch_start": 9,
    "climb_out_start": 10,
    "launch_end": 11,
}


def build_events(scenario, plan: dict) -> list[dict]:
    movements = plan["movements"]
    schedule = plan["schedule"]
    events: list[dict] = []

    def add(time_min, aircraft, kind, text, location=""):
        events.append(
            {
                "time": round(float(time_min), 4),
                "aircraft": aircraft,
                "kind": kind,
                "text": text,
                "location": location,
                "priority": PRIORITY[kind],
            }
        )

    for aircraft_id in sorted(schedule):
        row = schedule[aircraft_id]
        recovery_slot = row["slot_id"]
        launch_slot = row.get("launch_slot_id")
        recovery = movements[f"recovery:{aircraft_id}"]
        add(
            row["recovery_start_min"],
            aircraft_id,
            "recovery_start",
            f"开始回收滑行，{recovery['length_m']:.1f}米，预计{recovery['duration_min']:.2f}分钟",
            f"回收起点至{recovery_slot}",
        )
        add(
            row["recovery_end_min"],
            aircraft_id,
            "recovery_end",
            "到达回收位，开始原位保障",
            recovery_slot,
        )
        for task, start in row["task_starts"].items():
            add(
                start,
                aircraft_id,
                "task_start",
                f"开始{TASK_LABELS.get(task, task)}",
                recovery_slot,
            )
            add(
                row["task_ends"][task],
                aircraft_id,
                "task_end",
                f"完成{TASK_LABELS.get(task, task)}",
                recovery_slot,
            )
        add(
            row["support_end_min"],
            aircraft_id,
            "support_end",
            "保障全部完成" if launch_slot else "保障全部完成，留在回收位",
            recovery_slot,
        )
        if not launch_slot:
            continue
        relocation = movements[f"relocate:{aircraft_id}"]
        launch = movements[f"launch:{aircraft_id}"]
        runway_label = RUNWAY_LABELS.get(row["runway_id"], row["runway_id"])
        add(
            row["relocation_start_min"],
            aircraft_id,
            "relocation_start",
            f"开始调运，{relocation['length_m']:.1f}米，预计{relocation['duration_min']:.2f}分钟",
            f"{recovery_slot}至{launch_slot}",
        )
        add(
            row["relocation_end_min"],
            aircraft_id,
            "relocation_end",
            "到达起飞等待位，等待放飞",
            launch_slot,
        )
        add(
            row["launch_move_start_min"],
            aircraft_id,
            "launch_move_start",
            f"开始放飞滑行，{launch['length_m']:.1f}米，预计{launch['duration_min']:.2f}分钟",
            f"{launch_slot}至{runway_label}",
        )
        add(
            row["launch_move_end_min"],
            aircraft_id,
            "launch_move_end",
            "到达起飞道口，等待放飞",
            runway_label,
        )
        occupancy = row["launch_end_min"] - row["launch_start_min"]
        runway = next(
            item for item in scenario.runways if item.id == row["runway_id"]
        )
        total = runway.takeoff_roll_m + runway.climb_out_m
        roll_fraction = runway.takeoff_roll_m / total if total > 0 else 1.0
        add(
            row["launch_start_min"],
            aircraft_id,
            "launch_start",
            f"开始起飞滑跑，起飞道占用{occupancy:.2f}分钟",
            runway_label,
        )
        add(
            row["launch_start_min"] + occupancy * roll_fraction,
            aircraft_id,
            "climb_out_start",
            f"开始爬升离舰，滑跑{runway.takeoff_roll_m:.0f}米、爬升{runway.climb_out_m:.0f}米",
            runway_label,
        )
        add(
            row["launch_end_min"],
            aircraft_id,
            "launch_end",
            "放飞完成，离舰",
            runway_label,
        )

    events.append(
        {
            "time": 0.0,
            "aircraft": "-",
            "kind": "initial",
            "text": "初始状态：所有飞机在甲板外，等待回收",
            "location": "-",
            "priority": -1,
        }
    )
    events.sort(key=lambda item: (item["time"], item["priority"], item["aircraft"]))
    return events


def write_markdown(events: list[dict], path: Path, title: str) -> None:
    lines = [f"# {title}", "", "| 时间 | 飞机 | 事件 | 位置或路线 |", "| --- | --- | --- | --- |"]
    for item in events:
        lines.append(
            "| {time:.2f} | {aircraft} | {text} | {location} |".format(**item)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{path} ({len(events)} events)")


def write_csv(events: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["时间(分钟)", "飞机", "事件", "描述", "位置/路线"])
        for item in events:
            writer.writerow(
                [
                    f"{item['time']:.2f}",
                    item["aircraft"],
                    item["kind"],
                    item["text"],
                    item["location"],
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", required=True, help="markdown output path")
    parser.add_argument("--csv", default=None, help="optional csv output path")
    parser.add_argument("--title", default="逐事件清单")
    args = parser.parse_args()
    scenario = load_scenario_v2(args.scenario)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    events = build_events(scenario, plan)
    write_markdown(events, Path(args.out), args.title)
    if args.csv:
        write_csv(events, Path(args.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
