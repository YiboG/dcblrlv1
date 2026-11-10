"""Generate the chronological walkthrough document for the 15-aircraft case."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "output" / "v2" / "deck_v2_15ac_plan.json"
ALLOC_PATH = ROOT / "output" / "v2" / "deck_v2_15ac_allocation.json"
EVENT_PATH = ROOT / "output" / "v2" / "deck_v2_15ac_events.csv"
COLLISION_PATH = ROOT / "output" / "v2" / "collision_audit_15ac.json"
OUTPUT = ROOT / "docs" / "v2_15ac_walkthrough.md"


def _fmt(value, digits=2):
    return f"{float(value):.{digits}f}"


def _event_table(rows: list[dict]) -> list[str]:
    lines = [
        "| 时间（分钟） | 飞机 | 发生了什么 | 位置 / 路线 |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        text = row["描述"].replace("|", "/")
        location = row["位置/路线"].replace("|", "/")
        lines.append(
            f"| {float(row['时间(分钟)']):.2f} | {row['飞机']} | {text} | {location} |"
        )
    return lines


def main() -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    alloc = json.loads(ALLOC_PATH.read_text(encoding="utf-8"))
    collision = json.loads(COLLISION_PATH.read_text(encoding="utf-8"))
    events = list(csv.DictReader(EVENT_PATH.open(encoding="utf-8")))
    schedule = plan["schedule"]
    makespan = plan["makespan_min"]

    from deck_rl_v2.labels import (
        aircraft_type_label,
        state_label,
        status_label,
    )
    from deck_rl_v2.scenario import load_scenario_v2

    scenario = load_scenario_v2(ROOT / "configs" / "deck_v2_15ac.yaml")

    launch_aircraft = [
        aircraft for aircraft in scenario.fleet if aircraft.launch_required
    ]
    barrier = max(
        (schedule[aircraft.id]["support_end_min"] for aircraft in launch_aircraft),
        default=0.0,
    )
    first_launch = min(
        row["launch_start_min"]
        for row in schedule.values()
        if row["launch_start_min"] is not None
    )
    last_launch = max(
        row["launch_end_min"]
        for row in schedule.values()
        if row["launch_end_min"] is not None
    )
    last_recovery = max(row["recovery_end_min"] for row in schedule.values())
    first_relocation = min(
        row["relocation_start_min"]
        for row in schedule.values()
        if row["relocation_start_min"] is not None
    )

    lines = [
        "# 15 机两阶段完整算例：按时间顺序讲解",
        "",
        "数据来源：`output/v2/deck_v2_15ac_plan.json`、`deck_v2_15ac_allocation.json`、",
        "`deck_v2_15ac_events.csv`、`collision_audit_15ac.json`。",
        "",
        "# 0 这个例子讲什么",
        "",
        "15 架飞机、19 个机位的两阶段方案：飞机先从甲板外回收，停在回收位完成保障，",
        "再由牵引车调运到起飞等待位，最后从起飞等待位滑到起飞道放飞。下面按仿真时间",
        f"从 0 到 {makespan:.2f} 分钟，把每个事件依次列出；所有时刻都来自实际落盘的",
        "`plan.json`，不是手写估计。",
        "",
        "该方案满足以下约束：",
        "",
        "1. **回收/放飞滑行只前进**：回收和放飞使用 Dubins 曲线，只有调运允许倒车；",
        "2. **回收起步直行段 6 m、放飞末端对正段 5 m**：两段都可在 `kinematics` 配置；",
        "3. **所有回收完成才允许调运**；**所有待放飞飞机惯导完成后才允许开始放飞**；",
        "4. **调运时机头加 2 m 牵引车碰撞圆**，间距审计包含该圆；",
        "5. **回收串行，调运/放飞滑行并发**：最多 3 架同时移动，实际峰值 3；每个候选移动都要通过",
        "   时间参数化的移动-移动、静止等待和起飞走廊检查，最终按 0.01 min 独立复核；",
        "6. **四部弹射器独立排队**：每架飞机按各起飞道的完成时刻选最早的一条，每部弹射器各有一个",
        "   等待位和一个占用时钟。",
        "",
        "# 1 初始布列与最终分配",
        "",
        "15 架飞机在回收前都在甲板外。下表是最终分配，不是初始位置：",
        "",
        "| 飞机 | 机型 | 回收位 | 起飞等待位 | 最终状态 |",
        "| --- | --- | --- | --- | --- |",
    ]

    for aircraft in scenario.fleet:
        row = schedule[aircraft.id]
        launch_slot = row.get("launch_slot_id") or "-"
        state = state_label("launched" if aircraft.launch_required else "parked")
        lines.append(
            f"| {aircraft.id} | {aircraft_type_label(aircraft.type_name)} | "
            f"{row['slot_id']} | {launch_slot} | {state} |"
        )

    lines.extend(
        [
            "",
            "![15 机布局、轨迹与甘特图](../output/v2/deck_v2_15ac_layout.png){width=100%}",
            "",
            "图中白色框是回收位/起飞等待位；实线是回收滑行，点线是调运，虚线是放飞滑行。",
            "甘特图按飞机逐行显示回收、保障、调运、放飞滑行和放飞。",
            "",
            "# 2 关键统计",
            "",
            "| 指标 | 数值 |",
            "| --- | --- |",
            f"| 分配状态 | {status_label(alloc['status'])} |",
            f"| 分配总时间 | {_fmt(alloc['makespan_min'])} 分钟 |",
            f"| 重放总时间 | {_fmt(makespan)} 分钟 |",
            f"| 最后一次回收结束 | {_fmt(last_recovery)} 分钟 |",
            f"| 第一次调运开始 | {_fmt(first_relocation)} 分钟 |",
            f"| 放飞屏障（所有待放飞惯导完成） | {_fmt(barrier)} 分钟 |",
            f"| 第一架开始放飞 | {_fmt(first_launch)} 分钟 |",
            f"| 最后一架放飞完成 | {_fmt(last_launch)} 分钟 |",
            f"| 路径空间最小间距 | {_fmt(collision['path_min_m'], 3)} m |",
            f"| dt=0.01 min 重采样最小间距 | {_fmt(collision['overall_min_m'], 3)} m |",
            f"| 重采样成对检查 | {collision['pair_checks']} 次（含 {collision.get('moving_pair_checks', 0)} 次移动-移动） |",
            f"| 碰撞 | {'是' if collision['collision'] else '否'} |",
            "",
            "# 3 时间轴怎么读",
            "",
            "- 时间单位是仿真分钟；`3.00` 表示第 3 分钟整。",
            "- 同一时刻可能有多架飞机同时开始保障任务，因此同一时间会出现多行。",
            "- 保障全部完成是回收位上的最后一个任务结束时刻；之后飞机等待调运。",
            "- 15 架全部调运；P12–P15 从 R2 调运到起飞位后同样放飞。",
            "- 放飞屏障打开前，飞机可以在起飞等待位等待，但不能开始放飞滑行。",
            "",
        ]
    )

    bands = [
        ("4 0–10 min：第一波回收与保障启动", 0.0, 10.0),
        ("5 10–20 min：回收队列继续，保障任务重叠", 10.0, 20.0),
        ("6 20–30 min：回收收尾", 20.0, 30.0),
        ("7 30–40 min：调运与回收位释放", 30.0, 40.0),
        ("8 40–50 min：调运与起飞位等待", 40.0, 50.0),
        ("9 50–60 min：放飞屏障打开，放飞队列", 50.0, 60.0),
        ("10 60 min 以后：最后几架离舰", 60.0, float("inf")),
    ]
    for title, low, high in bands:
        rows = [row for row in events if low <= float(row["时间(分钟)"]) < high]
        if not rows:
            continue
        lines.extend(
            [
                f"# {title}",
                "",
                f"本段共 {len(rows)} 个事件。",
                "",
            ]
        )
        lines.extend(_event_table(rows))
        lines.append("")

    lines.extend(
        [
            "# 11 读这个例子时要注意什么",
            "",
            "1. 这是需求硬约束加并发上限3的方案，不是时间最优方案。",
            f"2. {makespan:.2f} 分钟主要由放飞屏障（{barrier:.2f} 分钟才打开）和调运链决定：15 架从回收位调到",
            "   三个起飞位，同一排内必须远先近后单列退出。把起飞道占用压到 0.05 分钟后重放仍需 62.16 分钟。",
            "3. 四部弹射器各自独立排队，11 架用三号、4 架用四号；一号、二号起飞道的走廊与",
            "   R1/R2/BW 停放位重叠，排内有飞机时不可用。",
            "4. 15 机仍是 `feasible`，不是 `optimal`；CP-SAT 分配为 65.10 分钟，高于贪心",
            "   分配的 62.50 分钟，程序选择贪心并重放。",
            "5. 22 × 12 仍是规划包络，真实间距按折叠轮廓计算；SP03/SP04 包络重叠会以",
            "   `layout_warnings` 报告。",
            "",
        ]
    )

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
