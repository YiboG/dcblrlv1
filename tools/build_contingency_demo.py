"""生成「特情处置演示」结果目录，供 V2 界面“演示 → 特情处置演示”直接打开。

场景：无特情基线所用的同一份输入，令 B07 与 TO_INTERSECTION 两个阵位长期不可用。
做法：整批重规划（batch_cmax_cp）。不是 54 分钟冻结前缀的增量修复，见 ACCEPTANCE.md。

用法（仓库根目录）：
    $env:PYTHONPATH="$PWD\src;$PWD\.venv\Lib\site-packages"
    .\.runtime\python\python.exe -X utf8 -B tools\build_contingency_demo.py

约 10 分钟（CP-SAT 全程求解一次）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".bawooha-docs" / "系统院输入输出" / \
    "layout_input_15ac_scaled80_shuffled-调整回收点-弹射点.json"
WORK = ROOT / ".bawooha-docs" / "experiments" / "demo-54-b07-to" / "artifacts"
INPUT = WORK / "input_sites_unavailable.json"
DEMO = ROOT / "output" / "gui" / "特情演示-B07-TO-不可用"
UNAVAILABLE = ["B07", "TO_INTERSECTION"]


def write_input() -> None:
    payload = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    payload["unAaliSiteID"] = list(UNAVAILABLE)
    payload["unAaliResID"] = []
    payload["curTime"] = ""
    payload.pop("snapshot", None)
    WORK.mkdir(parents=True, exist_ok=True)
    INPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"输入: {INPUT}")


def solve() -> None:
    command = [
        sys.executable, "-X", "utf8", "-B", "-m", "deck_rl_v2", "program",
        "--layout-input", str(INPUT),
        "--algorithm", "batch_cmax_cp",
        "--time-limit", os.environ.get("DECK_DEMO_TIME_LIMIT", "90"),
        "--output-dir", str(DEMO),
    ]
    print("求解:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)
    summary = json.loads(next(DEMO.glob("*_summary.json")).read_text(encoding="utf-8"))
    if not summary.get("feasible"):
        raise SystemExit("求解未给出可行方案，拒绝作为演示结果")
    allocation = json.loads(next(DEMO.glob("*_allocation.json")).read_text(encoding="utf-8"))
    launches = sorted(set(allocation.get("launch_assignments", {}).values()))
    print(f"可行。终点 {summary['plan']['makespan_min']:.2f} 分钟，起飞位 {launches}")
    print(f"演示目录: {DEMO}")


def main() -> int:
    write_input()
    solve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
