"""Single source of truth for user-facing Chinese labels.

Internal identifiers stay English (task keys, state names, slot/runway codes)
so JSON contracts and tests remain stable.  Everything a person reads in the
GUI, the SVG figure, the HTML viewer or the event tables goes through this
module, so one rename cannot leave two different words on screen.
"""

from __future__ import annotations

# Canonical task keys: fuel / disarm / arm / ins.  ``inspection`` is accepted
# only as a legacy alias by the scenario loader; it is never emitted.
TASK_LABELS = {
    "W_FOLD": "折叠机翼",
    "W_UNFOLD": "展开机翼",
    "wing_fold": "折叠机翼",
    "wing_unfold": "展开机翼",
    "fuel": "加油",
    "disarm": "卸弹",
    "arm": "挂弹",
    "ins": "惯导对准",
}
TASK_SHORT_LABELS = {
    "W_FOLD": "折叠",
    "W_UNFOLD": "展开",
    "fuel": "加油",
    "disarm": "卸弹",
    "arm": "挂弹",
    "ins": "惯导",
}
TASK_ORDER = ("fuel", "disarm", "arm", "ins")
TASK_COLORS = {
    "W_FOLD": "#a78bfa",
    "W_UNFOLD": "#34d399",
    "fuel": "#fbbf24",
    "disarm": "#f87171",
    "arm": "#fb923c",
    "ins": "#60a5fa",
}

STATE_LABELS = {
    "folding": "折叠机翼",
    "unfolding": "展开机翼",
    "off_deck": "甲板外",
    "recovering": "回收滑行",
    "landing_approach": "着舰进场",
    "landing_roll": "着舰通道滑行",
    "parked": "停放",
    "support": "保障作业",
    "relocating": "调运中",
    "launch_taxi": "放飞滑行",
    "runway": "到达起飞道",
    "takeoff_roll": "起飞滑跑",
    "climb_out": "爬升离舰",
    "launching": "放飞中",
    "launched": "已放飞",
}

MOVEMENT_LABELS = {
    "recovery": "回收滑行",
    "relocate": "调运",
    "launch": "放飞滑行",
}
STAGE_LABELS = {
    "recovery": "回收",
    "support": "保障",
    "relocation": "调运",
    "launch": "放飞",
}

AIRCRAFT_TYPE_LABELS = {
    "J15": "歼-15",
    "F35C": "F-35C",
    "E2C": "E-2C",
}
ROW_LABELS = {
    "R1": "右舷一排",
    "R2": "右舷二排",
    "BW": "艏部",
    "SP": "艉部/左舷",
    "SQ": "艉部/左舷外侧",
}
RUNWAY_LABELS = {
    "CAT1": "一号起飞道",
    "CAT2": "二号起飞道",
    "CAT3": "三号起飞道",
    "CAT4": "四号起飞道",
}
KEYPOINT_LABELS = {
    "recovery_entry": "回收起点",
    "K_STERN": "艉部通道",
    "K_STERN_LOW": "艉部低通道",
    "K_STERN_HIGH": "艉部高通道",
    "K_WAIST": "舷侧通道",
    "K_ROW_A_END": "右舷排端",
    "K_BOW_CENTER": "艏部中央",
    "K_BOW": "艏部",
    "K_ROW_B_EAST": "艏部东端",
    "K_CAT3": "三号起飞道口",
    "K_CAT4": "四号起飞道口",
}

STATUS_LABELS = {
    "optimal": "最优",
    "feasible": "可行",
    "model_infeasible": "模型不可行",
    "budget_exhausted": "预算耗尽",
    "not_feasible": "不可行",
}
SOLVER_LABELS = {
    "batch-route-cp": "整批回收／保障／顺序放飞",
    "batch_route_rl": "整批强化学习引导搜索",
    "cp-sat-two-phase:OPTIMAL": "CP-SAT 两阶段（最优）",
    "cp-sat-two-phase:FEASIBLE": "CP-SAT 两阶段（可行）",
    "cp-sat-two-phase:INFEASIBLE": "CP-SAT 两阶段（不可行）",
    "cp-sat-two-phase:UNKNOWN": "CP-SAT 两阶段（未知）",
    "cp-sat:OPTIMAL": "CP-SAT（最优）",
    "cp-sat:FEASIBLE": "CP-SAT（可行）",
    "cp-sat:INFEASIBLE": "CP-SAT（不可行）",
    "two-phase-greedy": "两阶段列表调度",
    "two-phase-replay": "两阶段重放",
    "cp-sat": "CP-SAT",
    "greedy": "贪心",
    "replay": "重放",
}

LEGEND_RECOVERY = "回收/停放飞机"
LEGEND_RELOCATION = "调运"
LEGEND_LAUNCH_TAXI = "放飞滑行"
LEGEND_LAUNCH = "放飞"
LEGEND_ISLAND = "舰岛"
LEGEND_TUG = "牵引车"


def task_label(task: str, *, short: bool = False) -> str:
    table = TASK_SHORT_LABELS if short else TASK_LABELS
    return table.get(task, task)


def state_label(state: str) -> str:
    return STATE_LABELS.get(state, state)


def movement_label(kind: str) -> str:
    return MOVEMENT_LABELS.get(kind, kind)


def stage_label(stage: str) -> str:
    return STAGE_LABELS.get(stage, stage)


def aircraft_type_label(type_name: str) -> str:
    return AIRCRAFT_TYPE_LABELS.get(type_name, type_name)


def row_label(row_id: str) -> str:
    return ROW_LABELS.get(row_id, row_id)


def runway_label(runway_id: str | None) -> str:
    if not runway_id:
        return ""
    return RUNWAY_LABELS.get(runway_id, runway_id)


def keypoint_label(keypoint_id: str) -> str:
    return KEYPOINT_LABELS.get(keypoint_id, keypoint_id)


def slot_label(slot_id: str) -> str:
    """Slot ids are codes (R101, BW02); keep them, but expose a friendly form."""

    return slot_id


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status)


def solver_label(solver: str) -> str:
    return SOLVER_LABELS.get(solver, solver)


def outcome_label(feasible: bool) -> str:
    return "可行" if feasible else "不可行"
