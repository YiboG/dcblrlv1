"""特情事件模型（P0-1）：载体、角色、时点、合成与跨界处置。

对应《局部重调度问题定义（修订草案 v3）》§2、§2.4、§2.5。本模块只做**判定**，
不做求解：它把"注入的特情"变成可查询的能力边界，并把"跨越 tₑ 的动作"按
§2.4 的跨界表判成一种处置。求解器拿到的是判定结果，不是原始事件。

设计要点（每条都能追到定义原文）
--------------------------------
1. 三类载体，不是三类"故障类型"（§2.1）：资源 / 位置 / 时间。
2. 位置失效按角色禁用（§2.2），四角色：停留、作业、通行、起飞。
   - 未声明角色按"只禁用作业"处理，这是业务确认的有效缺省，不是输入错误；
   - 声明了该位不承担的角色 = 无效声明，事件对该角色无作用，须提示；
   - 声明空集合 = 输入错误，拒绝。
3. 时点：t₀ ≤ tₑ，临时事件 t_r > tₑ，边界统一左闭右开 `[s, e)`（§2.4）。
4. 合成：资源的实例区间取并集；位置的角色区间取并集；时间界限按
   （对象, 动作, 边界类型, 方向）取 max 下界 / min 上界。
5. 跨界处置（§2.4 的六行表）：资源立即截断、停留不强制迁出、作业立即停并
   转出剩余量、通行允许到达既定目标、起飞允许完成已进入流程者、时间不约束
   已开始者。剩余量缺失一律判"未得结论"，不得当作零或当作已知。

关于两处实现期澄清（定义未逐字写明，由其它条款必然推出，见 §2.4 注）
-------------------------------------------------------------------
A. **时间界限的覆盖**：§2.3 的覆盖表写明"完成上界覆盖尚未完成者，含正在执行
   者"，因此 §2.4 表末行"已开始的动作不受新界限约束"只能理解为**针对开始
   下界**。本模块对两者分别实现：
   - 开始下界：只约束尚未开始者；
   - 完成上界：约束尚未完成者，**含在制**。
B. **通行角色的例外**：§2.2 同时规定"停留：不强制迁出"和"通行：路径不得穿越"。
   若一个对象正停在该位上，则它离开时必然要穿过该位边界；若"禁止通行"连
   出发/到达都禁止，两条规定互相矛盾。因此通行禁用只约束**经此通过**（起点
   与终点都不是该位），不约束该位上对象的出发或到达。这是两条规定并存的最小
   一致读法，不是新增口径。

左上角约定：本模块所有时刻单位与输入一致（分钟），不引入绝对时间原点。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

INF = math.inf


# ---------------------------------------------------------------------------
# 角色与缺省
# ---------------------------------------------------------------------------


class SiteRole(str, Enum):
    """阵位可承担的角色（§2.2）。"""

    PARKING = "parking"  # 停留：对象可停放在此
    WORK = "work"  # 作业：可在此执行任务
    PASSAGE = "passage"  # 通行：其他对象或牵引车可经此通过
    LAUNCH = "launch"  # 起飞：可在此放飞


ROLE_LABELS: dict[SiteRole, str] = {
    SiteRole.PARKING: "停留",
    SiteRole.WORK: "作业",
    SiteRole.PASSAGE: "通行",
    SiteRole.LAUNCH: "起飞",
}

# §2.2 规则 2：未声明角色时按"只禁用作业"处理。
DEFAULT_ROLES: frozenset[SiteRole] = frozenset({SiteRole.WORK})

# §2.1 载体。
CARRIER_RESOURCE = "resource"
CARRIER_SITE = "site"
CARRIER_TIME = "time"


class EventError(ValueError):
    """事件输入不合法（拒绝并报错，不得静默降级）。"""


# ---------------------------------------------------------------------------
# 区间工具：半开区间 [start, end)，end 为 INF 表示永久
# ---------------------------------------------------------------------------

Interval = tuple[float, float]


def merge_intervals(items: Iterable[Interval]) -> tuple[Interval, ...]:
    """合并并去重区间集合；相接或重叠的一律合并。"""

    ordered = sorted(((float(s), float(e)) for s, e in items), key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = []
    for start, end in ordered:
        if end < start:
            raise EventError(f"区间端点非法：[{start}, {end})")
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return tuple((s, e) for s, e in merged)


def interval_contains(intervals: Sequence[Interval], t: float) -> bool:
    """t 是否落在任一区间内（左闭右开）。"""

    for start, end in intervals:
        if start <= t < end:
            return True
    return False


def interval_touches(intervals: Sequence[Interval], start: float, end: float) -> bool:
    """[start, end) 是否与任一区间相交。"""

    for lo, hi in intervals:
        if lo < end and start < hi:
            return True
    return False


# ---------------------------------------------------------------------------
# 事件
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """特情事件公共部分：生效时刻、解除时刻、证据（§2.1）。"""

    t_e: float
    t_r: float | None
    evidence: str
    carrier: str = ""

    def __post_init__(self) -> None:
        te = _as_number(self.t_e, "t_e")
        if te < 0:
            raise EventError(f"t_e 不能为负：{te}")
        if self.t_r is not None:
            tr = _as_number(self.t_r, "t_r")
            if tr <= te:
                raise EventError(
                    f"临时事件必须满足 t_r > t_e（t_e={te}, t_r={tr}）；"
                    "永久事件请置 t_r=None"
                )
        if not str(self.evidence or "").strip():
            raise EventError("证据（evidence）是必填项，不得留空")

    # -- 生命周期 ---------------------------------------------------------

    @property
    def permanent(self) -> bool:
        return self.t_r is None

    def covers(self, t: float) -> bool:
        """事件在 t 时刻是否生效（左闭右开）。"""

        if t < self.t_e:
            return False
        return self.permanent or t < float(self.t_r)  # type: ignore[arg-type]

    def window(self) -> Interval:
        return (float(self.t_e), INF if self.permanent else float(self.t_r))  # type: ignore[arg-type]

    # -- 展示 -------------------------------------------------------------

    def describe(self) -> str:
        span = f"{self.t_e:g} 起永久" if self.permanent else f"{self.t_e:g}～{self.t_r:g}"  # type: ignore[arg-type]
        return f"{self._subject()}（{span}）"


@dataclass(frozen=True)
class ResourceFailure(Event):
    """资源实例失效：该实例自 tₑ 起不可占用（§2.1）。"""

    resource_id: str = ""
    carrier: str = CARRIER_RESOURCE

    def __post_init__(self) -> None:
        super().__post_init__()
        if not str(self.resource_id or "").strip():
            raise EventError("资源事件必须指明 resource_id")

    def _subject(self) -> str:
        return f"资源 {self.resource_id} 失效"


@dataclass(frozen=True)
class SiteFailure(Event):
    """位置失效：该阵位的**指定角色**自 tₑ 起不可使用（§2.2）。"""

    site_id: str = ""
    # None 表示注入时未声明角色，按 DEFAULT_ROLES 处理并给出提示；
    # 空集合表示显式声明为空，属输入错误。
    roles: frozenset[SiteRole] | None = None
    carrier: str = CARRIER_SITE

    def __post_init__(self) -> None:
        super().__post_init__()
        if not str(self.site_id or "").strip():
            raise EventError("位置事件必须指明 site_id")
        if self.roles is not None:
            if not self.roles:
                raise EventError(
                    f"位置事件 {self.site_id} 声明的角色集合为空：事件无任何作用；"
                    "若要表达“未声明”，请置 roles=None"
                )
            unknown = [r for r in self.roles if not isinstance(r, SiteRole)]
            if unknown:
                raise EventError(f"位置事件 {self.site_id} 含未知角色：{unknown!r}")

    @property
    def declared(self) -> bool:
        return self.roles is not None

    def effective_roles(self) -> frozenset[SiteRole]:
        """按缺省口径解析出的生效角色集合。"""

        return DEFAULT_ROLES if self.roles is None else frozenset(self.roles)

    def _subject(self) -> str:
        if self.roles is None:
            label = "未声明角色（缺省：作业）"
        else:
            label = "、".join(ROLE_LABELS[r] for r in sorted(self.roles, key=_role_order))
        return f"阵位 {self.site_id} 失效[{label}]"


class BoundaryType(str, Enum):
    """时间界限施加在动作的哪一端（§2.3）。"""

    START = "start"  # 开始
    FINISH = "finish"  # 完成


class BoundDirection(str, Enum):
    """下界＝加界（不早于）；上界＝加界（不晚于）。解界另立，见 §2.3。"""

    LOWER = "lower"
    UPPER = "upper"


@dataclass(frozen=True)
class TimeBound(Event):
    """时间事件：对指定动作施加时间下界/上界（§2.3）。

    对象与动作集合是**注入时固定的**（§2.3），不随后续候选重新解释；
    因此调用方须把"全批"展开成具体集合后再注入。
    """

    objects: frozenset[str] = frozenset()
    actions: frozenset[str] = frozenset()
    boundary: BoundaryType = BoundaryType.START
    direction: BoundDirection = BoundDirection.LOWER
    bound_min: float = 0.0
    carrier: str = CARRIER_TIME

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.objects:
            raise EventError("时间事件的对象范围为空；注入时须展开为具体集合")
        if not self.actions:
            raise EventError("时间事件的动作范围为空；注入时须展开为具体集合")
        if not isinstance(self.boundary, BoundaryType):
            raise EventError(f"未知边界类型：{self.boundary!r}")
        if not isinstance(self.direction, BoundDirection):
            raise EventError(f"未知方向：{self.direction!r}")
        _as_number(self.bound_min, "bound_min")

    @property
    def key(self) -> tuple[BoundaryType, BoundDirection]:
        return (self.boundary, self.direction)

    def _subject(self) -> str:
        arrow = "不早于" if self.direction is BoundDirection.LOWER else "不晚于"
        what = "开始" if self.boundary is BoundaryType.START else "完成"
        return (
            f"时间界：{len(self.objects)} 个对象 × {len(self.actions)} 个动作 "
            f"{what}{arrow} {self.bound_min:g}"
        )


def _role_order(role: SiteRole) -> int:
    return list(SiteRole).index(role)


def _as_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise EventError(f"{label} 必须是数值：{value!r}") from None
    if not math.isfinite(number):
        raise EventError(f"{label} 必须是有限数值：{value!r}")
    return number


# ---------------------------------------------------------------------------
# 阵位角色：从输入 JSON 派生（只读，不改输入）
# ---------------------------------------------------------------------------


def derive_site_capabilities(base_data: Mapping[str, Any]) -> dict[str, frozenset[SiteRole]]:
    """从 `baseData` 派生每个阵位实际承担的角色。

    派生规则（与 `layout_input.py` 的 roles 推导同源，但只取本模块需要的四项）：

    - 停留：`bcanMoor` 为真；
    - 作业：被至少一个**非** `R_TO` 的固定资源覆盖（`fixres[*].zwids`）；
    - 通行：位于甲板上（`boutDeck` 非真）；
    - 起飞：`bIsToSite` 为真**且**被 `R_TO` 覆盖。

    注意 `bIsToSite` 与"能不能起飞"不是一回事：起飞还要求对准资源，两者都满足
    才记为承担起飞角色，避免把"名义起飞位"当成可用起飞位。
    """

    sites = base_data.get("cursite") or []
    fixed = base_data.get("fixres") or []

    covered: dict[str, set[str]] = {}
    for resource in fixed:
        rtype = str(resource.get("type") or "")
        for sid in resource.get("zwids") or ():
            covered.setdefault(str(sid), set()).add(rtype)

    capabilities: dict[str, frozenset[SiteRole]] = {}
    for site in sites:
        if not isinstance(site, Mapping):
            raise EventError("baseData.cursite 的每一项必须是对象")
        sid = str(site.get("ssitesID") or site.get("ssitesid") or site.get("id") or "").strip()
        if not sid:
            raise EventError("baseData.cursite 含无法识别 id 的阵位")
        kinds = covered.get(sid, set())
        roles: set[SiteRole] = set()
        if site.get("bcanMoor"):
            roles.add(SiteRole.PARKING)
        if any(kind != "R_TO" for kind in kinds):
            roles.add(SiteRole.WORK)
        if not site.get("boutDeck"):
            roles.add(SiteRole.PASSAGE)
        if site.get("bIsToSite") and "R_TO" in kinds:
            roles.add(SiteRole.LAUNCH)
        capabilities[sid] = frozenset(roles)
    return capabilities


# ---------------------------------------------------------------------------
# 合成后的能力边界
# ---------------------------------------------------------------------------


def effective_site_roles(
    event: "SiteFailure",
    capabilities: Mapping[str, frozenset[SiteRole]] | None = None,
) -> frozenset[SiteRole]:
    """事件在某阵位上**真正生效**的角色集合。

    §2.2 规则 3：声明了该位不承担的角色属无效声明。合成与跨界判定必须用同一个
    结果，否则会出现"边界表说没禁、跨界表说有禁"的两套口径。
    """

    roles = event.effective_roles()
    if capabilities is None:
        return roles
    sid = str(event.site_id)
    if sid not in capabilities:
        raise EventError(f"未知阵位：{sid}")
    return frozenset(roles & capabilities[sid])


@dataclass(frozen=True)
class CapabilityLimits:
    """多个事件合成后的能力边界（可重复查询，带提示与证据）。"""

    site_roles: Mapping[str, Mapping[SiteRole, tuple[Interval, ...]]] = field(
        default_factory=dict
    )
    resources: Mapping[str, tuple[Interval, ...]] = field(default_factory=dict)
    time_bounds: Mapping[tuple[str, str, BoundaryType, BoundDirection], float] = field(
        default_factory=dict
    )
    # 每条时间界限的来源证据（§7：每种结论都要能追到证据）
    time_bound_evidence: Mapping[
        tuple[str, str, BoundaryType, BoundDirection], tuple[str, ...]
    ] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    events: tuple[Event, ...] = ()

    # -- 查询：资源 -------------------------------------------------------

    def resource_available(self, resource_id: str, t: float) -> bool:
        return not interval_contains(self.resources.get(resource_id, ()), t)

    def resource_windows(self, resource_id: str) -> tuple[Interval, ...]:
        return tuple(self.resources.get(resource_id, ()))

    # -- 查询：位置角色 ---------------------------------------------------

    def disabled_roles(self, site_id: str) -> frozenset[SiteRole]:
        return frozenset(self.site_roles.get(site_id, {}))

    def role_disabled(self, site_id: str, role: SiteRole, t: float) -> bool:
        windows = self.site_roles.get(site_id, {}).get(role, ())
        return interval_contains(windows, t)

    def role_available(self, site_id: str, role: SiteRole, t: float) -> bool:
        return not self.role_disabled(site_id, role, t)

    def role_windows(self, site_id: str, role: SiteRole) -> tuple[Interval, ...]:
        return tuple(self.site_roles.get(site_id, {}).get(role, ()))

    # -- 查询：时间界限 ---------------------------------------------------

    def bound_for(
        self,
        object_id: str,
        action_id: str,
        boundary: BoundaryType,
        direction: BoundDirection,
    ) -> float | None:
        return self.time_bounds.get((object_id, action_id, boundary, direction))

    def bound_evidence(
        self,
        object_id: str,
        action_id: str,
        boundary: BoundaryType,
        direction: BoundDirection,
    ) -> tuple[str, ...]:
        return self.time_bound_evidence.get(
            (object_id, action_id, boundary, direction), ()
        )

    # -- 展示 -------------------------------------------------------------

    def describe(self) -> tuple[str, ...]:
        """人读清单：失效事件与放开项分栏的前提是先分栏列示事件。"""

        lines: list[str] = []
        for event in self.events:
            lines.append(f"失效事件：{event.describe()}；证据：{event.evidence}")
        for site_id in sorted(self.site_roles):
            for role, windows in sorted(
                self.site_roles[site_id].items(), key=lambda kv: _role_order(kv[0])
            ):
                for start, end in windows:
                    span = f"{start:g} 起永久" if end == INF else f"{start:g}～{end:g}"
                    lines.append(f"位置禁用：{site_id} 的「{ROLE_LABELS[role]}」{span}")
        for resource_id in sorted(self.resources):
            for start, end in self.resources[resource_id]:
                span = f"{start:g} 起永久" if end == INF else f"{start:g}～{end:g}"
                lines.append(f"资源不可用：{resource_id} {span}")
        for (obj, action, boundary, direction), bound in sorted(
            self.time_bounds.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2].value, kv[0][3].value)
        ):
            arrow = "不早于" if direction is BoundDirection.LOWER else "不晚于"
            what = "开始" if boundary is BoundaryType.START else "完成"
            evidence_items = self.time_bound_evidence.get(
                (obj, action, boundary, direction), ()
            )
            suffix = f"；证据：{'；'.join(evidence_items)}" if evidence_items else ""
            lines.append(f"时间界：{obj}/{action} {what}{arrow} {bound:g}{suffix}")
        lines.extend(f"提示：{text}" for text in self.notes)
        lines.extend(f"警告：{text}" for text in self.warnings)
        return tuple(lines)


def compose_events(
    events: Iterable[Event],
    *,
    capabilities: Mapping[str, frozenset[SiteRole]] | None = None,
    t0: float | None = None,
    object_ids: Iterable[str] | None = None,
    action_ids: Iterable[str] | None = None,
    resource_ids: Iterable[str] | None = None,
) -> CapabilityLimits:
    """把若干事件合成为一份能力边界。

    合成规则：
    - 资源：同一实例的不可用区间取并集；
    - 位置：同一（阵位, 角色）的禁用区间取并集，角色集合本身取并集；
    - 时间：按（对象, 动作, 边界类型, 方向）取 max 下界 / min 上界。

    `capabilities` 在出现位置事件时是必需的，否则无法执行 §2.2 规则 3 的
    "声明了该位不承担的角色"校验。
    """

    items = tuple(events)
    if t0 is not None:
        base = _as_number(t0, "t0")
        for event in items:
            if float(event.t_e) < base:
                raise EventError(
                    f"t_e 必须 ≥ t₀：事件 {event.describe()} 的 t_e={event.t_e:g} < t₀={base:g}"
                )

    known_objects = None if object_ids is None else {str(x) for x in object_ids}
    known_actions = None if action_ids is None else {str(x) for x in action_ids}
    known_resources = None if resource_ids is None else {str(x) for x in resource_ids}

    site_roles: dict[str, dict[SiteRole, list[Interval]]] = {}
    resources: dict[str, list[Interval]] = {}
    time_bounds: dict[tuple[str, str, BoundaryType, BoundDirection], float] = {}
    time_evidence: dict[tuple[str, str, BoundaryType, BoundDirection], list[str]] = {}
    notes: list[str] = []
    warnings: list[str] = []

    has_site_event = any(isinstance(event, SiteFailure) for event in items)
    if has_site_event and capabilities is None:
        raise EventError(
            "存在位置事件时必须提供 capabilities（阵位角色表），"
            "否则无法校验角色声明是否有效；可用 derive_site_capabilities(baseData) 得到"
        )

    for event in items:
        if isinstance(event, ResourceFailure):
            rid = str(event.resource_id)
            if known_resources is not None and rid not in known_resources:
                raise EventError(f"未知资源实例：{rid}")
            resources.setdefault(rid, []).append(event.window())
            continue

        if isinstance(event, SiteFailure):
            sid = str(event.site_id)
            assert capabilities is not None  # 已在上方校验
            if sid not in capabilities:
                raise EventError(f"未知阵位：{sid}")
            actual = capabilities[sid]
            roles = event.effective_roles()
            if not event.declared:
                notes.append(
                    f"事件 {event.describe()} 未声明角色，按缺省口径仅禁用「作业」"
                )
            ineffective = frozenset(roles - actual)
            if ineffective:
                labels = "、".join(ROLE_LABELS[r] for r in sorted(ineffective, key=_role_order))
                carrier = "、".join(ROLE_LABELS[r] for r in sorted(actual, key=_role_order)) or "无"
                warnings.append(
                    f"阵位 {sid} 不承担角色「{labels}」，该部分声明无效；"
                    f"该位实际承担：{carrier}"
                )
            effective = effective_site_roles(event, capabilities)
            if not effective:
                warnings.append(
                    f"事件 {event.describe()} 对目标阵位无实际作用（全部声明角色均不被承担）"
                )
            for role in effective:
                site_roles.setdefault(sid, {}).setdefault(role, []).append(event.window())
            continue

        if isinstance(event, TimeBound):
            for obj in sorted(str(x) for x in event.objects):
                if known_objects is not None and obj not in known_objects:
                    raise EventError(f"时间事件含未知对象：{obj}")
                for action in sorted(str(x) for x in event.actions):
                    if known_actions is not None and action not in known_actions:
                        raise EventError(f"时间事件含未知动作：{action}")
                    key = (obj, action, event.boundary, event.direction)
                    bound = float(event.bound_min)
                    previous = time_bounds.get(key)
                    if previous is not None:
                        tighter = (
                            max(previous, bound)
                            if event.direction is BoundDirection.LOWER
                            else min(previous, bound)
                        )
                        if tighter != previous:
                            notes.append(
                                f"时间界 {obj}/{action} 存在多条声明，"
                                f"按{'最大下界' if event.direction is BoundDirection.LOWER else '最小上界'}"
                                f"取 {tighter:g}（原 {previous:g}）"
                            )
                        bound = tighter
                    time_bounds[key] = bound
                    time_evidence.setdefault(key, []).append(str(event.evidence))
            continue

        raise EventError(f"未知事件类型：{type(event).__name__}")

    frozen_sites = {
        sid: {role: merge_intervals(windows) for role, windows in roles.items()}
        for sid, roles in site_roles.items()
    }
    frozen_resources = {rid: merge_intervals(windows) for rid, windows in resources.items()}

    return CapabilityLimits(
        site_roles=frozen_sites,
        resources=frozen_resources,
        time_bounds=time_bounds,
        time_bound_evidence={key: tuple(value) for key, value in time_evidence.items()},
        notes=tuple(notes),
        warnings=tuple(warnings),
        events=items,
    )


# ---------------------------------------------------------------------------
# 动作事实（§3：事实、预测、限制不得混写）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionFacts:
    """一个动作在快照/计划中的已知事实。

    事实与预测分开存放，避免 §3.3 的典型错误（把"原计划做到几点"当成"已做到
    几点"）：

    - 事实：`actual_start` / `actual_end` / `started_verified` / `completed_verified`；
    - 预测：`planned_start` / `planned_end`；
    - tₑ 上报值：`remaining_min`（现有实现由 `TODotime` 承载）。
    """

    action_id: str
    job_id: str | None = None
    # 动作所属对象（飞机 ID）。时间事件按对象范围生效，缺失即无法判定归属。
    object_id: str | None = None
    role: SiteRole | None = None
    # 动作发生/被穿越的阵位。通行动作填"被穿越的那个阵位"。
    site_id: str | None = None
    resource_ids: tuple[str, ...] = ()
    actual_start: float | None = None
    actual_end: float | None = None
    planned_start: float | None = None
    planned_end: float | None = None
    started_verified: bool = False
    completed_verified: bool = False
    remaining_min: float | None = None
    # 通行角色专用：起点与终点用于判定"经此通过"还是"从此出发/到达"。
    origin_site_id: str | None = None
    destination_site_id: str | None = None

    def occupies(self, site_id: str) -> bool:
        return self.site_id is not None and str(self.site_id) == str(site_id)


class Timing(str, Enum):
    """动作相对 tₑ 的位置。UNKNOWN 是四态里的"未知"，不是"未开始"。"""

    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"
    NOT_STARTED = "not_started"
    UNKNOWN = "unknown"


def timing_at(action: ActionFacts, t_e: float) -> tuple[Timing, str]:
    """判定动作在 tₑ 时刻的状态，并给出依据。

    左闭右开 `[s, e)`：恰在 tₑ 结束的动作视为已完成（前提是实况已核实），
    恰在 tₑ 开始的动作视为未开始——因此"未开始"的判定用 `>=`。
    """

    te = float(t_e)

    if action.actual_end is not None:
        end = float(action.actual_end)
        if end <= te:
            return Timing.COMPLETED, f"实际结束 {end:g} ≤ tₑ={te:g}"
        return Timing.IN_PROGRESS, f"实际结束 {end:g} > tₑ={te:g}"

    if action.completed_verified:
        return Timing.COMPLETED, "实况已核实完成（§2.4：核实完成可认定已完成）"

    if action.started_verified:
        return Timing.IN_PROGRESS, "快照标记为在制（实况已核实已开始）"

    if action.actual_start is not None:
        start = float(action.actual_start)
        if start >= te:
            return Timing.NOT_STARTED, f"实际开始 {start:g} ≥ tₑ={te:g}"
        return Timing.IN_PROGRESS, f"实际开始 {start:g} < tₑ={te:g}"

    if action.planned_start is None:
        return Timing.UNKNOWN, "既无实际开始也无计划开始，无法判定"

    planned_start = float(action.planned_start)
    if planned_start >= te:
        return Timing.NOT_STARTED, f"计划开始 {planned_start:g} ≥ tₑ={te:g}"

    if action.planned_end is not None and float(action.planned_end) <= te:
        return (
            Timing.UNKNOWN,
            f"计划应在 tₑ 前完成（计划结束 {float(action.planned_end):g}），"
            "但未核实完成；§2.4 规定仅有计划结束时刻不得认定已完成",
        )

    return (
        Timing.UNKNOWN,
        f"计划已开始（{planned_start:g}）但无实际开始记录；§3.3 禁止用计划冒充实况",
    )


# ---------------------------------------------------------------------------
# 跨界处置（§2.4 的六行表）
# ---------------------------------------------------------------------------


class CrossingKind(str, Enum):
    """§2.4 跨界表给出的处置。"""

    NOT_AFFECTED = "not_affected"  # 不受影响
    TRUNCATE = "truncate_resource"  # 资源占用立即截断，剩余量转出
    STAY = "stay_allowed"  # 停留：不强制迁出
    STOP = "stop_and_transfer"  # 作业：立即停，剩余量转出到其他阵位
    ARRIVE = "arrival_allowed"  # 通行：已在途者允许到达既定目标
    FINISH = "finish_allowed"  # 起飞：已进入起飞流程者允许完成
    FORBID = "forbidden"  # 未开始者：不得使用
    BOUND = "bound_applies"  # 时间界限施加
    UNDETERMINED = "undetermined"  # 关键事实未知，未得结论


KIND_LABELS: dict[CrossingKind, str] = {
    CrossingKind.NOT_AFFECTED: "不受影响",
    CrossingKind.TRUNCATE: "截断并转出剩余量",
    CrossingKind.STAY: "不强制迁出",
    CrossingKind.STOP: "立即停并转出剩余量",
    CrossingKind.ARRIVE: "允许到达既定目标",
    CrossingKind.FINISH: "允许完成",
    CrossingKind.FORBID: "禁止使用",
    CrossingKind.BOUND: "受新界限约束",
    CrossingKind.UNDETERMINED: "未得结论",
}


@dataclass(frozen=True)
class Crossing:
    """一个（事件, 动作）组合在 tₑ 的处置结论。"""

    action_id: str
    kind: CrossingKind
    role: SiteRole | None
    detail: str
    remaining_min: float | None = None
    remaining_known: bool = True

    @property
    def affected(self) -> bool:
        return self.kind is not CrossingKind.NOT_AFFECTED


def _blocked(action: ActionFacts, what: str) -> Crossing:
    return Crossing(
        action_id=action.action_id,
        kind=CrossingKind.FORBID,
        role=action.role,
        detail=f"{what}自 tₑ 起不可用，该动作尚未开始，不得使用",
    )


def classify_crossing(
    event: Event,
    action: ActionFacts,
    *,
    t_e: float | None = None,
    capabilities: Mapping[str, frozenset[SiteRole]] | None = None,
) -> Crossing:
    """按 §2.4 的跨界表判定（事件, 动作）在 tₑ 的处置。

    tₑ 默认取事件的生效时刻 `event.t_e`；需要按其它时点复核时可显式传入。

    `capabilities` 传入阵位角色表时，位置事件按 §2.2 规则 3 先剔除该位不承担的
    角色——与 `compose_events` 用同一套过滤（`effective_site_roles`），避免出现
    "边界表说没禁、跨界表说有禁"的两套口径。与 `compose_events` 配合使用时务必
    传入同一个 `capabilities`。
    """

    te = float(event.t_e if t_e is None else t_e)
    timing, why = timing_at(action, te)

    # -- 资源占用 ---------------------------------------------------------
    if isinstance(event, ResourceFailure):
        if str(event.resource_id) not in {str(r) for r in action.resource_ids}:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, action.role,
                            f"动作不占用资源 {event.resource_id}")
        if timing is Timing.COMPLETED:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, action.role,
                            f"资源失效前已结束：{why}")
        if timing is Timing.UNKNOWN:
            return Crossing(action.action_id, CrossingKind.UNDETERMINED, action.role,
                            f"跨界判定所需事实未知：{why}")
        if timing is Timing.NOT_STARTED:
            return _blocked(action, f"资源 {event.resource_id} ")
        remaining = action.remaining_min
        if remaining is None:
            return Crossing(
                action.action_id,
                CrossingKind.UNDETERMINED,
                action.role,
                f"资源占用 {why}；已做部分保留，但 tₑ 未上报剩余工时，无法判定剩余量",
                remaining_known=False,
            )
        return Crossing(
            action.action_id,
            CrossingKind.TRUNCATE,
            action.role,
            f"资源占用立即截断：{why}；已做部分保留，剩余 {float(remaining):g} 分钟转出",
            remaining_min=float(remaining),
        )

    # -- 位置：按角色 -----------------------------------------------------
    if isinstance(event, SiteFailure):
        roles = effective_site_roles(event, capabilities)
        if action.role is None:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, None,
                            "动作未声明角色，不受位置事件约束")
        if action.role not in roles:
            if capabilities is not None and action.role in event.effective_roles():
                return Crossing(
                    action.action_id,
                    CrossingKind.NOT_AFFECTED,
                    action.role,
                    f"阵位 {event.site_id} 不承担「{ROLE_LABELS[action.role]}」角色，"
                    "该部分声明无效（§2.2 规则 3）",
                )
            return Crossing(
                action.action_id,
                CrossingKind.NOT_AFFECTED,
                action.role,
                f"事件未禁用「{ROLE_LABELS[action.role]}」角色",
            )
        if not action.occupies(str(event.site_id)):
            return Crossing(
                action.action_id,
                CrossingKind.NOT_AFFECTED,
                action.role,
                f"动作不在阵位 {event.site_id}",
            )

        role = action.role
        if role is SiteRole.PASSAGE:
            through = str(event.site_id) not in {
                str(action.origin_site_id or ""),
                str(action.destination_site_id or ""),
            }
            if not through:
                return Crossing(
                    action.action_id,
                    CrossingKind.NOT_AFFECTED,
                    role,
                    "起点或终点即该位：属出发/到达，不属「经此通过」"
                    "（§2.2 停留不强制迁出必然要求此例外）",
                )

        if timing is Timing.UNKNOWN:
            return Crossing(action.action_id, CrossingKind.UNDETERMINED, role,
                            f"跨界判定所需事实未知：{why}")
        if timing is Timing.COMPLETED:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, role,
                            f"失效前已完成：{why}")
        if timing is Timing.NOT_STARTED:
            return _blocked(action, f"阵位 {event.site_id} 的「{ROLE_LABELS[role]}」角色")

        # 在制 / 在途：按角色给出处置
        if role is SiteRole.PARKING:
            return Crossing(
                action.action_id,
                CrossingKind.STAY,
                role,
                f"已在位者不强制迁出：{why}；可停留至其后续动作自然离开",
            )
        if role is SiteRole.WORK:
            remaining = action.remaining_min
            if remaining is None:
                return Crossing(
                    action.action_id,
                    CrossingKind.UNDETERMINED,
                    role,
                    f"作业 {why}；tₑ 结束时立即停，但未上报剩余工时，无法判定剩余量",
                    remaining_known=False,
                )
            return Crossing(
                action.action_id,
                CrossingKind.STOP,
                role,
                f"在制作业立即停止执行段：{why}；已做部分保留，"
                f"剩余 {float(remaining):g} 分钟须在其他未被禁用「作业」的阵位完成",
                remaining_min=float(remaining),
            )
        if role is SiteRole.PASSAGE:
            return Crossing(
                action.action_id,
                CrossingKind.ARRIVE,
                role,
                f"已在途者允许到达其既有目标：{why}；禁止的是新的路径穿越",
            )
        if role is SiteRole.LAUNCH:
            return Crossing(
                action.action_id,
                CrossingKind.FINISH,
                role,
                f"已进入起飞流程者允许完成：{why}",
            )
        return Crossing(action.action_id, CrossingKind.UNDETERMINED, role,
                        f"未知角色：{role!r}")

    # -- 时间 -------------------------------------------------------------
    if isinstance(event, TimeBound):
        objects = {str(x) for x in event.objects}
        if action.object_id is None:
            return Crossing(
                action.action_id,
                CrossingKind.UNDETERMINED,
                action.role,
                "动作未标明所属对象，无法判定是否在时间事件的对象范围内（§3.4）",
            )
        if str(action.object_id) not in objects:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, action.role,
                            f"对象 {action.object_id} 不在时间事件范围内")
        scope = {str(x) for x in event.actions}
        in_scope = str(action.action_id) in scope or (
            action.job_id is not None and str(action.job_id) in scope
        )
        if not in_scope:
            return Crossing(action.action_id, CrossingKind.NOT_AFFECTED, action.role,
                            "动作不在时间事件的动作范围内")
        if timing is Timing.UNKNOWN:
            return Crossing(action.action_id, CrossingKind.UNDETERMINED, action.role,
                            f"跨界判定所需事实未知：{why}")

        is_lower = event.direction is BoundDirection.LOWER
        is_start = event.boundary is BoundaryType.START

        if is_start and is_lower:
            # §2.3 覆盖表：开始下界只约束尚未开始者。
            if timing is Timing.NOT_STARTED:
                return Crossing(
                    action.action_id,
                    CrossingKind.BOUND,
                    action.role,
                    f"尚未开始，开始时刻不得早于 {float(event.bound_min):g}（{why}）",
                )
            return Crossing(
                action.action_id,
                CrossingKind.NOT_AFFECTED,
                action.role,
                f"已开始的动作不受新的开始下界约束（{why}）",
            )

        if not is_start and not is_lower:
            # §2.3 覆盖表：完成上界覆盖尚未完成者，含正在执行者。
            if timing is Timing.COMPLETED:
                return Crossing(
                    action.action_id,
                    CrossingKind.NOT_AFFECTED,
                    action.role,
                    f"已完成者不受完成上界约束（{why}）",
                )
            return Crossing(
                action.action_id,
                CrossingKind.BOUND,
                action.role,
                f"尚未完成（含在制），完成时刻不得晚于 {float(event.bound_min):g}（{why}）",
            )

        # 其余两种组合（开始上界 / 完成下界）定义未逐项列表，按同类规则外推：
        # 二者都只对"尚未完成"的动作有意义。
        if timing is Timing.COMPLETED:
            return Crossing(
                action.action_id,
                CrossingKind.NOT_AFFECTED,
                action.role,
                f"已完成者不受该界限约束（{why}）",
            )
        what = "开始" if is_start else "完成"
        arrow = "不晚于" if not is_lower else "不早于"
        return Crossing(
            action.action_id,
            CrossingKind.BOUND,
            action.role,
            f"尚未完成，{what}{arrow} {float(event.bound_min):g}（{why}；"
            "该组合定义未逐项列表，按同类规则外推）",
        )

    raise EventError(f"未知事件类型：{type(event).__name__}")


def classify_all(
    events: Iterable[Event], action: ActionFacts
) -> tuple[Crossing, ...]:
    """同一动作对多个事件的处置（按事件生效时刻分别判定）。"""

    return tuple(
        classify_crossing(event, action) for event in events
    )


# ---------------------------------------------------------------------------
# 从归档快照构造动作事实（只读适配，便于用真实案例复核）
# ---------------------------------------------------------------------------

# 快照任务的 statue 约定（现有交换契约）：
#   "0" 未开始、"1" 在制、"2" 已完成
STATUE_NOT_STARTED = "0"
STATUE_ACTIVE = "1"
STATUE_COMPLETED = "2"


def action_from_snapshot_task(
    task: Mapping[str, Any],
    *,
    role: SiteRole | None = None,
) -> ActionFacts:
    """把快照中的一条任务转成 `ActionFacts`。

    快照只给"计划开始/结束 + statue + TODotime"，没有实际开始时刻；因此
    `started_verified` 由 statue="1" 承载，`remaining_min` 取 `TODotime`
    （§2.5：现有实现由 TODotime 承载剩余工时）。调用方不得把 `startMin`
    当作实际开始时刻——那只是基线计划值。
    """

    statue = str(task.get("statue", "")).strip()
    remaining = task.get("TODotime")
    remaining_value = float(remaining) if isinstance(remaining, (int, float)) else None
    resources = tuple(
        str(x) for x in (task.get("resourceID"), task.get("auxResourceID")) if x
    )
    return ActionFacts(
        action_id=str(task.get("taskID", "")),
        job_id=None if task.get("jobID") is None else str(task.get("jobID")),
        object_id=_object_from_task_id(task),
        role=role,
        site_id=None if task.get("siteID") is None else str(task.get("siteID")),
        resource_ids=resources,
        planned_start=_maybe_float(task.get("startMin")),
        planned_end=_maybe_float(task.get("endMin")),
        started_verified=statue == STATUE_ACTIVE,
        completed_verified=statue == STATUE_COMPLETED,
        remaining_min=remaining_value if statue == STATUE_ACTIVE else None,
    )


def _object_from_task_id(task: Mapping[str, Any]) -> str | None:
    """从 taskID（形如 `batch-15ac:P02:B01`）取对象 ID；取不到就返回 None。"""

    explicit = task.get("aircraftID")
    if explicit:
        return str(explicit)
    parts = str(task.get("taskID", "")).split(":")
    if len(parts) >= 3 and parts[-2].strip():
        return parts[-2].strip()
    return None


def _maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ActionFacts",
    "BoundDirection",
    "BoundaryType",
    "CapabilityLimits",
    "Crossing",
    "CrossingKind",
    "DEFAULT_ROLES",
    "Event",
    "EventError",
    "KIND_LABELS",
    "ROLE_LABELS",
    "ResourceFailure",
    "SiteFailure",
    "SiteRole",
    "Timing",
    "TimeBound",
    "action_from_snapshot_task",
    "classify_all",
    "classify_crossing",
    "compose_events",
    "derive_site_capabilities",
    "effective_site_roles",
    "interval_contains",
    "interval_touches",
    "merge_intervals",
    "timing_at",
]
