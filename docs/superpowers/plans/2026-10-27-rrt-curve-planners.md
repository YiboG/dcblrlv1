# D-Path-RRT / RS-Path-RRT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在当前工程中加入可复现、曲率可行、可避障并可处理时间预约的 Dubins RRT 与 Reeds–Shepp RRT。

**Architecture:** 新增独立 `CurveRRTMotionPlanner`，复用现有解析曲线、Shapely 碰撞检查、`MotionPlan` 和环境统一入口。RRT 只负责静态空间树搜索；动态预约通过完整路径的安全延迟出发处理。新 YAML 明确启用，旧规划器和旧配置不变。

**Tech Stack:** Windows、Python 3.10（一律 `py`）、dataclasses、math、numpy RNG、Shapely、pytest。

## Global Constraints

- 所有项目文件只写入 `D:\project\dcblrlv1`；不得修改 `D:\project\dcbl2` 或论文原文件。
- 以可行解优先，不做 RRT*、最短时间调优、RL 或 POMDP。
- 只前进用 Dubins，允许倒车用 Reeds–Shepp；`R_min = wheelbase_m / tan(max_turn_deg)`。
- 曲率模式下禁止直线/折线兜底、终点原地转向和删除动态预约。
- RRT 是静态空间规划；安全延迟出发不得宣称为时空 RRT。
- 相同配置与 seed 必须可复现；失败返回 `None`。
- 旧配置、旧场景指纹和旧 planner 行为不变；不提交 Git、不推送。
- 每个修复先写失败测试并确认失败，再写实现；完成前运行专项与全量回归。

---

### Task 0: 读取交接并冻结基线

**Files:**
- Read: `docs/HANDOFF.md`
- Read: `docs/curvature_planning.md`
- Read: `docs/superpowers/specs/2026-10-27-rrt-curve-planners-design.md`
- Read: `src/deck_rl/curves.py`, `planner.py`, `env.py`, `config.py`

- [ ] 在工作目录执行：

```bash
source .venv/Scripts/activate
py -m pytest tests/test_curves.py tests/test_hybrid_motion.py tests/test_sipp.py tests/test_cbs.py tests/test_curvature_integration.py -q
```

预期：60 项通过（已通过 `--collect-only` 核对当前数量），不得在未解释失败时继续。
- [ ] 确认当前没有 `src/deck_rl/rrt.py`，没有 `curve_rrt` 配置模式，不得把计划当作已经实现。

### Task 1: 按解析弧长截断曲线

**Files:**
- Modify: `src/deck_rl/curves.py`
- Create: `tests/test_rrt.py`

**Interfaces:**
- `truncate_curve(path: CurvePath, distance_m: float, step_m: float = 0.25) -> CurvePath`。

- [ ] 先写失败测试：

```python
from deck_rl.curves import dubins_path, reeds_shepp_path, truncate_curve, validate_curvature
from deck_rl.domain import Pose
import pytest


def test_rrt_curve_prefix_preserves_radius_and_exact_arclength():
    full = dubins_path(Pose(0, 0, 0), Pose(12, 8, 90), 2.0, 0.1)
    prefix = truncate_curve(full, 3.0, 0.1)
    assert prefix.length_m == pytest.approx(3.0)
    assert prefix.sample_distances_m[-1] == pytest.approx(3.0)
    assert prefix.length_m < full.length_m
    assert validate_curvature(prefix, 2.0, allow_reverse=False)


def test_rrt_curve_prefix_handles_reverse_and_bounds():
    full = reeds_shepp_path(Pose(0, 0, 0), Pose(-4, 0, 0), 2.0, 0.1)
    prefix = truncate_curve(full, 2.0, 0.1)
    assert prefix.poses[-1].x == pytest.approx(-2.0)
    assert prefix.poses[-1].heading_deg == pytest.approx(0.0)
    assert truncate_curve(full, 99.0, 0.1) == full
    with pytest.raises(ValueError, match="distance_m"):
        truncate_curve(full, -1.0, 0.1)
```

- [ ] 运行 `py -m pytest tests/test_rrt.py -q`，预期因 `truncate_curve` 不存在而失败。
- [ ] 实现时只使用原 `CurvePath.segments` 和同一解析积分。逐段复制带符号长度；目标距离落在段内时截取该段，后续段丢弃。零长度前缀只含起始位姿；达到/超过全长返回原对象。`word` 应与保留下来的分段一致，累计距离使用绝对弧长。
- [ ] 再运行同一命令，预期 2 项通过。

### Task 2: 实现确定性 Curve RRT

**Files:**
- Create: `src/deck_rl/rrt.py`
- Modify: `tests/test_rrt.py`

**Interfaces:**
- `CurveRRTMotionPlanner(DeterministicMotionPlanner)`，构造参数以设计规格为准。
- `plan_motion(...) -> MotionPlan | None`，签名与 `HybridAStarMotionPlanner.plan_motion` 完全一致。
- 成功时 `planner_name` 为 `dubins_rrt` 或 `reeds_shepp_rrt`。

- [ ] 增加开放区域与确定性失败测试：

```python
import math
from deck_rl.domain import Pose
from deck_rl.rrt import CurveRRTMotionPlanner


def make_rrt(seed=0):
    return CurveRRTMotionPlanner(
        ((-20, -20), (20, -20), (20, 20), (-20, 20)),
        (),
        dogleg_offsets_m=(),
        final_heading_tolerance_deg=5.0,
        tow_grid_resolution_m=1.0,
        tow_grid_max_expansions=1000,
        tow_grid_goal_tolerance_factor=1.0,
        max_iterations=5000,
        expansion_step_m=2.0,
        curve_step_m=0.1,
        goal_connection_interval=5,
        goal_sample_rate=0.2,
        seed=seed,
        time_step_min=1.0 / 60.0,
        max_time_min=2.0,
    )


def plan_one(planner, goal, allow_reverse=False):
    return planner.plan_motion(
        Pose(0, 0, 0), goal,
        clearance_m=0.1,
        circular_obstacles=(),
        dynamic_reservations=(),
        earliest_start_time_min=0.0,
        speed_mps=1.0,
        allow_reverse=allow_reverse,
        max_turn_deg=60.0,
        wheelbase_m=6.0,
    )


def test_dubins_rrt_reaches_exact_goal_and_is_reproducible():
    first = plan_one(make_rrt(seed=7), Pose(8, 4, 90))
    second = plan_one(make_rrt(seed=7), Pose(8, 4, 90))
    assert first is not None and first.planner_name == "dubins_rrt"
    assert first.path[-1].x == pytest.approx(8)
    assert first.path[-1].y == pytest.approx(4)
    assert first.path[-1].heading_deg == pytest.approx(90)
    assert first.trajectory.points == second.trajectory.points


def test_reeds_shepp_rrt_supports_reverse_goal():
    plan = plan_one(make_rrt(), Pose(-4, 0, 0), allow_reverse=True)
    assert plan is not None
    assert plan.planner_name == "reeds_shepp_rrt"
    assert plan.path[-1].x == pytest.approx(-4)
    assert plan.path[-1].heading_deg == pytest.approx(0)
```

- [ ] 运行新增测试，确认因 `deck_rl.rrt` 不存在而失败。
- [ ] 实现节点树、采样、最近节点、曲线截断、静态碰撞检查和定期目标连接。根节点也尝试一次目标连接；开放区域直行/直退应快速完成。
- [ ] 路径重建返回精确累计弧长，并用 `_timed_path_with_distances` 生成时间轨迹。所有目标连接必须通过 `_path_clear`，不能只检查到目标附近。
- [ ] 运行 `py -m pytest tests/test_rrt.py -q`，预期目前全部通过。

### Task 3: 障碍绕行与动态预约

**Files:**
- Modify: `src/deck_rl/rrt.py`
- Modify: `tests/test_rrt.py`

**Interfaces:**
- 动态预约沿用 `timed_trajectory_conflicts` 与 `MovementReservation`；不新增时空节点。

- [ ] 增加中央障碍测试。障碍使用 `CircularObstacle(center=(4, 0), radius_m=1.0, owner="fixed")`，起点 `(0,0,0)`，目标 `(8,0,0)`。先确认直接 Dubins 与该圆相交，再要求 RRT 返回非空路径，路径终点精确且路径与圆保持 `0.1 + 1.0` 的中心净空。采用固定 seed，若失败先查树扩展，不得通过删除障碍或放大 seed 数量掩盖。
- [ ] 增加安全延迟测试：

```python
def test_rrt_delays_for_reservation_with_explicit_wait():
    reservation = MovementReservation(
        "B", 0.0, 20.0 / 60.0,
        (Pose(4, 0), Pose(4, 0)), 0.1, "relocate",
        trajectory=(TimedPose(4, 0, 0, 0), TimedPose(4, 0, 0, 20 / 60)),
    )
    plan = make_rrt().plan_motion(
        Pose(0, 0, 0), Pose(8, 0, 0),
        clearance_m=0.1, circular_obstacles=(),
        dynamic_reservations=(reservation,), earliest_start_time_min=0.0,
        speed_mps=1.0, allow_reverse=False,
        max_turn_deg=60.0, wheelbase_m=6.0,
    )
    assert plan is not None
    assert not timed_trajectory_conflicts(plan.trajectory, 0.1, (reservation,))
    assert any(
        (a.x, a.y, a.heading_deg) == (b.x, b.y, b.heading_deg)
        and b.time_min > a.time_min
        for a, b in zip(plan.trajectory.points, plan.trajectory.points[1:])
    )
```

- [ ] 运行测试并确认动态延迟在实现前失败。
- [ ] 实现最早安全出发搜索。每个候选使用完整曲线时间轨迹做冲突检查；延迟后增加 dwell 起点，并再次检查包含 dwell 的完整轨迹。不能超过 `max_time_min`。
- [ ] 运行 `py -m pytest tests/test_rrt.py tests/test_curves.py -q`。

### Task 4: 配置和环境接入

**Files:**
- Modify: `src/deck_rl/config.py`
- Modify: `src/deck_rl/env.py`
- Modify: `src/deck_rl/visualization.py`（仅为旧配置清理新增空字段）
- Create: `configs/carrier_deck_v1_rrt.yaml`
- Create: `tests/test_rrt_integration.py`

**Interfaces:**
- `planner_mode: curve_rrt`。
- 可选配置：`rrt_max_iterations`、`rrt_expansion_step_m`、`rrt_goal_connection_interval`、`rrt_goal_sample_rate`、`curve_step_m`、`sipp_time_step_min`、`sipp_max_time_min`。
- `DeckOperationEnv(config, seed=...)` 的 seed 传入 RRT。

- [ ] 写配置失败测试：加载新 YAML，构造环境，断言 planner 类型和 seed 可复现；`allow_reverse=False` 返回 `dubins_rrt`，`True` 返回 `reeds_shepp_rrt`；显式 `tow_wheelbase_m=4.25` 时调运半径使用 4.25 m，未配置时使用本机轴距。
- [ ] 写非法参数测试：迭代次数非正、扩展步长非正、目标连接频次非正、目标采样率不在 `[0,1]`、缺少曲线参数都必须在 `validate()` 报错，不能静默退回 `DeterministicMotionPlanner`。
- [ ] 运行 `py -m pytest tests/test_rrt_integration.py -q`，预期配置文件或模式不存在而失败。
- [ ] 添加可选 dataclass 字段和校验。旧 `planner_mode is None` 的摘要/可视化清理列表必须加入所有新增字段，避免旧契约出现 null 字段。
- [ ] 在环境构造中显式选择 `CurveRRTMotionPlanner`；禁止因缺参静默回退。保留 `_plan_motion` 的飞机/牵引车轴距路由和全机体检查。
- [ ] 运行：

```bash
py -m pytest tests/test_rrt_integration.py tests/test_config_and_geometry.py tests/test_contracts.py tests/test_visualization.py -q
```

### Task 5: 实际场景、独立审查和最终证据

**Files:**
- Modify: `src/deck_rl/rrt.py`（只修复审查复现的问题）
- Create: `docs/rrt_curve_planning.md`
- Create: `output/baseline/rrt_curve_demo.json`
- Create: `output/baseline/rrt_generated_smoke.json`

- [ ] 用 `generate_scenario(..., seed=0, recovery_count=3, launch_count=1)` 和 `_run_episode(..., "heuristic", None, "cpu")` 跑新配置，保存真实摘要。若场景无 relocation 记录，只能作为 Dubins RRT 证据；另行用 `_plan_motion` 在真实甲板上生成 RS RRT 调运轨迹。
- [ ] JSON 至少保存 planner_name、seed、起终位姿、轴距、最小半径、轨迹时间、是否通过冲突检查、场景 status/makespan；不能只保存“成功”文字。
- [ ] 派只读审查，重点检查：随机树是否真正扩展、曲线截断端点、目标连接完整性、时间等待是否包含在最终冲突校验、seed 是否可复现、旧配置是否改变。
- [ ] 审查发现必须先复现并写失败测试，再修复；不得通过放宽碰撞/曲率/预约约束换成功。
- [ ] 最终执行：

```bash
source .venv/Scripts/activate
py -m compileall -q src/deck_rl
py -m pytest tests/test_rrt.py tests/test_rrt_integration.py tests/test_curves.py -q
py -m pytest -q | tee output/baseline/pytest_after_rrt.txt
```

记录真实退出码与数量。旧基线为 183 项，新增测试后总数应增加；若减少，必须解释。
- [ ] 更新 `docs/HANDOFF.md`：实际能力、证据路径、测试结果、剩余边界。不要提前写技术报告；路径规划完成后再按用户要求写自然、非模板化的路径规划技术报告。
