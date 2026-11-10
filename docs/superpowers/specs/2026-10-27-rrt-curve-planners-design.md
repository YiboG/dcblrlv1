# D-Path-RRT / RS-Path-RRT 设计方案

日期：2026-10-27

## 目标

在 `D:\project\dcblrlv1` 中补齐李蒙召论文第 4 章的两类改进 RRT：只前进任务使用 Dubins 曲线扩展和目标连接，允许倒车任务使用 Reeds–Shepp 曲线扩展和目标连接。规划结果必须能进入当前环境的静态几何、时间预约、全机体扫掠和任务流程，不做独立演示程序。

## 当前可复用基础

- `src/deck_rl/curves.py`：`dubins_path`、`reeds_shepp_path`、`minimum_turn_radius_m`、`validate_curvature`，以及 `CurvePath` 的带符号分段和精确累计弧长。
- `src/deck_rl/planner.py`：`MotionPlan`、`TimedTrajectory`、`DeterministicMotionPlanner._path_clear`、`timed_trajectory_conflicts`、`_timed_path_with_distances`。
- `src/deck_rl/env.py`：所有运动统一经过 `_plan_motion`，已区分飞机轴距与可选 `tow.wheelbase_m`。
- `configs/carrier_deck_v1_curvature.yaml`：曲率规划配置样例。
- 当前回归基线：183 项通过，日志 `output/baseline/pytest_after_curvature.txt`。

## 方案选择

1. 离线 RRT 演示：无法进入当前任务与安全校验，不采用。
2. 用 RRT 替换 Hybrid/SIPP/CBS：会破坏现有可行基线与多机避让，不采用。
3. 新增同样实现 `plan_motion` 的可选 RRT 规划器，通过独立 YAML 启用；现有配置不变。采用此方案。

## 规划器结构

新增 `src/deck_rl/rrt.py`，定义 `CurveRRTMotionPlanner(DeterministicMotionPlanner)`。构造参数建议为：

```python
CurveRRTMotionPlanner(
    deck_polygon,
    fixed_obstacles,
    *,
    dogleg_offsets_m=(),
    final_heading_tolerance_deg=5.0,
    tow_grid_resolution_m=1.0,
    tow_grid_max_expansions=1000,
    tow_grid_goal_tolerance_factor=1.0,
    max_iterations=5000,
    expansion_step_m=2.0,
    curve_step_m=0.25,
    goal_connection_interval=10,
    goal_sample_rate=0.1,
    seed=0,
    time_step_min=1.0 / 60.0,
    max_time_min=240.0,
)
```

`plan_motion` 的签名必须与现有规划器一致。`allow_reverse=False` 选择 Dubins，`True` 选择 Reeds–Shepp；`wheelbase_m` 与 `max_turn_deg` 计算最小半径。失败返回 `None`，不回退折线。

## 树扩展

每个节点保存：精确 `Pose`、父节点索引、从父节点到本节点的 `CurvePath`、累计绝对弧长。最近节点先按平面距离选择，朝向不作为欧氏距离量纲混入。

每轮：

1. 按 `goal_sample_rate` 选择目标位姿或在甲板包围盒采样 `(x,y,heading)`。
2. 找最近节点，计算该节点到采样位姿的最短 Dubins/Reeds–Shepp 曲线。
3. 截取最多 `expansion_step_m` 的曲线前缀；障碍检查通过才加入树。
4. 每 `goal_connection_interval` 个成功节点，尝试新节点到精确目标的完整曲线；碰撞检查通过即重建完整路径。
5. 达到迭代上限仍未连接则返回 `None`。

曲线前缀必须在解析段上按弧长截断，不能简单取采样点，否则端点和朝向不精确。建议在 `curves.py` 增加纯函数：

```python
def truncate_curve(path: CurvePath, distance_m: float, step_m: float = 0.25) -> CurvePath
```

它只复制原分段、截取长度并调用同一解析积分，不修改原路径。

## 时间与动态预约

论文 RRT 是静态空间规划。当前集成只做**安全延迟出发**，不宣称时空 RRT：

- 先得到完整空间曲线，再按精确累计弧长和 `speed_mps` 时间参数化。
- 从 `earliest_start_time_min` 起按 `time_step_min` 搜索最早无冲突出发时间，直到 `max_time_min`。
- 延迟时在原最早时刻增加同位置、同朝向的 dwell 起点，保留显式等待。
- 延迟后仍冲突则返回 `None`；不得删除预约、降低净空或把等待伪装成慢速移动。

## 配置与兼容

新增 `configs/carrier_deck_v1_rrt.yaml`，继承曲率配置，使用独立 `planner_mode: curve_rrt` 和 RRT 参数。`MotionPlannerConfig` 增加可选字段，只有 RRT 配置输出这些字段，旧摘要和指纹不变。

环境在 `curve_rrt` 模式下创建 `CurveRRTMotionPlanner`，seed 来自 `DeckOperationEnv(config, seed=...)`。同一配置和 seed 必须可复现。`curve_model: reeds_shepp` 表示 Composite/任务语义中调运用 RS；前向用 Dubins，不需要第二个曲线字段。

## 验收重点

- 曲线截断后的端点、朝向、累计弧长和最小半径正确。
- D-RRT 直线前进、RS-RRT 直线倒退和折返路径可行。
- 中央障碍下 RRT 能绕行并精确到达目标，不是只返回最近节点。
- 相同 seed 结果一致，不同 seed 不改变安全约束。
- 动态预约可安全延迟，等待显式且全程无冲突。
- 环境实际返回 `dubins_rrt` / `reeds_shepp_rrt`，并通过全机体检查。
- 旧 183 项测试不能因新增可选字段或模式而失败。
- 以可行解为首要目标，不做 RRT*、最短时间调优、RL 或 POMDP 扩展。

## 后续技术报告要求

路径规划全部完成后再写报告。报告只讨论路径模型、Dubins/Reeds–Shepp、Hybrid/SIPP/CBS/RRT、碰撞与时间约束、实验及分析。采用自然技术叙述，不使用“已实现并验证 / 仅有局部证据 / 尚未完成”三分模板，不写泛泛的 AI 总结。
