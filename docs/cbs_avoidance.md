# 多机错峰等待与避让规划


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 当前可用能力

实现位于 `src/deck_rl/cbs.py` 和 `src/deck_rl/planner.py`。低层使用整数时间 SIPP，在静态几何和时间预约约束下规划单机路径；高层使用 CBS 检测多机时空冲突，并分别重规划冲突双方。算法可以通过等待、延迟通过或空间绕行消除冲突，返回结果包含每机轨迹、联合预约、makespan 和搜索状态。

本轮修复了冲突计算的关键错误：旧实现把两段轨迹重叠的起点误当成冲突起点，导致约束位置和时间偏离真实碰撞区间。现在对重叠时间段内的相对运动求解二次距离方程，使用真实最早冲突时刻、位置和连续冲突区间生成约束。永久终点冲突优先处理，避免在已经不能共存的终点附近反复搜索。

## 已运行的功能场景

测试配置采用 1 m 网格、1 秒时间步、1 m/s 速度和每机 0.1 m 中心净空半径。

- **交叉航线**：A 从 `(0,0)` 到 `(4,0)`，B 从 `(2,-2)` 到 `(2,2)`。独立计划会在第 2 秒同时经过交叉口；联合结果让 A 在 `(1,0)` 等待 1 秒，A 第 5 秒到达，B 第 4 秒到达。
- **相向航线且有侧向空间**：A、B 在 `(0,0)` 与 `(4,0)` 之间对向行驶。联合结果让 A 经 `(2,-1)`、`(3,-1)` 绕行，B 保持原通道。
- **外部移动预约**：外部轨迹从 `(2,-2)` 到 `(2,2)`，A 横穿其路线。SIPP 让 A 在 `(1,0)` 等待 1 秒后通过，联合预约无冲突。
- **永久共享终点**：在当前“到达后一直占用终点至规划时域结束”的模型下返回 `no_solution`，不把不同到达时间误当成可以共同永久停留。
- **狭窄对向走廊且无绕行空间**：默认高层预算下返回 `budget_exhausted`，不返回碰撞轨迹，也不把预算耗尽伪称为严格无解证明。

机器可读的实际轨迹保存在 `output/baseline/cbs_avoidance_demo.json`。

## 调用接口

```python
from deck_rl.cbs import ConflictBasedSearch

solver = ConflictBasedSearch(sipp_planner, max_iterations=100)
result = solver.solve(
    requests,
    circular_obstacles=static_obstacles,
    dynamic_reservations=known_moving_reservations,
)
```

只有 `result.status == "optimal"` 时，`result.plans` 才表示在当前离散模型和完整低层搜索下找到的联合无冲突解。`no_solution`、`budget_exhausted`、`low_level_budget_exhausted` 和 `external_conflict` 必须分别处理。

## 与 Dubins / Reeds–Shepp 的关系

本页早期版本中的离散网格 SIPP＋CBS 场景不包含解析曲线。自 2026-10-27 起，工程已新增独立 opt-in 曲率配置：前向滑行使用 Hybrid A*＋Dubins，调运使用 Reeds–Shepp SIPP，CBS 通过 `MotionRequest.wheelbase_m` 传入最小半径所需参数。详见 [曲率约束路径规划](D:/project/dcblrlv1/docs/curvature_planning.md)。

本页保留的 `output/baseline/cbs_avoidance_demo.json` 是原离散网格基准；曲率轨迹另存于 `output/baseline/curvature_demo.json`。两类结果都不能直接称为真实连续甲板全局最优。

## 验证

```bash
source .venv/Scripts/activate
py -m pytest tests/test_cbs.py tests/test_sipp.py -q
py -m pytest -q
```

本轮 CBS＋SIPP 为 36 项通过。全量结果见 `output/baseline/pytest_after_cbs_avoidance.txt`。
