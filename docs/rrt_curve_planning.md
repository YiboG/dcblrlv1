# 曲率约束 RRT 路径规划


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 用途

`CurveRRTMotionPlanner` 用于在甲板静态障碍和时间预约约束下，生成满足最小转弯半径的可行路径。只前进的回收/放飞任务使用 Dubins，允许倒车的调运任务使用 Reeds–Shepp。该规划器通过 `configs/carrier_deck_v1_rrt.yaml` 单独启用，不替换现有 Hybrid A*、SIPP 和 CBS。

## 扩展方法

树节点保存精确位姿、父节点和连接曲线。每次迭代在甲板范围内采样位置和朝向，取平面距离最近的节点，计算到采样位姿的解析曲线。曲线按弧长截断到 `rrt_expansion_step_m`，截断结果通过静态碰撞检查后加入树。

除根节点外，每隔 `rrt_goal_connection_interval` 个新节点，尝试该节点到精确目标位姿的完整解析曲线。曲线终点直接由数学积分得到，不做末端吸附。目标连接和树边都使用精确累计弧长，时间轨迹不按采样弦长计算。

## 动态预约

RRT 本身是静态空间规划。完整路径生成后，从最早允许时刻开始寻找无冲突的出发时间；若需要等待，轨迹在最早时刻保留同位置、同朝向的驻留点。环境会将这条完整时间轨迹写入动作、运动预约和调度记录，因此等待不会被均速重计时消除。

如果整个时间窗口内都无法避开预约，规划返回失败。该机制不等同于时空 RRT，也不允许删除预约或降低净空。

## 最小转弯半径

前轮转角与轴距换算为：

```text
R_min = wheelbase_m / tan(max_turn_deg)
```

调运优先使用 `tow.wheelbase_m`，未配置时使用舰载机自身轴距。回收和放飞使用对应机型的轴距与转向限角。配置阶段会拒绝缺失曲线参数、非正轴距和不在 `(0°, 90°)` 内的转向限角。

## 配置与使用

```yaml
environment:
  motion_planner:
    planner_mode: curve_rrt
    curve_model: reeds_shepp
    curve_step_m: 0.25
    rrt_max_iterations: 5000
    rrt_expansion_step_m: 2.1333333333
    rrt_goal_connection_interval: 10
    rrt_goal_sample_rate: 0.1
```

环境 seed 会传给规划器，`reset(seed=...)` 会同步重新设置 RRT seed。相同输入和 seed 生成相同轨迹。

## 实际结果

- 开放区域前向目标：返回 `dubins_rrt`，终点位置和朝向闭合。
- 直线倒车目标：返回 `reeds_shepp_rrt`，耗时 4/60 分钟。
- 中央圆形障碍：RRT 绕行并精确到达目标，路径保持所需净空。
- 动态驻留预约：生成显式等待，环境动作和运动记录保留轨迹，等待后轨迹与阻塞预约无冲突。
- 生成场景 `recovery_count=3, launch_count=1`：状态 complete，makespan 26.1419 分钟，30 次规划零失败，运动记录均带时间轨迹。该场景没有调运记录，Reeds–Shepp RRT 的实际甲板证据来自单独轨迹。

机器可读轨迹：`output/baseline/rrt_curve_demo.json`；完整场景：`output/baseline/rrt_generated_smoke.json`。

## 使用边界

- 当 `rrt_expansion_step_m` 明显小于最小转弯半径且正前方有贴近的连续障碍时，树可能在起点附近反复形成短弧，难以扩展到更远区域。此时应适当增大扩展步长或换用 SIPP/Hybrid 基线，不能通过删除障碍或放大净空解决。
- RRT 只保证返回路径通过当前静态检查、时间冲突检查和环境后续全机体扫掠检查。它不以最短时间为优化目标，也不提供全局最优或 RRT* 渐进最优声明。
- 曲线采样用于数值积分和碰撞检查；连续时间、连续扫掠的严格证明不在当前实现范围内。
