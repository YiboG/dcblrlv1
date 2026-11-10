# 环境统一配置说明


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

环境侧所有业务参数和计算预算统一由
`configs/ford_one_stop.yaml` 提供。`DeckOperationEnv`、场景生成器和运动规划器
不再保存可调业务默认值；缺少新增的环境参数时，配置加载会直接失败。

## 配置分区

| YAML 分区 | 配置内容 |
|---|---|
| `deck` | 甲板尺寸、轮廓、固定障碍、停车区域、连续采样数量/种子/航向/编号前缀、示例锚点、理想回收点、起飞点及跑道区域 |
| `aircraft_types` | 各型号飞机的长度和宽度 |
| `aircraft` | 固定场景中的飞机编号、型号、回收序位、初始位置、可移动性、放飞集合和保障任务 |
| `scenario_generation` | 回收机/甲板已有飞机数量，最少机型种数，型号权重，回收间隔，放飞比例，初始飞机类别与位置分布，保障任务模板，最大生成尝试次数 |
| `resources` | 加油、军械、惯导、调运等资源的并发容量 |
| `support` | 启用的保障操作、任务—资源映射、任务前置关系 |
| `support.duration_rules` | 加油量、武器类型和惯导校准对应的保障时长规则 |
| `operations` | 回收间隔、滑行速度、回收/放飞转角和直线段约束、放飞滑行并发数、安全间距、最大场景时间、死锁惩罚、候选数量和停车前瞻深度 |
| `tow` | 调运速度、牵引包络半径和最大转角 |
| `environment` | 首架回收时刻、回收停车区、调运目标区与资源、运动规划器参数、候选动作和可行性搜索预算 |

## `environment` 参数

```yaml
environment:
  recovery_start_time_min: 3.0
  recovery_parking_zone: bow_recovery
  relocation_target_zones: [stern_transition, starboard_transition]
  relocation_zone_sequence: [bow_recovery, stern_transition, starboard_transition]
  relocation_prerequisite_tasks: [fuel, disarm, arm]
  post_relocation_tasks: [ins]
  relocation_resource: tow
  motion_planner:
    dogleg_offsets_m: [12.0, -12.0, 24.0, -24.0]
    final_heading_tolerance_deg: 5.0
    tow_grid_resolution_m: 4.0
    tow_grid_max_expansions: 10000
    tow_grid_goal_tolerance_factor: 1.5
  action_catalog:
    parking_candidate_probe_multiplier: 3
    parking_future_branch_width: 4
    recovery_feasibility_beam_width: 8
    recovery_feasibility_branch_width: 4
    deadlock_parking_probe_limit: 1
```

- `dogleg_offsets_m` 控制直达路径失败前检查的确定性折线路径。
- `tow_grid_*` 控制调运 A* 兜底的空间分辨率、扩展预算和到达判定。
- `parking_candidate_probe_multiplier` 控制为了得到指定数量合法停车动作而预检查的空间候选数量。
- `parking_future_branch_width` 和 `parking_lookahead_depth` 共同控制在线停车可行性前瞻。
- `recovery_feasibility_*` 用于场景生成阶段验证整个回收序列是否可停靠。
- `deadlock_parking_probe_limit` 只需找到至少一个合法停车动作即可证明当前状态未死锁。

这些搜索预算只改变计算量和候选覆盖率，不绕过甲板边界、碰撞、任务前置、资源容量、回收屏障和放飞屏障等硬约束。

## 输出回显

每次环境时序的 `configured_parameters` 会完整回显：

- `environment` 全部配置；
- `task_resources`；
- 停车连续采样开关、每区采样数、采样种子、区域航向和编号前缀；
- 原有保障、资源、运动和场景种子参数。

因此，算法输出本身包含复现实验所需的环境参数快照。

## 不作为业务参数的实现不变量

浮点比较 epsilon、角度单位换算、矩形半长/半宽公式、事件堆序号和 JSON
小数位属于数值稳定性或数据格式约定，不是环境业务参数，仍由代码固定。它们不会表达甲板尺寸、任务规则、资源约束或搜索预算。
