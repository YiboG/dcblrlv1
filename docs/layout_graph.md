# 机位角色、容量与通道布局层


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 这一层解决什么问题

甲板上的可用机位数量不等于可用容量。既有固定 8 机编队已经说明：前几架飞机可以停进回收或调运通道，使后续大机体无路。原先环境把回收区内的每个采样坐标视为可互换目标，只能在动作生成后做一步可达性试算；这既不能表达“哪些位置允许停放”，也不能表达“停在这里会不会封住通道”。

当前实现把布局变成显式对象：

- 每个区域声明角色和同时停放容量；
- 每条通道声明容量、服务区域和占用时封锁的区域；
- 每个机位从所属区域继承角色，并在构图时用全机体包络检查机型适配；
- 每个机位预计算它的停放包络是否覆盖通道中心线；
- 环境可通过配置开关把上述关系作为动作硬掩码。

布局层不替代路径规划器。它只决定“哪些目标在布局语义上可选”，实际路径、曲率、全机体扫掠和时间预约仍由现有规划器与环境校验负责。

## 角色

`SiteRole`（`src/deck_rl/domain.py`）包含：

| 角色 | 含义 |
| --- | --- |
| `recovery_slot` | 回收后允许停放 |
| `support_slot` | 允许在该机位开始保障任务 |
| `relocation_target` | 允许作为调运目的地 |
| `launch_staging` | 允许等待起飞 |
| `tow_staging` | 调运车辆临时位置 |
| `corridor` | 通道节点 |
| `recovery_entry` | 回收入口 |
| `runway_entry` | 跑道入口 |

角色来自配置，不由坐标推断。一个位置可达不等于它是合法回收机位。

## 配置结构

`configs/integrated_layout_8.yaml` 的 `layout` 段：

```yaml
layout:
  enabled: true
  zones:
    bow_recovery:
      roles: [recovery_slot, support_slot, launch_staging]
      capacity: 6
      access_corridors: [bow_lane]
    ...
  corridors:
    bow_lane:
      zone: bow_recovery
      capacity: 2
      points_m: [[135.700, 61.898], [186.000, 45.000], [240.000, 45.000], [300.000, 45.000]]
    stern_lane:
      zone: stern_transition
      capacity: 1
      points_m: [[135.700, 61.898], [110.000, 70.000], [85.000, 78.000], [60.000, 78.000], [40.000, 70.000]]
      blocks_zones: [stern_transition]
```

- `zones` 必须覆盖场景的每个停车区域；缺省或未知区域在 `ScenarioConfig.validate()` 报错。
- `capacity` 是区域同时停放上限，不是几何打包结果。
- `access_corridors` 表示该区域依赖哪些通道；通道容量是通行资源，不是停放数量。
- `corridors[*].blocks_zones` 表示该通道被占满时，哪些区域失去通行。图结构会把这条关系对称化为 `blocks`。

旧配置没有 `layout` 段，`ScenarioConfig.layout` 为 `None`，场景指纹不变。`LayoutGraph.from_scenario()` 对旧配置做等价转换：可回收区域获得 `recovery_slot`，调运目标区获得 `relocation_target`，所有区域获得 `support_slot` 和 `launch_staging`；区域容量取采样机位数；没有通道关系。旧环境的动作、路径和检查完全不变。

## 机位几何适配

构图时对每个可选采样机位、每种机型、每个允许朝向计算完整包络：

1. 包络位于甲板多边形内；
2. 包络位于所属停车区域内；
3. 包络不与固定障碍相交。

满足条件的机型进入 `LayoutNode.supported_types`。不满足任何机型的采样点保留在图中但 `supported_types` 为空，`available_sites()` 不会返回它；这不是静默丢点，节点仍可查询。显式布局区域容量若超过可用机位数，构图直接报错。

## 通道模型

一个机位同时有两种通道关系：

- `access_corridors`：该区域进出所依赖的通道（资源关系）；
- `corridor_conflicts`：停放包络实际覆盖通道中心线的通道（几何冲突）。

`corridor_conflicts` 在构图时计算一次，使用该机位支持机型中投影面积最大的包络，因此判定偏保守。停放了覆盖通道的飞机就占用了该通道：

```text
允许同时停放在通道上的飞机数 = max(0, corridor.capacity - 1)
```

至少要留一个通行位。容量 1 的通道不允许任何飞机停在线上。

`blocks` 是另一类关系：通道声明 `blocks_zones` 后，通道节点与区域节点、该区域所有机位节点互为阻断。它表达“通道封闭时这些位置不可用”，与数值容量分开。

## 容量验收

`src/deck_rl/layout_scenarios.py` 在构造环境之前检查：

- 回收机位数 ≥ 待回收飞机数；
- 支持机位容量 ≥ 可动机队规模；
- 调运目标位 ≥ 需要调运的飞机数；
- 起飞等待容量 ≥ 待放飞飞机数；
- 主通道与独立备用通道；
- 每种机型的可动机数不超过适配机位数；
- 每种机型的待回收数不超过该机型可用的回收机位数；
- 有角色的区域必须声明进入通道。

`validate_capacity()` 返回 `CapacityReport`；`require_capacity()` 在报告不合格时抛错，因此可以在环境构造前失败。旧配置会被明确标记为“非显式布局，不能作为机队容量证据”，而不是用推导出的巨大容量假装通过。

`validate_site_reachability()` 用现有曲率规划器做抽样探测：回收入口到回收机位的前向路径、回收机位到调运目标的倒车路径。`probe_limit=None` 检查全部机位，供离线实验使用；测试使用小样本，因为倒车 SIPP 单次约 4–8 s。

## 动作硬掩码

`src/deck_rl/integrated_actions.py` 提供 `IntegratedActionMask`，通过 `environment.integrated_action_mask: true` 启用。它对环境已经合法的候选动作再做布局过滤：

- `PARK`：目标必须是声明 `recovery_slot` 的机位，机型必须适配，区域容量不能超限，包络不能封住通道；
- `RELOCATE`：目标必须是 `relocation_target`，同样检查机型、容量和通道；
- `LAUNCH`：目标必须是声明的跑道节点；
- `START_TASK` 和 `ADVANCE` 永不被布局规则过滤。

掩码只回答“该候选动作是否应暴露”，不修改飞机、任务、资源或预约状态；测试用 `state_key()` 验证调用前后状态一致。

通道封路规则是保守近似。如果所有候选停车动作都被该规则拒绝，掩码回退到通过角色、机型和区域容量检查的候选，避免把近似判定变成人为死锁。回退仍会保留角色与容量这类硬约束。

## 8/10/15 机配置

| 配置 | 机队 | 回收需求/容量 | 支持需求/容量 | 起飞需求/等待 | 调运需求/目标位 | 通道 |
| --- | --- | --- | --- | --- | --- | --- |
| `integrated_layout_8.yaml` | 8 | 5 / 9 | 7 / 12 | 4 / 9 | 0 / 6 | 3（2/2/1） |
| `integrated_layout_10.yaml` | 10 | 7 / 9 | 9 / 12 | 6 / 9 | 2 / 6 | 3（2/2/1） |
| `integrated_layout_15.yaml` | 15 | 11 / 14 | 14 / 18 | 10 / 14 | 3 / 8 | 3（3/2/1） |

三个配置都通过容量验收并能构造环境；这证明容量声明和初始布局成立，不证明完整回收—保障—调运—放飞流程已经跑通。8 机曲率布局的完整可行性仍是开放问题。

当前 8 机配置中，包络覆盖 `bow_lane` 的采样点有 38 个、覆盖 `starboard_lane` 的 24 个、覆盖 `stern_lane` 的 6 个。它们不能同时用于停车；通道容量规则会限制线上停放数量。

## 边界

- 区域容量是声明值，不是装箱证明；可达性和打包仍由路径层与实验回答。
- 机位适配使用静态包络，不是连续扫掠证明。
- `ReachabilityIndex.blocked_sites()` 用保守外接圆近似被占飞机，只用于布局诊断；实际执行仍走环境全机体扫掠与时间预约。
- 可达性矩阵是静态的：失败不构成任何时刻都不可达的证明，等待可能解决时间冲突。
- 掩码不建模跑道上限队列槽位；放飞就绪由 `runway_available_at` 和 `max_concurrent_launch_taxi` 表达。
- 15 机配置只完成容量与初始布局验收，没有大规模成功率结论。

## 验证命令

```bash
source .venv/Scripts/activate
py -m pytest tests/test_layout.py -q
py -m pytest tests/test_reachability.py -q
py -m pytest tests/test_layout_scenarios.py -q
py -m pytest tests/test_integrated_actions.py -q
py -m pytest -q
```
