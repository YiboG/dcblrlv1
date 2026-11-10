% V2完整程序方案：布局、路径、调度与接口

# 0 方案定位

本文说明V2程序由哪些部分组成、每部分负责什么、彼此如何连接，以及一次运行会产出什么。它是程序方案，不是算法推导（见《算法结构与原理报告》），也不是字段手册（见《系统输入输出接口说明》）。

# 1 一次运行的全过程

```
场景 + 任务请求
   |
   - 1 加载与校验        合并 extends，解析机队与特情参数，静态布局校验
   - 2 分配              两阶段 CP-SAT + 确定性列表调度（双轨）
   - 3 路由与排程        每条路径 A*/Dubins/RS，按真实时长重新排程（不动点迭代）
   - 4 审计              逐帧重放 + 逐对间距 + 甲板/舰岛边界
   - 5 选择              按重放 makespan 取优；CP-SAT 复原失败则回退贪心
   - 6 出产物            计划 JSON、帧 CSV、间距报告、布局图、回放页、GUI
```

任何一步失败都返回状态与原因，不返回未经审计的计划。第4步不通过时，程序会退到串行移动通道重试一次；仍然不通过则报告不可行。

# 2 模块与职责

| 模块 | 职责 |
| --- | --- |
| `scenario.py` | 场景schema、`extends`合并、任务输入覆盖、静态校验 |
| `geometry.py` | 机体轮廓、牵引车包络、甲板/舰岛多边形、布局校验 |
| `path_network.py` | 键点网络、A*、Dubins/Reeds–Shepp边、起飞轨迹 |
| `allocator.py` | 单阶段CP-SAT、行程矩阵、保障任务排程 |
| `two_phase.py` | 两阶段CP-SAT、列表调度、调运、门控、并发分支、路径复原 |
| `concurrency.py` | 时间参数化状态、并发检查器、并发排程、窗口校验 |
| `mission.py` | 单阶段计划构建、不动点循环、计划数据结构 |
| `clearance.py` | 最终停放与路径间距审计 |
| `pipeline.py` | 单阶段求解/审计/导出、结果JSON、帧CSV |
| `program.py` | `DeckProgram`、请求解析、结果汇总 |
| `deadlines.py` | 死线与优先级的评估与排序查找 |
| `insertion.py` | 最小扰动插入：冻结边界、回收位枚举、扰动度量 |
| `figure.py` / `viewer.py` / `gui.py` | 布局图、自包含回放、桌面界面 |
| `labels.py` | 中文口径的唯一来源 |
| `rl/contingency*.py` | 特情族实例、策略与训练 |
| `rl/{env,policy,train,dispatch,integration}.py` | 早期标称RL候选（保留，未启用） |

# 3 数据流

## 3.1 行程矩阵

`_load_travel`一次算出三张表：

- `recovery[aircraft][slot] =时长`；
- `relocation[(slot, slot)] =时长`；
- `launch[aircraft][slot] = (最快时长,最快弹射器)`，以及
  `launch_by_runway[aircraft][slot][runway] =时长`（四道独立排队所需）。

建网按机型各一次，约1.1秒。矩阵只用于分配层；路由层的真实时长可能更长，由不动点循环修正。

## 3.2 分配结果

`AllocationResult`包含状态、求解器标识、机位分配、起飞位分配、逐机排程、makespan、目标值、行程矩阵与诊断。两种求解器产出同一结构，所以下游代码不需要区分候选来自哪里。

## 3.3 计划

`MissionPlan`包含场景、分配、最终排程、每条移动的位姿、makespan、有效性、问题列表、迭代次数、起飞轨迹、死线报告。移动按`kind:aircraft`索引，`kind`取`recovery`/`relocate`/`launch`。

## 3.4 审计

`audit_plan`用固定步长重放，逐帧检查两两间距、甲板包含与舰岛距离；`build_clearance_report`再按路径逐1米检查。两者互补：前者覆盖同刻并发，后者更严（逐点）。

# 4 不动点循环

```
schedule ← 分配层的骨架时序
for 最多 3 次:
    按 schedule 的时刻取停放快照，为每条移动规划路径
    schedule' ← 用真实路径时长和并发上限重新排程
    if schedule' 与 schedule 的所有时刻差 < 阈值: break
    schedule ← schedule'
最终移动使用最后一次排程所用的那版路径
```

三点需要注意：

1.路径依赖时刻（障碍是当时停在那里的飞机），时刻依赖路径时长，所以是迭代而不是一次求解。
2.收敛判据是所有时刻变化小于阈值，不是makespan不变。
3.最终计划不能再用新障碍集重规划一次：路径几何变了而时间窗没变，会把检查过的间隙变成0米
   重叠。

# 5 选择与回退

| 情况 | 处理 |
| --- | --- |
| CP-SAT分配不可行 | 直接用贪心 |
| CP-SAT分配可行但路径复原失败 | 回退贪心，记录原因 |
| 两者都可行 | 按重放makespan取小；相等时保留CP-SAT |
| 并发计划审计不通过 | 退到串行移动通道重试一次 |
| 串行仍不通过 | 报告不可行与具体违规 |

`candidate_source`字段记录最终计划来自`baseline`还是`rl`。当前标称场景全部为`baseline`。

# 6 接口面

## 6.1 Python API

```python
from deck_rl_v2.program import DeckProgram, ProgramRequest

request = ProgramRequest.from_json("examples/mission_request_4ac.json")
result = DeckProgram(request).run()
```

`DeckProgram.run()`返回`ProgramResult`，字段与CLI打印的JSON一致。

## 6.2 命令行

`program`（完整程序）、`run`（单阶段）、`validate`（静态校验）、`insert`（特情插入）、`gui`（界面）。参数见《系统输入输出接口说明》。

## 6.3 产物

`_allocation.json`、`_plan.json`、`_frames.csv`、`_clearance.json`、`_summary.json`、`_program.json`、`_layout.svg`/`.png`、`_viewer.html`、15机另有`_events.csv`/`.md`。

# 7 确定性

同一场景、同一参数、同一版本必然产出同一份计划：

-所有集合遍历排序；
-所有平局有显式次级键；
-没有随机数参与决策，`seed`只影响CP-SAT搜索路径；
-路径规划器不含随机重启或采样式规划。

# 8 性能

| 阶段 | 4机 | 15机 |
| --- | --- | --- |
| 建网 | 1.1s | 1.1s |
| 分配（贪心） | < 0.1s | 0.6s |
| 路由与排程 | 2s | 13s |
| 审计与间距 | 1s | 3s |
| 合计 | 3.6s | 18.0s |

CP-SAT预算独立（30~90秒），只约束分配阶段。

# 9 测试

全量380项。与程序方案直接相关的几类：

- schema与校验：字段解析、`extends`、越界与冲突；
-几何：轮廓、包络、越界、舰岛距离；
-路径：Dubins曲率、RS倒车、A*最优性、直行段；
-调度：门控、并发上限、排纪律、弹射器不重叠；
-审计：逐帧、逐路径、调运牵引车、起飞走廊；
-死线与插入：误期报告、惰性EDF、冻结违规、回收位枚举；
-特情族：实例生成、掩码、奖励口径。

# 10 已知限制

1.三档都只有`feasible`，无下界。
2.一号、二号弹射器常态化不可用（走廊与停放排重叠）。
3. CP-SAT目标不含路径几何，4/10机回收段复原失败。
4.并发是采样式安全（0.05分钟调度、0.01分钟审计）。
5.插入是冻结边界重解，不是状态续算。
6.特情策略的训练奖励与判官口径不一致。
7.外部调运计划、单文件请求、HTTP服务、直升机、人员排班未实现。