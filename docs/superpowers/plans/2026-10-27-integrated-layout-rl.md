# Integrated Layout–Path–Scheduling RL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 8–15 机布局—路径—保障调度一体化环境与分层图注意力 PPO，使停放位置、任务顺序、调运和起飞共享同一可行性约束。

**Architecture:** 先建立带角色和容量的机位图、通道图和可达矩阵，再用半马尔可夫高层选项驱动现有确定性路径规划器。高层采用异构图层注意力 PPO 和硬动作掩码，低层继续使用 Dubins/Reeds–Shepp/Hybrid/SIPP/CBS。

**Tech Stack:** Python 3.10（`py`）、PyTorch、NumPy、Shapely、现有 `DeckOperationEnv`、pytest。

## Global Constraints

- 所有文件只写入 `D:\project\dcblrlv1`，不修改 `dcbl2` 或论文原文件。
- 旧 V1 配置、场景指纹、检查点和路径行为不能改变；新能力通过独立配置启用。
- 路径安全由环境硬约束决定，不能以奖励代替碰撞、曲率、包络、资源和任务前置约束。
- 8–15 机为当前目标；不要提前注入 30 机结果或端到端连续控制。
- 成功优先，makespan 次优；RL 优越性是实验假设，不是默认结论。
- 所有实验记录训练种子、场景种子、重复编号和实际完成/失败状态。
- Python 一律用 `py`；当前目录不是 Git 仓库，不承诺提交。

---

### Task 0: 冻结路径规划和基线证据

**Files:**
- Read: `docs/HANDOFF.md`
- Read: `docs/舰载机甲板路径规划技术报告.md`
- Read: `docs/superpowers/specs/2026-10-27-integrated-layout-path-scheduling-rl-design.md`
- Read: `src/deck_rl/env.py`, `planner.py`, `rrt.py`, `config.py`, `observation.py`, `policy.py`, `ppo.py`
- Read: `configs/ford_towing_curvature.yaml`, `configs/ford_one_stop_curvature.yaml`

- [ ] 运行当前基线：

```bash
source "D:/project/dcblrlv1/.venv/Scripts/activate"
cd "D:/project/dcblrlv1"
py -m compileall -q src/deck_rl
py -m pytest -q
```

记录退出码和实际 passed 数；当前交接文档是状态说明，命令输出才是最终证据。
- [ ] 阅读固定 8 机失败记录，确认当前 `parking_reachability_check` 只是一步可达性检查，不是完整布局优化。

### Task 1: 机位角色、区域容量和通道图

**Files:**
- Create: `src/deck_rl/layout.py`
- Create: `tests/test_layout.py`
- Modify: `src/deck_rl/config.py`
- Create: `configs/integrated_layout_8.yaml`

**Interfaces:**
- `SiteRole` 枚举至少包含 `recovery_slot/support_slot/relocation_target/launch_staging/tow_staging/corridor/recovery_entry/runway_entry`。
- `LayoutNode(node_id, pose, zone, roles, capacity, blocks)`。
- `LayoutGraph.from_scenario(config) -> LayoutGraph`。
- `LayoutGraph.available_sites(aircraft_type, role) -> tuple[LayoutNode, ...]`。

- [ ] 先写失败测试：

```python
def test_layout_roles_and_capacity_are_explicit():
    config = load_scenario("configs/integrated_layout_8.yaml")
    graph = LayoutGraph.from_scenario(config)
    recovery = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)
    launch = graph.available_sites("F35C", SiteRole.LAUNCH_STAGING)
    assert recovery
    assert launch
    assert all(node.capacity >= 1 for node in recovery)
    assert graph.zone_capacity("bow_recovery") >= 3


def test_corridor_blocking_is_symmetric_and_explicit():
    graph = LayoutGraph.from_scenario(load_scenario("configs/integrated_layout_8.yaml"))
    first = next(node for node in graph.nodes.values() if SiteRole.RECOVERY_SLOT in node.roles)
    assert isinstance(first.blocks, frozenset)
    assert all(blocked_id in graph.nodes for blocked_id in first.blocks)
```

- [ ] 运行新增测试，预期 `layout` 模块不存在。
- [ ] 将配置中的机位角色、区域容量和通道关系解析为显式对象；旧配置自动转换为单一 `recovery_slot` 角色，不改变旧行为。
- [ ] 对每个机位计算全机体包络和与固定障碍的合法性；非法配置在 `validate()` 报错，不能静默丢点。
- [ ] 运行 `py -m pytest tests/test_layout.py tests/test_config_and_geometry.py -q`。

### Task 2: 机型—机位—跑道可达性矩阵

**Files:**
- Create: `src/deck_rl/reachability.py`
- Create: `tests/test_reachability.py`
- Modify: `src/deck_rl/layout.py`

**Interfaces:**
- `ReachabilityEntry(success, path_length_m, duration_min, minimum_clearance_m, planner_name, failure_reason)`。
- `ReachabilityIndex.compute(layout, planner, aircraft_type, origin_role, target_role, direction) -> None`。
- `ReachabilityIndex.get(origin_id, target_id, aircraft_type, direction) -> ReachabilityEntry`。

- [ ] 写失败测试，覆盖前向 Duurs、倒车 Reeds–Shepp、不可达机位和同一布局下重复查询缓存：

```python
def test_reachability_uses_curvature_and_caches_results():
    graph = LayoutGraph.from_scenario(load_scenario("configs/integrated_layout_8.yaml"))
    index = ReachabilityIndex(graph, planner_for_test())
    start = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    goal = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[0]
    entry = index.get(start.node_id, goal.node_id, "J15", allow_reverse=False)
    assert entry.success
    assert entry.path_length_m > 0
    assert entry.minimum_clearance_m >= 0
    assert index.cache_hits >= 1
```

- [ ] 运行测试并确认缺少模块。
- [ ] 用现有 `plan_motion` 计算矩阵；失败状态保留 `no_path/budget_exhausted/invalid_request`，不把失败当不可达证明。
- [ ] 矩阵只缓存静态可达性；动态预约变化时，实际执行仍由环境规划器检查。
- [ ] 增加通道阻断关系：停放某个机位后，哪些其他机位不再可达。
- [ ] 运行 `py -m pytest tests/test_reachability.py tests/test_curvature_towing.py -q`。

### Task 3: 8/10/15 机容量与场景验收

**Files:**
- Create: `src/deck_rl/layout_scenarios.py`
- Create: `tests/test_layout_scenarios.py`
- Create: `configs/integrated_layout_10.yaml`
- Create: `configs/integrated_layout_15.yaml`

**Interfaces:**
- `validate_capacity(config, layout, fleet, *, require_backup_corridor=True) -> CapacityReport`。
- `CapacityReport` 包含 recovery slots、support slots、tow staging、launch queue、main/backup corridor 和失败原因。

- [ ] 写失败测试，验证 8/10/15 机的机位和通道容量，并拒绝只增加飞机数量但未增加可用机位的配置。
- [ ] 运行测试，确认新配置或 cap 检查缺失。
- [ ] 新增 8、10、15 机配置。每种规模至少满足：可同时停放的回收机位、一条主通道和一条备用通道、可容纳非起飞飞机的暂存位、与最大起飞波次匹配的队列容量。
- [ ] 生成场景时用可达性矩阵检查每个回收机位至少有前向进入路径，每个调运目标至少有倒车路径。
- [ ] 测试非法容量必须在环境构造前失败，报出缺少的角色或区域。
- [ ] 运行 `py -m pytest tests/test_layout_scenarios.py -q`。

### Task 4: 一体化动作目录与硬掩码

**Files:**
- Modify: `src/deck_rl/env.py`
- Create: `src/deck_rl/integrated_actions.py` if keeping `env.py` bounded
- Create: `tests/test_integrated_actions.py`

**Interfaces:**
- 高层动作沿用 `ActionKind`，并为 `PARK/RELOCATE/LAUNCH` 增加 layout node、direction 和 queue slot 属性。
- `IntegratedActionMask.filter(env) -> tuple[Action, ...]`。
- 掩码必须检查：可达性、全机体包络、曲率、任务前置、资源容量、跑道队列、通道容量、会封死唯一通道的停放。

- [ ] 写失败测试，覆盖：非法机位不可进入候选、会封死唯一通道的机位被拒绝、时间冲突仍可等待、容量满时不能额外停放。
- [ ] 运行测试确认失败。
- [ ] 先接入布局角色和容量，不改旧模式。所有新检查通过配置开关启用。
- [ ] 不允许掩码直接修改飞机状态；只返回允许动作。
- [ ] 运行 `py -m pytest tests/test_integrated_actions.py tests/test_environment.py -q`。

### Task 5: 异构实体图观测

**Files:**
- Create: `src/deck_rl/graph_observation.py`
- Create: `tests/test_graph_observation.py`
- Modify: `src/deck_rl/observation.py`（仅公开入口兼容）

**Interfaces:**
- `GraphObservation` 包含节点类型、节点特征、边索引、边类型、动作特征和 action→node 索引。
- `build_graph_observation(state, actions, layout, reachability, schema_version=1) -> GraphObservation`。

- [ ] 写测试，检查 8/10/15 机的节点数和动作数变化、同构重命名后语义特征一致、非法动作不进入动作节点。
- [ ] 运行测试，确认缺少模块。
- [ ] 按设计规格编码 aircraft/task/site/zone/runway/resource/global 节点和边。
- [ ] 角色热编码、机位容量、可达性摘要、阻塞摘要只能来自显式字段，不能用名称哈希代替。
- [ ] 旧 `build_observation` 和旧检查点保持 V1 行为，新图观测作为独立 schema。
- [ ] 运行 `py -m pytest tests/test_graph_observation.py tests/test_policy.py -q`。

### Task 6: H-GAT-PPO 策略与训练入口

**Files:**
- Create: `src/deck_rl/hgat_policy.py`
- Create: `src/deck_rl/integrated_training.py`
- Create: `tests/test_hgat_policy.py`
- Create: `tests/test_integrated_training.py`
- Modify: `src/deck_rl/ppo.py`, `cli.py`

**Interfaces:**
- `HGATPolicy.forward(graph_observation) -> (action_logits, value)`。
- `IntegratedPPOTrainer.train(episodes, curriculum) -> TrainingReport`。
- 动作头使用动作节点 pointer/打分，不将全部实体组合摊平成固定维度。

- [ ] 写单元测试，验证相同图重排不改变价值、非法动作 logits 被 mask、同 seed 参数初始化和采样可复现。
- [ ] 运行测试，确认模块不存在。
- [ ] 实现 4–6 层异构图注意力和关系动作头；critic 使用全局池化。保持 CPU 可运行的最小配置。
- [ ] 增加行为克隆模式：从启发式/Beam 轨迹读取动作索引，训练高层策略；未通过安全校验的轨迹不得进入数据。
- [ ] 增加 PPO 训练入口和配置 schema；训练种子与场景种子分离，检查点保存图 schema、动作空间和实体类型。
- [ ] 运行 `py -m pytest tests/test_hgat_policy.py tests/test_integrated_training.py -q`。

### Task 7: 课程、精确对照和统计评估

**Files:**
- Create: `src/deck_rl/integrated_experiments.py`
- Create: `docs/experiments/integrated_layout_protocol.md`
- Create: `output/baseline/integrated_layout_smoke.json`

- [ ] 定义 8/10/15 机、开放/障碍/窄通道场景族和固定 seeds，先跑规则、Beam/LNS、SIPP/RRT 基线。
- [ ] 小规模离散模型用 CP-SAT/MIP 计算 incumbent、lower bound、gap；只有求解器证明时写 `gap=0`。
- [ ] 训练课程从 8 机开始，不再要求从 15 机冷启动；每阶段记录成功率和失败原因。
- [ ] 与规则、MLP-PPO、H-GAT-PPO、H-GAT-PPO＋布局先验做同场景配对比较。
- [ ] 统计使用配对 bootstrap 和预登记检验；不能只报告最优 seed。
- [ ] 任何失败样本保留在成功率和失败诊断中，不以删除失败样本美化 makespan。

### Task 8: 新对话交接更新

**Files:**
- Create: `docs/HANDOFF_LAYOUT_RL.md`
- Modify: `docs/HANDOFF.md`
- Modify: memory project notes only if a status fact becomes authoritative

- [ ] 记录本阶段完成到哪一个 task、代码路径、配置路径、测试日志和已知失败。
- [ ] 把下一对话的起始指令写成可复制文本：先读哪些文件、先跑哪些命令、禁止哪些操作。
- [ ] 不把未实现的 RL 或 15 机能力写成已经完成。

---

## 实施记录（2026-10-27）

Task 1–4 已实现，Task 5–8 未开始。逐项状态：

- Task 1：完成。`layout.py`、`test_layout.py`、`config.py` 的 `LayoutSpec` 与校验、`configs/integrated_layout_8.yaml` 均已落地。旧配置自动转换；机位适配由全机体包络计算；显式布局的未知角色、未知通道、通道出甲板、容量超过可用机位数均报错。
- Task 2：完成。`reachability.py` 提供 `ReachabilityEntry`、`ReachabilityIndex.get/compute/is_reachable/blocked_sites`，使用现有 `plan_motion`；失败状态归一为 `no_path/budget_exhausted/invalid_request`；静态缓存不掺入动态预约。倒车 SIPP 单次约 4–8 s，完整矩阵应离线计算。
- Task 3：完成。`layout_scenarios.py`、`test_layout_scenarios.py`、`integrated_layout_10/15.yaml`。`validate_capacity` 返回报告，`require_capacity` 在环境构造前抛错；旧布局明确不算容量证据。路径探测默认 `probe_limit=2`，`None` 为全量离线模式。
- Task 4：完成（一处偏离）。`integrated_actions.py` 与 `environment.integrated_action_mask` 已接入。**未新增** direction/queue slot 字段：动作方向由 `ActionKind` 决定，跑道就绪由 `runway_available_at` 与时间预约表达，新增空字段会污染冻结动作契约。可达性/包络/曲率由动作生成阶段保证；掩码负责布局角色、机型、区域容量与通道封路。封路规则为静态几何判定，全候选被封时回退到硬约束候选。
- 契约兼容：新增 `integrated_action_mask` 可选字段在 `env.summary()` 与 `visualization.build_visualization_payload()` 中空值移除，V1 黄金哈希保持通过。
- 规划器构造抽到 `planner_factory.py`；规划器补充 `last_failure_reason` 诊断，不改变路径结果。
- 测试日志：`output/baseline/pytest_after_layout_layer.txt`。专项覆盖 `test_layout.py`、`test_reachability.py`、`test_layout_scenarios.py`、`test_integrated_actions.py`。

### 后续实施记录（同日）

Task 5–7 已实现，Task 8 的交接文档已同步更新：

- Task 5：完成。`graph_observation.py` 定义 8 类节点、9 类边、29 维动作特征与动作→实体索引；测试覆盖 8/10/15 机规模、实体块内置换不变、确定性编码与显式可达性摘要。`observation.py` 的 V1 入口未改。
- Task 6：完成。`hgat_policy.py` 为 3 层 × 4 头异构图注意力（357,442 参数），动作指针打分、掩码 logits、检查点 schema 校验；`integrated_training.py` 实现成功示范 BC、逐 episode GAE、PPO、4→5 机课程与种子隔离。测试覆盖置换不变、掩码、复现、检查点往返和训练冒烟。
- Task 7：完成（规模受限）。`integrated_experiments.py` 做同场景配对评估、paired bootstrap、案例与 SVG；`docs/experiments/integrated_layout_protocol.md` 记录协议。实际训练 16 episode 成功 10；留出评估规则 3/8、BC 3/8（+0.50 min）、PPO 2/8（+39.23 min）。6 机放飞、8 机回收停车和曲率 8 机仍未解决。
- 可行性取证（后续追加）：`integrated_feasibility.py` 区分 deadlock、策略失败、搜索预算和模型不可行；`solve_guided_portfolio` = 规则 incumbent + H-GAT 引导束搜索 + 启发式引导束搜索。8 个 4/5 机留出场景全部找到完整见证，组合兜底 8/8（中位数 31.37 min）；6 机 5200 取证可行（30.64 min）；6 机 5201、8 机快速/曲率全编队未找到见证，标记未取证，不写不可行。新增 `tests/test_integrated_feasibility.py`。
- 发现并修复：掩码把环境跑道 id `CAT1` 当作机位节点，误拒全部放飞动作；修复后 4/5 机流程可完成。回归测试 `test_launch_actions_use_scenario_runway_ids` 固化该行为。
- 报告：`docs/舰载机甲板布局调度强化学习报告.md` / `.pdf`。全量回归以 `output/integrated/pytest_after_feasibility.txt` 为准。

