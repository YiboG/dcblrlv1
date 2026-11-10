# 已有算法的具体框架（V1）


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

本文把当前代码库中已经实现的规则、搜索、强化学习和评测能力组织为一个统一的舰载机回收—保障—放飞一体化求解框架。它描述的是**现有能力的运行边界和组合方式**，不引入尚未实现的求解器。

## 1. 目标与统一判优准则

每个场景从首架回收机到达开始，到最后一架待放飞机完成放飞结束。算法的优化目标采用统一的字典序：

1. 完整可行解优于未完成、死锁或异常解；
2. 两个解都完整可行时，`makespan_min` 更小者优先；
3. 两者相同则保留原有 incumbent，确保结果稳定、可复现。

这一定义由 `src/deck_rl/solution_order.py` 中的 `compare_solution_quality` 和 `select_preferred_solution` 统一执行。任何算法都不得用人为惩罚分替代上述主排序。

## 2. 总体架构

```mermaid
flowchart TB
    C["场景配置：甲板、机型、资源、规则、运动参数"] --> G["场景生成：固定场景或按种子物化"]
    G --> E["DeckOperationEnv：离散事件仿真与硬约束"]

    E --> S["EnvState：只读状态快照"]
    E --> A["candidate_actions：当前有界合法动作目录"]
    E --> L["legal_actions：完整硬约束合法动作集"]

    S --> H["HeuristicPolicy：规则基线"]
    S --> P["MaskedPPOPolicy：关系图动作评分"]
    A --> H
    A --> P

    H --> R["直接策略求解：Heuristic / Random"]
    P --> D["直接策略求解：Masked PPO"]
    H --> B["Safe Beam：规则 incumbent + 分支搜索"]
    P --> B
    H --> N["Relation-guided LNS：邻域破坏与修复"]
    P --> N

    B --> O["SolverOutcome：统一排程与指标"]
    N --> O
    R --> O
    D --> O
    O --> V["评测、审计产物与可视化"]

    N -. "被接受的改进偏好" .-> T["RelationRankTrainer"]
    T -. "更新检查点" .-> P
    H -. "行为克隆示范" .-> Q["PPOTrainer"]
    Q -. "更新检查点" .-> P
```

框架的核心原则是：**环境是唯一的可行性来源，算法只在环境给出的合法动作上做选择。** 因而规则、PPO、Beam 和 LNS 都不能绕过几何、资源、时序和放飞屏障约束。

## 3. 基础层：场景、环境与硬约束

### 3.1 输入

默认配置为 `configs/ford_one_stop.yaml`，其中定义：

- 甲板边界、禁入区、停车区、跑道与候选机位；
- 飞机类别、初始飞机、待回收飞机和待放飞飞机；
- 加油、挂/卸弹、惯导等保障任务的时长、资源容量和前序关系；
- 回收间隔、调运速度、转向限制、路径安全间隔和放飞通道约束；
- 场景采样种子及每个区域的连续候选停车点数量。

`scenario_generator.py` 将模板物化为带 `scenario_fingerprint` 的场景清单。同一评测 case 只物化一次，所有算法使用同一份场景，而不是各自随机生成。

### 3.2 环境接口

所有求解器只依赖 `DeckEnvironment` 协议（`src/deck_rl/interface.py`）：

```python
frame = env.reset(seed=seed)
state = env.observe()                    # 只读 EnvState
actions = env.candidate_actions()        # 给策略/搜索的有界合法目录
all_legal = env.legal_actions()          # 完整合法目录，仅用于审计或候选筛选
next_state = env.step(actions[index]).state

branch_env = env.fork()                  # 独立快照，供 Beam/LNS 试探
dedup_key = env.state_key()              # 搜索状态去重
schedule = env.summary()                 # 排程与硬约束审计信息
```

`EnvState` 是不可变快照，包含飞机、任务、资源、机位、跑道、到达事件、当前时间、全局放飞屏障和终止状态。求解器不访问环境私有容器。

### 3.3 强制执行的可行性规则

环境仅把满足下列约束的动作暴露给算法：

- 机位、甲板边界、固定障碍和已停飞机的几何可行性；
- 调运路径的转向限制、完整机体包络检查、时空预约和冲突检查；
- 保障资源容量、任务前序关系、飞机移动期间不得启动保障；
- 回收流程、停放流程及“所有回收机完成停放”条件；
- 所有待放飞飞机保障完成后才打开的全局放飞屏障；
- 跑道可用性、放飞通道、并发放飞调运上限。

目前的决策动作包括 `PARK`、`START_TASK`、`RELOCATE`、`LAUNCH` 和时间推进类动作。非法动作不会进入策略分布和搜索分支，而不是在奖励函数中事后惩罚。

## 4. 算法层：已实现算法及定位

| 算法标识 | 代码入口 | 作用 | 是否有规则保底 | 推荐用途 |
|---|---|---|---|---|
| `heuristic` | `HeuristicPolicy` | 关键路径与规则排序的确定性构造解 | 它本身就是基线 | 基线、快速可行排程、生成专家轨迹 |
| `random` | `RandomMaskedPolicy` | 在合法动作目录中随机选择 | 否 | 仅用于消融与环境健壮性检查 |
| `ppo` | `MaskedPPOPolicy` | 关系图编码的直接动作策略 | 否 | 训练研究、策略能力诊断 |
| `beam` | `BaselinePreservingBeamSolver` | 规则 incumbent 上的有限宽度分支搜索 | 是 | 有时限的安全增强求解 |
| `lns` | `RelationGuidedLNSSolver` | 规则 incumbent 上的关系引导大邻域搜索 | 是 | 更充分时间预算下的局部改进 |

`DeterministicMotionPlanner` 是环境的运动规划支撑层，不是与上述算法并列的排程求解器：它为回收、调运和放飞动作提供可行路径检查。

## 5. 各算法的具体运行框架

### 5.1 规则启发式：可行 incumbent 生成器

规则策略是所有安全搜索算法的共同基线。其职责是从当前状态的合法目录中，按确定性优先级选择动作，生成一条完整且可审计的排程。

```text
env = initial environment
while not env.observe().done and steps < max_steps:
    A = env.candidate_actions()
    if A is empty: break
    a = HeuristicPolicy.choose(env.observe(), A)
    env.step(a)
return env.summary()
```

规则排序综合任务剩余工作量、关键路径、回收/放飞阶段、资源竞争和过渡区域距离等信息。它同时承担三项角色：

1. 生成可复现的业务基线；
2. 为 Beam 生成 incumbent，并在搜索结束时补全前缀；
3. 为 PPO 行为克隆和 LNS 后缀修复提供专家动作。

### 5.2 Masked PPO：关系图动作评分器

`build_observation(state, actions)` 将状态和变长动作目录编码为异构图观测：飞机、任务、资源、机位、跑道分别编码，动作通过索引直接关联其实体。`MaskedPPOPolicy` 输出每个候选动作的 logit 与状态价值。

```text
state, actions = env.observe(), env.candidate_actions()
graph = build_observation(state, actions)
logits, value = policy(graph)
action_index = policy.act(graph, deterministic=True)
env.step(actions[action_index])
```

训练由 `PPOTrainer` 完成：

- 奖励是事件时间增量的负值，成功回合的累计奖励等于负的 makespan；
- 使用 GAE、策略裁剪、价值裁剪和优势标准化；
- 可先用规则轨迹做行为克隆，再进行 PPO 更新；
- 以固定验证集执行“成功数不低于规则，再最小化 regret”的 checkpoint 选择；
- 训练、验证、测试和行为克隆使用隔离的种子区间。

直接 `ppo` 求解器适合研究比较，但它没有 incumbent 保底。运行任务时，优先将 PPO 检查点作为 Beam 或 LNS 的**动作/邻域排序器**，而不是唯一控制器。

### 5.3 Safe Beam Search：有限预算的安全增强

Beam 的输入是初始环境、规则策略、可选 PPO scorer 和显式搜索预算。其流程为：

```text
I = rollout(HeuristicPolicy, env.fork())       # 规则 incumbent
frontier = {initial environment}
best_search = None

while frontier is not empty and expansions < max_expansions:
    node = pop_best(frontier)
    A = node.env.candidate_actions()
    scores = rule scores or PPO logits
    B = top branch_width actions, with rule action retained
    for action in B:
        child = node.env.fork(); child.step(action)
        deduplicate by child.state_key()
        add child to beam of width beam_width
        if child completes: best_search = prefer(best_search, child)

complete selected frontier prefixes with rule rollouts
return prefer(I, best_search)
```

节点排序使用当前时间、剩余保障关键路径/资源工作量下界和引导代价；同一 `state_key` 只保留更优节点。`max_expansions` 是明确的 anytime 上界，预算耗尽也会安全返回 incumbent 或更优的完整搜索解。

若规则 incumbent 成功，Beam 输出满足：成功不劣于规则，且 `makespan` 不大于规则。此保证来自最终 `select_preferred_solution`，不依赖 PPO 的正确性。

### 5.4 Relation-guided LNS：可审计的局部改进

LNS 在完整规则方案上做“冻结前缀—破坏一个决策—修复后缀”的循环。当前已经覆盖四类物质决策邻域：

- `PARK`：同一回收机重选合法停车位；
- `START_TASK`：改变资源竞争下的任务起始顺序；
- `RELOCATE`：改变调运顺序或目标；
- `LAUNCH`：改变待放飞飞机或跑道使用顺序。

```text
I = rollout(HeuristicPolicy, env.fork())
for iteration in 1..iterations:
    N = rank_and_select_neighborhoods(I, relation scorer)
    for neighborhood in N:
        prefix = replay actions before destroyed decision
        for compatible alternative in top alternatives:
            candidate = repair(prefix, alternative)
            # repair = rule 后缀，或小预算 Beam 后缀
            if candidate is strictly better than I:
                I = candidate
                record preferred action pair
                break
return compare final I with original rule incumbent
```

修复失败、重复解、持平解或变差解均不会替换 incumbent。结果额外记录：生成邻域数、修复次数、成功修复次数、每轮接受情况及被接受的偏好样本。

`repair_expansions > 0` 时，LNS 修复阶段可调用小预算 Beam；否则采用规则后缀修复。与 Beam 一样，LNS 的最终输出保留原始规则方案参与比较，因此规则成功时保持“不差于规则”的安全边界。

### 5.5 LNS 偏好学习闭环

每个被接受的 LNS 改进记录为：状态、完整候选动作集、规则动作索引、改进动作索引、是否挽救失败解和 makespan 收益。`RelationRankTrainer` 使用这些样本训练 margin ranking loss，并辅以少量改进动作行为克隆损失。

```mermaid
flowchart LR
    B["规则 incumbent"] --> L["Relation-guided LNS"]
    L -->|"仅保存被接受改进"| P["偏好样本"]
    P --> R["RelationRankTrainer"]
    R --> C["关系策略检查点"]
    C -->|"排序，不直接越权执行"| L
    C -->|"分支排序"| S["Safe Beam"]
```

这形成“规则保证可行性—搜索发现改进—学习提高搜索排序—保底选择防退化”的闭环。

## 6. 统一求解器框架与扩展点

所有内置算法已接入 `SolverRegistry`。统一协议如下：

```python
class Solver(Protocol):
    def solve(self, environment: DeckEnvironment) -> SolverOutcome: ...

@dataclass(frozen=True)
class SolverOutcome:
    schedule: Mapping[str, Any]
    algorithm: str
    label: str
    metrics: Mapping[str, Any]
```

最终排程在 `solver` 字段中附加固定契约：

```json
{
  "solver": {
    "contract": "deck-ops/solver-result",
    "schema_version": 1,
    "name": "beam",
    "label": "Safe Beam Search",
    "metrics": {}
  }
}
```

因此新算法只需实现 `solve(environment)`，通过注册表注册工厂，即可自动接入统一 CLI、评测产物和可视化，无需复制环境或输出格式代码。第三方扩展也可通过 Python entry-point 组 `deck_rl.solvers` 被发现。

## 7. 运行模式与参数边界

### 7.1 建议的运行选择

| 场景 | 使用算法 | 原因 |
|---|---|---|
| 需要快速、确定、可解释的排程 | `heuristic` | 最小运行开销，适合作为业务基线 |
| 需要在严格时间预算内改进，并保持可行结果 | `beam` | 有 `max_expansions` 的 anytime 预算与规则保底 |
| 有较多计算时间，重点改善局部决策 | `lns` | 多轮邻域破坏/修复，可选小 Beam 修复 |
| 训练、消融或诊断神经策略本身 | `ppo`、`random` | 不作为默认安全部署路径 |
| 客观比较全部已实现算法 | `benchmark` | 同场景、同预算、同契约的成对评测 |

### 7.2 统一 CLI 示例

```powershell
$env:PYTHONPATH = 'src'

# 规则基线
python -m deck_rl.cli solve --algorithm heuristic --seed 42 `
  --recovery-count 3 --output output/schedules/heuristic_seed42.json

# PPO 只作为 Beam 分支排序器；没有 checkpoint 时 Beam 使用规则排序
python -m deck_rl.cli solve --algorithm beam --seed 42 `
  --checkpoint output/checkpoints/grid_v3_constrained_best.pt `
  --solver-option beam_width=4 --solver-option branch_width=2 `
  --solver-option max_expansions=128 --solver-option completion_rollouts=1 `
  --output output/schedules/beam_seed42.json

# 关系引导 LNS；修复阶段启用小预算 Beam
python -m deck_rl.cli solve --algorithm lns --seed 42 `
  --checkpoint output/checkpoints/relation_lns_rank_smoke.pt `
  --solver-option iterations=2 --solver-option neighborhoods=4 `
  --solver-option alternatives=1 --solver-option repair_expansions=16 `
  --solver-option repair_beam_width=2 --solver-option repair_branch_width=2 `
  --output output/schedules/lns_seed42.json
```

内置 solver 名称为 `heuristic`、`random`、`ppo`、`beam`、`lns`。`ppo` 需要 `checkpoint`；`beam` 和 `lns` 的 checkpoint 是可选的引导器，而不是可行性判定器。

## 8. 训练、验证与正式评测闭环

### 8.1 PPO 训练

1. 用规则策略生成跨 3/4/5 架回收机规模的行为克隆示范；
2. 使用课程学习训练 Masked PPO；
3. 每个验证周期在固定验证 case 上与规则成对比较；
4. 仅当成功数不低于规则时，才可把更低 regret 的模型保存为 best checkpoint；
5. 最终仅在隔离测试种子上报告结论。

### 8.2 LNS 排序器训练

1. 在训练种子上运行 incumbent-preserving LNS；
2. 只提取严格接受的局部改进；
3. 调用 `train-lns-ranker` 训练关系动作排序器；
4. 在独立种子上用 `evaluate-lns` 检查每场景保底断言及 regret。

### 8.3 统一 benchmark

```powershell
$env:PYTHONPATH = 'src'
python -m deck_rl.cli benchmark `
  --algorithms heuristic ppo beam lns `
  --checkpoint output/checkpoints/grid_v3_constrained_best.pt `
  --episodes 12 --recovery-counts 3 4 5 --seed-base 860000 `
  --max-env-steps 1000 --beam-width 4 --branch-width 2 `
  --max-expansions 64 --lns-iterations 2 --neighborhoods 4 `
  --output-dir output/benchmarks/unified_baseline
```

评测器对每个算法运行同一已物化场景，并输出：

- `evaluation.json`：版本化协议、场景指纹、参数哈希、逐 run 结果和成对比较；
- `runs.csv`：扁平化运行指标；
- `report.md`：人工审阅报告；
- `scenarios/` 与 `schedules/`：可回放场景及各算法排程。

`max_env_steps` 是单次 solver run 的共享显式环境转移预算，包含搜索 fork、补全、回放和修复；墙钟时间单独记录，且只计 `solver.solve` 区间。

## 9. 上线前的必过门槛

任一候选版本要声明“优于规则”，至少需要同时满足：

1. 在所有独立测试场景上，若规则方案成功，则 Beam/LNS 的 `guarantee_satisfied` 为真；
2. 候选算法的成功数不低于规则；
3. 与同场景规则解相比，成功样本的平均 `makespan regret < 0`；
4. regret 的 95% 置信区间上界小于 0；
5. 每个报告都保存配置哈希、检查点哈希、场景指纹、求解参数和原始排程，以支持复现与复盘。

若只满足安全保底而没有通过 2–4，则可表述为“已验证不劣于规则的安全搜索流程”，不能表述为“统计上优于规则”。

## 10. 当前实现边界

- 运动规划层当前是可替换的确定性工程实现；未来可在不改变 `DeckEnvironment` 和 `Solver` 契约的前提下替换为 Hybrid A*、SIPP/CBS 等更高保真模块。
- Beam 和 LNS 是两个独立、可选的保底求解器；当前没有把“先全局 Beam、再以该 Beam 结果作为 LNS 初始解”封装成新的单一 solver。
- 当前 LNS 邻域覆盖停车、任务起始、调运和放飞决策；更复杂的多飞机联合重排应作为后续邻域扩展，通过同一 incumbent 选择器接入。
- 直接 PPO 的价值在于学习排序和生成候选，不替代环境硬约束，也不单独提供工程部署的安全保证。
