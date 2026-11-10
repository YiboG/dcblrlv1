# 环境模块接口与依赖边界


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 设计目标

`DeckOperationEnv` 只负责场景状态、事件时钟、硬约束、奖励和状态转移。规则策略、强化学习策略以及观察编码器不得读取环境的可变运行时容器，也不得调用环境私有方法。

允许的依赖方向为：

```text
CLI / SolverRegistry / PPO / 规则策略
          |
          v
interface.py（EnvState、StepResult、协议）
          ^
          |
DeckOperationEnv -> domain / geometry / planner / config
```

环境不能导入 `baseline.py`、`observation.py`、`policy.py` 或 `ppo.py`。

## 公共交互接口

- `reset(seed) -> EnvironmentFrame`：重建初始状态，返回不可变状态和候选动作。
- `observe() -> EnvState`：无副作用地取得不可变状态快照。
- `legal_actions() -> tuple[Action, ...]`：返回满足当前硬约束的完整动作目录。
- `candidate_actions() -> tuple[Action, ...]`：返回供当前训练使用的有界搜索目录。
- `step(action) -> StepResult`：执行合法动作，返回下一状态、候选动作、奖励和终止信息。

`valid_actions()` 仅用于兼容旧调用，等价于 `list(candidate_actions())`。新代码不应继续依赖它。

## 合法动作与候选动作

完整合法动作只由以下条件决定：

- 飞机、任务和资源当前状态；
- 保障前置关系和资源容量；
- 回收、调运和放飞阶段屏障；
- 甲板、机位、障碍物、飞机包络和路径冲突；
- 转向、跑道、并发滑行及运动预约约束。

候选动作在合法动作基础上增加搜索规模控制：

- 回收机位前瞻可行性屏蔽；
- 只为当前具有调运意义的飞机生成调运动作；
- 每架飞机只保留配置数量的最近可达调运目标。

候选筛选不是合法性的定义。智能体需要研究完整决策空间时，应显式调用 `legal_actions()`。

## 不可变状态

`EnvState` 由冻结的数据类、元组和 `frozenset` 构成。它包含飞机、任务、资源、机位、跑道、阶段屏障、事件/运动数量和终止状态，但不暴露环境使用的字典、集合、事件堆或路径规划器。

观察编码器和规则策略只接收 `EnvState + Action`：

```python
state = env.observe()
actions = env.candidate_actions()
observation = build_observation(state, actions)
index = policy.choose(state, actions)
result = env.step(actions[index])
```

## 奖励与终止语义

普通转移奖励为负的仿真时间增量：

```text
reward = -(next_time - current_time)
```

死锁在 `reset()` 或 `step()` 的转移边界判定。`observe()`、`legal_actions()` 和 `candidate_actions()` 都是无副作用查询。达到 `max_time_min` 记为 `truncated=True`；正常完成或其他不可恢复死锁记为 `terminated=True`。

## 扩展规则

新增策略时实现 `ActionSelector`，不要让策略接收具体 `DeckOperationEnv`。新增观察编码器时只依赖 `EnvState`。行为克隆专家通过参数注入 `PPOTrainer.behavior_clone()`，PPO 核心不得实例化具体规则策略。

完整求解算法实现 `Solver` 并返回 `SolverOutcome`。内置算法和通过
`deck_rl.solvers` entry-point 发现的外部算法都由 `SolverRegistry` 创建；统一 CLI
只负责加载场景、传递算法选项和写出标准调度结果，不包含算法分支。

## V1 契约冻结

环境改造第一阶段已经为配置、公共环境帧、动作、单步结果、场景清单、调度结果和
可视化载荷增加显式版本及黄金快照。后续模块拆分必须遵循
[环境改造第一阶段说明](environment_refactor_phase1.md)中的兼容和版本升级规则。
