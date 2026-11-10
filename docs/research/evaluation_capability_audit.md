# 当前评估能力审查与正式实验前置条件

日期：2026-10-26  
方式：只读静态代码审查；未把文档声明当作已运行能力。

## 已具备

- `benchmark` 对每个 case 只物化一次场景，再让各算法在独立环境实例中运行，保存相同场景指纹：`src/deck_rl/evaluation.py:729-849`。
- 场景指纹基于完整解析配置的规范 JSON 和 SHA-256：`src/deck_rl/contracts.py:66-93`。
- 统一 benchmark 已报告完成、死锁、错误、makespan 分布、胜/平/负、双方失败和墙钟分布。
- PPO/Search/LNS 专用评估已有配对 regret、CI 和 success-first 判据。
- 当前内置求解器为 heuristic、random、ppo、beam、lns；串行双 PPO、动态路径 RL、SIPP/RRT/CBS 尚不是现有可运行对照。

## 关键差距

### 数据隔离与规模

- `EvaluationCase` 只有种子和数量字段，没有 split、场景族、动态事件和 lockbox：`src/deck_rl/ppo.py:20-52`。
- 替换种子只记录请求/实际种子和重试，没有跨 split 碰撞检查：`src/deck_rl/evaluation.py:383-411`。
- 同一 `--seed` 同时影响训练随机性和各 split 场景偏移，不能直接实现“不同训练种子共享固定测试集”：`src/deck_rl/cli.py:261-365`。
- `deck_scale_10_to_30` 每个规模只有一个 case，不等于每规模多样本推断：`src/deck_rl/experiment_suites.py:40-64`。
- 固定模板的多个种子可能对应同一场景，不能作为独立随机样本。
- `EvaluationCase.initial_count` 和 `launch_count` 虽定义在 `src/deck_rl/ppo.py:20-29`，但环境构造只传入 `case.seed` 和 `case.recovery_count`；正式使用这些字段前必须修复，否则不同名义场景可能被重复计为独立样本。
- 回收准入使用规则策略见证，只是回收阶段充分条件，不是全任务可完成性证明：`src/deck_rl/scenario_generator.py:274-286`。

### 统计口径

- 统一 benchmark 的成功为 `status=complete` 且 makespan 非空：`src/deck_rl/evaluation.py:152-155`；PPO/SearchTrajectory 使用 `done and not deadlocked`，定义需要统一。
- 当前 regret 是相对同场景规则的差值，不是相对最优解的 optimal gap，且只在双方成功样本计算：`src/deck_rl/ppo.py:681-693`。
- 当前 regret CI 为 `mean ± 1.96*sample_std/sqrt(n)`，不是 Student-t、bootstrap 或聚类区间：`src/deck_rl/ppo.py:681-714`。
- 两个以上完全相同且为负的 regret 会产生零宽度 CI，可能在小样本下误标统计优越。现有测试未覆盖 0/1/2 样本和零方差。
- 统一 benchmark 使用 Wilson 成功率区间；`n=0` 返回 `(0,0)` 只是兜底，不是有效区间：`src/deck_rl/evaluation.py:475-490`。
- `not_evaluable` 的 0 秒进入墙钟均值，必须区分 assigned/evaluable/executed：`src/deck_rl/evaluation.py:739-784`。

### 计时与预算

- 求解阶段内的路径、冲突检测和网络推理通常计入墙钟。
- checkpoint 加载、策略/求解器构造、场景生成、环境构造/reset 不计入。
- reset 会预生成并缓存初始候选动作及路径，因此当前墙钟漏掉一部分真实在线候选成本：`src/deck_rl/env.py:448-475`、`src/deck_rl/evaluation.py:813-928`。
- transition cap 不计量候选目录内部可达性探测，且没有统一强制 wall-clock timeout，不能替代计算预算。

## 实现优先级

1. 版本化 split/case manifest、替换种子和场景/事件指纹隔离；training/scenario/algorithm seed 解耦；每规模 N 个重复。
2. 统一成功、regret、evaluable、有效样本量和 CI；补 0/1/2 样本、零方差、双方失败和聚类测试。
3. 明确 cold/warm cache，补全初始候选路径计时、路径/冲突/推理分项和 wall-clock timeout。
4. 用独立校验器验证 solver 输出身份、场景/事件指纹、完整性和硬约束。
5. 再实现串行 RL、动态路径 RL 和传统动态基线的正式对照。
6. 用试点方差冻结样本量、聚类区间和分析代码后，才访问 lockbox。

这些前置项已写入 `docs/experiments/protocol_v1.md` 第 11 节。

## 已完成的后续修正

- PPO 非终止截断 bootstrap 已按 TDD 修复，完整回归 85 项通过。
- `EvaluationCase.initial_count/launch_count` 传递问题已修复：策略和基线均传完整用例，CLI 缓存键包含全部数量参数；新增测试后完整回归 86 项通过，训练链和检查点重载正常。其余 split、统计和计时前置项仍需实现。
- 零方差 regret 不再产生可用于优越性声明的伪精确 CI；新增测试后完整回归 87 项通过。正态近似 CI 和正式协议之间的差距仍未消除。
