# 规则 incumbent 保底的关系策略引导搜索


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 目标

该求解器用于替代“模型从初态单轨执行到终态”的部署方式。规则策略先生成完整 incumbent，Beam Search 再探索其他合法分支。最终选择采用词典序：

1. 成功方案优于失败方案；
2. 两个方案都成功时，makespan 更小者优先；
3. makespan 相同时保留规则 incumbent，减少不必要的方案扰动。

因此，只要规则 incumbent 在同一环境中成功，最终输出就不会失败，也不会具有更大的 makespan。该保证属于最终方案选择器，不表示神经策略本身具有 100% 成功率。

## 模块边界

- `interface.py`：`DeckEnvironment` 新增 `fork()` 和 `state_key()`；前者提供独立搜索快照，后者用于状态去重。
- `env.py`：负责复制未来相关运行时状态并生成确定性 key；不包含 Beam、规则排序或神经网络逻辑。
- `observation.py`：为每个动作提供 `action_aircraft_index / action_task_index / action_site_index / action_runway_index`。
- `policy.py`：关系评分器直接拼接全局上下文、动作编码以及动作关联实体的 embedding。旧的平铺动作检查点仍可加载。
- `search.py`：包含规则 scorer、策略 scorer、Beam Search、下界、预算和 incumbent 选择器。
- `cli.py`：提供单场景 `search` 与成对独立场景 `evaluate-search`。

环境仍然是唯一的规则与合法性来源。搜索器只调用 `observe / candidate_actions / step / fork / state_key`，不会访问或修改环境私有容器。

旧 v3 检查点用于推理时保持旧平铺动作头；作为 `train --init-checkpoint` 使用时，程序会迁移其图编码器、动作编码器和 critic，并重新初始化新的关系动作头。

## 搜索过程

1. 在环境副本上运行 `HeuristicPolicy`，得到完整规则 incumbent。
2. 从同一初始状态建立 Beam frontier。
3. scorer 对当前候选动作排序；无检查点时使用规则排序，有检查点时使用关系策略 logits。
4. 每个有实际差异的决策点展开最多 `branch_width` 个动作，并强制保留当前规则动作。
5. 使用“当前时刻 + 剩余保障关键路径/资源工作量下界 + guidance cost”排序 Beam。
6. 相同 `state_key` 只保留 guidance cost 更小的节点。
7. 达到 `max_expansions` 后，可对排名最好的若干前沿节点执行 `completion_rollouts` 次规则补全，确保有限搜索也能形成完整候选；
8. 比较所有完整搜索方案与 incumbent。

准备就绪且不争抢资源的保障任务采用零时间规范化：候选目录先解决这些任务，再生成停车、调运和跑道路径。`legal_actions()` 仍返回完整合法动作集合；这种候选剪枝只消除到达同一事件状态的动作排列。

## 命令

```powershell
$env:PYTHONPATH='src'

# 无学习 ranker；预算不足时返回规则 incumbent
python -m deck_rl.cli search `
  --seed 42 `
  --beam-width 4 `
  --branch-width 2 `
  --max-expansions 128 `
  --completion-rollouts 1 `
  --output output/schedules/safe_beam_seed42.json

# 用训练后的关系策略引导分支顺序
python -m deck_rl.cli search `
  --seed 42 `
  --checkpoint output/checkpoints/relation_ppo_grid_v4_best.pt `
  --beam-width 4 `
  --branch-width 2 `
  --max-expansions 256

# 独立随机场景成对评估
python -m deck_rl.cli evaluate-search `
  --seed-base 810000 `
  --episodes 120 `
  --recovery-counts 3 4 5 `
  --checkpoint output/checkpoints/relation_ppo_grid_v4_best.pt `
  --beam-width 4 `
  --branch-width 2 `
  --max-expansions 256 `
  --output output/training/safe_relation_search_test.json
```

`max_expansions` 是 Beam 状态转移次数的硬上限，不包含必须完整运行的规则 incumbent 和显式配置的前沿补全 rollout。增大预算或补全数量可能改善解，但会增加几何路径规划开销。

## 判定“优于规则”

程序逐场景检查 `guarantee_satisfied`，并在评估报告中输出：

- 搜索与规则成功数；
- 配对 makespan regret；
- regret 的 95% 置信区间；
- 胜率和平均改进百分比；
- 每个场景的选择来源、扩展次数和预算耗尽状态。

只有同时满足以下条件，才能声称“优于当前规则”：

1. 所有逐场景 incumbent 保底断言成立；
2. 独立测试成功数不少于规则；
3. 平均 regret 小于 0；
4. regret 的 95% 置信区间上界小于 0。

当前烟雾实验只验证了接口、确定性、完整搜索和保底性质，尚未得到严格改进。下一阶段需要用搜索产生的优于 incumbent 的轨迹训练关系 ranker，再在完全隔离的种子上运行正式评估。

## 向 RL-LNS 演进

当前 Beam Search 是 RL-LNS 的前置实现。后续加入完整方案对象后，可以在不修改环境约束的情况下增加：

- 关键路径飞机子集重排；
- 回收停车位重选；
- 保障资源竞争顺序重排；
- 阻挡飞机与起飞道邻域；
- CP-SAT 或约束规划局部修复。

无论采用何种 destroy/repair 算子，规则 incumbent 都继续进入最终候选集合，因此保底性质保持不变。
