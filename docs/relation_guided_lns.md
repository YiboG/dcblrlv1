# 保底关系网络 + RL-LNS


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 目标与安全边界

该方法把规则策略生成的完整方案作为全局 incumbent，再用关系网络引导大邻域搜索（LNS）寻找严格更好的完整方案。优化目标采用词典序：

1. 成功方案优于失败方案；
2. 都成功时，`makespan` 更小者优先；
3. 完全相同时保留 incumbent。

因此，只要规则方案成功，最终输出就必定成功且 `makespan` 不大于规则方案。这个保证来自候选方案选择器，而不是假设神经网络永远正确。

## 模块边界

- `env.py`：唯一的状态转移、硬约束和合法动作来源，只暴露 `observe / candidate_actions / step / fork / state_key`。
- `baseline.py`：固定规则策略，负责生成全局保底方案以及局部修复的可行后缀。
- `observation.py` 与 `policy.py`：关系网络显式关联动作和飞机、保障任务、机位、起飞点实体。
- `lns.py`：回放当前完整方案，冻结前缀，破坏一个关键决策，再修复整个后缀；不访问环境私有状态。
- `rank_training.py`：只学习 LNS 已验证改进中的成对偏好，不负责判定动作合法性。
- `cli.py`：提供单场景搜索、成对评估和偏好训练入口。

## 当前邻域

当前实现从完整方案中提取四类物质性决策：

- `PARK`：同一回收飞机重选合法机位；
- `START_TASK`：改变同一保障任务的资源竞争顺序；
- `RELOCATE`：改变调运顺序或目标；
- `LAUNCH`：改变放飞飞机或起飞点顺序。

每个邻域冻结被破坏决策之前的动作前缀，强制执行一个合法替代动作，再由规则策略或小预算 Beam Search 修复后缀。失败、重复或不严格改进的修复方案不会替换 incumbent。

邻域优先级由关系网络对“替代动作相对原动作的优势”、算子权重以及方案中位置共同决定。没有检查点时使用规则 scorer，算法仍可运行。

## RL 闭环

一次被接受的 LNS 改进会保存决策状态、当时的完整合法动作集合、原规则动作和改进动作，形成成对偏好：

```text
score(改进动作) > score(原动作) + margin
```

训练采用 margin ranking loss，并加入少量改进动作行为克隆损失。将失败方案修复为成功方案的样本权重最高；在成功方案之间，`makespan` 改进越大权重越高。训练后的关系网络继续只用于邻域排序，部署时仍由 incumbent 选择器保底。

## 命令

```powershell
$env:PYTHONPATH='src'

# 单场景 RL-LNS
python -m deck_rl.cli lns `
  --seed 820012 `
  --recovery-count 3 `
  --checkpoint output/checkpoints/grid_v3_constrained_best.pt `
  --lns-iterations 2 `
  --neighborhoods 6 `
  --repair-expansions 0

# 在独立场景上采集被接受的改进并训练关系 ranker
python -m deck_rl.cli train-lns-ranker `
  --teacher-checkpoint output/checkpoints/grid_v3_constrained_best.pt `
  --seed-base 840000 `
  --episodes 30 `
  --recovery-counts 3 4 5 `
  --checkpoint output/checkpoints/relation_lns_rank_v1.pt `
  --report output/training/relation_lns_rank_v1_report.json

# 在完全隔离的测试种子上与规则方案做成对比较
python -m deck_rl.cli evaluate-lns `
  --checkpoint output/checkpoints/relation_lns_rank_v1.pt `
  --seed-base 850000 `
  --episodes 32 `
  --recovery-counts 3 4 5 `
  --output output/training/relation_lns_rank_v1_test32.json
```

训练种子、模型选择种子和最终测试种子必须隔离。最终声称“优于当前规则”仍需同时满足：32 个或更多独立测试场景全部通过保底断言、成功数不少于规则、配对 `makespan` regret 均值小于 0，且其 95% 置信区间上界小于 0。

## 当前烟雾结果

在 `seed=820012, recovery_count=3` 的已知场景上，规则方案 `makespan=40.8150 min`，关系策略引导的两轮 LNS 得到 `37.4877 min`，改进 `3.3273 min`，保底断言成立。该单场景结果证明实现能够发现并接受有效邻域，但不构成统计意义上的“优于规则”。

对应输出为 `output/training/relation_lns_pilot_820012.json`。

端到端偏好训练在该场景提取到 2 个被接受的改进样本并生成
`output/checkpoints/relation_lns_rank_smoke.pt`。随后在未参与训练的
`850000/850001/850002` 三个种子上，以每场景 2 个邻域的一轮低预算设置进行检查：
3/3 场成功、3/3 保底断言成立，其中 5 架回收机场景严格改进 `0.0804 min`，
其余两场回退到规则 incumbent。该结果仍只是功能性冒烟检查。

对应评估为 `output/training/relation_lns_rank_smoke_heldout3.json`。

## 下一步实验顺序

1. 用训练种子采集足量 LNS 偏好并训练第一版权重；
2. 在验证种子上选择邻域数量、LNS 轮数和修复预算；
3. 冻结模型和超参数；
4. 在隔离的 32 个测试种子上进行一次正式对比；
5. 若置信区间尚未严格小于 0，增加独立测试规模，而不回看测试集调参。
