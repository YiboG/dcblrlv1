# Phase 0 Baseline Audit


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

日期：2026-10-26

## Import verification

以下三条命令均退出 0，且无差异输出：

- `diff -qr /d/project/dcbl2/src /d/project/dcblrlv1/src`
- `diff -qr /d/project/dcbl2/configs /d/project/dcblrlv1/configs`
- `diff -qr /d/project/dcbl2/tests /d/project/dcblrlv1/tests`

导入来源和排除范围见 `docs/provenance.md`。历史输出和模型结果未作为已复现证据导入。

## Environment

- Python: 3.10.11
- NumPy: 2.2.6
- PyYAML: 6.0.3
- PyTorch: 2.14.1+cpu
- pytest: 9.1.1
- 虚拟环境：`D:\project\dcblrlv1\.venv`

第一次 `py -m pip install -e . pytest` 在隔离构建环境中未能检索到 `setuptools>=68`。随后同一虚拟环境的 `pip index versions setuptools` 能正常返回版本，且原安装命令不做任何修改即重试成功。该事件归类为包索引/下载瞬态故障，不归因于项目源码。

## Tests

实际完整测试命令：

```bash
source .venv/Scripts/activate
py -m pytest -q
```

最终结果：`82 passed in 109.98s (0:01:49)`，0 失败。日志：`output/baseline/pytest.txt`。

该结果取代历史文档中的“29 项测试通过”作为当前导入骨架的实测基线，但不代表后续修改后仍自动有效。

## Deterministic heuristic baseline

固定场景 `ford_one_stop_v1`，策略 `heuristic`，种子 `0`，独立运行两次：

- Scenario fingerprint: `84adadf6b9a75f659bab6a08289e75f70510cfda7607930064039ba50629cce9`
- Status: `complete`
- Makespan: `42.7437 min`
- Deadlock reason: `null`
- 两份 schedule JSON 逐字节相同：是
- 两份 scenario JSON 逐字节相同：是

输出摘要：`output/baseline/heuristic.txt`。排程：`output/baseline/heuristic_run_1.json` 和 `heuristic_run_2.json`。

旧 README 的固定场景烟雾记录为 `40.6467 min`，当前实测为 `42.7437 min`。当前导入代码与源目录一致，因此该差异首先记录为文档/版本一致性差异；没有进一步证据时不判定为回归或代码错误。

## PPO smoke

一轮行为克隆和一轮 PPO 更新均完成，最佳检查点 `output/baseline/ppo_smoke_best.pt` 已成功重新加载。历史、报告和日志位于 `output/baseline/ppo_smoke_*`。

单例测试 verdict：

```json
{
  "success_not_below_rule": true,
  "mean_makespan_better": false,
  "statistically_superior_95pct": false
}
```

单例中策略与规则均成功；策略 makespan 为 `44.59092578424114 min`，规则为 `42.74367537554646 min`，配对 regret 为 `+1.8472504086946842 min`。样本量仅为 1，置信区间不可计算。该结果只验证训练、保存、报告和重载链路，不用于评价算法优劣。

## Verified risks and next task

### 已复现：非终止截断缺少价值 bootstrap

`PPOTrainer._compute_gae` 将反向递推的初始 `next_value` 固定为 `0.0`。对于 `done=False` 的非终止截断，这会把下一状态价值错误地当作真实终止价值。

最小数值复现使用单个非终止 transition：`reward=1.0`、`old_value=0.5`、`gamma=1.0`，并给定已知下一状态价值 `2.0`：

- 正确的 advantage / return 应为 `(2.5, 3.0)`；
- 当前实现得到 `(0.5, 1.0)`。

因此下一项修正任务明确为：先用失败测试固定非终止截断和真实终止的边界语义，再最小修改 `_collect_episode` 与 `_compute_gae`，确保只有真实终止使用零 bootstrap，非终止截断使用最终状态价值，同时保持现有终端 GAE 测试和完整回归通过。

### 尚未作为修复任务采纳的事项

- README makespan 差异：先保留为文档一致性事项，不直接改代码。
- 默认几何包络、转向约束和候选完备性：需要独立表征测试与场景语义确认，不能因静态审查模式匹配就直接修改。
- RL 是否优于规则：当前没有统计证据，必须通过后续正式实验回答。

## Phase gate

工程导入、依赖、完整测试、确定性规则基线和最小训练链均已实测。可以进入上述非终止 bootstrap 的小范围 TDD 修正；尚不进入新 RL 架构或长训练。

## Correction: nonterminal bootstrap（2026-10-26）

### RED evidence

新增回归测试后、修改生产代码前，`py -m pytest tests/test_training_protocol.py -q` 实测为 `4 failed, 4 passed`：三个 GAE 测试因 `_compute_gae` 不接受 `next_value` 而失败，集成测试捕获到截断 bootstrap 为 `0.0` 而非期望的 `2.0`。

### Minimal correction

- `src/deck_rl/ppo.py`：`_compute_gae` 现在要求显式关键字参数 `next_value`；`_collect_episode` 只在非真实终止且最终候选动作非空时，通过 `torch.no_grad()` 和策略 `forward` 计算最终状态价值。真实终止和无动作死锁保持零 bootstrap。
- `tests/test_training_protocol.py`：增加非终止数值递推、真实终止屏蔽非零 bootstrap、step-limit 截断传递最终 critic 价值三项回归测试。
- 未修改奖励缩放、gamma、GAE lambda、PPO 更新公式、CLI 或评价口径。

### GREEN and review evidence

- 定向测试：`8 passed in 2.07s`。
- 完整回归：`85 passed in 109.12s (0:01:49)`，日志 `output/baseline/pytest_after_bootstrap.txt`。
- 独立只读代码审查：规格符合性 Approved，代码质量 Approved；Critical / Important / Minor 均无问题。
- 修复后最小训练链完成，`output/baseline/ppo_bootstrap_smoke_best.pt` 重载成功。

修复后单例策略 makespan 仍为 `44.59092578424114 min`，规则为 `42.74367537554646 min`，verdict 仍为 `mean_makespan_better=false`、`statistically_superior_95pct=false`。这只是一例训练链检查，不能用于声称该修复带来性能提升。

## Correction: EvaluationCase 数量参数传递（2026-10-26）

代码审查发现 `EvaluationCase.initial_count` 和 `launch_count` 虽存在，PPO 评估工厂却只接收 seed/recovery_count。新增测试在旧代码上按预期失败，显示工厂缺少两个参数。现已：

- 将 `EnvFactory` 扩展为 seed、recovery_count、initial_count、launch_count 四参数；
- 策略和规则基线评估均传递完整用例；
- 训练和行为克隆以 `None, None` 保持原语义；
- CLI 场景缓存键包含全部数量参数，并传给 `generate_scenario`。

验证结果：新测试 RED 为预期 TypeError；修复后训练协议测试 `9 passed`，完整回归 `86 passed in 108.72s`，一轮 CLI 训练及检查点重载成功。日志：`output/baseline/pytest_after_case_counts.txt`、`output/baseline/ppo_case_counts_smoke.txt`。

## Correction: 零方差 regret 的伪精确 CI（2026-10-26）

原实现两个相同负 regret 即可产生零宽度 CI 并标记 `statistically_superior=True`。新增测试在旧代码上失败，复现 `regret_ci95_low_min=-2.0` 而非不可估计。现已在样本标准差为零时将 CI 记为 `None`，保留 regret 均值但不再声称统计优越；checkpoint 的 success-first 选择逻辑未改变。

验证结果：训练协议测试 `10 passed`，完整回归 `87 passed in 109.15s`。日志：`output/baseline/pytest_after_zero_variance_ci.txt`。该修正只解决明确误报；现有正态近似 CI 仍不是正式协议要求的场景 bootstrap/seed-level 统计。
