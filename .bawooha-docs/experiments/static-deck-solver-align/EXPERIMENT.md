# static-deck-solver 压缩包对齐验收

日期：2026-11-24（Asia/Shanghai）

分支：`codex/static-deck-solver-align`

来源压缩包 SHA256：`7C4F1E1B54414A55C15935F0D9CF25E6F11B175DEC67C153613A82AF953ACEAF`

## 对齐范围

- 压缩包 `static_deck.py` 与 `batch_audit.py` 作为启发式和审计语义基线。
- 新增 `StaticChainEnv`、`ChainPolicyValue`、规则／随机代理评测、BC+PPO 和 DAgger 入口。
- 显式注册两个算法：
  - `static_deck_v1`：压缩包 a+b 启发式搜索。
  - `static_deck_rl_v1`：同一精确搜索、路径和审计，仅由版本化学习策略重排分支。
- CLI、Program 和 GUI 使用显式 `rl_policy_path`；RL 缺检查点、schema 不匹配或评分失败时拒绝，不伪装为启发式成功。
- 当前四阶段 P0-P3 导出保留，`rl/__init__.py` 仅增加静态链公共入口。

压缩包显式冲突语义优先：T1 取末架到达回收点，启用 `global_mutex`，放飞顺序按阵位 `departureLevel`、同级弓侧优先。压缩包内部 README 与 ACCEPTANCE 对 15 架的冲突按 ACCEPTANCE 处理，`packed_forward` 仍是实验能力。

## 发现并修复的接入问题

1. 压缩包 `run_static.py` 重排 `postOrder` 后仍按旧顺序过滤 `geometry.batch.launch_order`，13 架会在输入编译阶段被严格拒绝。集成运行器显式令 launch order 与新 postOrder 一致，没有放宽输入校验。
2. 原始 checkpoint 仅保存 state dict。现保存 checkpoint／feature schema、维度、归一化、网络配置、数据集／场景／代码身份和参数摘要，并严格加载。
3. 启发式入口不再加载无关的冻结 PPO-RRT 权重；静态 RL 入口显式加载静态链策略。
4. 原型 PPO 将 value 转为 Python float，价值损失无梯度；现保持 tensor value target 和有限梯度。
5. 原型候选上限 24 保持不变，但新增完整候选数和截断诊断。
6. `STATIC_CHAIN_VALUE` 对标量 value 排序无意义；运行时只用逐候选 actor score 排序，稳定保留同分原顺序。

## 测试结果

### 语法与单元／回归

- 新增静态链策略、checkpoint、分支排序、算法注册和公共导出测试：5 项。
- 与 `tests/test_static_free.py` 合计：`9 passed`。
- `test_v2_pipeline.py + test_v2_mission.py + test_v2_gui.py` 加上述测试：`25 passed in 43.02s`。
- 四阶段与环境/PPO 组合回归：`153 passed in 174.48s`。
- 导入模块和全部修改模块 `py_compile` 通过。

### 静态链代理环境

13 架、3 个 seed：规则 `3/3`，随机 `3/3`。这只证明 L1 代理环境可运行，不是精确路径认证。

最小 BC+PPO 冒烟：

- BC loss：`1.8155, 1.6465, 1.7044, 1.8088`。
- PPO smoke loss：`-0.4245`。
- held-out 50 seeds：规则 `44/50`，随机 `47/50`，策略 `49/50`。

这些指标只属于代理环境，不能代替完整求解与审计。

### 完整执行与审计

| 算法 | 规模 | 结果 | Cmax/min | 墙钟/s | 说明 |
| --- | ---: | --- | ---: | ---: | --- |
| `static_deck_rl_v1` | 1 | PASS | 83.367 | 85.50 | selected=executed=RL，完整审计通过 |
| `static_deck_v1` | 13 | PASS | 394.198 | 445.36 | 6 次转场、3 次让位、7 架原地保障，T2=284.21 |
| `static_deck_rl_v1` | 13 | BUDGET EXHAUSTED | 无 | 601.77 | 最小策略分支排序未在 600 秒找到方案；不是不可行证明 |

13 架启发式能力已在当前系统重新成立。最小 RL 策略只证明接入链完整，尚无优于启发式的证据；下一阶段应收集精确启发式成功轨迹，使用 DAgger/BC 训练搜索成本对齐策略后再比较。

## 产物

- `run_alignment.py`：同一输入运行启发式或 RL 精确求解。
- `runs/smoke/chain-policy.pt`：版本化最小冒烟策略。
- `runs/smoke/proxy-metrics.json`：代理 held-out 指标。
- `runs/smoke/rl-1ac-summary.json`
- `runs/smoke/heuristic-13ac-summary.json`
- `runs/smoke/rl-13ac-summary.json`

## 尚未执行

- 15 架 `packed_forward` 完整审计。
- 使用精确启发式 trace 的正式 DAgger 数据集。
- 多 seed、同预算的启发式／RL 正式统计比较。
- 大规模 PPO 或全局最优性实验。


## 迁移说明

本页整合原报告 `.bawooha-docs/test/static-deck-solver-align/ACCEPTANCE.md`。原始材料见[同级 artifacts](artifacts/)；原报告中的运行状态为历史结果。本次整理未重跑实验。复现前需核对历史脚本中的目录和源码版本。
