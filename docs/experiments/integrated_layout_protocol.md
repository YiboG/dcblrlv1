# 一体化布局—路径—调度 RL 实验协议

日期：2026-10-27  
代码：`src/deck_rl/integrated_training.py`、`integrated_experiments.py`、`hgat_policy.py`、`graph_observation.py`  
配置：`configs/integrated_rl_training.yaml`（训练）、`configs/integrated_layout_8/10/15.yaml`（容量与曲率验收）

## 1. 实验问题

在显式机位角色、区域容量和通道掩码下，高层策略能否在保留全机体包络校验的前提下，以不低于规则基线的成功率完成回收—保障—调运—放飞流程，并在成功场景上降低 makespan。

成功优先：未完成的 episode 不进入 makespan 均值或 regret 计算。

## 2. 场景族

训练与评估使用同一模板 `integrated_rl_training.yaml`，它继承 `integrated_layout_8_fast.yaml` 的八机布局、角色、容量、通道掩码和全机体包络校验，只把运动层切换到快速确定性规划器，并把候选停车上限设为 6。

场景变化来自停车机位池的种子重采样（`resample_parking_sites`），甲板几何、区域、通道、机型集合和初始飞机位置保持不变。

- 训练机队：4 机（P01/P02/P06/FIXED1）与 5 机（P01/P02/P03/P06/FIXED1）。
- 行为克隆场景种子：`9000 + index`，只在成功 episode 上取示范。
- PPO 训练场景种子：`4000 + update * episodes_per_update + index`。
- 验证/测试场景种子：`5000` 起，与训练种子不重叠。
- 规模外推检查：6 机变体（P01/P02/P03/P06/BLOCK1/FIXED1）单独记录，不混入训练成功率。

八机完整机队与曲率规划的组合是已知难点：在本次实测中，规则策略在约 9 min 仿真时间后因没有合法回收停车位而失败；曲率 8 机运行 24 步耗时约 6 min 后同样失败。该结果作为限制单独报告，不用于训练。

## 3. 对照

- 规则基线：`HeuristicPolicy`（关键路径、空间与调运可达性排序）。
- H-GAT-PPO：本阶段训练的高层策略。
- 消融：相同训练设置但 `num_layers=0`（去掉异构图消息传递，仅保留实体编码与动作打分）。
- 随机掩码策略仅用于排查，不作为性能结论。

## 4. 指标

每个场景对（相同机位池种子）分别运行规则与学习策略：

- 完整成功率；失败原因计数；
- 成功场景 makespan（均值、中位数）；
- 配对 regret = makespan_policy − makespan_rule，仅统计双方都成功的场景；
- regret 的 95% 配对 percentile bootstrap 区间（`stats.paired_bootstrap_mean_ci`，seed=17）；
- 高层决策数、平均候选动作数、墙钟时间。

统计优越的判定必须同时满足：成功率不低于规则、平均 regret < 0、regret 置信区间上界 < 0。样本不足或 regret 方差为零时区间不可估计，不写“显著优越”。

## 5. 训练设置

- 行为克隆：成功示范的状态，最多 128 个，2 轮，交叉熵。
- PPO：GAE(γ=0.99, λ=0.95)，奖励缩放 0.05，clip 0.2，熵系数 0.01，值损失系数 0.5，梯度裁剪 0.5。
- 每个 update 内按 GAE 逐 episode 计算，不跨 episode 泄漏；截断 episode 用最终状态价值 bootstrap。
- 训练种子只影响参数初始化和采样；场景种子独立记录。
- 检查点保存图 schema、节点类型与维度、边类型、动作维度和训练元数据；加载时校验 schema。

## 6. 复现命令

```bash
source .venv/Scripts/activate
py -m deck_rl.integrated_experiments evaluate \
  --checkpoint output/integrated/checkpoints/hgat_ppo.pt \
  --seeds 5000 5001 5002 5003 5004 5005 5006 5007 \
  --sizes 4 5 \
  --output output/integrated/evaluation.json
py -m deck_rl.integrated_experiments cases \
  --checkpoint output/integrated/checkpoints/hgat_ppo.pt \
  --output-dir output/integrated/cases
```

训练由 `IntegratedTrainer` 执行，参数与结果均写入 `output/integrated/training_report.json`。

## 7. 已知限制

- 训练/评估使用快速确定性规划器；曲率 SIPP 的 8 机可行性未解决，不作为 RL 训练环境。
- 4/5 机规模小于 8–15 机研究目标；6 机和 8 机结果只作为外推与失败分析。
- 掩码是静态几何与容量近似，封路规则全候选触发时回退，不构成连续安全证明。
- 单场景配对样本有限；报告同时给出成功率和配对区间，不据此宣称全局最优。
