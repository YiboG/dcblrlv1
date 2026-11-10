# 论文阅读报告：Preference-Driven Multi-Objective Combinatorial Optimization with Conditional Computation

## 1. 论文元数据

- **作者**：Mingfeng Fan、Jianan Zhou、Yifeng Zhang、Yaoxin Wu、Jinbiao Chen、Guillaume Adrien Sartoretti（新加坡国立大学、南洋理工大学、埃因霍温理工大学、中山大学）
- **出处**：NeurIPS 2025
- **关键词**：多目标组合优化、条件计算、偏好学习、混合专家、混合深度、Pareto 前沿、POCCO

## 2. 问题提出

- **背景**：分解式神经 MOCOP 为每个权重生成一个标量子问题。为了训练高效，SOTA 方法通常让单一网络处理全部权重，但不同偏好区域所需的策略模式并不相同。
- **挑战/痛点**：原文指出，现有方法“treat all subproblems equally and solve them using a single model”（第 1 页），使统一网络容量被不同权重竞争，探索不足；REINFORCE 的显式数值回报也可能带来收敛慢和尺度敏感。
- **作者主张**：本文提出 POCCO，通过 Conditional Computation（CCO）按子问题动态选择计算路径形成策略组合，并以胜/负解偏好替代原始回报训练，可作为插件增强现有多目标神经求解器。

## 3. 方法论剖析

- **核心思想**：让不同权重子问题走不同的专家/深度路径以形成专业化策略，再用成对偏好信号训练每条路径更快地区分好解与差解。

- **技术路线**：

  1. 沿用一对多神经 MOCO：同一编码器联合表示实例和权重，解码器自回归构造解。
  2. 在解码器 MHA 与兼容性层之间插入 CCO block。模块含多个独立 FF experts、一个无参数 Identity expert、Top-$k$ router、残差和实例归一化。
  3. Router 对每个子问题只激活少数专家；FF 专家提供 mixture-of-experts 的宽度，Identity 专家允许 mixture-of-depths 式跳过计算，使不同权重形成稀疏计算路径。
  4. 每个子问题采样两条解，用标量化目标确定 winner/loser；把按序列长度归一化的平均对数似然作为隐式回报，并用 Bradley–Terry 概率最大化胜者优于败者的似然。
  5. 分别把框架接入 CNH 和 WE-CA，得到 POCCO-C 与 POCCO-W。

- **创新之处**：POCCO 不再让单一固定结构均匀承担全部权重，而是在共享模型中学习“按偏好路由”的策略组合；同时把条件计算与偏好学习联合用于 MOCOP，而不是只扩大网络或分别训练多个模型。

## 4. 实验评估

- **设置**：测试多目标 TSP、CVRP、KP，规模覆盖 TSP/CVRP20–100、KP50–200，并含二/三目标任务；与 PMOCO、CNH、WE-CA、DRL-MOA、MDRL、EMNH、MOEA/D、NSGA-II、MOGLS、PPLS/D-C、WS-LKH/DP 等比较。指标为归一化 HV、相对 gap、运行时间和 1% Wilcoxon 检验；训练使用 A100-80GB。
- **关键发现**：POCCO-W 在全部测试场景均优于对应 WE-CA，POCCO-C 也全部优于 CNH。例如 Bi-TSP100 的 HV 从 WE-CA 的 0.7034 提升到 0.7055，MOCVRP100 从 0.4068 提升到 0.4084，Tri-TSP100 从 0.4975 提升到 0.4985。加实例增强后，POCCO-W-Aug 在 Bi-TSP100 用约 14 分钟得到 0.7078，而 WS-LKH 约 6 小时得到 0.7090；KroAB100/150/200 上也表现出更强的神经方法泛化。
- **消融验证**：偏好学习使 WE-CA 在 100 epoch 达到 REINFORCE 200 epoch 左右的水平。Bi-TSP100 上完整 POCCO-W HV 为 0.7055，优于 WE-CA 的 0.7034；改变 CCO 的位置、仅用 MoE/MoD 或移除 Identity 专家会产生不同退化。Bi-TSP200 上只有完整 CCO 和保留 Identity 的变体维持强泛化，某些在分布内较好的 MoE 变体反而低于 WE-CA，说明模块结构与插入位置均关键。

## 5. 批判性思考（核心）

- **可借鉴之处**：多目标权重可视为任务条件，稀疏路由比“一个网络平均处理全部任务”更容易形成专业化；Identity expert 既节省计算，又给模型提供按样本选择深度的能力。
- **局限性分析**：
  - 作者明确指出，对复杂真实约束和更大规模 MOCOP 的能力有限，可能需要额外约束处理或分治策略。
  - CCO 的专家数、Top-$k$、层数、位置和温度均影响表现，超参数研究显示最佳配置依问题而变，插件并非真正免调参。
  - Winner/loser 都由当前策略采样并按标量目标判断，早期探索不足时偏好对可能覆盖很窄；条件路由也可能出现专家负载不均或塌缩，文中缺少专门的负载均衡分析。
- **阅读疑问**：隐式回报本身就是当前策略的平均对数似然，而训练样本也来自同一策略。这个自举闭环在早期差策略下是否会强化偶然赢家？加入参考策略、跨权重对比或专家负载正则能否提高稳定性？
