# 动态路径与安全 RL 摘要证据（E1）

来源：`文献/unified_rl/merged.csv`。以下仅核查题名和摘要；性能、安全性、实时性或优于基线的表述均为论文声称，不是本项目复现证据。

## 总体发现

- 本批高相关摘要中，没有一篇明确描述他体意图推断、预测或识别。遮挡交互、失控追逐、随机异质交通参与者只能作为未知意图的邻近设定，不能直接写成“已解决未知意图”。
- 车辆模型不确定性、环境随机性、动态障碍、目标持续变化和多机冲突是不同问题，必须分别标注。
- 机会约束、概率 CBF、均值轨迹递归可行性和 Lyapunov 安全不能自动改写为甲板全状态确定性零碰撞保证。
- filtered RL 系列存在作者和方法重合，不应当作多个独立复现证据。

## 优先候选

| 文献 | 标识 | 摘要支持的方法与信息 | 项目价值与限制 |
|---|---|---|---|
| Safe Reinforcement Learning-Based Motion Planning for Functional Mobile Robots Suffering Uncontrollable Mobile Robots (2023) | DOI:10.1109/TITS.2023.3330183 | MARL＋逐机 CBF shield；失控甚至追逐机器人 | 异常运动体和压力测试参考；仓储假设，追逐不等于意图推断 |
| Cross-Observability Optimistic-Pessimistic Safe Reinforcement Learning for Interactive Motion Planning With Visual Occlusion (2024) | DOI:10.1109/TITS.2024.3443397 | COOP-SRL＋NMPC、全/部分可观测软模仿、乐观探索＋悲观安全 | 遮挡、交互和混合规划直接参考；主要是无保护左转，不能直接泛化 |
| Lyapunov-based uncertainty-aware safe reinforcement learning (2021) | arXiv:2107.13944 | Lyapunov 局部约束、违反概率估计、Transformer 历史记忆；静态/动态障碍与部分观测 | 动态＋POMDP 安全记忆参考；grid-world 与连续非完整车辆差距大 |
| BAP-SRL: Bayesian Adaptive Priority Safe Reinforcement Learning for Vehicle Motion Planning at Mixed Traffic Intersections (2026) | arXiv:2601.21679 | 贝叶斯更新约束关键性，动态调节安全约束优先级 | 风险自适应训练参考；推断对象是约束关键性，不是他车意图，也不是部署硬安全 |
| Safe Reinforcement Learning With Stability Guarantee for Motion Planning of Autonomous Vehicles (2021) | DOI:10.1109/TNNLS.2021.3084685 | 风险识别＋Lyapunov＋SAC，差速车 | 连续控制/稳定性安全参考；动态障碍和在线重规划未提 |
| Distributed safe reinforcement learning for multi-robot motion planning (2021) | DOI:10.1109/MED51440.2021.9480176 | 分布式安全 RL、single integrator/unicycle、anytime 避碰理论 | 非完整多机安全参考；仅数值摘要证据，外生动态障碍未提 |
| Safe Reinforcement Learning for Constrained Optimal Control With Provable Guarantees: Applications to Motion Planning (2025) | DOI:10.1109/TITS.2025.3583083 | 自适应 critic＋CBF 安全过滤、连续轨迹 | 运行时 CBF 对照；动态障碍与车辆模型细节需全文核查 |
| Safe Reinforcement Learning with a Predictive Safety Filter for Motion Planning and Control: A Drifting Vehicle Example (2025) | arXiv:2506.22894 | 模型化漂移动力学＋预测安全过滤器 | CBF 之外的预测过滤参考；任务偏漂移，回退和实时性需核查 |
| Safe Multiagent Motion Planning Under Uncertainty for Drones Using Filtered Reinforcement Learning (2024) | DOI:10.1109/TRO.2024.3387010；arXiv:2311.00063 | 单机 RL＋凸优化/机会约束/集合过滤，状态与控制约束 | RL 提议＋独立安全层核心参考；概率安全，摘要主要明确静态障碍 |
| Decentralized, Safe, Multiagent Motion Planning for Drones Under Uncertainty via Filtered Reinforcement Learning (2024) | DOI:10.1109/TCST.2024.3433229 | 分布鲁棒凸优化＋缓冲 Voronoi、去中心化 | 多机概率安全与递归可行性参考；均值轨迹保证不等于全状态硬安全 |
| Safe Score Matching: Diffusion Policies with Hamilton-Jacobi Reachability for Online Safe Reinforcement Learning (2026) | arXiv:2609.33337 | 扩散 actor-critic＋HJ 可行性/恢复分支 | 安全恢复与多模态动作参考；HJ 成本、动态障碍和实时性需全文核查 |
| PRIMAL3 (2026) | arXiv:2608.04905 | LaCAM3 训练指导、拓扑通信、PIBT 执行修正和回退 | 训练专家与部署安全/修正层分工参考；连续非完整动力学未提 |

## 其他有价值候选

- **Towards Safe Autonomous Driving Policies using a Neuro-Symbolic Deep Reinforcement Learning Approach (2023, arXiv:2307.01316)**：DRL＋一阶逻辑规则层，适合参考显式知识约束；运行时屏蔽细节需全文核查。
- **Safe Reinforcement Learning with Probabilistic Control Barrier Functions for Ramp Merging (2022, arXiv:2212.00618)**：概率 CBF 处理车辆模型不确定性；这不等于动态障碍意图不确定性。
- **Deep Reinforcement Learning-Based Failure-Safe Motion Planning for a 4-Wheeled 2-Steering Lunar Rover (2023, DOI:10.3390/aerospace10030219)**：特殊运动学与转向故障耦合，可启发故障注入；不是一般动态避障证据。
- **MARL-HE (2025)**：APF＋PS-MAPPO 和动态火场，可研究启发式适配器；领域专用且部分摘要表述需全文澄清。
- **Multi-Agent Reinforcement Learning-Based UAV Pathfinding for Obstacle Avoidance in Stochastic Environment (2023, arXiv:2310.16659)**：CTDE、多步价值训练与平均场观测；MPC 思想用于训练价值收敛，不应误写成运行时 MPC。

## 首轮实现决策

### A. RL-only

单智能体先固定一种基础算法，输入仅为允许的当前/历史观测，不挂部署时安全修正。目的不是追求最终部署，而是测量策略自身到达、碰撞、死锁和失效模式。

### B. 相同 RL＋确定性安全分层

复用 A 的同一策略，只增加一种独立安全层。项目首轮优先采用**全机体扫掠包络＋时间预约校验＋安全等待/传统回退**，因为当前甲板几何是多边形、非凸且含倒车和时空冲突。CBF-QP、PSF 或 NMPC 作为后续对照，不在首轮同时叠加。

记录安全干预率、原/修正动作差异、无可行回退率和安全层失效；不能只报告过滤后成功率。

### C. 传统滚动重规划

使用 Hybrid A*/SIPP 等传统规划，与 B 共享地图、运动学、动态障碍状态估计、预测器和重规划频率。首轮可统一恒速预测；若未来研究连续局部控制，再增加同模型的 NMPC 对照。

A 对 B 隔离安全层贡献，B 对 C 隔离学习策略贡献。任何未来轨迹、意图标签或更精确预测器都不得只提供给其中一方。

### 后续扩展

- 遮挡与意图切换：只给历史观测，隐藏模式不得泄漏。
- CBF/PSF/NMPC：在简单确定性安全层和传统重规划建立后逐个比较，不同时堆叠。
- 扩散策略、HJ reachability、神经符号和贝叶斯约束优先级：保留为全文核查后的研究候选，不因年份新就直接进入首轮代码。
