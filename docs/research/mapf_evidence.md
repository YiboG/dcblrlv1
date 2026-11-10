# 多机 MAPF 与安全规划摘要证据（E1）

来源：`文献/unified_rl/merged.csv` 的 238 条记录，另用经典补充检索获得 PRIMAL、CBS、EECBS 等原始来源。以下仅核对题名和摘要，未据此声称全文或本项目复现结论。

## 优先核查候选

| 文献 | 标识 | 摘要支持的方法 | 对本项目的价值 | 关键限制 |
|---|---|---|---|---|
| Multi-Agent Pathfinding with Non-Unit Integer Edge Costs via Enhanced Conflict-Based Search and Graph Discretization (2026) | arXiv:2604.05416 | MAPFZ、CBS-NIC、时间区间冲突检测、改进 SIPP、图离散化 | 非单位时间成本和多机传统强基线参考 | 整数图离散不等于甲板连续非完整动力学；在线动态事件未提 |
| PRIMAL₂: Pathfinding Via Reinforcement and Imitation Multi-Agent Learning—Lifelong (2021) | DOI:10.1109/LRA.2021.3062803；arXiv:2010.08184 | 去中心化 RL＋模仿、局部观测、终身 MAPF、在线重规划 | 持续新目标、局部可观测和多机在线策略参考 | 仓库结构化环境，未给甲板硬安全保证 |
| SCRIMP: Scalable Communication for Reinforcement- and Imitation-Learning-Based Multi-Agent Pathfinding (2023) | DOI:10.1109/IROS55552.2023.10342305 | Transformer 全局通信、价值 tie-breaking、内在奖励、小局部视野 | 研究局部观测下通信和狭窄区协调 | 运行时通信依赖和安全保证需全文核查 |
| PRIMAL3: Pathfinding via Reinforcement and Imitation Multi-Agent Learning—Leveraging LaCAM3 (2026) | arXiv:2608.04905 | RL＋模仿、拓扑通信、LaCAM3 专家、PIBT 动作细化、瓶颈/死端特征 | 甲板瓶颈、交叉口和死端特征，以及学习＋规则细化参考 | 方法链复杂；连续动力学、通信失效和硬安全未由摘要证明 |
| Deep Reinforcement Learning with Local Communications for Continuous Pathfinding Problems in Multi-Agent Systems (2024) | DOI:10.1109/WI-IAT62293.2024.00042 | CTDE、局部通信、分布式连续 pathfinding | 近邻通信与分散执行参考 | “连续 MAPF”不等于已处理舰载机自行车模型 |
| Divide and Conquer: Advancing Large-Scale Multi-Agent Pathfinding With Hierarchical Reinforcement Learning (2025) | DOI:10.1109/TMC.2025.3592410 | 时空区域抽象，上层分区、下层通信控制 | 甲板分区—跨区域分层规划参考 | 区域边界冲突、安全和执行架构需全文核查 |
| Safe Multiagent Motion Planning Under Uncertainty for Drones Using Filtered Reinforcement Learning (2024) | DOI:10.1109/TRO.2024.3387010；arXiv:2311.00063 | 单机 RL 提案＋凸优化/机会约束/集合安全过滤 | 学习策略与独立安全层解耦 | 概率安全而非绝对保证，摘要未覆盖甲板动态障碍 |
| Decentralized, Safe, Multiagent Motion Planning for Drones Under Uncertainty via Filtered Reinforcement Learning (2024) | DOI:10.1109/TCST.2024.3433229 | 分布鲁棒凸优化、缓冲 Voronoi、去中心化实时规划 | 不确定条件下多机安全过滤参考 | 均值轨迹递归可行性不等于全状态硬安全，Voronoi 可能保守 |
| Distributed safe reinforcement learning for multi-robot motion planning (2021) | DOI:10.1109/MED51440.2021.9480176 | 分布式安全 RL、权重收敛/状态有界/anytime 避碰理论、独轮车实验 | 非完整模型与 anytime 安全思想 | 数值规模和甲板差距大，目标到达为次优 |
| Safe Reinforcement Learning-Based Motion Planning for Functional Mobile Robots Suffering Uncontrollable Mobile Robots (2023) | DOI:10.1109/TITS.2023.3330183 | MARL＋逐机 CBF 安全盾，处理失控移动机器人 | 牵引失效、异常入侵和独立安全盾场景参考 | 依赖准确动力学与 CBF 模型，仓库结果不可直接迁移 |
| Learning team-based navigation: a review of deep reinforcement learning techniques for multi-agent pathfinding (2024) | DOI:10.1007/s10462-023-10670-6；arXiv:2308.05893 | DRL-MAPF 综述，讨论评价指标不统一 | 方法分类和公平评价依据 | 不是可部署算法，具体方法需回到原文 |

## 第二梯队候选

- **Multi-Agent Reinforcement Learning-Based UAV Pathfinding for Obstacle Avoidance in Stochastic Environment (2023, arXiv:2310.16659)**：CTDE、MPC 式多步价值和平均场观测；仍依赖集中规划器通信，安全与运动学需核查。
- **Multi-agent Pathfinding with Communication Reinforcement Learning and Deadlock Detection (2022, DOI:10.1007/978-3-031-13844-7_47)**：题名直接相关，但当前记录无摘要，不作为首轮实现依据。
- **HM-DRL (2025, DOI:10.1007/s10489-025-06747-0)**：热图启发式可能用于拥堵编码，但摘要缺失。
- **MARL-HE (2025, DOI:10.1109/IJCNN64981.2025.11229006)**：APF-adapter＋策略共享 MAPPO，火灾动态危险有参考性，但领域差异较大。

## 对首轮实现的约束

1. **不直接复刻 PRIMAL3 全链条。**先提取拓扑瓶颈、死端、跟随/冲突关系等可测试特征；PIBT/LaCAM 只在传统基线和接口成熟后决定。
2. **多机不是起点。**先通过单机非完整动态路径和硬安全校验，再进入 CTDE/通信算法。
3. **传统基线采用适配而非套名。**SIPP/CBS/EECBS 必须明确离散图、时间成本、冲突模型与甲板连续动力学的差异；MAPFZ/BOGD 不因为年份新就优先于适配性。
4. **安全概率与硬约束分开。**机会约束、均值轨迹递归可行性或 CBF 结果不能直接写成甲板零碰撞保证；最终仍由全机体时空校验器裁决。
5. **信息范围一致。**局部观测、全局通信、已知轨迹和集中规划器依赖必须进入算法标签和公平对照。
