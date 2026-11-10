# 统一调度、图 RL 与改进搜索摘要证据（E1）

来源：`文献/unified_rl/merged.csv`。以下仅核查题名和摘要，未把论文中的性能宣称视为本项目证据，也未声称舰载机领域 SOTA。

## 优先候选

| 文献 | 标识 | 摘要支持的方法 | 对本项目的价值与限制 |
|---|---|---|---|
| RoboBallet: Planning for Multi-Robot Reaching with Graph Neural Networks and Reinforcement Learning (2025) | DOI:10.1126/scirobotics.ads1204；arXiv:2509.05397 | 场景图＋GNN-RL，联合任务分配、调度与运动规划，程序化布局泛化 | 最接近共享空间内分配—时序—运动联合决策；不是停机布列，精确最优性和深度联合程度需全文核查 |
| An Analysis of the Coordination Gap between Joint and Modular Learning for Job Shop Scheduling with Transportation Resources (2026) | arXiv:2604.24117 | 直接比较联合与模块化学习，按资源稀缺和时间主导分析 coordination gap | 直接支持联合/模块化公平消融；摘要提示极重瓶颈下联合优势可能减弱，不能预设联合必然更好 |
| Learning to schedule job-shop problems: Representation and policy learning using graph neural network and reinforcement learning (2021) | DOI:10.1080/00207543.2020.1870013；arXiv:2106.01086 | 图状态构造式调度＋PPO | 基础图 PPO 对照；问题图结构不等于二维布列，精确/LNS 等预算比较未提 |
| HGT-Scheduler (2026) | arXiv:2603.06777 | 异构析取图、边类型相关 HGT 注意力＋PPO | 对应工序先后、资源竞争、空间/路线冲突等不同边类型；大实例上边类型优势可能依赖更长训练 |
| Policy-Based Reinforcement Learning with Action Masking for Dynamic Job Shop Scheduling under Uncertainty (2026) | arXiv:2601.09293 | Maskable PPO、不同掩码梯度处理、随机到达和机器故障 | 硬动作掩码和动态重调度直接参考；特定随机分布和 JSSP 不包含几何布列 |
| Curriculum Learning with GNN-based Reinforcement Learning for Job Shop Scheduling (2026) | arXiv:2609.28085 | 小实例到 20×20/25×25/30×30 的课程与跨规模评价 | 支持规模课程；还需增加机位密度、冲突密度和运输瓶颈课程 |
| Offline Reinforcement Learning for Learning to Dispatch for Job Shop Scheduling (2024) | arXiv:2409.10589 | maskable QRDQN/SAC、CQL、100 个 CP 解离线训练 | 小规模精确解/强启发式专家预热参考；专家覆盖与分布外稳健性未证明 |
| Deep Reinforcement Learning Guided Improvement Heuristic for Job Shop Scheduling (2022) | arXiv:2211.10936 | 编码完整解并学习改进策略，处理动态拓扑和不同节点类型 | 支持可行 incumbent＋完整解机位/工序/资源改进；与 CP/ALNS 等时间比较未提 |
| Beyond Training: Optimizing Reinforcement Learning Based Job Shop Scheduling Through Adaptive Action Sampling (2024) | arXiv:2406.07325 | 推理期 δ-sampling，控制探索与构造解数量 | 低成本训练后搜索增强对照；参数最优不等于调度最优，额外解需要预算 |
| Reinforcement Learning Methods for Neighborhood Selection in Local Search (2026) | arXiv:2601.07948 | 比较 UCB、ε-greedy、PPO、DDQN 的邻域选择 | 关键反向证据：深度 RL 可能需显著更长运行时间才有竞争力，首轮必须保留随机/bandit 同预算对照 |
| A hybrid algorithm combining ant colony optimization and large neighborhood search based on reinforcement learning for integrated container-truck scheduling problem (2023) | DOI:10.1109/ICSP58490.2023.10248613 | 集装箱分配＋车辆路径、ACO/LNS/DRL | 主题接近位置分配＋运输；摘要内部算法表述不一致，必须全文核查后才可复现 |
| Minimizing the makespan in job shop scheduling under conflict graph constraints (2026) | arXiv:2609.04161 | 冲突图 JSSP、MILP、下界、active/non-delay/hybrid GA | 跨资源安全互斥、精确下界和强启发式参考；一般问题强 NP-hard，特殊近似结论不可泛化 |
| Flexible Job Shop Scheduling via Dual Attention Network Based Reinforcement Learning (2023) | arXiv:2305.05119 | operation/machine 双注意力关系编码 | 作业—候选资源神经基线；摘要明确仍有相对 OR-Tools 的质量差距 |
| Job Shop Scheduling Benchmark: Environments and Instances for Learning and Non-learning Methods (2023) | arXiv:2308.12794 | 统一环境、实例、可行性及学习/非学习方法 | 公平实验平台参考；不是直接算法，不包含甲板几何 |
| PRIMAL3 (2026) | arXiv:2608.04905 | 熵触发专家干预、模仿、执行修正 | 可借鉴仅对不确定决策调用搜索专家；MAPF 证据不能转换为调度质量证据 |

## 暂缓与排除

- 卫星在线调度 RL-LNS、跨码头 dock assignment＋truck scheduling 等题名高相关但摘要为空或只重复题名，暂缓为方法依据。
- MARL-LNS 的 LNS 是训练时选择智能体子集，不是对调度完整解 destroy/repair，不能混为调度 LNS。
- `position-based learning effect` 指工序序列位置影响加工时间，不是空间布列。
- Attend2Pack 只有装箱没有调度；导航地图 layout 泛化不等于布局优化。

## 当前检索缺口

当前合并表未覆盖明确的 aircraft carrier/flight deck/aircraft spotting 领域结果，也缺少二维布列与统一调度、RCPSP、Benders、branch-and-price 等直接命中。这些只是当前 CSV 的覆盖缺口，不表示相关文献不存在；S2 失败和部分 OpenAlex 401 也限制召回。

## 首轮实现决策

1. **主方法**：事件驱动异构图＋Maskable PPO；节点为飞机/作业、工序、候选机位和关键资源，边区分工序先后、资源竞争、空间冲突和分配资格。
2. **硬约束**：机位、路径占用、安全和资源由统一解码器/掩码保证，不用奖励惩罚代替。
3. **课程**：规模之外加入机位密度、冲突图密度和运输瓶颈，混合回放简单实例。
4. **搜索**：先建立传统完整解 LNS/ALNS；随机、ε-greedy/UCB 与深度 RL 算子选择同预算比较，不默认深度方法更好。
5. **模仿**：训练困难时再用小实例 CP 和强启发式轨迹预热，不与所有复杂模块同时堆叠。
6. **基线**：规则与两种模块化顺序、CP-SAT/MILP 小实例、active/non-delay 解码 GA、传统 ALNS，以及同质/异质图、课程、模仿、构造/采样/LNS 和联合/模块化消融。

首轮核心不是复杂网络本身，而是验证“异构图硬掩码构造＋完整解改进”能否在相同预算下稳定优于模块化规则和传统强启发式。
