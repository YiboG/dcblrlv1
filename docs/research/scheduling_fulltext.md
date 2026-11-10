# 统一调度与训练核心论文全文核查（E2）

核查资产：`文献/unified_rl/text/`。页码为文本内 PAGE 标记。论文结果不代表本项目复现或 SOTA。

## Coordination Gap（CASE 2026）

**文件：** `coordination_gap.txt`

- 联合方法用 MAPPO 同时训练作业与 AGV 策略，动作是“可选未完成操作×兼容 AGV”；模块化分别训练后再组合。全局目标为负 makespan 下界，使用动作掩码。（PAGE 3–5）
- 40 种规则组合、多个规模和 AGV 数，每配置 100 实例。联合整体平均比最佳模块约好约 3%，但**最佳 dispatching-rule 组合仍胜过所有 RL 方法**。（PAGE 3–6）
- 联合优势在运输/加工瓶颈区减弱，极端单元可略负；这不是普遍或显著性结论，但足以否定“联合必然更好”。（PAGE 6–7）
- 模块化结果受训练时规则配对影响，严格等算力/调参成本比较不足；静态固定路线和无限缓冲也限制迁移。（PAGE 2、4–6、8）

**项目决策：**设置固定布列＋学习调度、学习布列＋固定调度、双模块学习、联合学习四臂；按本项目资源稀缺和时间主导重新定义耦合网格，联合 MAPPO 是受控实验臂而非默认答案。

## L2D（NeurIPS 2020）

**文件：** `l2d.txt`

- 动态析取图，节点只有调度标记和完成时间下界；动作是 eligible operation，选中后进行**最早可行时间窗插入**，不是机器队列末尾追加。（PAGE 3–4）
- add-arc 稀疏化忽略尚未定向的析取边，两层 GIN＋PPO；无专家、课程或学习策略内搜索。（PAGE 5–6、13）
- 每规模 100 测试实例，含零样本扩展和 Taillard/DMU；学习策略慢于 PDR 但可远低于 CP 限时求解。（PAGE 6–9）
- 100×20 上相对 3600 秒 OR-Tools 解的 gap 为 9.4%，但该组仅 2% 证明最优，不能称真实最优 gap。稀疏图也丢失未定资源竞争信息。（PAGE 7–9、17）

**项目决策：**作为调度策略和神经基线主干时，必须保留 earliest-feasible insertion、add-arc 状态和 eligible-set 语义；按规模训练并单独报告零样本泛化。

## Graph-PPO（2021）

**文件：** `graph_ppo.txt`

- 事件驱动 semi-MDP，只在非平凡状态决策，跳过 null action；六类操作特征和 predecessor/successor/disjunctive 关系分流 GNN。（PAGE 5–6）
- 动作是向目标机器装入可处理操作；多机空闲时目标机随机选择，奖励为等待作业数负值，不是直接 makespan 差。（PAGE 5–10）
- 测试覆盖多种基准，但并非都优于最佳 PDR；部分未解基准用上下界均值代替最优值，不能称真实 gap。（PAGE 10–16）
- 图构建和嵌入开销较大，机器节点降边只是未来设想，未实现。（PAGE 13、15–17）

**项目决策：**优先借鉴事件决策点和关系分流编码；目标机随机选择必须改为可比较规则或学习动作并做消融。

## Dynamic Action Masking（2026）

**文件：** `action_mask.txt`

- Coloured Timed Petri Net＋Maskable PPO，终端负 makespan；随机到达和机器故障由 guard/token 状态实时生成合法动作。（PAGE 6–9）
- Gradient-free 在外部 logits 上屏蔽非法动作；gradient-based 另加无效概率损失。（PAGE 5–6、9）
- **实验没有比较 gradient-free 与 gradient-based 的性能**，也没有证明训练后可撤掉外部 mask；无 mask 组实际由环境随机改选合法动作。（PAGE 12–13）
- 同种子公平比较是优点，但缺少其他 RL/CP/最优基线；“逐实例最佳启发式”是 hindsight 选择器，不是单一可部署规则。（PAGE 9–13）

**项目决策：**训练、采样和部署始终使用环境外部硬 mask；gradient-based loss 只能后续独立消融。故障暂停/恢复语义需按甲板业务重新定义。

## HGT-Scheduler（2026）

**文件：** `hgt.txt`

- 操作节点＋`precedes`/`competes` 两类边，三层 HGT＋PPO；非法 logits 屏蔽后 softmax。（PAGE 7–10）
- FT06 上相对 Homo-HGT 的边类型改善显著，但对 GIN 不显著；FT10 上 Homo-HGT 数值反而更低，所有差异不显著。（PAGE 13–16）
- 仅在两个静态实例上训练评估，未证明跨实例/零样本泛化；参数量和墙钟并不相同，三层深度消融也只有 3 个种子。（PAGE 11–12、18–21）

**项目决策：**只作为同架构、同容量边类型消融候选，不在首轮直接宣称异构 Transformer 更适合大规模。

## Neighborhood Selection（2026）

**文件：** `neighborhood.txt`

- 动作是局部搜索 neighborhood/move operator，比较 Random、RR、BSF、ε-greedy、UCB、DDQN、PPO；包含 tabu 和重启。（PAGE 3–8）
- PDPTW 上 BSF 最好，TSP 上 ε-greedy 最好，CSP 上 PPO 最好但约一小时后才超过 Random；DRL 的通信、推理和反向传播减少了等墙钟内求解交互。（PAGE 8–11）
- 作者刻意排除各领域最佳 move operator，结果不追求 SOTA，且跨语言实现开销影响排序。（PAGE 8、10–11）

**项目决策：**不作为主模型，但必须保留 Random/RR/ε-greedy/UCB 与深度选择器的等墙钟对照；训练成本、推理成本和搜索次数共同报告。

## Offline-LD

**文件：** `offline_ld.txt`；arXiv ID 已由 PDF 元数据核实为 `2409.10589v4`。

- 沿用 L2D 图和 eligible 操作，mQRDQN/d-mSAC＋CQL，离线固定数据训练。（PAGE 6–10、13）
- **每种训练规模各 100 个 CP 实例，每例一条轨迹**；五种规模合计 500 条，不是所有规模共用 100 条。CP 每例上限 60 分钟，解为最优或近优。（PAGE 10、12、18）
- 离线 50,000 步与在线百万级环境步不是等算力比较；奖励归一化和数据生成都依赖 CP，真实专家数据可得性有限。（PAGE 11–13、20）
- 部分设置显著优于基线，但并非普遍优于 L2D；10 与 500 实例的小规模差异不能外推为所有规模数据充足。（PAGE 13、16–18）

**项目决策：**只在已有历史计划或可承受 CP 成本时扩展；必须有 BC、PDR 数据、CP 数据和数据量消融，分列数据生成、训练、交互与部署成本。

## 首轮最终方案

1. 统一环境和硬约束不变，采用事件驱动决策点。
2. 调度侧先比较 L2D 稀疏 GIN 与 Graph-PPO 关系分流；布列与调度用条件动作和全局回报连接。
3. 联合 MAPPO 是实验臂，HGT 是边类型消融，Offline-LD 是有专家数据时的扩展。
4. 保留固定/学习模块四臂、规则组合、传统 GA/ALNS、随机/bandit 邻域选择和小规模 CP-SAT/MILP。
5. 只有证明最优才写 optimality gap；其余写相对限时 CP、最佳已知上界或基线 regret。
