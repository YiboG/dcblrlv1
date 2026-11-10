# 第 2 阶段进展与证据审计


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

日期：2026-10-26

## 1. 已完成的工程基础

- 工程骨架、来源、Python 3.10 独立环境和规则基线已建立。早期基线固定场景两次运行一致，`makespan=42.7437 min`。
- PPO 非终止截断 bootstrap 已修复，真实终止与训练截断语义分离。
- `EvaluationCase` 的数量参数已贯通，训练/基线/CLI 缓存不再混用不同场景。
- 训练随机种子与场景种子解耦；BC 缓存增加 fixed/generated 模式和完整配置指纹。
- split/family/replicate/`case_uid`、每规模重复、跨 split 请求种子与物化指纹校验已加入。
- 正式实验注册表支持跨报告校验、整批请求校验、delta 校验、并发事务锁、唯一临时文件和原子替换。Windows 锁等待超过 10 秒已有实测。
- regret CI 改为可复现配对 bootstrap；零方差和少样本不再误报统计优越。
- 计时新增 `environment_init_sec` 与 `online_total_wall_time_sec`，并区分 assigned/evaluable/executed，未执行场景不再按 0 秒计入算法耗时。

## 2. 文献与模型资产

- 近年与经典检索共 387 条输入，去重后 295 条，成功下载 29 篇 PDF。
- 16 篇核心论文完成带页码 E2 核查，覆盖联合/模块化、L2D、Graph-PPO、HGT、动作掩码、PRIMAL2/3、SIPP/CBS、MAPFZ、Reeds–Shepp 和冲突图 MILP。
- 统一 SMDP、分层路径接口、动态信息双轴标签和预登记统计协议已写入：
  - `docs/model/unified_smdp.md`
  - `docs/experiments/protocol_v1.md`
  - `docs/research/literature_evidence.md`
- 关键结论：联合学习并不天然优于模块化，深度 RL 邻域选择也可能因在线成本而落后，传统精确/搜索方法仍是必要基线。

## 3. SIPP 基线能力

实现位于 `src/deck_rl/planner.py` 与 `configs/carrier_deck_v1_sipp.yaml`：

- 整数时间 SIPP，状态包含网格节点、安全区间和最近运动方向。
- 支持安全等待、延迟进入目标、动态预约、固定优先级多机规划。
- 显式 dwell、真实初始朝向、目标旋转计时和转向约束已进入搜索与轨迹重建。
- 起点、目标及启动预约采用 `purpose=stationary`，避免把拖车附加包络永久放大。
- 规划本机运动时排除本机旧 reservation；启动新运动时清理旧占用。
- 前行 Hybrid A* 与调运 SIPP 组成 Composite；回收/放飞使用真实跑道目标和实际轨迹终点。
- 支持启发式权重、边缓存、预约段缓存、全机体 Shapely/STRtree 校验和采样边界加密。
- 旧 V1/physical_v2 通过 mode 门控保持原语义，schedule/visualization 契约无新增空字段。

当前限制：

- `heuristic_weight>1` 会改变路径选择并放弃离散最优性保证；CBS 强制权重 1.0。
- 全机体校验是采样近似，不是连续时间无碰撞证明；已加入预约内部 TimedPose 边界，但仍不能替代连续扫掠证明。
- 当前场景的全强制放飞组合存在几何不可行情况，集成测试使用 `recovery_count=3, launch_count=1` 的有效组合，不能把该组合误写成全规模能力。

## 4. 小规模离散 CBS

实现位于 `src/deck_rl/cbs.py`：

- 根计划独立生成，检测两两时空冲突后两路分支重规划。
- 冲突检测包含运动轨迹、起点占用和终点占用。
- 按联合 makespan 做 best-first 排序，分别记录高层分支和低层展开数。
- `optimal` 只用于当前整组轨迹通过所有冲突检查的情况；`no_solution` 与 `budget_exhausted` 分开返回。
- CBS 强制 `heuristic_weight=1.0`，最优性声明只适用于明确的离散网格、时间 tick、运动原语和碰撞模型，不宣称连续甲板全局最优。

已通过 5 类测试：独立无冲突、head-on 重规划、共享目标无解、窄通道无解、预算耗尽。

## 5. 实测与验证

- SIPP 专项及新增反例：22 项通过。
- CBS 专项：5 项通过。
- 全量回归：**154 passed**，日志 `output/baseline/pytest_after_cbs_optin.txt`。
- 生成场景 `recovery_count=3, launch_count=1`：完成，`makespan=25.6679 min`，证明回收—保障—调运—放飞链可运行。
- 中间实现快照曾比较同一场景：SIPP `31.9559 min`、physical_v2 `29.3022 min`，墙钟约 14 s 对 147 s。该比较包含不同搜索权重和候选语义，**不作为最终算法优劣或单变量性能结论**。
- Windows 锁超过 10 秒的真实等待测试通过（约 12.33 s）。

## 6. 尚未完成或不能声称的事项

- 尚无 CP-SAT/MILP 的完整小规模联合最优模型与下界报告。
- 尚无动态外生障碍、未知意图、感知延迟/噪声的完整 POMDP 实验。
- 尚无统一布列—调度新 RL 架构的统计显著优越性证据。
- 尚无连续非完整动力学和连续时间全机体碰撞的最优性证明。
- 多机 CBS 目前只覆盖小规模离散基线，不能直接等同于真实甲板连续 MAPF。
- 当前还不能把 SIPP/CBS 的结果写成“全过程时间最短”或“全局最优”。

## 7. 下一阶段建议顺序

1. 将当前离散场景和碰撞语义固化为精确基准，补 CP-SAT/MILP 小实例与下界。
2. 用统一 case manifest 和统计协议比较传统 SIPP、CBS、规则、串行 RL 与统一 RL。
3. 再进入动态路径 RL-only、同一策略＋安全层、传统重规划三组对照。
4. 对当前全强制放飞不可行场景单独做几何与业务约束审查，不用删减场景掩盖问题。
