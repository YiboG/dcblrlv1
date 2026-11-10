# dcblrlv1 项目交接文档


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

日期：2026-10-27  
工作目录：`D:\project\dcblrlv1`  
源工程：`D:\project\dcbl2`（只读，未修改）

> 新对话交接请优先读 [HANDOFF_NEW_CHAT.md](HANDOFF_NEW_CHAT.md)（2026-10-29 最新口径：四道独立排队，重放 31.26/48.50/68.54 min）。本文件其余内容是历史 V1 记录。

## 1. 当前结论先行

本项目已经完成工程接管、统一 SMDP 设计、实验基础设施、文献调研、SIPP 路径规划、独立 CBS 多机避让基线、Dubins/Reeds–Shepp 曲率约束路径接入，以及 8–15 机布局层 Task 1–4。**2026-10-27 最新主线结果**：回收/放飞由 Hybrid A* 使用 Dubins 精确目标连接；调运 SIPP 使用 Reeds–Shepp 曲线边并保留动态等待；CBS 通过 `MotionRequest.wheelbase_m` 使用各机最小转弯半径，但目前是独立基线，尚未接入事件环境调度循环；新增独立 `curve_rrt` 配置，D-Path-RRT 使用 Dubins、RS-Path-RRT 使用 Reeds–Shepp，并接入障碍、时间预约、全机体校验和调度轨迹。固定两机调运场景完成，产生一条 `GR069` 的 Reeds–Shepp 调运记录；3.5–5.0 m 牵引车轴距范围内均完成。布局层新增显式机位角色/容量、通道图、静态可达矩阵、8/10/15 机容量验收和布局动作掩码（详见 1.3 与 `docs/layout_graph.md`）。当时全量回归为 **259 passed**，日志为 `output/integrated/pytest_after_rl.txt`（布局层阶段的 240 passed 日志仍保留在 `output/baseline/pytest_after_layout_layer.txt`）。V2 之后的当前全量为 **364 passed**，日志为 `output/v2/pytest_full_rl_b2.txt`。

曲率规划说明见 [Dubins / Reeds–Shepp 曲率约束路径规划](D:/project/dcblrlv1/docs/curvature_planning.md)，RRT 说明见 [曲率约束 RRT 路径规划](D:/project/dcblrlv1/docs/rrt_curve_planning.md)。实际轨迹分别为 `output/baseline/curvature_demo.json` 和 `output/baseline/rrt_curve_demo.json`。固定两机场景另存 `output/baseline/ford_curvature_towing.json`，其中包含一条 297 点的 `GR069` Reeds–Shepp 调运轨迹；同场景 SIPP/RRT 对比见 `output/baseline/planner_comparison_fixed_towing.json`，3.5–5.0 m 轴距敏感性见 `output/baseline/tow_wheelbase_sensitivity.json`。

固定 8 机编队在前向曲率规划下会逐步封住后续回收停车通道，增加停车区域和提高前瞻深度都未能在可接受时间内消除；该编队不用于调运性能结论。这是停车布局与曲率可达性的联合问题，不写成路径规划成功。

## 1.1 路径规划实现与审查状态

RRT 已按 [设计方案](D:/project/dcblrlv1/docs/superpowers/specs/2026-10-27-rrt-curve-planners-design.md) 和 [实施计划](D:/project/dcblrlv1/docs/superpowers/plans/2026-10-27-rrt-curve-planners.md) 完成。独立审查发现的运动轨迹丢失、倒车朝向错误、发射跑道入口、终点占用、配置校验和 seed 重置问题均已用失败回归修复；复审无剩余 Critical/Important 问题。

已知边界：RRT 是静态空间规划，动态预约只通过完整轨迹的安全延迟出发处理，不等同于时空 RRT；当扩展步长明显小于最小转弯半径且前方有贴近连续障碍时，树扩展可能停滞。RRT 不提供最短时间或 RRT* 渐进最优保证。

技术报告已生成：[Markdown](D:/project/dcblrlv1/docs/舰载机甲板路径规划技术报告.md) 与 [PDF](D:/project/dcblrlv1/docs/舰载机甲板路径规划技术报告.pdf)，共 8 页。报告聚焦路径规划模型、算法、实验和结果分析，包含固定调运、轴距敏感性和 SIPP/RRT 同场景对比；CBS 明确定位为独立多机基线，不声称已接入完整调度循环。

## 1.2 下一阶段：布局—路径—调度一体化

8–15 机的下一阶段已单独整理为新对话交接：

- [新对话交接](D:/project/dcblrlv1/docs/HANDOFF_LAYOUT_RL.md)
- [一体化设计规格](D:/project/dcblrlv1/docs/superpowers/specs/2026-10-27-integrated-layout-path-scheduling-rl-design.md)
- [实施计划](D:/project/dcblrlv1/docs/superpowers/plans/2026-10-27-integrated-layout-rl.md)
- [布局层实现说明](D:/project/dcblrlv1/docs/layout_graph.md)

交接基线已重新运行；计划 Task 5–7（图观测、H-GAT-PPO、评估与案例）已完成。当前重点是验证集 checkpoint 选择、策略稳定性，以及 6/8 机未取证场景的布局或作业方式调整。固定 8 机在曲率规划下的停车布局仍未取证，不能视为已完成。

## 1.3 一体化布局层进展（2026-10-27 续）

计划 Task 1–4 已实现并通过专项测试，但尚未训练任何 RL：

- `src/deck_rl/layout.py`：`SiteRole`、区域容量、通道与进入节点；旧配置自动转换为等价角色图，指纹不变。机位按全机体包络计算 `supported_types`，并静态预计算包络覆盖哪些通道中心线（`corridor_conflicts`）。
- `src/deck_rl/reachability.py`：基于现有曲率规划器的静态可达矩阵与失败状态（`no_path/budget_exhausted/invalid_request`），支持前向 Dubins、倒车 Reeds–Shepp 和被占机位的阻断查询。
- `src/deck_rl/layout_scenarios.py`：`validate_capacity`/`require_capacity` 在环境构造前检查回收、支持、调运、起飞等待、通道与逐机型机位容量；`validate_site_reachability` 做前向/倒车抽样探测。
- `src/deck_rl/integrated_actions.py`：布局硬掩码，检查角色、机型适配、区域容量和“停放包络封住通道”。通道规则是静态几何判定，不做逐动作路径规划；全部候选被封时回退到通过硬约束的候选，避免人为死锁。
- `src/deck_rl/planner_factory.py`：环境与可达性矩阵共用同一规划器构造；规划器补充 `last_failure_reason` 诊断，不改变路径结果。

新增配置 `integrated_layout_8/10/15.yaml` 分别通过容量验收并能构造环境；回收/支持/调运/起飞容量见 `docs/layout_graph.md`。这三项只证明容量与初始布局成立，**不证明完整流程成功**，也没有 15 机成功率结论。

8 机曲率编队的停车可行性仍是开放问题；布局容量与通道规则只是把“当前可停、后续无路”变成显式约束和诊断，不自动产生可行布局。

## 1.4 图观测、H-GAT-PPO 与实验结果（2026-10-27 续）

计划 Task 5–7 已实现并完成一次真实训练/测试/案例生成：

- `src/deck_rl/graph_observation.py`：飞机/任务/机位/区域/通道/跑道/资源/全局节点，9 类有向边，29 维动作特征和动作→实体索引；不按名称哈希。
- `src/deck_rl/hgat_policy.py`：3 层 × 4 头异构图注意力，动作指针打分，掩码 logits，357,442 参数；检查点保存图 schema。
- `src/deck_rl/integrated_training.py`：成功示范行为克隆 + 逐 episode GAE 的 masked PPO + 4→5 机课程；场景变化来自停车机位池重采样，训练种子与场景种子分离。
- `src/deck_rl/integrated_experiments.py`：同场景规则/学习策略配对评估、paired bootstrap、案例与 SVG 布局图。
- `src/deck_rl/episode_plot.py`：把完整 episode 的每条路径、实际停放点/朝向、最终放飞与保障时间线画成一张图；编号路径与移动明细表、甘特时间轴对应。5 机案例见 `output/integrated/cases/episode_5ac_seed5007.png`。
- `src/deck_rl/integrated_feasibility.py`：**失败定义与可行解保证**。`deadlock` 只表示当前硬约束动作集为空；`solve_guided_portfolio` 用“规则 incumbent + H-GAT 引导束搜索 + 启发式引导束搜索”找回可行计划，找不到时报告“未取证”而不是“不可行”。
- 训练结果：16 个训练 episode 中 10 个成功；BC 损失 0.2847→0.1807。
- 留出评估（8 个场景种子）：规则 3/8、行为克隆 3/8（成功 makespan 平均 +0.50 min，95% 区间 [0.05, 1.20]）、PPO 最终策略 2/8（+39.23 min，区间 [36.18, 42.27]）。BC 复现规则行为，PPO 在 16-episode 预算下退化；不声明 RL 优越。
- 可行性取证：8 个留出场景全部找到完整见证，因此规则/BC 的 5 个失败是策略失败，不是几何不可行。组合兜底达到 **8/8**，makespan 中位数 31.37 min；5000/5001/5002/5005 由 H-GAT 引导找到，5003 由启发式引导兜底，5004/5006/5007 用规则 incumbent。
- 规模外推：6 机 5200 已取证可行（30.64 min，束搜索）；6 机 5201、8 机快速全编队、8 机曲率全编队尚未找到见证，标记为**未取证**。8 机曲率 24 步、366.9 s 后 deadlock。
- 实现过程中发现并修复了掩码把跑道 id `CAT1` 当成机位节点、误拒全部放飞动作的缺陷；修复后 4/5 机流程可以完成。

完整报告见 [Markdown](D:/project/dcblrlv1/docs/舰载机甲板布局调度强化学习报告.md) 与 [PDF](D:/project/dcblrlv1/docs/舰载机甲板布局调度强化学习报告.pdf)，实验协议见 [一体化布局 RL 实验协议](D:/project/dcblrlv1/docs/experiments/integrated_layout_protocol.md)。全量测试以 `output/integrated/pytest_after_episode_plot.txt` 为准。

## 1.5 有限机位布局与键点路径 V2（2026-10-27 下午）

> **口径更新（2026-10-29）**：本节记录 2026-10-27 的“Reeds–Shepp 全向滑行 +
> 无放飞屏障 + `inspection` 命名”旧口径，结果 27.11/45.89/53.49（重放
> 27.29/45.37/55.70）已被取代，旧产物保留在
> `output/v2/_legacy_rs_20261028/`，不要与新结果混用。下面这一段正文里的
> 32.30/55.06/74.12 是 2026-10-28 的单起飞队列口径，也已取代；单队列产物保留在
> `output/v2/_legacy_runway_20261029/`。当前口径见
> [新对话交接](HANDOFF_NEW_CHAT.md)：回收/放飞前向 Dubins、6 m 起步直行、
> 5 m 末端对正、2 m 牵引车包络、回收门控、放飞屏障、全部放飞、四道独立排队、
> 并发上限 3（三档峰值 3）、起飞走廊参与碰撞检查；4/10/15 机重放
> 31.26/48.50/68.54 min，全部 feasible，三档都不是 optimal；
> 任务键为 `fuel/disarm/arm/ins`，界面显示“加油/卸弹/挂弹/惯导对准”。

按专家 briefing 的交付方向，新增独立包 `src/deck_rl_v2`，V1 的 `deck_rl` 环境、配置指纹和检查点未改。交付文档：[有限机位布局分配与键点路径](D:/project/dcblrlv1/docs/deck_v2_finite_slot.md)（[PDF](D:/project/dcblrlv1/docs/deck_v2_finite_slot.pdf)），其中第 2、3 节是可直接对接的输入/输出字段清单；完整程序方案见 [V2 完整程序方案](D:/project/dcblrlv1/docs/v2_complete_program_design.md)。

- 场景：291.6 × 70.1 m 数字化甲板，19 个 22 × 12 m 阵位，5 排（右舷 R1/R2、艏部 BW、艉部/左舷 SP/SQ），两阶段停放：15 个回收位、3 个起飞位、SP01 拖运喉部，1 m 机体间距，5 m 最小转弯半径，2 m/s 滑行速度；舰岛 30 × 10 m。阵位按旧工程的三块停机区（艏部/右舷降落停放、右舷起飞停放、艉部/左舷起飞停放）和开源 spotting 规则重排：沿舷边、机头朝内/前，右舷/艏部 0°、艉部/左舷 SP 24°/SQ 48°；跑道中心线不设阵位，艉部/左舷等待位与旧工程 foul-line 带按降落/起飞时间互斥共享。
- 算法：CP-SAT 分配（makespan 目标、排纪律、任务优先/资源容量、分配层移动串行）+ 确定性贪心 incumbent + 键点 Reeds–Shepp 网络（1 m 采样、全机体校验）+ 路由修复 + 固定步长重放；重放调度器允许最多 3 架同时调运/放飞滑行，并做时间参数化移动-移动与静止等待检查。
- 完整程序：`src/deck_rl_v2/program.py` 提供 `DeckProgram`/`ProgramRequest`/`ProgramResult`，`py -m deck_rl_v2 program` 或 `examples/program_request_15ac.json` 可一键跑完；路径查询已改为 A*（欧氏启发式），新增任意起终点 `PathNetwork.plan_between`；产物增加 `_program.json` 和自包含 `_viewer.html`（播放/暂停/时间滑块）。默认三个场景全部放飞，最终帧甲板为空，控制栏显示已放飞数等于机数。
- 拖运：两阶段“回收停放区→起飞停放区”已实现，含 `relocating` 状态、回收/拖运/放飞四段排程；`ProgramRequest.relocations`（外部拖运计划）仍未接受，传非空会报 `NotImplementedError`。
- 结果：默认三档全部放飞（4/4、10/10、15/15），最终状态全部为 `launched`。4 机 CP-SAT `optimal` 31.53 min（重放 32.30）；10 机 `feasible` 51.45（重放 55.06）；15 机 `feasible` 62.38（重放 74.12）。10 机 CP-SAT 在 P09 回收路径复原失败，回退 greedy；15 机 CP-SAT 分配 64.55 min 高于贪心 62.38 min，选择贪心。路径空间最小间距 1.128 / 1.275 / 1.275 m，全部高于 1 m；全部放飞使最终停放最小间距为空。重放并发上限 3，4 机峰值 3，10/15 机峰值 2。
- 15 机最紧路径是 `P07` 对 `P06` 的调运/停放段 1.275 m。路径空间按 1 m 采样，比固定步长帧审计更严；另用 `tools/audit_v2_collisions.py` 以 dt=0.01 min 独立复核 15 机：20,370 次成对检查、656 次移动-移动检查，最小 1.2750 m，无碰撞，结果在 `output/v2/collision_audit_15ac.json`；4 机最小 1.1027 m。
- RL A/B1/B2 阶段：`src/deck_rl_v2/rl` 已实现回收位（A）、回收位 + 起飞位（B1）和固定分配的事件顺序（B2）候选，动作掩码、BC+masked PPO 和基线回退；A 的 4/10 机候选重放 33.37/55.27 min、15 机 dead-end；B1 的 4 机 33.57 min、10/15 机 dead-end；B2 的 4 机 32.89 min、10 机 55.06 min、15 机 79.63 min；均未短于基线，`candidate_source` 保持 `baseline`。分配与调度的联合策略尚未实现。详见 [强化学习接入方案](D:/project/dcblrlv1/docs/强化学习接入方案.md)。
- 飞机图片：旧素材 `j-15.jpg`、`E-2C.png`、`F-35C.png` 已由 `tools/prepare_aircraft_images.py` 规范化到 `assets/aircraft/`，并生成按折叠轮廓裁切的 `*_folded.png`。布局图、回放页和 GUI 使用折叠版，机身长度按折叠轮廓定标；图位标签为“机位 飞机”（如 `R202 P01`）。图片不是碰撞几何；`--no-images` 可关闭。
- 保障任务：旧口径曾把 `disarm` 改名为 `inspection`（界面显示“检修”）；2026-10-28 已恢复为 `disarm`，界面/报告统一显示“卸弹”，时长仍沿用 A/B/C=3/4/5 min、资源为 weapon；旧日志中的 `inspection` 仅作历史记录。
- 完整算例：`docs/v2_15ac_walkthrough.md` / `.pdf` 按仿真时间逐条列出 15 机两阶段全部 271 个事件（回收、保障任务、拖运、放飞），事件清单在 `output/v2/deck_v2_15ac_events.csv`。
- GUI：`src/deck_rl_v2/gui.py`（`py -m deck_rl_v2.gui`，或双击 `start_v2_demo.lnk` / `一键启动V2演示.bat`）提供场景/模式/预算选择、阶段日志、甲板图片与当前路径、保障任务标记、拖运牵引车、甘特图、播放/时间滑块、碰撞复核指标和最终分配表。默认只显示当前时刻路径，勾选“显示全部路径”才看整体规划；后台线程运行，不复制求解逻辑。
- 测试：V2 专项 101 个，全量 **364 passed**（`output/v2/pytest_v2_rl_b2_all.txt`、`output/v2/pytest_full_rl_b2.txt`）。`ortools>=9.8`、`torch` 和 `Pillow` 已装入 `.venv`，`ortools`/`torch` 写入 `pyproject.toml`。
- 产物：`output/v2/deck_v2_{4,10,15}ac_{allocation,plan,clearance,summary}.json`、`_frames.csv`、`_layout.svg/.png`、`_viewer.html`、`_program.json`；全部放飞 campaign 日志 `output/v2/campaign_all_launch.log`。
- 证据边界：22 × 12 是规划包络，真实轮廓是折叠轮廓（J15 21.9×7.4、F35C 15.7×9.1、E2C 17.55×8.94，折叠尺寸）；若把 22 × 12 当真实轮廓，当前 19 位目录报告 24 条违规（集中在 SP02/SP04 斜置位），不能直接沿用。两阶段“回收停放区→起飞停放区”已实现（回收/保障/调运/放飞四段）；外部 `relocations` 计划仍未接受，拖车数量、速度、转弯半径和清障通道要求待标定。回收仍串行，调运/放飞滑行上限 3（4 机峰值 3，10/15 机峰值 2）；所有跑道共享一个放飞队列；291.6 × 70.1 不是精确 300 × 70。
- 阵位依据：USS Kennedy/Forrestal 甲板照片、DTIC ADA432176、辽宁舰斜置停机位讨论、旧工程 `carrier_deck_v1` 的三块停机区与 45° 朝向规则；只采用原则，不复制具体阵位图。
- 复现：`py -m deck_rl_v2 validate --scenario configs/deck_v2_15ac.yaml`、`py -m deck_rl_v2 run --scenario configs/deck_v2_15ac.yaml --time-limit 60 --output-dir output/v2`、`py -m pytest tests/test_v2_*.py -q`。



## 2. 已完成的设计与文档

### 总体设计与实验协议

- [统一设计规格](D:/project/dcblrlv1/docs/superpowers/specs/2026-10-26-unified-deck-rl-design.md)
- [统一 SMDP 与分层接口](D:/project/dcblrlv1/docs/model/unified_smdp.md)
- [预登记实验协议](D:/project/dcblrlv1/docs/experiments/protocol_v1.md)
- [第 1 阶段计划](D:/project/dcblrlv1/docs/superpowers/plans/2026-10-26-phase-1-model-literature-protocol.md)
- [第 1 阶段审查](D:/project/dcblrlv1/docs/research/phase_1_review.md)
- [第 2 阶段进展审计](D:/project/dcblrlv1/docs/phase_2_progress.md)

已确认的研究边界：

- 本阶段只把舰载机作为独立决策主体，人员和班组暂不单独学习排班。
- 小规模用精确模型验证最优性；中大规模只追求高质量近似，不宣称通用 RL 全局最优。
- 动态路径先研究完全可观测事件，再扩展未知意图、延迟和噪声。
- 统一优化指统一状态转移与全流程回报，不要求单一端到端网络。
- 最优性声明只适用于明确的离散模型，连续甲板不自动继承。

### 文献证据

- [证据总表](D:/project/dcblrlv1/docs/research/literature_evidence.md)
- [调度全文核查](D:/project/dcblrlv1/docs/research/scheduling_fulltext.md)
- [动态 RL 全文核查](D:/project/dcblrlv1/docs/research/dynamic_rl_fulltext.md)
- [经典路径与精确基线全文核查](D:/project/dcblrlv1/docs/research/classical_baselines_fulltext.md)
- [检索与下载清单](D:/project/dcblrlv1/文献/unified_rl/search_manifest.md)

结果：387 条检索输入，去重后 295 条；成功下载 29 篇 PDF；16 篇核心论文完成带页码 E2 核查。S2 多次连接失败，部分 OpenAlex 检索出现 401，因此不能声称三源完整覆盖或全球 SOTA。

## 3. 已验证的工程基础设施

### 代码与训练

- 从 `dcbl2` 导入源码、配置、测试、文档和可视化资源；来源文件保持一致。
- Python 3.10 独立环境位于 `D:\project\dcblrlv1\.venv`，实际依赖包括 PyTorch 2.14.1+cpu、NumPy 2.2.6、Shapely 2.1.2。
- PPO 非终止截断已改为最终状态价值 bootstrap；真实终止和无动作死锁保持零 bootstrap。
- `EvaluationCase` 的 recovery/initial/launch 数量参数已贯通策略、基线和 CLI 缓存。
- 训练随机种子与场景种子解耦；BC 缓存按 fixed/generated 模式、完整配置指纹和场景偏移隔离。
- regret CI 使用可复现配对 bootstrap；零方差和少于 4 对样本不再误报统计优越。
- 新增环境初始化与完整在线时间字段，区分 assigned/evaluable/executed，未执行场景不再按 0 秒计入算法耗时。

### 实验注册与隔离

相关文件：`src/deck_rl/experiment.py`、`evaluation.py`、`cli.py`、`experiment_suites.py`。

已实现：

- `split / scenario_family / replicate_index / case_uid`。
- 每规模多重复用例、请求种子和实际物化种子校验、全局场景指纹校验。
- 跨报告持久注册表、请求键与物化 delta 校验。
- 事务锁覆盖预检—执行—登记，支持 positional Namespace 装饰器。
- Windows 非阻塞锁重试和超过 10 秒等待测试。
- 物化配置在 solver/BC/训练前检查，避免先使用违规场景再报错。
- 旧报告加载、fixed_scenario 和 legacy 历史兼容。

### 其他正确性修复

- `state_key` 已加入 `relocated_at`，避免调运相关状态被错误去重。
- PPO 工厂、CLI 数量参数和 `initial_count/launch_count` 使用情况均有回归测试。
- `max_relocation_attempts` 现在包含预筛目标评估和实际规划调用，并与 `max_relocation_targets` 同时生效。
- `MotionPlannerConfig` 可选字段放在 `generation` 后，避免位置构造器兼容问题。

## 4. SIPP 与传统规划现状

### 已实现

主要文件：`src/deck_rl/planner.py`、`src/deck_rl/env.py`、`configs/carrier_deck_v1_sipp.yaml`。

- 整数时间 SIPP：节点、安全区间、方向三维状态。
- 安全等待、延迟进入目标、非网格目标旋转计时和真实初始朝向。
- 转向约束进入搜索状态；轨迹保留 departure，dwell 不再被改写成慢速移动。
- 固定优先级多机规划，包含未来起点、终点和启动预约。
- Composite：调运使用 SIPP，回收/放飞使用 Hybrid A*，不再继承调运启发式权重。
- 本机旧 reservation 在规划时排除，启动新运动时清理旧占用。
- 完成后的目标占用通过启动预约保留，移动前清理。
- 目标占用在 `sipp_grid` 下启用；旧 V1/physical_v2 不启用新语义。
- 静态几何边缓存、预约段缓存、Shapely 全机体覆盖和 STRtree。
- `purpose=stationary` 与拖车 clearance 分离，避免把拖车附加包络永久放大。
- 新增 `max_relocation_attempts` 可选上限，其他 profile 保持原语义。
- 目标旋转按分钟换算 tick，并向上取整；非网格终点也计入旋转时间。

### 已验证的有效场景

`recovery_count=3, launch_count=1` 的生成场景已完成，说明回收—保障—调运—放飞链可运行。原全强制放飞组合在当前几何与固定障碍下存在不可行情况，需要单独做场景审查，不能删除该问题或据此宣称全规模能力。

### 性能证据边界

- 中间快照中，SIPP 的 makespan 为 31.9559 min，physical_v2 为 29.3022 min；墙钟约 14 s 对 147 s。
- 该比较包含搜索权重、候选语义和实现差异，不能作为单变量算法优劣结论。
- 优化手段包括边缓存、预约段缓存、启发式权重和候选上限，不保证最优路径或最短 makespan。
- 全机体校验是采样近似，不是连续无碰撞证明；已加入预约内部 TimedPose 边界，但不能据此宣称连续安全。

## 5. CBS 当前状态与证据边界

### 当前实现

文件：`src/deck_rl/cbs.py`。

- 累积 per-agent constraints，按联合 makespan best-first；
- 冲突检测使用相对运动的二次距离方程，得到真实冲突位置及连续时间区间；
- 优先处理终点占用冲突，其余冲突按时间选择；
- 支持起点/终点占用、外部预约、path-only reservation fallback 和预算状态；
- 低层强制 `heuristic_weight=1.0`，并校验重规划后的自身起终点占用。

### 功能验证

`tests/test_cbs.py` 覆盖独立无冲突、相向绕行、交叉错峰、外部移动预约等待、永久共享终点、狭窄走廊失败安全、外部冲突和预算状态。`output/baseline/cbs_avoidance_demo.json` 保存了三个实际联合无碰撞轨迹。

### 仍需注意

1. 永久共享终点在当前“占用到时域结束”语义下无解；合法错峰是指交叉点/中间路径或外部移动预约，不代表两机可永久占据同一终点。
2. 狭窄对向走廊在默认预算下返回 `budget_exhausted`，不能称为严格无解证明。
3. 低层预算曾失败时，即使另一分支返回轨迹，也不能宣称联合最优；结果状态会保留该限制。
4. 全机体环境校验和连续曲率动力学不属于该离散 CBS 的证明范围。
5. 原始离散 CBS 场景不含解析曲线；曲率能力由 `carrier_deck_v1_curvature.yaml` 启用，详见 `docs/curvature_planning.md`。采样校验不等于连续扫掠证明。

## 6. 下一步建议顺序

### A. 把错峰/避让能力接入实际任务场景

1. 复用 `output/baseline/cbs_avoidance_demo.json` 的交叉、相向和外部移动预约场景作为最小功能基准。
2. 检查环境调用层目前使用固定优先级 SIPP 还是 CBS，明确哪些调运会进行联合重规划，避免只实现算法却未在业务流程中启用。
3. 在实际回收—保障—调运—放飞链中记录等待、绕行、失败状态和在线计算耗时，不先启动大规模 RL 训练。

### B. 曲率路径的后续验证

Dubins/Reeds–Shepp 已接入 opt-in 配置。后续重点是更多实际障碍场景、曲线采样与连续扫掠误差评估，以及真实牵引车轴距标定；未提供 `tow.wheelbase_m` 时只能称为论文近似的舰载机轴距回退。

### C. 精确小模型与动态路径 RL

精确模型只在明确离散模型上报告 incumbent、lower bound 和 gap。动态路径 RL 仍按固定优先级 SIPP、滚动重规划、RL-only、RL＋安全层的顺序推进，不预设 RL 一定优越。

## 7. 常用命令

在 Git Bash、工作目录 `D:\project\dcblrlv1` 下执行：

```bash
source .venv/Scripts/activate

# 全量测试
py -m pytest -q

# SIPP 专项
py -m pytest tests/test_sipp.py -q

# CBS 专项
py -m pytest tests/test_cbs.py -q

# 固定规则场景
py -m deck_rl.cli simulate --policy heuristic --fixed-scenario --seed 0 --output output/baseline/heuristic.json

# 生成场景 smoke
py -m deck_rl.cli simulate --policy heuristic --seed 0 --output output/baseline/generated.json

# 最小 PPO 训练链
py -m deck_rl.cli train --updates 1 --episodes-per-update 1 --epochs 1 --device cpu
```

注意：用户环境要求运行 Python 一律使用 `py`，不要使用裸 `python`。文献检索与下载使用 `py D:\research\lit\lit.py ...`，并按 `<项目>\文献\<任务名>\` 归类。

## 8. 复审与协作约定

- 用户已授权按推荐计划连续执行，不需要逐项等待确认。
- 破坏性操作、研究范围实质变化或无法本地解决的阻塞才需要暂停询问。
- DeepSeek/子智能体任务遵循 [委派审核协议](D:/project/dcblrlv1/docs/superpowers/delegation-protocol.md)：完整任务包、TDD、systematic-debugging、verification-before-completion，主线复核和重新测试。
- 本轮使用用户已有 DeepSeek API 配置尝试了曲线实现与公式短审查；两次响应均因输出长度耗尽而无正文，未采用其代码。曲线实现由主线依据标准公式完成，并另派通用子智能体做只读审查。
- 独立审查发现的倒车剪枝、折返点误拒、配置静默回退和 incumbent 提前返回问题均已用失败回归修复；最终复审无剩余 Critical/Important 正确性问题。
- 未执行 Git commit 或 push。

## 9. 新对话建议首条指令

> 先阅读 `D:\project\dcblrlv1\docs\HANDOFF.md`、`docs\deck_v2_finite_slot.md`（V2 当前主线，含输入/输出接口清单）、`docs\HANDOFF_LAYOUT_RL.md`、`docs\layout_graph.md`、`docs\舰载机甲板布局调度强化学习报告.md` 和 `docs\experiments\integrated_layout_protocol.md`。V2 独立包 `deck_rl_v2` 已完成舷边两阶段阵位（19 位、15 回收位 + 3 起飞位 + SP01 拖运喉部，含 0°/24°/48° 朝向）、键点 Reeds–Shepp 路径、拖运/路由修复、固定步长重放、全部放飞和并发滑行（上限 3；4 机峰值 3，10/15 机峰值 2）：4 机 CP-SAT 分配 optimal 31.53 min（重放 32.30）、10 机 feasible 55.06 min、15 机 feasible 74.12 min，最终均为 4/4、10/10、15/15 已放飞。先守住口径：15 机不能写成最优；阵位按旧工程三块停机区和开源 spotting 原则重排，跑道中心线不设阵位（艉部等待位与 foul-line 带时间共享），但 22 × 12 仍是规划包络（若按真实轮廓会报 24 条违规）；两阶段拖运已实现，回收串行，调运/放飞滑行最多 3 架同时移动，所有跑道共享一个放飞队列。GUI 可用 `py -m deck_rl_v2.gui`，或双击 `start_v2_demo.lnk` / `一键启动V2演示.bat` 演示完整流程；下一步优先确认 22 × 12 的真实含义、拖车数量/速度/转弯半径、外部 `relocations` 是否需要、周四接口数据流与按跑道排队。V1 的失败口径仍然有效：deadlock 只表示当前硬约束动作集为空，不等于场景不可行；6 机 5201、8 机快速和 8 机曲率仍是未取证而不是不可行。不要重写现有路径规划器，不要跳过全机体校验，不要删除失败样本。所有文件留在 `D:\project\dcblrlv1`，Python 用 `py`。
