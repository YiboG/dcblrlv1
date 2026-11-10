# 新对话交接：布局—路径—保障调度一体化


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

日期：2026-10-27  
工作目录：`D:\project\dcblrlv1`  
Python：一律使用 `py` 启动器  
仓库状态：不是 Git 仓库，无提交历史

## 1. 新对话起始指令

把下面这段直接发给新会话：

> 先阅读 `D:\project\dcblrlv1\docs\HANDOFF.md`、`docs\HANDOFF_LAYOUT_RL.md`、`docs\superpowers\specs\2026-10-27-integrated-layout-path-scheduling-rl-design.md` 和 `docs\superpowers\plans\2026-10-27-integrated-layout-rl.md`。当前路径规划已经完成，下一阶段是 8–15 机的布局—路径—保障调度一体化强化学习。先运行交接基线，再按计划从 Task 1 开始，以 TDD 实现机位角色、容量、通道图和可达性。不要重写现有路径规划器，不要跳过全机体校验，不要把 RL 未经统计验证说成优越。所有文件只写入工作目录，Python 用 py。

## 2. 当前阶段结论

路径规划子项目已经形成可用基线：

- Dubins 和 Reeds–Shepp 解析曲线；
- 回收/放飞 Hybrid A* + Dubins；
- 调运 SIPP + Reeds–Shepp；
- 独立 CBS 多机避让基线；
- D-Path-RRT 和 RS-Path-RRT；
- 动态预约的安全延迟出发、显式等待和全机体包络校验；
- 两机固定调运场景完成，生成 `GR069` 调运记录；
- 3.5–5.0 m 牵引车轴距敏感性完成；
- SIPP 与曲线 RRT 在同一场景上的工程对比完成；
- 技术报告 Markdown/PDF 已生成。

布局层已按实施计划完成 Task 1–4：

- `src/deck_rl/layout.py`：显式角色、区域容量、通道、进入节点和静态通道冲突；旧配置等价转换且指纹不变。
- `src/deck_rl/reachability.py`：静态可达矩阵、前向 Dubins/倒车 Reeds–Shepp 探测、失败状态和被占机位阻断查询。
- `src/deck_rl/layout_scenarios.py`：环境构造前的机队容量验收与抽样路径探测。
- `src/deck_rl/integrated_actions.py`：布局硬掩码（角色/机型/区域容量/封路）。
- `src/deck_rl/planner_factory.py`：环境与矩阵共用规划器构造，补充失败原因诊断。
- `configs/integrated_layout_8/10/15.yaml`：三种规模通过容量验收并可构造环境。

这些进展只覆盖布局与动作合法性，不包含训练、图观测或完整 8/10/15 机调度成功结论。

图观测与 H-GAT-PPO 已随后完成（同一工作目录）：

- `src/deck_rl/graph_observation.py`：异构实体图（8 类节点、9 类边、29 维动作特征）。
- `src/deck_rl/hgat_policy.py`：3 层 × 4 头图注意力 actor-critic（357,442 参数），动作指针打分与掩码。
- `src/deck_rl/integrated_training.py`：成功示范 BC + 逐 episode GAE 的 PPO + 4→5 机课程；场景变化来自停车池重采样。
- `src/deck_rl/integrated_experiments.py`：同场景配对评估、paired bootstrap、案例与 SVG。
- 留出评估：规则 3/8、BC 3/8（成功场景慢 0.50 min，95% 区间 [0.05, 1.20]）、PPO 最终策略 2/8（慢 39.23 min，区间 [36.18, 42.27]）。
- 可行性取证（`integrated_feasibility.py`）：8 个留出场景全部有完整见证，规则/BC 的 5 个失败是策略失败；组合兜底（规则 incumbent + H-GAT 引导 + 启发式引导束搜索）达到 **8/8**，makespan 中位数 31.37 min。
- 规模：6 机 5200 已取证可行（30.64 min）；6 机 5201、8 机快速全编队、8 机曲率全编队未找到见证，标记为未取证（曲率 24 步、366.9 s 后 deadlock）。

完整分析见 `docs/舰载机甲板布局调度强化学习报告.md` 与同名 PDF（9 页），协议见 `docs/experiments/integrated_layout_protocol.md`。

**CBS 尚未接入 `DeckOperationEnv` 的完整调度循环。** 它是独立多机规划基线，报告已按此定位表述。

**固定 8 机编队在前向曲率规划下仍未找到完整布局。** 主区停车会逐步封住后续大机体的回收入口。已经验证过单一主区、多区域溢流和一步可达性检查，都不足以稳定解决；这不是等待能消除的时间冲突，而是布局与曲率可达性的联合问题。不要删除飞机或放宽净空来制造成功。

## 3. 下一阶段目标

针对 8–15 机，建立一体化高层决策：

1. 机位有显式角色和容量，不再只是随机坐标。
2. 通道和调运/起飞队列作为硬资源。
3. 每个机位预计算机型可达性和通道阻断关系。
4. 高层策略选择停车、保障、调运和放飞顺序，低层继续使用已验证路径规划器。
5. 使用异构图层注意力 PPO（H-GAT-PPO），动作由环境硬掩码过滤。
6. 小规模离散模型用 CP-SAT/MIP 提供对照或界；8–15 机报告近似性能，不宣称全局最优。

## 4. 必读文件

### 设计、计划与报告

- `docs/HANDOFF.md`
- `docs/superpowers/specs/2026-10-27-integrated-layout-path-scheduling-rl-design.md`
- `docs/superpowers/plans/2026-10-27-integrated-layout-rl.md`
- `docs/layout_graph.md`
- `docs/舰载机甲板路径规划技术报告.md`
- `docs/舰载机甲板路径规划技术报告.pdf`
- `docs/curvature_planning.md`
- `docs/rrt_curve_planning.md`

### 代码

- `src/deck_rl/config.py`：场景、运动规划、机位采样、布局配置和轨迹配置。
- `src/deck_rl/layout.py`：机位角色、容量、通道、静态冲突。
- `src/deck_rl/reachability.py`：静态可达矩阵与阻断查询。
- `src/deck_rl/layout_scenarios.py`：机队容量验收与路径探测。
- `src/deck_rl/integrated_actions.py`：布局硬掩码。
- `src/deck_rl/planner_factory.py`：统一规划器构造。
- `src/deck_rl/env.py`：事件环境、动作生成、占用、预约、全机体检查。
- `src/deck_rl/planner.py`：Hybrid/Dubins、SIPP/Reeds–Shepp、统一 `plan_motion`。
- `src/deck_rl/curves.py`：解析曲线和曲线截断。
- `src/deck_rl/cbs.py`：独立 CBS。
- `src/deck_rl/rrt.py`：曲线 RRT。
- `src/deck_rl/observation.py`：现状 V1/关系观测。
- `src/deck_rl/policy.py`, `ppo.py`：现有高层 PPO 基础设施。
- `src/deck_rl/experiment.py`, `evaluation.py`：实验注册和评估。

### 配置

- `configs/ford_towing_curvature.yaml`：已验证的两机固定调运场景。
- `configs/ford_one_stop_curvature.yaml`：8 机曲率全编队覆盖配置，当前未完成完整布局。
- `configs/integrated_layout_8.yaml`：8 机显式布局，容量验收通过。
- `configs/integrated_layout_10.yaml`：10 机显式布局，容量验收通过。
- `configs/integrated_layout_15.yaml`：15 机显式布局，容量验收通过。
- `configs/carrier_deck_v1_rrt.yaml`：RRT 配置。
- `configs/carrier_deck_v1_curvature.yaml`：曲率配置。

## 5. 交接前必须运行的命令

```bash
source "D:/project/dcblrlv1/.venv/Scripts/activate"
cd "D:/project/dcblrlv1"
py -m compileall -q src/deck_rl
py -m pytest -q
```

最终基线以 `output/integrated/pytest_after_rl.txt` 的实际输出为准。本次交接时该日志为 **259 passed**；重新执行后以新的实际输出为准，不沿用历史数字。

若要重新观察调运证据：

```bash
py -m pytest tests/test_curvature_towing.py -q
```

若要观察 8 机失败边界：

```bash
py -m pytest tests/test_rrt_integration.py -q
```

若要验证布局层：

```bash
py -m pytest tests/test_layout.py tests/test_reachability.py tests/test_layout_scenarios.py tests/test_integrated_actions.py -q
```

## 6. 已验证的实验产物

- `output/baseline/ford_curvature_towing.json`：两机固定调运，complete，19.2 min，一条 297 点 `GR069` 轨迹。
- `output/baseline/tow_wheelbase_sensitivity.json`：3.5–5.0 m 轴距，全部完成。
- `output/baseline/planner_comparison_fixed_towing.json`：SIPP 与曲线 RRT 各三次对比。
- `output/baseline/curvature_demo.json`：曲线层轨迹。
- `output/baseline/rrt_curve_demo.json`：RRT 实际甲板轨迹。
- `output/baseline/rrt_generated_smoke.json`：RRT 生成场景。
- `output/baseline/curvature_generated_smoke.json`：曲率生成场景。
- `output/baseline/cbs_avoidance_demo.json`：独立 CBS 控制场景。
- `output/baseline/pytest_after_layout_layer.txt`：布局层 Task 1–4 后的全量回归（240 passed）。
- `output/integrated/pytest_after_rl.txt`：图观测与 RL 阶段后的全量回归（259 passed）。
- `output/integrated/training_report.json`、`checkpoints/hgat_ppo.pt`、`checkpoints/hgat_bc.pt`：训练记录与检查点。
- `output/integrated/evaluation.json`、`evaluation_bc.json`、`evaluation_hybrid.json`、`feasibility_probe*.json`、`feasibility_summary.json`、`scale_6ac.json`、`summary.json`：留出评估、可行性取证、6 机外推、汇总。
- `output/integrated/cases/`：4/5 机成功案例、8 机失败案例、曲率 8 机探针、场景清单、`layout_4ac_seed5000.svg` 与 `episode_5ac_seed5007.png/svg`（完整路径、实际站位、机体摆放与时间线）。
- `docs/舰载机甲板布局调度强化学习报告.md` 与 `.pdf`：算法、数据结构、模块实现、实验结果（9 页）。
- `docs/figures/ford_towing_path.png`：报告中的调运轨迹图。
- `output/review/`：历史诊断和曲线参考，不是正式 API。

## 7. 现有实现中的关键约束

- 旧配置指纹、V1 摘要和可视化载荷必须保持；新增可选字段空值不能进入旧载荷。新增 `EnvironmentTuningConfig.integrated_action_mask` 时，`env.summary()` 和 `visualization.build_visualization_payload()` 都必须在 False 时移除该字段，否则契约黄金哈希失败。
- `MotionRequest.wheelbase_m` 用于把机型/牵引车半径传给路径规划。
- 环境对 `curve_rrt` 和 `sipp_grid` 会保存完整时间轨迹；不要把等待重新均速计时。
- 停放目标占用会保留到时间域结束；共享永久终点在不离开时不可行。
- `parking_reachability_check` 目前只检查下一架回收机的一步可达性；它不是完整布局优化，也没有解决 8 机固定编队。
- `recovery_parking_zones` 支持多区域溢流，但多区域本身不能解决通道被封死的问题。
- 布局节点通过 `Action.target_id` 表达；动作方向由 `ActionKind` 决定（PARK/LAUNCH 前向、RELOCATE 倒车），没有独立 direction/queue slot 字段。跑道就绪由 `runway_available_at`、`max_concurrent_launch_taxi` 和时间预约表达。
- 掩码的通道封路规则是构图时的保守几何判定（最大适配机型的包络覆盖通道中心线），不做逐动作路径规划；所有候选被封时回退到通过角色/机型/区域容量的候选，因此“封路”是优先规避而不是唯一硬证。
- 可达矩阵是静态层：失败不是不可达证明；`blocked_sites()` 用外接圆近似被占飞机，执行时仍由环境全机体扫掠和时间预约裁决。
- 旧配置不能作为机队容量证据；`validate_capacity()` 会明确返回 `explicit` 失败原因。
- 两机固定场景的调运路线接近直线，轴距敏感性没有产生路径长度差异；报告已如实写明。

## 8. 不要重复的弯路

- 单纯提高 `parking_lookahead_depth` 到 5 会造成组合搜索超时。
- 远端机位优先可以改善前四架布局，但第五架仍可能无路。
- 单一步可达性检查不能保证所有未来飞机可达。
- 不要用扩大安全区域之外的“更宽净空”或删除障碍来换取成功。
- 不要把 RRT 当成全局最优；它是可行性对照。
- 不要在没有离散模型和 lower bound 时写“全局最优”。
- 不要把 CBS 写成已经接入完整事件环境。

## 9. 建议的新对话执行顺序

1. 运行全量基线，确认源码与结果（`output/integrated/pytest_after_rl.txt`，259 passed）。
2. ~~按实施计划 Task 1 建立 `LayoutGraph`、机位角色和区域容量。~~ 已完成。
3. ~~Task 2 建立可达性矩阵和通道阻断关系。~~ 已完成。
4. ~~Task 3 构造 8/10/15 机容量验收配置。~~ 已完成；三种规模只验证容量，不验证完整流程。
5. ~~Task 4 接入一体化动作掩码。~~ 已完成，通过 `environment.integrated_action_mask` 启用。
6. ~~Task 5 实现异构实体图观测。~~ 已完成（7 项测试）。
7. ~~Task 6 实现 H-GAT-PPO 与训练。~~ 已完成；BC 与规则同成功率，PPO 最终策略在 16-episode 预算下退化。
8. ~~Task 7 案例、评估与报告。~~ 已完成：`docs/舰载机甲板布局调度强化学习报告.md`、`docs/experiments/integrated_layout_protocol.md`。
9. 下一步优先做验证集 checkpoint 选择、扩大 PPO rollout/场景池；把组合兜底固化为安全层；对 6 机 5201 与 8 机未取证场景做布局/作业方式调整（清障拖走、等待/重新布列），在穷举证明前不写“不可行”。

## 10. 完成判据

- 8、10、15 机都能生成通过全机体和时间预约检查的完整流程；
- 布局动作不会封死未来回收/调运/放飞通道；
- 旧路径配置和旧检查点不回归；
- RL 与规则/Beam/LNS/SIPP 基线同场景比较，失败样本保留；
- 统计结论有配对比较和不确定性区间；
- 文档记录实际命令、日志、配置和未解决问题。

当前状态：容量验收、布局角色、静态可达性、动作掩码、图观测、H-GAT-PPO 训练和配对评估已具备；8 个 4/5 机留出场景已全部取证可行，组合兜底达到 8/8；BC 与规则同成功率但慢 0.50 min，PPO 退化；6 机 5200 已取证可行，6 机 5201 与 8 机全编队未取证。未取证不等于不可行，下一步用布局/作业调整和更强搜索继续取证。

