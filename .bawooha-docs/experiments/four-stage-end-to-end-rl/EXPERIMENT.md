# 四阶段全过程联合调度强化学习 P3 验收报告

日期：2026-11-23

范围：P3“异构图观测与行为克隆”。保留 P0 事件状态机、奖励、终止／截断、阶段门和 fork，保留 P1 作业／资源／状态／牵引业务语义与独立业务审计，保留 P2 轨迹执行前复核、动态预约与独立物理审计。未实施 PPO、GAE、Beam、Best-of-N 或大规模训练。

结论：P3 专项 34 项、P0/P1/P2 回归 90 项全部通过；四阶段全目录 124 项通过；环境／PPO 协议组合 153 项通过；route／geometry／concurrency 207 项通过；V2 RL／特情轻量兼容 4 项通过。最小 BC 训练 loss 从 `0.20686525106430054` 降到 `0.000014983827804826433`；加载 checkpoint 后，未参与训练的垂直布局完整回合成功，总用时 4.55min，业务与物理独立审计均 PASS。冻结的 `ppo_rrt_policy.json` 未修改。

## 实现结果

- 四阶段环境公开契约升为 schema v4。P3 新增的机型、作业类型、阵位位姿／类型／驶离可达性会进入序列化和指纹，因此没有沿用会产生同版本字节漂移的 v3。
- 图 schema 为 `four-stage graph v1`，动作 schema 为 `four-stage action v1`；两者独立于环境 schema 和 V1 历史图 schema。
- 图构建器只接收不可变的 `FourStageScenario + EnvironmentFrame`，不接收环境对象，不读取私有事件堆或未来隐藏真值。
- 9 类节点、45 类有向关系、58 维动作特征均为固定 schema；实体数量和候选数量可变，网络参数不随规模重建。
- 实体身份只保留在审计映射；数值张量不使用字符串哈希。实体一致改名测试证明，除映射和节点排列外数值语义与关系语义不变。
- 每条已提交预约和每条候选预约各自形成一个区间节点，完整保存实体、保护区、起止时刻、冲突区和运动方式；预约子图无损，`reservation_encoding=LOSSLESS_INTERVAL_NODES_V1`。
- 未来事件表只编码数量和下一事件时差，没有把事件身份和完整时间表展开为节点。因此 schema v1 明确输出 `is_markov=false` 和 `markov_boundary=LOSSLESS_RESERVATIONS_PENDING_EVENTS_SUMMARIZED`，不无保留声称整个张量图完全马尔可夫。
- actor-critic 复用 V1 的关系注意力层实现，但使用独立 P3 schema 和 checkpoint；各节点类型独立投影，actor 组合动作、飞机、任务、目标、资源、车辆、放飞位、预约、冲突区和全局嵌入，critic 对全部 9 类节点池化并对空类型使用学习嵌入。
- 空候选、全 false mask、NaN／Inf 输入、非有限输出和非有限梯度均明确拒绝；单候选 softmax 概率严格为 1，多候选概率和为 1。
- checkpoint 保存 checkpoint／图／动作版本、节点和动作维度、归一化、网络配置、训练配置、数据集和场景身份、训练指标、创建时间、代码身份和参数；加载时 schema、维度或归一化不一致均失败。
- 学习策略每一步保存当前候选目录、候选目录指纹、动作索引、动作身份和观测指纹；环境仍执行原 P2 stale candidate 和轨迹复核，没有学习旁路。

## 图 schema

### 节点类型与特征

所有节点行补齐到最大宽度 43；各类型只读取自己的有效维度。

| 节点类型 | 维度 | 特征列 |
| --- | ---: | --- |
| `global` | 24 | 四阶段／完成 one-hot、当前时间、机队规模、两种到达模式、两种三四阶段关系、回收／放飞索引、三道阶段门、准备／放飞／必做作业完成率、活动数、未来事件数、下一事件时差、候选数、目录截断标记 |
| `aircraft` | 43 | 位姿与可用标记、机体长宽面积、机型词表、位置类型、业务阶段、翼态、发动机态、活动类型、回收／放飞相对顺序、作业完成率、剩余活动时间、当前阵位标记 |
| `task` | 39 | 时长、作业类型词表、阶段、动作类型、运行状态、输入三态、必做／ready、前驱完成率、互斥占用、资源／合格阵位数量、五种状态转换、翼态／发动机／暖机要求 |
| `site` | 22 | 位姿、正式／自由点、四类角色、机型适配率、当前／未来占用、占用时长、下一释放、固定资源数、驶离 `N/A/SUCCESS/UNKNOWN/PROVEN_INFEASIBLE`、阻塞预约率 |
| `resource` | 15 | 共享／固定、资源类型词表、容量、占用率、忙闲、固定阵位、位姿、下一释放、兼容任务率 |
| `vehicle` | 21 | 两类牵引车、位姿、忙闲、空驶／挂接／牵引／脱离子阶段、下一释放、服务飞机、兼容率、速度上下限、加速度、转弯半径、倒车许可 |
| `conflict_zone` | 7 | 占用、已提交／候选／活动／未来预约数、下一释放、保护区类型数 |
| `reservation` | 23 | 相对起止、时长、下一释放、活动／未来、已提交／候选、运动／20m 后区／折展翼包络／冲突区保护、实体／轨迹／区域数量、运动方式 |
| `launch_site` | 11 | 位姿、占用、允许机型率、下一架资格与暖机、下一可用时刻、阻塞预约率 |

连续特征的持久化归一化口径：坐标按当前场景实际甲板 bounds，路径长度按当前甲板对角线，时间按声明尺度，速度／加速度／转弯半径按训练 manifest 的固定尺度，顺序按机队规模，资源按容量；机型、作业、资源和动力学 profile 使用持久化词表与 unknown 标记，不按当前 batch 重新定义。

### 关系类型

- 每种非全局节点都有 `global:has_<type>:<type>` 和 `<type>:to_global:global`，共 16 类。
- 业务关系：`aircraft:owns:task`、`task:owned_by:aircraft`、`task:precedes:task`、`task:succeeds:task`、`task:excludes:task`。
- 任务／资源／阵位：`task:requires:resource`、`resource:required_by:task`、`task:compatible_with:site`、`site:supports:task`。
- 占用／兼容：`aircraft:occupies:site`、`site:occupied_by:aircraft`、`aircraft:compatible_with:vehicle`、`vehicle:compatible_with:aircraft`。
- 布局：`site:connects_to:site`、`site:conflicts_with:site`。
- 预约：`reservation:reserves:conflict_zone`、`conflict_zone:reserved_by:reservation`、`aircraft:participates_in:reservation`、`reservation:belongs_to_aircraft:aircraft`、`vehicle:participates_in:reservation`、`reservation:belongs_to_vehicle:vehicle`。
- 实例位置：`resource:located_at:site`、`site:hosts_resource:resource`、`vehicle:located_at:site`、`site:hosts_vehicle:vehicle`。
- 放飞：`aircraft:allowed_at:launch_site`、`launch_site:allows:aircraft`、`site:connects_to:launch_site`、`launch_site:reachable_from:site`。

验收测试跨公开帧收集关系并断言集合精确等于全部 45 类，而不是只抽查常见边。

## 动作 schema

每个当前候选动作对应一行，顺序、action ID 和 action fingerprint 与环境目录逐项一致。关联索引覆盖飞机、任务、目标阵位／自由点、车辆、放飞位，以及可变长资源、预约和冲突区集合。

58 维动作特征为：

1. 动作类型 6 维：`RECOVER / MOVE / START_TASK / CHANGE_STATE / LAUNCH / ADVANCE`。
2. 运动方式 4 维：`NONE / TAXI_FORWARD / TOW_TYPE_1 / TOW_TYPE_2`。
3. 规划结果 6 维：`NONE / SUCCESS / NO_PATH / PROVEN_INFEASIBLE / TIMEOUT / ERROR`。
4. 自由点驶离 4 维：`NOT_APPLICABLE / SUCCESS / UNKNOWN / PROVEN_INFEASIBLE`。
5. 证据等级 4 维：`P1_PREVALIDATED / P2_CONTINUOUS / P2_MIXED_SAMPLED / OTHER`。
6. 生成来源 4 维：`ADVANCE / P1_ROUTE / P2_FORMAL / P2_FREE`。
7. 连续及状态特征 30 维：预计时长、路径长度、最小净空、起点 `x/y/sin/cos/available`、终点 `x/y/sin/cos/available`、资源数、资源负载、冲突区数、目标下一释放、回收／放飞顺序距离、state revision、ADVANCE 标记、下一事件间隔、动力学 profile 词表索引／known、最大速度、最大加速度、最小转弯半径、要求展翼、要求发动机运行、要求暖机。

P1 自主滑行从 `scenario.taxi_kinematics` 编码动力学数值；P1 牵引从所绑定车辆实例的 kinematics 编码，不再只保存 profile 身份而把数值写成 0。P2 使用动作携带的权威 profile。

## 专家数据与过滤

本次数据源为同一环境候选目录上的 `SemanticRuleExpert` 确定性规则专家。收集器也接受具有精确 action ID + fingerprint 的其他专家；历史保存计划只有持久化逐状态完整目录、图、索引和双审计证据时才可读取，旧计划不能相似匹配或补造标签。

普通监督样本仅在整回合满足以下全部条件时进入数据集：四阶段成功、按序全部放飞、业务审计 PASS、物理审计 PASS、每一步专家动作在当时完整候选目录中恰好出现一次、执行动作 ID 和 fingerprint 与标签逐项一致、没有过期动作或补造动作。

失败、死锁、外部截断、规划未完成、审计失败和 candidate coverage failure 只进入诊断，不进入监督损失。专家样本反序列化还会重新检查：

- 状态 payload 指纹、场景身份和 revision；
- 候选索引连续性；
- 每个完整 action payload 的 action ID 和 fingerprint；
- 专家动作类型、时长和精确索引；
- 图中的 action IDs／fingerprints 与目录逐行一致；
- 最终成功和业务／物理审计摘要。

## 数据 split 与场景身份

manifest 同时按 `scenario_identity`、完整场景 fingerprint 和 `layout_family` 阻止跨 split 泄漏；训练 seed 与场景 seed 分离。

| split | 布局族／用途 | 场景设置 |
| --- | --- | --- |
| train | `p3-turning-horizontal-layout` | 水平转向、固定到达、整批屏障；10 个审计样本，至少一个状态有 2 个候选 |
| validation | `p3-vertical-heldout-layout` | 垂直布局、最小间隔、逐机交叠；10 个审计样本，用于分类报告和完整 rollout |
| validation manifest-only | `p3-threshold-12-layout` | 12 架阈值、固定到达、逐机交叠；不参与训练或选型 |
| test manifest-only | `p3-threshold-13-layout` | 13 架阈值、最小间隔、整批屏障；不参与训练或选型 |

测试集样本用于选择网络、epoch 或 checkpoint 的数量为 0。12／13 架条目只用于 manifest 阈值与 split 覆盖，不把它们伪称为本次小训练的完整学习回合。

## 最小训练与完整回放

命令：

```powershell
.\.runtime\python\python.exe `
  .\.bawooha-docs\experiments\four-stage-end-to-end-rl\artifacts\run_p3_minimal_training.py
```

配置：CPU；training seed 5；hidden 16；1 个关系注意力层；2 heads；dropout 0；20 epochs；batch 4；Adam learning rate 0.003；无 PPO 更新。

结果：

| 指标 | 实测 |
| --- | ---: |
| train samples | 10 |
| validation samples | 10 |
| successful expert episodes | 2 |
| candidate coverage failure | 0 / 20（0%） |
| initial train loss | 0.20686525106430054 |
| final train loss | 0.000014983827804826433 |
| final train top-1 | 1.0 |
| final validation loss / top-1 | 0.0 / 1.0 |
| loaded-checkpoint held-out success | 1 / 1（100%） |
| held-out makespan | 4.55min |
| business audit / physical audit | PASS / PASS |

validation 的每个状态只有一个合法候选，因此其分类 loss=0、top-1=1 只是目录一致性证据，不是泛化优越性。真正的多候选学习链证据来自训练布局的两候选状态和显著 loss 下降。分类准确率与 4.55min 总用时分开报告，不据此声称 makespan 优化、统计优越或全局最优。

checkpoint round-trip 的 logits、value 和 argmax 逐位一致；留出报告落盘全部 10 步的动作索引、完整候选 action IDs、候选目录指纹和观测指纹，可离线核对所选 index。

产物：

- `runs/p3-minimal/expert_dataset.json`，SHA256 `29011F422A07C702591F8BDBC9B6D2F5F85BB03A97910929654436D857CF7B0C`。
- `runs/p3-minimal/four_stage_bc.pt`，SHA256 `E2A7F5A89169497A467A515A4D786D786C45379F0C43F22441E615127628DC9E`。
- `runs/p3-minimal/training_report.json`，SHA256 `97FADDAC1C02207097A31F59BDF2A7C066DE39B76A723DF90EBE6E04C26ED4EE`。
- `runs/p3-minimal/heldout_rollout_report.json`，SHA256 `1ECE5E43A7892543EAD34DEC6D6436BBCC74ED91353228AE87BCAEAA6AF12C2C`。
- dataset identity：`5c03ef2ddb5ec85e7c832d10d8d28da778695de7789e5d1e9b743fcf3e615dde`。

## 测试命令与结果

正式 pytest 运行都按仓库脚本口径把 `.venv\Lib\site-packages` 与 `src` 加入当前进程 `PYTHONPATH`。

### P3 专项

```powershell
& { $env:PYTHONPATH = ((Resolve-Path '.\.venv\Lib\site-packages').Path + ';' + (Resolve-Path '.\src').Path); `
  & '.\.runtime\python\python.exe' -m pytest `
    '.\.bawooha-docs\experiments\four-stage-end-to-end-rl\artifacts' -k 'p3' -q }
```

结果：`34 passed, 90 deselected in 25.36s`；失败 0，跳过 0。

### P0/P1/P2 回归

```powershell
& { $env:PYTHONPATH = ((Resolve-Path '.\.venv\Lib\site-packages').Path + ';' + (Resolve-Path '.\src').Path); `
  & '.\.runtime\python\python.exe' -m pytest `
    '.\.bawooha-docs\experiments\four-stage-end-to-end-rl\artifacts' -k 'not p3' -q }
```

结果：`90 passed, 34 deselected in 11.62s`；其中 P0/P1 原 46 项、P2 44 项，失败 0，跳过 0。

### 四阶段全目录

```powershell
& '.\.bawooha-docs\experiments\four-stage-end-to-end-rl\artifacts\run_acceptance.ps1'
```

结果：`124 passed in 29.51s`；失败 0，跳过 0。

### 环境／PPO 协议组合

```powershell
& '.\.bawooha-docs\experiments\four-stage-end-to-end-rl\artifacts\run_acceptance.ps1' -WithRegression
```

结果：`153 passed in 128.33s`；失败 0，跳过 0。

### route／geometry／concurrency

```powershell
.\.runtime\python\python.exe -m pytest `
  .\tests\test_route_motion.py .\tests\test_route_trajectory.py `
  .\tests\test_route_scene.py .\tests\test_route_planner.py `
  .\tests\test_route_integration.py .\tests\test_route_contracts.py `
  .\tests\test_route_api.py .\tests\test_route_numerics.py `
  .\tests\test_v2_geometry.py .\tests\test_v2_concurrency.py -q
```

结果：`207 passed in 39.08s`；失败 0，跳过 0。

### V2 RL／特情轻量兼容

```powershell
.\.runtime\python\python.exe -m pytest `
  '.\tests\test_v2_rl.py::test_slot_policy_checkpoint_round_trip' `
  '.\tests\test_v2_rl.py::test_program_options_carry_rl_candidate_settings' `
  '.\tests\test_v2_contingency.py::test_mission_input_parses_deadline_and_priority' `
  '.\tests\test_v2_contingency.py::test_request_carries_contingencies' -q
```

结果：`4 passed in 0.35s`；失败 0，跳过 0。

### 语法编译

对 P0–P3 的 10 个 RL 源文件及 `run_p3_minimal_training.py` 执行 `py_compile`，通过且无输出。

一次未使用仓库验收脚本环境注入的直接 Python 调用在测试收集前因 `No module named pytest` 退出；修正 `PYTHONPATH` 后所有正式运行通过。它是启动环境失败，不是测试用例失败。

未执行：整仓所有 pytest；重型 CP-SAT／批次／静态调度完整求解；Ruff；PPO、GAE、Beam、Best-of-N、大规模课程训练和正式统计对比。

## P3 验收覆盖

- 9 类节点、全部 45 类关系、完整预约区间节点、固定维度、确定性顺序、只读数组、序列化 round-trip 和构建无副作用。
- 实体改名不改变数值语义；不同飞机／任务数量不改变网络宽度。
- 动作行与候选 ID／fingerprint 一一对应，ADVANCE、自由点三态、具体资源、车辆、预约、冲突区和 P1/P2 动力学编码。
- 单／多候选 softmax、空候选／全 false mask、finite actor／critic、梯度和可变候选数。
- checkpoint 完整元数据、round-trip、schema／维度／归一化不匹配拒绝。
- 失败／截断／coverage failure／审计失败不进入成功数据；旧计划缺完整目录时拒绝。
- 状态与候选 payload 防篡改、数据集 JSON 内容绑定、场景身份／fingerprint／布局族 split 隔离、12／13 和两种到达／阶段关系 manifest 覆盖。
- BC loss 下降、最小训练集过拟合、固定 seed 参数指纹一致。
- 加载 checkpoint 后留出完整回合、精确索引 trace、业务／物理审计 PASS。
- P0/P1/P2 90 项全部继续通过。

## 物理与学习声明边界

- P3 没有改变 P2 物理认证器。联合牵引车辆随动仍为 `SAMPLED_ONLY`，不声称严格连续铰接动力学。
- 有界规划失败不等于连续空间不可行证明；不声称连续空间完备性。
- 图的预约子图无损，但未来事件表为摘要，整个图明确不声称完全马尔可夫。
- BC 只证明图、候选索引、监督损失、checkpoint 和完整回放链贯通；不声称 PPO 效果、统计优越、makespan 最优或全局最优。
- `samples_from_saved_plan` 只接受已经保存完整逐状态证据和双审计 PASS 的 P3 计划；它不会从旧计划重新求解或重新执行独立审计，旧产物缺证据时失败关闭。

## 实际修改文件

业务源码：

- `src/deck_rl_v2/rl/four_stage_contracts.py`
- `src/deck_rl_v2/rl/four_stage_env.py`
- `src/deck_rl_v2/rl/four_stage_adapter.py`
- `src/deck_rl_v2/rl/four_stage_observation.py`（新增）
- `src/deck_rl_v2/rl/four_stage_policy.py`
- `src/deck_rl_v2/rl/train_four_stage_bc.py`（新增）
- `src/deck_rl_v2/rl/__init__.py`

验收代码与材料：

- `p3_learning_fixtures.py`
- `test_p3_graph_observation.py`
- `test_p3_action_encoding.py`
- `test_p3_actor_critic.py`
- `test_p3_expert_dataset.py`
- `test_p3_behavior_cloning.py`
- `test_p3_checkpoint.py`
- `test_p3_rollout.py`
- `run_p3_minimal_training.py`
- `runs/p3-minimal/expert_dataset.json`
- `runs/p3-minimal/four_stage_bc.pt`
- `runs/p3-minimal/training_report.json`
- `runs/p3-minimal/heldout_rollout_report.json`
- `runs/p3-minimal/run_summary.json`
- `ACCEPTANCE.md`

## 工作区并行修改

- 工作区在接手前已有大量修改和未跟踪文件，涉及 V2 算法、输入、审计、GUI、几何、路径和静态调度；`git status --short` 仍显示这些并行内容。
- 本任务没有 reset、clean、整仓 checkout、删除或覆盖其他任务内容；P3 改动限制在四阶段 RL 公共契约／观测／策略／BC 及指定验收目录。
- `src/deck_rl_v2/ppo_rrt_policy.json` SHA256 仍为 `6605A8C2259A38420276750CF3D0ADC1129AA1E3D803E52AE3EF60FE1993B68B`。

## AOCI 认知维护

- 源码、测试和报告主体稳定后调用了本任务唯一一次终态 `aoci_maintain`；机器签发 8 个完整 Code 候选，其中 7 个为 P3 条目，1 个为并行静态调度 `static_deck.py` 漂移，并要求复核 8 份测试 Observe 证据。
- 8 份 Observe 已按 digest 完整确认。首次提交参数中的 reviewer 格式无效且未开始写入；修正后机器返回两项 R 字段预算 finding，正式写入仍为 0；仅压缩命中的两个 R 字段并保持其余候选不变后，完整批次应用 `8/8`，`remaining=0`。
- Terminal Proof：`aligned=true`、`structure_valid=true`、`check_passed=true`、`guide_complete=true`、`governance_result=aligned`，无 finding、无 recovery、无第三方冲突；工具明确要求不得再次 Maintain。
- Code Volume 当前 289 个对象，SHA256 `10b12a832c675fa89855db256b0926a830a5f5f276c40dcc3a221d844b6955fe`，composite identity `c1fe0d7f99ccf52116b9eb1204e039187e35b6be03f248ed4e02bfb809f4178e`。
- 维护完成后没有其他任务再次修改受管理源码，因此没有外部 stale；本报告文件不属于该 Code Volume 的受管理候选。


## 迁移说明

本页整合原报告 `.bawooha-docs/test/four-stage-end-to-end-rl/ACCEPTANCE.md`。原始材料见[同级 artifacts](artifacts/)；原报告中的运行状态为历史结果。本次整理未重跑实验。复现前需核对历史脚本中的目录和源码版本。
