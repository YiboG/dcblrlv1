# dcblrlv1新对话交接（2026-10-29）

工作目录：`D:\project\dcblrlv1`。Python一律用`py`，先激活环境：

```bash
cd /d/project/dcblrlv1
source .venv/Scripts/activate
```

V1的`deck_rl`环境、配置和检查点未改；当前主线是独立包`src/deck_rl_v2`。

# 0 先读什么

1.本文件；
2.《技术报告》（总览、结果、边界）；
3.《算法结构与原理报告》（为什么这样分解）；
4.《系统输入输出接口说明》与《任务输入接口说明》（字段与命令）；
5.《强化学习接入方案》（特情族的定位与结果）；
6.《运行审核报告》（独立复核数据）；
7.《待办事项》（下一步）。

V1的历史文档（`algorithm_*.md`、`layout_graph.md`、`curvature_planning.md`等）描述的是另一条代码线，只作背景参考，其中的结果不与V2混用。

# 1 当前状态

V2已按需求收紧为前向滑行+起步/末端直行段+牵引车包络+回收门控+放飞屏障+全部放飞，并在2026-10-29增加四道独立排队、起飞走廊碰撞检查、并发上限强制执行、放飞死线/优先级、最小扰动插入与三族特情策略。

| 场景 | 分配 | 重放 | 并发峰值 | 路径最小 | 飞放 |
| --- | --- | --- | --- | --- | --- |
| 4机 | 32.52 | **31.26** | 3 | 1.275 | 4/4 |
| 10机 | 51.18 | **48.50** | 3 | 1.275 | 10/10 |
| 15机 | 62.50 | **68.54** | 3 | 1.136 | 15/15 |

三档都只有`feasible`，没有下界，不能写成最优。起飞道实际使用：4机3架三号加1架四号；10机5架三号、4架四号、1架二号；15机11架三号加4架四号。一号、二号弹射器的走廊与R1/R2/BW停放排重叠，排内有飞机时不可用。

全量测试380项通过（V2专项117项）。

# 2 本轮改了什么

1. **四道独立排队**：行程矩阵保留每个飞机×起飞位×起飞道的时长，每架飞机按完成时刻选最早
   的弹射器，四部各有独立占用时钟与等待位。15机74.12 → 68.54。
2. **起飞走廊**：滑跑100m加爬升100m的走廊按移动障碍逐时刻检查。之前它只用于画图。
3. **并发上限**：`Conflict.ok`原来忽略同时移动超限，上限3从未真正强制；修正后三档峰值都是3。
4. **路径与排程一致**：不再在收敛后重新规划路径，避免检查过的间隙变成0米重叠。
5. **死线与优先级**：`launch_deadline_min`（软约束）与`priority`；排程用惰性EDF
   （先标称序，未达成才换序）；结果JSON增加`deadlines`块。
6. **最小扰动插入**：`py -m deck_rl_v2 insert`，冻结边界+回收位枚举+扰动字典序。
7. **特情族**：`insert`（选回收位）、`deadline`、`corridor`（放飞顺序），每族一个检查点。

# 3 代码地图

| 文件 | 职责 |
| --- | --- |
| `scenario.py` | 场景schema、`extends`、任务覆盖、静态校验 |
| `geometry.py` | 轮廓、牵引车包络、甲板/舰岛、布局校验 |
| `path_network.py` | 键点网络、A*、Dubins/RS、起飞轨迹 |
| `allocator.py` | 单阶段CP-SAT、行程矩阵、保障排程 |
| `two_phase.py` | 两阶段CP-SAT、列表调度、门控、并发分支、路径复原 |
| `concurrency.py` | 状态区间、并发检查器、并发排程、窗口校验 |
| `mission.py` | 单阶段计划、不动点循环、`MissionPlan` |
| `clearance.py` | 最终停放与路径间距审计 |
| `pipeline.py` | 求解/审计/导出、结果JSON、帧CSV |
| `program.py` | `DeckProgram`、请求解析、结果汇总 |
| `deadlines.py` | 死线与优先级评估 |
| `insertion.py` | 最小扰动插入 |
| `figure.py` / `viewer.py` / `gui.py` | 布局图、回放页、桌面界面 |
| `labels.py` | 中文口径唯一来源 |
| `rl/contingency.py` | 特情族实例、动作空间、奖励、判官 |
| `rl/contingency_policy.py` | 动作打分策略与检查点读写 |
| `rl/train_contingency.py` | BC + masked PPO训练与评估 |
| `rl/{env,policy,train,dispatch,integration}.py` | 早期标称RL（保留，未启用） |

工具：`tools/audit_v2_collisions.py`（独立碰撞复核）、`tools/audit_v2_visuals.py`（逐帧图片审计）、`tools/render_v2_artifacts.py`（从JSON重建图与回放）、`tools/build_v2_15ac_walkthrough.py`（事件清单）、`tools/diag_v2_launch_tail.py`（起飞阶段诊断）、`tools/svg_to_png.py`、`tools/export_scenario_json.py`。

# 4 常用命令

```bash
# 三档完整程序
py -m deck_rl_v2 program --scenario configs/deck_v2_15ac.yaml \
  --output-dir output/v2 --time-limit 60 --seed 7

# 任务请求（含死线与优先级示例）
py -m deck_rl_v2 program --request examples/deadline_request_4ac.json

# 静态校验
py -m deck_rl_v2 validate --scenario configs/deck_v2_15ac.yaml

# 特情插入
py -m deck_rl_v2 insert --scenario configs/deck_v2_4ac.yaml \
  --flights examples/insert_flight_4ac.json --freeze 18 \
  --output output/v2/insertion_4ac.json

# 特情策略训练与精确评估
py -m deck_rl_v2.rl.train_contingency --family insert \
  --scenario configs/deck_v2_4ac.yaml --updates 10 --episodes 3 --bc-instances 4 \
  --checkpoint output/v2/rl/contingency_insert_4ac_policy.pt
py -m deck_rl_v2.rl.train_contingency --family insert \
  --scenario configs/deck_v2_4ac.yaml \
  --evaluate output/v2/rl/contingency_insert_4ac_policy.pt --instances 6 --exact

# 密集碰撞复核（从保存的计划，不重解）
py tools/audit_v2_collisions.py --scenario configs/deck_v2_15ac.yaml \
  --allocation output/v2/deck_v2_15ac_allocation.json \
  --plan output/v2/deck_v2_15ac_plan.json \
  --summary output/v2/deck_v2_15ac_summary.json \
  --dt 0.01 --output output/v2/collision_audit_15ac.json

# 起飞阶段诊断
py tools/diag_v2_launch_tail.py --scenario configs/deck_v2_15ac.yaml

# 测试
py -m pytest tests/test_v2_*.py -q
py -m pytest -q

# 界面
py -m deck_rl_v2.gui
```

# 5 产物

`output/v2/`下：`deck_v2_{4,10,15}ac_{allocation,plan,clearance,summary,program}.json`、`_frames.csv`、`_layout.svg`/`.png`、`_viewer.html`、`deck_v2_15ac_events.csv`/`.md`、`collision_audit_{4,10,15}ac.json`、`campaign_runway_queue.log`、`collision_audit_runway_queue.log`、`pytest_contingency.txt`、`rl/contingency_{insert,deadline,corridor}_4ac_policy.pt`与对应训练记录。

历史口径：`_legacy_runway_20261029/`（单队列）、`_legacy_rs_20261028/`（RS、无屏障）。

# 6 已知边界

1.三档都不是最优，没有下界。
2.一号、二号弹射器在排内有飞机时不可用，实际并行两条。
3.调运链是15机尾部瓶颈：起飞占用压到0.05分钟仍需62.16分钟。
4. CP-SAT目标不含路径几何，4/10机回收段复原失败，15机分配落后。
5.并发是采样式安全：调度0.05分钟、审计0.01分钟。
6.特情策略训练奖励与判官口径不一致，`insert`有2/6候选被审计拒绝。
7.插入是冻结边界重解，不是状态续算。
8. `blocked`族、直升机、人员排班、外部调运、HTTP、foul-line硬几何未实现。

# 7 下一步

按《待办事项》：调运链并行度→ CP-SAT动态占用→特情奖励对齐→建模缺口确认。

守则：1米间距与全机体校验不放宽；未取证不写不可行；68.54不写最优；旧口径数字不与当前混用；策略只作候选，审计不过即回退。