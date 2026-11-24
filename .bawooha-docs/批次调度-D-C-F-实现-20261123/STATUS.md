# D→C→F 实现状态（停止测试时的快照）

日期：2026-11-23 17:20（Asia/Shanghai）  
状态：**未完成、未验收；按用户 17:15 左右“不要再测试了”的指示停止全部运行。**  
本文记录“已经写成什么样、哪些跑过、哪些没跑、12/13 卡在哪”，**不把未验证代码当成结果**。

---

## 0. 一句话

自由点、等待位扩容、牵引车车体（6.0×2.5）、多起点/规则 incumbent、按放飞顺序腾位、空驶车体审计都已经写进代码；但 **12/13 机没有跑出可行解，也没有 C_max 基线**，4/6 机在加入车体/空驶后没有重跑。当前是**未验收的中间状态**。

---

## 1. 已落地的代码改动

| 文件 | 内容 |
| --- | --- |
| [`src/deck_rl_v2/static_free.py`](src/deck_rl_v2/static_free.py) | 自由等待位生成（`__free_staging__:*`）；牵引车 6.0 m×2.5 m 矩形（牵引时贴机体中心，空驶时以车体位姿为中心）；`tractor_clear_of`；`audit_tractor_bodies`（牵引 + 空驶，排除目标/被牵引飞机，climb_out 不计甲板障碍） |
| [`src/deck_rl_v2/static_layout.py`](src/deck_rl_v2/static_layout.py) | 停放布局可达性（先用路网 A*，失败再 RRT）；`dead_aircraft`；PARK 交换候选（与自保障飞机换位） |
| [`src/deck_rl_v2/static_search.py`](src/deck_rl_v2/static_search.py) | 多起点：同一 rollout 用 9 种停放排序；保留可行解并按 `launch_start` 选优；规则 incumbent 保底 |
| [`src/deck_rl_v2/static_deck.py`](src/deck_rl_v2/static_deck.py) | ① 12 机 4 个 / 13 机 6 个自由等待位；② n>12 自由停放点只留给**最后一个到达**的飞机；③ 牵引路径加入车体 `extra_clear`；④ 空驶：合成 6.0×2.5 拖拉机网络，空驶按 0 间距（只要求不重叠），牵引仍按 1 m；⑤ 目标导向腾位 `reachable_service_sites`、`vacate(needed)`、`mass_vacate`；⑥ 腾位优先按**放飞顺序**；⑦ `corridor_clear` 按空甲板理想走廊把挡路飞机移到走廊外；⑧ `launch_route` 对目录路线做车体复检；⑨ n≥12 用理想出口排序，n<12 保持旧目录排序；⑩ 溢出早调运：等待位满时用空闲 recovery/relocation 位；⑪ `parking_variant`、`forced_parking`、`clear_seed` 搜索钩子；⑫ 失败时保留已得到的停放布局；⑬ 失败/空驶记录 `targetAircraftID`/`attachedAircraftID` |
| [`run_static_deck.py`](.bawooha-docs/test/static-schedule-ship/run_static_deck.py) | 13 机测试输入追加单自由停放点（当前测试把点放在艏侧 (202,50)–(204,52)；120,70 / 170,70 / 185,62 也都试过，均因走廊/进场冲突失败） |
| [`run_static_search.py`](.bawooha-docs/test/static-schedule-ship/run_static_search.py) | 多起点驱动（`--variants`、`--budget`），成功时导出 execution/viewer |
| [`analyze_layout_repair.py`](.bawooha-docs/test/static-schedule-ship/analyze_layout_repair.py) | 12 机布局换位探测（只读/分析） |
| [`probe_tractor_paths.py`](.bawooha-docs/test/static-schedule-ship/probe_tractor_paths.py) | 车体对若干 12 机转场路径的可行性探测 |

**未改动**：`src/deck_rl_v2/rl/`、`.bawooha-docs/test/four-stage-end-to-end-rl/`（另一个 RL agent 的工作）。`git status` 里这些文件是它的改动，不是本会话的。

---

## 2. 测试恢复后的实测结果（2026-11-23 18:00–19:15）

| 项 | 结果 | 证据 |
| --- | --- | --- |
| 1 机（旧模型，无车体） | PASS，C_max **78.789** | `runs/repro-a`、`runs/v2-01` |
| **1/4/6 机（新车体 + 空驶网络 + 出口探测 + 走廊清障）** | **全部 PASS：80.142 / 172.194 / 198.052** | `runs/restore-1-4-6-05/summary.json` |
| 1 机同 seed 两次 | 决策字段完全一致，仅墙钟不同 | `repro-a` vs `repro-b` |
| **回归测试** | **16 passed in 38.50s** | `tests/test_v2_gui.py + test_v2_pipeline.py + test_v2_mission.py` |
| **12 机（新车体/6 等待位/出口探测/走廊清障）** | **首次 PASS**：C_max(launch_start)=**414.332**，C_max(launch_end)=**419.332**，T2=309.98，3 架提前调运 | `runs/restore-12-corridor4/summary.json`、`12ac/evidence.json` |
| 13 机（单自由点 + 6 自由等待位 + 溢出位） | **未找到可行解**；服务阵位/转场/放飞路径仍失败；**无 C_max** | `restore-13-01`、`restore-13-03`、`restore-13-04`、`restore-13-v4`、`restore-13-layout12`、`restore-13-bow` |
| 4/6 机 | 已包含在 1/4/6 回归 | 同上 |

> 12 机的起飞走廊由 `corridor_clear`（按空甲板理想走廊把挡路飞机移到走廊外）打通；`launch_route` 现在会拒绝未经车体检查的目录路线，避免了 P06/launch_tow 的车体假冲突。**12 机结果已通过完整审计、保存重载与 16 个回归测试。**
>
> 13 机仍卡在**服务阵位/等待位流水线**：P09/P10/P11/P12/P13 高度依赖 G10/G11/G13，路径被停机占用挡住；6 个自由等待位仍不足以让 13 机全部排开。**这不是不可行证明**。

---

## 3. 12/13 攻坚记录（恢复测试后）

1. **12 机：已解决。**  
   服务阵位在艉部/中部，首发机要跨整个甲板到 G18；`corridor_clear` 先算空甲板理想走廊，再把挡路飞机移到走廊外的恢复阵位，P09 的走廊被打通。`launch_route` 现在会拒绝未经车体检查的目录路线，P06/launch_tow 的假冲突也消失。12 机 **PASS，C_max(launch_start)=414.332，C_max(launch_end)=419.332**。

2. **13 机：仍未解决。**  
   末架 P13 能停进单自由点，服务阵位/等待位扩容到 6 个，并加了溢出 recovery/relocation 位；但 P09/P10/P11/P12/P13 高度依赖 G10/G11/G13，转场路径被停机占用挡住。  
   单自由点试过 **(120,70)、(170,70)、(185,62)、(202,50)**；还在 12 机获胜布局上强制 P13 进自由点（`restore-13-layout12`）。结果：  
   - (120,70) 会挡服务走廊；  
   - (170,70) 会挡 P12→B07 / 服务路径；  
   - (185,62) 挡 P12 进场；  
   - (202,50) 与 P12 B07 冲突（贪心布局下 P13 落到 B05）；  
   13 机卡在**服务阵位流水线 + 等待位顺序**，不是停放点。

3. **牵引车车体显著收紧了可达性。**  
   `probe_tractor_paths.py` 显示：P11 A04→G10 即使不带车体也不可达；P12 B06→G10 不带车体可达、带车体不可达。车体模型是 v1.1 要求的，但它让 12/13 的可行域变窄；12 机通过走廊清障绕过了这个问题。

4. **布局级静态检查不够。**  
   `static_layout.layout_reachability` 在满编静态布局上对 12 机基础布局报告“无人 dead”，但完整 rollout 仍在 ρ2/ρ3 失败——说明失败来自**动态占用/时序**，不是静态布局。`static_layout` 只能做第一层过滤，不能替代 rollout。

5. **12 机等待位扩容已生效；13 机仍不够。**  
   12/13 现在有 6 个等待位（G17、TO_INTERSECTION、4 个自由等待位），13 机额外有 6 个自由等待位；`vacate` 按放飞顺序优先、首发机转场也已加入。12 机打通；13 机在服务阵位分配/等待位顺序上仍会死锁。

6. **`corridor_clear` 解决了 12 机的滑块，但 13 机是另一种死锁。**  
   12 机是“放飞走廊被挡”，`corridor_clear` 把挡路飞机移出走廊即可；13 机是“服务阵位不够 + 等待位顺序”，需要服务阵位预留/顺序搜索（或 CP），不是再挪一次走廊。

---

## 4. 已验证/未验证

**已验证**：
- 1/4/6 机：**80.142 / 172.194 / 198.052**，全部 PASS（`restore-1-4-6-05`）。
- 12 机：**PASS，C_max(launch_start)=414.332，C_max(launch_end)=419.332**（`restore-12-corridor4`），完整审计/保存重载通过。
- 16 个既有回归测试通过（38.50 s）。
- 1 机同 seed 可复现。

**未验证/不能声称**：
- 没有 13 机的可行解、C_max、T1/T2、审计 PASS 证据。
- 没有证明 13 机不可行；只能写“在给定模型/预算下未找到”。
- 没有把车体、自由点、等待位写进 ACCEPTANCE；旧验收报告仍对应旧模型，新 1/4/6/12 数值只在 `restore-*` 目录。
- `static_search` 的早停策略是“找到第一个可行就停”，不是质量最优；`static_layout` 只生成 PARK 换位，还没有做 LNS 接受/拒绝闭环。
- 路网加速只在 `static_layout` 的可达性过滤和 `ideal_exit_minutes` 里用了 `PathNetwork.plan_between`，`static_deck` 的正式求解仍以 RRT 为主；F 层没有完整接入。

---

## 5. 恢复测试后的下一步

1. **1/4/6**：已完成，最终值 80.142 / 172.194 / 198.052（`restore-1-4-6-05`）；旧 ACCEPTANCE 的 1/4/6 数值作废。
2. **12 机**：已通过（`restore-12-corridor4`，414.332），保留 `corridor_clear` 与 `launch_route` 车体检查。
3. **13 机**：末架 (120,70) 可停，但服务阵位/等待位流水线仍死锁；下一步做**服务阵位预留 + 等待位顺序搜索**（或 CP），不是继续加走廊清障。
4. **LNS/Beam**：12 机已有 incumbent，可以在 12 机上做 PARK/SERVICE 邻域和规则 incumbent 保底；13 机先找可行解。
5. **测试与验收**：更新 `ACCEPTANCE.md`，写入 1/4/6/12 的新数值（车体模型）与 13 未找到；给 `static_free`/`static_layout`/`static_search`/车体审计补单元测试。

---

## 6. 需要用户决定

1. 13 机继续走“服务阵位预留/等待位顺序搜索（或 CP）”吗？这是目前 13 机唯一能解释死锁的方向。
2. 还是先把 1/4/6 + 12 的新结果写进 ACCEPTANCE，13 记为“当前模型/贪心下未找到”？
3. 这些改动（1/4/6/12 已通过）保留还是回退？如果保留，我下一步先补 ACCEPTANCE 的 1/4/6/12 新数值，不动 13 结论。

---

## 7. 建议的下一次代码改动（未实施，等授权）

> 这一节只是分析结论，不是已完成的代码。

1. **13 机服务阵位预留**：P09/P10/P11/P12/P13 都依赖 G10/G11/G13；应在 ρ2 开始前为末架/最受限飞机预留一个明确服务阵位，而不是让先到者占满。
2. **等待位顺序显式化**：`staging` 槽位应按放飞顺序分配；当前 `vacate` 已按 launch-rank 优先，但 13 机仍会在“谁先占等待位”上死锁，需要把等待位顺序纳入搜索/约束。
3. **13 机末架兜底**：如果保留的 (120,70) 仍被前机堵，允许最后 1–2 架把自由等待位当作临时停放（或在 bow 侧再加一个自由点）；这需要把“停车角色”和“等待角色”分开建模。
4. **车体敏感性**：当前 6.0×2.5 矩形“中心在机头”是保守假设；建议做成参数（中心/前缘、长度/宽度），做一次对照，再决定验收口径。
5. **验收**：1/4/6/12 已通过，先写 ACCEPTANCE；13 未找到前不写“13 已交付”。

