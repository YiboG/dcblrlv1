# static_deck_v1 重写验收（a+b 混合流程，2026-11-23）

算法入口：`static_deck_v1`（`src/deck_rl_v2/static_deck.py::solve_static_deck` 重写版）
输入：`13ac_自由回收_无着舰必经点_BaseData资源.json`（同前）

## 1. 结论：五档全部 PASS（含 12/13 机首次通过）

| 机数 | 结果 | C_max | 审计 | 间距 | 重载复检 | 墙钟 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | PASS | 78.37 | ✓ | ✓ | ✓ | ~85s |
| 4 | PASS | 181.64 | ✓ | ✓ | ✓ | ~120s |
| 6 | PASS | 244.46 | ✓ | ✓ | ✓ | ~150s |
| **12** | **PASS** | **392.96** | ✓ | ✓ | ✓ | **181s** |
| **13** | **PASS** | **389.20** | ✓ | ✓ | ✓ | **223s** |

证据目录：`runs/v2-rewrite-03/`（12/13）、`runs/v2-rewrite-04/`（1/4/6）。
回归：`tests/test_v2_pipeline.py + test_v2_mission.py + test_v2_gui.py` 16 项通过（18.5s）。

12 机事件链：7 架原地保障 + 5 转场 + 2 让位；13 机：7 + 6 + 3。与
`analyze_feasibility_proof.py` 构造的可行解结构一致（存档 `runs/proof-*-solution.json`）。

## 2. 新流程（用户四决策的落地）

1. **ρ1 停放**：自保障 G 排优先 → G 排 → 距回收点近；**出口剪枝**（非自保障停放必须当前世界有到空保障位的路）；DFS 回溯（叶预算 40）。
2. **ρ2 事件驱动保障链**：待转场机"候选最少先动"认领空保障位；无位可动时**让位**（占用者牵引至非保障等待位=最终位，阵位复用）；工序与折/展翼在到位后即时排程（资源日历/互斥照旧）。
3. **ρ3 无统一后移**：等待位即最终位，"前甲板尽量允许"口径由逐放飞走廊校验承载。
4. **ρ4 放飞**：串行；顺序=阵位出发等级 `departureLevel`（0 最高）→ 同级弓侧优先。

## 3. 代码改动

| 文件 | 改动 |
| --- | --- |
| `src/deck_rl_v2/static_deck.py` | 重写 solve_static_deck 中段（ρ1 DFS + 事件链 + 时间线重放 + ρ4）；`path()` 增 world 快照参数；**修复走廊局部重试漏洞**（重试路线现必须复检通过全障碍集，否则弃用——此前该漏洞产生未经全障碍验证的路线）；新增 `_departure_levels`；`audit_static_deck` F4 顺序口径改为阵位出发等级；context 记录 `final_slots` 与 `departure_order_basis` |
| `src/deck_rl_v2/batch_audit.py` | 通用放飞顺序检查 profile 化：static 场景按 `static_schedule_v1.final_slots` 的 departureLevel 排序，其余算法不变（仍按输入 postOrder） |

修复的走廊重试漏洞是本轮 12/13 间距违规的直接根因：`path()` 在全障碍规划失败时会丢弃走廊框外障碍重试并直接采纳结果，让位路线 G04→G09 的走廊框未罩住 G12 上的飞机，返回了贴机路线；现改为复检通过才采纳。

## 4. 口径变更记录（用户 2026-11-23 确认）

- 放飞顺序：由输入 `postOrder` 改为**阵位关联**的 `departureLevel`（字段实存于 baseData.cursite，JSON 无 `norder`；现值全 0，同级用弓侧优先破平局）。`audit_static_deck` 与 `batch_audit` 已按此口径校验。
- 阶段2为 a+b 混合（原地保障+阵位轮转让位复用）；一次到位优先，11 个全覆盖保障位 < 12/13 机时让位不可避免。
- 前甲板清空线：不做固定切线，逐放飞校验走廊（"不阻碍降落尽量允许"）。

## 5. 边界与限制

- 时间维度为保守串行排程（单拖车串行 + 逐机即时排程）；C_max 未优化（如 12 机 393 min vs 理论下界未知）；优化属后续工作。
- 前挤自由停放模式（>13 机）尚未生产化：原型 `analyze_packed_forward.py` 已验证停放生成与事件机制（15 机停放成功、服务推进 9/15），未闭合环节为让位目标选择需进统一回溯；实现需向 scene 注入自由虚拟位，属下一阶段工作。
- 五档结果基于当前输入哈希；旧通过记录不适用。

## 6. 复现

```powershell
$env:PYTHONPATH = 'src;<site-packages>'
$env:PYTHONIOENCODING = 'utf-8'
py .bawooha-docs\test\static-schedule-ship\run_static_deck.py `
    .bawooha-docs\test\static-schedule-ship\runs\<目录> --sizes 1 4 6 12 13 --budget 600
py -m pytest tests/test_v2_pipeline.py tests/test_v2_mission.py tests/test_v2_gui.py -q
```
