# 静态批次调度 D→C→F 实现验收

日期：2026-11-23（Asia/Shanghai）  
范围：`src/deck_rl_v2/static_deck.py`、`static_free.py`、`static_layout.py`、`static_search.py` 与 12/13 机测试驱动。  
性质：实现验收；**不是** Task A/B 调研审阅的验收（后者见 [`../批次调度-方法调研与审阅-20261123/ACCEPTANCE.md`](../批次调度-方法调研与审阅-20261123/ACCEPTANCE.md)）。

---

## 0. 结论

| 档位 | 结论 | C_max（launch_start） |
| --- | --- | --- |
| 1 机 | **PASS** | 80.142 |
| 4 机 | **PASS** | 172.194 |
| 6 机 | **PASS** | 198.052 |
| 12 机 | **PASS（首次可行基线）** | **414.332** |
| 13 机 | **未找到可行解** | — |

- **不能声称五档完成**；13 机未跑通。
- 12 机已过完整审计/保存重载；1/4/6/12 的数值对应本轮**车体模型**，旧 ACCEPTANCE 的 78.789/172.189/196.952 不再适用。
- 多起点/规则 incumbent 已落地；**LNS/Beam 尚未实现**；路网 A* 只用于 `static_layout` 可达性与 `ideal_exit_minutes`，不是主求解路径。

---

## 1. 模型假设（与 v1.1 对齐）

| 项 | 采用值 |
| --- | --- |
| 牵引车车体 | 6.0 m × 2.5 m 保守矩形 |
| 牵引时车体位置 | 矩形中心在飞机机头 |
| 空驶时车体位置 | 矩形中心在车体位姿 |
| 牵引净空 | 1.0 m（`scene.clearance_m`） |
| 空驶净空 | **0.0 m，只要求不重叠** |
| 自由点 | n>12 允许；13 机测试单点保留给最后一架 |
| 等待位 | G17、TO_INTERSECTION + 自由等待位（12 机 4 个、13 机 6 个）；13 机另加溢出 recovery/relocation 位 |
| 目标口径 | C_max = `launch_start`（末架离开放飞位）；同时记录 `launch_end` |

---

## 2. 实测结果与证据

### 2.1 1/4/6

- 命令：`run_static_deck.py runs/restore-1-4-6-05 --sizes 1 4 6 --budget 900 --seed 7`
- 结果：`1ac: 80.14237465210509`、`4ac: 172.19442581641064`、`6ac: 198.05157320546846`。
- 证据：`runs/restore-1-4-6-05/{1ac,4ac,6ac}/summary.json` + execution/audit。
- 备注：6 机比车体前 195.25 略差约 2.8 min，原因是 6 机也触发了 `corridor_clear` 的一次清障；仍 PASS。

### 2.2 12 机（首次可行）

- 命令：`run_static_deck.py runs/restore-12-corridor4 --sizes 12 --budget 900 --seed 7`
- 结果：`12ac: feasible=True cmax=414.33153429549145`
- 关键指标：T2=309.98，3 架提前调运，C_max(launch_end)=419.332。
- 证据：`runs/restore-12-corridor4/12ac/summary.json`、`evidence.json`、`execution/`。
- 关键修复：
  1. `corridor_clear`：空甲板理想走廊 + 把挡路飞机移到走廊外；
  2. `launch_route` 对目录路线做车体复检（修 P06/launch_tow 假冲突）；
  3. 空驶用合成拖拉机网络，空驶只要求不重叠；
  4. 12 机 4 个自由等待位；小机队保持旧目录排序。

### 2.3 13 机（未找到）

已尝试：
- 自由点 `(120,70)`、`(170,70)`、`(185,62)`、`(202,50)`；
- 12 机获胜布局 + P13 强制进自由点；
- 6 个自由等待位 + 溢出 recovery/relocation 位；
- 停放变体 0/3/4。

结果：**无 C_max**。P09/P10/P11/P12/P13 高度依赖 G10/G11/G13；单自由点的每个位置都会在“进场/服务/放飞”之间产生冲突。  
**这不是不可行证明**；是当前甲板布局/10 个可用服务阵位/贪心顺序下未找到。

### 2.4 测试

- 新测试：`tests/test_static_free.py`（4 个：车体尺寸/机头中心/净空/障碍物）。
- 回归：`tests/test_v2_gui.py`、`test_v2_pipeline.py`、`test_v2_mission.py`。
- 命令：`pytest tests/test_static_free.py tests/test_v2_gui.py tests/test_v2_pipeline.py tests/test_v2_mission.py -q`
- 结果：**20 passed in 32.40s**。

---

## 3. 未完成/不作声称

| 项 | 状态 |
| --- | --- |
| 13 机可行解/C_max | **未完成** |
| 13 机不可行证明 | **未做**（只声称“未找到”） |
| LNS/Beam | **未实现**；目前是多起点 + 规则 incumbent |
| 路网作为主求解路径 | **未接入**；只在 `static_layout` 可达性/`ideal_exit` 使用 |
| 全量测试套件 | 未跑全仓；只跑上述 20 个测试 |
| ACCEPTANCE 写入 1/4/6/12 | 本文件已写；Task A/B 的旧 ACCEPTANCE 保留为历史 |
| 车体/自由点/等待位的形式化验收 | 本文件；完整 CP/证明未做 |

---

## 4. 复现命令

```powershell
$env:PYTHONPATH='src;.venv/Lib/site-packages'
$env:PYTHONIOENCODING='utf-8'
$env:TEMP='D:\workshop-D\dcblrlv1\.bawooha-docs\test\static-schedule-ship\runs\_tmp'
$env:TMP=$env:TEMP

# 1/4/6
.\.runtime\python\python.exe .bawooha-docs\test\static-schedule-ship\run_static_deck.py `
    .bawooha-docs\test\static-schedule-ship\runs\restore-1-4-6-05 --sizes 1 4 6 --budget 900 --seed 7

# 12
.\.runtime\python\python.exe .bawooha-docs\test\static-schedule-ship\run_static_deck.py `
    .bawooha-docs\test\static-schedule-ship\runs\restore-12-corridor4 --sizes 12 --budget 900 --seed 7

# 测试
.\.runtime\python\python.exe -m pytest tests/test_static_free.py tests/test_v2_gui.py `
    tests/test_v2_pipeline.py tests/test_v2_mission.py -q
```

---

## 5. 验收判定

| 项 | 判定 |
| --- | --- |
| ① 自由点/车体/等待位 | **已实现**；12 机使用，13 机使用但未跑通 |
| ② 多起点/Beam、LNS + 规则 incumbent、路网加速 | **部分**：多起点/规则 incumbent 有；LNS/Beam 无；路网仅辅助 |
| ③ 12/13 机 C_max 基线 | **12 机完成（414.332）；13 机未完成** |
| ④ 测试与验收 | **已完成本轮可交付部分**：4 个新测试 + 20 passed + 本报告；13 机未验收 |
| 是否五档完成 | **否** |

**结论：D→C→F 路线在 1/4/6/12 机达到可行基线；13 机与 LNS/Beam 尚未完成。**
