# Dubins / Reeds–Shepp 曲率约束路径规划


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 已实现的规划链

当前工程已经包含两类解析曲线，并接入实际规划器，而不是独立的演示函数：

- **回收与放飞**：Composite 的前向规划器为 Hybrid A*＋Dubins。搜索节点尝试到精确目标位姿的 Dubins 连接，只有通过静态几何检查的连接才返回。
- **调运**：SIPP 的拓扑边和目标连接使用 Reeds–Shepp，保留整数时间安全区间、显式等待、动态预约和全机体环境校验。起终点直连只作为 incumbent，会与可能更早到达的绕行方案竞争，不因直连可通行就提前停止搜索。
- **多机避让**：CBS 通过 `MotionRequest.wheelbase_m` 把各机参数传入同一 Reeds–Shepp SIPP，继续执行冲突分支和联合重规划。

曲线实现位于 `src/deck_rl/curves.py`。Dubins 枚举 LSL、RSR、LSR、RSL、RLR、LRL；Reeds–Shepp 覆盖 CSC、CCC、CCCC、CCSC、CSCC、CCSCC 基本字段及时间反转和左右反射，支持负弧长与折返点。

## 论文模型与最小转弯半径

依据李蒙召论文第 4 章公式 (4.1)–(4.4)，自行车模型的前轮转角为 `phi`、轴距为 `L`，因此：

```text
R_min = L / tan(phi_max)
```

代码要求 `L > 0` 且 `0 < phi_max < 90°`。曲率模式下缺少轴距或参数非法会返回失败，不会退回折线或终点原地旋转。

- 回收：`aircraft_types.<type>.wheelbase_m`＋`operations.recovery_max_turn_deg`。
- 放飞：本机轴距＋`operations.launch_max_turn_deg`。
- 调运：优先 `tow.wheelbase_m`＋`tow.max_turn_deg`；未配置牵引车轴距时，按论文“忽略牵引车、以前轮控制舰载机”的近似使用本机轴距。

牵引车实际轴距尚未由用户提供或标定，因此不能把回退值称为真实牵引车测量参数。

## 启用配置

```yaml
extends: carrier_deck_v1_sipp.yaml
environment:
  motion_planner:
    planner_mode: sipp_grid
    curve_model: reeds_shepp
    curve_step_m: 0.25
    sipp_heuristic_weight: 1.0
```

完整配置为 `configs/carrier_deck_v1_curvature.yaml`。Composite 自动让调运使用 Reeds–Shepp、前向滑行使用 Dubins。旧配置不启用 `curve_model`，保持原路径和场景行为。

如有真实牵引车参数，可增加：

```yaml
tow:
  wheelbase_m: 4.25
```

## 时间、碰撞与最优性边界

- `CurvePath.sample_distances_m` 保存每个位姿采样点的精确累计绝对弧长；Hybrid 和 SIPP 使用该距离计算时间，不用采样弦长替代圆弧长度。
- Reeds–Shepp 段长带符号，负值表示倒退；累计时间使用绝对弧长。
- SIPP 等待仍是同一位置、同一朝向、不同时间的显式 dwell，不通过降低整段速度伪装等待。
- 曲线采样进入现有静态和时间冲突检查，环境仍执行全机体扫掠校验。采样近似不等于连续时间、连续扫掠的数学证明。
- 解析曲线的“最短”只限同一对位姿、指定半径、无障碍曲线族，不表示障碍环境或联合调度的全局最优。

## 已验证事实

- 六种 Dubins 类型均有端点与曲率测试；Reeds–Shepp 覆盖前进、直线倒退和多组折返位姿。
- Hybrid 的 Dubins 和 Reeds–Shepp 目标连接通过专项测试。
- SIPP＋CBS 的 Reeds–Shepp 交叉错峰返回联合无冲突轨迹。
- 使用 `tow.wheelbase_m=4.25` 和 `tow.max_turn_deg=60` 的真实甲板调运调用返回 `sipp_grid_reeds_shepp`，最小半径约 2.4537 m；采样曲率检查未发现超过 1% 容差的违规点。
- 生成场景 `recovery_count=3, launch_count=1` 完成，makespan 为 26.1419 min，31 次规划调用零失败。该场景没有 relocation 记录，因此只作为 Dubins 回收/放飞端到端证据，不作为调运证据。

实际曲线与时间轨迹：`output/baseline/curvature_demo.json`。完整场景：`output/baseline/curvature_generated_smoke.json`。全量回归日志：`output/baseline/pytest_after_curvature.txt`。

最终验证：曲线与规划器专项 **77 passed**，全量 **183 passed**，`compileall` 通过。独立只读复审提出的倒车剪枝、折返点误拒、配置静默回退及直连/目标 incumbent 提前返回问题均已加入反例并修复，最终复审无剩余 Critical/Important 正确性问题。

## 常用验证命令

```bash
source .venv/Scripts/activate
py -m pytest tests/test_curves.py tests/test_hybrid_motion.py -q
py -m pytest tests/test_sipp.py tests/test_cbs.py -q
py -m pytest tests/test_curvature_integration.py -q
py -m pytest -q
```
