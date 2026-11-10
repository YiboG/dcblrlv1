# Dubins / Reeds–Shepp 曲率约束路径设计

日期：2026-10-27

## 目标与论文依据

在李蒙召论文第 4 章的自行车模型基础上，为当前规划器增加两类解析曲线：回收/放飞只前进时使用 Dubins，调运允许前进、后退和折返点时使用 Reeds–Shepp。论文公式 (4.1)–(4.4) 给出 `theta_dot = v/L*tan(phi)` 与最大转向角约束，因此最小转弯半径为 `R_min = L / tan(phi_max)`，要求 `L > 0` 且 `0 < phi_max < 90°`。

来源：`E:\nutstore\kuaipan\硕士生\李蒙召\大论文-盲审意见修改-2505190931.docx`，提取文本 `docs/research/limengzhao_thesis.md` 第 1068–1160 行。论文同时指出解析曲线不处理地图边界和障碍，因此所有曲线仍须通过当前静态几何、全机体和时间预约校验。

## 方案比较

1. **仅直接连接，失败退回旧折线**：实现最小，但复杂场景多数仍使用旧折线，不能保证最小半径，拒绝采用。
2. **仅把解析曲线加入 Hybrid A***：能改善回收/放飞，但当前调运 SIPP 仍无曲率约束，拒绝单独采用。
3. **共享曲线引擎＋Hybrid 目标连接＋SIPP 曲线边**：回收/放飞和调运都使用同一权威曲线定义，并保留 SIPP 等待和 CBS 联合避让。采用此方案。

## 模块与接口

新增 `src/deck_rl/curves.py`，不依赖环境、配置、策略或可视化：

- `CurveSegment(kind: str, length: float, curvature_sign: int)`：`kind` 为 `L/R/S`；`length` 为带方向弧长，负数表示倒退；直线曲率符号为 0。
- `CurvePath(poses: tuple[Pose, ...], segments: tuple[CurveSegment, ...], length_m: float, word: str, sample_distances_m: tuple[float, ...])`：包含按弧长采样的精确位姿、分段元数据和每个采样点的精确累计弧长。
- `minimum_turn_radius_m(wheelbase_m, max_steer_deg) -> float`。
- `dubins_path(start, goal, min_radius_m, step_m=0.25) -> CurvePath`：枚举 LSL、RSR、LSR、RSL、RLR、LRL，选择无障碍查询之前的最短解析路径。
- `reeds_shepp_path(start, goal, min_radius_m, step_m=0.25) -> CurvePath`：覆盖 CSC、CCC、CCCC、CCSC、CCSCC 基本字段及方向/左右镜像，允许负弧长和折返点。
- `validate_curvature(path, min_radius_m, allow_reverse) -> bool`：依据分段元数据验证曲率、端点、长度和方向，不用相邻采样弦长近似替代解析约束。

## 现有规划器接入

### Hybrid A*

`HybridAStarMotionPlanner` 新增可选 `curve_model` 和 `curve_step_m`。旧默认 `None` 完全保持原行为。启用后，在搜索开始及节点展开时尝试从当前精确位姿到目标位姿的 Dubins（只前进）或 Reeds–Shepp（允许倒车）连接；只有 `_path_clear` 通过才接受。返回路径精确到达目标朝向，不再依赖终止容差吸附。

### 调运 SIPP 与 CBS

`SIPPMotionPlanner` 新增同样的可选参数。启用 `reeds_shepp` 后：

- 网格只负责拓扑搜索；每个运动边和终点连接由 Reeds–Shepp 生成，不再把相邻网格直线当实际轨迹。
- 边成本使用解析曲线弧长，欧氏距离仅保留为可采纳启发式下界。
- 每个曲线边按实际弧长离散到整数时间，曲线采样点进入动态冲突检查；安全等待仍是显式 dwell。
- 禁止通过终点原地旋转规避最小半径；目标朝向由曲线连接完成。
- CBS 继续调用同一 `plan_motion`，无需另一套多机冲突算法。`heuristic_weight=1.0` 的要求保持不变。

曲率模式是独立 opt-in。没有轴距、非法转向角或非法曲线模型时明确失败，不静默退回折线。

## 飞机与牵引车参数

飞机轴距继续读取 `aircraft_types.<type>.wheelbase_m`，回收/放飞分别使用 `recovery_max_turn_deg` 和 `launch_max_turn_deg`。

新增可选 `tow.wheelbase_m`。调运存在该值时使用牵引车轴距；未配置时按论文“忽略牵引车、以前轮控制舰载机”的近似回退到本机轴距。该回退必须写入文档，不能声称拥有真实牵引车测量参数。调运转向角使用 `tow.max_turn_deg`。

新增 `configs/carrier_deck_v1_curvature.yaml`，继承 SIPP 配置并设置 `curve_model: reeds_shepp`、`curve_step_m: 0.25`、`sipp_heuristic_weight: 1.0`。Composite 中调运使用 Reeds–Shepp，回收/放飞使用 Dubins。旧 YAML、旧 planner_name 和旧场景指纹不变。

## 安全与结果边界

- 曲线长度时间参数化使用弧长，而非采样折线弦长，避免圆弧时间被系统性缩短。
- 曲线采样用于碰撞近似，分段元数据用于权威曲率验证；采样误差和连续扫掠边界仍需明确。
- 解析“最短”仅指同一对位姿、指定最小半径、无约束曲线族中的最短，不是障碍环境或多机联合问题的全局最优。
- 规划失败保持 `None`/预算状态，不用直线或原地旋转兜底。
- 本任务不新增 RL 训练，不修改奖励，不声称真实牵引车参数已经标定。

## 验收

1. Dubins 六族与 Reeds–Shepp 各基本字段在代表性位姿上端点闭合，所有段满足半径和前进/倒退符号。
2. 直线前进和直线倒退有已知最短长度；增大半径不会缩短对应解析路径。
3. Hybrid 返回精确目标位姿，曲线模式名称和分段元数据可追踪。
4. 曲率 SIPP 在移动预约前等待，轨迹无时间冲突且无原地旋转；CBS 交叉/相向场景仍返回联合无冲突结果。
5. 环境测试证明 taxi 使用飞机轴距、tow 优先使用牵引车轴距，缺失时按论文近似回退。
6. 新增配置完成最小环境 smoke；旧测试和全量回归通过，保存实际曲线 JSON 与测试日志。
