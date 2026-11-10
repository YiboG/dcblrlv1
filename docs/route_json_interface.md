# 单机路径 JSON 接口

此接口读取一份完整的当前甲板态势，为一架飞机规划移动路径。它不做回收、保障、机位分配或放飞调度，不读取项目原有甲板 YAML/机型库；`shipId` 仅作为允许出现的元数据。随附示例为独立构造的有效场景，不是对用户字段说明文件的数值复现。

## 使用

在已安装项目依赖的 Python 环境中：

```powershell
python -m deck_rl_v2 route --input examples/route/route_input.json --output output/route/route_output.json
python -m deck_rl_v2 route --input examples/route/route_reverse_input.json --output output/route/reverse_output.json
python -m deck_rl_v2 route --input examples/route/route_soft_input.json --output output/route/soft_output.json
python -m deck_rl_v2 route --input examples/route/route_blocked_input.json --output output/route/blocked_output.json
```

退出码：0 为当前可执行路径；1 为其他合法请求结果（需清场、无解证明、未找到或预算不足）；2 为输入/选项/读写错误。正常计算与输入解析错误均写结果文件，文件系统写入失败输出标准错误。标准输出仅含简短 JSON 摘要，完整轨迹位于输出文件。

Python API：

```python
from deck_rl_v2.route import RouteOptions, plan_route, plan_route_file

result = plan_route_file("examples/route/route_input.json", "output/route/route_output.json")
print(result.status, result.is_path_accessible)
# payload 是符合下述协议的 dict；返回 RouteResponse，可 .to_dict()。
# result = plan_route(payload, RouteOptions(clearance_m=1.0))
```

## 坐标、单位和轮廓

- 长度米，时间秒，所有角度弧度；0 沿 +X，逆时针为正。输出角度归一化至 `[-π, π)`。
- `aircraft.boundary_0` 展开轮廓、`boundary_1` 折叠轮廓，均是未旋转局部坐标，原点必须与路径位姿参考点一致。不自动居中、不推断重心或包围盒中心。
- 刚体变换为 `p_world = R(theta) * p_local + [x,y]`。
- `aircraft.wings` 可选 `folded`（默认）或 `unfolded`。移动模式不自动决定翼态，全程使用所选轮廓。
- `aircraft.angle` 若提供必须有限；在此协议中是元数据，不对局部轮廓附加旋转。移动起始朝向完全由 `start` 指定的位姿/阵位给出。
- `deck`、`obstacles[].boundary` 是世界坐标；固定障碍不额外旋转。
- `anchors_obstacles[].boundary` 是局部轮廓。`ids` 必须恰有一个存在的阵位 ID，取其位置；朝向使用该障碍自身 `angle`，不叠加阵位朝向。`type/name` 不改变已提供的轮廓。
- `anchors_obstacles` 必须排除被规划飞机本身。不能仅因为障碍与起点相交就自动删障碍。
- 多边形均为至少三个 `[x,y]` 点构成的有效、非零面积简单多边形，可重复首点闭合；拒绝自交、NaN/Infinity。当前协议不表达带孔轮廓。

## 输入字段

| 字段 | 约束 |
| --- | --- |
| `aircraft` | `boundary_0/1`、正有限 `min_radius/max_speed/acceleration`；`0 <= min_speed <= max_speed` |
| `anchors` | 数组，可为空；每项 `[x,y,theta,id,1]`。也接受省略末尾标记的 `[x,y,theta,id]`，全部视为阵位 |
| `start/goal` | 阵位 ID（整数或字符串）或直接 `[x,y,theta]`；字段名决定方向 |
| `deck` | 世界坐标甲板轮廓 |
| `obstacles` | 世界坐标障碍数组，可为空，每项有 `id/boundary` 和可选布尔 `soft`（默认 false） |
| `anchors_obstacles` | 停放飞机数组，可为空，每项有 `id/boundary/angle/ids` 和可选布尔 `soft`（默认 false） |
| `mode` | 整数 0 只前进，1 允许前进/倒车 |

阵位和障碍 ID 可以是整数或非空字符串；检索时整数 `1` 与字符串 `"1"` 相同，因此不能同时重复声明。阵位 ID 和障碍 ID 是不同命名空间。`ids` 多值不猜测为多机或候选位置；返回 INVALID_INPUT。JSON 重复对象字段也被拒绝。

所有输入环境只来自上述字段。未知元数据字段被忽略；原项目阵位、甲板比例、舰岛形状、牵引车包络、起步直线段等不隐含加入。

## 规划与安全检查

先验证起终点全轮廓，再对起终点进行乐观点参考模型连通性检查。规划器尝试多个解析 Dubins/Reeds–Shepp 连接；失败后在 `(x,y,theta,行驶方向)` 代表状态空间进行确定性 Hybrid A*。搜索使用输入转弯半径直接生成曲率运动原语，不需要轮距/转角或通路锚点。

完整轮廓在所有运动段都参加甲板包含和障碍间距检查。默认机体到甲板边缘及任一障碍的安全间距为 1 米，通过 `--clearance` / `RouteOptions.clearance_m` 配置。这是公开的算法参数，不是隐含场景几何。

段内检查使用刚体位移上界：半段弧长 `h`、曲率 `k`、轮廓相对原点最大半径 `rho` 时，任何机体点相对中点位姿的位移不超过 `h*(1+rho*abs(k))`。中点净余量大于上界即可认证整个区间，否则递归细分；碰撞或仍无法认证的临界段被拒绝。它与输出 20ms 采样独立，避免薄障碍穿透。零路径也检查位姿。几何计算仍受浮点数/GEOS 精度限制，恰好贴边的路线可能被保守拒绝。

`mode=1` 只表示输入机体允许倒车，不隐含牵引车及铰接动力学；输出诊断 `tow_vehicle_included=false`。

## 速度与采样

连续同向段共用一个三角/梯形加减速过程；曲线连接点不必停车。起点、终点和每次换向处速度为零，加减速度均不超过 `acceleration`，速度不超过 `max_speed`。

`min_speed` 是巡航下界，启停阶段和无法达到巡航速度的短行程不受其约束。无最短行程要求。换向时机头朝向不反转 π；只改变 direction。每个同向行程对齐固定采样网格，换向停止点与终点都出现在输出帧中。不捏造等待软障碍自行消失的帧。

## 输出

结果保留五个原字段，追加 `status/reason/diagnostics`：

| 字段 | 含义 |
| --- | --- |
| `paths` | 当前可执行路径的 `[x,y,theta,direction]` 帧；不包含 z。默认每 0.02 秒一帧，0 前进/1 后退 |
| `path_nodes` | 关键运动段端点的 `id/x/y/theta`；不要求来自 anchors；ID 型起终点保留原阵位 ID，其他节点使用不冲突的 `route:generated:N` 字符串 |
| `soft_obstacles` | 需预先移走的软障碍 ID 列表；仅表示条件候选，不含移位位置或调运时刻 |
| `cost` | 当前可执行路径的总绝对弧长（米），包括倒车段；没有当前路径时 null |
| `is_path_accessible` | 仅 FOUND 为 true |
| `status/reason` | 机器可读状态及说明 |
| `diagnostics` | 采样周期、总时长、帧数、搜索状态与扩展数、所用翼态、带符号运动段等 |

所有非 FOUND 结果的 `paths/path_nodes` 都为空，`cost=null`。换向帧方向标记属于即将驶出的行程，零路径返回一帧。`diagnostics.motion_segments` 保存弧长正负及曲率，可复核转弯半径和正反方向；不把轨迹帧之间的直线连线当作真实运动曲线。

| 状态 | 解释 |
| --- | --- |
| FOUND | 已找到并通过当前所有障碍与运动约束检查 |
| NEEDS_CLEARANCE | 找到清场后的条件候选；当前不可执行，soft_obstacles 非空 |
| PROVEN_UNREACHABLE | 端点全轮廓必然冲突，或更乐观的点参考自由空间已断连 |
| NOT_FOUND | 有限代表状态搜索未找到，不证明连续空间无解 |
| SEARCH_LIMIT | 时间或状态扩展预算耗尽，结论未知 |
| OUTPUT_LIMIT | 轨迹帧数超过输出预算 |
| NUMERICAL_LIMIT | 输入或派生几何超出浮点/几何库可认证的数值范围；不视为无解 |
| INVALID_INPUT | 输入不符合契约或无法读取 |

松弛断连证明只在参考原点位于飞机轮廓内时使用，忽略大小、朝向、转弯和间距限制；不使用保守外接圆来证明无解。由于 Hybrid A* 合并代表姿态、使用有限分辨率和预算，NOT_FOUND 不声称离散完备性或物理无解。结果不保证最短、软障碍清除集合最小或死线达成。

软障碍仍是实体。严格避让搜索优先；如有必要，再忽略软障碍搜索候选，并独立检查哪些软障碍阻挡该候选。如果候选实际也避开全部软障碍，则重新验证后可返回 FOUND。没有当前可执行路径时不把条件候选放入 paths。

## 预算和调参

CLI 提供 `--clearance`、`--time-limit`（默认15秒）、`--max-expansions`（每次搜索默认20000）、`--resolution`（默认1米）、`--step`（默认2米）、`--heading-resolution`（默认10度对应弧度）、`--max-frames`（默认1000000）、`--no-soft-analysis`。Python 的 `RouteOptions.search` 接受 `SearchOptions`。

时间预算由严格搜索、条件搜索、最终几何检查和轨迹生成共享；有软障碍时为条件搜索预留部分预算。Python/GEOS 单次运算不能硬实时抢占，文件读写和 JSON 序列化也不承诺硬实时。降低分辨率/步长可尝试更窄路径，但会增大搜索量。合法输入始终有可解释的处理结果，不代表任意合法场景都可达或能在固定预算内找到路线。
