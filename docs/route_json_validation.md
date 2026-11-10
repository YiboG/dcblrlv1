# 单机路由接口验证记录

日期：2026-11-10；分支：`codex/route-json-interface`；起点提交：`4765682`。

## 已完成的功能验证

| 要求 | 实现及直接验证 |
| --- | --- |
| 仅依赖输入环境，阵位不是通路节点，忽略 shipId | `contracts.py` / `scene.py`；输入不变性、空 anchors 坐标端点、任意 shipId、真实机体无通路节点绕障测试 |
| 环境/算法解耦 | `planner.search_path` 只依赖 pose/path 检查协议，不依赖 ScenarioV2；实际输入场景和独立检查器两类测试 |
| 输入世界坐标与局部轮廓 | 非居中轮廓、阵位位置+停放飞机自身角度、多障碍，以及整体旋转平移等价性测试 |
| 转弯半径、只前进及倒车 | 解析曲线/Hybrid A* 保留 signed segments；闭合端点、半径、长父链与换向测试 |
| 全轮廓、运动段内检查 | 薄障碍、偏心轮廓旋转扫掠、极小半径的大转角、临界段保守拒绝测试 |
| 可达性状态不混淆 | 端点冲突和硬墙点松弛证明、搜索节点/时间预算、不支持数值范围等测试 |
| 软障碍条件可达 | 软墙及按阵位定位的停放飞机测试，确认 NEEDS_CLEARANCE 无普通可执行帧 |
| 20ms 启停/换向轨迹 | 固定时间间隔、速度和加速度上界、换向停车、巡航下界、长路径二分采样及精确曲线位姿测试 |
| 严格 JSON、文件与 CLI | 重复字段/BOM/NaN/Infinity/非法多边形/重复ID/单ids定位、子进程 CLI 输出及退出码测试 |
| 数值稳定性 | 巨大有限角保持输入检查与输出一致，极小半径/极小加速度返回结构化状态 |

路由专项最终验证命令：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_route_api.py tests/test_route_contracts.py tests/test_route_integration.py tests/test_route_motion.py tests/test_route_numerics.py tests/test_route_planner.py tests/test_route_scene.py tests/test_route_trajectory.py -q --basetemp=output/test_tmp_route_final_20261110_3
```

结果：**194 passed in 12.53s**。沙箱默认系统临时目录不可写，因此测试临时目录显式放在工作区 `output/` 内，不改变产品行为。

全量回归命令：

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp=output/test_tmp_route_full_20261110_1
```

结果：**558 passed in 1087.99s**。该次启动时收集了 384 项原有测试及当时的 174 项路由测试；随后只对路由模块补充数值修复与回归，最终 194 项路由专项全部通过。当前收集为 578 项，覆盖原有 384 项和路由 194 项；原有算法源码未改，CLI 仅新增独立 route 子命令。

## 命令行产物复核

| 输入（examples/route/） | 输出（output/route/） | 状态 | 帧数 | 当前路径弧长 |
| --- | --- | --- | --- | --- |
| route_input.json | route_output.json | FOUND | 863 | 37.1377388873 米 |
| route_reverse_input.json | reverse_output.json | FOUND | 491 | 12 米 |
| route_soft_input.json | soft_output.json | NEEDS_CLEARANCE | 0 | null |
| route_blocked_input.json | blocked_output.json | PROVEN_UNREACHABLE | 0 | null |

这些输出由当前 CLI 重新生成，并读取结果验证状态/退出码、每个输出帧全机轮廓、20ms 对应时长、目标位置和失败结果不含可执行帧。示例输入均为项目内构造的有效测试场景，未将用户的字段说明文件作为真实数值输入。

## 保留的算法边界

- 不声称 Hybrid A* 有连续空间完备性或全局最优性；有限搜索失败不证明无路。
- 清场集合不保证最小，不生成其他飞机的移位位置或调运时刻。
- 仅使用输入机体轮廓，不包含未提供的牵引车/铰接模型。
- 几何认证受浮点与 GEOS 精度限制，临界路径可被保守拒绝；不假称任意实数尺度都可可靠认证。
