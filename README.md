# 舰载机回收—保障—放飞一体化算法系统

甲板调度与路径规划工程实现。主线是V2包`src/deck_rl_v2`：有限机位、两阶段停放、前向滑行、四道独立排队、并发移动、固定步长重放与独立碰撞复核。V1的`deck_rl`环境保留但不再演进。

## 当前结果

| 场景 | 机数/放飞 | 分配(min) | 重放(min) | 峰值并发 | 路径最小(m) |
| --- | --- | --- | --- | --- | --- |
| `deck_v2_4ac` | 4/4 | 32.52 | 31.26 | 3 | 1.275 |
| `deck_v2_10ac` | 10/10 | 51.18 | 48.50 | 3 | 1.275 |
| `deck_v2_15ac` | 15/15 | 62.50 | 68.54 | 3 | 1.136 |

三档全部放飞、全部审计通过、无间距违规；三档都只有`feasible`，没有下界，不能写成最优。

## 快速开始

新增独立单机路由接口：只使用 JSON 中的甲板、机体、障碍和阵位信息，支持前进/倒车、软障碍清场诊断及 20ms 轨迹输出。协议、状态与限制见 [单机路径 JSON 接口](docs/route_json_interface.md)。

桌面演示可从原 V2 窗口的 **演示 → route-json-interface** 打开，或双击 `启动route-json-interface演示.bat`。支持输入文件下拉、即时预览、算法选择、计算与播放、手动输出 JSON；在 **设置 → 路径设置** 修改并保存输入/输出目录。

```powershell
python -m deck_rl_v2 route --input examples/route/route_input.json --output output/route/route_output.json
```

```bash
cd /d/project/dcblrlv1
source .venv/Scripts/activate

# 完整程序（分配、路径、重放、审计、出图）
py -m deck_rl_v2 program --scenario configs/deck_v2_15ac.yaml \
  --output-dir output/v2 --time-limit 60 --seed 7

# 任务请求（降落时刻、释放时刻、死线、优先级、甲板已有飞机）
py -m deck_rl_v2 program --request examples/mission_request_4ac.json
py -m deck_rl_v2 program --request examples/deadline_request_4ac.json

# 静态布局校验
py -m deck_rl_v2 validate --scenario configs/deck_v2_15ac.yaml

# 特情：把一个带死线的新任务插入既有计划
py -m deck_rl_v2 insert --scenario configs/deck_v2_4ac.yaml \
  --flights examples/insert_flight_4ac.json --freeze 18

# 桌面界面
py -m deck_rl_v2.gui

# 测试
py -m pytest -q
```

Windows下也可双击`一键启动V2演示.bat`。

## 系统做什么

输入是一份场景（甲板、机位、排、弹射器、机型、保障规则）与一份任务（飞机、降落时刻、保障清单、释放时刻与死线）。输出是一份可执行计划：

-每架飞机的回收位与起飞位；
-每条移动的完整轨迹（前向Dubins滑行、Reeds–Shepp调运、起飞滑跑与爬升）；
-每段移动的起止时刻，满足回收门控、放飞屏障与同时移动不超过3架；
-逐帧重放、逐对间距审计与独立碰撞复核；
-中文布局图、自包含HTML回放与桌面界面。

## 关键约束

1米机体间距、全机体轮廓校验、甲板与舰岛边界、调运2m牵引车包络、只前进的滑行、5m最小转弯半径、全部回收后才调运、全部保障完成才放飞、同时移动上限3。任何一条不满足都不是可行计划。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `src/deck_rl_v2/` | V2主线：场景、几何、路径、分配、两阶段调度、并发、审计、图/回放/GUI |
| `src/deck_rl/` | V1环境与实验代码（保留，不再演进） |
| `configs/` | 场景配置；`deck_v2_4ac/10ac/15ac.yaml`为主测试场景 |
| `examples/` | 请求与任务示例 |
| `tests/` | 回归测试（含单机路由专项） |
| `tools/` | 独立复核与产物重建脚本 |
| `docs/` | 文档，入口见`docs/README.md` |
| `output/v2/` | 当前结果、产物与日志 |

## 文档

-《技术报告》：系统范围、模型、算法、结果、特情、接口、边界
-《算法结构与原理报告》：形式化、分解、每步方法与代价
-《有限机位布局与路径》：布局、路径、结果与接口摘要
-《系统输入输出接口说明》《任务输入接口说明》：字段与命令
-《强化学习接入方案》：特情处置族的定位与实测
-《运行审核报告》：独立复核数据
-《待办事项》《新对话交接》：现状与下一步

## 状态与边界

三档测试场景全部放飞且审计通过；一号、二号弹射器的起飞走廊与停放排重叠，排内有飞机时不可用，实际并行两条。15机的尾部约束是回收位→起飞位的调运链，不是弹射器数量。CP-SAT仍是候选，目标不含路径几何。特情处置已具备死线、优先级、最小扰动插入与三族策略，但训练奖励与判官口径还有差距。详见`docs/待办事项.md`。
