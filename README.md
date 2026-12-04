# JZJ回收—保障—放飞一体化算法系统

调度与路径规划工程实现。主线是V2包`src/deck_rl_v2`：有限机位、两阶段停放、前向滑行、四道独立排队、并发移动、固定步长重放与独立碰撞复核。V1的`deck_rl`环境保留但不再演进。

## 历史算例

| 场景 | 机数/放飞 | 分配(min) | 重放(min) | 峰值并发 | 路径最小(m) |
| --- | --- | --- | --- | --- | --- |
| `deck_v2_4ac` | 4/4 | 32.52 | 31.26 | 3 | 1.275 |
| `deck_v2_10ac` | 10/10 | 51.18 | 48.50 | 3 | 1.275 |
| `deck_v2_15ac` | 15/15 | 62.50 | 68.54 | 3 | 1.136 |

三档全部放飞、全部审计通过、无间距违规；三档都只有`feasible`，没有下界，不能写成最优。

## 快速开始

V2 联合调度在桌面、CLI 和 Python API 中提供「启发式静态联合调度」（`static_deck_v1`，默认）与「强化学习引导静态联合调度」（`static_deck_rl_v1`）。新求解需要含 `baseData.geometry.static_schedule_v1` 的统一输入 JSON，学习排序还需要兼容的策略检查点。历史算例仍可加载已有回放。

新增独立单机路由接口：只使用 JSON 中的、机体、障碍和阵位信息，支持前进/倒车、软障碍清场诊断及 20ms 轨迹输出。协议、状态与限制见 [单机路径 JSON 接口](docs/route_json_interface.md)。

桌面演示可从原 V2 窗口的 **演示 → route-json-interface** 打开，或双击 `启动route-json-interface演示.bat`。支持输入文件下拉、即时预览、算法选择、计算与播放、手动输出 JSON；在 **设置 → 路径设置** 修改并保存输入/输出目录。

```powershell
python -m deck_rl_v2 route --input examples/route/route_input.json --output output/route/route_output.json
```

```bash
cd /d/project/dcblrlv1
source .venv/Scripts/activate

# 完整程序（替换为自己的静态联合调度输入）
py -m deck_rl_v2 program --layout-input path/to/static_case.json \
  --output-dir output/v2 --time-limit 60 --seed 7

# 静态布局校验
py -m deck_rl_v2 validate --scenario configs/deck_v2_15ac.yaml

# 桌面界面
py -m deck_rl_v2.gui

# 测试
py -m pytest -q
```

Windows下也可双击`一键启动V2演示.bat`。

## 关键约束

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `src/deck_rl_v2/` | V2主线：场景、deck几何、路径、分配、两阶段调度、并发、审计、图/回放/GUI |
| `src/deck_rl/` | V1环境与实验代码（保留，不再演进） |
| `configs/` | 场景配置；`deck_v2_4ac/10ac/15ac.yaml`为主测试场景 |
| `examples/` | 请求与任务示例 |
| `tests/` | 回归测试（含单机路由专项） |
| `tools/` | 独立复核与产物重建脚本 |
| `docs/` | 文档，入口见`docs/README.md` |
| `output/v2/` | 当前结果、产物与日志 |

