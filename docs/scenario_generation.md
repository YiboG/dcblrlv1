# 种子化初始场景生成


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 目标与文档依据

场景生成器负责把一个静态配置模板转换为可复现的 episode 场景。参考建模文档的实验段落给出了 J15、F35C、E2C 混合机群，以及固定 5 分钟的回收间隔；文档没有规定随机场景的飞机数量上下限，也没有规定回收前右舷各类飞机的随机数量。因此，本项目把这些范围显式留在 YAML 中配置。

环境本身不会在 `reset(seed)` 时偷偷改变场景。正确的依赖方向是：

```text
YAML 模板 + seed
        |
        v
scenario_generator.py  ->  ScenarioConfig
                                  |
                                  v
                         DeckOperationEnv
                                  ^
                                  |
                      规则策略 / PPO 智能体
```

这样同一个 `ScenarioConfig` 可以被多个策略公平复用，环境仍只负责状态、事件、硬约束、合法动作和状态转移。

## 当前随机变量

`configs/ford_one_stop.yaml` 的 `scenario_generation` 控制：

- 待回收飞机数量为 3–5 架，型号按 J15/F35C/E2C 权重抽样，并保证每个序列至少出现两种型号；
- 回收次序随种子变化，到达时刻严格为 `0, 5, 10, ...` 分钟；
- 回收机中按 25%–65% 的比例随机选择下一次待放飞机；
- 回收前甲板已有 3–4 架飞机，全部布置在 `starboard_transition`（右舷）候选机位；
- 初始甲板飞机保证同时包含“待放飞”“不待放飞但可移动”“固定不可移动”三类，并保证至少两种型号；
- 所有初始待放飞机，加上随机选中的回收机，共同组成放飞飞机编号集合。

生成器先检查飞机包络、甲板边界、固定障碍和机间碰撞，再调用环境的实际回收滑行硬约束做顺序可行性验收。只有所有回收机都存在连续可达的布列方案时才接受场景。

## 使用方式

生成并查看一个场景清单：

```powershell
$env:PYTHONPATH='src'
python -m deck_rl.cli generate --seed 11 --output output/scenarios/seed_11.json
```

按该种子运行规则基线；调度结果旁会同时写出 `.scenario.json`：

```powershell
python -m deck_rl.cli simulate --policy heuristic --seed 11 --output output/schedules/seed_11.json
```

训练时每个 episode 会使用不同的派生种子。`--seed` 同时控制模型随机流和场景种子偏移，因此相同命令可复现、不同 `--seed` 会得到不同训练场景序列：

```powershell
python -m deck_rl.cli train --seed 42 --updates 20 --episodes-per-update 8
```

如需复现原 YAML 中的静态飞机清单，给 `simulate` 或 `train` 增加 `--fixed-scenario`。
