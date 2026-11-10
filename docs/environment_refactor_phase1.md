# 环境改造第一阶段：V1 契约冻结


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 阶段目标

本阶段不拆分仿真内核、不调整合法动作语义，也不改变算法行为。目标是在后续重构前，
把配置、公共环境交互和输出文件的当前 V1 结构变成可验证的显式契约。

## 已冻结的边界

| 契约 | 标识 | 版本字段 |
|---|---|---|
| 环境配置 | `deck-ops/config` | YAML `schema_version` |
| 场景清单 | `deck-ops/scenario-manifest` | `schema_version` |
| 环境状态 | `deck-ops/environment-state` | `schema_version` |
| 重置帧 | `deck-ops/environment-frame` | `schema_version` |
| 动作 | `deck-ops/action` | `schema_version` |
| 单步结果 | `deck-ops/step-result` | `schema_version` |
| 调度结果 | `deck-ops/schedule` | `schema_version` |
| 可视化载荷 | `deck-ops/visualization` | `schemaVersion` |

版本常量和标准序列化器位于 `src/deck_rl/contracts.py`。环境状态、动作和单步结果
继续使用原有冻结数据类作为运行时接口；标准序列化器只提供确定性的 JSON 边界，
不参与环境状态转移。

## 场景身份

`scenario_fingerprint(config)` 对完整解析后的 `ScenarioConfig` 计算 SHA-256，包括：

- 甲板轮廓、区域、障碍物、机位和跑道；
- 飞机型号与场景飞机实例；
- 任务、资源和环境参数；
- 场景生成种子及生成后的连续停车候选位置；
- 配置契约版本。

场景清单、调度结果和可视化载荷同时携带该指纹。实验或前端在组合文件前应检查
三者指纹一致，避免把一个场景的方案画到另一个场景上。`export-vis` 会拒绝带有
不匹配指纹的调度文件；没有指纹的历史 V1 调度仍可导入。

## 黄金快照

固定场景快照位于：

`tests/fixtures/contracts/ford_one_stop_v1.json`

快照覆盖：

- 完整配置及固定随机场景指纹；
- 初始 `EnvironmentFrame` 的全部状态和有序候选动作；
- 第一项候选动作和执行后的 `StepResult`；
- 场景清单、运行中调度报告和可视化载荷；
- 代表性的飞机、任务、资源、机位和跑道数量。

测试使用规范 JSON 的 SHA-256 锁定完整内容，同时保留关键字段的可读断言。哈希变化
不能直接通过更新快照处理，必须先判断：

1. 行为修复但契约结构未变：记录变更原因后更新快照；
2. 新增可选字段且旧消费者仍可工作：保持 V1，补兼容性测试；
3. 删除、改名、改变语义或顺序：提升相应版本并提供迁移/适配器。

## 兼容策略

- 没有 `schema_version` 的历史 YAML 暂按 V1 加载；显式未知版本会立即拒绝。
- 现有输出字段全部保留，只增加契约标识、版本和场景指纹。
- 可视化继续保留原有驼峰 `schemaVersion`，避免破坏当前浏览器端读取。
- 第二阶段可以拆分 `config.py` 和 `env.py`，但必须保持本阶段测试通过。

## 验证命令

```powershell
$env:PYTHONPATH='src'
pytest -q tests/test_contracts.py
pytest -q tests/test_config_and_geometry.py tests/test_scenario_generation.py tests/test_visualization.py
```

## 第一阶段验收补强

第一阶段在 V1 契约冻结之后补齐了配置扩展和算法接入边界：

- 甲板 SVG 视口由 `deck.boundsM` 自动计算，改变轮廓和尺寸不再修改前端；
- 区域、机型和任务的未知类别使用确定性非零编码，既有三个机型和四类任务仍保留
  原 one-hot，已有 PPO 检查点的输入维度不变；
- 新机型没有专用轮廓时，前端按配置的长宽绘制通用包络并生成稳定颜色；
- 新保障任务通过 `task_resources`、`enabled_operations` 和
  `duration_rules.fixed_by_task_min` 定义；
- `Solver`、`SolverOutcome` 和 `SolverRegistry` 形成统一算法边界，CLI 使用
  `solve --algorithm <name>`，算法特有参数通过重复的
  `--solver-option KEY=VALUE` 传递；
- 外部算法可以使用 `deck_rl.solvers` Python entry-point，或在进程内调用
  `register_solver()`，无需修改 CLI、调度协议和可视化主体。

外部算法工厂接收一个参数字典并返回实现 `Solver.solve(environment)` 的对象。结果必须
返回 `SolverOutcome`，公共调度数据继续使用 `deck-ops/schedule`，算法指标统一放在
`deck-ops/solver-result` 元数据中。

外部算法包的 `pyproject.toml` 注册示例：

```toml
[project.entry-points."deck_rl.solvers"]
my_algorithm = "my_solver_package:create_solver"
```

安装该包后即可执行：

```powershell
deck-rl solve --algorithm my_algorithm --solver-option beam_width=16
```

## 留到第二阶段的工作

- 将单体 `ScenarioConfig` 拆分为甲板、机型、任务、资源和任务场景模型；
- 将事件、约束、动作目录和运动规划从 `DeckOperationEnv` 拆出；
- 将实验批次、算法横向对比和统计显著性检验整合为独立实验运行器；
- 将当前兼容旧检查点的固定维度哈希编码升级为可学习的类别嵌入。
