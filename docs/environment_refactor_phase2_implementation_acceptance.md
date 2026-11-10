# 环境改造第二阶段：实施与验收任务书


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

## 1. 文档用途

本文档用于把环境改造第二阶段交付给另一个独立 worktree 中的 Codex 执行。它既是
实施计划，也是最终验收依据。执行者应以本文档中的兼容边界、阶段门禁、测试矩阵和
完成定义为准，不得仅以“代码已经拆文件”作为完成标准。

## 2. 基线与工作方式

### 2.1 唯一基线

- 仓库：`boat-260801`
- 基线分支：`codex/environment-refactor-phase1`
- 基线提交：`7594b773f9a95c38bcb4958e12179cd350fed2f4`
- 提交说明：`Refactor environment configuration and solver extensibility`
- 基线测试：`52 passed`
- 调度契约：`deck-ops/schedule`，版本 1
- 求解器结果契约：`deck-ops/solver-result`，版本 1
- 配置、环境、场景、动作、单步结果和可视化契约：保持第一阶段文档定义

执行者必须从上述提交创建新分支和独立工作树，不得从 `algorithm-evaluation` 分支
开始第二阶段：

```powershell
git worktree add -b codex/environment-refactor-phase2 `
  "D:\workshop-D\【0731】HM\boat-env-phase2" `
  codex/environment-refactor-phase1
```

进入新工作树后先确认：

```powershell
git branch --show-current
git rev-parse HEAD
git status --short
pytest -q
```

只有分支为 `codex/environment-refactor-phase2`、HEAD 为上述基线且工作区干净时，才可
开始实施。

### 2.2 与算法评估分支的边界

`algorithm-evaluation` 分支负责实验编排、算法公平预算、统计指标、批量运行、结果聚合
和算法对比界面。第二阶段环境分支不得实现或修改这些能力。

环境第二阶段只提供以下稳定公共边界：

- `DeckEnvironment`、`EnvironmentFrame`、`EnvState`、`StepResult`；
- `Solver`、`SolverOutcome`、`SolverRegistry`；
- 标准调度、场景和可视化载荷；
- 配置验证、解析摘要和环境预览；
- Observation V1 兼容器与 Observation V2 语义编码器。

不得在环境分支中加入针对某个评估算法的特殊字段、判断或前端分支。若两个分支都需
修改 `cli.py`，第二阶段应把新增命令实现放入独立的 `config_cli.py`，在 `cli.py` 中只
保留最小注册调用，降低后续合并冲突。

## 3. 第二阶段总目标

第二阶段的目标不是增加新的求解算法，而是把第一阶段已经稳定的外部边界落实为内部
模块边界：

1. 将单体配置拆成甲板、区域、机型、任务、资源、任务流程等模型；
2. 将区域用途、任务时长和任务角色从名称判断升级为显式语义；
3. 将事件、约束、动作生成、状态转移和终止判定从 `DeckOperationEnv` 抽出；
4. 建立 Observation Schema V2，同时保留旧检查点的 V1 编码路径；
5. 提供配置预检、解析摘要和无需求解的环境预览命令；
6. 保持第一阶段的公共 API、调度行为、结果协议和可视化兼容；
7. 通过差分测试证明这是等价重构，而不是悄悄改变任务语义。

## 4. 非目标

以下内容明确不属于本阶段：

- 不训练、调参或比较 PPO、Beam、LNS 等算法；
- 不建立批量实验数据库、排行榜或统计显著性报告；
- 不改变现有固定场景的任务语义和硬约束；
- 不替换当前运动规划算法；
- 不删除 V1 配置、V1 Observation 或历史检查点兼容路径；
- 不因为内部拆分而提升调度、环境、场景或可视化契约版本；
- 不以大规模重写方式一次性替换 `DeckOperationEnv`。

## 5. 当前问题与改造原则

### 5.1 当前主要问题

- `ScenarioConfig` 聚合了甲板、机型、任务、资源、生成器和环境调优字段；
- `load_scenario()` 同时承担 YAML 解析、默认值、派生对象、采样和验证；
- `DeckOperationEnv` 同时拥有事件时钟、运行状态、合法动作、几何约束、任务约束、
  路径调用、状态转移、死锁判定和结果汇总；
- 燃油、武器和 INS 时长规则仍有专用字段和条件分支；
- 区域和任务的 V1 编码为了兼容旧模型仍保留固定槽位和哈希回退，缺少显式语义；
- 配置错误只能在加载或运行过程中以零散异常暴露；
- 缺少不运行求解算法即可检查和预览环境的标准入口。

### 5.2 必须遵循的改造原则

1. **先刻画行为，再抽取模块**：每次抽取前先补对应的特征测试。
2. **保留门面**：外部继续从 `deck_rl.config`、`deck_rl.env` 和 `deck_rl` 导入原有名称。
3. **小步迁移**：一次只抽取一个职责，每个里程碑结束时完整测试必须通过。
4. **先适配再迁移**：V1 YAML 先归一化到内部模型，V2 YAML 再使用同一内部模型。
5. **语义驱动**：运行时代码读取角色、规则和属性，不读取具体区域、任务和机型名称。
6. **禁止任意表达式执行**：任务时长只允许结构化规则，不得对 YAML 内容使用 `eval`。
7. **依赖单向**：配置和领域模型不得导入环境、算法、策略、PPO 或可视化实现。
8. **契约优先**：任何黄金指纹变化都必须先解释；禁止直接更新快照掩盖行为变化。

## 6. 目标模块结构

建议的目标结构如下；允许根据代码实际情况微调文件名，但职责边界必须保留：

```text
src/deck_rl/
├─ config.py                    # 兼容导入与 load_scenario 门面
├─ config_models/
│  ├─ deck.py                  # DeckConfig、ZoneConfig、RunwayConfig
│  ├─ aircraft.py              # AircraftTypeConfig、AircraftConfig
│  ├─ tasks.py                 # TaskTypeConfig、DurationRule 联合类型
│  ├─ resources.py             # ResourceConfig
│  ├─ mission.py               # Recovery/Relocation/Launch 语义
│  ├─ scenario.py              # ResolvedScenario 聚合模型
│  ├─ loader.py                # V1/V2 YAML -> ResolvedScenario
│  └─ validation.py            # 聚合验证与结构化问题
├─ env.py                       # DeckOperationEnv 稳定门面
├─ runtime/
│  ├─ state.py                 # 环境拥有的可变运行状态
│  ├─ events.py                # 事件队列、时钟推进
│  ├─ constraints.py           # 任务、资源、阶段与几何合法性
│  ├─ actions.py               # legal/candidate action 生成
│  ├─ transitions.py           # Action -> 状态变化/事件
│  └─ termination.py           # complete/deadlock/truncated
├─ observation.py               # V1 兼容入口
├─ observations/
│  ├─ schema.py                # ObservationSchema 与版本
│  ├─ v1.py                    # 旧检查点兼容编码
│  └─ v2.py                    # 语义特征编码
└─ config_cli.py                # validate/inspect/preview 命令
```

`DeckOperationEnv` 仍然是状态所有者和协调者。抽出的服务不得保存另一份可漂移的环境
状态；它们应接收明确的配置和运行状态视图，并返回动作、事件或判定结果。

## 7. 配置 Schema V2

### 7.1 版本策略

- 当前 YAML 继续作为 `schema_version: 1` 支持；
- 新的语义配置使用 `schema_version: 2`；
- `load_scenario()` 同时接受 V1 和 V2；
- V1 与等价 V2 必须归一化为同一 `ResolvedScenario` 语义；
- 当前 `ford_one_stop.yaml` 的 `scenario_fingerprint` 必须保持不变；
- V2 新字段只有在实际使用时才参与指纹，空默认值不得改变 V1 指纹；
- 不得仅为了配置 V2 而提升 schedule、environment 或 visualization 契约版本。

### 7.2 区域语义

V2 区域不再依赖名称表达用途：

```yaml
schema_version: 2

deck:
  polygon_m: [...]
  zones:
    recovery_area:
      polygon_m: [...]
      roles: [recovery_parking, support]
      sampling:
        enabled: true
        samples: 128
        heading_deg: 0
        id_prefix: RA

    launch_queue:
      polygon_m: [...]
      roles: [relocation_target, launch_staging]
      relocation_order: 2
      sampling:
        enabled: true
        samples: 128
        heading_deg: 0
        id_prefix: LQ
```

最低支持的区域角色：

- `recovery_parking`
- `support`
- `relocation_source`
- `relocation_target`
- `launch_staging`

运行时只能读取角色和调运序位。具体区域名称只用于标识、日志和可视化标签。

### 7.3 通用飞机属性

机型继续保留长宽等物理参数。飞机实例新增可扩展属性映射，用于任务时长规则：

```yaml
aircraft_types:
  NEW_TYPE:
    length_m: 18.0
    width_m: 11.0

aircraft:
  - id: A01
    type: NEW_TYPE
    attributes:
      fuel_tons: 4.2
      weapon_type: B
      inspection_level: 2
```

V1 的 `fuel_tons` 和 `weapon_type` 必须被适配到属性映射，同时继续保留旧公共字段，
避免破坏场景清单和旧消费者。

### 7.4 通用任务时长

必须实现以下三种结构化规则：

```yaml
support:
  tasks:
    inspect:
      resource: inspection
      roles: [launch_prerequisite]
      predecessors: []
      duration:
        kind: fixed
        minutes: 6.5

    fuel:
      resource: fuel
      roles: [relocation_prerequisite]
      duration:
        kind: linear
        attribute: fuel_tons
        base_min: 3.0
        per_unit_min: 1.0

    arm:
      resource: weapon
      predecessors: [disarm]
      duration:
        kind: lookup
        attribute: weapon_type
        values: {A: 3.0, B: 4.0, C: 5.0}
```

对应内部模型建议为：

- `FixedDuration(minutes)`
- `LinearDuration(attribute, base_min, per_unit_min)`
- `LookupDuration(attribute, values)`

每种规则实现统一的 `duration_min(aircraft_attributes)` 接口。未知规则类型、缺失属性、
查表键不存在和非正时长必须在配置预检阶段报告。

### 7.5 任务与任务流程语义

任务前置关系仍是 DAG。任务对流程的影响通过角色表达，至少支持：

- `relocation_prerequisite`
- `post_relocation`
- `launch_prerequisite`

环境不得再通过 `fuel`、`arm`、`disarm`、`ins` 等名称判断流程阶段。V1 适配器应把
当前配置转换成等价角色。

## 8. Observation Schema V2

### 8.1 版本与兼容

- 定义独立的 `OBSERVATION_SCHEMA_VERSION = 2`；
- `build_observation()` 默认行为在迁移期间必须明确，不得静默改变旧检查点输入；
- 推荐提供 `build_observation(..., schema_version=1|2)`；
- 无 observation 元数据的历史检查点按 V1 加载；
- 新检查点必须保存 observation schema 版本和特征维度；
- V1 的所有特征维度、字段顺序和检查点加载测试必须保持通过；
- V2 可以改变维度，但策略构造必须从 schema 读取，禁止复制魔法数字。

### 8.2 V2 语义特征

V2 至少应编码：

**机型/飞机**

- 长度、宽度、净空半径；
- 是否回收、是否放飞、是否可移动、是否固定；
- 位置、任务进度、活动任务数量；
- 可扩展属性中经 schema 明确声明的数值特征。

**区域/机位**

- 归一化坐标和朝向；
- 区域角色多热编码；
- 调运序位；
- 占用、预约和来源类型。

**任务**

- 时长、剩余时间、状态、就绪状态；
- 前置任务数量/完成比例；
- 流程角色；
- 所需资源的容量和当前利用率。

V2 不得使用具体机型、区域或任务名称决定特征语义。允许保留稳定 ID token 作为辅助，
但不能用名称哈希替代角色和物理属性。

## 9. 分阶段实施顺序

### P2.0：行为刻画与基准采集

实施内容：

1. 保存 Phase 1 性能基准；
2. 为固定场景 seed 0、生成场景 seed 11、代表性场景 seed 820012 保存行为轨迹；
3. 轨迹至少包含初始状态哈希、候选动作标签、每步状态哈希、奖励、终止状态和最终
   schedule 指纹；
4. 增加架构依赖测试框架，但暂不要求新模块存在。

建议产物：

```text
tests/fixtures/phase2/baseline_fixed_seed_0.json
tests/fixtures/phase2/baseline_generated_seed_11.json
tests/fixtures/phase2/baseline_generated_seed_820012.json
benchmarks/phase1_7594b77.json
tests/test_phase2_behavior_compatibility.py
tests/test_architecture_boundaries.py
```

阶段门禁：完整测试通过，新增轨迹可以在未修改环境代码时稳定重放。

### P2.1：配置模型拆分

实施内容：

1. 创建 `config_models`；
2. 先移动数据类和纯验证逻辑，不改变 YAML 结构；
3. `deck_rl.config` 重新导出旧名称；
4. `load_scenario()` 签名和返回对象兼容；
5. 将采样和派生逻辑与原始 YAML 解析分开；
6. 每移动一个模型立即运行配置、契约、场景生成和环境测试。

阶段门禁：V1 指纹、黄金快照、52项基线测试和三条行为轨迹完全一致。

### P2.2：Schema V2 与语义规则

实施内容：

1. 实现 V1 -> 内部模型适配器；
2. 实现 V2 loader；
3. 实现区域角色和任务角色；
4. 实现 fixed/linear/lookup 时长规则；
5. 将环境中的任务/区域名称判断替换为语义查询；
6. 添加 V1/V2 等价配置测试。

阶段门禁：同一场景的 V1 和 V2 配置生成相同的状态、动作和调度轨迹；新增任务和区域
只修改 YAML。

### P2.3：运行时职责抽取

按以下顺序抽取，禁止并行大改：

1. `termination.py`
2. `events.py`
3. `constraints.py`
4. `actions.py`
5. `transitions.py`
6. `state.py`

每次抽取要求：

- 原私有方法先变成对新服务的薄委托；
- 旧方法保留到对应测试迁移完成；
- 新服务增加直接单元测试；
- `DeckOperationEnv` 的公开方法和返回类型不变；
- 搜索算法的 `fork()`、`state_key()` 和纯查询行为不得变化。

阶段门禁：三条行为轨迹逐步一致，搜索、LNS、训练协议测试全部通过。

### P2.4：Observation V2

实施内容：

1. 将当前编码器移动为 `observations/v1.py`；
2. 建立显式 `ObservationSchema`；
3. 实现 V2 语义特征；
4. 策略网络从 schema 获取维度；
5. 检查点保存 observation 版本；
6. 增加旧检查点、V1新检查点、V2新检查点三类加载测试。

阶段门禁：旧检查点输出形状和权重加载测试通过；V2 对改名区域和新增机型仍产生语义
明确的非零特征。

### P2.5：配置工具与预览

新增命令：

```powershell
deck-rl validate-config --config <path> [--json]
deck-rl inspect-config --config <path> [--json]
deck-rl preview-config --config <path> --output visualization/config-preview.js
```

要求：

- `validate-config` 不构造求解器，成功返回0，配置错误返回2；
- JSON错误包含 `path`、`code`、`message` 和可选 `context`；
- `inspect-config` 输出配置版本、场景指纹、甲板范围、区域/机型/飞机/任务/资源/跑道
  数量及关键角色映射；
- `preview-config` 不运行调度算法即可显示甲板、区域、障碍、跑道、机位、飞机包络和资源；
- 前端不得为具体场景增加条件分支。

阶段门禁：所有有效验收配置均可 validate、inspect、preview；所有无效配置均在环境
构造前被拒绝。

### P2.6：清理、性能和文档

实施内容：

1. 删除已无调用的旧私有实现；
2. 更新架构和配置迁移文档；
3. 运行静态硬编码检查；
4. 运行完整测试、差分测试和性能基准；
5. 生成最终验收报告。

最终提交前，`env.py` 应主要保留门面和协调逻辑。建议目标为不超过700行有效代码，
但验收更看重职责与依赖边界，不得通过压缩格式机械满足行数。

## 10. 验收配置矩阵

必须在 `tests/fixtures/configs/phase2/` 提供以下独立配置：

| 配置 | 验收内容 |
|---|---|
| `ford_v1.yaml` | 当前V1配置原样兼容 |
| `ford_v2_equivalent.yaml` | 与V1语义等价的V2配置 |
| `scaled_deck_v2.yaml` | 甲板坐标和尺寸变化，前端自动适配 |
| `renamed_five_zones_v2.yaml` | 区域全部改名并增加到5个，只用角色表达用途 |
| `extra_aircraft_types_v2.yaml` | 新增至少2种机型和实例 |
| `generic_tasks_v2.yaml` | 新增fixed/linear/lookup任务和新资源 |
| `minimal_valid_v2.yaml` | 最小合法环境，用于快速单元测试 |

所有有效配置必须完成以下流水线：

```text
load -> validate -> inspect -> preview -> reset -> legal_actions
     -> solve(heuristic) -> schedule -> export-vis
```

验收测试必须证明流水线中没有修改 Python、JavaScript 或 HTML 文件。

## 11. 无效配置验收矩阵

至少覆盖：

| 错误 | 期望错误路径示例 |
|---|---|
| 甲板少于3个点 | `deck.polygon_m` |
| 区域超出甲板 | `deck.zones.<name>.polygon_m` |
| 机位引用未知区域 | `deck.sites.<id>.zone` |
| 区域采样前缀重复 | `deck.zones.<name>.sampling.id_prefix` |
| 跑道与障碍相交 | `deck.runways.<id>.area_polygon_m` |
| 飞机引用未知机型 | `aircraft.<id>.type` |
| 任务引用未知资源 | `support.tasks.<name>.resource` |
| 任务DAG成环 | `support.tasks.<name>.predecessors` |
| 时长规则类型未知 | `support.tasks.<name>.duration.kind` |
| linear缺少飞机属性 | `aircraft.<id>.attributes.<attribute>` |
| lookup缺少键 | `support.tasks.<name>.duration.values` |
| 放飞任务缺少前置要求 | `mission.launch` |

不得只断言抛出 `ValueError`；必须断言结构化错误码和字段路径。

## 12. 行为兼容验收

### 12.1 公共接口

以下导入和调用必须继续有效：

```python
from deck_rl import DeckOperationEnv, load_scenario

config = load_scenario("configs/ford_one_stop.yaml")
env = DeckOperationEnv(config, seed=0)
frame = env.reset(seed=0)
state = env.observe()
legal = env.legal_actions()
candidates = env.candidate_actions()
child = env.fork()
result = env.step(candidates[0])
schedule = env.summary()
```

### 12.2 契约与指纹

- `tests/test_contracts.py` 全部通过；
- `tests/fixtures/contracts/ford_one_stop_v1.json` 不得更新；
- 当前固定配置和生成seed的场景指纹不变；
- schedule/environment/action/step/visualization schema版本不变；
- 新增字段只能是旧消费者可忽略的可选字段；
- 若确实需要破坏性变更，必须停止实施并向用户申请版本升级，不能自行决定。

### 12.3 状态与动作差分

对三条基准轨迹逐步比较：

- `serialize_env_state()` 的payload哈希；
- 候选动作标签、数量和顺序；
- reward、terminated、truncated、info；
- event数量、资源占用、机位占用和跑道可用时间；
- 最终状态、makespan和记录顺序。

除已明确批准的Bug修复外必须完全一致。Bug修复必须单独提交并记录前后差异，不能混在
机械重构提交中。

## 13. 架构验收

建议通过 `tests/test_architecture_boundaries.py` 自动检查：

1. `config_models` 不得导入 `env`、`baseline`、`observation`、`policy`、`ppo`、`search`、
   `lns` 或 `visualization`；
2. `runtime` 不得导入具体算法、训练器或前端；
3. `DeckOperationEnv` 不解析 YAML；
4. `observation/v2` 只依赖公共状态、schema和领域模型；
5. 运行时、V2观察编码和前端主体中不得出现 `J15`、`F35C`、`E2C`、
   `bow_recovery`、`stern_transition`、`starboard_transition`、`fuel`、`arm`、`disarm`、
   `ins` 等具体业务名称；
6. 这些名称只允许出现在V1适配器、示例配置、测试夹具和显示文案映射中；
7. `env.py` 的公开API由契约测试锁定；
8. 新服务必须有脱离完整环境的直接单元测试。

## 14. 性能验收

在同一机器、同一Python环境下，先对基线提交运行5次预热和至少10次正式采样，保存：

- `load_scenario()` 中位耗时；
- `DeckOperationEnv.reset()` 中位耗时；
- 一条完整轨迹上 `legal_actions()` 的P50和P95；
- 固定场景启发式完整求解耗时；
- 固定场景、seed 11和seed 820012的状态数量与makespan。

Phase 2相对Phase 1的门槛：

| 指标 | 允许退化 |
|---|---:|
| `load_scenario()`中位耗时 | ≤15% |
| `reset()`中位耗时 | ≤10% |
| `legal_actions()` P95 | ≤20% |
| 启发式完整求解耗时 | ≤20% |
| makespan、状态和动作语义 | 0变化 |

墙钟测试必须输出原始样本、中位数、P95、Python版本和机器信息。单次运行不能作为性能
结论。若超过门槛，应先分析热点；不得通过放宽候选动作、约束或路径检查换取性能。

## 15. 算法评估分支集成验收

环境第二阶段完成后，在临时集成分支验证至少：

```powershell
deck-rl solve --algorithm heuristic ...
deck-rl solve --algorithm beam ...
deck-rl solve --algorithm lns ...
```

要求：

- 三种算法读取同一场景指纹；
- 无需修改算法实现即可使用重构后的环境；
- 输出仍符合统一schedule和solver-result协议；
- `export-vis` 能显示三种结果；
- 环境分支不感知算法评估的批次、重复次数和统计字段；
- 合并冲突只能发生在最小入口注册处，不应发生在环境内核。

该集成验证可以在两个分支各自完成后执行，不作为环境分支日常开发的阻塞前置条件。

## 16. 自动化验收命令

执行者应在最终报告中逐项给出命令、退出码和结果摘要：

```powershell
$env:PYTHONPATH='src'

python -m compileall -q src/deck_rl
node --check visualization/app.js
pytest -q

deck-rl validate-config --config configs/ford_one_stop.yaml
deck-rl validate-config --config tests/fixtures/configs/phase2/ford_v2_equivalent.yaml
deck-rl inspect-config --config tests/fixtures/configs/phase2/generic_tasks_v2.yaml --json
deck-rl preview-config --config tests/fixtures/configs/phase2/renamed_five_zones_v2.yaml `
  --output visualization/phase2-preview.js

deck-rl solve --algorithm heuristic --fixed-scenario `
  --config tests/fixtures/configs/phase2/ford_v2_equivalent.yaml `
  --output output/phase2/ford_v2_heuristic.json

deck-rl export-vis `
  --config tests/fixtures/configs/phase2/ford_v2_equivalent.yaml `
  --schedule output/phase2/ford_v2_heuristic.json `
  --output visualization/phase2-data.js
```

如CLI安装入口不可用，可使用 `python -m deck_rl.cli` 等价执行。

## 17. 提交策略

建议按以下逻辑提交，保证每个提交都可测试、可回滚：

1. `test: capture phase-one behavior and performance baselines`
2. `refactor: split resolved scenario configuration models`
3. `feat: add schema-v2 semantic zones and task rules`
4. `refactor: extract termination and event services`
5. `refactor: extract constraints and action catalog`
6. `refactor: extract transition and runtime state services`
7. `feat: add versioned observation schema v2`
8. `feat: add config validation inspection and preview commands`
9. `test: add phase-two acceptance and performance gates`
10. `docs: document schema-v2 migration and architecture`

禁止把行为修复、模块移动、格式化和黄金快照更新混在同一个提交中。

## 18. 最终交付物

至少应包含：

- 拆分后的配置模型和运行时服务；
- V1与V2配置loader；
- V1配置到内部语义模型的适配器；
- fixed/linear/lookup任务时长规则；
- 区域角色和任务角色；
- Observation V1兼容器与V2编码器；
- 配置validate/inspect/preview命令；
- 有效和无效Phase 2配置夹具；
- 行为差分测试、架构测试和性能基准；
- V2配置迁移文档；
- 最终验收报告 `docs/environment_refactor_phase2_acceptance_report.md`。

## 19. 完成定义

只有以下条件全部满足，第二阶段才能标记完成：

- [ ] 从指定Phase 1提交创建独立分支/worktree；
- [ ] 开发前保存三条行为基线和性能基准；
- [ ] V1配置与全部公共导入保持兼容；
- [ ] V2区域、任务和飞机属性由显式语义驱动；
- [ ] 固定、线性、查表时长规则均已实现并验证；
- [ ] `DeckOperationEnv` 已变为稳定协调门面；
- [ ] 事件、约束、动作、转移和终止职责具有独立模块与测试；
- [ ] Observation V1旧检查点兼容；
- [ ] Observation V2不依赖具体业务名称；
- [ ] validate/inspect/preview命令可用；
- [ ] 有效配置矩阵全部通过完整流水线；
- [ ] 无效配置矩阵返回结构化路径和错误码；
- [ ] 当前52项基线测试及新增测试全部通过；
- [ ] V1黄金快照和场景指纹未变化；
- [ ] 三条行为轨迹逐步一致；
- [ ] 性能退化未超过门槛；
- [ ] Python编译和前端JavaScript语法检查通过；
- [ ] 工作区干净，提交按职责拆分；
- [ ] 最终验收报告列出所有命令、结果、偏差和已知限制。

若任一兼容、行为或性能门槛未满足，执行者必须把该项标记为未通过，并继续修复或明确
请求用户批准变更范围；不得以“主体功能可用”代替验收。

## 20. 交给执行Codex的起始指令

可将以下文字与本文档路径一起发送给另一个工作树中的Codex：

> 以 `7594b773f9a95c38bcb4958e12179cd350fed2f4` 为唯一基线，严格按照
> `docs/environment_refactor_phase2_implementation_acceptance.md` 实施环境改造第二阶段。
> 先完成P2.0行为和性能基线，不要直接拆环境。每完成一个里程碑运行对应门禁测试并
> 提交；不得修改算法评估逻辑，不得更新V1黄金快照掩盖差异。持续执行直到第19节全部
> 验收项完成，最后生成Phase 2验收报告。
