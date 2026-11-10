# 统一算法评测协议


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

`deck-rl benchmark` 用同一批已物化场景比较规则启发式、Masked PPO、Safe Beam Search、Relation-guided LNS，以及通过 Solver Registry 注册的扩展算法。

## 排序目标

单场景使用共享字典序目标：

1. 完整可行解优先于失败、死锁或未完成解；
2. 双方均完整时，`makespan_min` 更小者优先；
3. 双方均失败时视为同质量，不用最大场景时间或任意罚分伪造优劣。

汇总排名先比较完成场景数，再比较仅在完成样本上计算的平均 `makespan`。运行时间与工作量单独报告，不进入方案选优。

## 配对与预算

- 每个 case 只生成一次场景；所有算法得到相同 `ScenarioConfig`、环境种子和 `scenario_fingerprint`。
- `--max-env-steps` 是每次 solver run 的共享显式环境转移上限。由 Beam/LNS 创建的所有 fork 共用同一计数器，因此分支搜索、补全 rollout、前缀回放和修复都会消耗预算。
- `candidate_actions()` 内部的停车前瞻与运动规划探测目前不计入显式转移预算。因此评测同时保留 `solver.solve` 墙钟时间和各算法原始工作量，不能把转移数解释为完整 CPU 成本。
- 求解器构造与检查点加载在计时区间之外，避免磁盘缓存污染逐场景求解时间。

## 运行

三场景烟雾基线：

```powershell
$env:PYTHONPATH='src'
python -m deck_rl.cli benchmark `
  --episodes 3 `
  --recovery-counts 3 4 5 `
  --seed-base 860000 `
  --max-env-steps 500 `
  --beam-width 2 `
  --branch-width 2 `
  --max-expansions 16 `
  --lns-iterations 1 `
  --neighborhoods 2 `
  --alternatives 1 `
  --output-dir output/benchmarks/algorithm_baseline_v1
```

算法专属参数可重复指定：

```powershell
--solver-option lns.checkpoint=output/checkpoints/relation_lns_rank_smoke.pt
--solver-option beam.max-expansions=32
```

正式 lockbox 评测应选用未参与开发或调参的新 seed 区间，样本数取 3 的倍数，并分别报告 3/4/5 架回收机的分层指标。当前三场景命令只用于验证评测链路和建立工程基线，不支持统计显著性结论。

## 产物

输出目录包含：

- `evaluation.json`：版本化评测契约、配置/检查点哈希、逐运行结果、汇总排名和相对规则基线的配对结果；
- `runs.csv`：逐运行扁平指标；
- `report.md`：人工审阅报告；
- `scenarios/`：逐 case 场景清单；
- `schedules/`：逐 case、逐算法的完整求解器输出。

成功必须是 `status=complete` 且存在 `makespan_min`。`deadlock`、环境最大时间、共享预算耗尽、solver 步数上限、无候选动作和异常会分别分类；失败运行的局部仿真时间不会混入 `makespan` 均值。

## 可视化审查

把评测报告及其配对场景、算法排程导出到现有推演界面：

```powershell
$env:PYTHONPATH='src'
python -m deck_rl.cli export-benchmark-vis `
  --config configs/ford_one_stop.yaml `
  --evaluation output/benchmarks/algorithm_baseline_v1/evaluation.json `
  --output visualization/data.js

python -m http.server 8765 --bind 127.0.0.1 --directory visualization
```

打开 `http://127.0.0.1:8765/index.html` 后，可按场景和算法切换。界面同时展示同场景四算法的完成状态、`makespan`、相对 Heuristic 差值、墙钟耗时、环境步、飞机调运距离与预算状态；URL 中的 `case` 和 `algorithm` 参数可用于固定审查视图。调运距离只累计 `recovery_taxi`、`relocate` 和 `launch_taxi_and_takeoff` 三类飞机运动；旧排程中的 `transfer` 如存在，仅按“保障车调度”展示，绝不驱动飞机位置。导出器会逐层校验报告、场景和排程的 `scenario_fingerprint`，避免把不同场景的方案放在同一对比表中。
