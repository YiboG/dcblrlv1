# static-deck-solver v2 增量接入验收

日期：2026-11-24（Asia/Shanghai）

分支：`codex/static-deck-solver-align`

来源压缩包 SHA256：`8D9B9C6E6017CE635C444C3851808D2D998AFCBF2BA68A940C56444240AA9B76`

## 实现范围

- 路径目录缓存键使用输入内容的稳定 SHA-256，不使用进程随机化的内置 `hash()`。
- 缓存写入采用同目录临时文件、刷新、`fsync` 和原子替换；缓存格式为 JSON，不反序列化 pickle。
- 缓存版本、输入身份和轨迹字段在加载时验证；损坏或不匹配时重新构建。
- 机体缓冲轮廓按完整机型几何、位姿、翼态和半径缓存，不混用同名不同轮廓。
- 查询支配缓存只复用已成功路线到障碍子集；`None`、`NO_PATH` 或预算失败不向障碍超集传播。
- `packed_forward` 在固定路径目录构建后注入虚拟自由位姿，避免自由位×机型×跑道扩大目录。
- `train_static_v2 --packed` 与 `dagger_static --packed` 真正使用同一前挤位姿格，训练停放只选虚拟位且东端优先。
- DAgger 使用成功轨迹逐步的归一化子树节点余量作为价值目标，价值损失保持可微。
- 保留 `static_deck_v1` / `static_deck_rl_v1` 稳定身份、显式检查点、严格 schema、学习评分失败关闭和现行用户显示名称。

## 缓存冷／热实跑

命令入口：`.bawooha-docs/experiments/static-deck-solver-align/artifacts/run_alignment.py`

参数：单机、`static_deck_v1`、求解预算 120 秒、随机种子 7；冷、热运行使用两个独立 Python 进程和同一 `STATIC_DECK_CACHE`。

| 运行 | 缓存 | 结果 | Cmax/min | 墙钟/s |
| --- | --- | --- | ---: | ---: |
| cold | 未命中并原子写入 | PASS | 83.3671743818 | 82.1282 |
| hot | 命中 | PASS | 83.3671743818 | 19.2184 |

热缓存墙钟约为冷缓存的 23.4%，即约 4.27 倍提速；两次计划指标和算法身份完全一致。

运行摘要：

- `runs/cold/summary.json`
- `runs/hot/summary.json`
- `cache/catalog-v1-*.json`

## 测试

- `python -m pytest -q tests/test_static_chain_rl.py tests/test_static_free.py`
  - `13 passed in 2.92s`
- `python -m pytest -q tests/test_static_chain_rl.py tests/test_static_free.py tests/test_v2_pipeline.py tests/test_v2_mission.py tests/test_v2_gui.py`
  - `29 passed in 30.96s`
- `.bawooha-docs/experiments/four-stage-end-to-end-rl/artifacts/run_acceptance.ps1 -WithRegression`
  - `153 passed in 191.91s`
- `train_static_v2 --help`、`dagger_static --help`
  - 均成功显示 `--packed`

失败：0。跳过：0。

## 未执行与边界

- 压缩包不含训练完成的策略文件，因此未声称本版 RL 对精确求解优于启发式。
- 未重新执行 12/13/15 架长时全谱求解；本次以单机冷/热一致性、前挤位姿专项测试和现有回归验证集成正确性。
- 前挤强化学习训练和正式 DAgger 数据集尚未运行；只验证入口、场景构造、代价标签和梯度链。
- 缓存只证明相同版本和输入下固定路径目录可复用；动态障碍仍在执行状态重新检查。


## 迁移说明

本页整合原报告 `.bawooha-docs/test/static-deck-solver-v2-update/ACCEPTANCE.md`。原始材料见[同级 artifacts](artifacts/)；原报告中的运行状态为历史结果。本次整理未重跑实验。复现前需核对历史脚本中的目录和源码版本。
