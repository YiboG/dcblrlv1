# static-deck-solver 导入来源

- 导入日期：2026-11-24（Asia/Shanghai）
- 原始文件：`static-deck-solver.zip`
- SHA256：`7C4F1E1B54414A55C15935F0D9CF25E6F11B175DEC67C153613A82AF953ACEAF`
- 13 架示例 SHA256：`D0DB9686568455CB269EA68C69E79776B8566937C85F9F7F29D7BFD0886CC3A1`

本目录保存压缩包原始 README、ACCEPTANCE、运行脚本和示例输入，作为对齐分支的来源证据。压缩包与主线发生显式语义冲突时以压缩包为准；压缩包内部冲突按代码和 ACCEPTANCE 优先于 README 处理。因此 13 架作为待复核的已通过能力，15 架 `packed_forward` 仍按实验能力处理。

导入到源码树的原始文件：

- `src/deck_rl_v2/static_deck.py`
- `src/deck_rl_v2/batch_audit.py`
- `src/deck_rl_v2/rl/static_env.py`
- `src/deck_rl_v2/rl/static_policy.py`
- `src/deck_rl_v2/rl/train_static.py`
- `src/deck_rl_v2/rl/train_static_v2.py`
- `src/deck_rl_v2/rl/dagger_static.py`

后续集成提交可以修改这些文件，但不得改写本目录保存的原始证据副本。
