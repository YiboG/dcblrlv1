# 文献检索清单与覆盖限制

检索日期：2026-10-26  
项目：`D:\project\dcblrlv1`  
工具：`py "D:/research/lit/lit.py"`  
完整日志：`search_20261026.log`

## 检索式与结果

所有检索均使用 `--source all --limit 30 --year-from 2021 --year-to 2026 --sort year`，输出到本目录。

| 文件 | 检索式 | 去重后条目 |
|---|---|---:|
| `scheduling.csv` | `graph reinforcement learning job shop scheduling` | 68 |
| `dynamic_path.csv` | `deep reinforcement learning dynamic path planning` | 44 |
| `mapf.csv` | `multi-agent pathfinding reinforcement learning` | 75 |
| `safe_motion.csv` | `safe reinforcement learning motion planning` | 67 |
| `rl_lns.csv` | `reinforcement learning large neighborhood search scheduling` | 47 |

输入合计 301 条，跨文件去重后 238 条，保存为 `merged.csv`；BibTeX 为 `refs.bib`。

## 实际数据源覆盖

- arXiv：五个检索式均返回结果。
- Semantic Scholar：五个检索式均发生连接/重试失败，未获得 S2 结果。工具提示未配置 API key 时容易限流，但本次具体错误还包括 ConnectionRefusedError/ConnectError，不能简单写成只有 429。
- OpenAlex：`mapf`、`safe_motion`、`rl_lns` 返回结果；`scheduling` 和 `dynamic_path` 在翻页时出现 401 Unauthorized，结果仅包含已成功获取的部分。

后台命令最终退出 0 只表示批处理完成，不表示三个数据源全部成功。当前结果不能声称是三源完整覆盖，也不能据此直接宣称全球 SOTA。

## 合并问题与处理

原 `lit.py merge` 在排序时将 pandas 缺失值 `NaN` 与字符串被引数比较，触发 `TypeError`。本次保留原始 CSV 和全局工具不变，仅对内存副本执行：缺失/无效 `citations`、`year` 置 0，有效值转整数；然后调用原工具的 `dedupe` 和 `write_csv`，得到 `merged.csv`。合并后统计可正常运行。

## 年份与开放获取概况

- 2021：34 条
- 2022：30 条
- 2023：37 条
- 2024：50 条
- 2025：45 条
- 2026：42 条
- 工具估计具有开放获取链接或 arXiv ID 的条目约 213/238；这不是成功下载数。

## 筛选声明

关键词检索包含无关结果，标题命中不等于纳入证据。后续证据矩阵分为“摘要筛选”和“全文核查”两级；未全文核查的条目不得用于支持具体状态、动作、约束、代码可用性或 SOTA 结论。

## 经典基线补充检索

同日使用 `--source all --limit 10 --sort citations`、不限起始年份，补充 `foundation_l2d.csv`、`foundation_primal.csv`、`foundation_sipp.csv`、`foundation_cbs.csv`、`foundation_ecbs.csv`、`foundation_dubins.csv`、`foundation_reeds_shepp.csv`，共 86 条。S2 仍全部连接失败；OpenAlex 和 arXiv 返回结果。日志：`foundation_search_20261026.log`。

近年与经典输入合计 387 条，统一去重后 295 条，保存为 `all.csv` 和 `refs_all.bib`。已选出 10 篇基线论文组成 `foundation_selected.csv`：L2D、PRIMAL、PRIMAL₂、SIPP、Anytime SIPP、Kinodynamic SIPP、CBS、EECBS、Dubins 和 Reeds–Shepp。工具预览其中 7 篇具有可尝试下载链接；SIPP 原始/Anytime 和 Dubins 原始论文暂未由工具给出可下载地址，这不等于论文不存在或无法通过其他授权渠道获取。

## 下载与全文核查资产

- `foundation_selected.csv`：实际成功下载 7/7 个可尝试条目，失败 0。
- `recent_path_selected.csv`：11 篇中 9 篇有可尝试链接，实际成功 9/9，失败 0；SCRIMP 和 COOP-SRL 未获得 PDF。
- `recent_scheduling_selected.csv`：13 篇均有可尝试链接，实际成功 13/13，失败 0。
- 累计成功下载 29 篇 PDF，全部位于本目录。
- 16 篇核心论文已提取带页码文本到 `text/*.json` 和 `text/*.txt`，用于 E2 全文核查；原始 PDF 保持不变。
