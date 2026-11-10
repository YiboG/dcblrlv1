# Phase 0 Trusted Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Import the approved `dcbl2` skeleton into `dcblrlv1` without modifying the source project, then prove that tests, the deterministic heuristic episode, and a minimal PPO training chain run reproducibly.

**Architecture:** Preserve the existing event-driven environment and plugin boundaries during import. Phase 0 adds provenance and observed baseline evidence only; algorithm corrections are handled by separate failing-test-driven plans after the audit.

**Tech Stack:** Windows Git Bash, Python 3.10 via `py`, pytest, NumPy, PyYAML, PyTorch >=2.2, existing `deck_rl` package.

## Global Constraints

- Work only in `D:\project\dcblrlv1`; treat `D:\project\dcbl2` and `E:\nutstore\kuaipan\硕士生\李蒙召` as read-only.
- Invoke Python through `py`; do not use the bare `python` command.
- Use Python 3.10 because it is installed and satisfies `requires-python >=3.10`; do not use the installed Python 3.14 for this baseline.
- Do not run long training. The only training permitted here is the one-update smoke command in Task 4.
- Do not claim PPO superiority, dynamic-path capability, or global optimality from Phase 0 outputs.
- Do not manually search the web for literature; use `py D:\research\lit\lit.py ...` when literature work begins.
- Do not initialize Git, commit, or push unless the user explicitly requests it.
- Any delegated task must follow `docs/superpowers/delegation-protocol.md`; do not misreport the executing model.
- If a verification fails, invoke `systematic-debugging`; reproduce and diagnose before editing. New fixes follow `test-driven-development`.

---

### Task 1: Imported Skeleton with Provenance

**Files:**
- Create: `src/`, `configs/`, `tests/`, `visualization/`, `需求文档与建模/` by copying from `D:\project\dcbl2`
- Create: `docs/provenance.md`
- Copy: `README.md`, `pyproject.toml`, `.gitignore`, `start_visualization.ps1`, `启动可视化界面.bat`, `航母甲板布列与联合调度算法项目报告_修订版.md`
- Exclude: source `output/`, `tmp/`, caches, agent configuration, ZIP snapshots and DOCX conversions

**Interfaces:**
- Consumes: read-only files under `D:\project\dcbl2`.
- Produces: an import whose `src`, `configs`, and `tests` trees initially match the source byte-for-byte.

- [ ] **Step 1: Verify the destination has no previously imported code**

Run from `D:\project\dcblrlv1`:

```bash
find . -maxdepth 2 -type f -print | sort
```

Expected: only planning/documentation files are present; no pre-existing `src`, `configs`, or `tests` content is overwritten.

- [ ] **Step 2: Copy only the approved assets**

```bash
set -euo pipefail
SRC=/d/project/dcbl2
DST=/d/project/dcblrlv1
for path in src configs tests docs visualization "需求文档与建模"; do
  mkdir -p "$DST/$path"
  cp -a "$SRC/$path/." "$DST/$path/"
done
for path in README.md pyproject.toml .gitignore start_visualization.ps1 "启动可视化界面.bat" "航母甲板布列与联合调度算法项目报告_修订版.md"; do
  cp -a "$SRC/$path" "$DST/$path"
done
```

Expected: exit code 0 and no writes under `SRC`.

- [ ] **Step 3: Verify imported code and configuration match the source**

```bash
diff -qr /d/project/dcbl2/src /d/project/dcblrlv1/src
diff -qr /d/project/dcbl2/configs /d/project/dcblrlv1/configs
diff -qr /d/project/dcbl2/tests /d/project/dcblrlv1/tests
```

Expected: all three commands produce no output and exit 0.

- [ ] **Step 4: Record provenance**

Create `docs/provenance.md` with:

```markdown
# Baseline Provenance

- Import date: 2026-10-26.
- Source: `D:\project\dcbl2`.
- Destination: `D:\project\dcblrlv1`.
- Imported: `src`, `configs`, `tests`, `docs`, `visualization`, `需求文档与建模`, the root README, package metadata, visualization launcher and Markdown project report.
- Excluded: historical outputs, caches, temporary files, agent-specific configuration, ZIP snapshots and generated DOCX files.
- Initial verification: `diff -qr` reported no differences for imported `src`, `configs`, and `tests`.
- The source directory is not a Git repository; provenance therefore uses paths and file comparison rather than a source commit hash.
- Historical result files were not imported and are not treated as reproduced evidence.
```

---

### Task 2: Isolated Python Environment and Full Test Baseline

**Files:**
- Modify: `.gitignore`
- Create: `.venv/` (local, ignored)
- Create: `output/baseline/pytest.txt`

**Interfaces:**
- Consumes: imported `pyproject.toml` and `tests/`.
- Produces: a reproducible test command and verbatim observed test result.

- [ ] **Step 1: Ignore local environments and generated outputs**

Replace `.gitignore` with:

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.docx_qa/
tmp/
.venv/
output/
```

- [ ] **Step 2: Create and verify the Python 3.10 environment**

Run from `D:\project\dcblrlv1`:

```bash
py -3.10 -m venv .venv
source .venv/Scripts/activate
py -c "import sys; print(sys.executable); assert sys.version_info[:2] == (3, 10); assert 'dcblrlv1' in sys.prefix"
```

Expected: the executable is inside `D:\project\dcblrlv1\.venv`, and the command exits 0.

- [ ] **Step 3: Install the project and test dependency**

```bash
source .venv/Scripts/activate
py -m pip install -e . pytest
```

Expected: pip exits 0. Record actual installed versions with:

```bash
source .venv/Scripts/activate
py -c "import sys, numpy, yaml, torch, pytest; print({'python': sys.version.split()[0], 'numpy': numpy.__version__, 'pyyaml': yaml.__version__, 'torch': torch.__version__, 'pytest': pytest.__version__})"
```

- [ ] **Step 4: Run every imported test**

```bash
set -o pipefail
source .venv/Scripts/activate
mkdir -p output/baseline
py -m pytest -q | tee output/baseline/pytest.txt
```

Expected: exit code 0 and a final pytest summary showing no failures. Record the actual collected/passed count; do not assume the historical count of 29.

If the command fails, stop this task and invoke `systematic-debugging`. Do not change tests merely to obtain a green result.

---

### Task 3: Deterministic Fixed-Scenario Heuristic Baseline

**Files:**
- Create: `output/baseline/heuristic_run_1.json`
- Create: `output/baseline/heuristic_run_2.json`
- Create: `output/baseline/heuristic_run_1.scenario.json`
- Create: `output/baseline/heuristic_run_2.scenario.json`
- Create: `output/baseline/heuristic.txt`

**Interfaces:**
- Consumes: `deck_rl.cli simulate`, `configs/ford_one_stop.yaml`, seed `0`, and the fixed scenario.
- Produces: two independent schedule/scenario pairs that must be byte-identical and complete successfully.

- [ ] **Step 1: Run the fixed scenario twice**

```bash
set -euo pipefail
source .venv/Scripts/activate
py -m deck_rl.cli simulate --policy heuristic --fixed-scenario --seed 0 --output output/baseline/heuristic_run_1.json --scenario-output output/baseline/heuristic_run_1.scenario.json
py -m deck_rl.cli simulate --policy heuristic --fixed-scenario --seed 0 --output output/baseline/heuristic_run_2.json --scenario-output output/baseline/heuristic_run_2.scenario.json
```

Expected: each command prints `"status": "complete"` and exits 0. Do not treat the documented historical makespan as passed evidence until these outputs are inspected.

- [ ] **Step 2: Verify deterministic outputs**

```bash
cmp -s output/baseline/heuristic_run_1.json output/baseline/heuristic_run_2.json
cmp -s output/baseline/heuristic_run_1.scenario.json output/baseline/heuristic_run_2.scenario.json
```

Expected: both commands exit 0. If either exits 1, run `diff -u` on that pair and diagnose the source of nondeterminism before continuing.

- [ ] **Step 3: Assert successful completion and capture the observed summary**

```bash
source .venv/Scripts/activate
py -c "import json; from pathlib import Path; d=json.loads(Path('output/baseline/heuristic_run_1.json').read_text(encoding='utf-8')); assert d['status'] == 'complete'; assert d['makespan_min'] is not None; assert d['scenario_fingerprint']; print(json.dumps({k: d[k] for k in ('scenario','scenario_fingerprint','status','makespan_min','deadlock_reason')}, ensure_ascii=False, indent=2))" | tee output/baseline/heuristic.txt
```

Expected: exit code 0 with `status=complete`, a numeric `makespan_min`, a nonempty fingerprint and `deadlock_reason=null`.

---

### Task 4: Minimal PPO Training-Chain Smoke Test

**Files:**
- Create: `output/baseline/ppo_smoke_last.pt`
- Create when validation finds a success-preserving checkpoint: `output/baseline/ppo_smoke_best.pt`
- Create: `output/baseline/ppo_smoke_history.jsonl`
- Create: `output/baseline/ppo_smoke_report.json`
- Create: `output/baseline/ppo_smoke_bc.pt`
- Create: `output/baseline/ppo_smoke.txt`

**Interfaces:**
- Consumes: `deck_rl.cli train`, the fixed scenario, CPU device, one behavior-cloning episode and one PPO update.
- Produces: loadable checkpoint artifacts and a report. This verifies plumbing only, not policy quality.

- [ ] **Step 1: Run the bounded smoke command**

```bash
set -o pipefail
source .venv/Scripts/activate
py -m deck_rl.cli train --updates 1 --episodes-per-update 1 --epochs 1 --minibatch-size 16 --hidden-dim 32 --bc-episodes 1 --bc-epochs 1 --bc-max-samples 16 --validation-episodes 1 --test-episodes 1 --validation-interval 1 --curriculum-counts 3 --fixed-scenario --device cpu --seed 0 --checkpoint output/baseline/ppo_smoke_best.pt --last-checkpoint output/baseline/ppo_smoke_last.pt --history output/baseline/ppo_smoke_history.jsonl --report output/baseline/ppo_smoke_report.json --bc-cache output/baseline/ppo_smoke_bc.pt | tee output/baseline/ppo_smoke.txt
```

Expected: exit code 0. The one-case validation/test report is not a statistically meaningful algorithm comparison.

- [ ] **Step 2: Verify artifacts and reload the selected checkpoint**

```bash
source .venv/Scripts/activate
py -c "import json; from pathlib import Path; from deck_rl.policy import load_policy; report=json.loads(Path('output/baseline/ppo_smoke_report.json').read_text(encoding='utf-8')); selected=report['selected_checkpoint']; assert Path(selected).is_file(); policy=load_policy(selected, device='cpu'); assert policy is not None; assert Path('output/baseline/ppo_smoke_history.jsonl').read_text(encoding='utf-8').strip(); print({'selected_checkpoint': selected, 'reload': 'ok', 'verdict': report['verdict']})"
```

Expected: exit code 0 and `reload: ok`. Print the verdict but do not interpret it as evidence of superiority.

---

### Task 5: Baseline Audit and Next Correction Gate

**Files:**
- Create: `docs/baseline_audit.md`

**Interfaces:**
- Consumes: verbatim artifacts from Tasks 1–4.
- Produces: an evidence-based decision on the first correction task.

- [ ] **Step 1: Write the audit from observed outputs**

Create `docs/baseline_audit.md` containing these sections and the actual observed values:

```markdown
# Phase 0 Baseline Audit

## Import verification
List the three `diff -qr` commands and whether each exited 0.

## Environment
Record the exact Python, NumPy, PyYAML, PyTorch and pytest versions printed in Task 2.

## Tests
Quote the final pytest summary and identify the output log path. If tests failed, link the failure diagnosis instead of claiming success.

## Deterministic heuristic baseline
Record scenario fingerprint, status, makespan, deadlock reason, and whether both schedule/scenario pairs were byte-identical. Compare the observed makespan with the historical README value only as a documentation consistency check.

## PPO smoke
Record artifact reload status and the exact one-case verdict, explicitly labeled as a plumbing check rather than a performance result.

## Verified risks and next task
Separate reproduced failures from static code-review risks. Select only a reproduced correctness failure or a static risk with a concrete failing characterization test as the next implementation task.
```

- [ ] **Step 2: Run the final regression**

```bash
set -euo pipefail
source .venv/Scripts/activate
py -m pytest -q
cmp -s output/baseline/heuristic_run_1.json output/baseline/heuristic_run_2.json
```

Expected: tests exit 0 and the deterministic schedule comparison exits 0.

- [ ] **Step 3: Apply the phase gate**

Proceed to a new correction plan only when the audit distinguishes verified evidence from historical claims. Do not begin literature expansion, new RL architecture, or long training in Phase 0. If a correctness failure was reproduced, its correction plan must name the failing test, root cause, minimal files, regression command and expected result.
