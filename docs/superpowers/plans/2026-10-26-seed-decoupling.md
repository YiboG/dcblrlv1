# Training/Scenario Seed Decoupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow algorithm/training seeds to vary without changing train/validation/test scenario seeds, while preserving legacy behavior by default and reusing behavior-cloning demonstrations for identical scenario distributions.

**Architecture:** Add `scenario_seed_offset` to `PPOTrainer`; `None` falls back to `seed` for backward compatibility. Training and BC scenario generation use this offset. The CLI fixes it independently of `--seed` and records both values.

**Tech Stack:** Python 3.10 via `py`, pytest, existing PPO and CLI.

## Global Constraints

- Modify only `src/deck_rl/ppo.py`, `src/deck_rl/cli.py`, and `tests/test_training_protocol.py` for this task.
- Default construction `PPOTrainer(seed=N)` preserves old scenario seeds.
- `EvaluationCase` semantics and the previous four-parameter factory fix remain intact.
- No long training; only unit tests and at most two one-update CLI smoke runs.
- No commits or pushes.

---

### Task 1: Independent Scenario Seed Offset

**Files:**
- Modify: `src/deck_rl/ppo.py`
- Modify: `src/deck_rl/cli.py`
- Test: `tests/test_training_protocol.py`

**Interfaces:**
- New optional constructor argument: `scenario_seed_offset: int | None = None`.
- Effective offset: `seed if scenario_seed_offset is None else int(scenario_seed_offset)`.
- New CLI: `--scenario-seed-offset` (int, default `0`).

- [ ] **Step 1: Add failing tests**

Add tests proving: (a) two trainers with different `seed` but the same offset generate identical training episode scenario seeds; (b) BC cache written by one training seed is reused by another with the same scenario offset, without calling the factory again; (c) default `None` preserves legacy `seed + seed_base` behavior. Use `max_episode_steps=1` and real template environments to keep tests short.

- [ ] **Step 2: Verify RED**

Run `py -m pytest tests/test_training_protocol.py -q`. Expected: new tests fail because the constructor argument and independent seed behavior do not exist; existing tests remain valid.

- [ ] **Step 3: Implement the trainer change**

Store the effective offset in `__init__`. In `behavior_clone` and `train`, replace only scenario-seed uses of `self.seed` with `self.scenario_seed_offset`. Keep `self.seed` for NumPy/PPO randomness and metadata where appropriate. Upgrade BC cache metadata to version 2 and use the scenario offset rather than the training seed so identical expert scenarios can be reused across training seeds.

- [ ] **Step 4: Implement the CLI change**

Add `--scenario-seed-offset` (default 0), pass it to both PPOTrainer constructions, and use it for validation/test `balanced_evaluation_cases(..., seed_offset=...)`. Keep `args.seed` for Torch and trainer randomness. In the report protocol, preserve `seed_offset` as the scenario offset for compatibility and add `training_seed` explicitly.

- [ ] **Step 5: Verify targeted and full tests**

Run `py -m pytest tests/test_training_protocol.py -q`, then `py -m pytest -q`. Expected: all tests pass, count increases by the three new tests.

- [ ] **Step 6: Verify CLI seed behavior with bounded smoke**

Run two one-update, one-episode, generated-scenario smoke trainings with `--seed 0` and `--seed 1`, the same `--scenario-seed-offset 0`, and all other parameters equal. Confirm reports record the requested training seeds and that validation/test baseline makespans are identical. These are plumbing checks, not policy comparisons.

- [ ] **Step 7: Update audit and review**

Record RED/GREEN evidence, exact test counts, smoke comparison, backward-compatibility semantics, and any review findings in `docs/baseline_audit.md` and `docs/research/evaluation_capability_audit.md`.
