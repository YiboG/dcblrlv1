# Versioned Experiment Case Manifest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add backward-compatible split/family/replicate identities to evaluation cases and enforce requested/materialized seed and fingerprint isolation for formal experiments.

**Architecture:** Extend `EvaluationCase` with metadata and a deterministic `case_uid`. A new `experiment.py` validates case collections and materialized manifests without importing the evaluator; `evaluation.py` calls the validators and persists identities. Named scale suites support N replicates per scale.

**Tech Stack:** Python 3.10 via `py`, dataclasses, pytest, existing evaluation/report contracts.

## Global Constraints

- Legacy defaults remain `split=unspecified`, `scenario_family=default`, `replicate_index=0`; existing positional constructors and benchmarks keep working.
- Formal splits are `train/validation/test/lockbox`; one evaluation run contains one split.
- A requested key is `(scenario_family, seed, recovery_count, initial_count, launch_count)`; a materialized fingerprint key is `(scenario_family, scenario_fingerprint)`.
- Formal fixed-scenario repeats are rejected as non-independent; legacy unspecified smoke remains allowed.
- Additive report fields do not change `EVALUATION_SCHEMA_VERSION`; old report loading retains defaults.
- No long training and no commits.

---

### Task 1: Case Identity and Replicable Suites

**Files:**
- Modify: `src/deck_rl/ppo.py`, `src/deck_rl/experiment_suites.py`, `src/deck_rl/cli.py`
- Test: `tests/test_experiment_suites.py`, `tests/test_training_protocol.py`

**Interfaces:**
- `EvaluationCase(..., split='unspecified', scenario_family='default', replicate_index=0)` and `case_uid: str`.
- `balanced_evaluation_cases(..., split='unspecified', scenario_family='default')`.
- `deck_scale_evaluation_cases(..., repeats_per_scale=1, split='unspecified', scenario_family='deck_scale_10_to_30')`.
- CLI benchmark: `--replicates-per-scale`, `--split`, `--scenario-family`.

- [ ] Write tests for deterministic `case_uid`, default compatibility, replicate counts/seeds/indices and invalid replicate values.
- [ ] Run tests and verify failures occur because metadata and replicate support do not exist.
- [ ] Implement the fields, validation and suite generation while preserving defaults.
- [ ] Run targeted tests until green.

### Task 2: Requested and Materialized Collision Validation

**Files:**
- Create: `src/deck_rl/experiment.py`
- Modify: `src/deck_rl/evaluation.py`
- Test: `tests/test_experiment_contract.py`, `tests/test_evaluation.py`

**Interfaces:**
- `validate_case_collections(collections: Mapping[str, Sequence[EvaluationCase]], *, fixed_scenario: bool = False) -> None`.
- `validate_materialized_manifests(manifests: Mapping[str, Sequence[Mapping[str, Any]]]) -> None`.

- [ ] Write failing tests for duplicate case_uid, requested collisions across splits, materialized seed/fingerprint collisions, mixed-split runs and formal fixed-scenario repeats.
- [ ] Verify RED with `py -m pytest tests/test_experiment_contract.py -q`.
- [ ] Implement pure validators and invoke them at the start/end of `evaluate_algorithms`.
- [ ] Persist `case_uid/split/scenario_family/replicate_index` in case rows, EvaluationRun, JSON and CSV; preserve them on report reload.
- [ ] Add protocol `case_manifest_schema_version=1` and verify targeted tests plus report round-trip.

### Task 3: Regression, Review and Audit

- [ ] Run `py -m pytest -q`; expected count is baseline plus all new contract tests.
- [ ] Run one small formal benchmark with explicit test metadata and two replicated cases; verify independent JSON/CSV identities.
- [ ] Request read-only review for split isolation, cache/hash compatibility, report backward compatibility and accidental changes to scenario generation.
- [ ] Update `docs/baseline_audit.md` and `docs/research/evaluation_capability_audit.md` with evidence and remaining lockbox-access-ledger work.
