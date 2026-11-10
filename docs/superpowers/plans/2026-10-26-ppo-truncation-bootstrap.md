# PPO Nonterminal Bootstrap Correction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensure PPO uses the learned final-state value for time/step/stagnation truncations while reserving zero bootstrap for true terminal states and no-action deadlock outcomes.

**Architecture:** Keep the existing transition representation and PPO update unchanged. Pass one explicit scalar bootstrap value into `_compute_gae`; `_collect_episode` computes it from the final observation only when the episode is nonterminal and legal actions remain.

**Tech Stack:** Python 3.10 via `py`, PyTorch, pytest, existing `deck_rl` environment.

## Global Constraints

- Modify only `src/deck_rl/ppo.py` and `tests/test_training_protocol.py` for the implementation.
- Do not change reward scaling, gamma, GAE lambda, network weights, CLI arguments or evaluation semantics.
- Use `py` through the activated `.venv`; never use bare `python`.
- Follow TDD: new tests must fail on the unfixed code before implementation.
- Do not commit or push.
- Run the complete test suite and the bounded PPO smoke command after the targeted tests pass.

---

### Task 1: Explicit Final-State Bootstrap

**Files:**
- Modify: `tests/test_training_protocol.py`
- Modify: `src/deck_rl/ppo.py:460-521`

**Interfaces:**
- Consumes: existing `Transition`, `DeckOperationEnv`, `build_observation`, and `MaskedPPOPolicy.forward`.
- Produces: `_compute_gae(self, transitions: list[Transition], *, next_value: float) -> None`; `_collect_episode` always supplies the value explicitly.

- [ ] **Step 1: Add failing unit and integration tests**

Add `import torch` to `tests/test_training_protocol.py`. Change the existing terminal GAE call to:

```python
trainer._compute_gae(transitions, next_value=0.0)
```

Add these tests:

```python
def test_gae_bootstraps_nonterminal_truncation() -> None:
    trainer = _trainer()
    transitions = [Transition(None, 0, 0.0, 0.5, 1.0, False)]  # type: ignore[arg-type]

    trainer._compute_gae(transitions, next_value=2.0)

    assert transitions[0].advantage == pytest.approx(2.5)
    assert transitions[0].return_value == pytest.approx(3.0)


def test_gae_ignores_bootstrap_for_true_terminal() -> None:
    trainer = _trainer()
    transitions = [Transition(None, 0, 0.0, 0.5, 1.0, True)]  # type: ignore[arg-type]

    trainer._compute_gae(transitions, next_value=2.0)

    assert transitions[0].advantage == pytest.approx(0.5)
    assert transitions[0].return_value == pytest.approx(1.0)


def test_collect_episode_passes_final_value_for_step_limit_truncation(monkeypatch) -> None:
    trainer = _trainer()
    with torch.no_grad():
        for parameter in trainer.policy.value_head.parameters():
            parameter.zero_()
        trainer.policy.value_head[-1].bias.fill_(2.0)
    captured = {}

    def capture_gae(_transitions, next_value=0.0):
        captured["next_value"] = next_value

    monkeypatch.setattr(trainer, "_compute_gae", capture_gae)
    env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))

    transitions, _outcome, final_state = trainer._collect_episode(env, max_steps=1)

    assert transitions
    assert not final_state.done
    assert captured["next_value"] == pytest.approx(2.0)
```

- [ ] **Step 2: Run the tests against unfixed code and verify RED**

```bash
source .venv/Scripts/activate
py -m pytest tests/test_training_protocol.py -q
```

Expected: the new nonterminal tests fail because `_compute_gae` does not accept `next_value`; the integration test captures `0.0` instead of `2.0`. Existing unrelated tests must not be edited to hide the failures.

- [ ] **Step 3: Implement the minimal production change**

In `_collect_episode`, replace the terminal part beginning with `self._compute_gae(transitions)` through the existing `final_state = env.observe()` with:

```python
        final_state = env.observe()
        next_value = 0.0
        if transitions and not final_state.done:
            final_actions = env.candidate_actions()
            if final_actions:
                final_observation = build_observation(final_state, final_actions)
                with torch.no_grad():
                    _, value = self.policy(final_observation)
                next_value = float(value.item())
        self._compute_gae(transitions, next_value=next_value)
```

Keep the existing `EpisodeOutcome` construction and return unchanged. An empty final action catalog retains zero bootstrap because it represents a no-action deadlock outcome rather than a step/time truncation with a continuable state.

Change the GAE signature and initial value to:

```python
    def _compute_gae(self, transitions: list[Transition], *, next_value: float) -> None:
        """Compute generalized advantages and value targets on scaled rewards."""

        gae = 0.0
```

Do not add a second `next_value = 0.0`; the supplied argument is the initial reverse-recursion value. Keep the loop body unchanged.

- [ ] **Step 4: Run the targeted tests and verify GREEN**

```bash
source .venv/Scripts/activate
py -m pytest tests/test_training_protocol.py -q
```

Expected: all tests in the file pass, including the pre-existing terminal GAE and success-constraint tests.

- [ ] **Step 5: Run full regression**

```bash
source .venv/Scripts/activate
py -m pytest -q
```

Expected: all collected tests pass with zero failures. The expected count is the Phase 0 baseline 82 plus the three new tests, i.e. 85.

- [ ] **Step 6: Re-run the bounded training-chain verification**

Use the exact Phase 0 Task 4 command, changing only the output prefix from `ppo_smoke` to `ppo_bootstrap_smoke`. Expected: exit 0, selected checkpoint reloads successfully, and the report is explicitly treated as a one-case plumbing check rather than performance evidence.

- [ ] **Step 7: Update the audit**

Append a correction section to `docs/baseline_audit.md` containing the RED evidence, final targeted/full test counts, final bootstrap value semantics, smoke reload result and any observed makespan without claiming improvement. No commit is created.
