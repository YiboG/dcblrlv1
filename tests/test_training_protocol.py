from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from deck_rl import DeckOperationEnv, load_scenario
from deck_rl.baseline import HeuristicPolicy
from deck_rl.observation import build_observation
from deck_rl.policy import MaskedPPOPolicy
from deck_rl.ppo import (
    EpisodeOutcome,
    EvaluationCase,
    PPOTrainer,
    Transition,
    balanced_evaluation_cases,
)


def _trainer(*, gae_lambda: float = 0.95) -> PPOTrainer:
    return PPOTrainer(
        MaskedPPOPolicy(hidden_dim=16),
        lambda _seed, _recovery_count, _initial_count, _launch_count: None,  # type: ignore[arg-type,return-value]
        gae_lambda=gae_lambda,
    )


def _recording_env_factory(calls):
    def env_factory(seed, recovery_count, initial_count, launch_count):
        calls.append((seed, recovery_count, initial_count, launch_count))
        return DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))

    return env_factory


def test_balanced_evaluation_cases_are_fixed_and_count_balanced() -> None:
    first = balanced_evaluation_cases(700000, 7, (3, 4, 5), seed_offset=42)
    second = balanced_evaluation_cases(700000, 7, (3, 4, 5), seed_offset=42)

    assert first == second
    assert [case.seed for case in first] == list(range(700042, 700049))
    assert [case.recovery_count for case in first] == [3, 4, 5, 3, 4, 5, 3]


def test_curriculum_unlocks_counts_without_forgetting_smaller_scenarios() -> None:
    counts = (3, 4, 5)
    assert PPOTrainer._curriculum_stage(1, 6, counts) == (3,)
    assert PPOTrainer._curriculum_stage(3, 6, counts) == (3, 4)
    assert PPOTrainer._curriculum_stage(6, 6, counts) == (3, 4, 5)


def test_gae_uses_scaled_rewards_and_terminal_bootstrap() -> None:
    trainer = _trainer(gae_lambda=0.95)
    transitions = [
        Transition(None, 0, 0.0, 0.5, 1.0, False),  # type: ignore[arg-type]
        Transition(None, 0, 0.0, 0.25, 2.0, True),  # type: ignore[arg-type]
    ]

    trainer._compute_gae(transitions, next_value=0.0)

    assert transitions[1].advantage == pytest.approx(1.75)
    assert transitions[1].return_value == pytest.approx(2.0)
    assert transitions[0].advantage == pytest.approx(2.4125)
    assert transitions[0].return_value == pytest.approx(2.9125)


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


def test_ppo_update_returns_expert_auxiliary_loss() -> None:
    trainer = _trainer()
    env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    actions = env.candidate_actions()
    observation = build_observation(env.observe(), actions)
    action_index, log_prob, value = trainer.policy.act(observation)
    transition = Transition(
        observation,
        action_index,
        log_prob,
        value,
        -0.1,
        True,
        expert_action_index=0,
        return_value=-0.1,
        advantage=1.0,
    )

    losses = trainer._update([transition])

    assert len(losses) == 4
    assert losses[3] >= 0.0


def test_success_constraint_precedes_makespan_and_superiority_needs_ci() -> None:
    fast_but_failing = [
        EpisodeOutcome(True, 8.0, -8.0),
        EpisodeOutcome(True, 8.0, -8.0),
        EpisodeOutcome(False, None, -200.0),
        EpisodeOutcome(False, None, -200.0),
    ]
    baseline = [EpisodeOutcome(True, 10.0, -10.0) for _ in range(4)]
    rejected = PPOTrainer._evaluation_stats(fast_but_failing, baseline)
    assert not rejected.success_constraint_satisfied
    assert PPOTrainer._eligible_score(rejected) is None

    superior = PPOTrainer._evaluation_stats(
        [EpisodeOutcome(True, value, -value) for value in (8.0, 8.5, 9.0, 8.5)],
        baseline,
    )
    assert superior.success_constraint_satisfied
    assert superior.mean_regret_min == pytest.approx(-1.5)
    assert superior.regret_ci95_high_min is not None
    assert superior.regret_ci95_high_min < 0.0
    assert superior.statistically_superior


def test_evaluation_forwards_all_case_counts_to_environment_factory() -> None:
    calls = []

    def env_factory(seed, recovery_count, initial_count, launch_count):
        calls.append((seed, recovery_count, initial_count, launch_count))
        return DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))

    trainer = PPOTrainer(
        MaskedPPOPolicy(hidden_dim=16),
        env_factory,
        baseline_policy=HeuristicPolicy(),
        max_episode_steps=1,
    )
    case = EvaluationCase(seed=123, recovery_count=3, initial_count=2, launch_count=4)

    trainer.evaluate([case])

    assert calls == [(123, 3, 2, 4), (123, 3, 2, 4)]


def test_zero_variance_regret_does_not_establish_superiority() -> None:
    policy = [EpisodeOutcome(True, 8.0, -8.0), EpisodeOutcome(True, 8.0, -8.0)]
    baseline = [EpisodeOutcome(True, 10.0, -10.0) for _ in range(2)]

    stats = PPOTrainer._evaluation_stats(policy, baseline)

    assert stats.mean_regret_min == pytest.approx(-2.0)
    assert stats.regret_ci95_low_min is None
    assert stats.regret_ci95_high_min is None
    assert not stats.statistically_superior


def test_two_pairs_do_not_establish_superiority_even_when_ci_excludes_zero() -> None:
    policy = [EpisodeOutcome(True, 8.0, -8.0), EpisodeOutcome(True, 9.0, -9.0)]
    baseline = [EpisodeOutcome(True, 10.0, -10.0) for _ in range(2)]

    stats = PPOTrainer._evaluation_stats(policy, baseline)

    assert stats.paired_successes == 2
    assert stats.regret_ci95_high_min is not None
    assert stats.regret_ci95_high_min < 0.0
    assert not stats.statistically_superior


def test_training_episode_seeds_are_independent_of_training_seed() -> None:
    def run(training_seed):
        calls = []
        trainer = PPOTrainer(
            MaskedPPOPolicy(hidden_dim=16),
            _recording_env_factory(calls),
            seed=training_seed,
            scenario_seed_offset=7,
            max_episode_steps=1,
        )
        trainer.train(
            updates=1,
            episodes_per_update=1,
            validation_cases=(EvaluationCase(seed=700007, recovery_count=3),),
            train_seed_base=100000,
            curriculum_counts=(3,),
        )
        return calls

    first = run(11)
    second = run(99)

    assert first == second
    assert (100007, 3, None, None) in first


def test_behavior_clone_cache_reuses_scenarios_across_training_seeds(tmp_path) -> None:
    cache_path = tmp_path / "demonstrations.pt"
    first_calls = []
    first = PPOTrainer(
        MaskedPPOPolicy(hidden_dim=16),
        _recording_env_factory(first_calls),
        seed=11,
        scenario_seed_offset=7,
        max_episode_steps=1,
    )
    first.behavior_clone(
        HeuristicPolicy(),
        episodes=1,
        epochs=1,
        seed_base=900000,
        recovery_counts=(3,),
        cache_path=str(cache_path),
        cache_tag="seed-decoupling-test",
        max_samples=1,
    )

    second_calls = []
    second = PPOTrainer(
        MaskedPPOPolicy(hidden_dim=16),
        _recording_env_factory(second_calls),
        seed=99,
        scenario_seed_offset=7,
        max_episode_steps=1,
    )
    second.behavior_clone(
        HeuristicPolicy(),
        episodes=1,
        epochs=1,
        seed_base=900000,
        recovery_counts=(3,),
        cache_path=str(cache_path),
        cache_tag="seed-decoupling-test",
        max_samples=1,
    )

    assert first_calls == [(900007, 3, None, None)]
    assert second_calls == []


def test_default_scenario_seed_offset_preserves_legacy_seed_behavior() -> None:
    calls = []
    trainer = PPOTrainer(
        MaskedPPOPolicy(hidden_dim=16),
        _recording_env_factory(calls),
        seed=11,
        max_episode_steps=1,
    )

    trainer.behavior_clone(
        HeuristicPolicy(),
        episodes=1,
        epochs=1,
        seed_base=900000,
        recovery_counts=(3,),
        max_samples=1,
    )

    assert calls == [(900011, 3, None, None)]


def test_evaluation_case_uid_is_deterministic_and_split_aware() -> None:
    first = EvaluationCase(
        seed=123,
        recovery_count=3,
        split="train",
        scenario_family="deck",
        replicate_index=2,
    )
    same = EvaluationCase(
        seed=123,
        recovery_count=3,
        split="train",
        scenario_family="deck",
        replicate_index=2,
    )
    other_split = EvaluationCase(
        seed=123,
        recovery_count=3,
        split="test",
        scenario_family="deck",
        replicate_index=2,
    )

    assert first == same
    assert first.case_uid == "train:deck:2:123:3:None:None"
    assert first.case_uid == same.case_uid
    assert first.case_uid != other_split.case_uid
    assert EvaluationCase(1, 3).case_uid == "unspecified:default:0:1:3:None:None"


def test_behavior_clone_cache_tag_separates_mode_and_config() -> None:
    from deck_rl.cli import _behavior_clone_cache_tag

    template = load_scenario("configs/ford_one_stop.yaml")
    fixed = _behavior_clone_cache_tag(template, fixed_scenario=True)
    generated = _behavior_clone_cache_tag(template, fixed_scenario=False)
    changed = replace(
        template,
        recovery_interval_min=template.recovery_interval_min + 1.0,
    )

    assert fixed != generated
    assert fixed.startswith("fixed:")
    assert generated.startswith("generated:")
    assert _behavior_clone_cache_tag(changed, fixed_scenario=False) != generated


def test_train_materialized_collision_fails_before_behavior_clone(monkeypatch, tmp_path) -> None:
    from deck_rl.cli import build_parser, command_train

    template = replace(load_scenario("configs/ford_one_stop.yaml"), generation=None)
    monkeypatch.setattr("deck_rl.cli.load_scenario", lambda _path: template)
    called = {"bc": False}

    def forbidden_behavior_clone(*args, **kwargs):
        called["bc"] = True
        raise AssertionError("behavior cloning must not run before collision validation")

    monkeypatch.setattr(PPOTrainer, "behavior_clone", forbidden_behavior_clone)
    registry = tmp_path / "train-registry.json"
    args = build_parser().parse_args([
        "train",
        "--updates",
        "1",
        "--episodes-per-update",
        "1",
        "--bc-episodes",
        "1",
        "--bc-epochs",
        "1",
        "--validation-episodes",
        "1",
        "--test-episodes",
        "1",
        "--experiment-registry",
        str(registry),
        "--checkpoint",
        str(tmp_path / "best.pt"),
        "--last-checkpoint",
        str(tmp_path / "last.pt"),
        "--history",
        str(tmp_path / "history.jsonl"),
        "--report",
        str(tmp_path / "report.json"),
        "--bc-cache",
        str(tmp_path / "bc.pt"),
    ])

    with pytest.raises(ValueError, match="scenario fingerprint collision"):
        command_train(args)

    assert not called["bc"]


def _train_args(tmp_path, *extra):
    from deck_rl.cli import build_parser

    return build_parser().parse_args([
        "train",
        "--updates",
        "1",
        "--episodes-per-update",
        "1",
        "--bc-episodes",
        "1",
        "--bc-epochs",
        "1",
        "--validation-episodes",
        "1",
        "--test-episodes",
        "1",
        "--checkpoint",
        str(tmp_path / "best.pt"),
        "--last-checkpoint",
        str(tmp_path / "last.pt"),
        "--history",
        str(tmp_path / "history.jsonl"),
        "--report",
        str(tmp_path / "report.json"),
        "--bc-cache",
        str(tmp_path / "bc.pt"),
        *extra,
    ])


def test_train_registry_succeeds_then_repeat_fails_before_bc(monkeypatch, tmp_path) -> None:
    from deck_rl.cli import command_train

    original_behavior_clone = PPOTrainer.behavior_clone
    calls = []

    def tracked_behavior_clone(self, *args, **kwargs):
        calls.append(1)
        return original_behavior_clone(self, *args, **kwargs)

    monkeypatch.setattr(PPOTrainer, "behavior_clone", tracked_behavior_clone)
    args = _train_args(
        tmp_path,
        "--experiment-registry",
        str(tmp_path / "registry.json"),
    )

    assert command_train(args) == 0
    assert len(calls) == 1
    with pytest.raises(ValueError, match="collision"):
        command_train(args)
    assert len(calls) == 1


def test_fixed_scenario_training_without_registry_remains_supported(tmp_path) -> None:
    from deck_rl.cli import command_train

    args = _train_args(tmp_path, "--fixed-scenario")

    assert command_train(args) == 0
    assert (tmp_path / "report.json").is_file()
