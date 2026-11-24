from __future__ import annotations

import pytest
import torch

from deck_rl_v2.algorithms import (
    ALGORITHMS,
    algorithm_help,
    algorithm_id,
    execution_text,
)
from deck_rl_v2.gui import DEMO_ALGORITHM_IDS
from deck_rl_v2.program import ProgramOptions
from deck_rl_v2.rl.static_policy import (
    CAND_DIM,
    GLOBAL_DIM,
    STATIC_CHAIN_CHECKPOINT_VERSION,
    STATIC_CHAIN_FEATURE_SCHEMA_VERSION,
    ChainPolicyValue,
    load_policy,
    save_policy,
)
from deck_rl_v2.static_deck import _chain_policy, _score_static_branches


def _policy() -> ChainPolicyValue:
    torch.manual_seed(17)
    model = ChainPolicyValue(hidden=16)
    model.eval()
    return model


def test_static_policy_scores_variable_nonempty_candidate_sets() -> None:
    model = _policy()
    glob = torch.zeros(GLOBAL_DIM)

    one_scores, one_value = model(torch.zeros((1, CAND_DIM)), glob)
    many_scores, many_value = model(torch.zeros((5, CAND_DIM)), glob)

    assert one_scores.shape == (1,)
    assert many_scores.shape == (5,)
    assert torch.isfinite(one_scores).all()
    assert torch.isfinite(many_scores).all()
    assert torch.isfinite(one_value)
    assert torch.isfinite(many_value)
    with pytest.raises(ValueError, match="non-empty"):
        model(torch.zeros((0, CAND_DIM)), glob)


def test_static_policy_checkpoint_round_trip_and_schema_guard(tmp_path) -> None:
    model = _policy()
    candidates = torch.randn((3, CAND_DIM))
    glob = torch.randn(GLOBAL_DIM)
    expected = model(candidates, glob)
    path = save_policy(
        model,
        tmp_path / "static-chain.pt",
        training_config={"seed": 17},
        dataset_identity="static-chain-test",
        scenario_identities=("scenario-a",),
        metrics={"success_rate": 1.0},
        code_identity="test-code",
    )

    restored = load_policy(path)
    actual = restored(candidates, glob)
    torch.testing.assert_close(actual[0], expected[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0.0, atol=0.0)
    assert restored.checkpoint_metadata["checkpoint_version"] == (
        STATIC_CHAIN_CHECKPOINT_VERSION
    )
    assert restored.checkpoint_metadata["feature_schema_version"] == (
        STATIC_CHAIN_FEATURE_SCHEMA_VERSION
    )

    payload = torch.load(path, weights_only=False)
    payload["candidate_feature_dim"] += 1
    bad = tmp_path / "bad.pt"
    torch.save(payload, bad)
    with pytest.raises(ValueError, match="candidate_feature_dim"):
        load_policy(bad)


def test_exact_branch_scorer_uses_stable_descending_order() -> None:
    class FakePolicy:
        static_chain_policy_schema_version = 1

        def __call__(self, candidates, glob):
            assert candidates.shape == (3, CAND_DIM)
            assert glob.shape == (GLOBAL_DIM,)
            return torch.tensor([0.2, 0.8, 0.8]), torch.tensor(0.5)

    policy = FakePolicy()
    rows = [[0.0] * CAND_DIM for _ in range(3)]
    assert _chain_policy(policy) is policy
    assert _score_static_branches(policy, rows, [0.0] * GLOBAL_DIM) == (1, 2, 0)


def test_static_rl_is_an_explicit_algorithm_with_required_checkpoint() -> None:
    assert ALGORITHMS["static_deck_v1"]["function"] == "solve_static_deck_scenario"
    assert ALGORITHMS["static_deck_rl_v1"]["function"] == (
        "solve_static_deck_rl_scenario"
    )
    with pytest.raises(ValueError, match="rl_policy_path"):
        ProgramOptions(algorithm="static_deck_rl_v1")
    options = ProgramOptions(
        algorithm="static_deck_rl_v1",
        rl_policy_path="static-chain.pt",
    )
    assert options.rl_policy_path == "static-chain.pt"


def test_static_algorithm_labels_and_legacy_names_map_to_stable_identities() -> None:
    expected = {
        "static_deck_v1": "启发式静态联合调度",
        "static_deck_rl_v1": "强化学习引导静态联合调度",
    }
    assert {key: ALGORITHMS[key]["label"] for key in expected} == expected
    assert algorithm_id("启发式静态联合调度") == "static_deck_v1"
    assert algorithm_id("强化学习引导静态联合调度") == "static_deck_rl_v1"
    assert algorithm_id("纯启发式三级分配 + 曲率 RRT 路径规划") == "static_deck_v1"
    assert algorithm_id("静态链 RL 分支排序 + 精确回溯执行") == "static_deck_rl_v1"
    assert DEMO_ALGORITHM_IDS[-2:] == ("static_deck_v1", "static_deck_rl_v1")
    help_text = algorithm_help()
    assert "static_deck_v1=启发式静态联合调度" in help_text
    assert "static_deck_rl_v1=强化学习引导静态联合调度" in help_text

    execution = execution_text({
        "selected_algorithm": "static_deck_v1",
        "executed_algorithm": "static_deck_rl_v1",
        "business_flow": {"label": "测试流程"},
        "status": "completed",
    })
    assert "所选算法：启发式静态联合调度" in execution
    assert "实际算法：强化学习引导静态联合调度" in execution
    assert "纯启发式三级分配" not in execution
    assert "静态链 RL 分支排序" not in execution


def test_public_rl_package_keeps_four_stage_and_static_chain_exports() -> None:
    import deck_rl_v2.rl as public

    assert public.FourStageEventEnv is not None
    assert public.StaticChainEnv is not None
    assert public.ChainPolicyValue is ChainPolicyValue
