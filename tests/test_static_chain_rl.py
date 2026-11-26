from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from deck_rl.domain import Pose
from deck_rl_v2.algorithms import (
    ALGORITHMS,
    algorithm_help,
    algorithm_id,
    execution_text,
    record,
    restore_execution,
    solve_with_algorithm,
)
from deck_rl_v2.cli import build_parser
from deck_rl_v2.gui import DEMO_ALGORITHM_IDS
from deck_rl_v2.pipeline import solve_scenario
from deck_rl_v2.program import ProgramOptions
from deck_rl_v2.layout_input import compile_layout_input
from deck_rl_v2.path_network import PathResult
from deck_rl_v2.rl import dagger_static
from deck_rl_v2.rl.static_policy import (
    CAND_DIM,
    GLOBAL_DIM,
    STATIC_CHAIN_CHECKPOINT_VERSION,
    STATIC_CHAIN_FEATURE_SCHEMA_VERSION,
    ChainPolicyValue,
    load_policy,
    save_policy,
)
from deck_rl_v2.static_deck import (
    _catalog_cache_identity,
    _load_catalog_cache,
    _store_catalog_cache,
    _chain_policy,
    _score_static_branches,
    _with_packed_slots,
)
from deck_rl_v2.rl.train_static_v2 import parking_options_for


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


def test_static_route_catalog_cache_uses_stable_content_hash_and_safe_json(
    tmp_path,
) -> None:
    first = SimpleNamespace(metadata={
        "layout_input": {"source_payload": {"b": [2, 3], "a": 1}}
    })
    reordered = SimpleNamespace(metadata={
        "layout_input": {"source_payload": {"a": 1, "b": [2, 3]}}
    })
    changed = SimpleNamespace(metadata={
        "layout_input": {"source_payload": {"a": 1, "b": [2, 4]}}
    })
    identity = _catalog_cache_identity(first)
    assert identity == _catalog_cache_identity(reordered)
    assert identity != _catalog_cache_identity(changed)

    incoming = PathResult(
        ("entry", "slot"),
        (Pose(0.0, 0.0, 0.0), Pose(1.0, 2.0, 30.0)),
        3.0,
        0.5,
        True,
    )
    outgoing = PathResult(
        ("slot", "runway"),
        (Pose(1.0, 2.0, 30.0), Pose(5.0, 2.0, 0.0)),
        4.0,
        0.75,
        False,
    )
    catalog = {("A", "S01", "R01"): (incoming, outgoing)}
    cache_path = tmp_path / "catalog.json"
    assert _store_catalog_cache(cache_path, identity, catalog)
    assert _load_catalog_cache(cache_path, identity) == catalog
    assert _load_catalog_cache(cache_path, "wrong-identity") is None
    assert cache_path.read_text(encoding="utf-8").startswith("{")


def test_packed_training_scene_uses_only_virtual_recovery_poses() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / ".bawooha-docs"
        / "imports"
        / "static-deck-solver-7c4f1e1b"
        / "13ac_input.json"
    )
    scene = _with_packed_slots(compile_layout_input(source))
    packed = [
        site for site in scene.slots
        if site.id.startswith("__free_recovery__:PK")
    ]
    assert len(packed) >= len(scene.fleet)
    plane = min(scene.fleet, key=lambda item: item.recovery_order)
    options = parking_options_for(scene, plane, {}, set(scene.deck_slot_ids))
    assert options
    assert all(site.id.startswith("__free_recovery__:PK")
               for site, _shape, _support in options)


def test_dagger_trace_uses_stepwise_cost_targets_and_value_gradients(
    monkeypatch,
) -> None:
    slots = {
        "T1": SimpleNamespace(id="T1", pose=Pose(10.0, 0.0, 0.0)),
        "T2": SimpleNamespace(id="T2", pose=Pose(20.0, 0.0, 0.0)),
    }
    scene = SimpleNamespace(slot_by_id=slots, slots=tuple(slots.values()))

    class FakeEnv:
        def __init__(self, _scene, _parking):
            self.scene = _scene
            self.pending = ["P1", "P2"]
            self.world = {
                "P1": SimpleNamespace(id="O1", pose=Pose(0.0, 0.0, 0.0)),
                "P2": SimpleNamespace(id="O2", pose=Pose(1.0, 0.0, 0.0)),
            }
            self.tows = 0
            self.asides = 0
            self.steps = 0
            self.max_steps = 8

        def actions(self):
            target = "T1" if self.pending[0] == "P1" else "T2"
            return [("to-stand", self.pending[0], target)]

        def step(self, action):
            _kind, aid, target = action
            self.world[aid] = self.scene.slot_by_id[target]
            self.pending.remove(aid)
            self.tows += 1
            self.steps += 1
            return 0.0, not self.pending, {}

    monkeypatch.setattr(dagger_static, "StaticChainEnv", FakeEnv)
    trace = {
        "parking": {"P1": "O1", "P2": "O2"},
        "chain": [
            ["to-stand", "P1", "O1", "T1", 2.0],
            ["to-stand", "P2", "O2", "T2", 1.0],
        ],
    }
    samples = dagger_static.replay_trace(scene, trace)
    assert [sample[3] for sample in samples] == pytest.approx([1.0, 1.0 / 3.0])

    model = _policy()
    loss = dagger_static.training_loss(model, *samples[0])
    loss.backward()
    value_gradient = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.value.parameters()
        if parameter.grad is not None
    )
    assert value_gradient > 0.0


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
    assert {key: item["label"] for key, item in ALGORITHMS.items()} == expected
    assert algorithm_id("启发式静态联合调度") == "static_deck_v1"
    assert algorithm_id("强化学习引导静态联合调度") == "static_deck_rl_v1"
    assert algorithm_id("纯启发式三级分配 + 曲率 RRT 路径规划") == "static_deck_v1"
    assert algorithm_id("静态链 RL 分支排序 + 精确回溯执行") == "static_deck_rl_v1"
    assert DEMO_ALGORITHM_IDS == tuple(expected)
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


def test_new_runs_reject_retired_algorithms_but_saved_execution_still_loads() -> None:
    retired = "single_phase_hybrid"
    scene = SimpleNamespace(metadata={})
    assert ProgramOptions().algorithm == "static_deck_v1"

    with pytest.raises(ValueError, match="已停用"):
        ProgramOptions(algorithm=retired)
    with pytest.raises(ValueError, match="已停用"):
        solve_with_algorithm(scene, algorithm=retired)
    with pytest.raises(ValueError, match="已停用"):
        solve_scenario(scene)

    parser = build_parser()
    assert parser.parse_args(["run", "--scenario", "test.json"]).algorithm == "static_deck_v1"
    for command, args in (("run", ["--scenario", "test.json"]), ("program", [])):
        for allowed in DEMO_ALGORITHM_IDS:
            assert parser.parse_args([command, *args, "--algorithm", allowed]).algorithm == allowed
        with pytest.raises(SystemExit, match="2"):
            parser.parse_args([command, *args, "--algorithm", retired])

    metadata = record(scene, retired, retired, "passed")
    restored = restore_execution(scene, {"execution": metadata}, {"execution": metadata})
    assert restored == metadata
    assert "实际算法：单阶段混合搜索（对照）" in execution_text(restored)


def test_public_rl_package_keeps_four_stage_and_static_chain_exports() -> None:
    import deck_rl_v2.rl as public

    assert public.FourStageEventEnv is not None
    assert public.StaticChainEnv is not None
    assert public.ChainPolicyValue is ChainPolicyValue
