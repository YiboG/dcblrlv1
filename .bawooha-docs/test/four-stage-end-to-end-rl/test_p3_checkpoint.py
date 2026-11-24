from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import (
    ACTION_FEATURE_DIM,
    ACTION_SCHEMA_VERSION,
    GRAPH_SCHEMA_VERSION,
    NODE_FEATURE_DIMS,
    FourStageNormalizationSpec,
    build_four_stage_observation,
)
from deck_rl_v2.rl.four_stage_policy import (
    FOUR_STAGE_POLICY_CHECKPOINT_VERSION,
    FourStageGraphActorCritic,
    FourStageNetworkConfig,
    load_four_stage_policy,
    save_four_stage_policy,
)

from scenario_fixtures import two_aircraft_scenario


def _fixture():
    scenario = two_aircraft_scenario()
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    env = FourStageEventEnv(scenario)
    env.step(env.frame().candidate_actions[0])
    observation = build_four_stage_observation(
        scenario, env.frame(), normalization
    )
    assert len(observation.action_ids) > 1
    torch.manual_seed(23)
    policy = FourStageGraphActorCritic(
        FourStageNetworkConfig(
            hidden_dim=16,
            num_layers=1,
            heads=2,
            dropout=0.0,
        )
    )
    policy.eval()
    return scenario, normalization, observation, policy


def _save(tmp_path):
    scenario, normalization, observation, policy = _fixture()
    path = tmp_path / "four_stage_bc.pt"
    save_four_stage_policy(
        policy,
        path,
        normalization=normalization,
        training_config={"seed": 23, "epochs": 2},
        dataset_identity="p3-checkpoint-test",
        scenario_identities=(scenario.config.scenario_identity,),
        training_metrics={"loss": [1.0, 0.5]},
        code_identity="p3-test-code",
    )
    return path, scenario, normalization, observation, policy


def test_checkpoint_round_trip_preserves_outputs_action_and_metadata(tmp_path) -> None:
    path, scenario, normalization, observation, policy = _save(tmp_path)
    expected_logits, expected_value = policy(observation)
    expected_action = policy.act(observation, deterministic=True)[0]

    restored = load_four_stage_policy(path, normalization=normalization)
    actual_logits, actual_value = restored(observation)
    actual_action = restored.act(observation, deterministic=True)[0]
    assert torch.equal(actual_logits, expected_logits)
    assert torch.equal(actual_value, expected_value)
    assert actual_action == expected_action

    payload = torch.load(path, weights_only=False)
    required = {
        "checkpoint_version",
        "architecture",
        "graph_schema_version",
        "action_schema_version",
        "node_types",
        "edge_types",
        "node_feature_dims",
        "action_feature_dim",
        "normalization",
        "normalization_fingerprint",
        "network_config",
        "training_config",
        "dataset_identity",
        "scenario_identities",
        "training_metrics",
        "created_at",
        "code_identity",
        "state_dict",
    }
    assert required <= set(payload)
    assert payload["checkpoint_version"] == FOUR_STAGE_POLICY_CHECKPOINT_VERSION
    assert payload["graph_schema_version"] == GRAPH_SCHEMA_VERSION
    assert payload["action_schema_version"] == ACTION_SCHEMA_VERSION
    assert payload["node_feature_dims"] == dict(NODE_FEATURE_DIMS)
    assert payload["action_feature_dim"] == ACTION_FEATURE_DIM
    assert payload["dataset_identity"] == "p3-checkpoint-test"
    assert payload["scenario_identities"] == [scenario.config.scenario_identity]
    assert payload["training_config"] == {"seed": 23, "epochs": 2}
    assert payload["training_metrics"] == {"loss": [1.0, 0.5]}
    assert payload["code_identity"] == "p3-test-code"


@pytest.mark.parametrize(
    ("field", "mutation"),
    (
        ("graph_schema_version", lambda value: int(value) + 1),
        ("action_schema_version", lambda value: int(value) + 1),
        ("action_feature_dim", lambda value: int(value) + 1),
        (
            "node_feature_dims",
            lambda value: {**value, "task": int(value["task"]) + 1},
        ),
    ),
)
def test_checkpoint_schema_and_dimension_mismatches_fail_explicitly(
    tmp_path, field, mutation
) -> None:
    path, _scenario, normalization, _observation, _policy = _save(tmp_path)
    payload = torch.load(path, weights_only=False)
    payload[field] = mutation(payload[field])
    bad = tmp_path / f"bad-{field}.pt"
    torch.save(payload, bad)

    with pytest.raises(ValueError, match=field):
        load_four_stage_policy(bad, normalization=normalization)


def test_checkpoint_normalization_mismatch_fails_explicitly(tmp_path) -> None:
    path, _scenario, normalization, _observation, _policy = _save(tmp_path)
    changed = replace(
        normalization,
        time_scale_min=normalization.time_scale_min + 1.0,
    )

    with pytest.raises(ValueError, match="normalization_fingerprint"):
        load_four_stage_policy(path, normalization=changed)

