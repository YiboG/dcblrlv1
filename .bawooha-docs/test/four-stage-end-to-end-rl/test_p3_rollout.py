from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import FourStageNormalizationSpec
from deck_rl_v2.rl.four_stage_physics import PhysicalPose
from deck_rl_v2.rl.four_stage_policy import (
    FourStageGraphActorCritic,
    FourStageNetworkConfig,
    load_four_stage_policy,
    run_learned_episode,
    save_four_stage_policy,
)
from deck_rl_v2.rl.train_four_stage_bc import (
    BCTrainingConfig,
    collect_expert_episode,
    evaluate_learned_rollouts,
    train_behavior_clone,
)

from p3_learning_fixtures import SemanticRuleExpert, physical_learning_scenario


def _turning_training_scenario():
    base = physical_learning_scenario(layout="horizontal")
    location_poses = tuple(
        replace(item, pose=PhysicalPose(20.0, 10.0, math.pi / 2.0))
        if item.location_id == "R1"
        else item
        for item in base.physical_model.location_poses
    )
    sites = tuple(
        replace(item, pose_xyh=(20.0, 10.0, 90.0))
        if item.site_id == "R1"
        else item
        for item in base.sites
    )
    return replace(
        base,
        config=replace(base.config, scenario_identity="p3-turning-rollout-train"),
        sites=sites,
        physical_model=replace(
            base.physical_model,
            model_id="p3-turning-rollout-model",
            location_poses=location_poses,
        ),
    )


def test_loaded_bc_checkpoint_drives_heldout_audited_rollout(tmp_path):
    training_scenario = _turning_training_scenario()
    heldout_scenario = physical_learning_scenario(layout="vertical")
    normalization = FourStageNormalizationSpec.from_scenarios(
        (training_scenario, heldout_scenario)
    )
    collection = collect_expert_episode(
        FourStageEventEnv(training_scenario),
        SemanticRuleExpert(),
        layout_family="p3-turning-layout",
        scenario_seed=501,
        normalization=normalization,
    )
    assert collection.diagnostic.accepted
    assert max(len(item.candidate_actions) for item in collection.samples) == 2

    network = FourStageNetworkConfig(
        hidden_dim=16,
        num_layers=1,
        heads=2,
        dropout=0.0,
    )
    policy = FourStageGraphActorCritic(network)
    training = BCTrainingConfig(
        epochs=20,
        batch_size=4,
        learning_rate=0.003,
        training_seed=23,
        device="cpu",
    )
    metrics = train_behavior_clone(policy, collection.samples, config=training)
    assert metrics.final_train_metrics["top1_accuracy"] == pytest.approx(1.0)

    checkpoint = save_four_stage_policy(
        policy,
        tmp_path / "four_stage_bc.pt",
        normalization=normalization,
        training_config=training.as_dict(),
        dataset_identity="p3-rollout-test-dataset",
        scenario_identities=(training_scenario.config.scenario_identity,),
        training_metrics=metrics.as_dict(),
        code_identity="p3-rollout-test-code",
    )
    restored = load_four_stage_policy(
        checkpoint,
        normalization=normalization,
        device="cpu",
    )

    policy.eval()
    restored.eval()
    with torch.no_grad():
        expected_logits, expected_value = policy(collection.samples[0].observation)
        actual_logits, actual_value = restored(collection.samples[0].observation)
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_value, expected_value, rtol=0.0, atol=0.0)
    assert torch.argmax(actual_logits).item() == torch.argmax(expected_logits).item()

    rollout = run_learned_episode(
        FourStageEventEnv(heldout_scenario),
        restored,
        normalization,
        deterministic=True,
        layout_family="p3-vertical-layout",
    )

    assert rollout.success
    assert rollout.makespan_min is not None and rollout.makespan_min > 0.0
    assert rollout.business_audit["status"] == "PASS"
    assert rollout.physical_audit["status"] == "PASS"
    assert len(rollout.action_ids) == len(rollout.candidate_action_ids)
    assert all(
        catalogue[index] == action_id
        for index, action_id, catalogue in zip(
            rollout.action_indices,
            rollout.action_ids,
            rollout.candidate_action_ids,
        )
    )
    # Classification accuracy and physical makespan are deliberately reported
    # as different quantities; this test does not claim time optimality.
    assert metrics.final_train_metrics["top1_accuracy"] == 1.0
    assert rollout.plan["audit_results"]["status"] == "PASS"

    report = evaluate_learned_rollouts(
        restored,
        normalization,
        (("p3-vertical-layout", FourStageEventEnv(heldout_scenario)),),
    )
    case = report["cases"][0]
    assert case["success"]
    assert len(case["action_indices"]) == len(case["candidate_action_ids"])
    assert len(case["action_indices"]) == len(case["observation_fingerprints"])
    assert all(
        catalogue[index] == selected
        for index, selected, catalogue in zip(
            case["action_indices"],
            case["selected_action_ids"],
            case["candidate_action_ids"],
        )
    )
