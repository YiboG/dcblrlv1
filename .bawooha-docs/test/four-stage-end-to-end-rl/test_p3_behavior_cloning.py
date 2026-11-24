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
)
from deck_rl_v2.rl.train_four_stage_bc import (
    BCTrainingConfig,
    collect_expert_episode,
    masked_cross_entropy,
    train_behavior_clone,
)

from p3_learning_fixtures import SemanticRuleExpert, physical_learning_scenario


def turning_two_candidate_scenario():
    """Turn the R1 goal so the certified planner exposes two path candidates."""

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
        config=replace(
            base.config,
            scenario_identity="p3-turning-two-candidate-train",
        ),
        sites=sites,
        physical_model=replace(
            base.physical_model,
            model_id="p3-turning-two-candidate-model",
            location_poses=location_poses,
        ),
    )


def _samples():
    scenario = turning_two_candidate_scenario()
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    result = collect_expert_episode(
        FourStageEventEnv(scenario),
        SemanticRuleExpert(),
        layout_family="p3-turning-two-candidate-layout",
        scenario_seed=102,
        normalization=normalization,
    )
    assert result.diagnostic.accepted
    return result.samples


def _policy():
    return FourStageGraphActorCritic(
        FourStageNetworkConfig(
            hidden_dim=16,
            num_layers=1,
            heads=2,
            dropout=0.0,
        )
    )


def test_two_candidate_bc_loss_drops_and_minimal_dataset_is_overfit():
    samples = _samples()
    assert max(len(item.candidate_actions) for item in samples) == 2

    result = train_behavior_clone(
        _policy(),
        samples,
        config=BCTrainingConfig(
            epochs=20,
            batch_size=4,
            learning_rate=0.003,
            training_seed=5,
            device="cpu",
        ),
    )

    assert result.initial_train_metrics["loss"] > 0.05
    assert result.final_train_metrics["loss"] < (
        result.initial_train_metrics["loss"] * 0.1
    )
    assert result.final_train_metrics["top1_accuracy"] == pytest.approx(1.0)
    assert result.final_train_metrics["topk_accuracy"]["1"] == pytest.approx(1.0)
    assert result.final_train_metrics["by_action_type"]
    assert result.final_train_metrics["by_stage"]


def test_fixed_seed_bc_training_is_reproducible():
    samples = _samples()
    config = BCTrainingConfig(
        epochs=8,
        batch_size=4,
        learning_rate=0.003,
        training_seed=17,
        device="cpu",
    )
    first = train_behavior_clone(_policy(), samples, config=config)
    second = train_behavior_clone(_policy(), samples, config=config)

    assert first.state_dict_fingerprint == second.state_dict_fingerprint
    assert first.history == second.history
    assert first.final_train_metrics == second.final_train_metrics


def test_single_candidate_masked_cross_entropy_is_zero_and_finite():
    logits = torch.tensor([2.5], dtype=torch.float32, requires_grad=True)
    loss = masked_cross_entropy(logits, 0)
    loss.backward()

    assert loss.item() == pytest.approx(0.0)
    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
