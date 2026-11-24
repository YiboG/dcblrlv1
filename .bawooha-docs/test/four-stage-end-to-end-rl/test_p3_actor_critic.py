from __future__ import annotations

from copy import copy

import numpy as np
import pytest
import torch

from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import (
    FourStageNormalizationSpec,
    build_four_stage_observation,
)
from deck_rl_v2.rl.four_stage_policy import (
    FourStageGraphActorCritic,
    FourStageNetworkConfig,
    masked_softmax,
)

from scenario_fixtures import single_aircraft_scenario, two_aircraft_scenario


def _observations():
    single_scenario = single_aircraft_scenario()
    two_scenario = two_aircraft_scenario()
    normalization = FourStageNormalizationSpec.from_scenarios(
        (single_scenario, two_scenario)
    )

    single_env = FourStageEventEnv(single_scenario)
    single_frame = single_env.frame()
    assert len(single_frame.candidate_actions) == 1
    single = build_four_stage_observation(
        single_scenario, single_frame, normalization
    )

    two_env = FourStageEventEnv(two_scenario)
    first_frame = two_env.frame()
    two_env.step(first_frame.candidate_actions[0])
    multi_frame = two_env.frame()
    assert len(multi_frame.candidate_actions) > 1
    multi = build_four_stage_observation(
        two_scenario, multi_frame, normalization
    )
    return single, multi


def _policy() -> FourStageGraphActorCritic:
    torch.manual_seed(17)
    return FourStageGraphActorCritic(
        FourStageNetworkConfig(
            hidden_dim=16,
            num_layers=1,
            heads=2,
            dropout=0.0,
        )
    )


def test_single_and_multiple_candidate_probabilities_are_normalized() -> None:
    single, multi = _observations()
    policy = _policy()

    single_probabilities, single_value = policy.probabilities(single)
    assert single_probabilities.shape == (1,)
    assert single_probabilities.item() == pytest.approx(1.0)
    assert torch.isfinite(single_value)

    multi_probabilities, multi_value = policy.probabilities(multi)
    assert multi_probabilities.shape == (len(multi.action_ids),)
    assert multi_probabilities.sum().item() == pytest.approx(1.0)
    assert torch.all(multi_probabilities >= 0.0)
    assert torch.isfinite(multi_probabilities).all()
    assert torch.isfinite(multi_value)


def test_empty_catalogue_and_all_false_mask_are_explicitly_rejected() -> None:
    single, multi = _observations()
    policy = _policy()
    empty = copy(single)
    object.__setattr__(
        empty,
        "action_features",
        np.zeros((0, single.action_features.shape[1]), dtype=np.float32),
    )
    object.__setattr__(empty, "action_ids", ())
    object.__setattr__(empty, "action_fingerprints", ())
    object.__setattr__(empty, "action_links", ())

    with pytest.raises(ValueError, match="empty candidate"):
        policy(empty)
    with pytest.raises(ValueError, match="at least one candidate"):
        policy(multi, np.zeros(len(multi.action_ids), dtype=bool))
    with pytest.raises(ValueError, match="non-empty"):
        masked_softmax(torch.empty(0))


def test_actor_critic_is_finite_differentiable_and_reuses_one_network() -> None:
    single, multi = _observations()
    policy = _policy()

    single_logits, single_value = policy(single)
    multi_logits, multi_value = policy(multi)
    assert single_logits.shape == (1,)
    assert multi_logits.shape == (len(multi.action_ids),)
    assert torch.isfinite(single_logits).all()
    assert torch.isfinite(single_value)
    assert torch.isfinite(multi_logits).all()
    assert torch.isfinite(multi_value)

    loss = torch.nn.functional.cross_entropy(
        multi_logits.unsqueeze(0), torch.tensor([0])
    ) + 0.01 * multi_value.square()
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in policy.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(item).all() for item in gradients)
    assert any(item.abs().sum().item() > 0.0 for item in gradients)


def test_nan_input_is_rejected_before_scoring() -> None:
    _single, multi = _observations()
    policy = _policy()
    contaminated = copy(multi)
    features = np.array(multi.action_features, copy=True)
    features[0, 0] = np.nan
    object.__setattr__(contaminated, "action_features", features)

    with pytest.raises(ValueError, match="NaN or Inf"):
        policy(contaminated)

