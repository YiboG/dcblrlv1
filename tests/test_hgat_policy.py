from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from deck_rl import load_scenario
from deck_rl.env import DeckOperationEnv
from deck_rl.graph_observation import build_graph_observation
from deck_rl.hgat_policy import HGATPolicy, load_hgat_policy, save_hgat_policy
from deck_rl.layout import LayoutGraph


FAST_CONFIG = "configs/integrated_layout_8_fast.yaml"


def _observation_with_parking_actions():
    config = load_scenario(FAST_CONFIG)
    env = DeckOperationEnv(config, seed=0)
    while not env.pending_arrivals and env.events:
        env._advance_to_next_event()
    layout = LayoutGraph.from_scenario(config)
    actions = tuple(env._parking_actions_for_aircraft("P01", limit=4, probe_multiplier=1))
    actions = actions + (env.candidate_actions()[-1],)
    assert len(actions) >= 2
    return build_graph_observation(env.observe(), actions, layout)


def test_hgat_forward_shapes_and_mask() -> None:
    torch.manual_seed(0)
    observation = _observation_with_parking_actions()
    policy = HGATPolicy(hidden_dim=32, num_layers=2, heads=4)
    logits, value = policy(observation)
    assert logits.shape == (observation.action_count,)
    assert value.shape == ()
    mask = np.ones(observation.action_count, dtype=bool)
    mask[1] = False
    masked_logits, _ = policy(observation, mask)
    assert masked_logits[1].item() <= -1e8
    assert torch.isfinite(masked_logits[mask]).all()


def test_hgat_entity_order_invariance() -> None:
    torch.manual_seed(1)
    observation = _observation_with_parking_actions()
    policy = HGATPolicy(hidden_dim=32, num_layers=2, heads=4)
    permutation = np.arange(observation.node_count, dtype=np.int64)
    for name, start, stop in observation.type_slices:
        if stop - start > 1:
            permutation[start:stop] = np.arange(start, stop)[::-1]
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(observation.node_count)

    permuted = replace(
        observation,
        node_features=observation.node_features[permutation],
        node_type_ids=observation.node_type_ids[permutation],
        node_names=tuple(observation.node_names[index] for index in permutation),
        edge_index=inverse[observation.edge_index],
        action_target_index=np.where(
            observation.action_target_index >= 0,
            inverse[observation.action_target_index],
            observation.action_target_index,
        ),
        action_aircraft_index=np.where(
            observation.action_aircraft_index >= 0,
            inverse[observation.action_aircraft_index],
            observation.action_aircraft_index,
        ),
        action_task_index=np.where(
            observation.action_task_index >= 0,
            inverse[observation.action_task_index],
            observation.action_task_index,
        ),
        action_resource_index=np.where(
            observation.action_resource_index >= 0,
            inverse[observation.action_resource_index],
            observation.action_resource_index,
        ),
    )
    logits_a, value_a = policy(observation)
    logits_b, value_b = policy(permuted)
    assert torch.allclose(logits_a, logits_b, atol=1e-5)
    assert torch.allclose(value_a, value_b, atol=1e-5)


def test_hgat_seeded_initialisation_and_sampling_are_reproducible() -> None:
    observation = _observation_with_parking_actions()
    mask = np.ones(observation.action_count, dtype=bool)
    mask[0] = False

    torch.manual_seed(3)
    first = HGATPolicy(hidden_dim=16, num_layers=1, heads=2)
    torch.manual_seed(3)
    second = HGATPolicy(hidden_dim=16, num_layers=1, heads=2)
    for left, right in zip(first.parameters(), second.parameters()):
        assert torch.equal(left, right)

    torch.manual_seed(11)
    sample_a = first.act(observation, mask)[0]
    torch.manual_seed(11)
    sample_b = first.act(observation, mask)[0]
    assert sample_a == sample_b

    samples = set()
    for seed in range(30):
        torch.manual_seed(seed)
        samples.add(first.act(observation, mask)[0])
    assert 0 not in samples
    logits, _ = first(observation, mask)
    assert first.act(observation, mask, deterministic=True)[0] == int(logits.argmax().item())


def test_hgat_checkpoint_roundtrip(tmp_path) -> None:
    torch.manual_seed(5)
    observation = _observation_with_parking_actions()
    policy = HGATPolicy(hidden_dim=32, num_layers=2, heads=4)
    path = tmp_path / "hgat.pt"
    save_hgat_policy(policy, str(path), metadata={"training_seed": 5})
    restored = load_hgat_policy(str(path))
    logits_a, value_a = policy(observation)
    logits_b, value_b = restored(observation)
    assert torch.allclose(logits_a, logits_b, atol=1e-6)
    assert torch.allclose(value_a, value_b, atol=1e-6)
    with torch.no_grad():
        payload = torch.load(path, weights_only=False)
    assert payload["architecture"]["schema_version"] == 1
    assert payload["architecture"]["edge_types"]
    assert payload["metadata"]["training_seed"] == 5


def test_hgat_handles_a_single_action() -> None:
    torch.manual_seed(2)
    observation = _observation_with_parking_actions()
    single = replace(
        observation,
        action_features=observation.action_features[:1],
        action_target_index=observation.action_target_index[:1],
        action_aircraft_index=observation.action_aircraft_index[:1],
        action_task_index=observation.action_task_index[:1],
        action_resource_index=observation.action_resource_index[:1],
        action_labels=observation.action_labels[:1],
    )
    policy = HGATPolicy(hidden_dim=16, num_layers=1, heads=2)
    logits, _ = policy(single)
    assert logits.shape == (1,)
    index, logprob, value = policy.act(single)
    assert index == 0
    assert np.isfinite(logprob) and np.isfinite(value)
