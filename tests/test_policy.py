from __future__ import annotations

import torch

from deck_rl import DeckOperationEnv, load_scenario
from deck_rl.observation import ACTION_FEATURE_DIM, GLOBAL_FEATURE_DIM, build_observation
from deck_rl.policy import MaskedPPOPolicy, load_policy, save_policy


def test_dynamic_action_policy_shapes_and_gradients() -> None:
    env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    actions = env.valid_actions()
    observation = build_observation(env.observe(), actions)
    assert observation.global_features.shape == (GLOBAL_FEATURE_DIM,)
    assert observation.action_features.shape == (len(actions), ACTION_FEATURE_DIM)
    assert observation.action_aircraft_index.shape == (len(actions),)
    assert observation.action_task_index.shape == (len(actions),)
    assert observation.action_site_index.shape == (len(actions),)
    assert observation.action_runway_index.shape == (len(actions),)
    assert observation.global_features[8] == len(env.observe().aircraft) / 10.0
    policy = MaskedPPOPolicy(hidden_dim=32)
    assert policy.relation_aware
    logits, value = policy(observation)
    assert logits.shape == (len(actions),)
    assert value.ndim == 0
    loss = -torch.log_softmax(logits, dim=0)[0] + value.square()
    loss.backward()
    assert any(parameter.grad is not None for parameter in policy.parameters())
    assert policy.action_scorer[0].weight.grad is not None


def test_action_relations_point_to_the_exact_actor_task_and_target() -> None:
    env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    state = env.observe()
    actions = env.legal_actions()
    observation = build_observation(state, actions)

    task_action_index = next(
        index for index, action in enumerate(actions)
        if action.aircraft_id == "P06" and action.task_type == "fuel"
    )
    actor_index = int(observation.action_aircraft_index[task_action_index])
    task_index = int(observation.action_task_index[task_action_index])
    assert state.aircraft[actor_index].id == "P06"
    assert state.tasks[task_index].aircraft_id == "P06"
    assert state.tasks[task_index].task_type == "fuel"
    assert observation.action_site_index[task_action_index] == -1
    assert observation.action_runway_index[task_action_index] == -1

    parking_env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    advance = next(
        action for action in parking_env.legal_actions() if action.kind.value == "advance"
    )
    parking_env.step(advance)
    parking_state = parking_env.observe()
    parking_actions = parking_env.legal_actions()
    parking_observation = build_observation(parking_state, parking_actions)
    parking_action_index = next(
        index for index, action in enumerate(parking_actions)
        if action.target_id is not None and action.kind.value == "park"
    )
    site_index = int(parking_observation.action_site_index[parking_action_index])
    assert parking_state.sites[site_index].id == parking_actions[parking_action_index].target_id


def test_legacy_flat_action_checkpoint_remains_loadable(tmp_path) -> None:
    path = tmp_path / "legacy.pt"
    legacy = MaskedPPOPolicy(hidden_dim=16, relation_aware=False)
    save_policy(legacy, str(path))

    loaded = load_policy(str(path))

    assert not loaded.relation_aware
    env = DeckOperationEnv(load_scenario("configs/ford_one_stop.yaml"))
    actions = env.candidate_actions()
    logits, _ = loaded(build_observation(env.observe(), actions))
    assert logits.shape == (len(actions),)

    upgraded = load_policy(str(path), upgrade_relations=True)
    assert upgraded.relation_aware
    upgraded_logits, _ = upgraded(build_observation(env.observe(), actions))
    assert upgraded_logits.shape == (len(actions),)
    assert torch.equal(
        upgraded.encoder.aircraft_encoder[0].weight,
        legacy.encoder.aircraft_encoder[0].weight,
    )
