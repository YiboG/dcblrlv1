from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from deck_rl import load_scenario
from deck_rl.domain import ActionKind, SiteRole
from deck_rl.env import DeckOperationEnv
from deck_rl.graph_observation import (
    ACTION_FEATURE_DIM,
    EDGE_TYPE_NAMES,
    NODE_FEATURE_DIMS,
    NODE_TYPE_NAMES,
    build_graph_observation,
)
from deck_rl.layout import LayoutGraph


FAST_CONFIG = "configs/integrated_layout_8_fast.yaml"
LAYOUT_CONFIGS = (
    ("configs/integrated_layout_8.yaml", 8),
    ("configs/integrated_layout_10.yaml", 10),
    ("configs/integrated_layout_15.yaml", 15),
)


def _env_at_first_arrival(config_path: str = FAST_CONFIG) -> tuple[DeckOperationEnv, LayoutGraph]:
    config = load_scenario(config_path)
    env = DeckOperationEnv(config, seed=0)
    while not env.pending_arrivals and env.events:
        env._advance_to_next_event()
    return env, LayoutGraph.from_scenario(config)


@pytest.mark.parametrize(("config_path", "fleet_size"), LAYOUT_CONFIGS)
def test_graph_nodes_and_actions_scale_with_the_fleet(config_path: str, fleet_size: int) -> None:
    config = load_scenario(config_path)
    env = DeckOperationEnv(config, seed=0)
    layout = LayoutGraph.from_scenario(config)
    actions = env.candidate_actions()
    observation = build_graph_observation(env.observe(), actions, layout)
    state = env.observe()

    assert observation.schema_version == 1
    assert observation.node_count == len(state.aircraft) + len(state.tasks) + len(state.sites) + 3 + 3 + len(state.runways) + len(state.resources) + 1
    counts = {
        name: stop - start for name, start, stop in observation.type_slices
    }
    assert counts["aircraft"] == fleet_size
    assert counts["task"] == len(state.tasks)
    assert counts["site"] == len(state.sites)
    assert counts["zone"] == 3
    assert counts["corridor"] == 3
    assert counts["runway"] == len(state.runways)
    assert counts["resource"] == len(state.resources)
    assert counts["global"] == 1
    assert observation.action_count == len(actions)
    assert observation.action_features.shape == (len(actions), ACTION_FEATURE_DIM)
    assert set(np.unique(observation.node_type_ids).tolist()) <= set(range(len(NODE_TYPE_NAMES)))
    assert observation.edge_index.shape == (2, observation.edge_type_ids.shape[0])
    assert observation.edge_index.min() >= 0
    assert observation.edge_index.max() < observation.node_count
    assert set(np.unique(observation.edge_type_ids).tolist()) <= set(range(len(EDGE_TYPE_NAMES)))
    for name, dim in NODE_FEATURE_DIMS.items():
        start, stop = observation.slice_for(name)
        assert stop > start
        assert observation.node_features[start:stop, dim:].sum() == 0.0


def test_node_order_does_not_change_graph_semantics() -> None:
    env, layout = _env_at_first_arrival()
    state = env.observe()
    actions = tuple(env._parking_actions_for_aircraft("P01", limit=3, probe_multiplier=1))
    actions = actions + (env.candidate_actions()[-1],)
    first = build_graph_observation(state, actions, layout)

    permuted_state = replace(
        state,
        sites=tuple(reversed(state.sites)),
        tasks=tuple(reversed(state.tasks)),
    )
    second = build_graph_observation(permuted_state, actions, layout)

    def by_name(observation):
        return {
            name: observation.node_features[index]
            for index, name in enumerate(observation.node_names)
        }

    first_nodes, second_nodes = by_name(first), by_name(second)
    assert set(first_nodes) == set(second_nodes)
    for name in first_nodes:
        np.testing.assert_allclose(first_nodes[name], second_nodes[name], atol=1e-6)

    def edge_signature(observation):
        names = observation.node_names
        return sorted(
            (names[source], names[target], EDGE_TYPE_NAMES[edge_type])
            for source, target, edge_type in zip(
                observation.edge_index[0],
                observation.edge_index[1],
                observation.edge_type_ids,
            )
        )

    assert edge_signature(first) == edge_signature(second)
    first_targets = [first.node_names[index] for index in first.action_target_index]
    second_targets = [second.node_names[index] for index in second.action_target_index]
    assert first_targets == second_targets
    np.testing.assert_allclose(first.action_features, second.action_features, atol=1e-6)


def test_parking_action_features_point_at_recovery_sites() -> None:
    env, layout = _env_at_first_arrival()
    actions = tuple(env._parking_actions_for_aircraft("P01", limit=3, probe_multiplier=1))
    assert actions
    observation = build_graph_observation(env.observe(), actions, layout)
    for index, action in enumerate(actions):
        node_index = int(observation.action_target_index[index])
        assert node_index >= 0
        node = layout.nodes[observation.node_names[node_index].split(":", 1)[1]]
        assert SiteRole.RECOVERY_SLOT in node.roles
        assert observation.node_names[node_index].startswith("site:")


def test_action_reachability_summary_uses_the_explicit_index() -> None:
    env, layout = _env_at_first_arrival()
    actions = tuple(
        env._parking_actions_for_aircraft("P01", limit=4, probe_multiplier=1)[:2]
    )
    assert len(actions) >= 1

    class _StubReachability:
        def get(self, origin, target, aircraft_type, *, allow_reverse=False):
            return SimpleNamespace(success=target.endswith("1"))

    observation = build_graph_observation(
        env.observe(), actions, layout, _StubReachability()
    )
    for index, action in enumerate(actions):
        expected = 1.0 if action.target_id.endswith("1") else 0.0
        assert observation.action_features[index, -1] == pytest.approx(expected)


def test_graph_encoding_is_deterministic() -> None:
    env, layout = _env_at_first_arrival()
    actions = tuple(env.candidate_actions())
    first = build_graph_observation(env.observe(), actions, layout)
    second = build_graph_observation(env.observe(), actions, layout)
    np.testing.assert_array_equal(first.node_features, second.node_features)
    np.testing.assert_array_equal(first.edge_index, second.edge_index)
    np.testing.assert_array_equal(first.action_features, second.action_features)
