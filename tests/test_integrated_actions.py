from __future__ import annotations

from dataclasses import replace

from deck_rl import load_scenario
from deck_rl.domain import Action, ActionKind, SiteRole
from deck_rl.env import DeckOperationEnv
from deck_rl.integrated_actions import IntegratedActionMask
from deck_rl.layout import LayoutGraph


LAYOUT_CONFIG = "configs/integrated_layout_8.yaml"
LEGACY_CONFIG = "configs/ford_one_stop.yaml"


def _env_at_first_arrival(config_path: str = LAYOUT_CONFIG) -> DeckOperationEnv:
    config = load_scenario(config_path)
    env = DeckOperationEnv(config, seed=0)
    while not env.pending_arrivals and env.events:
        env._advance_to_next_event()
    assert env.pending_arrivals
    return env


def _parking_actions(env: DeckOperationEnv, aircraft_id: str, limit: int = 4) -> list[Action]:
    """Enumerate a bounded set of already-planned parking candidates."""

    return env._parking_actions_for_aircraft(
        aircraft_id, limit=limit, probe_multiplier=1
    )


def _lane_through_bow_site():
    """Return a config whose bow lane crosses one concrete bow site."""

    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    site = next(
        node
        for node in graph.available_sites("J15", SiteRole.RECOVERY_SLOT)
        if node.pose.x < 300.0
    )
    corridors = dict(config.layout.corridors)
    corridors["bow_lane"] = replace(
        corridors["bow_lane"],
        capacity=1,
        points_m=(
            (site.pose.x, site.pose.y),
            (site.pose.x + 5.0, site.pose.y),
        ),
    )
    modified = replace(config, layout=replace(config.layout, corridors=corridors))
    graph = LayoutGraph.from_scenario(modified)
    return modified, graph, graph.site_node(site.node_id)


def test_environment_parking_candidates_follow_declared_roles() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    actions = _parking_actions(env, "P01")
    assert actions
    for action in actions:
        node = graph.nodes[action.target_id]
        assert SiteRole.RECOVERY_SLOT in node.roles
        assert "J15" in node.supported_types
        assert node.zone in config.environment.recovery_parking_zones


def test_mask_rejects_site_without_recovery_role() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    stern_site = graph.sites_in_zone("stern_transition")[0].node_id
    reason = mask.explain(env, Action(ActionKind.PARK, "P01", stern_site))
    assert reason is not None and "recovery_slot" in reason


def test_mask_rejects_site_that_does_not_fit_the_airframe() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    small_site = next(
        node
        for node in graph.available_sites("J15", SiteRole.RECOVERY_SLOT)
        if "E2C" not in node.supported_types
    )
    reason = mask.explain(env, Action(ActionKind.PARK, "P04", small_site.node_id))
    assert reason is not None and "E2C" in reason


def test_zone_capacity_blocks_additional_parking() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    action = _parking_actions(env, "P01", limit=4)[0]
    zone = graph.nodes[action.target_id].zone
    capacity = graph.zone_capacity(zone)
    other_ids = [aid for aid in env.aircraft if aid != action.aircraft_id]
    assert len(other_ids) >= capacity
    sites = [
        node.node_id
        for node in graph.sites_in_zone(zone)
        if node.node_id != action.target_id
    ][:capacity]
    for index, site_id in enumerate(sites):
        env.site_occupants[site_id] = other_ids[index]
    reason = mask.explain(env, action)
    assert reason is not None and "capacity" in reason


def test_parking_that_seals_a_lane_is_rejected() -> None:
    config, graph, site = _lane_through_bow_site()
    assert "corridor:bow_lane" in site.corridor_conflicts
    env = DeckOperationEnv(config, seed=0)

    mask = IntegratedActionMask(config, graph)
    reason = mask.explain(env, Action(ActionKind.PARK, "P01", site.node_id))
    assert reason is not None and "seal corridor" in reason


def test_lane_seal_falls_back_instead_of_creating_a_deadlock() -> None:
    config, graph, site = _lane_through_bow_site()
    env = DeckOperationEnv(config, seed=0)
    mask = IntegratedActionMask(config, graph)
    action = Action(ActionKind.PARK, "P01", site.node_id)
    assert mask.filter(env, [action]) == (action,)


def test_a_full_lane_keeps_its_last_transit_slot() -> None:
    config, graph, site = _lane_through_bow_site()
    env = DeckOperationEnv(config, seed=0)
    mask = IntegratedActionMask(config, graph)
    action = Action(ActionKind.PARK, "P01", site.node_id)
    # The lane has capacity 1, so no parked aircraft may occupy it at all.
    env.site_occupants[site.node_id] = "P02"
    reason = mask.explain(env, action)
    assert reason is not None and "seal corridor" in reason


def test_launch_actions_use_scenario_runway_ids() -> None:
    """Environment launch actions name ``CAT1``; layout nodes are ``runway:CAT1``."""

    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    assert mask.explain(env, Action(ActionKind.LAUNCH, "P02", "CAT1")) is None
    reason = mask.explain(env, Action(ActionKind.LAUNCH, "P02", "MISSING"))
    assert reason is not None and "runway" in reason


def test_advance_and_tasks_are_never_layout_filtered() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    assert mask.explain(env, Action(ActionKind.ADVANCE)) is None


def test_filter_does_not_mutate_environment_state() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    graph = LayoutGraph.from_scenario(config)
    env = _env_at_first_arrival()
    mask = IntegratedActionMask(config, graph)
    park = _parking_actions(env, "P01", limit=3)
    before = env.state_key()
    mask.filter(env, park)
    assert env.state_key() == before


def test_legacy_profiles_keep_their_catalogue_and_mask_flag_off() -> None:
    config = load_scenario(LEGACY_CONFIG)
    env = DeckOperationEnv(config, seed=0)
    while not env.pending_arrivals and env.events:
        env._advance_to_next_event()
    assert config.environment.integrated_action_mask is False
    mask = IntegratedActionMask.from_env(env)
    action = Action(ActionKind.ADVANCE)
    assert mask.filter(env, [action]) == (action,)
    assert mask.explain(env, action) is None


def test_integrated_profiles_enable_the_layout_mask() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    assert config.environment.integrated_action_mask is True
    env = DeckOperationEnv(config, seed=0)
    assert env._filter_integrated_actions([Action(ActionKind.ADVANCE)])
