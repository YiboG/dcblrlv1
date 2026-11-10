from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl import load_scenario
from deck_rl.geometry import (
    aircraft_polygon,
    polygon_contains_polygon,
    polygons_intersect,
)


LAYOUT_CONFIG = "configs/integrated_layout_8.yaml"
LEGACY_CONFIG = "configs/ford_one_stop.yaml"


def _graph(config_path: str = LAYOUT_CONFIG):
    from deck_rl.layout import LayoutGraph

    return LayoutGraph.from_scenario(load_scenario(config_path))


def test_layout_roles_and_capacity_are_explicit() -> None:
    from deck_rl.layout import SiteRole

    config = load_scenario(LAYOUT_CONFIG)
    graph = _graph()
    recovery = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)
    launch = graph.available_sites("F35C", SiteRole.LAUNCH_STAGING)
    assert recovery
    assert launch
    assert all(node.capacity >= 1 for node in recovery)
    assert graph.zone_capacity("bow_recovery") >= 3
    assert graph.zone_capacity("bow_recovery") == config.layout.zones["bow_recovery"].capacity


def test_site_roles_are_inherited_from_their_zone() -> None:
    from deck_rl.layout import SiteRole

    graph = _graph()
    recovery = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)
    assert all(node.zone in {"bow_recovery", "starboard_transition"} for node in recovery)
    stern_sites = graph.sites_in_zone("stern_transition")
    assert stern_sites
    assert all(SiteRole.RECOVERY_SLOT not in node.roles for node in stern_sites)
    assert all(SiteRole.RELOCATION_TARGET in node.roles for node in stern_sites)


def test_corridor_blocking_is_symmetric_and_explicit() -> None:
    from deck_rl.layout import SiteRole

    graph = _graph()
    first = next(node for node in graph.nodes.values() if SiteRole.RECOVERY_SLOT in node.roles)
    assert isinstance(first.blocks, frozenset)
    assert all(blocked_id in graph.nodes for blocked_id in first.blocks)

    corridor = graph.nodes["corridor:stern_lane"]
    assert corridor.capacity == 1
    assert "zone:stern_transition" in corridor.blocks
    stern_site = graph.sites_in_zone("stern_transition")[0]
    assert stern_site.node_id in corridor.blocks
    assert "corridor:stern_lane" in stern_site.blocks
    assert "corridor:stern_lane" in graph.nodes["zone:stern_transition"].blocks
    for node in graph.nodes.values():
        for blocked_id in node.blocks:
            assert node.node_id in graph.nodes[blocked_id].blocks


def test_corridor_access_is_declared_per_zone() -> None:
    from deck_rl.layout import SiteRole

    graph = _graph()
    bow_site = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)[0]
    assert bow_site.access_corridors == frozenset({"corridor:bow_lane"})
    assert "corridor:bow_lane" in graph.nodes[bow_site.node_id].access_corridors
    assert graph.corridor_capacity("bow_lane") == 2


def test_site_support_is_derived_from_the_full_aircraft_footprint() -> None:
    from deck_rl.layout import SiteRole

    config = load_scenario(LAYOUT_CONFIG)
    graph = _graph()
    for node in graph.sites_in_zone("bow_recovery"):
        assert node.supported_types - set(config.aircraft_types) == frozenset()
        for type_name in node.supported_types:
            footprint = aircraft_polygon(
                node.pose,
                config.aircraft_types[type_name],
                config.safety_margin_m,
            )
            assert polygon_contains_polygon(config.parking_zones[node.zone], footprint)
            assert all(
                not polygons_intersect(footprint, obstacle)
                for obstacle in config.deck_obstacles.values()
            )
    assert graph.available_sites("E2C", SiteRole.RECOVERY_SLOT)
    assert {
        node.node_id
        for node in graph.available_sites("E2C", SiteRole.RECOVERY_SLOT)
    } <= {
        node.node_id
        for node in graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)
    }


def test_corridor_conflicts_are_static_geometry() -> None:
    graph = _graph()
    for node in graph.nodes.values():
        if node.kind != "site":
            continue
        assert isinstance(node.corridor_conflicts, frozenset)
        assert all(
            corridor_id in graph.nodes
            and graph.nodes[corridor_id].kind == "corridor"
            for corridor_id in node.corridor_conflicts
        )
    assert any(
        node.corridor_conflicts for node in graph.sites_in_zone("bow_recovery")
    )


def test_recovery_and_runway_entries_are_explicit() -> None:
    from deck_rl.layout import SiteRole

    config = load_scenario(LAYOUT_CONFIG)
    graph = _graph()
    recovery_entry = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    assert (recovery_entry.pose.x, recovery_entry.pose.y) == pytest.approx(
        (config.ideal_recovery_pose.x, config.ideal_recovery_pose.y)
    )
    runways = graph.runway_nodes()
    assert {node.node_id for node in runways} == {
        f"runway:{runway_id}" for runway_id in config.runways
    }
    assert all(SiteRole.RUNWAY_ENTRY in node.roles for node in runways)


def test_legacy_profiles_are_converted_without_explicit_roles() -> None:
    from deck_rl.layout import SiteRole

    config = load_scenario(LEGACY_CONFIG)
    graph = _graph(LEGACY_CONFIG)
    assert graph.explicit is False
    recovery = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)
    assert recovery
    assert graph.zone_capacity("bow_recovery") == sum(
        1
        for site in config.sites.values()
        if site.zone == "bow_recovery" and site.source == "sampled"
    )
    assert graph.entry_node(SiteRole.RECOVERY_ENTRY)
    assert graph.runway_nodes()
    assert all(not node.access_corridors for node in graph.nodes.values())


def test_layout_rejects_unknown_role_before_environment_construction() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    zones = dict(config.layout.zones)
    zones["bow_recovery"] = replace(
        zones["bow_recovery"],
        roles=("recovery_slot", "helicopter_slot"),
    )
    broken = replace(config, layout=replace(config.layout, zones=zones))
    with pytest.raises(ValueError, match="role"):
        broken.validate()


def test_layout_rejects_corridor_outside_the_deck() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    corridors = dict(config.layout.corridors)
    corridors["bow_lane"] = replace(
        corridors["bow_lane"],
        points_m=((135.7, 61.9), (500.0, 61.9)),
    )
    broken = replace(config, layout=replace(config.layout, corridors=corridors))
    with pytest.raises(ValueError, match="bow_lane"):
        broken.validate()


def test_layout_rejects_unknown_corridor_and_zone_references() -> None:
    config = load_scenario(LAYOUT_CONFIG)
    zones = dict(config.layout.zones)
    zones["bow_recovery"] = replace(
        zones["bow_recovery"],
        access_corridors=("missing_lane",),
    )
    broken = replace(config, layout=replace(config.layout, zones=zones))
    with pytest.raises(ValueError, match="missing_lane"):
        broken.validate()


def test_layout_capacity_cannot_exceed_its_available_sites() -> None:
    from deck_rl.layout import LayoutGraph

    config = load_scenario(LAYOUT_CONFIG)
    zones = dict(config.layout.zones)
    zones["bow_recovery"] = replace(zones["bow_recovery"], capacity=10_000)
    broken = replace(config, layout=replace(config.layout, zones=zones))
    broken.validate()
    with pytest.raises(ValueError, match="bow_recovery"):
        LayoutGraph.from_scenario(broken)
