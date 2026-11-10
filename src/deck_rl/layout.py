"""Explicit layout roles, zone capacities, corridors and access relations.

The environment historically treated every sampled coordinate inside a
"recovery parking zone" as interchangeable.  On a crowded deck that is false:
a position may be reachable now yet seal a corridor for every later recovery.
This module turns the implicit layout into an explicit graph:

* parking sites inherit declared roles from their zone and are only offered
  when the complete aircraft envelope fits inside the zone and clear of fixed
  obstacles;
* zones and corridors carry hard capacities;
* corridors declare which zones they serve and which are blocked while the
  corridor is occupied;
* recovery and runway entries are first-class nodes.

Legacy profiles have no ``layout`` section.  They are converted to the same
graph structure with a single ``recovery_slot`` role per recovery zone and
zone capacities equal to their site count, so nothing about their behaviour or
config fingerprint changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from .config import LayoutCorridorConfig, ScenarioConfig
from .domain import ParkingSite, Pose, SiteRole
from .geometry import (
    aircraft_polygon,
    heading_between,
    point_in_polygon,
    polygon_contains_polygon,
    polygons_intersect,
    segments_intersect,
)

__all__ = [
    "KIND_CORRIDOR",
    "KIND_ENTRY",
    "KIND_RUNWAY",
    "KIND_SITE",
    "KIND_ZONE",
    "LayoutGraph",
    "LayoutNode",
    "SiteRole",
]

KIND_SITE = "site"
KIND_ZONE = "zone"
KIND_CORRIDOR = "corridor"
KIND_ENTRY = "entry"
KIND_RUNWAY = "runway"


@dataclass(frozen=True)
class LayoutNode:
    """One addressable entity of the deck layout.

    ``blocks`` is a symmetric conflict relation: if parking this node makes
    ``other`` unavailable, then occupying ``other`` also denies this node.
    ``access_corridors`` is the numeric resource relation: every aircraft
    using the node consumes one unit of the named corridor's capacity without
    necessarily exhausting it.  ``corridor_conflicts`` names corridors whose
    centre line the parked aircraft's envelope actually covers: such a site
    occupies the lane while it remains parked.
    """

    node_id: str
    pose: Pose
    zone: str | None
    roles: frozenset[SiteRole]
    capacity: int
    blocks: frozenset[str] = frozenset()
    kind: str = KIND_SITE
    supported_types: frozenset[str] = frozenset()
    access_corridors: frozenset[str] = frozenset()
    corridor_conflicts: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LayoutGraph:
    """Role-, capacity- and corridor-aware view of one scenario layout."""

    nodes: Mapping[str, LayoutNode]
    explicit: bool
    aircraft_types: frozenset[str] = frozenset()

    # ------------------------------------------------------------------ build

    @classmethod
    def from_scenario(cls, config: ScenarioConfig) -> "LayoutGraph":
        explicit = config.layout is not None and config.layout.enabled
        recovery_zones = tuple(
            config.environment.recovery_parking_zones
            or (config.environment.recovery_parking_zone,)
        )
        relocation_zones = set(config.environment.relocation_target_zones)

        zone_roles: dict[str, frozenset[SiteRole]] = {}
        zone_capacity: dict[str, int] = {}
        zone_access: dict[str, frozenset[str]] = {}
        if explicit:
            for zone, spec in config.layout.zones.items():
                zone_roles[zone] = frozenset(SiteRole(role) for role in spec.roles)
                zone_capacity[zone] = spec.capacity
                zone_access[zone] = frozenset(
                    f"{KIND_CORRIDOR}:{corridor_id}"
                    for corridor_id in spec.access_corridors
                )
        else:
            for zone in config.parking_zones:
                roles = {SiteRole.SUPPORT_SLOT, SiteRole.LAUNCH_STAGING}
                if zone in recovery_zones:
                    roles.add(SiteRole.RECOVERY_SLOT)
                if zone in relocation_zones:
                    roles.add(SiteRole.RELOCATION_TARGET)
                zone_roles[zone] = frozenset(roles)
                zone_capacity[zone] = sum(
                    1
                    for site in config.sites.values()
                    if site.zone == zone and site.source == "sampled"
                )
                zone_access[zone] = frozenset()

        nodes: dict[str, LayoutNode] = {}

        for zone in sorted(config.parking_zones):
            if zone not in zone_roles:
                raise ValueError(
                    f"layout zone {zone} has no declared roles; an enabled layout "
                    "must describe every parking zone"
                )
            nodes[f"{KIND_ZONE}:{zone}"] = LayoutNode(
                node_id=f"{KIND_ZONE}:{zone}",
                pose=_zone_pose(config, zone),
                zone=zone,
                roles=zone_roles[zone],
                capacity=zone_capacity[zone],
                kind=KIND_ZONE,
            )

        corridor_specs = config.layout.corridors if explicit else {}
        supported_by_site: dict[str, frozenset[str]] = {}
        for site_id in sorted(config.sites):
            site = config.sites[site_id]
            if site.zone not in zone_roles:
                raise ValueError(
                    f"parking site {site_id} belongs to undeclared layout zone {site.zone}"
                )
            # Named anchors are legacy visual references and are never offered
            # as parking targets by the environment.  The graph mirrors the
            # selectable action space, so it does not invent nodes for them.
            if site.source != "sampled":
                continue
            supported = _supported_aircraft_types(config, site)
            supported_by_site[site_id] = supported
            nodes[site_id] = LayoutNode(
                node_id=site_id,
                pose=site.pose,
                zone=site.zone,
                roles=zone_roles[site.zone],
                capacity=1,
                kind=KIND_SITE,
                supported_types=supported,
                access_corridors=zone_access[site.zone],
                corridor_conflicts=_corridor_conflicts(
                    config, site, corridor_specs, supported
                ),
            )

        for corridor_id in sorted(corridor_specs):
            spec = corridor_specs[corridor_id]
            nodes[f"{KIND_CORRIDOR}:{corridor_id}"] = LayoutNode(
                node_id=f"{KIND_CORRIDOR}:{corridor_id}",
                pose=_corridor_pose(spec.points_m),
                zone=spec.zone,
                roles=frozenset({SiteRole.CORRIDOR}),
                capacity=spec.capacity,
                kind=KIND_CORRIDOR,
            )

        recovery_pose = (
            config.layout.recovery_entry_pose
            if explicit and config.layout.recovery_entry_pose is not None
            else config.ideal_recovery_pose
        )
        nodes[f"{KIND_ENTRY}:recovery"] = LayoutNode(
            node_id=f"{KIND_ENTRY}:recovery",
            pose=recovery_pose,
            zone=None,
            roles=frozenset({SiteRole.RECOVERY_ENTRY}),
            capacity=1,
            kind=KIND_ENTRY,
        )
        for runway_id in sorted(config.runways):
            nodes[f"{KIND_RUNWAY}:{runway_id}"] = LayoutNode(
                node_id=f"{KIND_RUNWAY}:{runway_id}",
                pose=config.runways[runway_id].entry_pose,
                zone=None,
                roles=frozenset({SiteRole.RUNWAY_ENTRY}),
                capacity=1,
                kind=KIND_RUNWAY,
            )

        blocks: dict[str, set[str]] = {node_id: set() for node_id in nodes}
        for corridor_id, spec in corridor_specs.items():
            corridor_node = f"{KIND_CORRIDOR}:{corridor_id}"
            for zone in spec.blocks_zones:
                targets = [f"{KIND_ZONE}:{zone}"]
                targets.extend(
                    node_id
                    for node_id, node in nodes.items()
                    if node.kind == KIND_SITE and node.zone == zone
                )
                for target in targets:
                    blocks[corridor_node].add(target)
                    blocks[target].add(corridor_node)
        nodes = {
            node_id: replace(node, blocks=frozenset(blocks[node_id]))
            for node_id, node in nodes.items()
        }

        graph = cls(
            nodes=nodes,
            explicit=explicit,
            aircraft_types=frozenset(config.aircraft_types),
        )
        graph._validate(config, explicit, supported_by_site)
        return graph

    def _validate(
        self,
        config: ScenarioConfig,
        explicit: bool,
        supported_by_site: Mapping[str, frozenset[str]],
    ) -> None:
        for node in self.nodes.values():
            for blocked_id in node.blocks:
                if blocked_id not in self.nodes:
                    raise ValueError(
                        f"layout node {node.node_id} blocks unknown node {blocked_id}"
                    )
        if not explicit:
            return
        usable_by_zone: dict[str, int] = {}
        for site_id, supported in supported_by_site.items():
            if supported:
                site = config.sites[site_id]
                usable_by_zone[site.zone] = usable_by_zone.get(site.zone, 0) + 1
        for zone, spec in config.layout.zones.items():
            usable = usable_by_zone.get(zone, 0)
            if spec.capacity > usable:
                raise ValueError(
                    f"layout zone {zone} capacity {spec.capacity} exceeds the "
                    f"{usable} sites that fit a configured aircraft type"
                )
            if usable == 0:
                raise ValueError(
                    f"layout zone {zone} declares roles but has no usable site"
                )

    # ------------------------------------------------------------------ query

    def site_node(self, site_id: str) -> LayoutNode:
        node = self.nodes.get(site_id)
        if node is None or node.kind != KIND_SITE:
            raise KeyError(f"unknown layout site: {site_id}")
        return node

    def sites_in_zone(self, zone: str) -> tuple[LayoutNode, ...]:
        return tuple(
            sorted(
                (
                    node
                    for node in self.nodes.values()
                    if node.kind == KIND_SITE and node.zone == zone
                ),
                key=lambda node: node.node_id,
            )
        )

    def available_sites(
        self, aircraft_type: str, role: SiteRole
    ) -> tuple[LayoutNode, ...]:
        """Return sites that declare ``role`` and fit ``aircraft_type``."""

        if aircraft_type not in self.aircraft_types:
            raise KeyError(f"unknown aircraft type: {aircraft_type}")
        role = SiteRole(role)
        return tuple(
            sorted(
                (
                    node
                    for node in self.nodes.values()
                    if node.kind == KIND_SITE
                    and role in node.roles
                    and aircraft_type in node.supported_types
                ),
                key=lambda node: node.node_id,
            )
        )

    def nodes_with_role(self, role: SiteRole) -> tuple[LayoutNode, ...]:
        role = SiteRole(role)
        return tuple(
            sorted(
                (node for node in self.nodes.values() if role in node.roles),
                key=lambda node: node.node_id,
            )
        )

    def entry_node(self, role: SiteRole) -> LayoutNode:
        candidates = [
            node
            for node in self.nodes_with_role(role)
            if node.kind in {KIND_ENTRY, KIND_RUNWAY}
        ]
        if not candidates:
            raise LookupError(f"layout has no entry node with role {role.value}")
        return candidates[0]

    def runway_nodes(self) -> tuple[LayoutNode, ...]:
        return tuple(
            sorted(
                (node for node in self.nodes.values() if node.kind == KIND_RUNWAY),
                key=lambda node: node.node_id,
            )
        )

    def zone_capacity(self, zone: str) -> int:
        node = self.nodes.get(f"{KIND_ZONE}:{zone}")
        if node is None:
            raise KeyError(f"unknown layout zone: {zone}")
        return node.capacity

    def corridor_capacity(self, corridor_id: str) -> int:
        node = self.nodes.get(f"{KIND_CORRIDOR}:{corridor_id}")
        if node is None:
            raise KeyError(f"unknown layout corridor: {corridor_id}")
        return node.capacity

    def blocked_node_ids(self, node_id: str) -> frozenset[str]:
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(f"unknown layout node: {node_id}")
        return node.blocks


def _zone_pose(config: ScenarioConfig, zone: str) -> Pose:
    polygon = config.parking_zones[zone]
    return Pose(
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
        0.0,
    )


def _corridor_pose(points: tuple[tuple[float, float], ...]) -> Pose:
    start = Pose(points[0][0], points[0][1], 0.0)
    end = Pose(points[1][0], points[1][1], 0.0)
    return Pose(start.x, start.y, heading_between(start, end))


def _supported_aircraft_types(
    config: ScenarioConfig, site: ParkingSite
) -> frozenset[str]:
    """Return aircraft types whose full envelope fits this parked position.

    A position that fits nobody is retained with an empty set: for a sampled
    candidate pool that is normal and merely means the pool point is unusable,
    while an explicitly authored anchor is rejected by graph validation.
    """

    headings = config.parking_sampling_zone_heading_options_deg.get(site.zone)
    if not headings:
        headings = (site.pose.heading_deg,)
    zone_polygon = config.parking_zones[site.zone]
    supported: list[str] = []
    for type_name in sorted(config.aircraft_types):
        aircraft_type = config.aircraft_types[type_name]
        for heading in headings:
            pose = Pose(site.pose.x, site.pose.y, float(heading))
            footprint = aircraft_polygon(pose, aircraft_type, config.safety_margin_m)
            if not polygon_contains_polygon(config.deck_polygon, footprint):
                continue
            if not polygon_contains_polygon(zone_polygon, footprint):
                continue
            if any(
                polygons_intersect(footprint, obstacle)
                for obstacle in config.deck_obstacles.values()
            ):
                continue
            supported.append(type_name)
            break
    return frozenset(supported)


def _corridor_conflicts(
    config: ScenarioConfig,
    site: ParkingSite,
    corridor_specs: Mapping[str, LayoutCorridorConfig],
    supported: frozenset[str],
) -> frozenset[str]:
    """Corridors whose centre line the parked envelope would cover.

    The largest supported airframe is used so the conflict relation is
    conservative: an airframe that fits the site is never larger than the one
    tested.  Touching the centre line counts as occupying the lane.
    """

    if not corridor_specs or not supported:
        return frozenset()
    largest_type = max(
        (config.aircraft_types[name] for name in supported),
        key=lambda aircraft_type: aircraft_type.length_m * aircraft_type.width_m,
    )
    headings = config.parking_sampling_zone_heading_options_deg.get(site.zone)
    if not headings:
        headings = (site.pose.heading_deg,)
    conflicts: set[str] = set()
    for corridor_id, spec in corridor_specs.items():
        corridor_node = f"{KIND_CORRIDOR}:{corridor_id}"
        for heading in headings:
            footprint = aircraft_polygon(
                Pose(site.pose.x, site.pose.y, float(heading)),
                largest_type,
                config.safety_margin_m,
            )
            if _polyline_intersects_polygon(spec.points_m, footprint):
                conflicts.add(corridor_node)
                break
    return frozenset(conflicts)


def _polyline_intersects_polygon(
    polyline: tuple[tuple[float, float], ...],
    polygon: tuple[tuple[float, float], ...],
) -> bool:
    for left, right in zip(polyline, polyline[1:]):
        for index in range(len(polygon)):
            if segments_intersect(
                left, right, polygon[index], polygon[(index + 1) % len(polygon)]
            ):
                return True
    return any(point_in_polygon(point, polygon) for point in polyline)
