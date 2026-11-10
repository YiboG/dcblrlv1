"""Fleet-level capacity acceptance for integrated layout profiles.

A layout can look generous while a ten- or fifteen-aircraft fleet still cannot
use it: recovery berths may be fewer than recovered aircraft, a launch queue
may be shorter than the launch wave, or every site may depend on one corridor.
This module turns those requirements into explicit, reportable checks that run
before an environment is constructed.

The capacity numbers are declared by configuration and bounded by the sites
that actually fit a complete aircraft envelope.  They are simultaneous-occupancy
limits, not claims that an arbitrary assignment can always be packed -- that
question remains a planning problem.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from .config import ScenarioConfig
from .domain import AircraftDefinition, SiteRole
from .layout import KIND_CORRIDOR, KIND_ZONE, LayoutGraph
from .reachability import ReachabilityIndex


@dataclass(frozen=True)
class CapacityReport:
    """Required versus available capacity for one fleet on one layout."""

    fleet_size: int
    movable_aircraft: int
    recovery_required: int
    recovery_capacity: int
    support_required: int
    support_capacity: int
    relocation_required: int
    relocation_capacity: int
    tow_staging_capacity: int
    launch_required: int
    launch_staging_capacity: int
    launch_queue_capacity: int
    max_concurrent_launch_taxi: int
    corridor_count: int
    main_corridor_capacity: int
    backup_corridor_capacity: int
    per_type_requirements: dict[str, tuple[int, int]] = field(default_factory=dict)
    failures: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return not self.failures

    def raise_if_invalid(self) -> None:
        if self.failures:
            raise ValueError(
                "layout capacity is insufficient: " + "; ".join(self.failures)
            )


@dataclass(frozen=True)
class SiteReachabilityReport:
    """Probed forward/reverse planning results for the fleet's airframes."""

    forward_checks: tuple[tuple[str, str, bool], ...] = ()
    reverse_checks: tuple[tuple[str, str, bool], ...] = ()
    failures: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return not self.failures

    def raise_if_invalid(self) -> None:
        if self.failures:
            raise ValueError(
                "layout reachability is insufficient: " + "; ".join(self.failures)
            )


def validate_capacity(
    config: ScenarioConfig,
    layout: LayoutGraph,
    fleet: Iterable[AircraftDefinition],
    *,
    require_backup_corridor: bool = True,
) -> CapacityReport:
    """Compare a fleet's needs against declared roles, capacities and corridors."""

    fleet = tuple(fleet)
    movable = tuple(aircraft for aircraft in fleet if aircraft.movable)
    recovered = tuple(aircraft for aircraft in fleet if aircraft.recovery_order is not None)
    launch = tuple(aircraft for aircraft in fleet if aircraft.launch_required)
    relocations = tuple(aircraft for aircraft in fleet if aircraft.relocation_required)

    recovery_capacity = _role_capacity(layout, SiteRole.RECOVERY_SLOT)
    support_capacity = _role_capacity(layout, SiteRole.SUPPORT_SLOT)
    relocation_capacity = _role_capacity(layout, SiteRole.RELOCATION_TARGET)
    tow_staging_capacity = _role_capacity(layout, SiteRole.TOW_STAGING)
    launch_staging_capacity = _role_capacity(layout, SiteRole.LAUNCH_STAGING)

    corridors = sorted(
        (
            node
            for node in layout.nodes.values()
            if node.kind == KIND_CORRIDOR
        ),
        key=lambda node: (-node.capacity, node.node_id),
    )
    main_capacity = corridors[0].capacity if corridors else 0
    backup_capacity = corridors[1].capacity if len(corridors) > 1 else 0

    failures: list[str] = []
    if not layout.explicit:
        failures.append(
            "layout profile is not explicit; roles and capacities are derived "
            "from the legacy site pool and cannot be accepted as a fleet capacity"
        )
    if len(recovered) > recovery_capacity:
        failures.append(
            f"recovery: {len(recovered)} recovered aircraft exceed "
            f"declared recovery capacity {recovery_capacity}"
        )
    if len(movable) > support_capacity:
        failures.append(
            f"support: {len(movable)} movable aircraft exceed "
            f"declared support-slot capacity {support_capacity}"
        )
    if len(relocations) > relocation_capacity:
        failures.append(
            f"relocation: {len(relocations)} aircraft require relocation but only "
            f"{relocation_capacity} relocation-target places are declared"
        )
    if len(launch) > launch_staging_capacity:
        failures.append(
            f"launch: {len(launch)} launch-required aircraft exceed "
            f"launch-staging capacity {launch_staging_capacity}"
        )
    if corridors and main_capacity < 1:
        failures.append("corridor: the primary corridor capacity must be positive")
    if require_backup_corridor:
        if not corridors:
            failures.append("corridor: layout declares no corridor")
        elif backup_capacity < 1:
            failures.append(
                "corridor: no independent backup corridor with positive capacity"
            )

    per_type: dict[str, tuple[int, int]] = {}
    movable_by_type = Counter(aircraft.type_name for aircraft in movable)
    recovered_by_type = Counter(aircraft.type_name for aircraft in recovered)
    for type_name in sorted(movable_by_type):
        if type_name not in config.aircraft_types:
            failures.append(f"{type_name}: aircraft type is not configured")
            continue
        sites = len(layout.available_sites(type_name, SiteRole.SUPPORT_SLOT))
        required = movable_by_type[type_name]
        per_type[type_name] = (required, sites)
        if required > sites:
            failures.append(
                f"{type_name}: {required} movable aircraft exceed the {sites} "
                "support-capable sites that fit this airframe"
            )
        recovery_sites = len(layout.available_sites(type_name, SiteRole.RECOVERY_SLOT))
        recovered_count = recovered_by_type[type_name]
        if recovered_count > recovery_sites:
            failures.append(
                f"{type_name}: {recovered_count} recovered aircraft exceed the "
                f"{recovery_sites} recovery-capable sites that fit this airframe"
            )

    if layout.explicit and config.layout is not None:
        used_roles = {
            zone for zone, spec in config.layout.zones.items() if spec.roles
        }
        for node in layout.nodes.values():
            if node.kind != KIND_ZONE or node.zone not in used_roles:
                continue
            if not config.layout.zones[node.zone].access_corridors:
                failures.append(
                    f"zone {node.zone}: declares roles but no access corridor"
                )

    return CapacityReport(
        fleet_size=len(fleet),
        movable_aircraft=len(movable),
        recovery_required=len(recovered),
        recovery_capacity=recovery_capacity,
        support_required=len(movable),
        support_capacity=support_capacity,
        relocation_required=len(relocations),
        relocation_capacity=relocation_capacity,
        tow_staging_capacity=tow_staging_capacity,
        launch_required=len(launch),
        launch_staging_capacity=launch_staging_capacity,
        launch_queue_capacity=launch_staging_capacity,
        max_concurrent_launch_taxi=config.max_concurrent_launch_taxi,
        corridor_count=len(corridors),
        main_corridor_capacity=main_capacity,
        backup_corridor_capacity=backup_capacity,
        per_type_requirements=per_type,
        failures=tuple(failures),
    )


def require_capacity(
    config: ScenarioConfig,
    layout: LayoutGraph,
    fleet: Iterable[AircraftDefinition],
    *,
    require_backup_corridor: bool = True,
) -> CapacityReport:
    """Return a capacity report, raising before environment construction if invalid."""

    report = validate_capacity(
        config,
        layout,
        fleet,
        require_backup_corridor=require_backup_corridor,
    )
    report.raise_if_invalid()
    return report


def validate_site_reachability(
    config: ScenarioConfig,
    layout: LayoutGraph,
    fleet: Iterable[AircraftDefinition],
    *,
    index: ReachabilityIndex | None = None,
    probe_limit: int | None = 2,
) -> SiteReachabilityReport:
    """Probe that recovery slots and relocation targets are physically usable.

    ``probe_limit`` bounds the static planning work; ``None`` checks every
    site and is intended for offline experiments rather than test runs.  A
    failure here means an airframe has no probed forward entry to any recovery
    slot, or no probed reverse path from its first reachable slot to any
    relocation target.
    """

    fleet = tuple(fleet)
    index = index if index is not None else ReachabilityIndex.from_scenario(config, layout=layout)
    types = sorted({aircraft.type_name for aircraft in fleet if aircraft.movable})
    forward_checks: list[tuple[str, str, bool]] = []
    reverse_checks: list[tuple[str, str, bool]] = []
    failures: list[str] = []
    for type_name in types:
        entry = layout.entry_node(SiteRole.RECOVERY_ENTRY)
        recovery_slots = layout.available_sites(type_name, SiteRole.RECOVERY_SLOT)
        if probe_limit is not None:
            recovery_slots = recovery_slots[:probe_limit]
        if not recovery_slots:
            failures.append(f"{type_name}: no recovery slot fits this airframe")
            continue
        reachable_slot = None
        for slot in recovery_slots:
            result = index.get(
                entry.node_id, slot.node_id, type_name, allow_reverse=False
            )
            forward_checks.append((entry.node_id, slot.node_id, result.success))
            if result.success and reachable_slot is None:
                reachable_slot = slot
        if reachable_slot is None:
            failures.append(
                f"{type_name}: no probed recovery slot is reachable forward from "
                f"{entry.node_id}"
            )
            continue
        relocation_targets = layout.available_sites(type_name, SiteRole.RELOCATION_TARGET)
        if probe_limit is not None:
            relocation_targets = relocation_targets[:probe_limit]
        if not relocation_targets:
            failures.append(f"{type_name}: no relocation target fits this airframe")
            continue
        reverse_success = False
        for target in relocation_targets:
            result = index.get(
                reachable_slot.node_id,
                target.node_id,
                type_name,
                allow_reverse=True,
            )
            reverse_checks.append(
                (reachable_slot.node_id, target.node_id, result.success)
            )
            reverse_success = reverse_success or result.success
        if not reverse_success:
            failures.append(
                f"{type_name}: no probed relocation target is reachable in reverse "
                f"from {reachable_slot.node_id}"
            )
    return SiteReachabilityReport(
        forward_checks=tuple(forward_checks),
        reverse_checks=tuple(reverse_checks),
        failures=tuple(failures),
    )


def _role_capacity(layout: LayoutGraph, role: SiteRole) -> int:
    return sum(
        node.capacity
        for node in layout.nodes.values()
        if node.kind == KIND_ZONE and role in node.roles
    )
