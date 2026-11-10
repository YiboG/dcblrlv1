from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from typing import Any, Mapping

import yaml

from .contracts import CONFIG_SCHEMA_VERSION
from .domain import AircraftDefinition, AircraftType, ParkingSite, Pose, Runway, SiteRole
from .geometry import (
    point_in_polygon,
    polygon_contains_polygon,
    polygons_intersect,
)


Point = tuple[float, float]
MOVEMENT_OPERATIONS = frozenset({"relocate"})
GENERATION_CATEGORIES = frozenset({"launch_required", "movable_nonlaunch", "fixed"})


def _points(values: list[list[float]] | None) -> tuple[Point, ...]:
    return tuple((float(x), float(y)) for x, y in (values or []))


def _runway_area(entry: Pose, exit_pose: Pose, width_m: float) -> tuple[Point, ...]:
    """Build a rectangular occupied runway corridor from entry to exit."""

    dx, dy = exit_pose.x - entry.x, exit_pose.y - entry.y
    length = math.hypot(dx, dy)
    if length <= 0:
        raise ValueError("runway entry and exit must be different")
    nx, ny = -dy / length * width_m / 2.0, dx / length * width_m / 2.0
    return (
        (entry.x + nx, entry.y + ny),
        (exit_pose.x + nx, exit_pose.y + ny),
        (exit_pose.x - nx, exit_pose.y - ny),
        (entry.x - nx, entry.y - ny),
    )


def _sample_sites(
    zones: dict[str, tuple[Point, ...]],
    samples_per_zone: int,
    heading_options_deg: dict[str, tuple[float, ...]],
    zone_id_prefixes: dict[str, str],
    anchors: dict[str, ParkingSite],
    seed: int,
    grid_spacing_m: float | None = None,
) -> dict[str, ParkingSite]:
    """Draw deterministic parking coordinates from a continuous or grid catalogue.

    The sampled pool bounds the agent's otherwise variable-size action catalog,
    and is regenerated from the scenario seed.  Physical-v2 supplies an exact
    source layout spacing, in which case every coordinate comes from the
    global source grid (rather than a randomly offset lattice).  Aircraft
    footprint checks still run when a candidate is proposed.
    """

    sites = dict(anchors)
    rng = random.Random(seed)
    for zone_name, polygon in zones.items():
        min_x = min(point[0] for point in polygon)
        max_x = max(point[0] for point in polygon)
        min_y = min(point[1] for point in polygon)
        max_y = max(point[1] for point in polygon)
        coordinates: list[Point] = []
        if grid_spacing_m is not None:
            # The source coordinate origin is (0, 0); do not align a grid to
            # each individual parking-zone bound, which would create a subtly
            # different layout lattice at zone borders.
            min_ix = math.ceil(min_x / grid_spacing_m - 1e-9)
            max_ix = math.floor(max_x / grid_spacing_m + 1e-9)
            min_iy = math.ceil(min_y / grid_spacing_m - 1e-9)
            max_iy = math.floor(max_y / grid_spacing_m + 1e-9)
            for ix in range(min_ix, max_ix + 1):
                for iy in range(min_iy, max_iy + 1):
                    candidate = (ix * grid_spacing_m, iy * grid_spacing_m)
                    if point_in_polygon(candidate, polygon):
                        coordinates.append(candidate)
            rng.shuffle(coordinates)
            coordinates = coordinates[:samples_per_zone]
        else:
            attempts = 0
            attempt_limit = samples_per_zone * 100
            while len(coordinates) < samples_per_zone and attempts < attempt_limit:
                attempts += 1
                candidate = (rng.uniform(min_x, max_x), rng.uniform(min_y, max_y))
                if point_in_polygon(candidate, polygon):
                    coordinates.append(candidate)
        if len(coordinates) != samples_per_zone:
            raise ValueError(f"failed to sample {samples_per_zone} positions in zone {zone_name}")
        options = heading_options_deg[zone_name]
        for index, (x, y) in enumerate(coordinates, start=1):
            site_id = f"{zone_id_prefixes[zone_name]}{index:03d}"
            sites[site_id] = ParkingSite(
                id=site_id,
                zone=zone_name,
                pose=Pose(x, y, options[(index - 1) % len(options)]),
                source="sampled",
            )
    return sites


@dataclass(frozen=True)
class ScenarioGenerationConfig:
    """Configurable distribution used to derive one scenario from a seed."""

    enabled: bool
    recovery_count_range: tuple[int, int]
    recovery_interval_min: float
    recovery_min_distinct_types: int
    aircraft_type_weights: dict[str, float]
    recovered_launch_fraction_range: tuple[float, float]
    recovery_task_templates: dict[str, tuple[str, ...]]
    initial_deck_count_range: tuple[int, int]
    initial_min_distinct_types: int
    initial_site_zones: tuple[str, ...]
    initial_category_minimums: dict[str, int]
    initial_category_weights: dict[str, float]
    initial_task_templates: dict[str, tuple[str, ...]]
    fuel_tons_range: tuple[float, float]
    weapon_type_weights: dict[str, float]
    max_attempts: int


@dataclass(frozen=True)
class MotionPlannerConfig:
    """Deterministic motion-planner parameters controlled by scenario YAML."""

    dogleg_offsets_m: tuple[float, ...]
    final_heading_tolerance_deg: float
    tow_grid_resolution_m: float
    tow_grid_max_expansions: int
    tow_grid_goal_tolerance_factor: float
    # ``None`` preserves the frozen V1 direct/dog-leg planner.  The physical
    # v2 profile selects ``hybrid_astar`` explicitly.
    planner_mode: str | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    path_grid_resolution_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    heading_resolution_deg: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    motion_primitive_length_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    steer_angles_deg: tuple[float, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )
    hybrid_max_expansions: int | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    goal_position_tolerance_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    goal_heading_tolerance_deg: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    sipp_time_step_min: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    sipp_max_time_min: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    sipp_heuristic_weight: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    sipp_rotation_speed_deg_s: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    curve_model: str | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    curve_step_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    rrt_max_iterations: int | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    rrt_expansion_step_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    rrt_goal_connection_interval: int | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    rrt_goal_sample_rate: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass(frozen=True)
class ActionCatalogConfig:
    """Bounded candidate and feasibility-search parameters."""

    parking_candidate_probe_multiplier: int
    parking_future_branch_width: int
    recovery_feasibility_beam_width: int
    recovery_feasibility_branch_width: int
    deadlock_parking_probe_limit: int


@dataclass(frozen=True)
class EnvironmentTuningConfig:
    """Environment-side tunables that were historically embedded in code."""

    recovery_start_time_min: float
    recovery_parking_zone: str
    relocation_target_zones: tuple[str, ...]
    # Source parking areas are unlocked in this order.  Only the earliest area
    # still containing an unfinished required transport task may dispatch tow.
    relocation_zone_sequence: tuple[str, ...]
    relocation_prerequisite_tasks: tuple[str, ...]
    post_relocation_tasks: tuple[str, ...]
    relocation_resource: str
    motion_planner: MotionPlannerConfig
    action_catalog: ActionCatalogConfig
    # V1 profiles retain their frozen centre-line action catalogue.  Imported
    # cross-environment scenarios opt into this stronger final gate so every
    # exposed movement is checked with the complete aircraft envelope.
    enforce_full_aircraft_envelope: bool = field(
        default=False,
        metadata={"contract_omit_if_empty": True},
    )
    recovery_parking_zones: tuple[str, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )
    parking_reachability_check: bool = field(
        default=False,
        metadata={"contract_omit_if_empty": True},
    )
    # Opt-in layout mask: site roles, zone capacities and sealing checks become
    # hard filters over the environment's already-legal action catalogue.
    integrated_action_mask: bool = field(
        default=False,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass(frozen=True)
class LayoutZoneConfig:
    """Explicit role and capacity declaration for one parking zone."""

    roles: tuple[str, ...]
    capacity: int
    access_corridors: tuple[str, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass(frozen=True)
class LayoutCorridorConfig:
    """One declared traffic corridor with its own hard capacity."""

    zone: str
    capacity: int
    points_m: tuple[Point, ...]
    # Zones whose sites become unreachable while this corridor is occupied.
    blocks_zones: tuple[str, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass(frozen=True)
class LayoutSpec:
    """Opt-in layout layer: roles, zone capacities, corridors and entries.

    Legacy profiles omit this section entirely and keep their frozen
    fingerprints.  When enabled, every parking zone must be described
    explicitly; a site position without a declared role is not a legal target.
    """

    enabled: bool
    zones: dict[str, LayoutZoneConfig]
    corridors: dict[str, LayoutCorridorConfig]
    recovery_entry_pose: Pose | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    deck_nominal_dimensions_m: tuple[float, float]
    deck_polygon: tuple[Point, ...]
    deck_obstacles: dict[str, tuple[Point, ...]]
    parking_zones: dict[str, tuple[Point, ...]]
    sites: dict[str, ParkingSite]
    runways: dict[str, Runway]
    ideal_recovery_pose: Pose
    aircraft_types: dict[str, AircraftType]
    aircraft: tuple[AircraftDefinition, ...]
    resources: dict[str, int]
    support_enabled_operations: tuple[str, ...]
    support_task_precedence: dict[str, tuple[str, ...]]
    task_resources: dict[str, str]
    fuel_base_min: float
    fuel_per_ton_min: float
    weapon_duration_by_type_min: dict[str, float]
    ins_duration_min: float
    recovery_interval_min: float
    taxi_speed_mps: float
    tow_speed_mps: float
    recovery_max_turn_deg: float
    launch_max_turn_deg: float
    tow_max_turn_deg: float
    tow_collision_radius_m: float
    recovery_initial_straight_m: float
    launch_final_straight_m: float
    max_concurrent_launch_taxi: int
    safety_margin_m: float
    max_time_min: float
    deadlock_penalty: float
    max_relocation_targets: int
    max_parking_targets: int
    parking_lookahead_depth: int
    parking_sampling_enabled: bool
    parking_samples_per_zone: int
    parking_sampling_seed: int
    parking_sampling_zone_headings_deg: dict[str, float]
    parking_sampling_zone_id_prefixes: dict[str, str]
    environment: EnvironmentTuningConfig
    generation: ScenarioGenerationConfig | None = None
    tow_wheelbase_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    max_relocation_attempts: int | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    generation_seed: int | None = None
    # Appended with a default so existing keyword and positional constructors
    # remain source-compatible during the V1 contract-freeze stage.
    schema_version: int = CONFIG_SCHEMA_VERSION
    task_fixed_duration_min: dict[str, float] = field(
        default_factory=dict,
        metadata={"contract_omit_if_empty": True},
    )
    # A non-empty value exposes several allowed sampled headings per parking
    # zone.  Omitted for legacy profiles so their V1 fingerprints stay frozen.
    parking_sampling_zone_heading_options_deg: dict[str, tuple[float, ...]] = field(
        default_factory=dict,
        metadata={"contract_omit_if_empty": True},
    )
    # Optional source-layout constraint: a recovered aircraft must be oriented
    # within this angle of its ray from the recovery point.  ``None`` retains
    # the legacy unrestricted heading behaviour.
    parking_sampling_recovery_heading_tolerance_deg: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    # Equivalent source-layout constraint for launch/staging areas: aircraft
    # face the selected nearest catapult within this tolerance.
    parking_sampling_launch_heading_tolerance_deg: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    # ``None`` retains continuous random sampling.  Physical-v2 sets the
    # source 32 px (= 2.1333 m) layout grid, globally aligned to (0, 0).
    parking_sampling_grid_spacing_m: float | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    # Appended with a default so legacy profiles keep their frozen config
    # fingerprints: an absent layout section is exactly the old behaviour.
    layout: LayoutSpec | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )

    def task_duration_min(self, aircraft: AircraftDefinition, task_type: str) -> float:
        """Return the configured duration for one aircraft-specific support task."""

        if task_type == "fuel":
            return self.fuel_base_min + self.fuel_per_ton_min * aircraft.fuel_tons
        if task_type in {"arm", "disarm"}:
            return self.weapon_duration_by_type_min[aircraft.weapon_type]
        if task_type == "ins":
            return self.ins_duration_min
        if task_type in self.task_fixed_duration_min:
            return self.task_fixed_duration_min[task_type]
        raise KeyError(f"unsupported support task duration: {task_type}")

    @property
    def deck_bounds_m(self) -> tuple[float, float, float, float]:
        """Actual coordinate bounds of the digitized deck polygon."""

        xs = [point[0] for point in self.deck_polygon]
        ys = [point[1] for point in self.deck_polygon]
        return min(xs), min(ys), max(xs), max(ys)

    def _validate_layout(self) -> None:
        """Reject an enabled layout section that is incomplete or inconsistent."""

        layout = self.layout
        if layout is None or not layout.enabled:
            return
        valid_roles = {role.value for role in SiteRole}
        unknown_zones = set(layout.zones) - set(self.parking_zones)
        if unknown_zones:
            raise ValueError(
                "layout.zones contains unknown zones: "
                f"{sorted(unknown_zones)}"
            )
        missing_zones = set(self.parking_zones) - set(layout.zones)
        if missing_zones:
            raise ValueError(
                "layout.zones must describe every parking zone explicitly: "
                f"{sorted(missing_zones)}"
            )
        for zone, zone_spec in layout.zones.items():
            if not zone_spec.roles:
                raise ValueError(f"layout zone {zone} must declare at least one role")
            if len(set(zone_spec.roles)) != len(zone_spec.roles):
                raise ValueError(f"layout zone {zone} declares duplicate roles")
            unknown_roles = set(zone_spec.roles) - valid_roles
            if unknown_roles:
                raise ValueError(
                    f"layout zone {zone} has unknown roles: {sorted(unknown_roles)}"
                )
            if zone_spec.capacity <= 0:
                raise ValueError(f"layout zone {zone} capacity must be positive")
            for corridor_id in zone_spec.access_corridors:
                if corridor_id not in layout.corridors:
                    raise ValueError(
                        f"layout zone {zone} references unknown corridor: {corridor_id}"
                    )
        if not layout.corridors:
            raise ValueError("layout.enabled requires at least one declared corridor")
        for corridor_id, corridor in layout.corridors.items():
            if corridor.capacity <= 0:
                raise ValueError(f"layout corridor {corridor_id} capacity must be positive")
            if len(corridor.points_m) < 2:
                raise ValueError(
                    f"layout corridor {corridor_id} needs at least two points"
                )
            if corridor.zone not in self.parking_zones:
                raise ValueError(
                    f"layout corridor {corridor_id} has unknown zone: {corridor.zone}"
                )
            for point in corridor.points_m:
                if not point_in_polygon(point, self.deck_polygon):
                    raise ValueError(
                        f"layout corridor {corridor_id} leaves the deck at {point}"
                    )
            if len(set(corridor.blocks_zones)) != len(corridor.blocks_zones):
                raise ValueError(
                    f"layout corridor {corridor_id} repeats a blocked zone"
                )
            for blocked_zone in corridor.blocks_zones:
                if blocked_zone not in self.parking_zones:
                    raise ValueError(
                        f"layout corridor {corridor_id} blocks unknown zone: {blocked_zone}"
                    )
        declared_roles = {
            role
            for zone_spec in layout.zones.values()
            for role in zone_spec.roles
        }
        for required in (SiteRole.RECOVERY_SLOT.value, SiteRole.LAUNCH_STAGING.value):
            if required not in declared_roles:
                raise ValueError(
                    f"layout.enabled requires at least one zone with role {required}"
                )
        entry = layout.recovery_entry_pose
        if entry is not None and not point_in_polygon((entry.x, entry.y), self.deck_polygon):
            raise ValueError("layout.recovery_entry_pose must lie on the deck")

    def validate(self) -> None:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported config schema_version {self.schema_version}; "
                f"expected {CONFIG_SCHEMA_VERSION}"
            )
        if any(value <= 0 for value in self.deck_nominal_dimensions_m):
            raise ValueError("deck.nominal_dimensions_m values must be positive")
        if len(self.deck_polygon) < 3:
            raise ValueError("deck.polygon_m must contain at least three points")
        if not self.sites:
            raise ValueError("at least one parking site is required")
        if not self.runways:
            raise ValueError("at least one takeoff runway is required")
        if self.recovery_interval_min <= 0:
            raise ValueError("recovery_interval_min must be positive")
        if self.taxi_speed_mps <= 0 or self.tow_speed_mps <= 0:
            raise ValueError("movement speeds must be positive")
        if not all(0 < angle <= 180 for angle in (
            self.recovery_max_turn_deg,
            self.launch_max_turn_deg,
            self.tow_max_turn_deg,
        )):
            raise ValueError("all maximum turn angles must be in (0, 180]")
        if self.recovery_initial_straight_m < 0 or self.launch_final_straight_m < 0:
            raise ValueError("straight-segment distances cannot be negative")
        if self.tow_collision_radius_m < 0:
            raise ValueError("tow.collision_radius_m cannot be negative")
        if self.safety_margin_m < 0:
            raise ValueError("operations.safety_margin_m cannot be negative")
        if self.max_time_min <= 0:
            raise ValueError("operations.max_time_min must be positive")
        if self.deadlock_penalty < 0:
            raise ValueError("operations.deadlock_penalty cannot be negative")
        if self.max_relocation_targets <= 0:
            raise ValueError("operations.max_relocation_targets must be positive")
        if (
            self.max_relocation_attempts is not None
            and self.max_relocation_attempts <= 0
        ):
            raise ValueError("operations.max_relocation_attempts must be positive when provided")
        if self.max_concurrent_launch_taxi <= 0:
            raise ValueError("max_concurrent_launch_taxi must be positive")
        if self.parking_lookahead_depth < 0:
            raise ValueError("parking_lookahead_depth cannot be negative")
        if self.max_parking_targets <= 0:
            raise ValueError("max_parking_targets must be positive")
        if self.parking_samples_per_zone <= 0:
            raise ValueError("parking_samples_per_zone must be positive")
        if set(self.parking_sampling_zone_headings_deg) != set(self.parking_zones):
            raise ValueError(
                "deck.parking_sampling.zone_headings_deg must define every parking zone"
            )
        if self.parking_sampling_zone_heading_options_deg:
            if set(self.parking_sampling_zone_heading_options_deg) != set(self.parking_zones):
                raise ValueError(
                    "deck.parking_sampling heading options must define every parking zone"
                )
            if any(
                not values or any(not math.isfinite(value) for value in values)
                for values in self.parking_sampling_zone_heading_options_deg.values()
            ):
                raise ValueError("deck.parking_sampling heading options must be finite")
        if (
            self.parking_sampling_recovery_heading_tolerance_deg is not None
            and not 0.0 <= self.parking_sampling_recovery_heading_tolerance_deg <= 180.0
        ):
            raise ValueError(
                "deck.parking_sampling.recovery_heading_tolerance_deg must be in [0, 180]"
            )
        if (
            self.parking_sampling_launch_heading_tolerance_deg is not None
            and not 0.0 <= self.parking_sampling_launch_heading_tolerance_deg <= 180.0
        ):
            raise ValueError(
                "deck.parking_sampling.launch_heading_tolerance_deg must be in [0, 180]"
            )
        if (
            self.parking_sampling_grid_spacing_m is not None
            and (
                not math.isfinite(self.parking_sampling_grid_spacing_m)
                or self.parking_sampling_grid_spacing_m <= 0
            )
        ):
            raise ValueError("deck.parking_sampling.grid_spacing_m must be positive")
        if set(self.parking_sampling_zone_id_prefixes) != set(self.parking_zones):
            raise ValueError(
                "deck.parking_sampling.zone_id_prefixes must define every parking zone"
            )
        if any(not value for value in self.parking_sampling_zone_id_prefixes.values()):
            raise ValueError("deck.parking_sampling zone ID prefixes cannot be empty")
        if len(set(self.parking_sampling_zone_id_prefixes.values())) != len(
            self.parking_sampling_zone_id_prefixes
        ):
            raise ValueError("deck.parking_sampling zone ID prefixes must be unique")
        self._validate_layout()
        environment = self.environment
        if environment.recovery_start_time_min < 0:
            raise ValueError("environment.recovery_start_time_min cannot be negative")
        if environment.recovery_start_time_min >= self.max_time_min:
            raise ValueError("environment.recovery_start_time_min must be below max_time_min")
        if environment.recovery_parking_zone not in self.parking_zones:
            raise ValueError("environment.recovery_parking_zone is unknown")
        zones = (
            environment.recovery_parking_zones
            if environment.recovery_parking_zones
            else (environment.recovery_parking_zone,)
        )
        if len(set(zones)) != len(zones):
            raise ValueError("environment.recovery_parking_zones cannot repeat zones")
        for zone in zones:
            if zone not in self.parking_zones:
                raise ValueError(f"environment.recovery_parking_zones contains unknown zone: {zone}")
            if not any(site.zone == zone for site in self.sites.values()):
                raise ValueError(f"environment.recovery_parking_zones zone has no sites: {zone}")
        if not any(
            site.zone == environment.recovery_parking_zone
            for site in self.sites.values()
        ):
            raise ValueError("environment.recovery_parking_zone contains no parking sites")
        if not environment.relocation_target_zones:
            raise ValueError("environment.relocation_target_zones cannot be empty")
        unknown_relocation_zones = (
            set(environment.relocation_target_zones) - set(self.parking_zones)
        )
        if unknown_relocation_zones:
            raise ValueError(
                "environment.relocation_target_zones contains unknown zones: "
                f"{sorted(unknown_relocation_zones)}"
            )
        if not environment.relocation_zone_sequence:
            raise ValueError("environment.relocation_zone_sequence cannot be empty")
        unknown_sequence_zones = (
            set(environment.relocation_zone_sequence) - set(self.parking_zones)
        )
        if unknown_sequence_zones:
            raise ValueError(
                "environment.relocation_zone_sequence contains unknown zones: "
                f"{sorted(unknown_sequence_zones)}"
            )
        if len(set(environment.relocation_zone_sequence)) != len(
            environment.relocation_zone_sequence
        ):
            raise ValueError("environment.relocation_zone_sequence cannot repeat zones")
        if environment.relocation_resource not in self.resources:
            raise ValueError("environment.relocation_resource is not a configured resource")
        planner = environment.motion_planner
        if any(offset == 0 for offset in planner.dogleg_offsets_m):
            raise ValueError("motion_planner.dogleg_offsets_m cannot contain zero")
        if not 0 < planner.final_heading_tolerance_deg <= 180:
            raise ValueError("motion_planner.final_heading_tolerance_deg must be in (0, 180]")
        if planner.tow_grid_resolution_m <= 0:
            raise ValueError("motion_planner.tow_grid_resolution_m must be positive")
        if planner.tow_grid_max_expansions <= 0:
            raise ValueError("motion_planner.tow_grid_max_expansions must be positive")
        if planner.tow_grid_goal_tolerance_factor <= 0:
            raise ValueError("motion_planner.tow_grid_goal_tolerance_factor must be positive")
        if planner.planner_mode not in {None, "hybrid_astar", "sipp_grid", "curve_rrt"}:
            raise ValueError("motion_planner.planner_mode must be hybrid_astar, sipp_grid or curve_rrt when specified")
        if planner.planner_mode == "sipp_grid":
            if not environment.enforce_full_aircraft_envelope:
                raise ValueError("sipp_grid requires enforce_full_aircraft_envelope=true")
            for value in (planner.sipp_time_step_min, planner.sipp_max_time_min):
                if value is not None and (not math.isfinite(value) or value <= 0):
                    raise ValueError("sipp_grid time parameters must be positive and finite when provided")
            if planner.sipp_heuristic_weight is not None and (
                not math.isfinite(planner.sipp_heuristic_weight)
                or planner.sipp_heuristic_weight < 1.0
            ):
                raise ValueError("sipp_heuristic_weight must be finite and at least 1.0")
            if planner.sipp_rotation_speed_deg_s is not None and (
                not math.isfinite(planner.sipp_rotation_speed_deg_s)
                or planner.sipp_rotation_speed_deg_s <= 0.0
            ):
                raise ValueError("sipp_rotation_speed_deg_s must be positive and finite")
            if (
                planner.sipp_time_step_min is not None
                and planner.sipp_max_time_min is not None
                and planner.sipp_max_time_min < planner.sipp_time_step_min
            ):
                raise ValueError("sipp_max_time_min must be at least sipp_time_step_min")
        if planner.planner_mode == "hybrid_astar":
            required_hybrid_values = (
                planner.path_grid_resolution_m,
                planner.heading_resolution_deg,
                planner.motion_primitive_length_m,
                planner.hybrid_max_expansions,
                planner.goal_position_tolerance_m,
                planner.goal_heading_tolerance_deg,
            )
            if any(value is None or value <= 0 for value in required_hybrid_values):
                raise ValueError("hybrid_astar planner parameters must be positive")
            if not planner.steer_angles_deg or any(
                not math.isfinite(angle) for angle in planner.steer_angles_deg
            ):
                raise ValueError("hybrid_astar steer_angles_deg must be finite and non-empty")
        if planner.curve_model not in {None, "dubins", "reeds_shepp"}:
            raise ValueError("motion_planner.curve_model must be dubins or reeds_shepp")
        if planner.curve_model is not None:
            if planner.planner_mode not in {"sipp_grid", "curve_rrt"}:
                raise ValueError("curvature profiles require sipp_grid or curve_rrt")
            if planner.curve_model != "reeds_shepp":
                raise ValueError("curvature profiles require reeds_shepp towing")
            if planner.curve_step_m is None or not math.isfinite(planner.curve_step_m) or planner.curve_step_m <= 0.0:
                raise ValueError("curve_step_m must be positive and finite")
            if planner.planner_mode == "sipp_grid":
                required_curve_hybrid_values = (
                    planner.path_grid_resolution_m,
                    planner.heading_resolution_deg,
                    planner.motion_primitive_length_m,
                    planner.hybrid_max_expansions,
                    planner.goal_position_tolerance_m,
                    planner.goal_heading_tolerance_deg,
                )
                if any(value is None or value <= 0 for value in required_curve_hybrid_values):
                    raise ValueError("curvature profiles require complete Hybrid A* parameters")
                if not planner.steer_angles_deg:
                    raise ValueError("curvature profiles require Hybrid A* steer_angles_deg")
        if planner.planner_mode == "curve_rrt":
            if planner.curve_model != "reeds_shepp":
                raise ValueError("curve_rrt requires curve_model=reeds_shepp")
            if not environment.enforce_full_aircraft_envelope:
                raise ValueError("curve_rrt requires enforce_full_aircraft_envelope=true")
            if any(
                aircraft_type.wheelbase_m <= 0
                for aircraft_type in self.aircraft_types.values()
            ):
                raise ValueError("curve_rrt requires positive aircraft wheelbase_m")
            for name, angle in (
                ("recovery_max_turn_deg", self.recovery_max_turn_deg),
                ("launch_max_turn_deg", self.launch_max_turn_deg),
                ("tow.max_turn_deg", self.tow_max_turn_deg),
            ):
                if not 0.0 < angle < 90.0:
                    raise ValueError(f"curve_rrt requires {name} in (0, 90)")
            if planner.sipp_time_step_min is not None and (
                not math.isfinite(planner.sipp_time_step_min)
                or planner.sipp_time_step_min <= 0.0
            ):
                raise ValueError("curve_rrt sipp_time_step_min must be positive and finite")
            if self.recovery_initial_straight_m != 0.0 or self.launch_final_straight_m != 0.0:
                raise ValueError("curve_rrt does not support legacy initial/final straight staging")
            if planner.rrt_max_iterations is None or planner.rrt_max_iterations <= 0:
                raise ValueError("rrt_max_iterations must be positive")
            if (
                planner.rrt_expansion_step_m is None
                or not math.isfinite(planner.rrt_expansion_step_m)
                or planner.rrt_expansion_step_m <= 0.0
            ):
                raise ValueError("rrt_expansion_step_m must be positive and finite")
            if (
                planner.rrt_goal_connection_interval is None
                or planner.rrt_goal_connection_interval <= 0
            ):
                raise ValueError("rrt_goal_connection_interval must be positive")
            if planner.rrt_goal_sample_rate is None or not 0.0 <= planner.rrt_goal_sample_rate <= 1.0:
                raise ValueError("rrt_goal_sample_rate must be in [0, 1]")
        if self.tow_wheelbase_m is not None and (
            not math.isfinite(self.tow_wheelbase_m) or self.tow_wheelbase_m <= 0.0
        ):
            raise ValueError("tow.wheelbase_m must be positive and finite")
        catalog = environment.action_catalog
        if any(value <= 0 for value in (
            catalog.parking_candidate_probe_multiplier,
            catalog.parking_future_branch_width,
            catalog.recovery_feasibility_beam_width,
            catalog.recovery_feasibility_branch_width,
            catalog.deadlock_parking_probe_limit,
        )):
            raise ValueError("all environment.action_catalog widths must be positive")
        if any(capacity <= 0 for capacity in self.resources.values()):
            raise ValueError("resource capacities must be positive")
        if self.fuel_base_min < 0 or self.fuel_per_ton_min < 0 or self.ins_duration_min <= 0:
            raise ValueError("support duration parameters must be non-negative (INS positive)")
        if not self.weapon_duration_by_type_min or any(
            duration <= 0 for duration in self.weapon_duration_by_type_min.values()
        ):
            raise ValueError("weapon durations by type must be positive")
        if any(
            aircraft_type.length_m <= 0 or aircraft_type.width_m <= 0
            for aircraft_type in self.aircraft_types.values()
        ):
            raise ValueError("aircraft dimensions must be positive")
        if any(aircraft_type.wheelbase_m < 0 for aircraft_type in self.aircraft_types.values()):
            raise ValueError("aircraft wheelbase_m cannot be negative")
        if planner.planner_mode == "hybrid_astar" and any(
            aircraft_type.wheelbase_m <= 0 for aircraft_type in self.aircraft_types.values()
        ):
            raise ValueError("hybrid_astar requires a positive wheelbase_m for every aircraft type")
        for runway in self.runways.values():
            if (
                runway.width_m <= 0
                or runway.launch_duration_min <= 0
                or len(runway.area_polygon) < 3
            ):
                raise ValueError(f"{runway.id}: runway area is invalid")
            if not polygon_contains_polygon(self.deck_polygon, runway.area_polygon):
                raise ValueError(f"{runway.id}: runway area must remain inside the deck")
            if any(
                polygons_intersect(runway.area_polygon, obstacle)
                for obstacle in self.deck_obstacles.values()
            ):
                raise ValueError(f"{runway.id}: runway area intersects a fixed obstacle")
        if self.generation is not None:
            generation = self.generation
            recovery_min, recovery_max = generation.recovery_count_range
            initial_min, initial_max = generation.initial_deck_count_range
            if recovery_min <= 0 or recovery_min > recovery_max:
                raise ValueError("scenario_generation.recovery.count_range is invalid")
            if initial_min <= 0 or initial_min > initial_max:
                raise ValueError("scenario_generation.initial_deck.count_range is invalid")
            if generation.recovery_interval_min <= 0:
                raise ValueError("scenario_generation.recovery.interval_min must be positive")
            if not 1 <= generation.recovery_min_distinct_types <= recovery_min:
                raise ValueError("scenario_generation.recovery.min_distinct_types is invalid")
            if not 1 <= generation.initial_min_distinct_types <= initial_min:
                raise ValueError("scenario_generation.initial_deck.min_distinct_types is invalid")
            unknown_types = set(generation.aircraft_type_weights) - set(self.aircraft_types)
            if unknown_types:
                raise ValueError(f"scenario_generation has unknown aircraft types: {sorted(unknown_types)}")
            if not generation.aircraft_type_weights or any(
                weight <= 0 for weight in generation.aircraft_type_weights.values()
            ):
                raise ValueError("scenario_generation aircraft type weights must be positive")
            if generation.recovery_min_distinct_types > len(generation.aircraft_type_weights):
                raise ValueError("recovery.min_distinct_types exceeds weighted aircraft types")
            if generation.initial_min_distinct_types > len(generation.aircraft_type_weights):
                raise ValueError("initial_deck.min_distinct_types exceeds weighted aircraft types")
            fraction_min, fraction_max = generation.recovered_launch_fraction_range
            if not 0 <= fraction_min <= fraction_max <= 1:
                raise ValueError("scenario_generation recovered launch fraction must be in [0, 1]")
            unknown_zones = set(generation.initial_site_zones) - set(self.parking_zones)
            if unknown_zones:
                raise ValueError(f"scenario_generation has unknown initial site zones: {sorted(unknown_zones)}")
            if not any(site.zone in generation.initial_site_zones for site in self.sites.values()):
                raise ValueError("scenario_generation initial site zones contain no parking sites")
            unknown_categories = (
                set(generation.initial_category_minimums)
                | set(generation.initial_category_weights)
            ) - GENERATION_CATEGORIES
            if unknown_categories:
                raise ValueError(f"scenario_generation has unknown categories: {sorted(unknown_categories)}")
            if any(value < 0 for value in generation.initial_category_minimums.values()):
                raise ValueError("scenario_generation category minimums cannot be negative")
            minimum_total = sum(generation.initial_category_minimums.values())
            if minimum_total > initial_min:
                raise ValueError("scenario_generation category minimums exceed initial deck minimum")
            if not generation.initial_category_weights or any(
                weight <= 0 for weight in generation.initial_category_weights.values()
            ):
                raise ValueError("scenario_generation category weights must be positive")
            if generation.max_attempts <= 0:
                raise ValueError("scenario_generation.max_attempts must be positive")
            fuel_min, fuel_max = generation.fuel_tons_range
            if fuel_min < 0 or fuel_min > fuel_max:
                raise ValueError("scenario_generation.support_profile.fuel_tons_range is invalid")
            if not generation.weapon_type_weights or any(
                weight <= 0 for weight in generation.weapon_type_weights.values()
            ):
                raise ValueError("scenario_generation weapon type weights must be positive")
            unknown_weapon_types = (
                set(generation.weapon_type_weights) - set(self.weapon_duration_by_type_min)
            )
            if unknown_weapon_types:
                raise ValueError(
                    "scenario_generation has weapon types without duration rules: "
                    f"{sorted(unknown_weapon_types)}"
                )
            if set(generation.recovery_task_templates) != {"launch_required", "nonlaunch"}:
                raise ValueError("scenario_generation.recovery.task_templates has invalid categories")
            if set(generation.initial_task_templates) != GENERATION_CATEGORIES:
                raise ValueError("scenario_generation.initial_deck.task_templates has invalid categories")
        enabled = set(self.support_enabled_operations)
        if not enabled:
            raise ValueError("support.enabled_operations cannot be empty")
        task_operations = set(self.task_resources)
        unsupported_non_task_operations = enabled - task_operations - MOVEMENT_OPERATIONS
        if unsupported_non_task_operations:
            raise ValueError(
                "enabled operations must define a task resource unless they are movement operations: "
                f"{sorted(unsupported_non_task_operations)}"
            )
        unknown_duration_tasks = set(self.task_fixed_duration_min) - task_operations
        if unknown_duration_tasks:
            raise ValueError(
                "support.duration_rules.fixed_by_task_min has unknown tasks: "
                f"{sorted(unknown_duration_tasks)}"
            )
        if any(duration <= 0 for duration in self.task_fixed_duration_min.values()):
            raise ValueError("fixed task durations must be positive")
        tasks_without_duration = task_operations - {
            "fuel",
            "arm",
            "disarm",
            "ins",
            *self.task_fixed_duration_min,
        }
        if tasks_without_duration:
            raise ValueError(
                "support tasks have no duration rule: "
                f"{sorted(tasks_without_duration)}"
            )
        unknown_task_resources = set(self.task_resources.values()) - set(self.resources)
        if unknown_task_resources:
            raise ValueError(f"support.task_resources has unknown resources: {sorted(unknown_task_resources)}")
        unknown_relocation_tasks = (
            set(environment.relocation_prerequisite_tasks)
            | set(environment.post_relocation_tasks)
        ) - task_operations
        if unknown_relocation_tasks:
            raise ValueError(
                "environment relocation task lists contain unknown tasks: "
                f"{sorted(unknown_relocation_tasks)}"
            )
        if not environment.relocation_prerequisite_tasks:
            raise ValueError("environment.relocation_prerequisite_tasks cannot be empty")
        if self.generation is not None:
            generation_templates = (
                list(self.generation.recovery_task_templates.items())
                + list(self.generation.initial_task_templates.items())
            )
            for category, tasks in generation_templates:
                unknown_template_tasks = set(tasks) - task_operations
                if unknown_template_tasks:
                    raise ValueError(
                        f"scenario_generation task template {category} has unknown tasks: "
                        f"{sorted(unknown_template_tasks)}"
                    )
                disabled_template_tasks = set(tasks) - enabled
                if disabled_template_tasks:
                    disabled_task = sorted(disabled_template_tasks)[0]
                    raise ValueError(
                        f"task {disabled_task} is disabled by support.enabled_operations "
                        f"in scenario_generation template {category}"
                    )
        for task, predecessors in self.support_task_precedence.items():
            if task not in task_operations or task not in enabled:
                raise ValueError(f"support.task_precedence has unknown or disabled task: {task}")
            for predecessor in predecessors:
                if predecessor not in task_operations or predecessor not in enabled:
                    raise ValueError(
                        f"support.task_precedence for {task} has unknown or disabled predecessor: {predecessor}"
                    )
                if predecessor == task:
                    raise ValueError(f"support.task_precedence cannot contain self dependency: {task}")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task: str) -> None:
            if task in visiting:
                raise ValueError("support.task_precedence must be acyclic")
            if task in visited:
                return
            visiting.add(task)
            for predecessor in self.support_task_precedence.get(task, ()):
                visit(predecessor)
            visiting.remove(task)
            visited.add(task)

        for task in self.support_task_precedence:
            visit(task)
        seen_orders: set[int] = set()
        seen_ids: set[str] = set()
        initial_aircraft_count = 0
        for aircraft in self.aircraft:
            if aircraft.id in seen_ids:
                raise ValueError(f"duplicate aircraft id: {aircraft.id}")
            seen_ids.add(aircraft.id)
            if aircraft.type_name not in self.aircraft_types:
                raise ValueError(f"unknown aircraft type: {aircraft.type_name}")
            if aircraft.fixed and aircraft.movable:
                raise ValueError(f"{aircraft.id}: fixed aircraft cannot be movable")
            if not aircraft.movable and not aircraft.fixed:
                raise ValueError(f"{aircraft.id}: non-movable aircraft must be marked fixed")
            if aircraft.launch_required and not aircraft.movable:
                raise ValueError(f"{aircraft.id}: launch-required aircraft must be movable")
            if aircraft.recovery_order is not None:
                if aircraft.recovery_order <= 0 or aircraft.recovery_order in seen_orders:
                    raise ValueError("recovery_order values must be unique positive integers")
                seen_orders.add(aircraft.recovery_order)
            elif not aircraft.initial_site and aircraft.initial_pose is None:
                raise ValueError(f"{aircraft.id}: initial aircraft needs initial_site or initial_pose")
            else:
                initial_aircraft_count += 1
            if aircraft.initial_site and aircraft.initial_site not in self.sites:
                raise ValueError(f"{aircraft.id}: unknown initial site {aircraft.initial_site}")
            for task in aircraft.tasks:
                if task not in task_operations:
                    raise ValueError(f"{aircraft.id}: no duration configured for task {task}")
                if task not in enabled:
                    raise ValueError(f"{aircraft.id}: task {task} is disabled by support.enabled_operations")
                resource = self.task_resources.get(task)
                if resource is None or resource not in self.resources:
                    raise ValueError(f"{aircraft.id}: no resource capacity configured for task {task}")
            if aircraft.fuel_tons < 0:
                raise ValueError(f"{aircraft.id}: fuel_tons cannot be negative")
            if aircraft.weapon_type not in self.weapon_duration_by_type_min:
                raise ValueError(f"{aircraft.id}: weapon_type has no configured duration")
            if aircraft.relocation_required:
                missing_prerequisites = (
                    set(environment.relocation_prerequisite_tasks) - set(aircraft.tasks)
                )
                if missing_prerequisites:
                    raise ValueError(
                        f"{aircraft.id}: relocation requires tasks "
                        f"{sorted(missing_prerequisites)}"
                    )
        if initial_aircraft_count == 0:
            raise ValueError("the pre-recovery deck must contain at least one initial aircraft")
        recovery_orders = sorted(seen_orders)
        if recovery_orders and recovery_orders != list(range(1, len(recovery_orders) + 1)):
            raise ValueError("recovery_order values must form a contiguous sequence starting at 1")


def resample_parking_sites(config: ScenarioConfig, seed: int) -> dict[str, ParkingSite]:
    """Redraw the continuous parking candidate pool for one scenario seed.

    Named reference anchors are retained for legacy visual references and fixed
    example aircraft, while all selectable sampled sites are regenerated from
    the seed.  This makes positions part of the stochastic scenario, not a
    hidden fixed action lattice.
    """

    anchors = {
        site_id: site
        for site_id, site in config.sites.items()
        if site.source == "anchor"
    }
    if not config.parking_sampling_enabled:
        return anchors
    heading_options = config.parking_sampling_zone_heading_options_deg or {
        zone: (heading,)
        for zone, heading in config.parking_sampling_zone_headings_deg.items()
    }
    return _sample_sites(
        config.parking_zones,
        config.parking_samples_per_zone,
        heading_options,
        config.parking_sampling_zone_id_prefixes,
        anchors,
        int(seed),
        config.parking_sampling_grid_spacing_m,
    )


def _parse_layout(layout_raw: Mapping[str, Any] | None) -> LayoutSpec | None:
    """Parse the optional explicit layout section without touching legacy data."""

    if layout_raw is None:
        return None
    corridors_raw = layout_raw.get("corridors") or {}
    zones_raw = layout_raw.get("zones") or {}
    entry = layout_raw.get("recovery_entry_pose_m")
    return LayoutSpec(
        enabled=bool(layout_raw.get("enabled", True)),
        zones={
            str(zone): LayoutZoneConfig(
                roles=tuple(str(role) for role in (spec or {}).get("roles", ())),
                capacity=int((spec or {})["capacity"]),
                access_corridors=tuple(
                    str(value) for value in (spec or {}).get("access_corridors", ())
                ),
            )
            for zone, spec in zones_raw.items()
        },
        corridors={
            str(corridor_id): LayoutCorridorConfig(
                zone=str(spec["zone"]),
                capacity=int(spec["capacity"]),
                points_m=_points(spec["points_m"]),
                blocks_zones=tuple(
                    str(value) for value in spec.get("blocks_zones", ())
                ),
            )
            for corridor_id, spec in corridors_raw.items()
        },
        recovery_entry_pose=(
            Pose(float(entry[0]), float(entry[1]), float(entry[2] if len(entry) > 2 else 0.0))
            if entry is not None
            else None
        ),
    )


def _deep_merge_mapping(
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge a YAML profile over a base profile without merging lists.

    Nested mappings are inherited recursively; lists (for example geometry
    vertices and aircraft definitions) deliberately replace the base value in
    full.  This keeps geometry overlays explicit and avoids accidentally mixing
    coordinate systems.
    """

    merged = dict(base)
    for key, value in overlay.items():
        base_value = merged.get(key)
        if isinstance(base_value, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge_mapping(base_value, value)
        else:
            merged[key] = value
    return merged


def _load_scenario_mapping(
    path: Path,
    *,
    ancestry: tuple[Path, ...] = (),
) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in ancestry:
        chain = " -> ".join(str(item) for item in (*ancestry, resolved))
        raise ValueError(f"scenario profile inheritance cycle: {chain}")
    with resolved.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"scenario profile must be a mapping: {resolved}")
    raw = dict(loaded)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f"extends must be a non-empty relative path: {resolved}")
    parent_path = (resolved.parent / parent).resolve()
    if not parent_path.is_file():
        raise ValueError(f"base scenario profile does not exist: {parent_path}")
    return _deep_merge_mapping(
        _load_scenario_mapping(parent_path, ancestry=(*ancestry, resolved)),
        raw,
    )


def load_scenario(path: str | Path) -> ScenarioConfig:
    path = Path(path)
    raw = _load_scenario_mapping(path)

    schema_version = int(raw.get("schema_version", CONFIG_SCHEMA_VERSION))
    if schema_version != CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported config schema_version {schema_version}; "
            f"expected {CONFIG_SCHEMA_VERSION}"
        )
    deck = raw["deck"]
    operations = raw["operations"]
    support = raw["support"]
    tow = raw["tow"]
    environment_raw = raw["environment"]
    motion_planner_raw = environment_raw["motion_planner"]
    action_catalog_raw = environment_raw["action_catalog"]
    generation_raw = raw.get("scenario_generation")
    parking_zones = {k: _points(v) for k, v in deck["parking_zones_m"].items()}
    anchors = {
        item["id"]: ParkingSite(
            id=item["id"],
            zone=item["zone"],
            pose=Pose(float(item["x_m"]), float(item["y_m"]), float(item["heading_deg"])),
            source="anchor",
        )
        for item in deck["parking_sites"]
    }
    sampling_raw = deck["parking_sampling"]
    sampling_enabled = bool(sampling_raw["enabled"])
    samples_per_zone = int(sampling_raw["samples_per_zone"])
    sampling_seed = int(sampling_raw["seed"])
    sampling_grid_spacing_m = (
        float(sampling_raw["grid_spacing_m"])
        if sampling_raw.get("grid_spacing_m") is not None
        else None
    )
    raw_heading_values = sampling_raw["zone_headings_deg"]
    sampling_headings: dict[str, float] = {}
    sampling_heading_options: dict[str, tuple[float, ...]] = {}
    for name, value in raw_heading_values.items():
        if isinstance(value, (list, tuple)):
            options = tuple(float(item) for item in value)
            if not options:
                raise ValueError(f"parking heading options cannot be empty for {name}")
            sampling_headings[str(name)] = options[0]
            sampling_heading_options[str(name)] = options
        else:
            sampling_headings[str(name)] = float(value)
    sampling_prefixes = {
        str(name): str(value)
        for name, value in sampling_raw["zone_id_prefixes"].items()
    }
    sites = (
        _sample_sites(
            parking_zones,
            samples_per_zone,
            sampling_heading_options or {
                zone: (heading,)
                for zone, heading in sampling_headings.items()
            },
            sampling_prefixes,
            anchors,
            sampling_seed,
            sampling_grid_spacing_m,
        )
        if sampling_enabled
        else anchors
    )
    runways = {
        item["id"]: Runway(
            id=item["id"],
            pose=(exit_pose := Pose(
                float(item["x_m"]),
                float(item["y_m"]),
                float(item["heading_deg"]),
            )),
            entry_pose=(entry_pose := Pose(
                float(item["entry_pose_m"][0]),
                float(item["entry_pose_m"][1]),
                float(item["heading_deg"]),
            )),
            kind=str(item["kind"]),
            launch_duration_min=float(item["launch_duration_min"]),
            width_m=(width_m := float(item["width_m"])),
            area_polygon=(
                _points(item.get("area_polygon_m"))
                or _runway_area(entry_pose, exit_pose, width_m)
            ),
        )
        for item in deck["takeoff_runways"]
    }
    source_geometry = raw.get("source_geometry", {})
    source_pixels_per_meter = source_geometry.get("pixels_per_meter")
    types: dict[str, AircraftType] = {}
    for name, item in raw["aircraft_types"].items():
        outline_m = _points(item.get("outline_points_m"))
        outline_px = item.get("outline_points_px")
        if outline_m and outline_px:
            raise ValueError(f"{name}: define only one of outline_points_m/outline_points_px")
        if outline_px:
            if source_pixels_per_meter is None:
                raise ValueError(
                    f"{name}: outline_points_px requires source_geometry.pixels_per_meter"
                )
            pixels_per_meter = float(source_pixels_per_meter)
            if not math.isfinite(pixels_per_meter) or pixels_per_meter <= 0:
                raise ValueError("source_geometry.pixels_per_meter must be positive")
            outline_m = tuple(
                (float(x) / pixels_per_meter, float(y) / pixels_per_meter)
                for x, y in outline_px
            )
        types[name] = AircraftType(
            name=name,
            length_m=float(item["length_m"]),
            width_m=float(item["width_m"]),
            outline_points_m=outline_m,
            wheelbase_m=float(item.get("wheelbase_m", 0.0)),
        )
    aircraft: list[AircraftDefinition] = []
    for item in raw["aircraft"]:
        initial_pose = None
        if item.get("initial_pose_m"):
            p = item["initial_pose_m"]
            initial_pose = Pose(float(p[0]), float(p[1]), float(p[2]))
        aircraft.append(
            AircraftDefinition(
                id=str(item["id"]),
                type_name=str(item["type"]),
                recovery_order=int(item["recovery_order"]) if item.get("recovery_order") is not None else None,
                launch_required=bool(item["launch_required"]),
                movable=bool(item["movable"]),
                fixed=bool(item["fixed"]),
                initial_site=item.get("initial_site"),
                initial_pose=initial_pose,
                tasks=tuple(str(x) for x in item["tasks"]),
                fuel_tons=float(item.get("fuel_tons", 0.0)),
                weapon_type=str(item.get("weapon_type", "A")),
                relocation_required=bool(item.get("relocation_required", False)),
            )
        )

    generation = None
    if generation_raw is not None:
        recovery_generation = generation_raw["recovery"]
        initial_generation = generation_raw["initial_deck"]
        support_profile = generation_raw["support_profile"]
        generation = ScenarioGenerationConfig(
            enabled=bool(generation_raw["enabled"]),
            recovery_count_range=tuple(int(value) for value in recovery_generation["count_range"]),
            recovery_interval_min=float(recovery_generation["interval_min"]),
            recovery_min_distinct_types=int(recovery_generation["min_distinct_types"]),
            aircraft_type_weights={
                str(name): float(weight)
                for name, weight in recovery_generation["aircraft_type_weights"].items()
            },
            recovered_launch_fraction_range=tuple(
                float(value)
                for value in recovery_generation["launch_fraction_range"]
            ),
            recovery_task_templates={
                str(category): tuple(str(task) for task in tasks)
                for category, tasks in recovery_generation["task_templates"].items()
            },
            initial_deck_count_range=tuple(
                int(value) for value in initial_generation["count_range"]
            ),
            initial_min_distinct_types=int(initial_generation["min_distinct_types"]),
            initial_site_zones=tuple(
                str(value) for value in initial_generation["site_zones"]
            ),
            initial_category_minimums={
                str(name): int(value)
                for name, value in initial_generation["category_minimums"].items()
            },
            initial_category_weights={
                str(name): float(weight)
                for name, weight in initial_generation["category_weights"].items()
            },
            initial_task_templates={
                str(category): tuple(str(task) for task in tasks)
                for category, tasks in initial_generation["task_templates"].items()
            },
            fuel_tons_range=tuple(
                float(value) for value in support_profile["fuel_tons_range"]
            ),
            weapon_type_weights={
                str(name): float(weight)
                for name, weight in support_profile["weapon_type_weights"].items()
            },
            max_attempts=int(generation_raw["max_attempts"]),
        )

    cfg = ScenarioConfig(
        schema_version=schema_version,
        name=str(raw["name"]),
        deck_nominal_dimensions_m=(
            float(deck["nominal_dimensions_m"][0]),
            float(deck["nominal_dimensions_m"][1]),
        ),
        deck_polygon=_points(deck["polygon_m"]),
        deck_obstacles={k: _points(v) for k, v in deck.get("fixed_obstacles_m", {}).items()},
        parking_zones=parking_zones,
        sites=sites,
        runways=runways,
        ideal_recovery_pose=Pose(
            float(deck["ideal_recovery_pose_m"][0]),
            float(deck["ideal_recovery_pose_m"][1]),
            float(deck["ideal_recovery_pose_m"][2]),
        ),
        aircraft_types=types,
        aircraft=tuple(aircraft),
        resources={k: int(v) for k, v in raw["resources"].items()},
        support_enabled_operations=tuple(
            str(value)
            for value in support["enabled_operations"]
        ),
        support_task_precedence={
            str(task): tuple(str(predecessor) for predecessor in predecessors)
            for task, predecessors in support["task_precedence"].items()
        },
        task_resources={
            str(task): str(resource)
            for task, resource in support["task_resources"].items()
        },
        fuel_base_min=float(support["duration_rules"]["fuel"]["base_min"]),
        fuel_per_ton_min=float(support["duration_rules"]["fuel"]["per_ton_min"]),
        weapon_duration_by_type_min={
            str(name): float(value)
            for name, value in support["duration_rules"]["weapon_by_type_min"].items()
        },
        ins_duration_min=float(support["duration_rules"]["ins"]["fixed_min"]),
        task_fixed_duration_min={
            str(task): float(value)
            for task, value in support["duration_rules"].get(
                "fixed_by_task_min", {}
            ).items()
        },
        recovery_interval_min=float(operations["recovery_interval_min"]),
        taxi_speed_mps=float(operations["taxi_speed_mps"]),
        tow_speed_mps=float(tow["speed_mps"]),
        recovery_max_turn_deg=float(operations["recovery_max_turn_deg"]),
        launch_max_turn_deg=float(operations["launch_max_turn_deg"]),
        tow_max_turn_deg=float(tow["max_turn_deg"]),
        tow_collision_radius_m=float(tow["collision_radius_m"]),
        recovery_initial_straight_m=float(operations["recovery_initial_straight_m"]),
        launch_final_straight_m=float(operations["launch_final_straight_m"]),
        max_concurrent_launch_taxi=int(operations["max_concurrent_launch_taxi"]),
        safety_margin_m=float(operations["safety_margin_m"]),
        max_time_min=float(operations["max_time_min"]),
        deadlock_penalty=float(operations["deadlock_penalty"]),
        max_relocation_targets=int(operations["max_relocation_targets"]),
        max_relocation_attempts=(
            int(operations["max_relocation_attempts"])
            if operations.get("max_relocation_attempts") is not None
            else None
        ),
        max_parking_targets=int(operations["max_parking_targets"]),
        parking_lookahead_depth=int(operations["parking_lookahead_depth"]),
        parking_sampling_enabled=sampling_enabled,
        parking_samples_per_zone=samples_per_zone,
        parking_sampling_seed=sampling_seed,
        parking_sampling_zone_headings_deg=sampling_headings,
        parking_sampling_zone_id_prefixes=sampling_prefixes,
        environment=EnvironmentTuningConfig(
            recovery_start_time_min=float(environment_raw["recovery_start_time_min"]),
            recovery_parking_zone=str(environment_raw["recovery_parking_zone"]),
            recovery_parking_zones=tuple(
                str(zone) for zone in environment_raw.get("recovery_parking_zones", ())
            ),
            parking_reachability_check=bool(
                environment_raw.get("parking_reachability_check", False)
            ),
            integrated_action_mask=bool(
                environment_raw.get("integrated_action_mask", False)
            ),
            relocation_target_zones=tuple(
                str(value) for value in environment_raw["relocation_target_zones"]
            ),
            relocation_zone_sequence=tuple(
                str(value) for value in environment_raw["relocation_zone_sequence"]
            ),
            relocation_prerequisite_tasks=tuple(
                str(value) for value in environment_raw["relocation_prerequisite_tasks"]
            ),
            post_relocation_tasks=tuple(
                str(value) for value in environment_raw["post_relocation_tasks"]
            ),
            relocation_resource=str(environment_raw["relocation_resource"]),
            motion_planner=MotionPlannerConfig(
                dogleg_offsets_m=tuple(
                    float(value) for value in motion_planner_raw["dogleg_offsets_m"]
                ),
                final_heading_tolerance_deg=float(
                    motion_planner_raw["final_heading_tolerance_deg"]
                ),
                tow_grid_resolution_m=float(motion_planner_raw["tow_grid_resolution_m"]),
                tow_grid_max_expansions=int(motion_planner_raw["tow_grid_max_expansions"]),
                tow_grid_goal_tolerance_factor=float(
                    motion_planner_raw["tow_grid_goal_tolerance_factor"]
                ),
                planner_mode=(
                    str(motion_planner_raw["planner_mode"])
                    if motion_planner_raw.get("planner_mode") is not None
                    else None
                ),
                path_grid_resolution_m=(
                    float(motion_planner_raw["path_grid_resolution_m"])
                    if motion_planner_raw.get("path_grid_resolution_m") is not None
                    else None
                ),
                heading_resolution_deg=(
                    float(motion_planner_raw["heading_resolution_deg"])
                    if motion_planner_raw.get("heading_resolution_deg") is not None
                    else None
                ),
                motion_primitive_length_m=(
                    float(motion_planner_raw["motion_primitive_length_m"])
                    if motion_planner_raw.get("motion_primitive_length_m") is not None
                    else None
                ),
                steer_angles_deg=tuple(
                    float(value)
                    for value in motion_planner_raw.get("steer_angles_deg", ())
                ),
                hybrid_max_expansions=(
                    int(motion_planner_raw["hybrid_max_expansions"])
                    if motion_planner_raw.get("hybrid_max_expansions") is not None
                    else None
                ),
                goal_position_tolerance_m=(
                    float(motion_planner_raw["goal_position_tolerance_m"])
                    if motion_planner_raw.get("goal_position_tolerance_m") is not None
                    else None
                ),
                goal_heading_tolerance_deg=(
                    float(motion_planner_raw["goal_heading_tolerance_deg"])
                    if motion_planner_raw.get("goal_heading_tolerance_deg") is not None
                    else None
                ),
                sipp_time_step_min=(
                    float(motion_planner_raw["sipp_time_step_min"])
                    if motion_planner_raw.get("sipp_time_step_min") is not None
                    else None
                ),
                sipp_max_time_min=(
                    float(motion_planner_raw["sipp_max_time_min"])
                    if motion_planner_raw.get("sipp_max_time_min") is not None
                    else None
                ),
                sipp_heuristic_weight=(
                    float(motion_planner_raw["sipp_heuristic_weight"])
                    if motion_planner_raw.get("sipp_heuristic_weight") is not None
                    else None
                ),
                sipp_rotation_speed_deg_s=(
                    float(motion_planner_raw["sipp_rotation_speed_deg_s"])
                    if motion_planner_raw.get("sipp_rotation_speed_deg_s") is not None
                    else None
                ),
                curve_model=(
                    str(motion_planner_raw["curve_model"])
                    if motion_planner_raw.get("curve_model") is not None
                    else None
                ),
                curve_step_m=(
                    float(motion_planner_raw["curve_step_m"])
                    if motion_planner_raw.get("curve_step_m") is not None
                    else None
                ),
                rrt_max_iterations=(
                    int(motion_planner_raw["rrt_max_iterations"])
                    if motion_planner_raw.get("rrt_max_iterations") is not None
                    else None
                ),
                rrt_expansion_step_m=(
                    float(motion_planner_raw["rrt_expansion_step_m"])
                    if motion_planner_raw.get("rrt_expansion_step_m") is not None
                    else None
                ),
                rrt_goal_connection_interval=(
                    int(motion_planner_raw["rrt_goal_connection_interval"])
                    if motion_planner_raw.get("rrt_goal_connection_interval") is not None
                    else None
                ),
                rrt_goal_sample_rate=(
                    float(motion_planner_raw["rrt_goal_sample_rate"])
                    if motion_planner_raw.get("rrt_goal_sample_rate") is not None
                    else None
                ),
            ),
            action_catalog=ActionCatalogConfig(
                parking_candidate_probe_multiplier=int(
                    action_catalog_raw["parking_candidate_probe_multiplier"]
                ),
                parking_future_branch_width=int(
                    action_catalog_raw["parking_future_branch_width"]
                ),
                recovery_feasibility_beam_width=int(
                    action_catalog_raw["recovery_feasibility_beam_width"]
                ),
                recovery_feasibility_branch_width=int(
                    action_catalog_raw["recovery_feasibility_branch_width"]
                ),
                deadlock_parking_probe_limit=int(
                    action_catalog_raw["deadlock_parking_probe_limit"]
                ),
            ),
            enforce_full_aircraft_envelope=bool(
                environment_raw.get("enforce_full_aircraft_envelope", False)
            ),
        ),
        generation=generation,
        tow_wheelbase_m=(
            float(tow["wheelbase_m"])
            if tow.get("wheelbase_m") is not None
            else None
        ),
        parking_sampling_zone_heading_options_deg=sampling_heading_options,
        parking_sampling_recovery_heading_tolerance_deg=(
            float(sampling_raw["recovery_heading_tolerance_deg"])
            if sampling_raw.get("recovery_heading_tolerance_deg") is not None
            else None
        ),
        parking_sampling_launch_heading_tolerance_deg=(
            float(sampling_raw["launch_heading_tolerance_deg"])
            if sampling_raw.get("launch_heading_tolerance_deg") is not None
            else None
        ),
        parking_sampling_grid_spacing_m=sampling_grid_spacing_m,
        layout=_parse_layout(raw.get("layout")),
    )
    cfg.validate()
    return cfg
