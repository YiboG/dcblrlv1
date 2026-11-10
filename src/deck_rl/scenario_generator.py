from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Callable

import numpy as np

from .config import GENERATION_CATEGORIES, ScenarioConfig, resample_parking_sites
from .baseline import HeuristicPolicy
from .contracts import (
    SCENARIO_MANIFEST_CONTRACT,
    SCENARIO_MANIFEST_SCHEMA_VERSION,
    scenario_fingerprint,
)
from .domain import Action, ActionKind, AircraftDefinition, ParkingSite, Pose
from .geometry import (
    aircraft_polygon,
    distance,
    heading_between,
    normalize_angle_deg,
    polygon_contains_polygon,
    polygons_intersect,
)


@dataclass(frozen=True)
class RecoveryPreflightResult:
    """Outcome of a deterministic, hard-validated recovery witness.

    A passed result is a sufficient physical-feasibility proof for scenario
    admission: every chosen action was taken from the same current-state mask
    exposed to all solvers and was revalidated by :class:`DeckOperationEnv`.
    It is intentionally a gate result, not an algorithm score.
    """

    passed: bool
    reason: str | None
    wall_time_sec: float
    steps: int
    recovery_taxi_started: int

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "wall_time_sec": round(self.wall_time_sec, 6),
            "steps": self.steps,
            "recovery_taxi_started": self.recovery_taxi_started,
        }


def preflight_recovery_feasibility(
    config: ScenarioConfig,
    *,
    max_steps: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> RecoveryPreflightResult:
    """Find one deterministic, fully legal way to park every recovery aircraft.

    This is a recovery-only gate, so it does not start irrelevant support work
    merely because the interactive catalogue lists ready zero-time tasks before
    movement decisions.  Every selected taxi action is still constructed by
    ``_parking_actions_for_aircraft`` (the same action constructor used by the
    public catalogue) and therefore passes Hybrid A*, reservation, destination,
    and swept-envelope checks.  Candidate truncation can only reject a feasible
    scene; it can never admit an unsafe one.
    """

    # Keep this import local.  The environment imports no scenario-generation
    # code, and delaying it avoids an import cycle for public package imports.
    from .env import DeckOperationEnv

    environment = DeckOperationEnv(config, seed=config.generation_seed or 0)
    witness = HeuristicPolicy()
    limit = max_steps or max(32, 8 * max(1, len(environment.recovery_aircraft_ids)))
    started = clock()
    steps = 0

    def result(passed: bool, reason: str | None) -> RecoveryPreflightResult:
        return RecoveryPreflightResult(
            passed=passed,
            reason=reason,
            wall_time_sec=max(0.0, clock() - started),
            steps=steps,
            recovery_taxi_started=sum(
                record.operation == "recovery_taxi" for record in environment.records
            ),
        )

    try:
        while not environment.all_recovery_parked and steps < limit:
            if environment.pending_arrivals:
                parking_actions = []
                for aircraft_id in sorted(
                    environment.pending_arrivals,
                    key=environment._recovery_order,
                ):
                    parking_actions.extend(
                        environment._parking_actions_for_aircraft(
                            aircraft_id,
                            limit=environment.config.max_parking_targets,
                        )
                    )
                parking_actions = environment._viability_mask_parking(parking_actions)
                if not parking_actions:
                    return result(
                        False,
                        environment.deadlock_reason
                        or "no safe recovery-taxi action at the current arrival time",
                    )
                index = witness.choose(environment.observe(), parking_actions)
                # The action was just built from the unchanged environment
                # state by the normal hard-motion gate.  Apply it directly so
                # support-task pruning in the interactive catalogue cannot turn
                # a recovery-only feasibility check into a full mission rollout.
                environment._invalidate_action_cache()
                environment._start_parking(parking_actions[index])
                environment._refresh_terminal_state()
                environment._mark_deadlock_if_stuck()
            elif environment.events:
                # ADVANCE is the same event transition exposed to solvers; with
                # no support work started it advances only recovery/motion time.
                environment.step(Action(ActionKind.ADVANCE))
            else:
                return result(
                    False,
                    environment.deadlock_reason
                    or "no pending recovery arrival or event to advance",
                )
            steps += 1
            if environment.deadlocked and not environment.all_recovery_parked:
                return result(
                    False,
                    environment.deadlock_reason
                    or "environment deadlock during recovery preflight",
                )
    except Exception as exc:  # noqa: BLE001 - a gate must report, never relax
        return result(False, f"preflight exception: {type(exc).__name__}: {exc}")

    if environment.all_recovery_parked:
        return result(True, None)
    return result(False, f"preflight step limit reached ({limit})")


def generate_scenario(
    template: ScenarioConfig,
    seed: int,
    *,
    recovery_count: int | None = None,
    initial_count: int | None = None,
    launch_count: int | None = None,
) -> ScenarioConfig:
    """Generate one reproducible, geometrically placeable scenario instance.

    Static deck geometry, resources, operation rules, and task durations remain
    unchanged. The seed controls the recovery sequence, pre-existing starboard
    aircraft, their categories/sites, and the recovered-aircraft launch subset.
    """

    generation = template.generation
    if generation is None or not generation.enabled:
        return template

    rng = np.random.default_rng(seed)
    # Counts are drawn once so rejection sampling for geometry/path feasibility
    # does not collapse the distribution toward whichever count is easiest to
    # place.  This guarantees that the configured count range remains observable
    # across seeds.
    recovery_count = _resolve_count(
        "recovery_count",
        recovery_count,
        generation.recovery_count_range,
        rng,
    )
    initial_count = _resolve_count(
        "initial_count",
        initial_count,
        generation.initial_deck_count_range,
        rng,
    )
    recovered_launch_count, initial_launch_count = _resolve_exact_launch_counts(
        launch_count,
        recovery_count=recovery_count,
        initial_count=initial_count,
        initial_category_minimums=generation.initial_category_minimums,
    )
    sampled_template = replace(
        template,
        sites=resample_parking_sites(template, seed),
        parking_sampling_seed=int(seed),
    )
    last_rejection: str | None = None
    for _ in range(generation.max_attempts):
        recovery_types = _sample_types(
            rng,
            recovery_count,
            generation.aircraft_type_weights,
        )
        if len(set(recovery_types)) < generation.recovery_min_distinct_types:
            last_rejection = "recovery aircraft diversity requirement was not met"
            continue
        recovery_zone = sampled_template.environment.recovery_parking_zone
        bow_sites = tuple(
            site
            for site in sampled_template.sites.values()
            if site.zone == recovery_zone and site.source == "sampled"
        )
        if _place_types(sampled_template, recovery_types, bow_sites, rng) is None:
            last_rejection = "recovery aircraft have no non-overlapping static bow layout"
            continue

        categories = _sample_initial_categories(
            rng,
            initial_count,
            generation.initial_category_minimums,
            generation.initial_category_weights,
            exact_launch_count=initial_launch_count,
        )
        initial_types = _sample_types(
            rng,
            initial_count,
            generation.aircraft_type_weights,
        )
        if len(set(initial_types)) < generation.initial_min_distinct_types:
            last_rejection = "initial-deck aircraft diversity requirement was not met"
            continue
        starboard_sites = tuple(
            site
            for site in sampled_template.sites.values()
            if site.zone in generation.initial_site_zones and site.source == "sampled"
        )
        initial_sites = _place_types(sampled_template, initial_types, starboard_sites, rng)
        if initial_sites is None:
            last_rejection = "initial-deck aircraft have no non-overlapping static layout"
            continue

        launch_indices = _sample_recovered_launch_indices(
            rng,
            recovery_count,
            generation.recovered_launch_fraction_range,
            exact_launch_count=recovered_launch_count,
        )
        aircraft = _build_aircraft(
            recovery_types,
            launch_indices,
            initial_types,
            categories,
            initial_sites,
            recovery_task_templates=generation.recovery_task_templates,
            initial_task_templates=generation.initial_task_templates,
            fuel_tons_range=generation.fuel_tons_range,
            weapon_type_weights=generation.weapon_type_weights,
            rng=rng,
        )
        scenario = replace(
            sampled_template,
            name=f"{sampled_template.name}_seed_{seed}",
            # Initial aircraft use the exact heading selected by the same
            # coordinate-times-heading catalogue used for recovery/relocation.
            # Keep the physical site IDs so occupancy semantics remain one
            # aircraft per coordinate.
            sites={
                **sampled_template.sites,
                **{site.id: site for site in initial_sites},
            },
            aircraft=aircraft,
            recovery_interval_min=generation.recovery_interval_min,
            generation_seed=int(seed),
        )
        scenario.validate()
        preflight = preflight_recovery_feasibility(scenario)
        if not (
            preflight.passed
            and preflight.recovery_taxi_started == recovery_count
        ):
            last_rejection = (
                "recovery preflight rejected layout: "
                f"{preflight.reason or 'incomplete recovery witness'} "
                f"({preflight.recovery_taxi_started}/{recovery_count} recovery taxis started)"
            )
            continue
        return scenario

    detail = f"; last rejection: {last_rejection}" if last_rejection else ""
    raise RuntimeError(
        f"failed to generate a placeable scenario for seed {seed} "
        f"after {generation.max_attempts} attempts{detail}"
    )


def scenario_manifest(config: ScenarioConfig) -> dict[str, object]:
    """Serialize the generated variables needed to inspect/reproduce an instance."""

    recovery_aircraft = sorted(
        (item for item in config.aircraft if item.recovery_order is not None),
        key=lambda item: item.recovery_order or 0,
    )
    initial_aircraft = [item for item in config.aircraft if item.recovery_order is None]
    return {
        "contract": SCENARIO_MANIFEST_CONTRACT,
        "schema_version": SCENARIO_MANIFEST_SCHEMA_VERSION,
        "scenario_fingerprint": scenario_fingerprint(config),
        "scenario": config.name,
        "generation_seed": config.generation_seed,
        "recovery_start_time_min": config.environment.recovery_start_time_min,
        "recovery_interval_min": config.recovery_interval_min,
        "recovery_aircraft": [
            {
                "id": item.id,
                "type": item.type_name,
                "recovery_order": item.recovery_order,
                "arrival_time_min": (
                    config.environment.recovery_start_time_min
                    + ((item.recovery_order or 1) - 1) * config.recovery_interval_min
                ),
                "launch_required": item.launch_required,
                "fuel_tons": item.fuel_tons,
                "weapon_type": item.weapon_type,
                "relocation_required": item.relocation_required,
                "tasks": list(item.tasks),
            }
            for item in recovery_aircraft
        ],
        "initial_deck_aircraft": [
            {
                "id": item.id,
                "type": item.type_name,
                "initial_site": item.initial_site,
                "category": (
                    "launch_required"
                    if item.launch_required
                    else "fixed"
                    if item.fixed
                    else "movable_nonlaunch"
                ),
                "launch_required": item.launch_required,
                "movable": item.movable,
                "fixed": item.fixed,
                "fuel_tons": item.fuel_tons,
                "weapon_type": item.weapon_type,
                "relocation_required": item.relocation_required,
                "tasks": list(item.tasks),
            }
            for item in initial_aircraft
        ],
        "launch_aircraft_ids": [item.id for item in config.aircraft if item.launch_required],
    }


def save_scenario_manifest(config: ScenarioConfig, path: str | Path) -> Path:
    """Write a generated scenario manifest as readable UTF-8 JSON."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(scenario_manifest(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output


def _sample_integer(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    low, high = bounds
    return int(rng.integers(low, high + 1))


def _resolve_count(
    name: str,
    requested: int | None,
    bounds: tuple[int, int],
    rng: np.random.Generator,
) -> int:
    """Resolve a sampled or curriculum-forced count within configured bounds."""

    if requested is None:
        return _sample_integer(rng, bounds)
    low, high = bounds
    value = int(requested)
    if not low <= value <= high:
        raise ValueError(f"{name}={value} is outside configured range [{low}, {high}]")
    return value


def _sample_types(
    rng: np.random.Generator,
    count: int,
    weights: dict[str, float],
) -> tuple[str, ...]:
    names = tuple(weights)
    probabilities = np.asarray([weights[name] for name in names], dtype=np.float64)
    probabilities /= probabilities.sum()
    return tuple(str(value) for value in rng.choice(names, size=count, p=probabilities))


def _sample_initial_categories(
    rng: np.random.Generator,
    count: int,
    minimums: dict[str, int],
    weights: dict[str, float],
    *,
    exact_launch_count: int | None = None,
) -> tuple[str, ...]:
    if exact_launch_count is not None:
        minimum_launch = minimums.get("launch_required", 0)
        nonlaunch_minimum = sum(
            minimums.get(category, 0)
            for category in GENERATION_CATEGORIES
            if category != "launch_required"
        )
        if not minimum_launch <= exact_launch_count <= count - nonlaunch_minimum:
            raise ValueError(
                "requested initial launch count conflicts with initial category minimums"
            )
        categories = ["launch_required"] * exact_launch_count
        for category in sorted(GENERATION_CATEGORIES - {"launch_required"}):
            categories.extend([category] * minimums.get(category, 0))
        remaining = count - len(categories)
        nonlaunch_names = tuple(
            name for name in weights if name != "launch_required"
        )
        if remaining and not nonlaunch_names:
            raise ValueError("initial category weights require a non-launch category")
        if remaining:
            probabilities = np.asarray(
                [weights[name] for name in nonlaunch_names], dtype=np.float64
            )
            probabilities /= probabilities.sum()
            categories.extend(
                str(value)
                for value in rng.choice(nonlaunch_names, size=remaining, p=probabilities)
            )
        rng.shuffle(categories)
        return tuple(categories)
    categories: list[str] = []
    for category in sorted(GENERATION_CATEGORIES):
        categories.extend([category] * minimums.get(category, 0))
    remaining = count - len(categories)
    names = tuple(weights)
    probabilities = np.asarray([weights[name] for name in names], dtype=np.float64)
    probabilities /= probabilities.sum()
    if remaining:
        categories.extend(str(value) for value in rng.choice(names, size=remaining, p=probabilities))
    rng.shuffle(categories)
    return tuple(categories)


def _sample_recovered_launch_indices(
    rng: np.random.Generator,
    recovery_count: int,
    fraction_range: tuple[float, float],
    *,
    exact_launch_count: int | None = None,
) -> frozenset[int]:
    if exact_launch_count is None:
        fraction_min, fraction_max = fraction_range
        minimum = math.ceil(fraction_min * recovery_count)
        maximum = math.floor(fraction_max * recovery_count)
        maximum = max(minimum, maximum)
        launch_count = int(rng.integers(minimum, maximum + 1)) if maximum else 0
    else:
        launch_count = int(exact_launch_count)
        if not 0 <= launch_count <= recovery_count:
            raise ValueError("requested recovered launch count is outside [0, recovery_count]")
    if launch_count == 0:
        return frozenset()
    return frozenset(int(value) for value in rng.choice(recovery_count, size=launch_count, replace=False))


def _resolve_exact_launch_counts(
    requested_total: int | None,
    *,
    recovery_count: int,
    initial_count: int,
    initial_category_minimums: dict[str, int],
) -> tuple[int | None, int | None]:
    """Split an exact suite-level launch target without weakening categories.

    Recovered aircraft are preferred for launch.  The remaining initial aircraft
    keep the configured movable/fixed non-launch category minima, so a requested
    final-retained count cannot silently disappear during sampling.
    """

    if requested_total is None:
        return None, None
    total = int(requested_total)
    if not 0 <= total <= recovery_count + initial_count:
        raise ValueError("requested total launch count is outside the aircraft total")
    minimum_initial_launch = initial_category_minimums.get("launch_required", 0)
    minimum_initial_nonlaunch = sum(
        initial_category_minimums.get(category, 0)
        for category in GENERATION_CATEGORIES
        if category != "launch_required"
    )
    maximum_initial_launch = initial_count - minimum_initial_nonlaunch
    initial_lower = max(minimum_initial_launch, total - recovery_count)
    initial_upper = min(maximum_initial_launch, total)
    if initial_lower > initial_upper:
        raise ValueError(
            "requested total launch count conflicts with initial-deck category minimums"
        )
    initial_launch_count = initial_lower
    return total - initial_launch_count, initial_launch_count


def _place_types(
    config: ScenarioConfig,
    type_names: tuple[str, ...],
    sites: tuple[ParkingSite, ...],
    rng: np.random.Generator,
) -> tuple[ParkingSite, ...] | None:
    """Assign non-overlapping legal sites using randomized backtracking."""

    if len(type_names) > len(sites):
        return None
    footprints: dict[tuple[int, str, float], tuple[tuple[float, float], ...]] = {}
    candidates: dict[int, list[ParkingSite]] = {}
    for index, type_name in enumerate(type_names):
        compatible: list[ParkingSite] = []
        for site in sites:
            for pose_candidate in _site_heading_candidates(config, site):
                footprint = _site_footprint(config, type_name, pose_candidate)
                if footprint is not None:
                    key = (index, pose_candidate.id, pose_candidate.pose.heading_deg)
                    footprints[key] = footprint
                    compatible.append(pose_candidate)
        rng.shuffle(compatible)
        if not compatible:
            return None
        candidates[index] = compatible

    # Place large/constrained aircraft first while returning assignments in the
    # original sampled order.
    order = sorted(
        range(len(type_names)),
        key=lambda index: (
            len(candidates[index]),
            -config.aircraft_types[type_names[index]].length_m
            * config.aircraft_types[type_names[index]].width_m,
        ),
    )
    assignments: list[ParkingSite | None] = [None] * len(type_names)
    used_sites: set[str] = set()
    placed_footprints: list[tuple[tuple[float, float], ...]] = []

    def search(depth: int) -> bool:
        if depth == len(order):
            return True
        index = order[depth]
        for site in candidates[index]:
            if site.id in used_sites:
                continue
            footprint = footprints[(index, site.id, site.pose.heading_deg)]
            if any(polygons_intersect(footprint, other) for other in placed_footprints):
                continue
            assignments[index] = site
            used_sites.add(site.id)
            placed_footprints.append(footprint)
            if search(depth + 1):
                return True
            placed_footprints.pop()
            used_sites.remove(site.id)
            assignments[index] = None
        return False

    if not search(0):
        return None
    return tuple(site for site in assignments if site is not None)


def _site_heading_candidates(
    config: ScenarioConfig,
    site: ParkingSite,
) -> tuple[ParkingSite, ...]:
    """Materialize the legal heading catalogue at one physical coordinate."""

    options = config.parking_sampling_zone_heading_options_deg.get(site.zone)
    if not options:
        return (site,)
    tolerance = config.parking_sampling_launch_heading_tolerance_deg
    if tolerance is not None:
        nearest_runway = min(
            config.runways.values(),
            key=lambda runway: distance(
                (site.pose.x, site.pose.y),
                (runway.entry_pose.x, runway.entry_pose.y),
            ),
        )
        required_heading = heading_between(site.pose, nearest_runway.entry_pose)
        options = tuple(
            heading
            for heading in options
            if abs(normalize_angle_deg(heading - required_heading)) <= tolerance
        )
    return tuple(
        ParkingSite(
            id=site.id,
            zone=site.zone,
            pose=Pose(site.pose.x, site.pose.y, heading % 360.0),
            source=site.source,
        )
        for heading in options
    )


def _site_footprint(
    config: ScenarioConfig,
    type_name: str,
    site: ParkingSite,
) -> tuple[tuple[float, float], ...] | None:
    aircraft_type = config.aircraft_types[type_name]
    footprint = aircraft_polygon(site.pose, aircraft_type, config.safety_margin_m)
    if not polygon_contains_polygon(config.deck_polygon, footprint):
        return None
    if not polygon_contains_polygon(config.parking_zones[site.zone], footprint):
        return None
    if any(polygons_intersect(footprint, obstacle) for obstacle in config.deck_obstacles.values()):
        return None
    return footprint


def _build_aircraft(
    recovery_types: tuple[str, ...],
    recovery_launch_indices: frozenset[int],
    initial_types: tuple[str, ...],
    initial_categories: tuple[str, ...],
    initial_sites: tuple[ParkingSite, ...],
    *,
    recovery_task_templates: dict[str, tuple[str, ...]],
    initial_task_templates: dict[str, tuple[str, ...]],
    fuel_tons_range: tuple[float, float],
    weapon_type_weights: dict[str, float],
    rng: np.random.Generator,
) -> tuple[AircraftDefinition, ...]:
    aircraft: list[AircraftDefinition] = []
    for index, type_name in enumerate(recovery_types):
        launch_required = index in recovery_launch_indices
        aircraft.append(
            AircraftDefinition(
                id=f"R{index + 1:02d}",
                type_name=type_name,
                recovery_order=index + 1,
                launch_required=launch_required,
                movable=True,
                fixed=False,
                initial_site=None,
                initial_pose=None,
                tasks=recovery_task_templates[
                    "launch_required" if launch_required else "nonlaunch"
                ],
                fuel_tons=_sample_fuel_tons(rng, fuel_tons_range),
                weapon_type=_sample_weapon_type(rng, weapon_type_weights),
                # Recovery aircraft receive one-stop support at the sampled
                # recovery berth.  A subsequent relocation is generated only
                # when it is needed to clear a launch route, not as a required
                # surrogate for a support-vehicle dispatch.
                relocation_required=False,
            )
        )
    for index, (type_name, category, site) in enumerate(
        zip(initial_types, initial_categories, initial_sites)
    ):
        launch_required = category == "launch_required"
        fixed = category == "fixed"
        aircraft.append(
            AircraftDefinition(
                id=f"D{index + 1:02d}",
                type_name=type_name,
                recovery_order=None,
                launch_required=launch_required,
                movable=not fixed,
                fixed=fixed,
                initial_site=site.id,
                initial_pose=None,
                tasks=initial_task_templates[category],
                fuel_tons=_sample_fuel_tons(rng, fuel_tons_range),
                weapon_type=_sample_weapon_type(rng, weapon_type_weights),
                relocation_required=False,
            )
        )
    return tuple(aircraft)


def _sample_fuel_tons(
    rng: np.random.Generator,
    bounds: tuple[float, float],
) -> float:
    """Sample a reproducible one-decimal fuel load from the configured range."""

    low, high = bounds
    return round(float(rng.uniform(low, high)), 1)


def _sample_weapon_type(
    rng: np.random.Generator,
    weights: dict[str, float],
) -> str:
    """Sample a weapon package independently of the airframe type."""

    names = tuple(weights)
    probabilities = np.asarray([weights[name] for name in names], dtype=np.float64)
    probabilities /= probabilities.sum()
    return str(rng.choice(names, p=probabilities))
