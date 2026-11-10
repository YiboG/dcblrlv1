from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from deck_rl import load_scenario
from deck_rl.config import resample_parking_sites
from deck_rl.domain import ActionKind, Pose
from deck_rl.geometry import (
    aircraft_polygon,
    heading_between,
    normalize_angle_deg,
    point_in_polygon,
    polygon_contains_polygon,
    rectangle_polygon,
)
from deck_rl.observation import build_observation
from deck_rl.env import DeckOperationEnv


CONFIG = "configs/ford_one_stop.yaml"
CARRIER_DECK_V1_GEOMETRY = "configs/carrier_deck_v1_geometry.yaml"
CARRIER_DECK_V1_PHYSICAL_V2 = "configs/carrier_deck_v1_physical_v2.yaml"


def test_reference_geometry_and_points_are_preserved() -> None:
    config = load_scenario(CONFIG)
    assert config.deck_nominal_dimensions_m == (333.0, 77.0)
    assert math.isclose(config.ideal_recovery_pose.x, 1824 / 13.4414, rel_tol=1e-4)
    assert math.isclose(config.ideal_recovery_pose.y, 832 / 13.4414, rel_tol=1e-4)
    assert [(runway.pose.x, runway.pose.y) for runway in config.runways.values()] == [
        (207.72, 28.72),
        (207.72, 51.19),
        (117.85, 66.44),
        (99.92, 80.2),
    ]
    assert config.deck_bounds_m == (8.853, 11.532, 334.191, 89.723)
    assert len(config.sites) == 404
    assert sum(site.source == "anchor" for site in config.sites.values()) == 20
    assert sum(site.source == "sampled" for site in config.sites.values()) == 384
    assert set(config.parking_zones) == {"bow_recovery", "stern_transition", "starboard_transition"}


def test_carrier_deck_v1_geometry_profile_aligns_outline_and_folded_dimensions() -> None:
    config = load_scenario(CARRIER_DECK_V1_GEOMETRY)

    assert config.name == "carrier_deck_v1_geometry_v1"
    assert config.deck_nominal_dimensions_m == pytest.approx((291.6, 1052 / 15))
    assert config.deck_bounds_m == pytest.approx(
        (119 / 15, 155 / 15, 4492 / 15, 1206 / 15)
    )
    assert len(config.deck_polygon) == 19
    assert config.ideal_recovery_pose.x == pytest.approx(1620 / 15)
    assert config.ideal_recovery_pose.y == pytest.approx(788 / 15)
    assert config.ideal_recovery_pose.heading_deg == 15.0
    assert [coordinate for point in config.deck_obstacles["island"] for coordinate in point] == pytest.approx([
        908 / 15, 407 / 15, 1248 / 15, 407 / 15,
        1248 / 15, 155 / 15, 908 / 15, 155 / 15,
    ])


def test_physical_v2_freezes_the_source_grid_and_hybrid_specification() -> None:
    """The v2 profile must not silently reuse V1 continuous parking geometry."""

    config = load_scenario(CARRIER_DECK_V1_PHYSICAL_V2)
    planner = config.environment.motion_planner

    assert config.name == "carrier_deck_v1_physical_v2"
    assert config.parking_sampling_grid_spacing_m == pytest.approx(32 / 15)
    assert all(
        site.pose.x / (32 / 15) == pytest.approx(round(site.pose.x / (32 / 15)))
        and site.pose.y / (32 / 15) == pytest.approx(round(site.pose.y / (32 / 15)))
        for site in config.sites.values()
        if site.source == "sampled"
    )
    assert config.parking_sampling_zone_heading_options_deg["bow_recovery"] == tuple(
        range(0, 360, 12)
    )
    assert config.parking_sampling_recovery_heading_tolerance_deg == 45.0
    assert config.parking_sampling_launch_heading_tolerance_deg == 45.0
    assert config.parking_lookahead_depth == 0
    assert config.max_parking_targets == 4
    assert {
        name: plane.wheelbase_m
        for name, plane in config.aircraft_types.items()
    } == pytest.approx({"J15": 80 / 15, "F35C": 78 / 15, "E2C": 114 / 15})
    assert planner.planner_mode == "hybrid_astar"
    assert planner.path_grid_resolution_m == pytest.approx(16 / 15)
    assert planner.heading_resolution_deg == 10.0
    assert planner.motion_primitive_length_m == pytest.approx(64 / 15)
    assert planner.steer_angles_deg == (-60.0, -30.0, 0.0, 30.0, 60.0)
    assert planner.hybrid_max_expansions == 50_000
    assert planner.goal_position_tolerance_m == pytest.approx(32 / 15)
    assert planner.goal_heading_tolerance_deg == 30.0
    assert set(config.parking_zones) == {
        "bow_recovery",
        "stern_transition",
        "starboard_transition",
    }
    assert len(config.sites) == 384
    assert all(site.source == "sampled" for site in config.sites.values())
    assert config.environment.enforce_full_aircraft_envelope is True
    assert config.taxi_speed_mps == 1.6
    assert (
        config.recovery_max_turn_deg,
        config.launch_max_turn_deg,
        config.tow_max_turn_deg,
    ) == (60.0, 60.0, 60.0)
    assert (
        config.recovery_initial_straight_m,
        config.launch_final_straight_m,
    ) == (0.0, 0.0)

    assert (config.aircraft_types["J15"].length_m, config.aircraft_types["J15"].width_m) == pytest.approx((290 / 15, 104 / 15))
    assert (config.aircraft_types["F35C"].length_m, config.aircraft_types["F35C"].width_m) == pytest.approx((210 / 15, 114 / 15))
    assert (config.aircraft_types["E2C"].length_m, config.aircraft_types["E2C"].width_m) == pytest.approx((236 / 15, 136 / 15))
    assert len(config.aircraft_types["J15"].outline_points_m) > 4
    assert len(config.aircraft_types["F35C"].outline_points_m) > 4
    assert len(config.aircraft_types["E2C"].outline_points_m) > 4
    assert {
        round(site.pose.heading_deg)
        for site in config.sites.values()
        if site.source == "sampled"
    } == set(range(0, 360, 12))
    environment = DeckOperationEnv(config)
    sampled_site = next(site for site in config.sites.values() if site.source == "sampled")
    heading_candidates = environment._site_target_poses([sampled_site])
    assert {candidate.id for candidate, _ in heading_candidates} == {sampled_site.id}
    assert set(config.parking_sampling_zone_heading_options_deg[sampled_site.zone]) == set(
        range(0, 360, 12)
    )
    nearest_runway = min(
        config.runways.values(),
        key=lambda runway: math.hypot(
            sampled_site.pose.x - runway.entry_pose.x,
            sampled_site.pose.y - runway.entry_pose.y,
        ),
    )
    launch_heading = heading_between(sampled_site.pose, nearest_runway.entry_pose)
    assert {
        candidate_pose.heading_deg
        for _, candidate_pose in heading_candidates
        if candidate_pose is not None
    } <= set(range(0, 360, 12))
    assert all(
        abs(normalize_angle_deg(candidate_pose.heading_deg - launch_heading)) <= 45.0
        for _, candidate_pose in heading_candidates
        if candidate_pose is not None
    )
    j15_footprint = aircraft_polygon(Pose(100.0, 50.0, 0.0), config.aircraft_types["J15"])
    assert j15_footprint[0] == pytest.approx((100.0 + 142.5 / 15, 50.0 + 2.5 / 15))
    j15_rotated = aircraft_polygon(Pose(100.0, 50.0, 90.0), config.aircraft_types["J15"])
    assert j15_rotated[0] == pytest.approx((100.0, 50.0 + 9.5 + 2.5 / 15))
    assert [coordinate for runway in config.runways.values() for coordinate in (
        runway.pose.x, runway.pose.y,
    )] == pytest.approx([
        2976 / 15, 402 / 15,
        2976 / 15, 694 / 15,
        1740 / 15, 908 / 15,
        1532 / 15, 1078 / 15,
    ])


def test_reference_sites_are_in_their_configured_zone() -> None:
    config = load_scenario(CONFIG)
    for site in config.sites.values():
        assert point_in_polygon((site.pose.x, site.pose.y), config.parking_zones[site.zone])


def test_parking_candidates_are_seeded_continuous_samples() -> None:
    config = load_scenario(CONFIG)
    first = resample_parking_sites(config, seed=11)
    repeated = resample_parking_sites(config, seed=11)
    changed = resample_parking_sites(config, seed=12)

    first_sampled = tuple(
        (site.id, site.pose.x, site.pose.y)
        for site in first.values()
        if site.source == "sampled"
    )
    repeated_sampled = tuple(
        (site.id, site.pose.x, site.pose.y)
        for site in repeated.values()
        if site.source == "sampled"
    )
    changed_sampled = tuple(
        (site.id, site.pose.x, site.pose.y)
        for site in changed.values()
        if site.source == "sampled"
    )

    assert first_sampled == repeated_sampled
    assert first_sampled != changed_sampled
    # This guards against quietly reverting to a fixed 8 m parking lattice.
    assert any(
        not math.isclose(site.pose.x / 8.0, round(site.pose.x / 8.0), abs_tol=1e-9)
        for site in first.values()
        if site.source == "sampled"
    )


def test_legacy_parking_candidates_keep_their_single_configured_heading() -> None:
    config = load_scenario(CONFIG)
    environment = DeckOperationEnv(config)
    sampled_site = next(site for site in config.sites.values() if site.source == "sampled")

    assert environment._site_target_poses([sampled_site]) == ((sampled_site, None),)


def test_legal_parking_keeps_the_full_aircraft_envelope_inside_its_zone() -> None:
    config = load_scenario(CONFIG)
    environment = DeckOperationEnv(config)
    environment.step(next(action for action in environment.candidate_actions() if action.kind == ActionKind.ADVANCE))

    parking_actions = [
        action
        for action in environment.legal_actions()
        if action.kind == ActionKind.PARK
    ]
    assert parking_actions
    for action in parking_actions:
        assert action.aircraft_id is not None
        assert action.target_id is not None
        aircraft_type = config.aircraft_types[environment.aircraft[action.aircraft_id].definition.type_name]
        footprint = rectangle_polygon(
            config.sites[action.target_id].pose,
            aircraft_type.length_m,
            aircraft_type.width_m,
            config.safety_margin_m,
        )
        assert polygon_contains_polygon(
            config.parking_zones[config.sites[action.target_id].zone],
            footprint,
        )


def test_runways_are_full_deck_contained_areas() -> None:
    config = load_scenario(CONFIG)
    assert [(runway.entry_pose.x, runway.entry_pose.y) for runway in config.runways.values()] == [
        (150.0, 28.72),
        (150.0, 51.19),
        (70.32, 59.76),
        (45.46, 72.55),
    ]
    for runway in config.runways.values():
        assert runway.width_m == 8.0
        assert len(runway.area_polygon) == 4
        assert polygon_contains_polygon(config.deck_polygon, runway.area_polygon)


def test_observation_coordinates_use_actual_polygon_bounds() -> None:
    config = load_scenario(CONFIG)
    environment = DeckOperationEnv(config)
    actions = environment.candidate_actions()
    observation = build_observation(environment.observe(), actions)

    assert observation.sites[:, :2].min() >= 0.0
    assert observation.sites[:, :2].max() <= 1.0
    assert observation.runways[:, :4].min() >= 0.0
    assert observation.runways[:, :4].max() <= 1.0


def test_aircraft_dimensions_match_reference_document() -> None:
    config = load_scenario(CONFIG)
    assert (config.aircraft_types["J15"].length_m, config.aircraft_types["J15"].width_m) == (21.57, 15.0)
    assert (config.aircraft_types["F35C"].length_m, config.aircraft_types["F35C"].width_m) == (15.7, 13.1)
    assert (config.aircraft_types["E2C"].length_m, config.aircraft_types["E2C"].width_m) == (24.56, 17.596)


def test_highlighted_requirement_parameters_are_configurable() -> None:
    config = load_scenario(CONFIG)
    assert config.support_enabled_operations == ("fuel", "arm", "disarm", "relocate", "ins")
    assert config.support_task_precedence == {
        "arm": ("disarm",),
        "ins": ("fuel", "disarm", "arm"),
    }
    assert config.recovery_interval_min == 2.0
    assert config.recovery_max_turn_deg == 35.0
    assert config.recovery_initial_straight_m == 12.0
    assert config.launch_max_turn_deg == 35.0
    assert config.launch_final_straight_m == 20.0
    assert config.max_concurrent_launch_taxi == 2
    assert config.tow_speed_mps == 0.7
    assert config.tow_collision_radius_m == 0.5
    assert config.tow_max_turn_deg == 35.0
    assert config.resources["fuel"] == 5
    assert config.resources["tow"] == 3
    assert config.parking_lookahead_depth == 2
    assert config.parking_samples_per_zone == 128
    assert config.parking_sampling_enabled is True
    assert config.parking_sampling_seed == 20260807
    assert config.parking_sampling_zone_headings_deg == {
        "bow_recovery": 0.0,
        "stern_transition": 0.0,
        "starboard_transition": 0.0,
    }
    assert config.parking_sampling_zone_id_prefixes == {
        "bow_recovery": "GB",
        "stern_transition": "GS",
        "starboard_transition": "GR",
    }
    assert config.max_parking_targets == 12
    assert config.task_resources == {
        "fuel": "fuel",
        "arm": "weapon",
        "disarm": "weapon",
        "ins": "ins",
    }
    environment = config.environment
    assert environment.recovery_start_time_min == 3.0
    assert environment.recovery_parking_zone == "bow_recovery"
    assert environment.relocation_target_zones == (
        "stern_transition",
        "starboard_transition",
    )
    assert environment.relocation_resource == "tow"
    assert environment.relocation_zone_sequence == (
        "bow_recovery",
        "stern_transition",
        "starboard_transition",
    )
    assert environment.relocation_prerequisite_tasks == ("fuel", "disarm", "arm")
    assert environment.post_relocation_tasks == ("ins",)
    assert config.fuel_base_min == 3.0
    assert config.fuel_per_ton_min == 1.0
    assert config.weapon_duration_by_type_min == {"A": 3.0, "B": 4.0, "C": 5.0}
    assert config.ins_duration_min == 8.0
    assert environment.motion_planner.dogleg_offsets_m == (12.0, -12.0, 24.0, -24.0)
    assert environment.motion_planner.final_heading_tolerance_deg == 5.0
    assert environment.motion_planner.tow_grid_resolution_m == 4.0
    assert environment.motion_planner.tow_grid_max_expansions == 10000
    assert environment.motion_planner.tow_grid_goal_tolerance_factor == 1.5
    assert environment.action_catalog.parking_candidate_probe_multiplier == 20
    assert environment.action_catalog.parking_future_branch_width == 4
    assert environment.action_catalog.recovery_feasibility_beam_width == 8
    assert environment.action_catalog.recovery_feasibility_branch_width == 4
    assert environment.action_catalog.deadlock_parking_probe_limit == 1
    assert config.generation is not None
    assert config.generation.enabled is True
    assert config.generation.recovery_count_range == (3, 5)
    assert config.generation.recovery_interval_min == 2.0
    assert config.generation.initial_deck_count_range == (3, 4)
    assert config.generation.initial_site_zones == ("starboard_transition",)
    assert config.generation.initial_category_minimums == {
        "launch_required": 1,
        "movable_nonlaunch": 1,
        "fixed": 1,
    }
    assert config.generation.recovery_min_distinct_types == 2
    assert config.generation.initial_min_distinct_types == 2
    assert config.generation.recovery_task_templates == {
        "launch_required": ("fuel", "disarm", "arm", "ins"),
        "nonlaunch": ("fuel", "disarm", "arm", "ins"),
    }
    assert config.generation.initial_task_templates == {
        "launch_required": ("fuel", "disarm", "arm", "ins"),
        "movable_nonlaunch": (),
        "fixed": (),
    }
    assert config.generation.fuel_tons_range == (2.0, 6.0)
    assert config.generation.weapon_type_weights == {"A": 0.34, "B": 0.33, "C": 0.33}


def test_environment_tunables_drive_runtime_and_planner() -> None:
    config = load_scenario(CONFIG)
    motion = replace(
        config.environment.motion_planner,
        dogleg_offsets_m=(9.0, -9.0),
        tow_grid_resolution_m=3.0,
    )
    environment_config = replace(
        config.environment,
        recovery_start_time_min=2.5,
        motion_planner=motion,
    )
    tuned = replace(config, environment=environment_config)
    tuned.validate()

    env = DeckOperationEnv(tuned, seed=0)

    assert env.first_recovery_time_min == 2.5
    assert env.planner.dogleg_offsets_m == (9.0, -9.0)
    assert env.planner.tow_grid_resolution_m == 3.0
    recovery_arrivals = [event.time for event in env.events if event.kind.value == "recovery_arrival"]
    assert min(recovery_arrivals) == 2.5


def test_environment_tuning_values_are_required_in_the_single_yaml(tmp_path) -> None:
    raw = yaml.safe_load(Path(CONFIG).read_text(encoding="utf-8"))
    del raw["environment"]["motion_planner"]["dogleg_offsets_m"]
    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

    with pytest.raises(KeyError, match="dogleg_offsets_m"):
        load_scenario(incomplete)


def test_unknown_config_schema_version_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load(Path(CONFIG).read_text(encoding="utf-8"))
    raw["schema_version"] = 2
    unsupported = tmp_path / "unsupported.yaml"
    unsupported.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported config schema_version 2"):
        load_scenario(unsupported)


def test_pre_recovery_deck_and_aircraft_categories_are_validated() -> None:
    config = load_scenario(CONFIG)
    empty_initial_deck = replace(
        config,
        aircraft=tuple(item for item in config.aircraft if item.recovery_order is not None),
    )
    with pytest.raises(ValueError, match="pre-recovery deck"):
        empty_initial_deck.validate()

    launch_aircraft = next(item for item in config.aircraft if item.launch_required)
    invalid_launch_aircraft = replace(launch_aircraft, movable=False, fixed=True)
    invalid_categories = replace(
        config,
        aircraft=tuple(
            invalid_launch_aircraft if item.id == launch_aircraft.id else item
            for item in config.aircraft
        ),
    )
    with pytest.raises(ValueError, match="launch-required aircraft must be movable"):
        invalid_categories.validate()


def test_disabled_support_operation_rejects_aircraft_task() -> None:
    config = load_scenario(CONFIG)
    disabled_fuel = replace(
        config,
        support_enabled_operations=("arm", "disarm", "relocate", "ins"),
        support_task_precedence={"ins": ("arm", "disarm")},
    )
    with pytest.raises(ValueError, match="task fuel is disabled"):
        disabled_fuel.validate()


def test_support_task_precedence_must_be_an_acyclic_graph() -> None:
    config = load_scenario(CONFIG)
    cyclic = replace(
        config,
        support_task_precedence={"fuel": ("arm",), "arm": ("fuel",)},
    )
    with pytest.raises(ValueError, match="must be acyclic"):
        cyclic.validate()

    self_dependent = replace(config, support_task_precedence={"fuel": ("fuel",)})
    with pytest.raises(ValueError, match="self dependency"):
        self_dependent.validate()
