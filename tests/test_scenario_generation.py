from __future__ import annotations

from collections import Counter
import json
import math

import pytest

from deck_rl import DeckOperationEnv, generate_scenario, load_scenario
from deck_rl.geometry import polygon_contains_polygon, rectangle_polygon
from deck_rl.scenario_generator import save_scenario_manifest, scenario_manifest


CONFIG = "configs/ford_one_stop.yaml"


def test_same_seed_reproduces_the_complete_scenario() -> None:
    template = load_scenario(CONFIG)
    first = generate_scenario(template, 11)
    second = generate_scenario(template, 11)

    assert first == second
    assert scenario_manifest(first) == scenario_manifest(second)


def test_curriculum_can_force_a_count_without_changing_other_ranges() -> None:
    template = load_scenario(CONFIG)
    scenario = generate_scenario(template, 11, recovery_count=3, initial_count=4)

    assert sum(item.recovery_order is not None for item in scenario.aircraft) == 3
    assert sum(item.recovery_order is None for item in scenario.aircraft) == 4

    with pytest.raises(ValueError, match="outside configured range"):
        generate_scenario(template, 11, recovery_count=6)


def test_different_seeds_change_all_requested_scenario_dimensions() -> None:
    template = load_scenario(CONFIG)
    manifests = [scenario_manifest(generate_scenario(template, seed)) for seed in (0, 1, 11)]

    assert {len(item["recovery_aircraft"]) for item in manifests} == {3, 4, 5}
    assert len({tuple(a["type"] for a in item["recovery_aircraft"]) for item in manifests}) > 1
    assert len({tuple(a["initial_site"] for a in item["initial_deck_aircraft"]) for item in manifests}) > 1
    assert len({tuple(a["category"] for a in item["initial_deck_aircraft"]) for item in manifests}) > 1
    assert len({tuple(item["launch_aircraft_ids"]) for item in manifests}) > 1


def test_generated_scenario_obeys_interval_categories_launch_set_and_geometry() -> None:
    template = load_scenario(CONFIG)
    config = generate_scenario(template, 11)
    manifest = scenario_manifest(config)
    recovery = manifest["recovery_aircraft"]
    initial = manifest["initial_deck_aircraft"]

    assert config.generation_seed == 11
    assert config.recovery_interval_min == 2.0
    assert [item["recovery_order"] for item in recovery] == list(range(1, len(recovery) + 1))
    assert [item["arrival_time_min"] for item in recovery] == [
        3.0 + index * 2.0 for index in range(len(recovery))
    ]
    assert len({item["type"] for item in recovery}) >= 2

    category_counts = Counter(item["category"] for item in initial)
    assert category_counts["launch_required"] >= 1
    assert category_counts["movable_nonlaunch"] >= 1
    assert category_counts["fixed"] >= 1
    assert all(config.sites[item["initial_site"]].zone == "starboard_transition" for item in initial)
    assert all(config.sites[item["initial_site"]].source == "sampled" for item in initial)
    for item in initial:
        site = config.sites[item["initial_site"]]
        aircraft_type = config.aircraft_types[item["type"]]
        footprint = rectangle_polygon(
            site.pose,
            aircraft_type.length_m,
            aircraft_type.width_m,
            config.safety_margin_m,
        )
        assert polygon_contains_polygon(config.parking_zones[site.zone], footprint)
    assert all(item["movable"] and not item["fixed"] for item in initial if item["launch_required"])
    assert all(not item["movable"] and item["fixed"] for item in initial if item["category"] == "fixed")

    launch_ids = set(manifest["launch_aircraft_ids"])
    initial_launch_ids = {item["id"] for item in initial if item["launch_required"]}
    recovered_launch_ids = {item["id"] for item in recovery if item["launch_required"]}
    assert launch_ids == initial_launch_ids | recovered_launch_ids
    assert all(
        item["tasks"] == ["fuel", "disarm", "arm", "ins"]
        and not item["relocation_required"]
        and 2.0 <= item["fuel_tons"] <= 6.0
        and item["weapon_type"] in {"A", "B", "C"}
        for item in recovery
    )
    assert all(
        item["tasks"] == (["fuel", "disarm", "arm", "ins"] if item["launch_required"] else [])
        for item in initial
    )
    generation = config.generation
    assert generation is not None
    minimum = math.ceil(generation.recovered_launch_fraction_range[0] * len(recovery))
    maximum = max(minimum, math.floor(generation.recovered_launch_fraction_range[1] * len(recovery)))
    assert minimum <= len(recovered_launch_ids) <= maximum

    environment = DeckOperationEnv(config, seed=11)
    assert environment.max_recovery_parking_depth() == len(recovery)


def test_scenario_manifest_can_be_materialized(tmp_path) -> None:
    config = generate_scenario(load_scenario(CONFIG), 11)
    output = save_scenario_manifest(config, tmp_path / "scenario.json")
    materialized = json.loads(output.read_text(encoding="utf-8"))

    assert materialized == scenario_manifest(config)
    assert materialized["contract"] == "deck-ops/scenario-manifest"
    assert materialized["schema_version"] == 1
    assert len(materialized["scenario_fingerprint"]) == 64
