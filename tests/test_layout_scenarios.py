from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl import load_scenario
from deck_rl.env import DeckOperationEnv
from deck_rl.layout import LayoutGraph
from deck_rl.layout_scenarios import (
    require_capacity,
    validate_capacity,
    validate_site_reachability,
)


SCENARIOS = (
    ("configs/integrated_layout_8.yaml", 8),
    ("configs/integrated_layout_10.yaml", 10),
    ("configs/integrated_layout_15.yaml", 15),
)


@pytest.mark.parametrize(("config_path", "fleet_size"), SCENARIOS)
def test_fleet_capacity_is_accepted(config_path: str, fleet_size: int) -> None:
    config = load_scenario(config_path)
    assert len(config.aircraft) == fleet_size
    graph = LayoutGraph.from_scenario(config)
    report = require_capacity(config, graph, config.aircraft)

    assert report.accepted
    assert report.fleet_size == fleet_size
    assert report.recovery_capacity >= report.recovery_required
    assert report.support_capacity >= report.support_required
    assert report.launch_staging_capacity >= report.launch_required
    assert report.corridor_count >= 2
    assert report.main_corridor_capacity >= 1
    assert report.backup_corridor_capacity >= 1
    movable_types = {a.type_name for a in config.aircraft if a.movable}
    assert set(report.per_type_requirements) == movable_types
    assert all(required <= sites for required, sites in report.per_type_requirements.values())


@pytest.mark.parametrize(("config_path", "fleet_size"), SCENARIOS)
def test_environment_constructs_after_capacity_acceptance(
    config_path: str, fleet_size: int
) -> None:
    config = load_scenario(config_path)
    graph = LayoutGraph.from_scenario(config)
    require_capacity(config, graph, config.aircraft)

    env = DeckOperationEnv(config, seed=0)
    assert len(env.aircraft) == fleet_size
    assert env.done is False
    assert env.deadlocked is False


def test_growing_the_fleet_without_capacity_is_rejected_before_construction() -> None:
    config = load_scenario("configs/integrated_layout_8.yaml")
    graph = LayoutGraph.from_scenario(config)
    recovered = next(
        aircraft for aircraft in config.aircraft if aircraft.recovery_order is not None
    )
    extra = tuple(
        replace(recovered, id=f"X{index}", recovery_order=6 + index)
        for index in range(6)
    )
    fleet = config.aircraft + extra

    report = validate_capacity(config, graph, fleet)
    assert not report.accepted
    assert any("recovery" in failure for failure in report.failures)
    with pytest.raises(ValueError, match="recovery"):
        require_capacity(config, graph, fleet)


def test_a_type_that_does_not_fit_the_declared_sites_is_rejected() -> None:
    config = load_scenario("configs/integrated_layout_8.yaml")
    graph = LayoutGraph.from_scenario(config)
    base = next(
        aircraft
        for aircraft in config.aircraft
        if aircraft.movable and aircraft.recovery_order is not None
    )
    extra = tuple(
        replace(
            base,
            id=f"E{index}",
            type_name="E2C",
            recovery_order=6 + index,
        )
        for index in range(60)
    )

    report = validate_capacity(config, graph, config.aircraft + extra)
    assert not report.accepted
    assert any("E2C" in failure for failure in report.failures)


def test_legacy_layouts_are_not_capacity_evidence() -> None:
    config = load_scenario("configs/ford_one_stop.yaml")
    graph = LayoutGraph.from_scenario(config)
    report = validate_capacity(config, graph, config.aircraft)
    assert not report.accepted
    assert any("explicit" in failure for failure in report.failures)


def test_recovery_and_relocation_paths_are_probed_with_the_real_planner() -> None:
    config = load_scenario("configs/integrated_layout_8.yaml")
    graph = LayoutGraph.from_scenario(config)
    fleet = tuple(
        aircraft
        for aircraft in config.aircraft
        if aircraft.movable and aircraft.type_name == "J15"
    )
    report = validate_site_reachability(config, graph, fleet, probe_limit=1)
    assert report.accepted, report.failures
    assert report.forward_checks
    assert report.reverse_checks
    assert all(success for _, _, success in report.forward_checks)
    assert all(success for _, _, success in report.reverse_checks)
