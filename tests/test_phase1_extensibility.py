from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from deck_rl import DeckOperationEnv, load_scenario
from deck_rl.cli import build_parser
from deck_rl.observation import build_observation
from deck_rl.solver import SolverOutcome, SolverRegistry
from deck_rl.visualization import build_visualization_payload


CONFIG = Path("configs/ford_one_stop.yaml")


def _write_extended_config(tmp_path: Path) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    polygon = raw["deck"]["polygon_m"]
    polygon[0] = [polygon[0][0], polygon[0][1] - 5.0]

    zones = raw["deck"]["parking_zones_m"]
    zones["starboard_queue"] = zones.pop("starboard_transition")
    zones["midships"] = zones["starboard_queue"]
    sampling = raw["deck"]["parking_sampling"]
    sampling["zone_headings_deg"]["starboard_queue"] = sampling[
        "zone_headings_deg"
    ].pop("starboard_transition")
    sampling["zone_id_prefixes"]["starboard_queue"] = sampling[
        "zone_id_prefixes"
    ].pop("starboard_transition")
    sampling["zone_headings_deg"]["midships"] = 0.0
    sampling["zone_id_prefixes"]["midships"] = "M"
    for site in raw["deck"]["parking_sites"]:
        if site["zone"] == "starboard_transition":
            site["zone"] = "starboard_queue"
    raw["scenario_generation"]["initial_deck"]["site_zones"] = [
        "starboard_queue"
    ]
    environment = raw["environment"]
    environment["relocation_target_zones"] = [
        "starboard_queue" if zone == "starboard_transition" else zone
        for zone in environment["relocation_target_zones"]
    ]
    environment["relocation_zone_sequence"] = [
        "starboard_queue" if zone == "starboard_transition" else zone
        for zone in environment["relocation_zone_sequence"]
    ]

    raw["aircraft_types"]["NEW"] = {"length_m": 18.0, "width_m": 11.0}
    raw["aircraft"][0]["type"] = "NEW"
    raw["aircraft"][0]["tasks"].append("inspect")

    raw["resources"]["inspection"] = 7
    raw["support"]["enabled_operations"].append("inspect")
    raw["support"]["task_resources"]["inspect"] = "inspection"
    raw["support"]["duration_rules"]["fixed_by_task_min"] = {"inspect": 6.5}

    output = tmp_path / "extended.yaml"
    output.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return output


def test_environment_extensions_require_only_configuration_changes(tmp_path: Path) -> None:
    config = load_scenario(_write_extended_config(tmp_path))
    environment = DeckOperationEnv(config)
    state = environment.observe()
    observation = build_observation(state, environment.legal_actions())
    payload = build_visualization_payload(config, environment.summary())

    assert config.deck_polygon[0][1] == 6.532
    assert "midships" in payload["deck"]["zones"]
    assert "starboard_queue" in payload["deck"]["zones"]
    assert "starboard_transition" not in payload["deck"]["zones"]
    assert payload["aircraftTypes"]["NEW"]["lengthM"] == 18.0
    assert payload["resources"]["inspection"] == 7
    assert config.task_fixed_duration_min["inspect"] == 6.5
    assert payload["modelParameters"]["taskDurationRules"][
        "fixedByTaskMin"
    ] == {"inspect": 6.5}
    assert environment.summary()["configured_parameters"]["task_duration_rules"][
        "fixed_by_task_min"
    ] == {"inspect": 6.5}

    new_type_aircraft = next(item for item in state.aircraft if item.type_name == "NEW")
    aircraft_index = [item.id for item in state.aircraft].index(new_type_aircraft.id)
    assert not np.allclose(observation.aircraft[aircraft_index, 5:8], 0.0)

    new_zone_site = next(item for item in state.sites if item.zone == "midships")
    site_index = [item.id for item in state.sites].index(new_zone_site.id)
    assert not np.allclose(observation.sites[site_index, 2:5], 0.0)

    inspect_index = next(
        index
        for index, task in enumerate(state.tasks)
        if task.task_type == "inspect"
    )
    assert not np.allclose(observation.tasks[inspect_index, 0:4], 0.0)


def test_visualizer_is_data_driven_for_extensible_values() -> None:
    source = Path("visualization/app.js").read_text(encoding="utf-8")

    assert "data.deck.boundsM" in source
    assert 'setAttribute("viewBox", "2 5 340 91")' not in source
    assert "configuredOperations" in source
    assert "operationStyle(record.operation)" in source
    assert "aircraftColor(definition.type)" in source
    assert "typeDefinition.lengthM" in source


def test_registered_solver_uses_shared_cli_and_result_protocol(monkeypatch) -> None:
    registry = SolverRegistry()

    class ExternalSolver:
        def solve(self, environment):
            return SolverOutcome(
                schedule=environment.summary(),
                algorithm="external",
                label="External test solver",
                metrics={"score": 1.0},
            )

    registry.register("external", lambda options: ExternalSolver())
    monkeypatch.setattr("deck_rl.cli.get_solver_registry", lambda: registry)

    parser = build_parser()
    args = parser.parse_args([
        "solve",
        "--algorithm",
        "external",
        "--fixed-scenario",
    ])
    assert isinstance(
        next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction)),
        argparse._SubParsersAction,
    )
    assert args.algorithm == "external"

    outcome = registry.create("external").solve(
        DeckOperationEnv(load_scenario(CONFIG))
    )
    summary = outcome.summary()
    assert summary["contract"] == "deck-ops/schedule"
    assert summary["solver"]["contract"] == "deck-ops/solver-result"
    assert summary["solver"]["name"] == "external"
    assert summary["solver"]["metrics"] == {"score": 1.0}


def test_builtin_solver_registry_is_available_without_cli_changes() -> None:
    from deck_rl.solver import get_solver_registry

    assert set(get_solver_registry(discover_plugins=False).names()) >= {
        "heuristic",
        "random",
        "ppo",
        "beam",
        "lns",
    }
