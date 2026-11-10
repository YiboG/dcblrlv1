from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.geometry import aircraft_polygon
from deck_rl_v2.gui import render_aircraft_rgba
from deck_rl_v2.program import DeckProgram, ProgramOptions, ProgramRequest
from deck_rl_v2.scenario import apply_mission_input, load_scenario_v2
from deck_rl_v2.viewer import _type_assets


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_mission_input_overrides_landing_takeoff_and_tasks() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")
    updated = apply_mission_input(
        scenario,
        flights=[
            {
                "aircraft": "P01",
                "landing_time_min": 4.0,
                "takeoff_time_min": 24.0,
                "tasks": ["fuel", "ins"],
            },
            {
                "id": "P05",
                "type": "F35C",
                "landing_time_min": 20.0,
                "launch_required": False,
                "tasks": [],
            },
        ],
        deck_aircraft=[
            {"id": "D01", "type": "F35C", "slot": "R105", "wings": "folded"}
        ],
    )

    assert updated.aircraft_by_id["P01"].arrival_time_min == 4.0
    assert updated.aircraft_by_id["P01"].takeoff_time_min == 24.0
    assert updated.aircraft_by_id["P01"].tasks == ("fuel", "ins")
    assert updated.aircraft_by_id["P05"].launch_required is False
    assert updated.deck_by_id["D01"].slot_id == "R105"
    assert "R105" in updated.deck_slot_ids


def test_invalid_deck_aircraft_is_rejected() -> None:
    scenario = load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")

    with pytest.raises(ValueError, match="unknown slot"):
        apply_mission_input(
            scenario,
            deck_aircraft=[{"id": "D01", "type": "F35C", "slot": "NO_SUCH"}],
        )
    with pytest.raises(ValueError, match="wings"):
        apply_mission_input(
            scenario,
            deck_aircraft=[
                {"id": "D01", "type": "E2C", "slot": "SP02", "wings": "sideways"}
            ],
        )


def test_unfolded_outline_is_wider_than_folded(scenario_4) -> None:
    aircraft_type = scenario_4.aircraft_types["J15"]
    folded = aircraft_polygon(aircraft_type, Pose(0, 0, 0))
    unfolded = aircraft_polygon(aircraft_type, Pose(0, 0, 0), form="unfolded")

    assert aircraft_type.unfolded_outline_width_m > aircraft_type.outline_width_m
    assert (
        unfolded.bounds[3] - unfolded.bounds[1]
        > folded.bounds[3] - folded.bounds[1]
    )


def test_picture_assets_expose_folded_and_unfolded_forms(scenario_4) -> None:
    assets = _type_assets(SimpleNamespace(scenario=scenario_4))

    for asset in assets.values():
        assert asset["href_folded"].startswith("data:image/png;base64,")
        assert asset["href_unfolded"].startswith("data:image/png;base64,")
        assert asset["outline_folded"]
        assert asset["outline_unfolded"]


def test_gui_picture_forms_differ(scenario_4) -> None:
    aircraft_type = scenario_4.aircraft_types["E2C"]
    folded = render_aircraft_rgba("E2C", 0.0, 8.0, aircraft_type, form="folded")
    unfolded = render_aircraft_rgba("E2C", 0.0, 8.0, aircraft_type, form="unfolded")

    assert folded is not None and unfolded is not None
    folded_box = folded.getchannel("A").getbbox()
    unfolded_box = unfolded.getchannel("A").getbbox()
    assert folded_box is not None and unfolded_box is not None
    assert (unfolded_box[3] - unfolded_box[1]) > (folded_box[3] - folded_box[1])


def test_takeoff_release_and_deck_obstacle_are_used(tmp_path) -> None:
    request = ProgramRequest(
        scenario_path=str(CONFIGS / "deck_v2_4ac.yaml"),
        options=ProgramOptions(
            time_limit_seconds=10,
            write_viewer=False,
            write_figure=False,
        ),
        output_dir=str(tmp_path),
        flights=(
            {
                "aircraft": "P01",
                "takeoff_time_min": 24.0,
                "tasks": ["fuel", "ins"],
            },
        ),
        deck_aircraft=(
            {"id": "D01", "type": "J15", "slot": "R101", "wings": "folded"},
        ),
    )
    result = DeckProgram.from_request(request).run()

    assert result.feasible
    assert result.report.plan is not None
    assert result.report.plan.schedule.schedules["P01"].launch_start_min >= 24.0
    assert "R101" not in result.report.allocation.assignments.values()
    assert result.report.clearance is not None and result.report.clearance.ok
    assert result.report.audit is not None and result.report.audit.ok
