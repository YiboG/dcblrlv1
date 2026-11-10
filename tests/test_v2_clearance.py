from __future__ import annotations

import json
from dataclasses import replace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.clearance import (
    build_clearance_report,
    clearance_payload,
    write_clearance_report,
)
from deck_rl_v2.scenario import DeckAircraftV2


def test_final_and_path_clearance_pass_for_four_aircraft(plan_4, scenario_4) -> None:
    report = build_clearance_report(scenario_4, plan_4)

    assert report.ok
    assert report.required_m == pytest.approx(1.0)
    assert report.final_min_m is None
    assert report.final_pairs == ()
    assert report.path_min_m is not None
    assert report.path_min_m >= 1.0 - 1e-6
    assert report.checked_slots == 4
    assert report.path_pairs
    assert report.checked_path_poses > 0
    assert report.violations == ()


def test_close_final_placement_is_detected(plan_4, scenario_4) -> None:
    broken = replace(
        scenario_4,
        deck_aircraft=(
            DeckAircraftV2("D01", "J15", "SP03"),
            DeckAircraftV2("D02", "J15", "SP03"),
        ),
    )

    report = build_clearance_report(broken, plan_4)

    assert not report.ok
    assert report.final_min_m == pytest.approx(0.0)
    assert any(item.startswith("final D01") for item in report.violations)


def test_slot_leaving_the_deck_is_detected(plan_4, scenario_4) -> None:
    moved = replace(
        scenario_4.slot_by_id["SP03"],
        pose=Pose(2.0, 2.0, 0.0),
    )
    broken = replace(
        scenario_4,
        slots=tuple(moved if slot.id == "SP03" else slot for slot in scenario_4.slots),
        deck_aircraft=(DeckAircraftV2("D01", "J15", "SP03"),),
    )

    report = build_clearance_report(broken, plan_4)

    assert not report.ok
    assert any(
        "final D01/SP03: footprint leaves the deck" in item
        for item in report.violations
    )


def test_clearance_payload_is_json_serialisable(plan_4, scenario_4, tmp_path) -> None:
    report = build_clearance_report(scenario_4, plan_4)
    payload = clearance_payload(report)

    assert payload["required_m"] == pytest.approx(1.0)
    assert payload["final_pairs"] == []
    assert payload["final_min_m"] is None
    assert payload["path_pairs"]
    target = write_clearance_report(report, tmp_path / "clearance.json")
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["ok"] is True
    assert loaded["final_min_m"] is None
    assert loaded["path_min_m"] == pytest.approx(report.path_min_m)
