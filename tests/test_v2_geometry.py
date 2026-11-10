from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.geometry import (
    aircraft_polygon,
    ensure_valid_layout,
    layout_warnings,
    slot_envelope,
    validate_layout,
)
from deck_rl_v2.scenario import SlotV2


def _slot_copy(scenario, slot_id: str, **changes) -> SlotV2:
    base = scenario.slot_by_id[slot_id]
    return replace(base, **changes)


def test_aircraft_polygon_rotates_with_heading(scenario_4) -> None:
    aircraft_type = scenario_4.aircraft_types["J15"]
    level = aircraft_polygon(aircraft_type, Pose(100.0, 40.0, 0.0))
    turned = aircraft_polygon(aircraft_type, Pose(100.0, 40.0, 90.0))

    level_w, level_h = level.bounds[2] - level.bounds[0], level.bounds[3] - level.bounds[1]
    turned_w, turned_h = turned.bounds[2] - turned.bounds[0], turned.bounds[3] - turned.bounds[1]
    assert level_w == pytest.approx(aircraft_type.outline_length_m, abs=1e-6)
    assert level_h == pytest.approx(aircraft_type.outline_width_m, abs=1e-6)
    assert turned_w == pytest.approx(level_h, abs=1e-6)
    assert turned_h == pytest.approx(level_w, abs=1e-6)


def test_aircraft_margin_expands_the_silhouette(scenario_4) -> None:
    aircraft_type = scenario_4.aircraft_types["F35C"]
    pose = Pose(150.0, 40.0, 30.0)
    plain = aircraft_polygon(aircraft_type, pose)
    buffered = aircraft_polygon(aircraft_type, pose, margin_m=1.0)

    assert buffered.area > plain.area
    assert buffered.contains(plain)


def test_adjacent_slot_envelopes_keep_the_pitch_gap(scenario_4) -> None:
    first = slot_envelope(scenario_4.slot_by_id["R101"])
    second = slot_envelope(scenario_4.slot_by_id["R102"])

    assert first.distance(second) == pytest.approx(1.0, abs=1e-9)
    assert not first.intersects(second)


def test_slot_at_the_same_pose_breaks_silhouette_separation(scenario_4) -> None:
    duplicate = _slot_copy(
        scenario_4,
        "R101",
        id="X01",
        index_in_row=5,
        pose=scenario_4.slot_by_id["R101"].pose,
    )
    broken = replace(scenario_4, slots=scenario_4.slots + (duplicate,))

    errors = validate_layout(broken)
    assert any("separation" in item for item in errors)
    assert any("X01" in item for item in errors)
    assert any("planning cells overlap" in item for item in layout_warnings(broken))


def test_slot_leaving_the_deck_is_detected(scenario_4) -> None:
    moved = _slot_copy(scenario_4, "R101", pose=Pose(2.0, 2.0, 0.0))
    broken = replace(
        scenario_4,
        slots=tuple(moved if slot.id == "R101" else slot for slot in scenario_4.slots),
    )

    errors = validate_layout(broken)
    assert any("leaves the deck" in item for item in errors)


def test_runway_entry_inside_a_slot_is_detected(scenario_4) -> None:
    runway = scenario_4.runways[0]
    moved = _slot_copy(scenario_4, "R101", pose=runway.entry_pose)
    broken = replace(
        scenario_4,
        slots=tuple(moved if slot.id == "R101" else slot for slot in scenario_4.slots),
    )

    errors = validate_layout(broken)
    assert any(f"covers runway entry {runway.id}" in item for item in errors)


def test_row_entrance_inside_a_slot_is_detected(scenario_4) -> None:
    row = scenario_4.rows[0]
    moved_row = replace(row, entrance_pose=scenario_4.slot_by_id["R101"].pose)
    broken = replace(
        scenario_4,
        rows=tuple(moved_row if item.id == row.id else item for item in scenario_4.rows),
    )

    errors = validate_layout(broken)
    assert any(f"row {row.id}: entrance lies inside slot R101" in item for item in errors)


def test_ensure_valid_layout_raises_on_violation(scenario_4) -> None:
    moved = _slot_copy(scenario_4, "R101", pose=Pose(-5.0, -5.0, 0.0))
    broken = replace(
        scenario_4,
        slots=tuple(moved if slot.id == "R101" else slot for slot in scenario_4.slots),
    )

    with pytest.raises(ValueError, match="invalid V2 layout"):
        ensure_valid_layout(broken)


def test_valid_catalogue_has_no_errors(scenario_4) -> None:
    assert validate_layout(scenario_4) == []
    warnings = layout_warnings(scenario_4)
    assert all("planning cells overlap" in item for item in warnings)


def test_22x12_actual_silhouette_only_clips_cat1(scenario_15) -> None:
    big = {
        name: replace(aircraft_type, length_m=22.0, width_m=12.0, outline_points_m=())
        for name, aircraft_type in scenario_15.aircraft_types.items()
    }
    variant = replace(scenario_15, aircraft_types=big)

    errors = validate_layout(variant)

    assert errors
    assert any("SP02/SP04" in item for item in errors)
    assert any("separation" in item or "runway entry" in item for item in errors)
