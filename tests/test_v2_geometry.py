from __future__ import annotations

import math
from dataclasses import replace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.geometry import (
    aircraft_polygon,
    deck_polygon,
    ensure_valid_layout,
    island_polygon,
    layout_warnings,
    slot_envelope,
    tow_footprint,
    validate_layout,
)
from deck_rl_v2.path_network import build_takeoff_track
from deck_rl_v2.scenario import SlotV2
from deck_rl_v2.two_phase import assign_two_phase_slots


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


def test_adjacent_reference_slots_keep_aircraft_clearance(scenario_4) -> None:
    first = scenario_4.slot_by_id["R101"]
    second = scenario_4.slot_by_id["R102"]

    # Reference spotting is angled and irregular: the hard constraint applies
    # to every supported aircraft pair, not a fixed horizontal cell pitch.
    for first_type in first.supported_types:
        for second_type in second.supported_types:
            left = aircraft_polygon(scenario_4.aircraft_types[first_type], first.pose)
            right = aircraft_polygon(scenario_4.aircraft_types[second_type], second.pose)
            assert left.distance(right) >= scenario_4.clearance_m - 1e-6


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


@pytest.mark.parametrize("type_name", ["J15", "F35C", "E2C"])
def test_every_reference_slot_has_clearance_for_aircraft_and_nose_tractor(
    scenario_4, type_name
) -> None:
    # A parked silhouette can fit while its nose-mounted tractor clips the
    # bow. Slot endpoints must also be legal for the towing path network.
    assert scenario_4.tow_collision_radius_m == pytest.approx(2.0)
    allowed = deck_polygon(scenario_4).buffer(-0.5 * scenario_4.clearance_m).difference(
        island_polygon(scenario_4).buffer(scenario_4.clearance_m)
    )
    aircraft_type = scenario_4.aircraft_types[type_name]
    for slot in scenario_4.slots:
        if type_name not in slot.supported_types:
            continue
        footprint = tow_footprint(
            aircraft_type,
            slot.pose,
            scenario_4.tow_collision_radius_m,
            scenario_4.tow_collision_shape,
        )
        assert allowed.covers(footprint), f"{slot.id}/{type_name}: aircraft or tractor leaves towable deck"


@pytest.mark.parametrize("runway_id", ["CAT1", "CAT2", "CAT3", "CAT4"])
@pytest.mark.parametrize("type_name", ["J15", "F35C", "E2C"])
def test_complete_ground_roll_keeps_full_aircraft_on_deck(
    scenario_4, runway_id, type_name
) -> None:
    runway = next(item for item in scenario_4.runways if item.id == runway_id)
    assert runway.takeoff_roll_m == pytest.approx(100.0)
    track, _ = build_takeoff_track(runway, step_m=1.0)
    roll_poses = [
        pose for pose in track
        if math.hypot(pose.x - runway.entry_pose.x, pose.y - runway.entry_pose.y)
        <= runway.takeoff_roll_m + 1e-6
    ]
    assert math.hypot(
        roll_poses[-1].x - runway.entry_pose.x,
        roll_poses[-1].y - runway.entry_pose.y,
    ) == pytest.approx(runway.takeoff_roll_m)
    allowed = deck_polygon(scenario_4).buffer(-0.5 * scenario_4.clearance_m).difference(
        island_polygon(scenario_4).buffer(scenario_4.clearance_m)
    )
    for pose in roll_poses:
        footprint = aircraft_polygon(
            scenario_4.aircraft_types[type_name], pose, form=scenario_4.collision_wings
        )
        assert allowed.covers(footprint), (
            f"{runway_id}/{type_name}: ground roll leaves clear deck at ({pose.x:g}, {pose.y:g})"
        )


@pytest.mark.parametrize("type_name", ["J15", "F35C", "E2C"])
def test_cat3_egress_clears_all_fifteen_fixed_recovery_aircraft(scenario_15, type_name) -> None:
    assignments = assign_two_phase_slots(scenario_15)
    assert assignments is not None
    assert len(assignments) == 15
    parked = {
        aircraft.id: aircraft_polygon(
            scenario_15.aircraft_types[aircraft.type_name],
            scenario_15.slot_by_id[assignments[aircraft.id]].pose,
        )
        for aircraft in scenario_15.fleet
    }
    runway = next(item for item in scenario_15.runways if item.id == "CAT3")
    track, _ = build_takeoff_track(runway, step_m=1.0)
    minimum_clearance = scenario_15.clearance_m + 0.1
    for pose in track:
        moving = aircraft_polygon(
            scenario_15.aircraft_types[type_name], pose, form=scenario_15.collision_wings
        )
        for aircraft_id, footprint in parked.items():
            assert moving.distance(footprint) >= minimum_clearance - 1e-6, (
                f"CAT3/{type_name}: egress intersects {aircraft_id}/{assignments[aircraft_id]} "
                f"clearance at ({pose.x:g}, {pose.y:g})"
            )


def test_planning_cells_are_more_conservative_than_actual_silhouettes(scenario_15) -> None:
    big = {
        name: replace(aircraft_type, length_m=22.0, width_m=12.0, outline_points_m=())
        for name, aircraft_type in scenario_15.aircraft_types.items()
    }
    variant = replace(scenario_15, aircraft_types=big)

    assert validate_layout(scenario_15) == []
    for slot in scenario_15.slots:
        for type_name in slot.supported_types:
            footprint = aircraft_polygon(scenario_15.aircraft_types[type_name], slot.pose)
            assert slot_envelope(slot).area > footprint.area

    errors = validate_layout(variant)
    assert errors
    assert any(
        "leaves the deck" in item or "separation" in item or "runway entry" in item
        for item in errors
    )
