from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from deck_rl_v2.geometry import validate_layout
from deck_rl_v2.scenario import _parse_slots, load_scenario_v2

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def reference_layout():
    return yaml.safe_load((CONFIGS / "deck_reference_layout.yaml").read_text(encoding="utf-8"))


def _reference_point_m(reference, pixel):
    left, top, right, bottom = reference["pixel_bounds"]
    length, width = reference["dimensions_m"]
    origin_x, origin_y = reference["origin_m"]
    return (
        origin_x + (pixel[0] - left) * length / (right - left),
        origin_y + (bottom - pixel[1]) * width / (bottom - top),
    )


@pytest.mark.parametrize(
    "name,aircraft,launch",
    [("deck_v2_4ac", 4, 4), ("deck_v2_10ac", 10, 10), ("deck_v2_15ac", 15, 15)],
)
def test_v2_fleet_catalogue_is_valid(name: str, aircraft: int, launch: int) -> None:
    scenario = load_scenario_v2(CONFIGS / f"{name}.yaml")

    assert len(scenario.fleet) == aircraft
    assert sum(1 for item in scenario.fleet if item.launch_required) == launch
    assert len(scenario.slots) == 19
    assert len(scenario.rows) == 5
    assert scenario.clearance_m == pytest.approx(1.0)
    assert scenario.min_turn_radius_m == pytest.approx(5.0)
    assert validate_layout(scenario) == []


def test_v2_rows_match_slot_indices(scenario_10) -> None:
    for row in scenario_10.rows:
        assert row.slot_ids
        for order, slot_id in enumerate(row.slot_ids):
            slot = scenario_10.slot_by_id[slot_id]
            assert slot.row == row.id
            assert slot.index_in_row == order
            assert slot.zone == row.zone


def test_v2_every_aircraft_has_a_compatible_slot(scenario_15) -> None:
    for aircraft in scenario_15.fleet:
        compatible = scenario_15.compatible_slots(aircraft.id)
        assert compatible, aircraft.id
        aircraft_type = scenario_15.aircraft_type(aircraft.id)
        for slot in compatible:
            assert aircraft_type.outline_length_m <= slot.envelope_length_m
            assert aircraft_type.outline_width_m <= slot.envelope_width_m


def test_v2_folded_silhouettes_are_smaller_than_the_22x12_cell(scenario_4) -> None:
    for name, aircraft_type in scenario_4.aircraft_types.items():
        assert aircraft_type.outline_length_m <= 22.0, name
        assert aircraft_type.outline_width_m <= 12.0, name


def test_row_order_mismatch_is_rejected(tmp_path) -> None:
    base = CONFIGS / "deck_v2_291x70.yaml"
    child = tmp_path / "bad_rows.yaml"
    child.write_text(
        "\n".join(
            [
                "extends: " + str(base).replace("\\", "/"),
                "name: bad_rows",
                "rows:",
                "  - {id: R1, zone: starboard, slot_ids: [R102, R101, R103, R104, R105], "
                "entrance_pose: [95.0, 21.0, 0.0]}",
                "fleet:",
                "  - {id: P01, type: J15, recovery_order: 1, launch_required: false, tasks: []}",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="index_in_row"):
        load_scenario_v2(child)


def test_unknown_slot_type_is_rejected() -> None:
    raw = [
        {
            "id": "X01",
            "zone": "bow",
            "row": "A",
            "index": 0,
            "pose": [10.0, 10.0, 0.0],
            "supported_types": ["NOPE"],
        }
    ]
    with pytest.raises(ValueError, match="unknown types"):
        _parse_slots(raw, {"J15"})


def test_duplicate_slot_id_is_rejected() -> None:
    raw = [
        {"id": "X01", "zone": "bow", "row": "A", "index": 0, "pose": [10.0, 10.0, 0.0]},
        {"id": "X01", "zone": "bow", "row": "A", "index": 1, "pose": [20.0, 10.0, 0.0]},
    ]
    with pytest.raises(ValueError, match="duplicate slot id"):
        _parse_slots(raw, {"J15"})


def test_heading_is_normalised() -> None:
    raw = [
        {
            "id": "X01",
            "zone": "bow",
            "row": "A",
            "index": 0,
            "pose": [10.0, 10.0, -90.0],
        }
    ]
    slots = _parse_slots(raw, {"J15"})
    assert slots[0].pose.heading_deg == pytest.approx(270.0)


def test_nominal_dimensions_match_the_digitised_profile(scenario_4) -> None:
    assert scenario_4.nominal_dimensions_m == pytest.approx((291.6, 70.1333))


@pytest.mark.parametrize(
    "scenario_attribute,reference_attribute",
    [("deck_polygon", "polygon_px"), ("island_polygon", "island_px")],
)
def test_outline_and_island_follow_reference_calibration(
    scenario_4, reference_layout, scenario_attribute, reference_attribute
) -> None:
    actual = getattr(scenario_4, scenario_attribute)
    pixels = reference_layout[reference_attribute]
    assert len(actual) == len(pixels)
    for point, pixel in zip(actual, pixels):
        # The generated catalogue stores metre coordinates to millimetres.
        assert point == pytest.approx(_reference_point_m(reference_layout, pixel), abs=0.0006)


def test_reference_calibration_inverts_image_y_and_preserves_deck_size(reference_layout) -> None:
    left, top, right, bottom = reference_layout["pixel_bounds"]
    origin_x, origin_y = reference_layout["origin_m"]
    assert _reference_point_m(reference_layout, (left, bottom)) == pytest.approx((origin_x, origin_y))
    assert _reference_point_m(reference_layout, (right, top)) == pytest.approx(
        (origin_x + 291.6, origin_y + 70.1333)
    )


@pytest.mark.parametrize(
    "runway_id,pixel",
    [
        ("CAT1", (1304, 270)),
        ("CAT2", (1056, 99)),
        ("CAT3", (803, 142)),
        ("CAT4", (201, 203)),
    ],
)
def test_numbered_reference_stations_match_yellow_circles(
    scenario_4, reference_layout, runway_id, pixel
) -> None:
    reference_station = next(item for item in reference_layout["stations"] if item["id"] == runway_id)
    assert tuple(reference_station["point_px"]) == pixel
    station = next(
        item for item in scenario_4.metadata["reference_stations"] if item["id"] == runway_id
    )
    assert tuple(station["pose"][:2]) == pytest.approx(
        _reference_point_m(reference_layout, pixel), abs=0.0001
    )
    assert station["pose"][2] == pytest.approx(0.0)
