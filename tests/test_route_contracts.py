from __future__ import annotations

import copy
import json
import math

import pytest

from deck_rl_v2.route.contracts import RouteInputError, RouteRequest
from deck_rl_v2.route.motion import RoutePose


def request_payload() -> dict:
    return {
        "aircraft": {
            "boundary_0": [[-1, -2], [1, -2], [1, 2], [-1, 2]],
            "boundary_1": [[-1, -0.5], [1, -0.5], [1, 0.5], [-1, 0.5]],
            "angle": 0.3,
            "min_radius": 2,
            "max_speed": 5,
            "min_speed": 5,
            "acceleration": 0.2,
        },
        "anchors": [[102, -40, 0.7, 1, 1], [120, -30, -0.3, "end", 1]],
        "anchors_obstacles": [],
        "deck": [[90, -60], [140, -60], [140, -10], [90, -10]],
        "obstacles": [],
        "start": "1",
        "goal": "end",
        "mode": 0,
        "shipId": 32,
    }


def test_input_geometry_is_preserved_and_endpoints_resolve_without_templates() -> None:
    payload = request_payload()
    untouched = copy.deepcopy(payload)
    request = RouteRequest.from_dict(payload)
    assert request.deck == tuple(map(tuple, payload["deck"]))
    assert request.start == RoutePose(102.0, -40.0, 0.7)
    assert request.goal == RoutePose(120.0, -30.0, -0.3)
    assert request.start_id == 1
    assert request.goal_id == "end"
    assert request.aircraft.wings == "folded"
    assert request.aircraft.outline == tuple(map(tuple, payload["aircraft"]["boundary_1"]))
    assert payload == untouched


def test_coordinate_endpoints_and_empty_anchor_catalogue_are_supported() -> None:
    payload = request_payload()
    payload.update(anchors=[], start=[101.5, -40.2, math.pi], goal=[122, -33, 0.5])
    payload.pop("shipId")
    request = RouteRequest.from_dict(payload)
    assert request.anchors == ()
    assert request.start_id is request.goal_id is None
    assert request.start == RoutePose(101.5, -40.2, math.pi)


def test_ship_identifier_has_no_geometry_effect() -> None:
    one, two = request_payload(), request_payload()
    one["shipId"], two["shipId"] = "unknown-ship", {"unused": True}
    assert RouteRequest.from_dict(one) == RouteRequest.from_dict(two)


def test_explicit_wings_selects_exact_requested_outline() -> None:
    payload = request_payload()
    payload["aircraft"]["wings"] = "unfolded"
    request = RouteRequest.from_dict(payload)
    assert request.aircraft.outline == tuple(map(tuple, payload["aircraft"]["boundary_0"]))


def test_local_obstacle_uses_anchor_position_and_its_own_absolute_angle() -> None:
    payload = request_payload()
    payload["anchors_obstacles"] = [{
        "id": "parked", "ids": ["1"], "angle": math.pi / 2,
        "boundary": [[0, 0], [2, 0], [2, 1], [0, 1]], "soft": True,
    }]
    obstacle = RouteRequest.from_dict(payload).obstacles[0]
    assert obstacle.pose == RoutePose(102.0, -40.0, math.pi / 2)
    assert obstacle.boundary == ((0, 0), (2, 0), (2, 1), (0, 1))
    assert obstacle.soft


@pytest.mark.parametrize("ids", [[], [1, "end"], ["absent"], [True], [1.0], "1"])
def test_parked_obstacle_requires_one_resolvable_id(ids) -> None:
    payload = request_payload()
    payload["anchors_obstacles"] = [{
        "id": "parked", "ids": ids, "angle": 0,
        "boundary": [[0, 0], [2, 0], [2, 1], [0, 1]],
    }]
    with pytest.raises(RouteInputError):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("flag", [2, 0, True, "1", None])
def test_nonparking_anchor_flag_is_rejected(flag) -> None:
    payload = request_payload()
    payload["anchors"][0][4] = flag
    with pytest.raises(RouteInputError, match="parking"):
        RouteRequest.from_dict(payload)


def test_duplicate_anchor_ids_detect_integer_string_alias() -> None:
    payload = request_payload()
    payload["anchors"].append([110, -35, 0, "1", 1])
    with pytest.raises(RouteInputError, match="duplicate anchor"):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("bad_id", [True, 1.0, "", [], {}])
def test_invalid_anchor_id_types_are_rejected(bad_id) -> None:
    payload = request_payload()
    payload["anchors"][0][3] = bad_id
    with pytest.raises(RouteInputError):
        RouteRequest.from_dict(payload)


def test_duplicate_obstacle_ids_detect_across_both_collections() -> None:
    payload = request_payload()
    boundary = [[0, 0], [2, 0], [2, 1], [0, 1]]
    payload["obstacles"] = [{"id": 9, "boundary": boundary}]
    payload["anchors_obstacles"] = [{"id": "9", "ids": [1], "angle": 0, "boundary": boundary}]
    with pytest.raises(RouteInputError, match="duplicate obstacle"):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("boundary", [
    [[0, 0], [1, 1]],
    [[0, 0], [1, 0], [2, 0]],
    [[0, 0], [2, 2], [0, 2], [2, 0]],
    [[0, 0, 0], [1, 0], [1, 1]],
    [[0, 0], [1, math.inf], [1, 1]],
    [[0, 0], [1, math.nan], [1, 1]],
    [[0, 0], [1, True], [1, 1]],
])
def test_invalid_polygon_shapes_and_coordinates_are_rejected(boundary) -> None:
    payload = request_payload()
    payload["deck"] = boundary
    with pytest.raises(RouteInputError):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("field,value", [
    ("min_radius", 0), ("min_radius", -1), ("min_radius", math.inf),
    ("min_radius", 10 ** 1000), ("max_speed", 0), ("max_speed", True),
    ("acceleration", 0), ("acceleration", math.nan),
    ("min_speed", -1), ("min_speed", 6), ("angle", "0"), ("wings", "unknown"),
])
def test_invalid_aircraft_parameters_are_rejected(field, value) -> None:
    payload = request_payload()
    payload["aircraft"][field] = value
    with pytest.raises(RouteInputError):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("value", [True, 0.0, 2, "0", None])
def test_mode_requires_an_integer_zero_or_one(value) -> None:
    payload = request_payload()
    payload["mode"] = value
    with pytest.raises(RouteInputError, match="mode"):
        RouteRequest.from_dict(payload)


def test_nonboolean_soft_flag_is_rejected() -> None:
    payload = request_payload()
    payload["obstacles"] = [{"id": "fixed", "soft": 1, "boundary": [[0, 0], [1, 0], [0, 1]]}]
    with pytest.raises(RouteInputError, match="soft"):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("field", ["deck", "aircraft", "anchors", "obstacles", "anchors_obstacles", "start", "goal", "mode"])
def test_missing_required_fields_fail_explicitly(field) -> None:
    payload = request_payload()
    del payload[field]
    with pytest.raises(RouteInputError, match="required"):
        RouteRequest.from_dict(payload)


@pytest.mark.parametrize("text", [
    '{"deck": [], "deck": []}',
    '{"aircraft":{"min_radius":1,"min_radius":2}}',
])
def test_duplicate_json_fields_are_rejected_including_nested_objects(tmp_path, text) -> None:
    path = tmp_path / "input.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RouteInputError, match="duplicate JSON"):
        RouteRequest.from_json(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_nonfinite_json_constants_are_rejected(tmp_path, constant) -> None:
    path = tmp_path / "input.json"
    path.write_text('{"unused":' + constant + '}', encoding="utf-8")
    with pytest.raises(RouteInputError, match="non-finite JSON"):
        RouteRequest.from_json(path)


def test_json_bom_and_unicode_identifiers_are_supported(tmp_path) -> None:
    payload = request_payload()
    payload["anchors"][1][3] = "阵位二"
    payload["goal"] = "阵位二"
    path = tmp_path / "输入.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8-sig")
    assert RouteRequest.from_json(path).goal_id == "阵位二"
