"""接口格式输入归一化测试。"""

from __future__ import annotations

import copy

import pytest

from deck_rl_v2.interface_input import (
    InterfaceInputError,
    load_interface_input,
    normalize_interface_input,
)
from deck_rl_v2.layout_input import compile_layout_input


def _scene() -> dict:
    return {
        "baseData": {
            "aircraft": [
                {"stype": "A类飞机", "islideSpeed": 1.0, "iwgPullSpeed": 1.0,
                 "iygPullSpeed": 1.0, "geometry": {"length_m": 6.4}},
            ],
            "cursite": [
                {"ssitesID": "G01", "nLevel": 1, "bcanWarm": False,
                 "geometry": {"index": 0}},
            ],
            "fixres": [],
            "moveres": [],
            "job": [],
            "path": [],
            "shipType": "SIM_16_BERTH",
            "geometry": {"kinematics": {"wheelbase_m": 7.0}},
            "deck": {"polygon_m": [[0.0, 0.0]]},
            "geometryImport": {"source_yaml": "configs/x.yaml"},
        },
        "batches": [
            {"batchID": "batch-1", "name": "场景批次",
             "layouts": [
                 {"layoutID": "layout-1", "type": 1,
                  "aircrafts": [
                      {"sid": "P01", "launchRequired": True, "arrivalTimeMin": 3.0,
                       "recoveryOrder": 1, "eligibleFlightSites": ["G18"],
                       "tasks": [
                           {"taskID": "t1", "jobID": "A01", "mutexTaskIDs": []},
                       ]},
                  ]},
             ]},
        ],
    }


def _interface() -> dict:
    return {
        "schemeID": "s1",
        "baseData": {
            "aircraft": [{"stype": "A类飞机", "islideSpeed": 1.0,
                          "iwgPullSpeed": 1.0, "iygPullSpeed": 1.0}],
            "cursite": [{"ssitesID": "G01", "nLevel": 1, "bcanWarm": None,
                         "x": 192.5, "y": 21.9, "angle": 90.0}],
            "fixres": [], "moveres": [], "job": [], "path": [],
            "shipType": "SIM_16_BERTH",
        },
        "batches": [
            {"layouts": [
                {"layoutID": "layout-1", "type": 1,
                 "aircrafts": [
                     {"sid": "P01",
                      "tasks": [{"taskID": "t1", "statue": "0"}]},
                 ]},
            ]},
        ],
    }


def test_flattened_position_is_collapsed_to_location() -> None:
    result = normalize_interface_input(_interface(), _scene())
    site = result["baseData"]["cursite"][0]
    assert site["location"] == {"x": 192.5, "y": 21.9, "angle": 90.0}
    assert "x" not in site and "y" not in site and "angle" not in site


def test_none_values_are_not_passed_through() -> None:
    result = normalize_interface_input(_interface(), _scene())
    site = result["baseData"]["cursite"][0]
    # 显式 null 先被删除，再由场景模板补成 False（编译器拒绝显式 null）
    assert site["bcanWarm"] is False
    assert site["nLevel"] == 1


def test_none_value_without_scene_counterpart_stays_absent() -> None:
    interface = _interface()
    interface["baseData"]["cursite"][0]["mark"] = None
    result = normalize_interface_input(interface, _scene())
    assert "mark" not in result["baseData"]["cursite"][0]


def test_missing_scene_keys_are_filled() -> None:
    report: dict = {}
    result = normalize_interface_input(_interface(), _scene(), report=report)
    assert result["baseData"]["geometry"]["kinematics"]["wheelbase_m"] == 7.0
    assert result["baseData"]["geometryImport"]["source_yaml"] == "configs/x.yaml"
    aircraft_type = result["baseData"]["aircraft"][0]
    assert aircraft_type["geometry"]["length_m"] == 6.4
    batch = result["batches"][0]
    assert batch["batchID"] == "batch-1"
    aircraft = batch["layouts"][0]["aircrafts"][0]
    assert aircraft["launchRequired"] is True
    assert aircraft["arrivalTimeMin"] == 3.0
    assert aircraft["tasks"][0]["jobID"] == "A01"
    assert report["baseData.geometry"] == 1


def test_existing_values_win_over_scene_template() -> None:
    interface = _interface()
    interface["baseData"]["cursite"][0]["nLevel"] = 2
    result = normalize_interface_input(interface, _scene())
    assert result["baseData"]["cursite"][0]["nLevel"] == 2


def test_missing_position_is_rejected() -> None:
    interface = _interface()
    interface["baseData"]["cursite"][0].pop("x")
    with pytest.raises(InterfaceInputError, match="缺少位置"):
        normalize_interface_input(interface, _scene())


def test_scene_without_geometry_is_rejected() -> None:
    scene = _scene()
    scene["baseData"].pop("geometry")
    with pytest.raises(InterfaceInputError, match="缺少 baseData.geometry"):
        normalize_interface_input(_interface(), scene)


def test_scene_sidecar_is_required_for_dict_input() -> None:
    with pytest.raises(InterfaceInputError, match="必须显式提供场景模板"):
        load_interface_input(_interface())


def test_unknown_input_format_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="input_format"):
        compile_layout_input(tmp_path / "x.json", input_format="legacy")


def test_scene_argument_requires_interface_format(tmp_path) -> None:
    with pytest.raises(ValueError, match="仅在 input_format='interface' 时使用"):
        compile_layout_input(tmp_path / "x.json", scene=_scene())


def test_normalized_input_is_not_mutated_by_caller() -> None:
    interface = _interface()
    snapshot = copy.deepcopy(interface)
    normalize_interface_input(interface, _scene())
    assert interface == snapshot
