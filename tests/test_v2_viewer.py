from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from shapely.geometry import Point, Polygon

from deck_rl_v2.figure import write_layout_svg
from deck_rl_v2.labels import LEGEND_ISLAND
from deck_rl_v2.viewer import _frames, _insert_dynamic_layer, _type_assets


def test_type_assets_scale_pictures_to_folded_length(scenario_4) -> None:
    assets = _type_assets(SimpleNamespace(scenario=scenario_4))

    assert set(assets) == {"J15", "F35C", "E2C"}
    for type_name, asset in assets.items():
        aircraft_type = scenario_4.aircraft_types[type_name]
        assert asset["length_m"] == aircraft_type.outline_length_m
        assert asset["width_m"] / asset["length_m"] == asset["aspect"]
        assert len(asset["outline"]) >= 4
        assert len(asset["clip"]) == len(asset["outline"])
        assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in asset["clip"])
        assert asset["href"].startswith("data:image/png;base64,")


def test_frames_keep_a_moving_pose_for_every_movement(plan_4) -> None:
    report = SimpleNamespace(
        scenario=plan_4.scenario,
        plan=plan_4,
    )
    frames, makespan = _frames(report, dt_min=0.05)

    assert makespan == plan_4.makespan_min
    assert frames[0]["t"] == 0.0
    assert frames[-1]["t"] == round(plan_4.makespan_min, 4)
    moving = [
        item
        for frame in frames
        for item in frame["aircraft"].values()
        if item["state"] in {"recovering", "relocating", "launch_taxi"}
    ]
    assert moving
    assert all(item["x"] is not None and item["y"] is not None for item in moving)
    assert all(item["h"] is not None for item in moving)


def test_dynamic_layer_is_inserted_inside_the_svg() -> None:
    svg = '<svg width="10" height="10"><rect/></svg>'
    text = _insert_dynamic_layer(svg)

    assert text.rindex('id="dynamic-layer"') < text.rindex("</svg>")
    assert text.index('id="dynamic-layer"') > text.index("<rect/>")


def test_layout_island_label_follows_its_footprint(scenario_4, tmp_path) -> None:
    scenario = replace(
        scenario_4,
        island_polygon=((120.0, 15.0), (155.0, 15.0), (155.0, 25.0), (120.0, 25.0)),
    )
    report = SimpleNamespace(scenario=scenario, plan=None, feasible=True)
    target = write_layout_svg(report, tmp_path / "moved_island.svg", include_images=False)
    svg = ElementTree.parse(target).getroot()
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    island = next(
        item for item in svg.findall("svg:polygon", namespace)
        if item.attrib.get("fill") == "#475569"
    )
    label = next(
        item for item in svg.findall("svg:text", namespace)
        if item.text == LEGEND_ISLAND
    )
    footprint = Polygon([
        tuple(map(float, pair.split(",")))
        for pair in island.attrib["points"].split()
    ])

    assert footprint.contains(Point(float(label.attrib["x"]), float(label.attrib["y"])))


@pytest.mark.parametrize("station_count", (0, 4))
def test_reference_stations_render_independently_of_runways(scenario_4, tmp_path, station_count) -> None:
    stations = [
        {"id": f"CAT{index + 1}", "pose": [100.0 + 20 * index, 50.0 + index, 0.0]}
        for index in range(station_count)
    ]
    scenario = replace(
        scenario_4,
        metadata={"reference_stations": stations} if stations else {},
    )
    report = SimpleNamespace(scenario=scenario, plan=None, feasible=True)
    target = write_layout_svg(report, tmp_path / "stations.svg", include_images=False)
    svg = ElementTree.parse(target).getroot()
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    markers = svg.findall('svg:g[@data-reference-station]', namespace)
    assert len(markers) == station_count
    rendered_deck = next(
        item for item in svg.findall("svg:polygon", namespace)
        if item.attrib.get("fill") == "#eef2f7"
    )
    bounds = Polygon([
        tuple(map(float, pair.split(",")))
        for pair in rendered_deck.attrib["points"].split()
    ]).bounds
    minx, _, maxx, maxy = Polygon(scenario.deck_polygon).bounds
    scale = (bounds[2] - bounds[0]) / (maxx - minx)
    for station, marker in zip(stations, markers):
        assert marker.attrib["data-reference-station"] == station["id"]
        circle = marker.find("svg:circle", namespace)
        assert float(circle.attrib["cx"]) == pytest.approx(
            bounds[0] + (station["pose"][0] - minx) * scale, abs=0.1,
        )
        assert float(circle.attrib["cy"]) == pytest.approx(
            bounds[1] + (maxy - station["pose"][1]) * scale, abs=0.1,
        )
        assert marker.find("svg:text", namespace).text == station["id"].removeprefix("CAT")
        direction = marker.find("svg:line", namespace)
        assert float(direction.attrib["x2"]) > float(direction.attrib["x1"])
        assert direction.attrib["y1"] == direction.attrib["y2"]
