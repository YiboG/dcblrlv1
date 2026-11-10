from __future__ import annotations

from types import SimpleNamespace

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
