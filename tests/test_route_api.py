"""End-to-end checks of the independent route contract and command line."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from deck_rl_v2.cli import main
from deck_rl_v2.route.api import RouteOptions, plan_route, plan_route_file
from deck_rl_v2.route.planner import SearchOptions


REPOSITORY = Path(__file__).resolve().parents[1]


def _rectangle(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _request():
    return {
        "aircraft": {
            "angle": 0.0,
            "boundary_0": _rectangle(-1.0, -3.0, 1.0, 3.0),
            "boundary_1": _rectangle(-1.0, -0.5, 1.0, 0.5),
            "min_radius": 2.0,
            "min_speed": 5.0,
            "max_speed": 5.0,
            "acceleration": 0.2,
        },
        "deck": _rectangle(-20.0, -20.0, 20.0, 20.0),
        "anchors": [[-10.0, 0.0, 0.0, "start", 1], [10.0, 0.0, 0.0, "goal", 1]],
        "anchors_obstacles": [],
        "obstacles": [],
        "start": "start",
        "goal": "goal",
        "mode": 0,
    }


def _options(**kwargs):
    return RouteOptions(clearance_m=0.1, time_limit_seconds=10.0, **kwargs)


def _assert_no_executable_path(result):
    assert result.is_path_accessible is False
    assert result.paths == result.path_nodes == []
    assert result.cost is None
    # This also catches accidental NaN / Infinity in failure diagnostics.
    json.dumps(result.to_dict(), allow_nan=False)


def test_straight_route_uses_only_supplied_scene_and_outputs_timed_motion():
    request = _request()
    result = plan_route(request, _options())

    assert result.status == "FOUND"
    assert result.is_path_accessible is True
    assert result.cost == pytest.approx(20.0, abs=1e-9)
    assert result.paths[0] == pytest.approx([-10.0, 0.0, 0.0, 0])
    assert result.paths[-1] == pytest.approx([10.0, 0.0, 0.0, 0])
    assert result.path_nodes[0]["id"] == "start"
    assert result.path_nodes[-1]["id"] == "goal"
    assert result.soft_obstacles == []
    assert result.diagnostics["wings"] == "folded"
    assert result.diagnostics["tow_vehicle_included"] is False
    dt = result.diagnostics["sample_period_s"]
    assert dt == 0.02
    assert result.diagnostics["duration_s"] == pytest.approx((len(result.paths) - 1) * dt)
    # min_speed=5 must not forbid a short triangular manoeuvre peaking at 2m/s.
    speeds = [(b[0] - a[0]) / dt for a, b in zip(result.paths, result.paths[1:])]
    assert speeds[0] < 0.01 and speeds[-1] < 0.01
    assert max(speeds) <= 2.0 + 1e-8
    assert all(abs(b - a) / dt <= 0.2 + 1e-8 for a, b in zip(speeds, speeds[1:]))
    assert all(len(frame) == 4 and frame[3] == 0 for frame in result.paths)
    json.dumps(result.to_dict(), allow_nan=False)


def test_ship_id_is_irrelevant_and_no_intermediate_anchors_are_required():
    request = _request()
    original = copy.deepcopy(request)
    first = plan_route(request, _options())
    request["shipId"] = "not-a-project-ship"
    second = plan_route(request, _options())

    assert len(request["anchors"]) == 2
    assert first.status == second.status == "FOUND"
    assert first.paths == second.paths
    assert first.cost == second.cost
    assert {k: v for k, v in request.items() if k != "shipId"} == original


def test_coordinate_endpoints_work_with_empty_anchor_list():
    request = _request()
    request.update(anchors=[], start=[-10.0, 0.0, 0.0], goal=[10.0, 0.0, 0.0])
    result = plan_route(request, _options())

    assert result.status == "FOUND"
    assert all(isinstance(node["id"], str) for node in result.path_nodes)
    assert len({node["id"] for node in result.path_nodes}) == len(result.path_nodes)


def test_default_folded_and_explicit_unfolded_have_different_passability():
    request = _request()
    request["deck"] = _rectangle(-20.0, -1.5, 20.0, 1.5)
    folded = plan_route(request, _options())
    request["aircraft"]["wings"] = "unfolded"
    unfolded = plan_route(request, _options())

    assert folded.status == "FOUND"
    assert unfolded.status == "PROVEN_UNREACHABLE"
    assert unfolded.diagnostics["wings"] == "unfolded"
    _assert_no_executable_path(unfolded)


def test_hard_wall_proves_unreachability_without_exhausting_search():
    request = _request()
    request["obstacles"] = [
        {"id": "island-wall", "boundary": _rectangle(-0.5, -21.0, 0.5, 21.0), "soft": False}
    ]
    result = plan_route(request, _options())

    assert result.status == "PROVEN_UNREACHABLE"
    assert "disconnected" in result.reason
    assert result.diagnostics["expanded"] == 0
    _assert_no_executable_path(result)


def test_soft_wall_produces_clearance_ids_without_unsafe_frames():
    request = _request()
    request["obstacles"] = [
        {"id": "move-me", "boundary": _rectangle(-0.5, -21.0, 0.5, 21.0), "soft": True}
    ]
    result = plan_route(request, _options())

    assert result.status == "NEEDS_CLEARANCE"
    assert result.soft_obstacles == ["move-me"]
    assert result.diagnostics["clearance_candidate_cost_m"] == pytest.approx(20.0)
    assert result.diagnostics["clearance_set_is_minimal"] is False
    _assert_no_executable_path(result)


def test_parked_aircraft_obstacle_is_located_using_input_anchor_and_angle():
    request = _request()
    request["anchors"].append([0.0, 0.0, 0.0, "occupied", 1])
    request["anchors_obstacles"] = [{
        "id": "parked-aircraft",
        "ids": ["occupied"],
        "angle": math.pi / 2.0,
        "boundary": _rectangle(-21.0, -0.5, 21.0, 0.5),
        "soft": True,
    }]
    result = plan_route(request, _options())

    assert result.status == "NEEDS_CLEARANCE"
    assert result.soft_obstacles == ["parked-aircraft"]
    _assert_no_executable_path(result)


def test_soft_analysis_can_be_disabled_without_ignoring_obstacles():
    request = _request()
    request["obstacles"] = [
        {"id": "move-me", "boundary": _rectangle(-0.5, -21.0, 0.5, 21.0), "soft": True}
    ]
    result = plan_route(request, _options(analyze_soft=False))

    assert result.status == "PROVEN_UNREACHABLE"
    assert result.soft_obstacles == []
    _assert_no_executable_path(result)


def test_reverse_mode_uses_reverse_frames_without_rotating_aircraft_heading():
    request = _request()
    request["goal"] = [-14.0, 0.0, 0.0]
    request["mode"] = 1
    result = plan_route(request, _options())

    assert result.status == "FOUND"
    assert result.cost == pytest.approx(4.0)
    assert all(frame[3] == 1 for frame in result.paths)
    assert all(frame[2] == pytest.approx(0.0) for frame in result.paths)
    assert result.paths[-1][:2] == pytest.approx([-14.0, 0.0])


def test_zero_motion_is_validated_and_outputs_one_frame():
    request = _request()
    request["goal"] = "start"
    result = plan_route(request, _options())

    assert result.status == "FOUND"
    assert result.cost == 0.0
    assert len(result.paths) == 1
    assert result.diagnostics["duration_s"] == 0.0
    request["obstacles"] = [{"id": "occupied", "boundary": _rectangle(-11.0, -1.0, -9.0, 1.0)}]
    blocked = plan_route(request, _options())
    assert blocked.status == "PROVEN_UNREACHABLE"
    _assert_no_executable_path(blocked)


def test_output_limit_does_not_emit_partial_trajectory():
    result = plan_route(_request(), _options(max_frames=10))

    assert result.status == "OUTPUT_LIMIT"
    _assert_no_executable_path(result)


def test_search_node_budget_is_unknown_not_proven_unreachable():
    request = _request()
    request["obstacles"] = [{"id": "box", "boundary": _rectangle(-1.0, -2.0, 1.0, 2.0)}]
    result = plan_route(request, _options(search=SearchOptions(max_expansions=1)))

    assert result.status == "SEARCH_LIMIT"
    _assert_no_executable_path(result)


def test_overall_expired_budget_produces_no_executable_frames():
    result = plan_route(_request(), RouteOptions(clearance_m=0.1, time_limit_seconds=1e-12))

    assert result.status == "SEARCH_LIMIT"
    _assert_no_executable_path(result)


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["aircraft"].update(min_radius=0),
    lambda raw: raw.update(start="unknown"),
    lambda raw: raw.update(mode=True),
    lambda raw: raw["anchors"].append([-8.0, 0.0, 0.0, "start", 1]),
    lambda raw: raw["aircraft"].update(acceleration=float("nan")),
])
def test_invalid_input_has_structured_error_not_path_failure(mutate):
    request = _request()
    mutate(request)
    result = plan_route(request, _options())

    assert result.status == "INVALID_INPUT"
    assert result.reason
    _assert_no_executable_path(result)


def test_json_file_api_writes_strict_json_and_creates_output_directory(tmp_path):
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "nested" / "output.json"
    request = _request()
    request["anchors"][0][3] = request["start"] = "起点"
    input_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8-sig")
    result = plan_route_file(input_path, output_path, _options())
    written = json.loads(output_path.read_text(encoding="utf-8"))

    assert result.status == written["status"] == "FOUND"
    assert written["path_nodes"][0]["id"] == "起点"
    assert written == result.to_dict()
    json.dumps(written, allow_nan=False)


@pytest.mark.parametrize("text", [
    '{"aircraft": NaN}',
    '{"aircraft": {}, "aircraft": {}}',
    '{"aircraft": Infinity}',
    '{"deck": [1,2,}',
])
def test_invalid_json_file_still_writes_structured_failure(tmp_path, text):
    source = tmp_path / "invalid.json"
    destination = tmp_path / "result.json"
    source.write_text(text, encoding="utf-8")
    result = plan_route_file(source, destination, _options())

    assert result.status == "INVALID_INPUT"
    assert json.loads(destination.read_text(encoding="utf-8"))["status"] == "INVALID_INPUT"
    _assert_no_executable_path(result)


def test_python_module_cli_process_creates_result_and_small_json_summary(tmp_path):
    source = tmp_path / "route_input.json"
    destination = tmp_path / "route_output.json"
    source.write_text(json.dumps(_request()), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPOSITORY / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run([
        sys.executable, "-m", "deck_rl_v2", "route",
        "--input", str(source), "--output", str(destination),
        "--clearance", "0.1", "--time-limit", "10",
    ], cwd=REPOSITORY, env=env, text=True, capture_output=True, timeout=30)

    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["status"] == "FOUND"
    assert "paths" not in summary
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written["status"] == "FOUND"
    assert len(written["paths"]) > 2
    assert summary["cost"] == written["cost"]


def test_cli_invalid_input_exit_code_and_result_file(tmp_path, capsys):
    source = tmp_path / "input.json"
    destination = tmp_path / "output.json"
    source.write_text("{}", encoding="utf-8")
    code = main(["route", "--input", str(source), "--output", str(destination)])

    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "INVALID_INPUT"
    assert json.loads(destination.read_text(encoding="utf-8"))["status"] == "INVALID_INPUT"


def test_cli_clearance_requirement_is_nonzero_exit_and_has_no_motion(tmp_path, capsys):
    source = tmp_path / "input.json"
    destination = tmp_path / "output.json"
    request = _request()
    request["obstacles"] = [{
        "id": "move-me", "boundary": _rectangle(-0.5, -21.0, 0.5, 21.0), "soft": True,
    }]
    source.write_text(json.dumps(request), encoding="utf-8")
    code = main([
        "route", "--input", str(source), "--output", str(destination), "--clearance", "0.1",
    ])

    assert code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "NEEDS_CLEARANCE"
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written["paths"] == [] and written["is_path_accessible"] is False


def test_cli_rejects_invalid_options_as_json_error(tmp_path, capsys):
    code = main([
        "route", "--input", str(tmp_path / "input.json"),
        "--output", str(tmp_path / "output.json"), "--clearance", "-1",
    ])

    assert code == 2
    assert json.loads(capsys.readouterr().err)["status"] == "INVALID_INPUT"
