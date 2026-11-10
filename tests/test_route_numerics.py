"""Numerical limits must not crash the API or produce unverified output poses."""

from __future__ import annotations

import json
import math
from pathlib import Path

from deck_rl_v2.route import RouteOptions, RouteRequest, plan_route
from deck_rl_v2.route.motion import RoutePose
from deck_rl_v2.route.scene import RouteScene


def request():
    path = Path(__file__).resolve().parents[1] / "examples" / "route" / "route_input.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(deck=[[-20, -20], [20, -20], [20, 20], [-20, 20]],
        anchors=[], start=[0, 0, 0], goal=[10, 0, 0], obstacles=[])
    return payload


def test_unrepresentable_curvature_has_structured_input_error():
    payload = request()
    payload["aircraft"]["min_radius"] = 1e-320
    result = plan_route(payload)
    assert result.status == "INVALID_INPUT"
    assert "curvature" in result.reason
    assert not result.is_path_accessible and not result.paths
    json.dumps(result.to_dict(), allow_nan=False)


def test_tiny_acceleration_is_bounded_by_frame_budget_not_an_uncaught_overflow():
    payload = request()
    payload["aircraft"]["acceleration"] = 5e-324
    result = plan_route(payload, RouteOptions(max_frames=1000))
    assert result.status in {"OUTPUT_LIMIT", "NUMERICAL_LIMIT"}
    assert not result.paths
    json.dumps(result.to_dict(), allow_nan=False)


def test_large_finite_angle_output_preserves_the_verified_physical_orientation():
    payload = request()
    payload["aircraft"]["boundary_0"] = payload["aircraft"]["boundary_1"] = [[-4, -0.2], [4, -0.2], [4, 0.2], [-4, 0.2]]
    payload["start"] = payload["goal"] = [0, 0, 1e20]
    payload["obstacles"] = [{"id": "nearby", "soft": False,
        "boundary": [[1, -3.8], [1.4, -3.8], [1.4, -3.4], [1, -3.4]]}]
    result = plan_route(payload)
    assert result.status == "FOUND", result.to_dict()
    theta = result.paths[0][2]
    assert abs(math.sin(theta) - math.sin(1e20)) < 1e-14
    assert abs(math.cos(theta) - math.cos(1e20)) < 1e-14
    checker = RouteScene.from_request(RouteRequest.from_dict(payload)).checker()
    assert checker.pose_valid(RoutePose(*result.paths[0][:3]))
