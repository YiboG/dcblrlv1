"""Input-only routing with real rigid-body scene and trajectory checks."""

from __future__ import annotations

import copy
import math

import pytest

from deck_rl_v2.route.api import RouteOptions, plan_route
from deck_rl_v2.route.contracts import RouteRequest
from deck_rl_v2.route.motion import MotionPath, RoutePose, Segment
from deck_rl_v2.route.scene import RouteScene


def _request(*, large=False):
    if large:
        deck = [[-25, -40], [145, -40], [145, 40], [-25, 40]]
        folded = [[-9, -4], [9, -4], [9, 4], [-9, 4]]
        unfolded = [[-9, -7], [9, -7], [9, 7], [-9, 7]]
        goal, radius, mode = 120, 8, 0
        wall = [[50, -12], [70, -12], [70, 12], [50, 12]]
    else:
        deck = [[-50, -15], [10, -15], [10, 15], [-50, 15]]
        folded = [[-2, -1], [2, -1], [2, 1], [-2, 1]]
        unfolded = [[-2, -2], [2, -2], [2, 2], [-2, 2]]
        goal, radius, mode = -40, 3, 1
        wall = [[-25, -4], [-15, -4], [-15, 4], [-25, 4]]
    return {
        "aircraft": {
            "boundary_0": unfolded, "boundary_1": folded,
            "angle": 0, "min_radius": radius,
            "max_speed": 5 if large else 3, "min_speed": 5 if large else 0,
            "acceleration": 0.2 if large else 0.4,
        },
        "anchors": [[0, 0, 0, 1, 1], [goal, 0, 0, 2, 1]],
        "deck": deck,
        "anchors_obstacles": [],
        "obstacles": [{"id": "wall", "boundary": wall, "soft": False}],
        "start": "1", "goal": "2", "mode": mode,
        # This ID deliberately has no corresponding local YAML or route map.
        "shipId": "arbitrary-unconfigured-input-only-deck",
    }


def _verify_result(payload, result, options):
    request = RouteRequest.from_dict(payload)
    assert result.status == "FOUND", result.to_dict()
    assert result.is_path_accessible
    assert result.soft_obstacles == []
    assert result.path_nodes[0]["id"] == 1
    assert result.path_nodes[-1]["id"] == 2
    assert all(isinstance(node["id"], str) for node in result.path_nodes[1:-1])
    path = MotionPath(request.start, tuple(
        Segment(segment["length_m"], segment["curvature_per_m"])
        for segment in result.diagnostics["motion_segments"]
    ))
    checker = RouteScene.from_request(request).checker(options.clearance_m)
    assert checker.path_valid(path)
    assert result.cost == pytest.approx(path.length_m)
    assert path.end.x == pytest.approx(request.goal.x, abs=1e-6)
    assert path.end.y == pytest.approx(request.goal.y, abs=1e-6)
    assert (path.end.theta - request.goal.theta + math.pi) % math.tau - math.pi == pytest.approx(0, abs=1e-7)
    assert result.paths[0][:2] == pytest.approx([request.start.x, request.start.y])
    assert result.paths[-1][:2] == pytest.approx([request.goal.x, request.goal.y], abs=1e-6)
    for frame in result.paths:
        assert len(frame) == 4
        assert frame[3] in (0, 1)
        assert checker.pose_valid(RoutePose(*frame[:3]))
    for before, after in zip(result.paths, result.paths[1:]):
        distance = math.hypot(after[0] - before[0], after[1] - before[1])
        assert distance <= request.aircraft.max_speed * options.sample_period_s + 1e-8
    assert result.diagnostics["duration_s"] == pytest.approx((len(result.paths) - 1) * options.sample_period_s)
    return path


def test_realistic_size_aircraft_finds_route_without_transit_anchors():
    payload = _request(large=True)
    options = RouteOptions(time_limit_seconds=30)
    result = plan_route(payload, options)
    path = _verify_result(payload, result, options)
    assert result.diagnostics["expanded"] > 0
    assert path.length_m > 120
    assert all(segment.length >= 0 for segment in path.segments)
    assert all(frame[3] == 0 for frame in result.paths)


def test_long_hybrid_parent_chain_preserves_reverse_and_cusp_trajectory():
    payload = _request()
    options = RouteOptions()
    result = plan_route(payload, options)
    path = _verify_result(payload, result, options)
    assert result.diagnostics["expanded"] > 0
    assert any(segment.length < 0 for segment in path.segments)
    assert any(segment.length > 0 for segment in path.segments)
    assert {frame[3] for frame in result.paths} == {0, 1}
    # Heading remains the nose heading during reverse, not heading + pi.
    assert abs(result.paths[1][2]) < 0.01
    assert result.paths[1][0] < result.paths[0][0]


def test_rotated_translated_input_uses_its_own_coordinate_frame():
    payload = copy.deepcopy(_request())
    angle, dx, dy = 0.63, 1000.25, -2000.5

    def transform(point):
        x, y = point
        return [dx + x * math.cos(angle) - y * math.sin(angle), dy + x * math.sin(angle) + y * math.cos(angle)]

    payload["deck"] = [transform(point) for point in payload["deck"]]
    for obstacle in payload["obstacles"]:
        obstacle["boundary"] = [transform(point) for point in obstacle["boundary"]]
    for anchor in payload["anchors"]:
        anchor[:2] = transform(anchor[:2])
        anchor[2] += angle
    options = RouteOptions()
    result = plan_route(payload, options)
    _verify_result(payload, result, options)
    assert result.paths[0][:2] == pytest.approx([dx, dy])
    assert result.paths[0][2] == pytest.approx(angle)
