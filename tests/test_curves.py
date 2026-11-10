from __future__ import annotations

import math

import pytest

from deck_rl.curves import (
    dubins_path,
    minimum_turn_radius_m,
    reeds_shepp_path,
    validate_curvature,
)
from deck_rl.domain import Pose


def _assert_closed_and_valid(path, start, goal, radius, *, allow_reverse):
    assert path.poses[0] == start
    assert path.poses[-1].x == pytest.approx(goal.x, abs=1e-7)
    assert path.poses[-1].y == pytest.approx(goal.y, abs=1e-7)
    assert path.poses[-1].heading_deg % 360 == pytest.approx(goal.heading_deg % 360, abs=1e-7)
    assert path.length_m > 0
    assert path.sample_distances_m[0] == 0
    assert path.sample_distances_m[-1] == pytest.approx(path.length_m)
    assert len(path.sample_distances_m) == len(path.poses)
    assert all(
        right >= left
        for left, right in zip(path.sample_distances_m, path.sample_distances_m[1:])
    )
    assert validate_curvature(path, radius, allow_reverse)
    if not allow_reverse:
        assert all(segment.length >= 0 for segment in path.segments)


def test_minimum_turn_radius_uses_bicycle_model() -> None:
    assert minimum_turn_radius_m(6.0, 60.0) == pytest.approx(6.0 / math.tan(math.radians(60.0)))
    with pytest.raises(ValueError, match="wheelbase"):
        minimum_turn_radius_m(0.0, 60.0)
    with pytest.raises(ValueError, match="steer"):
        minimum_turn_radius_m(6.0, 90.0)


def test_dubins_forward_straight_has_known_length() -> None:
    start, goal = Pose(0.0, 0.0, 0.0), Pose(10.0, 0.0, 0.0)
    path = dubins_path(start, goal, 2.0)

    assert path.length_m == pytest.approx(10.0)
    assert sum(segment.length for segment in path.segments if segment.kind == "S") == pytest.approx(10.0)
    _assert_closed_and_valid(path, start, goal, 2.0, allow_reverse=False)


def test_reeds_shepp_reverse_straight_has_negative_segment() -> None:
    start, goal = Pose(0.0, 0.0, 0.0), Pose(-4.0, 0.0, 0.0)
    path = reeds_shepp_path(start, goal, 2.0)

    assert path.length_m == pytest.approx(4.0)
    assert any(segment.kind == "S" and segment.length < 0 for segment in path.segments)
    _assert_closed_and_valid(path, start, goal, 2.0, allow_reverse=True)


def test_dubins_covers_six_families_and_preserves_endpoints() -> None:
    start = Pose(0.0, 0.0, 0.0)
    goals = [
        Pose(10.0, 0.0, 0.0),
        Pose(4.0, 4.0, 90.0),
        Pose(4.0, -4.0, -90.0),
        Pose(2.0, 1.0, 180.0),
        Pose(-2.0, 3.0, 90.0),
        Pose(1.0, 0.0, 90.0),
        Pose(0.0, 0.0, 180.0),
        Pose(6.0, 2.0, -135.0),
        Pose(-2.0, -2.0, -90.0),
    ]
    words = set()
    for goal in goals:
        path = dubins_path(start, goal, 1.0, step_m=0.1)
        words.add(path.word)
        _assert_closed_and_valid(path, start, goal, 1.0, allow_reverse=False)

    assert words == {"LSL", "RSR", "LSR", "RSL", "RLR", "LRL"}


def test_reeds_shepp_preserves_endpoints_and_radius_across_cusps() -> None:
    start = Pose(0.0, 0.0, 15.0)
    goals = [
        Pose(-4.0, 0.0, 15.0),
        Pose(1.0, 0.0, 195.0),
        Pose(3.0, 2.0, 120.0),
        Pose(-2.0, -3.0, -45.0),
        Pose(0.0, 0.0, 195.0),
        Pose(8.0, -2.0, 270.0),
    ]
    for goal in goals:
        path = reeds_shepp_path(start, goal, 2.0, step_m=0.1)
        _assert_closed_and_valid(path, start, goal, 2.0, allow_reverse=True)


def test_larger_dubins_radius_cannot_shorten_path() -> None:
    start, goal = Pose(0.0, 0.0, 0.0), Pose(5.0, 3.0, 90.0)
    short = dubins_path(start, goal, 1.0)
    long = dubins_path(start, goal, 2.0)

    assert long.length_m >= short.length_m - 1e-9
