from __future__ import annotations

import math
import time

import pytest

from deck_rl_v2.route.motion import MotionPath, RoutePose, Segment
from deck_rl_v2.route.trajectory import TrajectoryLimitError, sample_trajectory


def _straight(length: float) -> MotionPath:
    return MotionPath(RoutePose(0.0, 0.0, 0.0), (Segment(length, 0.0),))


def _assert_limits(result, speed: float, acceleration: float, dt: float = 0.02) -> None:
    assert len(result.points) == len(result.frame_times_s)
    assert len(result.points) == len(result.speeds_mps) == len(result.distances_m)
    assert result.speeds_mps[0] == result.speeds_mps[-1] == 0.0
    assert max(result.speeds_mps) <= speed + 1e-10
    assert all(
        abs(right - left) <= acceleration * dt + 1e-9
        for left, right in zip(result.speeds_mps, result.speeds_mps[1:])
    )
    assert all(
        right - left == pytest.approx(dt, abs=1e-10)
        for left, right in zip(result.frame_times_s, result.frame_times_s[1:])
    )
    assert result.duration_s == result.frame_times_s[-1]
    assert all(
        0.0 <= right - left <= speed * dt + 1e-9
        for left, right in zip(result.distances_m, result.distances_m[1:])
    )


def test_trapezoidal_profile_has_known_distance_time_and_speed() -> None:
    result = sample_trajectory(_straight(12.0), max_speed=2.0, acceleration=1.0)

    assert result.duration_s == pytest.approx(8.0)
    assert result.points[100] == pytest.approx((2.0, 0.0, 0.0, 0))
    assert result.points[300][0] == pytest.approx(10.0)
    assert result.speeds_mps[100] == pytest.approx(2.0)
    assert result.points[-1] == pytest.approx((12.0, 0.0, 0.0, 0))
    _assert_limits(result, 2.0, 1.0)


def test_short_motion_uses_triangle_and_stretches_to_uniform_time_grid() -> None:
    result = sample_trajectory(_straight(1.0), max_speed=10.0, acceleration=2.0)

    assert result.duration_s >= 2.0 * math.sqrt(1.0 / 2.0)
    assert result.duration_s < 2.0 * math.sqrt(1.0 / 2.0) + 0.02
    assert max(result.speeds_mps) < 1.42
    assert result.points[-1][0] == pytest.approx(1.0)
    _assert_limits(result, 10.0, 2.0)


def test_grid_alignment_preserves_exact_cruising_speed_for_long_path() -> None:
    # This duration is not naturally divisible by dt. Stretching the entire
    # speed profile would silently violate a min_speed=max_speed=5 contract.
    result = sample_trajectory(_straight(200.037), max_speed=5.0, acceleration=0.2)

    assert sum(speed == 5.0 for speed in result.speeds_mps) > 100
    cruise_index = result.speeds_mps.index(5.0)
    assert (result.distances_m[cruise_index + 1] - result.distances_m[cruise_index]) / 0.02 == pytest.approx(5.0)
    assert result.points[-1][0] == pytest.approx(200.037)
    _assert_limits(result, 5.0, 0.2)


def test_grid_alignment_can_remove_a_very_short_cruise() -> None:
    result = sample_trajectory(_straight(1.00001), max_speed=1.0, acceleration=1.0, dt=0.03)

    assert max(result.speeds_mps) < 1.0
    assert result.points[-1][0] == pytest.approx(1.00001)
    _assert_limits(result, 1.0, 1.0, dt=0.03)


def test_same_direction_curve_segments_do_not_require_intermediate_stops() -> None:
    path = MotionPath(
        RoutePose(0.0, 0.0, 0.0),
        (Segment(2.0, 0.0), Segment(4.0, 0.5), Segment(2.0, 0.0)),
    )
    result = sample_trajectory(path, max_speed=2.0, acceleration=1.0)

    assert all(speed > 0.0 for speed in result.speeds_mps[1:-1])
    assert all(point[3] == 0 for point in result.points)
    assert result.points[-1][:2] == pytest.approx((path.end.x, path.end.y))
    _assert_limits(result, 2.0, 1.0)


def test_many_motion_segments_preserve_exact_path_and_continuous_speed() -> None:
    segments = tuple(Segment(0.1, 0.2 if i % 2 == 0 else -0.2) for i in range(1000))
    path = MotionPath(RoutePose(4.0, -3.0, 0.1), segments)
    result = sample_trajectory(path, 3.0, 0.5)

    for index in range(0, len(result.points), 137):
        expected = path.pose_at(result.distances_m[index])
        assert result.points[index][:3] == pytest.approx((expected.x, expected.y, expected.theta), abs=1e-10)
    assert all(speed > 0.0 for speed in result.speeds_mps[1:-1])
    assert result.points[-1][:3] == pytest.approx((path.end.x, path.end.y, path.end.theta), abs=1e-10)
    _assert_limits(result, 3.0, 0.5)


def test_reverse_keeps_aircraft_heading_and_sets_direction() -> None:
    result = sample_trajectory(_straight(-2.0), max_speed=1.0, acceleration=1.0)

    assert result.points[-1] == pytest.approx((-2.0, 0.0, 0.0, 1))
    assert all(point[3] == 1 and point[2] == 0.0 for point in result.points)
    _assert_limits(result, 1.0, 1.0)


def test_gear_change_includes_exact_cusp_at_zero_speed_on_time_grid() -> None:
    path = MotionPath(
        RoutePose(0.0, 0.0, 0.0), (Segment(2.0, 0.0), Segment(-1.0, 0.0))
    )
    result = sample_trajectory(path, max_speed=3.0, acceleration=1.0)
    cusp = result.distances_m.index(2.0)

    assert result.points[cusp] == pytest.approx((2.0, 0.0, 0.0, 1))
    assert result.speeds_mps[cusp] == 0.0
    assert result.points[cusp - 1][3] == 0
    assert result.points[cusp + 1][3] == 1
    assert result.points[-1] == pytest.approx((1.0, 0.0, 0.0, 1))
    _assert_limits(result, 3.0, 1.0)


def test_sampling_follows_analytic_arc_instead_of_chord_interpolation() -> None:
    radius = 2.0
    path = MotionPath(RoutePose(0.0, 0.0, 0.0), (Segment(math.pi, 1.0 / radius),))
    result = sample_trajectory(path, max_speed=2.0, acceleration=1.0)

    for point, arc_distance in zip(result.points, result.distances_m):
        angle = arc_distance / radius
        assert point[0] == pytest.approx(radius * math.sin(angle), abs=1e-10)
        assert point[1] == pytest.approx(radius * (1.0 - math.cos(angle)), abs=1e-10)


def test_heading_is_normalized_across_pi() -> None:
    path = MotionPath(RoutePose(1.0, 2.0, math.pi - 0.02), (Segment(0.1, 1.0),))
    result = sample_trajectory(path, max_speed=1.0, acceleration=1.0)

    assert all(-math.pi <= point[2] < math.pi for point in result.points)
    assert result.points[0][2] > 0.0
    assert result.points[-1][2] == pytest.approx(-math.pi + 0.08)


def test_zero_path_returns_one_stationary_frame() -> None:
    result = sample_trajectory(
        MotionPath(RoutePose(3.0, -4.0, math.tau), ()), 2.0, 1.0, max_frames=1
    )

    assert len(result.points) == 1
    assert result.points[0] == pytest.approx((3.0, -4.0, 0.0, 0), abs=1e-14)
    assert result.duration_s == 0.0
    assert result.frame_times_s == result.speeds_mps == result.distances_m == (0.0,)


def test_zero_segments_do_not_introduce_gear_changes() -> None:
    path = MotionPath(
        RoutePose(0.0, 0.0, 0.0),
        (Segment(1.0, 0.0), Segment(-0.0, 0.0), Segment(1.0, 0.0)),
    )
    result = sample_trajectory(path, 2.0, 1.0)

    assert all(speed > 0.0 for speed in result.speeds_mps[1:-1])
    assert all(point[3] == 0 for point in result.points)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_speed": 0.0}, {"max_speed": math.nan}, {"max_speed": True},
        {"acceleration": -1.0}, {"acceleration": math.inf},
        {"dt": 0.0}, {"dt": math.nan},
        {"max_frames": 0}, {"max_frames": 1.5}, {"max_frames": True},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs) -> None:
    parameters = {"max_speed": 2.0, "acceleration": 1.0, **kwargs}
    with pytest.raises(ValueError):
        sample_trajectory(_straight(1.0), **parameters)


def test_frame_budget_is_checked_before_sampling() -> None:
    with pytest.raises(TrajectoryLimitError, match="max_frames"):
        sample_trajectory(_straight(1e200), 2.0, 1.0, max_frames=100)


def test_frame_budget_includes_initial_frame_and_all_drive_groups() -> None:
    path = MotionPath(
        RoutePose(0.0, 0.0, 0.0), (Segment(1.0, 0.0), Segment(-1.0, 0.0))
    )
    result = sample_trajectory(path, 1.0, 1.0, dt=0.1, max_frames=41)

    assert len(result.points) == 41
    with pytest.raises(TrajectoryLimitError):
        sample_trajectory(path, 1.0, 1.0, dt=0.1, max_frames=40)


def test_expired_deadline_rejects_even_zero_motion() -> None:
    with pytest.raises(TimeoutError, match="budget"):
        sample_trajectory(_straight(0.0), 2.0, 1.0, deadline=time.monotonic() - 1.0)


def test_deadline_is_checked_inside_frame_generation(monkeypatch) -> None:
    import deck_rl_v2.route.trajectory as module

    calls = 0

    def clock():
        nonlocal calls
        calls += 1
        return float(calls)

    monkeypatch.setattr(module.time, "monotonic", clock)
    with pytest.raises(TimeoutError, match="budget"):
        sample_trajectory(_straight(100.0), 2.0, 1.0, deadline=6.0)
    assert calls == 6
