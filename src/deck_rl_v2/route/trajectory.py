"""Acceleration-limited, fixed-period sampling of a signed geometric path.

All quantities are metres, seconds and radians.  Consecutive segments with the
same drive direction share one speed profile; only the path endpoints and gear
changes require a stop. Each profile ends on the sampling grid, while a genuine
cruise phase preserves the requested cruising speed.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from dataclasses import dataclass

from .motion import MotionPath, advance, wrap_angle


class TrajectoryLimitError(ValueError):
    """A valid request would exceed the configured output-frame budget."""


@dataclass(frozen=True)
class TrajectoryResult:
    """Sampled poses plus timing data retained for validation and diagnostics.

    A point is ``(x, y, theta, direction)`` with theta in ``[-pi, pi)`` and
    direction 0 for forward or 1 for reverse.  Speed is a non-negative magnitude.
    At a gear-change frame, direction denotes the *outgoing* drive segment and
    speed is zero.  Every pair of frames is exactly one configured period apart.
    """

    points: tuple[tuple[float, float, float, int], ...]
    duration_s: float
    frame_times_s: tuple[float, ...]
    speeds_mps: tuple[float, ...]
    distances_m: tuple[float, ...]


@dataclass(frozen=True)
class _Profile:
    length: float
    direction: int
    ramp_s: float
    cruise_s: float
    peak_mps: float
    acceleration: float
    duration_s: float
    frames: int

    def at(self, index: int, period_s: float) -> tuple[float, float]:
        """Return distance and speed on the grid-aligned profile."""

        if index <= 0:
            return 0.0, 0.0
        if index >= self.frames:
            return self.length, 0.0
        t = self.duration_s * (index / self.frames)
        if t < self.ramp_s:
            velocity = self.acceleration * t
            distance = 0.5 * velocity * t
        elif t <= self.ramp_s + self.cruise_s:
            velocity = self.peak_mps
            distance = (
                0.5 * self.peak_mps * self.ramp_s
                + self.peak_mps * (t - self.ramp_s)
            )
        else:
            remaining = self.duration_s - t
            velocity = self.acceleration * remaining
            distance = self.length - 0.5 * velocity * remaining
        return min(self.length, max(0.0, distance)), max(0.0, velocity)


def _positive_number(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be positive and finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be positive and finite") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _normal_angle(theta: float) -> float:
    return wrap_angle(theta)


def _profile(
    length: float,
    direction: int,
    max_speed: float,
    acceleration: float,
    period_s: float,
    available_frames: int,
) -> _Profile:
    # This lower bound rejects enormous outputs before arithmetic such as
    # ceil(inf), and before allocating even one trajectory frame.
    minimum_duration = length / max_speed
    if not math.isfinite(minimum_duration) or minimum_duration / period_s > available_frames:
        raise TrajectoryLimitError("trajectory exceeds max_frames")

    required_peak = math.sqrt(length) * math.sqrt(acceleration)
    if required_peak <= max_speed:
        ramp = math.sqrt(length) / math.sqrt(acceleration)
        cruise = 0.0
        peak = required_peak
    else:
        ramp = max_speed / acceleration
        peak = max_speed
        cruise = max(0.0, length - peak * ramp) / peak
    natural_duration = 2.0 * ramp + cruise
    frame_count = natural_duration / period_s
    if not math.isfinite(frame_count) or frame_count > available_frames:
        raise TrajectoryLimitError("trajectory exceeds max_frames")
    if not math.isfinite(natural_duration) or natural_duration <= 0.0 or ramp <= 0.0:
        raise ValueError("speed parameters produce a numerically invalid profile")
    frames = max(1, math.ceil(frame_count))
    if frames * period_s < natural_duration:
        frames += 1
    if frames > available_frames:
        raise TrajectoryLimitError("trajectory exceeds max_frames")
    duration = frames * period_s
    # Keep a true cruise exactly at max_speed, including min_speed=max_speed.
    # A longer ramp (lower acceleration) and a slightly shorter cruise preserve
    # length L=v*(ramp+cruise) and duration T=2*ramp+cruise simultaneously.
    # If grid alignment consumes the entire cruise, use a triangular profile;
    # it has no cruising phase and is allowed to peak below the cruise minimum.
    aligned_ramp = duration - minimum_duration
    if required_peak > max_speed and 0.0 < aligned_ramp < minimum_duration:
        ramp = aligned_ramp
        cruise = minimum_duration - ramp
        peak = max_speed
    else:
        ramp = duration * 0.5
        cruise = 0.0
        peak = length / ramp
    effective_acceleration = peak / ramp
    if not all(math.isfinite(value) for value in (duration, ramp, peak, effective_acceleration)):
        raise ValueError("speed parameters produce a numerically invalid profile")
    return _Profile(
        length, direction, ramp, cruise, peak, effective_acceleration, duration, frames
    )


def sample_trajectory(
    path: MotionPath,
    max_speed: float,
    acceleration: float,
    dt: float = 0.02,
    max_frames: int = 1_000_000,
    *,
    deadline: float | None = None,
) -> TrajectoryResult:
    """Time a signed path with symmetric acceleration and braking limits.

    ``min_speed`` is intentionally not an argument: a positive cruising minimum
    cannot constrain acceleration, braking or a short manoeuvre that cannot
    attain it.  The caller validates the external cruising-speed contract.

    The duration can be up to one sampling period longer per same-direction
    group than its minimum-time triangular/trapezoidal profile. A trapezoid's
    ramps are lengthened and cruise shortened to preserve max_speed in cruise.
    If no cruise remains, a triangle is stretched instead. Both retain speed
    and acceleration limits, include all stops, and preserve a uniform period.
    ``deadline`` is an optional absolute ``time.monotonic()`` timestamp; budget
    expiry raises TimeoutError, including during large-frame-count generation.
    """

    max_speed = _positive_number(max_speed, "max_speed")
    acceleration = _positive_number(acceleration, "acceleration")
    dt = _positive_number(dt, "dt")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer")
    if deadline is not None and (
        isinstance(deadline, bool) or not isinstance(deadline, (int, float))
        or not math.isfinite(deadline)
    ):
        raise ValueError("deadline must be a finite monotonic timestamp or None")

    def check_deadline() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("trajectory generation budget exhausted")

    check_deadline()

    if not all(math.isfinite(value) for value in (path.start.x, path.start.y, path.start.theta)):
        raise ValueError("path start must be finite")
    total_length = path.length_m
    if not math.isfinite(total_length) or total_length < 0.0:
        raise ValueError("path length must be non-negative and finite")

    groups: list[tuple[float, int]] = []
    lengths: list[float] = []
    for segment in path.segments:
        check_deadline()
        if not (math.isfinite(segment.length) and math.isfinite(segment.curvature)):
            raise ValueError("path segments must be finite")
        length = abs(segment.length)
        lengths.append(length)
        if length == 0.0:
            continue
        direction = int(segment.length < 0.0)
        if groups and groups[-1][1] == direction:
            groups[-1] = (groups[-1][0] + length, direction)
        else:
            groups.append((length, direction))
    if not math.isclose(math.fsum(lengths), total_length, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("path length does not match its segments")

    if not groups:
        point = (path.start.x, path.start.y, _normal_angle(path.start.theta), 0)
        return TrajectoryResult((point,), 0.0, (0.0,), (0.0,), (0.0,))

    profiles: list[_Profile] = []
    total_intervals = 0
    for length, direction in groups:
        check_deadline()
        profile = _profile(
            length, direction, max_speed, acceleration, dt,
            max_frames - 1 - total_intervals,
        )
        total_intervals += profile.frames
        profiles.append(profile)

    # Prepare exact segment origins once. MotionPath.pose_at walks from the
    # beginning on every query; large frame counts on long search paths would
    # otherwise do O(frames * segments) integration work. A binary arc-length
    # lookup followed by the same exact segment integration is O(log segments).
    active_segments = []
    segment_origins = []
    segment_ends = []
    endpoint = path.start
    cumulative = 0.0
    compensation = 0.0
    for segment in path.segments:
        check_deadline()
        if segment.length == 0.0:
            continue
        active_segments.append(segment)
        segment_origins.append(endpoint)
        endpoint = advance(endpoint, segment)
        adjusted = abs(segment.length) - compensation
        updated = cumulative + adjusted
        compensation = (updated - cumulative) - adjusted
        cumulative = updated
        segment_ends.append(cumulative)

    def pose_at(distance: float):
        if distance >= total_length:
            return endpoint
        index = min(len(active_segments) - 1, bisect_left(segment_ends, distance))
        previous = segment_ends[index - 1] if index else 0.0
        local = min(abs(active_segments[index].length), max(0.0, distance - previous))
        return advance(segment_origins[index], active_segments[index], local)

    points: list[tuple[float, float, float, int]] = []
    speeds: list[float] = []
    distances: list[float] = []
    offset = 0.0
    for profile in profiles:
        for index in range(profile.frames + 1):
            if index % 128 == 0:
                check_deadline()
            local_distance, speed = profile.at(index, dt)
            distance = min(total_length, offset + local_distance)
            pose = pose_at(distance)
            if not all(math.isfinite(value) for value in (pose.x, pose.y, pose.theta)):
                raise ValueError("path produces a non-finite pose")
            point = (pose.x, pose.y, _normal_angle(pose.theta), profile.direction)
            if index == 0 and points:
                # A cusp belongs to the outgoing group, while its position and
                # zero speed are shared with the completed incoming group.
                points[-1] = point
                speeds[-1] = 0.0
                distances[-1] = distance
            else:
                points.append(point)
                speeds.append(speed)
                distances.append(distance)
        offset += profile.length

    # Avoid accumulated summation error in the last curve query.  The returned
    # endpoint remains the geometric path's endpoint, never a guessed target.
    end = endpoint
    if not all(math.isfinite(value) for value in (end.x, end.y, end.theta)):
        raise ValueError("path endpoint must be finite")
    points[-1] = (end.x, end.y, _normal_angle(end.theta), profiles[-1].direction)
    distances[-1] = total_length
    duration = total_intervals * dt
    if not math.isfinite(duration):
        raise ValueError("trajectory duration must be finite")
    check_deadline()
    return TrajectoryResult(
        tuple(points), duration,
        tuple(index * dt for index in range(total_intervals + 1)),
        tuple(speeds), tuple(distances),
    )
