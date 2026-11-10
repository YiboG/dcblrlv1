"""Exact, signed-curvature motion in metres and radians.

These types describe geometry only: no map, aircraft model, speed, or input
schema is involved.  A negative segment length is reverse motion; curvature
is the steering curvature relative to the aircraft heading, regardless of
travel direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deck_rl.curves import _dubins_candidates, _rs_candidates
from deck_rl.domain import Pose


def wrap_angle(theta: float) -> float:
    """Return the equivalent heading in [-pi, pi)."""
    # Reduce the actual trigonometric phase, not a remainder against the
    # rounded floating-point value of 2*pi. Those disagree for large finite
    # inputs (e.g. 1e20), which would rotate output differently from collision
    # geometry. This form also preserves tiny meaningful rotations near zero.
    value = math.atan2(math.sin(theta), math.cos(theta))
    return -math.pi if value == math.pi else value


@dataclass(frozen=True)
class RoutePose:
    x: float
    y: float
    theta: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.x, self.y, self.theta)):
            raise ValueError("route pose coordinates and angle must be finite")
        object.__setattr__(self, "theta", wrap_angle(self.theta))


@dataclass(frozen=True)
class Segment:
    length: float
    curvature: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.length, self.curvature)):
            raise ValueError("segment length and curvature must be finite")


def advance(
    pose: RoutePose, segment: Segment, distance_m: float | None = None
) -> RoutePose:
    """Integrate an exact line/arc through an absolute distance on a segment.

    ``distance_m`` is nonnegative even for reverse segments.  The segment's
    signed length supplies the direction.  The midpoint/sinc form avoids the
    cancellation of subtracting two close sine/cosine values on gentle arcs.
    """
    available = abs(segment.length)
    distance = available if distance_m is None else distance_m
    if not math.isfinite(distance) or distance < -1e-10 or distance > available + 1e-10:
        raise ValueError("distance must lie within the segment")
    distance = min(available, max(0.0, distance))
    if distance == 0.0:
        return pose
    signed = math.copysign(distance, segment.length)
    turn = segment.curvature * signed
    half_turn = 0.5 * turn
    sinc = 1.0 if abs(half_turn) < 1e-12 else math.sin(half_turn) / half_turn
    heading = pose.theta + half_turn
    displacement = signed * sinc
    return RoutePose(
        pose.x + displacement * math.cos(heading),
        pose.y + displacement * math.sin(heading),
        wrap_angle(pose.theta + turn),
    )


@dataclass(frozen=True)
class MotionPath:
    start: RoutePose
    segments: tuple[Segment, ...]

    @property
    def length_m(self) -> float:
        return math.fsum(abs(segment.length) for segment in self.segments)

    @property
    def end(self) -> RoutePose:
        pose = self.start
        for segment in self.segments:
            pose = advance(pose, segment)
        return pose

    @property
    def segment_starts(self) -> tuple[RoutePose, ...]:
        pose = self.start
        starts: list[RoutePose] = []
        for segment in self.segments:
            starts.append(pose)
            pose = advance(pose, segment)
        return tuple(starts)

    def pose_at(self, distance_m: float) -> RoutePose:
        """Evaluate the path at an absolute arc length, including reverse arcs."""
        total = self.length_m
        tolerance = 1e-10 * max(1.0, total)
        if (
            not math.isfinite(distance_m)
            or distance_m < -tolerance
            or distance_m > total + tolerance
        ):
            raise ValueError("distance must lie within the path")
        remaining = min(total, max(0.0, distance_m))
        pose = self.start
        for segment in self.segments:
            length = abs(segment.length)
            if remaining <= length:
                return advance(pose, segment, remaining)
            pose = advance(pose, segment)
            remaining -= length
        return pose


def _canonical_segments(
    lengths: tuple[float, ...], kinds: tuple[str, ...], radius: float
) -> tuple[Segment, ...]:
    result: list[Segment] = []
    for normalized_length, kind in zip(lengths, kinds):
        length = normalized_length * radius
        # A tiny arc length can still cause a large rotation when radius is
        # small. Geometry-only code cannot decide that an angle is harmless
        # to an arbitrarily offset footprint, so remove exact zeros only.
        if length == 0.0:
            continue
        curvature = 0.0 if kind == "S" else (1.0 / radius if kind == "L" else -1.0 / radius)
        segment = Segment(length, curvature)
        if (
            result
            and result[-1].curvature == curvature
            and result[-1].length * length > 0.0
        ):
            result[-1] = Segment(result[-1].length + length, curvature)
        else:
            result.append(segment)
    return tuple(result)


def curve_candidates(
    start: RoutePose,
    goal: RoutePose,
    min_radius: float,
    allow_reverse: bool,
) -> tuple[MotionPath, ...]:
    """Enumerate all closed analytic connector candidates, shortest first.

    The existing public Dubins/RS helpers return only their shortest free-space
    connector.  Routing needs the other analytic words too: the shortest one
    may collide while a longer candidate is clear.  The formula enumeration
    is shared with ``deck_rl.curves``; its existing public behaviour is left
    unchanged.  Collision checks remain the caller's responsibility.
    """
    if not math.isfinite(min_radius) or min_radius <= 0.0:
        raise ValueError("min_radius must be positive and finite")
    dx, dy = goal.x - start.x, goal.y - start.y
    heading_error = wrap_angle(goal.theta - start.theta)
    if dx == 0.0 and dy == 0.0 and heading_error == 0.0:
        return (MotionPath(start, ()),)

    if allow_reverse:
        cos_t, sin_t = math.cos(start.theta), math.sin(start.theta)
        x = (cos_t * dx + sin_t * dy) / min_radius
        y = (-sin_t * dx + cos_t * dy) / min_radius
        candidates = _rs_candidates(x, y, heading_error)
    else:
        heading = math.atan2(dy, dx)
        local_start = Pose(0.0, 0.0, math.degrees((start.theta - heading) % math.tau))
        local_goal = Pose(
            math.hypot(dx, dy) / min_radius,
            0.0,
            math.degrees((goal.theta - heading) % math.tau),
        )
        candidates = _dubins_candidates(local_start, local_goal)

    paths: list[MotionPath] = []
    seen: set[tuple[tuple[float, float], ...]] = set()
    # The analytic word formula for a straight connector computes a difference
    # of O(1) terms and can round d**2 to zero at very short distances. Preserve
    # exact collinear translations explicitly instead of accepting a zero path.
    cosine, sine = math.cos(start.theta), math.sin(start.theta)
    along = cosine * dx + sine * dy
    across = cosine * dy - sine * dx
    straight_length: float | None = None
    if heading_error == 0.0 and across == 0.0 and (along > 0.0 or (allow_reverse and along < 0.0)):
        direct = MotionPath(start, (Segment(math.copysign(math.hypot(dx, dy), along), 0.0),))
        straight_length = direct.length_m
        paths.append(direct)
        seen.add(tuple((segment.length, segment.curvature) for segment in direct.segments))
    for lengths, kinds in candidates:
        if not all(math.isfinite(value) for value in lengths):
            continue
        segments = _canonical_segments(lengths, kinds, min_radius)
        if not segments:
            # The only legitimate zero connector was handled before the
            # formula enumeration. Do not let closure tolerances invent one.
            continue
        key = tuple((segment.length, segment.curvature) for segment in segments)
        if key in seen:
            continue
        path = MotionPath(start, segments)
        if straight_length is not None and path.length_m < straight_length:
            # No physical connector can be shorter than the exact straight
            # translation; such a result is formula cancellation, not a path.
            continue
        end = path.end
        # Tolerance scales with the integrated geometry, not world-coordinate
        # offset; a translated scene must not accept a less accurate connector.
        tolerance = 1e-8 * max(1.0, path.length_m, min_radius)
        if math.hypot(end.x - goal.x, end.y - goal.y) > tolerance:
            continue
        if abs(wrap_angle(end.theta - goal.theta)) > 1e-8:
            continue
        seen.add(key)
        paths.append(path)
    paths.sort(
        key=lambda path: (
            path.length_m,
            tuple((segment.curvature, segment.length) for segment in path.segments),
        )
    )
    return tuple(paths)
