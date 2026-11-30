"""Analytic Dubins and Reeds-Shepp curves with signed arc-length sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .domain import Pose


@dataclass(frozen=True)
class CurveSegment:
    kind: str
    length: float
    curvature_sign: int


@dataclass(frozen=True)
class CurvePath:
    poses: tuple[Pose, ...]
    segments: tuple[CurveSegment, ...]
    length_m: float
    word: str
    sample_distances_m: tuple[float, ...]
    min_radius_m: float = 0.0


def minimum_turn_radius_m(wheelbase_m: float, max_steer_deg: float) -> float:
    if not math.isfinite(wheelbase_m) or wheelbase_m <= 0.0:
        raise ValueError("wheelbase_m must be positive and finite")
    if not math.isfinite(max_steer_deg) or not 0.0 < max_steer_deg < 90.0:
        raise ValueError("max_steer_deg must be in (0, 90)")
    return wheelbase_m / math.tan(math.radians(max_steer_deg))


def _validate_radius_step(radius: float, step: float) -> None:
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("min_radius_m must be positive and finite")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_m must be positive and finite")


def _mod_positive(angle: float) -> float:
    return angle % (2.0 * math.pi)


def _mod_signed(angle: float) -> float:
    value = angle % math.copysign(2.0 * math.pi, angle)
    if value < -math.pi:
        value += 2.0 * math.pi
    elif value > math.pi:
        value -= 2.0 * math.pi
    return value


def _polar(x: float, y: float) -> tuple[float, float]:
    return math.hypot(x, y), math.atan2(y, x)


def _integrate(
    start: Pose,
    kinds: tuple[str, ...],
    normalized_lengths: tuple[float, ...],
    radius: float,
    step: float,
    word: str,
    adaptive_sampling: bool = False,
) -> CurvePath:
    segments = tuple(
        CurveSegment(kind, length * radius, 0 if kind == "S" else (1 if kind == "L" else -1))
        for kind, length in zip(kinds, normalized_lengths)
    )
    return _integrate_segments(start, segments, radius, step, word, adaptive_sampling)


def _integrate_segments(
    start: Pose,
    segments: tuple[CurveSegment, ...],
    radius: float,
    step: float,
    word: str,
    adaptive_sampling: bool = False,
) -> CurvePath:
    poses = [start]
    distances = [0.0]
    x, y = start.x, start.y
    theta = math.radians(start.heading_deg)
    total = 0.0
    for segment in segments:
        origin_x, origin_y, origin_theta = x, y, theta
        length = segment.length
        if abs(length) <= 1e-15:
            continue
        segment_step = step
        if adaptive_sampling and segment.kind == "S":
            segment_step *= 2.5
        elif adaptive_sampling and radius < 10.0:
            segment_step *= 0.8
        subdivisions = max(1, int(math.ceil(abs(length) / segment_step)))
        for index in range(1, subdivisions + 1):
            signed_distance = length * index / subdivisions
            if segment.kind == "S":
                x = origin_x + signed_distance * math.cos(origin_theta)
                y = origin_y + signed_distance * math.sin(origin_theta)
                theta = origin_theta
            else:
                curvature = segment.curvature_sign / radius
                theta = origin_theta + curvature * signed_distance
                x = origin_x + (math.sin(theta) - math.sin(origin_theta)) / curvature
                y = origin_y - (math.cos(theta) - math.cos(origin_theta)) / curvature
            poses.append(Pose(x, y, math.degrees(theta) % 360.0))
            distances.append(total + abs(signed_distance))
        total += abs(length)
    return CurvePath(tuple(poses), segments, total, word, tuple(distances), radius)


def _closed(path: CurvePath, goal: Pose) -> bool:
    end = path.poses[-1]
    heading_error = (math.radians(end.heading_deg - goal.heading_deg) + math.pi) % (2.0 * math.pi) - math.pi
    scale = max(1.0, path.length_m)
    return (
        math.hypot(end.x - goal.x, end.y - goal.y) <= 1e-7 * scale
        and abs(heading_error) <= 1e-7
    )


def _dubins_candidates(start: Pose, goal: Pose) -> tuple[tuple[tuple[float, ...], tuple[str, ...]], ...]:
    dx, dy = goal.x - start.x, goal.y - start.y
    distance = math.hypot(dx, dy)
    theta = math.atan2(dy, dx)
    alpha = _mod_positive(math.radians(start.heading_deg) - theta)
    beta = _mod_positive(math.radians(goal.heading_deg) - theta)
    d = distance
    sin_a, sin_b = math.sin(alpha), math.sin(beta)
    cos_a, cos_b = math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    candidates: list[tuple[tuple[float, ...], tuple[str, ...]]] = []

    p_squared = 2.0 + d * d - 2.0 * cos_ab + 2.0 * d * (sin_a - sin_b)
    if p_squared >= -1e-12:
        p = math.sqrt(max(0.0, p_squared))
        value = math.atan2(cos_b - cos_a, d + sin_a - sin_b)
        candidates.append(((_mod_positive(-alpha + value), p, _mod_positive(beta - value)), ("L", "S", "L")))

    p_squared = 2.0 + d * d - 2.0 * cos_ab + 2.0 * d * (-sin_a + sin_b)
    if p_squared >= -1e-12:
        p = math.sqrt(max(0.0, p_squared))
        value = math.atan2(cos_a - cos_b, d - sin_a + sin_b)
        candidates.append(((_mod_positive(alpha - value), p, _mod_positive(-beta + value)), ("R", "S", "R")))

    p_squared = -2.0 + d * d + 2.0 * cos_ab + 2.0 * d * (sin_a + sin_b)
    if p_squared >= -1e-12:
        p = math.sqrt(max(0.0, p_squared))
        value = math.atan2(-cos_a - cos_b, d + sin_a + sin_b) - math.atan2(-2.0, p)
        candidates.append(((_mod_positive(-alpha + value), p, _mod_positive(-beta + value)), ("L", "S", "R")))

    p_squared = d * d - 2.0 + 2.0 * cos_ab - 2.0 * d * (sin_a + sin_b)
    if p_squared >= -1e-12:
        p = math.sqrt(max(0.0, p_squared))
        value = math.atan2(cos_a + cos_b, d - sin_a - sin_b) - math.atan2(2.0, p)
        candidates.append(((_mod_positive(alpha - value), p, _mod_positive(beta - value)), ("R", "S", "L")))

    value = (6.0 - d * d + 2.0 * cos_ab + 2.0 * d * (sin_a - sin_b)) / 8.0
    if abs(value) <= 1.0 + 1e-12:
        p = _mod_positive(2.0 * math.pi - math.acos(max(-1.0, min(1.0, value))))
        t = _mod_positive(alpha - math.atan2(cos_a - cos_b, d - sin_a + sin_b) + p / 2.0)
        q = _mod_positive(alpha - beta - t + p)
        candidates.append(((t, p, q), ("R", "L", "R")))

    value = (6.0 - d * d + 2.0 * cos_ab + 2.0 * d * (-sin_a + sin_b)) / 8.0
    if abs(value) <= 1.0 + 1e-12:
        p = _mod_positive(2.0 * math.pi - math.acos(max(-1.0, min(1.0, value))))
        t = _mod_positive(-alpha - math.atan2(cos_a - cos_b, d + sin_a - sin_b) + p / 2.0)
        q = _mod_positive(beta - alpha - t + p)
        candidates.append(((t, p, q), ("L", "R", "L")))
    return tuple(candidates)


def dubins_path(
    start: Pose,
    goal: Pose,
    min_radius_m: float,
    step_m: float = 0.25,
    *,
    adaptive_sampling: bool = False,
) -> CurvePath:
    _validate_radius_step(min_radius_m, step_m)
    if start == goal:
        return CurvePath((start,), (), 0.0, "S", (0.0,), min_radius_m)
    dx, dy = goal.x - start.x, goal.y - start.y
    distance = math.hypot(dx, dy)
    theta = math.atan2(dy, dx)
    local_start = Pose(0.0, 0.0, math.degrees(_mod_positive(math.radians(start.heading_deg) - theta)))
    local_goal = Pose(distance / min_radius_m, 0.0, math.degrees(_mod_positive(math.radians(goal.heading_deg) - theta)))
    candidates = _dubins_candidates(local_start, local_goal)
    # Use the same physical-length sum as integration; stable ties keep the
    # original candidate order without sampling every longer alternative.
    for lengths, kinds in sorted(
        candidates, key=lambda candidate: sum(abs(length * min_radius_m) for length in candidate[0])
    ):
        path = _integrate(
            start, kinds, lengths, min_radius_m, step_m, "".join(kinds), adaptive_sampling
        )
        if _closed(path, goal):
            return path
    raise ValueError("no numerically valid Dubins path")


def _lsl(x: float, y: float, phi: float):
    u, t = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if 0.0 <= t <= math.pi:
        v = _mod_signed(phi - t)
        if 0.0 <= v <= math.pi:
            return (t, u, v), ("L", "S", "L")
    return None


def _lsr(x: float, y: float, phi: float):
    u1, t1 = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u1 *= u1
    if u1 >= 4.0:
        u = math.sqrt(u1 - 4.0)
        t = _mod_signed(t1 + math.atan2(2.0, u))
        v = _mod_signed(t - phi)
        if t >= 0.0 and v >= 0.0:
            return (t, u, v), ("L", "S", "R")
    return None


def _lxl_cusp(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 <= 4.0:
        a = math.acos(0.25 * u1)
        t = _mod_signed(a + theta + math.pi / 2.0)
        u = _mod_signed(math.pi - 2.0 * a)
        v = _mod_signed(phi - t - u)
        return (t, -u, v), ("L", "R", "L")
    return None


def _lxl(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 <= 4.0:
        a = math.acos(0.25 * u1)
        t = _mod_signed(a + theta + math.pi / 2.0)
        u = _mod_signed(math.pi - 2.0 * a)
        v = _mod_signed(-phi + t + u)
        return (t, -u, -v), ("L", "R", "L")
    return None


def _lrl(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 <= 4.0 and u1 > 1e-12:
        u = math.acos(1.0 - u1 * u1 * 0.125)
        a = math.asin(max(-1.0, min(1.0, 2.0 * math.sin(u) / u1)))
        t = _mod_signed(-a + theta + math.pi / 2.0)
        v = _mod_signed(t - u - phi)
        return (t, u, -v), ("L", "R", "L")
    return None


def _lrlr(x: float, y: float, phi: float):
    u1, theta = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    if u1 <= 2.0:
        a = math.acos((u1 + 2.0) * 0.25)
        t = _mod_signed(theta + a + math.pi / 2.0)
        u = _mod_signed(a)
        v = _mod_signed(phi - t + 2.0 * u)
        if t >= 0.0 and u >= 0.0 and v >= 0.0:
            return (t, u, -u, -v), ("L", "R", "L", "R")
    return None


def _lxlxr(x: float, y: float, phi: float):
    u1, theta = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u2 = (20.0 - u1 * u1) / 16.0
    if 0.0 <= u2 <= 1.0 and u1 > 1e-12:
        u = math.acos(u2)
        a = math.asin(max(-1.0, min(1.0, 2.0 * math.sin(u) / u1)))
        t = _mod_signed(theta + a + math.pi / 2.0)
        v = _mod_signed(t - phi)
        if t >= 0.0 and v >= 0.0:
            return (t, -u, -u, v), ("L", "R", "L", "R")
    return None


def _lxr_sl(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 >= 2.0:
        root = math.sqrt(u1 * u1 - 4.0)
        u = root - 2.0
        t = _mod_signed(theta + math.atan2(2.0, root) + math.pi / 2.0)
        v = _mod_signed(t - phi + math.pi / 2.0)
        if t >= 0.0 and v >= 0.0:
            return (t, -math.pi / 2.0, -u, -v), ("L", "R", "S", "L")
    return None


def _lsr_xl(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 >= 2.0:
        root = math.sqrt(u1 * u1 - 4.0)
        u = root - 2.0
        t = _mod_signed(theta - math.atan2(root, 2.0) + math.pi / 2.0)
        v = _mod_signed(t - phi - math.pi / 2.0)
        if t >= 0.0 and v >= 0.0:
            return (t, u, math.pi / 2.0, -v), ("L", "S", "R", "L")
    return None


def _lxr_sr(x: float, y: float, phi: float):
    u1, theta = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    if u1 >= 2.0:
        t = _mod_signed(theta + math.pi / 2.0)
        u = u1 - 2.0
        v = _mod_signed(phi - t - math.pi / 2.0)
        if t >= 0.0 and v >= 0.0:
            return (t, -math.pi / 2.0, -u, -v), ("L", "R", "S", "R")
    return None


def _lsl_xr(x: float, y: float, phi: float):
    u1, theta = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    if u1 >= 2.0:
        t = _mod_signed(theta)
        u = u1 - 2.0
        v = _mod_signed(phi - t - math.pi / 2.0)
        if t >= 0.0 and v >= 0.0:
            return (t, u, math.pi / 2.0, -v), ("L", "S", "L", "R")
    return None


def _lxr_slxr(x: float, y: float, phi: float):
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 >= 4.0:
        root = math.sqrt(u1 * u1 - 4.0)
        u = root - 4.0
        t = _mod_signed(theta + math.atan2(2.0, root) + math.pi / 2.0)
        v = _mod_signed(t - phi)
        if t >= 0.0 and v >= 0.0:
            return (t, -math.pi / 2.0, -u, -math.pi / 2.0, v), ("L", "R", "S", "L", "R")
    return None


_RS_FORMULAS = (_lsl, _lsr, _lxl_cusp, _lxl, _lrl, _lrlr, _lxlxr, _lxr_sl, _lxr_sr, _lsr_xl, _lsl_xr, _lxr_slxr)


def _reflect(kinds: tuple[str, ...]) -> tuple[str, ...]:
    return tuple("R" if kind == "L" else ("L" if kind == "R" else "S") for kind in kinds)


def _rs_candidates(x: float, y: float, phi: float):
    for formula in _RS_FORMULAS:
        for px, py, pphi, reverse, reflect in (
            (x, y, phi, False, False),
            (-x, y, -phi, True, False),
            (x, -y, -phi, False, True),
            (-x, -y, phi, True, True),
        ):
            result = formula(px, py, pphi)
            if result is None:
                continue
            lengths, kinds = result
            if reverse:
                lengths = tuple(-value for value in lengths)
            if reflect:
                kinds = _reflect(kinds)
            yield lengths, kinds


def reeds_shepp_path(
    start: Pose,
    goal: Pose,
    min_radius_m: float,
    step_m: float = 0.25,
    *,
    adaptive_sampling: bool = False,
) -> CurvePath:
    _validate_radius_step(min_radius_m, step_m)
    if start == goal:
        return CurvePath((start,), (), 0.0, "S", (0.0,), min_radius_m)
    dx, dy = goal.x - start.x, goal.y - start.y
    heading = math.radians(start.heading_deg)
    x = (math.cos(heading) * dx + math.sin(heading) * dy) / min_radius_m
    y = (-math.sin(heading) * dx + math.cos(heading) * dy) / min_radius_m
    phi = math.radians(goal.heading_deg - start.heading_deg)
    candidates = []
    seen: set[tuple[tuple[str, ...], int]] = set()
    for lengths, kinds in _rs_candidates(x, y, phi):
        total = sum(abs(value) for value in lengths)
        key = (kinds, round(total, 10))
        if key in seen:
            continue
        seen.add(key)
        candidates.append((lengths, kinds))
    for lengths, kinds in sorted(
        candidates, key=lambda candidate: sum(abs(length * min_radius_m) for length in candidate[0])
    ):
        word = "".join(kind + ("+" if length >= 0.0 else "-") for kind, length in zip(kinds, lengths))
        path = _integrate(start, kinds, lengths, min_radius_m, step_m, word, adaptive_sampling)
        if _closed(path, goal):
            return path
    raise ValueError("no numerically valid Reeds-Shepp path")


def truncate_curve(path: CurvePath, distance_m: float, step_m: float = 0.25, *,
                   adaptive_sampling: bool = False) -> CurvePath:
    if not math.isfinite(distance_m) or distance_m < 0.0:
        raise ValueError("distance_m must be non-negative and finite")
    _validate_radius_step(1.0, step_m)
    if distance_m >= path.length_m:
        return path
    remaining = distance_m
    retained: list[CurveSegment] = []
    for segment in path.segments:
        segment_length = abs(segment.length)
        if remaining <= 1e-15:
            break
        retained_length = min(segment_length, remaining)
        signed = math.copysign(retained_length, segment.length)
        retained.append(CurveSegment(segment.kind, signed, segment.curvature_sign))
        remaining -= retained_length
    segments = tuple(retained)
    word = "".join(
        segment.kind + ("+" if segment.length >= 0.0 else "-")
        for segment in segments
    )
    return _integrate_segments(path.poses[0], segments, path.min_radius_m, step_m, word,
                               adaptive_sampling)


def validate_curvature(path: CurvePath, min_radius_m: float, allow_reverse: bool) -> bool:
    if not math.isfinite(min_radius_m) or min_radius_m <= 0.0 or not path.poses:
        return False
    if len(path.poses) != len(path.sample_distances_m) or not path.sample_distances_m:
        return False
    total = 0.0
    for segment in path.segments:
        if segment.kind not in {"L", "R", "S"} or not math.isfinite(segment.length):
            return False
        expected_sign = 0 if segment.kind == "S" else (1 if segment.kind == "L" else -1)
        if segment.curvature_sign != expected_sign or (not allow_reverse and segment.length < -1e-12):
            return False
        total += abs(segment.length)
    if not math.isclose(total, path.length_m, rel_tol=1e-9, abs_tol=1e-9):
        return False
    if path.sample_distances_m[0] != 0.0 or not math.isclose(
        path.sample_distances_m[-1], total, rel_tol=1e-9, abs_tol=1e-9
    ):
        return False
    if any(right < left for left, right in zip(path.sample_distances_m, path.sample_distances_m[1:])):
        return False
    if not path.segments:
        return len(path.poses) == 1 and total == 0.0
    normalized = tuple(segment.length / min_radius_m for segment in path.segments)
    kinds = tuple(segment.kind for segment in path.segments)
    rebuilt = _integrate(path.poses[0], kinds, normalized, min_radius_m, max(total, 1.0), path.word)
    end, expected = path.poses[-1], rebuilt.poses[-1]
    heading_error = (math.radians(end.heading_deg - expected.heading_deg) + math.pi) % (2.0 * math.pi) - math.pi
    return math.hypot(end.x - expected.x, end.y - expected.y) <= 1e-7 * max(1.0, total) and abs(heading_error) <= 1e-7
