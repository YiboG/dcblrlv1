from __future__ import annotations

import math
from collections.abc import Iterable

from .domain import AircraftType, Pose


Point = tuple[float, float]
EPS = 1e-8


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # ``point_to_segment_distance`` contains a square root and used to run
        # for every edge of every Hybrid A* primitive.  A point that is within
        # EPS of a segment must also lie in that segment's EPS-expanded axis
        # aligned box, so this is an exact broad phase: it preserves the
        # boundary-is-inside contract while skipping almost all distance calls.
        if (
            min(x1, x2) - EPS <= x <= max(x1, x2) + EPS
            and min(y1, y2) - EPS <= y <= max(y1, y2) + EPS
            and point_to_segment_distance(point, (x1, y1), (x2, y2)) <= EPS
        ):
            return True
        if (y1 > y) != (y2 > y):
            x_at_y = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_at_y:
                inside = not inside
    return inside


def orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a: Point, b: Point, p: Point) -> bool:
    return (
        min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS
        and abs(orientation(a, b, p)) <= EPS
    )


def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    o1, o2 = orientation(a, b, c), orientation(a, b, d)
    o3, o4 = orientation(c, d, a), orientation(c, d, b)
    if (o1 > EPS and o2 < -EPS or o1 < -EPS and o2 > EPS) and (
        o3 > EPS and o4 < -EPS or o3 < -EPS and o4 > EPS
    ):
        return True
    return (
        (abs(o1) <= EPS and on_segment(a, b, c))
        or (abs(o2) <= EPS and on_segment(a, b, d))
        or (abs(o3) <= EPS and on_segment(c, d, a))
        or (abs(o4) <= EPS and on_segment(c, d, b))
    )


def point_to_segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = dx * dx + dy * dy
    if denom <= EPS:
        return distance(p, a)
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denom
    t = max(0.0, min(1.0, t))
    projection = (a[0] + t * dx, a[1] + t * dy)
    return distance(p, projection)


def segment_distance(a: Point, b: Point, c: Point, d: Point) -> float:
    if segments_intersect(a, b, c, d):
        return 0.0
    return min(
        point_to_segment_distance(a, c, d),
        point_to_segment_distance(b, c, d),
        point_to_segment_distance(c, a, b),
        point_to_segment_distance(d, a, b),
    )


def polygons_intersect(a: tuple[Point, ...], b: tuple[Point, ...]) -> bool:
    # Cheap, exact broad phase.  Most aircraft are far apart during parking
    # feasibility search; avoid an O(len(a) * len(b)) edge-pair scan when their
    # axis-aligned bounds are already disjoint.  Touching remains an
    # intersection because the strict inequalities deliberately preserve the
    # existing boundary-contact semantics.
    a_min_x = min(point[0] for point in a)
    a_max_x = max(point[0] for point in a)
    a_min_y = min(point[1] for point in a)
    a_max_y = max(point[1] for point in a)
    b_min_x = min(point[0] for point in b)
    b_max_x = max(point[0] for point in b)
    b_min_y = min(point[1] for point in b)
    b_max_y = max(point[1] for point in b)
    if (
        a_max_x < b_min_x - EPS
        or b_max_x < a_min_x - EPS
        or a_max_y < b_min_y - EPS
        or b_max_y < a_min_y - EPS
    ):
        return False
    for i in range(len(a)):
        for j in range(len(b)):
            if segments_intersect(a[i], a[(i + 1) % len(a)], b[j], b[(j + 1) % len(b)]):
                return True
    return point_in_polygon(a[0], b) or point_in_polygon(b[0], a)


def polygon_contains_polygon(container: tuple[Point, ...], inner: tuple[Point, ...]) -> bool:
    inner_min_x = min(point[0] for point in inner)
    inner_max_x = max(point[0] for point in inner)
    inner_min_y = min(point[1] for point in inner)
    inner_max_y = max(point[1] for point in inner)
    if (
        inner_min_x < min(point[0] for point in container) - EPS
        or inner_max_x > max(point[0] for point in container) + EPS
        or inner_min_y < min(point[1] for point in container) - EPS
        or inner_max_y > max(point[1] for point in container) + EPS
    ):
        return False
    return all(point_in_polygon(point, container) for point in inner)


def rectangle_polygon(pose: Pose, length_m: float, width_m: float, margin_m: float = 0.0) -> tuple[Point, ...]:
    half_l = length_m * 0.5 + margin_m
    half_w = width_m * 0.5 + margin_m
    theta = math.radians(pose.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    points: list[Point] = []
    for lx, ly in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)):
        points.append((pose.x + lx * cos_t - ly * sin_t, pose.y + lx * sin_t + ly * cos_t))
    return tuple(points)


def aircraft_polygon(
    pose: Pose,
    aircraft_type: AircraftType,
    margin_m: float = 0.0,
) -> tuple[Point, ...]:
    """Return the configured aircraft envelope at ``pose``.

    Legacy profiles omit an outline and retain their padded rectangle exactly.
    A source-authored outline is rotated about the source shape's bounding-box
    centre, matching ``shapely.affinity.rotate(..., origin='center')`` used by
    carrier-deck-v1.  Positive margins fall back to the conservative rectangle
    because this lightweight geometry layer deliberately has no polygon-buffer
    operation; aligned profiles set their source collision margin to zero.
    """

    outline = aircraft_type.outline_points_m
    if not outline or margin_m > EPS:
        return rectangle_polygon(
            pose,
            aircraft_type.length_m,
            aircraft_type.width_m,
            margin_m,
        )
    center_x = 0.5 * (min(point[0] for point in outline) + max(point[0] for point in outline))
    center_y = 0.5 * (min(point[1] for point in outline) + max(point[1] for point in outline))
    theta = math.radians(pose.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return tuple(
        (
            pose.x + center_x + (x - center_x) * cos_t - (y - center_y) * sin_t,
            pose.y + center_y + (x - center_x) * sin_t + (y - center_y) * cos_t,
        )
        for x, y in outline
    )


def polyline_length(path: Iterable[Pose]) -> float:
    points = list(path)
    return sum(distance((a.x, a.y), (b.x, b.y)) for a, b in zip(points, points[1:]))


def normalize_angle_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def heading_between(a: Pose, b: Pose) -> float:
    return math.degrees(math.atan2(b.y - a.y, b.x - a.x))


def path_turns_valid(path: tuple[Pose, ...], max_turn_deg: float, initial_heading_deg: float | None = None) -> bool:
    if len(path) < 2:
        return False
    headings = [heading_between(a, b) for a, b in zip(path, path[1:]) if distance((a.x, a.y), (b.x, b.y)) > EPS]
    if not headings:
        return False
    previous = initial_heading_deg if initial_heading_deg is not None else headings[0]
    for heading in headings:
        if abs(normalize_angle_deg(heading - previous)) > max_turn_deg + EPS:
            return False
        previous = heading
    return True
