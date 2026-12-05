"""Geometry checks for the V2 finite-slot layout.

The 22 m x 12 m cell is the conservative planning envelope from the expert
brief.  The 1 m separation requirement is enforced on the aircraft's actual
folded silhouette, not on the larger convenient cell, so a cell may graze the
deck edge while the aircraft still keeps its clearance.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from deck_rl.domain import Pose

from .scenario import AircraftTypeV2, ScenarioV2, SlotV2


@lru_cache(maxsize=128)
def _outline_center(outline: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    xs = [point[0] for point in outline]
    ys = [point[1] for point in outline]
    return 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))


@lru_cache(maxsize=128)
def _centered_outline(
    outline: tuple[tuple[float, float], ...],
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    """The outline's bounding-box centre and its vertices as offsets from that centre."""
    center_x, center_y = _outline_center(outline)
    return center_x, center_y, tuple((x - center_x, y - center_y) for x, y in outline)


def _placed_outline(x0, y0, offsets, cos_t, sin_t):
    return tuple(
        (x0 + dx * cos_t - dy * sin_t, y0 + dx * sin_t + dy * cos_t) for dx, dy in offsets
    )


@lru_cache(maxsize=2048)
def _rotated_outline(
    outline: tuple[tuple[float, float], ...],
    pose: Pose,
) -> tuple[tuple[float, float], ...]:
    center_x, center_y, offsets = _centered_outline(outline)
    theta = math.radians(pose.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return _placed_outline(pose.x + center_x, pose.y + center_y, offsets, cos_t, sin_t)


def _polygon(points) -> Polygon:
    # The same vertices as Polygon(points), without its per-coordinate setup.
    return shapely.polygons(shapely.linearrings(np.asarray(points, dtype="float64")))


def _rectangle(pose: Pose, length_m: float, width_m: float) -> tuple[tuple[float, float], ...]:
    half_l = 0.5 * length_m
    half_w = 0.5 * width_m
    theta = math.radians(pose.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return tuple(
        (
            pose.x + lx * cos_t - ly * sin_t,
            pose.y + lx * sin_t + ly * cos_t,
        )
        for lx, ly in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w))
    )


@lru_cache(maxsize=32)
def _body_builder(
    points_source: tuple[tuple[float, float], ...],
    length_m: float,
    width_m: float,
    unfolded_span_m: float,
    form: str,
):
    """One silhouette's footprint cache, so a pose is the only varying key."""
    centered = _centered_outline(points_source) if points_source else None

    @lru_cache(maxsize=2048)
    def build(pose: Pose) -> Polygon:
        if centered is not None:
            center_x, center_y, offsets = centered
            theta = math.radians(pose.heading_deg)
            points = _placed_outline(pose.x + center_x, pose.y + center_y, offsets, math.cos(theta), math.sin(theta))
        elif form == "unfolded":
            points = _rectangle(pose, length_m, unfolded_span_m or width_m)
        else:
            points = _rectangle(pose, length_m, width_m)
        # Shapely 2 geometries are immutable, so repeated callers can share this body.
        return _polygon(points)

    return build


def _aircraft_polygon_cached(
    points_source: tuple[tuple[float, float], ...],
    length_m: float,
    width_m: float,
    unfolded_span_m: float,
    pose: Pose,
    form: str,
) -> Polygon:
    return _body_builder(points_source, length_m, width_m, unfolded_span_m, form)(pose)


def aircraft_polygon(
    aircraft_type: AircraftTypeV2,
    pose: Pose,
    margin_m: float = 0.0,
    *,
    form: str = "folded",
) -> Polygon:
    if form == 'transition':
        # Any planar projection during a hinge fold is conservatively enclosed
        # by the convex envelope of both declared end-state silhouettes.
        polygon = aircraft_polygon(aircraft_type, pose, form='folded').union(
            aircraft_polygon(aircraft_type, pose, form='unfolded')).convex_hull
        return polygon.buffer(margin_m, join_style='round', cap_style='round') if margin_m > 0 else polygon
    polygon = _aircraft_polygon_cached(
        aircraft_type.outline_points(form), aircraft_type.length_m,
        aircraft_type.width_m, aircraft_type.unfolded_span_m, pose, form,
    )
    if margin_m > 0.0:
        polygon = polygon.buffer(margin_m, join_style="round", cap_style="round")
    return polygon


def form_for_state(state: str) -> str:
    """Wings are spread for landing/takeoff movement, folded while parked."""

    if state in {
        "recovering",
        "landing_approach",
        "landing_roll",
        "launch_taxi",
        "runway",
        "takeoff_roll",
        "climb_out",
        "launching",
    }:
        return "unfolded"
    return "folded"


def form_for_movement(kind: str) -> str:
    if kind == "relocate":
        return "folded"
    return "unfolded"


def collision_form_for_state(
    state: str,
    collision_wings: str = "folded",
    *,
    wings: str | None = None,
) -> str:
    if collision_wings == 'stateful':
        if wings not in {'folded', 'unfolded', 'transition'}:
            raise ValueError('stateful collision requires explicit folded/unfolded/transition wings')
        return wings
    if wings == "unfolded" and state in {"parked", "support", "static"}:
        return "unfolded"
    if collision_wings == "unfolded" and state in {
        "recovering",
        "landing_approach",
        "landing_roll",
        "launch_taxi",
        "runway",
        "takeoff_roll",
        "climb_out",
        "launching",
    }:
        return "unfolded"
    return "folded"


def display_form_for_state(state: str, collision_wings: str = "folded", *, wings: str | None = None) -> str:
    """Display the source silhouette until a wing operation completes."""
    form = collision_form_for_state(state, collision_wings, wings=wings)
    if form == "transition":
        return "folded" if state == "unfolding" else "unfolded"
    return form


def collision_form_for_movement(kind: str, collision_wings: str = "folded") -> str:
    if collision_wings == "unfolded" and kind != "relocate":
        return "unfolded"
    return "folded"


def slot_envelope(slot: SlotV2) -> Polygon:
    return Polygon(_rectangle(slot.pose, slot.envelope_length_m, slot.envelope_width_m))


@lru_cache(maxsize=512)
def _tow_polygon_cached(
    outline: tuple[tuple[float, float], ...],
    length_m: float,
    pose: Pose,
    radius_m: float,
    shape: str,
) -> Polygon:
    nose_offset = 0.5 * (
        max(point[0] for point in outline) - min(point[0] for point in outline)
        if outline else length_m
    )
    theta = math.radians(pose.heading_deg)
    cx = pose.x + nose_offset * math.cos(theta)
    cy = pose.y + nose_offset * math.sin(theta)
    if shape == "square":
        points = []
        for lx, ly in ((radius_m, radius_m), (radius_m, -radius_m), (-radius_m, -radius_m), (-radius_m, radius_m)):
            points.append(
                (
                    cx + lx * math.cos(theta) - ly * math.sin(theta),
                    cy + lx * math.sin(theta) + ly * math.cos(theta),
                )
            )
        return Polygon(points)
    return Point(cx, cy).buffer(radius_m, quad_segs=8)


def tow_polygon(
    aircraft_type: AircraftTypeV2,
    pose: Pose,
    radius_m: float,
    shape: str = "circle",
) -> Polygon:
    """Tractor collision volume centred on the aircraft nose.

    The requirement models the tractor as a circle or square of configurable
    size centred at the nose rather than as a separate vehicle.  ``radius_m``
    is the circle radius or the square half-side.
    """

    if radius_m <= 0.0:
        return Polygon()
    return _tow_polygon_cached(
        aircraft_type.outline_points_m, aircraft_type.length_m, pose, radius_m, shape,
    )


def tow_footprint(
    aircraft_type: AircraftTypeV2,
    pose: Pose,
    radius_m: float,
    shape: str = "circle",
    margin_m: float = 0.0,
    *,
    form: str = "folded",
) -> Polygon:
    footprint = aircraft_polygon(aircraft_type, pose, form=form)
    tractor = tow_polygon(aircraft_type, pose, radius_m, shape)
    if not tractor.is_empty:
        footprint = footprint.union(tractor)
    if margin_m > 0.0:
        footprint = footprint.buffer(margin_m, join_style="round", cap_style="round")
    return footprint


def deck_polygon(scenario: ScenarioV2) -> Polygon:
    return Polygon(scenario.deck_polygon)


def island_polygon(scenario: ScenarioV2) -> Polygon:
    return Polygon(scenario.island_polygon)


def footprint_clearance(
    aircraft_type: AircraftTypeV2,
    pose: Pose,
    other: Polygon,
    *,
    form: str = "folded",
) -> float:
    return aircraft_polygon(aircraft_type, pose, form=form).distance(other)


def validate_layout(scenario: ScenarioV2) -> list[str]:
    """Return human-readable layout violations; empty means the catalogue is legal."""

    errors: list[str] = []
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    half = 0.5 * scenario.clearance_m

    for slot in scenario.slots:
        if slot.envelope_length_m <= 0 or slot.envelope_width_m <= 0:
            errors.append(f"slot {slot.id}: non-positive envelope")
            continue
        for type_name in slot.supported_types:
            aircraft_type = scenario.aircraft_types[type_name]
            footprint = aircraft_polygon(aircraft_type, slot.pose, half)
            if not deck.covers(footprint):
                errors.append(f"slot {slot.id}/{type_name}: footprint leaves the deck")
            if island.intersects(footprint) or island.distance(footprint) < half:
                errors.append(f"slot {slot.id}/{type_name}: too close to the island")
            if not aircraft_type.fits_envelope(slot.envelope_length_m, slot.envelope_width_m):
                errors.append(
                    f"slot {slot.id}/{type_name}: silhouette exceeds "
                    f"{slot.envelope_length_m:g}x{slot.envelope_width_m:g} envelope"
                )

    alternative_sites = scenario.metadata.get('slot_catalogue_mode') == 'alternatives'
    # Alternative parking positions need not all be occupied at once. Their
    # conflicts become optional occupancy constraints in the allocator and
    # actual-time footprint checks during replay, rather than deleting sites.
    simultaneous_sites = () if alternative_sites else scenario.slots
    for left_index, left in enumerate(simultaneous_sites):
        for right in simultaneous_sites[left_index + 1 :]:
            for left_type in left.supported_types:
                for right_type in right.supported_types:
                    a = aircraft_polygon(scenario.aircraft_types[left_type], left.pose)
                    b = aircraft_polygon(scenario.aircraft_types[right_type], right.pose)
                    if a.distance(b) < scenario.clearance_m - 1e-6:
                        errors.append(
                            f"slots {left.id}/{right.id}: {left_type}/{right_type} "
                            f"break the {scenario.clearance_m:g} m separation"
                        )

    runway_points = {runway.id: Point(runway.entry_pose.x, runway.entry_pose.y) for runway in scenario.runways}
    for slot in scenario.slots:
        for type_name in slot.supported_types:
            footprint = aircraft_polygon(scenario.aircraft_types[type_name], slot.pose)
            for runway_id, point in runway_points.items():
                # A BaseData takeoff site is both the staging position and
                # the runway entry. Occupying that same named site is intended;
                # coverage of any other runway entry remains an error.
                if (
                    scenario.metadata.get("basedata")
                    and slot.id == runway_id
                    and "launch_staging" in slot.roles
                ):
                    continue
                if footprint.buffer(0.01).contains(point):
                    errors.append(f"slot {slot.id}/{type_name}: covers runway entry {runway_id}")

    # Rows are descriptive groups. Their annotated entrance point is not a
    # routing bottleneck; concrete start/target poses and obstacles are checked
    # by PathNetwork and the time-dependent movement validator instead.

    if not all(math.isfinite(value) for value in scenario.nominal_dimensions_m):
        errors.append("deck nominal dimensions are not finite")
    return errors


def layout_warnings(scenario: ScenarioV2) -> list[str]:
    """Non-fatal layout notes: conservative cells may overlap each other.

    The 22 m x 12 m cell reserves planning space, while the hard 1 m spacing is
    checked on the folded silhouette.  Two cells can therefore share area while
    every supported aircraft pair stays legal; the stern rows use an 11 m pitch
    because the port-quarter deck notch would otherwise clip a slot.
    """

    warnings: list[str] = []
    for left_index, left in enumerate(scenario.slots):
        left_envelope = slot_envelope(left)
        for right in scenario.slots[left_index + 1 :]:
            if left_envelope.intersects(slot_envelope(right)):
                warnings.append(f"slots {left.id}/{right.id}: planning cells overlap")
    return warnings


def ensure_valid_layout(scenario: ScenarioV2) -> None:
    errors = validate_layout(scenario)
    if errors:
        raise ValueError("invalid V2 layout:\n  " + "\n  ".join(errors))
