"""Free-point staging candidates and the conservative tractor collision volume.

The static-schedule profile uses free points for two distinct purposes:

* recovery parking for ``n > 12`` (the grid is materialised by
  :mod:`deck_rl_v2.layout_input` from ``baseData.geometry.batch.free_recovery_parking``);
* pre-launch staging (this module), because the declared ``launch_staging``
  slots are only ``G17`` and ``TO_INTERSECTION`` while 12/13 aircraft need a
  larger queue after T2.

Both additions are conservative: every free pose is checked with the unfolded
outline of every fleet type, the island, the existing slot envelopes and the
declared clearance.  The tractor volume is a 6.0 m x 2.5 m rectangle, centred
on the aircraft nose for attached towing and centred on the tractor pose for
empty travel; the dimensions are the documented assumption from formal
definition v1.1 §1.7 (BaseData has no ``moveres`` dimensions).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Sequence

from shapely.geometry import Polygon

from deck_rl.domain import Pose

from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .scenario import SlotRowV2, SlotV2

FREE_STAGING_PREFIX = "__free_staging__:"
TRACTOR_LENGTH_M = 6.0
TRACTOR_WIDTH_M = 2.5


def tractor_body_at(pose: Pose, *, length_m: float = TRACTOR_LENGTH_M,
                    width_m: float = TRACTOR_WIDTH_M) -> Polygon:
    """A rectangle centred on ``pose`` (empty-travel convention)."""
    theta = math.radians(pose.heading_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    half_l, half_w = .5 * length_m, .5 * width_m
    corners = []
    for lx, ly in ((half_l, half_w), (half_l, -half_w),
                   (-half_l, -half_w), (-half_l, half_w)):
        corners.append((pose.x + lx * cos_t - ly * sin_t,
                        pose.y + lx * sin_t + ly * cos_t))
    return Polygon(corners)


def tractor_body_for_aircraft(aircraft_type, pose: Pose,
                              *, length_m: float = TRACTOR_LENGTH_M,
                              width_m: float = TRACTOR_WIDTH_M) -> Polygon:
    """The attached tractor body: rectangle centred on the aircraft nose."""
    offset = .5 * aircraft_type.outline_length_m
    theta = math.radians(pose.heading_deg)
    nose = Pose(pose.x + offset * math.cos(theta),
                pose.y + offset * math.sin(theta), pose.heading_deg)
    return tractor_body_at(nose, length_m=length_m, width_m=width_m)


def _outline(scene, type_name: str, pose: Pose) -> Polygon:
    return aircraft_polygon(scene.aircraft_types[type_name], pose, form='unfolded')


def _candidate_ok(scene, pose: Pose, region) -> bool:
    """Every fleet type's unfolded outline must fit and clear the fixed field."""
    deck = deck_polygon(scene)
    island = island_polygon(scene)
    for name in scene.aircraft_types:
        shape = _outline(scene, name, pose)
        if not deck.covers(shape.buffer(.5 * scene.clearance_m)):
            return False
        if island.distance(shape) < scene.clearance_m - 1e-9:
            return False
        if region is not None and region.intersects(shape):
            return False
    # Existing declared slots and already-parked aircraft are obstacles too.
    for slot in scene.slots:
        for name in scene.aircraft_types:
            other = _outline(scene, name, slot.pose)
            for name2 in scene.aircraft_types:
                if _outline(scene, name2, pose).distance(other) < scene.clearance_m - 1e-9:
                    return False
    for occupant in scene.deck_aircraft:
        other = aircraft_polygon(scene.aircraft_types[occupant.type_name],
                                 scene.slot_by_id[occupant.slot_id].pose,
                                 form=occupant.wings)
        for name in scene.aircraft_types:
            if _outline(scene, name, pose).distance(other) < scene.clearance_m - 1e-9:
                return False
    return True


def free_staging_slots(scene, *, count: int = 4, region=None) -> tuple[SlotV2, ...]:
    """Generate a bounded set of free pre-launch staging poses.

    Candidates are taken from a coarse grid around the declared launch site,
    ordered by distance to it.  The caller must add them to the scenario before
    building the path networks so that ``slot:<id>`` nodes exist.
    """
    launch = next((slot for slot in scene.slots if 'launch_staging' in slot.roles
                   and slot.id in {r.id for r in scene.runways}), None)
    if launch is None:
        launch = next((slot for slot in scene.slots if slot.id == 'G18'), None)
    if launch is None:
        return ()
    occupied = {slot.id for slot in scene.slots}
    used_centres = {(round(slot.pose.x, 3), round(slot.pose.y, 3)) for slot in scene.slots}
    candidates = []
    for dx in range(-50, 51, 10):
        for dy in range(-30, 41, 10):
            x, y = launch.pose.x + dx, launch.pose.y + dy
            if math.hypot(x - launch.pose.x, y - launch.pose.y) < 14.:
                continue
            pose = Pose(x, y, launch.pose.heading_deg)
            if (round(x, 3), round(y, 3)) in used_centres:
                continue
            if not _candidate_ok(scene, pose, region):
                continue
            candidates.append((math.hypot(dx, dy), pose))
    candidates.sort(key=lambda item: (item[0], item[1].x, item[1].y))
    slots = []
    for _, pose in candidates:
        index = len(slots) + 1
        slot_id = f'{FREE_STAGING_PREFIX}{index}'
        if slot_id in occupied:
            continue
        envelope_length = max(scene.aircraft_types[name].outline_length_m
                              for name in scene.aircraft_types)
        envelope_width = max(scene.aircraft_types[name].unfolded_outline_width_m
                             for name in scene.aircraft_types)
        slots.append(SlotV2(
            slot_id, 'bow', FREE_STAGING_PREFIX, index - 1, pose,
            tuple(sorted(scene.aircraft_types)), ('launch_staging',),
            envelope_length, envelope_width,
        ))
        used_centres.add((round(pose.x, 3), round(pose.y, 3)))
        if len(slots) >= count:
            break
    return tuple(slots)


def with_free_staging(scene, *, count: int = 4, region=None):
    """Return a scenario with free staging slots appended (idempotent)."""
    if any(slot.id.startswith(FREE_STAGING_PREFIX) for slot in scene.slots):
        return scene
    slots = free_staging_slots(scene, count=count, region=region)
    if not slots:
        return scene
    entrance = next((slot.pose for slot in scene.slots if slot.id == 'G17'),
                    slots[0].pose)
    row = SlotRowV2(FREE_STAGING_PREFIX, 'bow', tuple(slot.id for slot in slots), entrance)
    return replace(scene, slots=scene.slots + slots, rows=scene.rows + (row,))


def tractor_clear_of(rect: Polygon, *, deck: Polygon, island: Polygon,
                     obstacles: Iterable[Polygon], clearance_m: float) -> bool:
    """Conservative check for one tractor rectangle."""
    if rect.is_empty:
        return True
    if not deck.covers(rect):
        return False
    if island.distance(rect) < clearance_m - 1e-9:
        return False
    return all(rect.distance(obstacle) >= clearance_m - 1e-9 for obstacle in obstacles)


def audit_tractor_bodies(plan, *, max_issues: int = 8) -> dict:
    """Independent replay check of the 6.0 m x 2.5 m tractor volume.

    Attached towing uses the rectangle centred on the aircraft nose; empty
    travel uses the rectangle centred on the recorded tractor pose.  Both are
    checked against the deck, the island and the *other* aircraft at the real
    replay time; the towed/target aircraft is excluded (it is the attachment).
    """
    from deck_rl.domain import Pose
    from .simulator import DeckSimulatorV2

    scene = plan.scenario
    deck = deck_polygon(scene)
    island = island_polygon(scene)
    simulator = DeckSimulatorV2(plan)
    issues = []
    checked = 0

    def others(exclude, time_min: float):
        excluded = {exclude} if isinstance(exclude, str) else set(exclude or ())
        bodies = []
        for aircraft in scene.fleet:
            if aircraft.id in excluded:
                continue
            frame, _ = simulator._batch_aircraft_frame(aircraft.id, time_min)
            if frame.x is None or frame.state == 'climb_out':
                # A launched aircraft in climb-out is no longer a deck obstacle;
                # counting its last deck pose created false tractor conflicts.
                continue
            bodies.append(aircraft_polygon(
                scene.aircraft_type(aircraft.id),
                Pose(frame.x, frame.y, frame.heading_deg or 0.0),
                form=frame.wings,
            ))
        return bodies

    def record(message):
        if len(issues) < max_issues:
            issues.append(message)

    # Attached towing: the tractor rectangle travels with the aircraft nose.
    for move in plan.movements.values():
        if move.tractor_id is None or not move.poses:
            continue
        kind = scene.aircraft_type(move.aircraft_id)
        duration = max(0.0, move.end_min - move.start_min)
        count = len(move.poses)
        for index, pose in enumerate(move.poses):
            time_min = move.start_min + duration * index / max(1, count - 1)
            rect = tractor_body_for_aircraft(kind, pose)
            checked += 1
            if not tractor_clear_of(rect, deck=deck, island=island,
                                    obstacles=others({move.aircraft_id}, time_min),
                                    clearance_m=scene.clearance_m):
                record(f'{move.aircraft_id}/{move.kind}: tractor body conflict at {time_min:.2f} min')
                break

    # Empty travel: the recorded track is the tractor pose (not the aircraft nose).
    for track in plan.mobile_tracks:
        if track.get('kind') != 'empty':
            continue
        poses = track.get('poses') or ()
        if len(poses) < 2:
            continue
        start, end = float(track.get('startMin', 0.0)), float(track.get('endMin', 0.0))
        target = track.get('targetAircraftID')
        attached = track.get('attachedAircraftID')
        duration = max(0.0, end - start)
        excluded = set()
        if target:
            excluded.add(str(target))
        if attached:
            excluded.add(str(attached))
        for index, (x, y, heading) in enumerate(poses):
            time_min = start + duration * index / max(1, len(poses) - 1)
            rect = tractor_body_at(Pose(float(x), float(y), float(heading)))
            checked += 1
            if not tractor_clear_of(rect, deck=deck, island=island,
                                    obstacles=others(excluded, time_min),
                                    clearance_m=0.0):
                record(f"{track.get('resourceID')}/empty: tractor body conflict at {time_min:.2f} min")
                break

    return dict(status='FAIL' if issues else 'PASS', issues=issues, checked=checked)

