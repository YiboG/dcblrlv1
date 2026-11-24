"""Static-schedule v1 deck flow.

Three allocation levels follow the formal definition: recovery parks at rho1
outside the temporary landing runway L, support runs at rho2 after T1 releases
L, and the aircraft is towed to the pre-launch position rho3 for warm-up and a
forward launch.  Support jobs may be served by more than one stand; the aircraft
is towed between stands when the service site changes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import partial
from itertools import product
import math
import os
import random
import re
import time

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .allocator import AircraftSchedule
from .batch_rl import _earliest_calendar_slot
from .batch_solver import (GAP, _allocation, _launch_order, _networks, _recovery_handoff,
                            _route_catalog, _sweep)
from .clearance import build_clearance_report
from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .ground_actions import (EngineAction, audit_ground_engine_states, audit_rear_sweeps,
                             declared_warm_sites, rear_clearance, swept_outline)
from .landing_route import poses_before
from .mission import MissionPlan, PlanBuildFailure, PlannedMovement, WingTask, diagnostic_plan
from .path_network import (PathNetwork, build_network_cached, build_takeoff_track,
                           runway_node, slot_node)
from .pipeline import ScenarioReport, audit_plan
from .scenario import AircraftTypeV2
from .static_free import (TRACTOR_LENGTH_M, TRACTOR_WIDTH_M, audit_tractor_bodies,
                          tractor_body_at, tractor_body_for_aircraft, tractor_clear_of,
                          with_free_staging)

METHOD = 'masked_ppo_curve_rrt'
PARKING_MANOEUVER_M = 4.0
EPS = 1e-7


def profile(scene):
    """The static-schedule rules, from the input field or the legacy civil profile."""
    value = scene.metadata.get('static_schedule_v1')
    if value is None:
        value = (scene.metadata.get('civil_airport') or {}).get('static_schedule_v1')
    return value


def restricted_region(scene, spec=None):
    """L: declared slot footprints, declared polygons and/or the left-of-plane strip."""
    spec = spec or profile(scene) or {}
    deck = Polygon(scene.deck_polygon)
    pieces = []
    left = spec.get('restricted_left_of_x_m')
    if left is not None:
        minx, miny, _, maxy = deck.bounds
        pieces.append(deck.intersection(box(minx - 1000., miny - 1000., left, maxy + 1000.)))
    for sid in spec.get('restricted_slot_ids') or ():
        site = scene.slot_by_id.get(sid)
        if site is None:
            continue
        for definition in scene.aircraft_types.values():
            pieces.append(aircraft_polygon(definition, site.pose, form='unfolded'))
    for points in spec.get('restricted_areas_m') or ():
        pieces.append(Polygon(points))
    pieces = [piece for piece in pieces if not piece.is_empty]
    return unary_union(pieces) if pieces else None


def release_min(scene):
    """Last arrival at the recovery point; the profile's T1 is the last park time instead."""
    return max(plane.arrival_time_min for plane in scene.fleet)


def _rear_clear(definition, poses, obstacles, zone):
    """Continuous sweep of the 20 m rear protection rectangle along a path."""
    for left, right in zip(poses, poses[1:]):
        hull = swept_outline((left, 'unfolded'), (right, 'unfolded'), zone)
        if hull is not None and any(hull.intersects(item) for item in obstacles):
            return False
    return not any(zone(poses[0], 'unfolded').intersects(item)
                   for item in obstacles)


def _same(left, right):
    return (math.hypot(left.x - right.x, left.y - right.y) < 1e-6
            and abs((left.heading_deg - right.heading_deg + 180) % 360 - 180) < 1e-6)


def _box(minx, miny, maxx, maxy):
    return box(minx, miny, maxx, maxy)


def _topological(plane, rules):
    """Mandatory support jobs in a stable topological order (wings handled apart)."""
    pending = [task for task in plane.tasks if task not in ('W_FOLD', 'W_UNFOLD')]
    ordered = []
    while pending:
        ready = [task for task in pending
                 if set(rules.predecessors(task, plane.tasks)) <= set(ordered)]
        if not ready:
            raise ValueError('保障工序图存在环，无法排序')
        ready.sort()
        ordered.append(ready[0])
        pending.remove(ready[0])
    return ordered


def _service_sites(scene, plane):
    """Sites able to host every mandatory support job of this aircraft."""
    rules = scene.task_rules
    options = []
    for site in scene.slots:
        if 'support_slot' not in site.roles or site.id not in {s.id for s in scene.compatible_slots(plane.id)}:
            continue
        covered = True
        for task in plane.tasks:
            if task in ('W_FOLD', 'W_UNFOLD'):
                continue
            groups = rules.resources_for(task, site.id)
            if any(not group for group in groups):
                covered = False
                break
        if covered:
            options.append(site)
    return options


def solve_static_deck(scene, _policy, source, started, budget, seed, emit, *,
                      parking_variant=None, forced_parking=None, clear_seed=None):
    """Tiered heuristic allocation; `_policy` is accepted for dispatch only and is unused."""
    from .paper_ppo_rrt import CurveRRT

    spec = profile(scene)
    region = restricted_region(scene, spec)
    variant = int(parking_variant if parking_variant is not None
                  else (os.environ.get('STATIC_PARKING_VARIANT', '0') or '0'))
    clear_seed = int(clear_seed if clear_seed is not None
                     else (os.environ.get('STATIC_CLEAR_SEED', '0') or '0'))
    bow_threshold = float(os.environ.get('STATIC_BOW_THRESHOLD', '99') or '99')
    clear_rng = random.Random(clear_seed)
    # 12/13 aircraft need more pre-launch queue than G17/TO_INTERSECTION.  The free
    # staging poses must be part of the scene before the path networks are built.
    if len(scene.fleet) > 12:
        scene = with_free_staging(scene, count=6, region=region)
    elif len(scene.fleet) >= 12:
        scene = with_free_staging(scene, count=4, region=region)
    deadline = time.perf_counter() + budget
    stats = Counter()
    rules = scene.task_rules
    mutex_pairs = []  # the batch definition has no cross-aircraft mutex; only same-aircraft
                      # precedence and mutual exclusion are enforced (user decision 2026-11-23)
    wing_minutes = float(scene.metadata.get('civil_airport', {}).get('wing_action_min')
                         or scene.metadata.get('batch', {}).get('fold_duration_min') or .5)

    planned = {a.id: (scene.slot_by_id[a.slot_id].pose, a.wings) for a in scene.deck_aircraft}
    stationary = dict(planned)
    occupied = set(scene.deck_slot_ids)
    moves, rows, events, wing = {}, {}, {}, []
    sites, tracks, fractions = {}, {}, {}
    planners = {}
    tugs = [str(item['id']) for item in scene.metadata.get('basedata', {}).get('moveres', ())
            if item.get('type') == 'R015']
    if not tugs:
        tugs = ['1']
    movement_clock = [0.]
    mover_speed = next((float(item.get('speed') or 1.) for item in
                        scene.metadata.get('basedata', {}).get('moveres', ())
                        if item.get('type') == 'R015'), 1.)
    tug_state = {}
    tug_attached = {}
    for item in scene.metadata.get('basedata', {}).get('moveres', ()):
        if item.get('type') != 'R015':
            continue
        home = scene.slot_by_id.get(item.get('cspos'))
        if home is not None:
            tug_state[str(item['id'])] = (home.pose, 0.)
    for tug in tugs:
        tug_state.setdefault(tug, (scene.slots[0].pose, 0.))
    mobile_tracks = []

    def nose_pose(aid, pose):
        theta = math.radians(pose.heading_deg)
        offset = scene.aircraft_type(aid).outline_length_m * .5
        return type(pose)(pose.x + offset * math.cos(theta), pose.y + offset * math.sin(theta),
                          pose.heading_deg)
    attachments = []
    tow_speed = float((scene.metadata.get('batch') or {}).get('tow_speed_mps') or .75)

    def planner_for(aid, *, taxi, form='unfolded'):
        """Reuse the catalogue's own taxi/tow networks so radii and speeds match the audit."""
        definition = scene.aircraft_type(aid)
        key = (definition.name, taxi, form)
        if key not in planners:
            network = (taxi_networks if taxi else tow_networks)[definition.name]
            planners[key] = CurveRRT(network, seed, stats, iterations=420)
        return planners[key]

    path_cache = {}

    def obstacle_key(aid):
        """Exact fingerprint of the current parked set, so a cached route is only reused in place."""
        return tuple(sorted((other, round(pose.x, 2), round(pose.y, 2), round(pose.heading_deg, 1), other_form)
                            for other, (pose, other_form) in stationary.items() if other != aid))

    def path(aid, start, end, *, taxi, form='unfolded', guide=None, exclude=frozenset()):
        if time.perf_counter() >= deadline:
            raise ValueError('静态调度搜索预算已用完')
        # The tiered heuristics re-ask for the same route from several candidate stand
        # orderings; remember the answer for the exact configuration it was computed in.
        cache_key = (aid, bool(taxi), form, start, end,
                     None if guide is None else hash(tuple(guide)), obstacle_key(aid),
                     tuple(sorted(exclude)))
        if cache_key in path_cache:
            stats['path_cache_hits'] += 1
            return path_cache[cache_key]
        shapes = [aircraft_polygon(scene.aircraft_type(other), pose, form=other_form).buffer(scene.clearance_m + .15)
                  for other, (pose, other_form) in stationary.items()
                  if other != aid and other not in exclude]
        shapes.append(island_polygon(scene).buffer(scene.clearance_m + .15))
        planner = planner_for(aid, taxi=taxi, form=form)
        extra = {} if guide is None else {'guide': guide}
        if taxi:
            bodies = [aircraft_polygon(scene.aircraft_type(other), pose, form=other_form)
                      for other, (pose, other_form) in stationary.items()
                      if other != aid and other not in exclude]
            bodies.append(island_polygon(scene))
            definition = scene.aircraft_type(aid)
            zone = lambda pose, form: rear_clearance(definition, pose, wing_form=form, from_center=True)
            extra['extra_clear'] = lambda poses: _rear_clear(definition, poses, bodies, zone)
        else:
            # Formal definition v1.1 §1.7: the tractor body participates in the
            # collision check while attached.  The 6.0 m x 2.5 m rectangle is the
            # documented conservative assumption (BaseData has no moveres sizes).
            definition = scene.aircraft_type(aid)
            bodies = tuple(aircraft_polygon(scene.aircraft_type(other), pose, form=other_form)
                           for other, (pose, other_form) in stationary.items()
                           if other != aid and other not in exclude)
            tractor_deck, tractor_island = deck_polygon(scene), island_polygon(scene)

            def tractor_clear(poses, *, definition=definition, bodies=bodies,
                              tractor_deck=tractor_deck, tractor_island=tractor_island):
                for pose in poses:
                    rect = tractor_body_for_aircraft(definition, pose)
                    if not tractor_clear_of(rect, deck=tractor_deck, island=tractor_island,
                                            obstacles=bodies, clearance_m=scene.clearance_m):
                        return False
                return True

            extra['extra_clear'] = tractor_clear
        def tighten(route):
            """Re-plan with a wider band when the route only just grazes a parked body.

            The executor audit measures exact outlines, so a path that merely touches the
            planning buffer can come out below the required间距 in the replay.
            """
            if route is None:
                return None
            swept = _sweep(scene, scene.aircraft_type(aid).name, route.poses, form=form, margin=0.)
            # `shapes` already carry clearance+0.15, so this demands a real gap of about
            # clearance+0.5 before the route is considered safe to hand to the executor.
            if all(swept.distance(shape) >= .35 for shape in shapes):
                return route
            wider = tuple(shape.buffer(.6) for shape in shapes)
            return planner.plan_between(start, end, obstacles=wider, **extra)

        route = tighten(planner.plan_between(start, end, obstacles=tuple(shapes), **extra))
        if route is not None:
            path_cache[cache_key] = route
            return route
        # Retry locally: keep only obstacles near the corridor, the executor audit
        # still checks the true continuous clearance of whatever path is returned.
        pad = 15.
        low_x, high_x = sorted((start.x, end.x))
        low_y, high_y = sorted((start.y, end.y))
        local = tuple(shape for shape in shapes
                      if shape.intersects(_box(low_x - pad, low_y - pad, high_x + pad, high_y + pad)))
        if os.environ.get('STATIC_DEBUG'):
            print(f'[path-fail] {aid} taxi={taxi} ({start.x:.1f},{start.y:.1f})->'
                  f'({end.x:.1f},{end.y:.1f}) obstacles={len(shapes)} local={len(local)}', flush=True)
        route = None if len(local) == len(shapes) else tighten(
            planner.plan_between(start, end, obstacles=local, **extra))
        path_cache[cache_key] = route
        return route

    def reserve_tow(aid, poses, desired_start, duration):
        """Serialise every tow (max_concurrent_movements=1) and reserve a real tractor."""
        start_pose = nose_pose(aid, poses[0])
        desired_start = max(desired_start, movement_clock[0])
        definition = scene.aircraft_type(aid)
        deck, island = deck_polygon(scene), island_polygon(scene)
        best = None
        for tug in tugs:
            pose, free = tug_state[tug]
            attached = tug_attached.get(tug)
            excluded = {aid}
            if attached:
                excluded.add(attached)
            unbuffered = tuple(aircraft_polygon(scene.aircraft_type(other), other_pose, form=other_form)
                               for other, (other_pose, other_form) in stationary.items()
                               if other not in excluded)
            buffered = tuple(body.buffer(scene.clearance_m + .15) for body in unbuffered)
            gap = math.hypot(start_pose.x - pose.x, start_pose.y - pose.y)
            heading = (math.degrees(math.atan2(start_pose.y - pose.y, start_pose.x - pose.x))
                       if gap > 1e-9 else start_pose.heading_deg)

            def empty_clear(route_poses):
                for pose in route_poses:
                    if not tractor_clear_of(tractor_body_at(pose), deck=deck, island=island,
                                            obstacles=unbuffered, clearance_m=0.0):
                        return False
                return True

            straight = []
            steps = max(1, int(math.ceil(gap / 2.0))) if gap > 1e-9 else 1
            for index in range(steps + 1):
                t = index / steps
                straight.append(type(start_pose)(pose.x + (start_pose.x - pose.x) * t,
                                                 pose.y + (start_pose.y - pose.y) * t, heading))
            if empty_clear(straight):
                travel = gap / (mover_speed * 60.)
                route_poses = straight
            else:
                planner = CurveRRT(tractor_network, seed, stats, iterations=420)
                route = planner.plan_between(pose, start_pose, obstacles=unbuffered)
                if route is None:
                    if os.environ.get('STATIC_DEBUG'):
                        print(f'[empty-fail] {aid} tug={tug} straight/route blocked '
                              f'from ({pose.x:.1f},{pose.y:.1f}) to ({start_pose.x:.1f},{start_pose.y:.1f}) '
                              f'attached={attached}', flush=True)
                    continue
                travel = route.duration_min
                route_poses = route.poses
            start_min = max(free, movement_clock[0])
            end_min = start_min + travel
            begin = max(desired_start, end_min)
            if best is None or begin < best[0]:
                best = (begin, tug, travel, route_poses, start_min, end_min)
        if best is None:
            if os.environ.get('STATIC_DEBUG'):
                print(f'[empty-fail] {aid} no tug can reach target nose '
                      f'({start_pose.x:.1f},{start_pose.y:.1f}); tugs='
                      f'{[(tug, round(tug_state[tug][0].x, 1), round(tug_state[tug][0].y, 1), tug_attached.get(tug)) for tug in tugs]}',
                      flush=True)
            raise ValueError(f'{aid}: 牵引车空驶无可行路线')
        begin, tug, travel, route_poses, start_min, end_min = best
        pose, free = tug_state[tug]
        if travel > 1e-9:
            mobile_tracks.append(dict(resourceID=tug, kind='empty', targetAircraftID=aid,
                                      attachedAircraftID=tug_attached.get(tug),
                                      startMin=start_min, endMin=end_min,
                                      poses=[[p.x, p.y, p.heading_deg] for p in route_poses]))
        movement_clock[0] = begin + duration + GAP
        return begin, tug

    def move(aid, kind, route, start, target, *, form='unfolded', tow=False, origin=None, runway=None):
        poses = route.poses
        length = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(poses, poses[1:]))
        tractor = None
        if tow:
            start, tractor = reserve_tow(aid, poses, start, route.duration_min)
            nose = [nose_pose(aid, pose) for pose in poses]
            end = start + route.duration_min
            mobile_tracks.append(dict(resourceID=tractor, kind='tow', aircraftID=aid,
                                      startMin=start, endMin=end,
                                      poses=[[pose.x, pose.y, pose.heading_deg] for pose in nose]))
            attachments.append(dict(resource_id=tractor, aircraft_id=aid,
                                    start_min=start, end_min=end))
            tug_state[tractor] = (nose[-1], end)
            tug_attached[tractor] = aid
        end = start + route.duration_min
        moves[f'{kind}:{aid}'] = PlannedMovement(
            aid, kind, start, end, poses, length, (origin, target), runway,
            wing_form=form, motion_model='tow_reversible' if tow else 'taxi_forward',
            engine_on=not tow, tractor_id=tractor)
        return start, end

    def fail(reason):
        emit(reason)
        try:
            assignments = {aid: site.id for aid, site in parking.items()}
        except NameError:
            assignments = {}
        allocation = _allocation(scene, assignments, {}, {}, started,
                                 status='search_incomplete', solver_name=METHOD)
        plan = diagnostic_plan(scene, allocation, reason=reason)
        return ScenarioReport(str(source), scene, allocation, plan,
                              PlanBuildFailure((), reason, 'static_deck', plan), None, None, (), 1,
                              time.perf_counter() - started, notes=(reason,))

    try:
        # --- rho1: recovery parking outside L, chosen from the finite route catalogue ---
        taxi_networks, tow_networks = _networks(scene)
        # The empty tractor is a 6.0 m x 2.5 m vehicle, not an aircraft.  Using the
        # aircraft outline for empty travel was too conservative and made 4/6 fail
        # even when the tractor itself fitted.  A synthetic rectangular type gives
        # the path-network the correct footprint for empty travel.
        tractor_type = AircraftTypeV2(
            name='__tractor__', length_m=TRACTOR_LENGTH_M, width_m=TRACTOR_WIDTH_M,
            outline_points_m=(
                (-.5 * TRACTOR_LENGTH_M, -.5 * TRACTOR_WIDTH_M),
                (.5 * TRACTOR_LENGTH_M, -.5 * TRACTOR_WIDTH_M),
                (.5 * TRACTOR_LENGTH_M, .5 * TRACTOR_WIDTH_M),
                (-.5 * TRACTOR_LENGTH_M, .5 * TRACTOR_WIDTH_M),
            ),
            min_turn_radius_m=float((scene.metadata.get('batch') or {}).get('tow_radius_m', 3.)),
            speed_mps=mover_speed,
        )
        tractor_scene = replace(scene, aircraft_types={**scene.aircraft_types,
                                                       '__tractor__': tractor_type},
                                clearance_m=0.0)
        tractor_network = build_network_cached(
            tractor_scene, '__tractor__', 120., curve_model='reeds_shepp',
            tow_radius_m=0., wings='folded')
        catalog, _catalog_shapes, _catalog_in, _catalog_out, _catalog_static = _route_catalog(
            scene, taxi_networks, tow_networks, progress=lambda _: None)
        launch_runway = next((runway for runway in scene.runways
                              if runway.id in declared_warm_sites(scene)), None)
        if launch_runway is None:
            return fail('没有同时具备放飞位与暖机能力的起飞跑道')
        entry_pose, handoff_pose = _recovery_handoff(scene)
        outbound_routes, inbound_guides = {}, {}
        for key, value in catalog.items():
            if key[2] != launch_runway.id:
                continue
            slot_key = (key[0], key[1])
            current = outbound_routes.get(slot_key)
            if current is None or value[1].duration_min < current.duration_min:
                outbound_routes[slot_key] = value[1]
            current_guide = inbound_guides.get(slot_key)
            if current_guide is None or value[0].duration_min < current_guide[0]:
                inbound_guides[slot_key] = (value[0].duration_min, value[0].poses)

        def catalogue_entries(kind, runway_id):
            """Inbound/outbound route pairs for one type and launch runway."""
            inbound, outbound = {}, {}
            for key, value in catalog.items():
                if key[0] != kind or key[2] != runway_id:
                    continue
                site_id = key[1]
                incoming, outgoing = value
                if site_id not in inbound or incoming.duration_min < inbound[site_id].duration_min:
                    inbound[site_id] = incoming
                if site_id not in outbound or outgoing.duration_min < outbound[site_id].duration_min:
                    outbound[site_id] = outgoing
            return inbound, outbound

        entry_gap = math.hypot(handoff_pose.x - entry_pose.x, handoff_pose.y - entry_pose.y)
        tow_speed_net = max(1e-9, float((scene.metadata.get('batch') or {}).get('tow_speed_mps') or .75))
        entry_extra_min = entry_gap / (tow_speed_net * 60.)

        clock = 0.
        # Formal definition v1.1 §1.3: n > 12 may use free parking points.  The
        # single reserved point is kept for the last arrival, so an earlier aircraft
        # cannot turn it into a wall across the recovery entry corridor.
        free_parking_ids = {site.id for site in scene.slots if 'free_recovery' in site.roles}
        last_parking_aid = max(scene.fleet, key=lambda item: (item.recovery_order, item.id)).id
        # F1: the recovery order and the minimum separation are given; the first aircraft keeps
        # the instance anchor, the rest appear when the deck can accept them.
        anchor = min(plane.arrival_time_min for plane in scene.fleet)
        previous_arrival = anchor - scene.recovery_interval_min
        parking = {}
        parked_pose = {}
        for plane in sorted(scene.fleet, key=lambda item: item.recovery_order):
            aid, definition = plane.id, scene.aircraft_type(plane.id)
            support_ids = {site.id for site in _service_sites(scene, plane)}
            options = []
            for site in scene.compatible_slots(aid):
                if site.id in occupied or 'launch_staging' in site.roles:
                    continue
                if site.id in free_parking_ids and aid != last_parking_aid:
                    continue
                shape = aircraft_polygon(definition, site.pose, form='unfolded')
                if region is not None and region.intersects(shape):
                    continue
                if shape.intersects(island_polygon(scene).buffer(scene.clearance_m)):
                    continue
                # Only one aircraft folds or unfolds at a time (see wing_start), so a berth has
                # to clear its neighbours in the transition outline, theirs in the parked one.
                wide = aircraft_polygon(definition, site.pose, form='transition')
                if any(wide.distance(aircraft_polygon(scene.aircraft_type(other), other_pose,
                                                      form='unfolded')) < scene.clearance_m - 1e-9
                       for other, (other_pose, form) in stationary.items()):
                    continue
                options.append(site)
            if not options:
                return fail(f'{aid} 在 L 之外没有可用的回收停放位置')
            options.sort(key=lambda site: (0 if 'recovery_slot' in site.roles else 1,
                                           math.hypot(site.pose.x - entry_pose.x, site.pose.y - entry_pose.y)))

            def spread(site):
                """Farthest-point preference: keep towing corridors open on a busy deck."""
                if not parked_pose:
                    return 0.
                nearest = min(aircraft_polygon(definition, site.pose, form='unfolded')
                              .distance(aircraft_polygon(scene.aircraft_type(other), other_pose, form=form))
                              for other, (other_pose, form) in stationary.items())
                return nearest - .05 * math.hypot(site.pose.x - entry_pose.x, site.pose.y - entry_pose.y)

            # Multi-start hook: variants only change the parking ranking; timing,
            # resources and geometry are unchanged.
            def parking_key(site):
                distance = math.hypot(site.pose.x - entry_pose.x, site.pose.y - entry_pose.y)
                spread_m = spread(site)
                aft = 0 if site.pose.x <= entry_pose.x else 1
                recovery = 0 if 'recovery_slot' in site.roles else 1
                supportable = 0 if site.id in support_ids else 1
                base = distance - .3 * max(0., spread_m) - .5 * max(0., PARKING_MANOEUVER_M - spread_m)
                if variant == 1:
                    return (1 - aft, recovery, supportable, base)
                if variant == 2:
                    return (supportable, aft, recovery, base)
                if variant == 3:
                    return (1 - supportable, aft, recovery, base)
                if variant == 4:
                    return (-spread_m, aft, recovery, supportable)
                if variant == 5:
                    return (distance, aft, recovery, supportable)
                if variant == 6:
                    return (1 - supportable, 1 - aft, recovery, base)
                if variant == 7:
                    return (recovery, 1 - supportable, aft, base)
                if variant == 8:
                    return (-base, recovery, supportable, aft)
                return (aft, recovery, supportable, base)

            options.sort(key=parking_key)
            forced = (forced_parking or {}).get(aid)
            if forced is not None:
                options = [site for site in options if site.id == forced]
                if not options:
                    return fail(f'{aid}: 指定的停放位 {forced} 不在当前候选集内')
            route = site = pose = None
            for candidate in options:
                hint = inbound_guides.get((plane.type_name, candidate.id))
                attempt = path(aid, entry_pose, candidate.pose, taxi=False,
                               guide=(hint[1] if hint else None))
                if attempt is None:
                    continue
                swept = _sweep(scene, plane.type_name, attempt.poses, margin=0., form='unfolded')
                if any(swept.intersects(aircraft_polygon(scene.aircraft_type(other), other_pose, form=form)
                                        .buffer(scene.clearance_m - 1e-9))
                       for other, (other_pose, form) in stationary.items()):
                    continue
                route, site, pose = attempt, candidate, attempt.poses[-1]
                break
            if route is None:
                return fail(f'{aid} 在 L 之外的停放位均无可行进场路线')
            start = max(clock, previous_arrival + scene.recovery_interval_min)
            # The aircraft appears at the recovery point with the engine on, shuts down
            # there, and only then is towed: F3 ends the rear protection at shutdown.
            moves[f'landing:{aid}'] = PlannedMovement(
                aid, 'landing', start, start, (entry_pose,), 0.,
                ('recovery_entry', 'recovery_entry'), None, wing_form='unfolded',
                motion_model='taxi_forward', engine_on=True)
            events[aid] = [EngineAction('shutdown', start, start + 1., site.id)]
            _landing, end = move(aid, 'recovery', route, start + 1. + GAP, slot_node(site.id),
                                 origin='recovery_entry', tow=True)
            parked_at = end + 1.
            rows[aid] = AircraftSchedule(aid, site.id, '', start, end, {}, {}, parked_at,
                                         None, None, None, None, parked_at, relocation_start_min=None,
                                         relocation_end_min=None)
            if os.environ.get('STATIC_DEBUG'):
                print(f'[park] {aid} {site.id} supportable={site.id in support_ids} '
                      f'support_ids={sorted(support_ids)}', flush=True)
            stationary[aid] = (pose, 'unfolded')
            parking[aid] = site
            parked_pose[aid] = pose
            occupied.add(site.id)
            clock, previous_arrival = parked_at + GAP, start
        recovery_gate = max(row.recovery_end_min for row in rows.values())
        # F2: T1 is the moment the last aircraft is parked at its recovery berth.
        release = recovery_gate
        emit(f'全批 {len(rows)} 架回收停放完成，末架停妥 {release:.2f} 分钟；'
             f'L 于 {release:.2f} 分钟解除')

        # --- rho2: a service stand is a capacity-one time resource, not a batch-long claim ---
        support_calendar = defaultdict(list)
        resource_calendar = defaultdict(list)
        mutex_calendar = defaultdict(list)
        tow_start, tow_end = {}, {}
        order = sorted(scene.fleet, key=lambda item: (item.launch_order or 0, item.id))
        launch_rank = {plane.id: index for index, plane in enumerate(order)}
        clock = release + 1. + GAP
        service_site, service_pose = {}, {}
        here_site = {aid: parking[aid] for aid in parking}
        here_pose = {aid: parked_pose[aid] for aid in parking}
        site_busy, ready_at = {}, {}
        jobs, assignments = {}, {}
        held = {}
        staged = {}
        instances = scene.metadata.get('layout_input', {}).get('task_instances', {})

        wing_slots = []

        def wing_start(aid, ready, pose):
            """Keep wing actions off each other when two stands' transition outlines overlap."""
            start = max(ready, release)
            changed = True
            while changed:
                changed = False
                for other_start, other_end, other_aid, other_pose in wing_slots:
                    if other_start < start + 2. * wing_minutes and start < other_end:
                        if (aircraft_polygon(scene.aircraft_type(aid), pose, form='transition').distance(
                                aircraft_polygon(scene.aircraft_type(other_aid), other_pose,
                                                 form='transition')) < scene.clearance_m - 1e-9):
                            start = other_end + 1e-3
                            changed = True
            return start

        def lay_out_jobs(aid, site, arrive, pose):
            """Schedule every mandatory job, wings included, for one aircraft at `site`."""
            plane = scene.aircraft_by_id[aid]
            busy = max(release, arrive, site_busy.get(site.id, 0.))
            starts, ends, chosen_ids = {}, {}, {}
            for task in _topological(plane, rules):
                groups = rules.resources_for(task, site.id)
                release_time = max([busy] + [ends[other] for other in rules.predecessors(task, plane.tasks)
                                             if other in ends])
                for pair in mutex_pairs:
                    if task in pair:
                        release_time = max([release_time] + [value for key, value in
                                                             ((other, ends.get(other)) for other in pair
                                                              if other != task) if value is not None])
                duration = rules.duration(task, plane)
                pick = None
                for ids in (product(*groups) if groups else [()]):
                    if len(set(ids)) != len(ids):
                        continue
                    guard = tuple(f'@mutex:{index}' for index, pair in enumerate(mutex_pairs)
                                  if task in pair) + ('@site',)
                    calendars = dict(resource_calendar)
                    for index, pair in enumerate(mutex_pairs):
                        calendars[f'@mutex:{index}'] = mutex_calendar[tuple(sorted(pair))]
                    calendars['@site'] = support_calendar[site.id]
                    start = _earliest_calendar_slot(calendars, tuple(ids) + guard, release_time, duration)
                    if pick is None or start < pick[0]:
                        pick = (start, ids)
                if pick is None:
                    raise ValueError(f'{aid}/{task} 没有可用保障资源组合')
                start, ids = pick
                starts[task], ends[task] = start, start + duration
                chosen_ids[task] = list(ids)
                support_calendar[site.id].append((start, ends[task]))
                for resource in ids:
                    resource_calendar[resource].append((start, ends[task]))
                for pair in mutex_pairs:
                    if task in pair:
                        mutex_calendar[tuple(sorted(pair))].append((start, ends[task]))
                busy = ends[task]
            # Wing operations happen at the service stand, so they count towards T2 but
            # never force the aircraft to stay there past its own job chain.
            stage = wing_start(aid, max(ends.values()) if ends else busy, pose)
            fold_end = stage + wing_minutes
            unfold_end = fold_end + wing_minutes
            wing.append(WingTask(aid, 'fold', stage, fold_end, pose, 'unfolded', 'folded',
                                 job_id='W_FOLD', task_id=_task_id(instances, aid, 'W_FOLD')))
            wing.append(WingTask(aid, 'unfold', fold_end, unfold_end, pose, 'folded', 'unfolded',
                                 job_id='W_UNFOLD', task_id=_task_id(instances, aid, 'W_UNFOLD')))
            starts['W_FOLD'], ends['W_FOLD'] = stage, fold_end
            starts['W_UNFOLD'], ends['W_UNFOLD'] = fold_end, unfold_end
            wing_slots.append((stage, unfold_end, aid, pose))
            jobs[aid], assignments[aid] = starts, chosen_ids
            site_busy[site.id] = ready_at[aid] = unfold_end
            rows[aid] = AircraftSchedule(
                aid, parking[aid].id, '', rows[aid].recovery_start_min, rows[aid].recovery_end_min,
                starts, ends, unfold_end, None, None, None, None, unfold_end,
                relocation_start_min=tow_start.get(aid), relocation_end_min=tow_end.get(aid))
            return unfold_end

        def settle(aid, site, pose, arrive):
            """Record that `aid` now occupies `site` and lay out its jobs there."""
            service_site[aid], service_pose[aid] = site, pose
            here_site[aid], here_pose[aid] = site, pose
            stationary[aid] = (pose, 'unfolded')
            held[aid] = site

        tow_index = defaultdict(int)

        def tow_to(aid, site, begin):
            """Tow `aid` from wherever it currently stands to `site`; finish minute or None."""
            plane = scene.aircraft_by_id[aid]
            guide = inbound_guides.get((plane.type_name, site.id))
            route_out = outbound_routes.get((plane.type_name, site.id))
            target = route_out.poses[0] if route_out is not None else site.pose
            here = here_pose[aid]
            legs = None
            if not _same(here, target):
                back = inbound_guides.get((plane.type_name, here_site[aid].id))
                if back is not None:
                    first = path(aid, here, handoff_pose, taxi=False,
                                 guide=tuple(reversed(back[1])))
                    if first is not None:
                        second = path(aid, handoff_pose, target, taxi=False,
                                      guide=(tuple(reversed(guide[1])) if guide is not None else None))
                        if second is None:
                            second = path(aid, handoff_pose, target, taxi=False)
                        if second is not None:
                            legs = (first, second)
            if legs is None:
                single = path(aid, here, target, taxi=False,
                              guide=(tuple(reversed(guide[1])) if guide is not None else None))
                if single is None:
                    single = path(aid, here, target, taxi=False)
                if single is None:
                    return None
                legs = (single,)
            origin = slot_node(here_site[aid].id)
            finish = begin
            for index, leg in enumerate(legs):
                tow_index[aid] += 1
                # Keys must stay unique per aircraft when a stand is reclaimed and re-towed.
                kind = 'relocate' if tow_index[aid] == 1 else f'relocate_{tow_index[aid]}'
                goal = slot_node(site.id) if index == len(legs) - 1 else 'recovery_entry'
                start_now, finish = move(aid, kind, leg, finish, goal, origin=origin,
                                         form='unfolded', tow=True)
                if index == 0:
                    tow_start.setdefault(aid, start_now)
                origin = goal
            tow_end[aid] = finish
            here_site[aid], here_pose[aid] = site, legs[-1].poses[-1]
            stationary[aid] = (here_pose[aid], 'unfolded')
            return finish

        def clash(kind_a, pose_a, kind_b, pose_b):
            """One aircraft in the wing-transition outline against a parked neighbour.

            Wing actions are serialised across conflicting stand pairs, so two transition
            outlines never coexist and only these two forms have to clear each other.
            """
            return (aircraft_polygon(scene.aircraft_types[kind_a], pose_a, form='transition')
                    .distance(aircraft_polygon(scene.aircraft_types[kind_b], pose_b, form='unfolded'))
                    < scene.clearance_m - 1e-9)

        def ideal_exit_minutes(plane, site):
            """Launch-exit time on an otherwise empty deck (tractor body included).

            This measures the stand's own geometry, not the current blocking set.
            The blocker count is handled by ``clear_the_way`` and the staging
            rotation; the ideal time is a stable ranking for service assignment.
            """
            exclude = frozenset(other for other in stationary if other != plane.id)
            route = path(plane.id, site.pose, launch_site.pose, taxi=False, exclude=exclude)
            return route.duration_min if route is not None else float('inf')

        def free_stands(plane):
            occupied = {here_site[other].id for other in here_site if other != plane.id}
            options = [site for site in _service_sites(scene, plane) if site.id not in occupied]

            def clear_of_settled(site):
                # Two stands can be closer than one aircraft length; a settled neighbour is
                # not going to move again, so it must be honoured before committing.
                return all(not clash(plane.type_name, site.pose,
                                     scene.aircraft_by_id[other].type_name, here_pose[other])
                           for other in held)
            # The aircraft that launches first must be able to leave while the deck is still
            # full, so stands are handed out easiest-exit first: the catalogue's own tow-out
            # time to the runway ranks them. Crossings of the whole deck are what the planner
            # then fails on, so the choice is limited to stands near the aircraft's berth.
            def exit_minutes(site):
                if len(scene.fleet) < 12:
                    # Small instances keep the established catalogue ranking; the
                    # ideal-exit/bow policy is only needed for the 12/13 corridor.
                    route = outbound_routes.get((plane.type_name, site.id))
                    return route.duration_min if route is not None else float('inf')
                return ideal_exit_minutes(plane, site)
            ranked = sorted((site for site in options if clear_of_settled(site)),
                            key=lambda site: (exit_minutes(site), site.id))
            if not ranked:
                return []
            here = here_pose[plane.id]
            gap = {site.id: math.hypot(site.pose.x - here.x, site.pose.y - here.y) for site in ranked}
            limit = min(gap.values()) + 25.
            return [site for site in ranked if gap[site.id] <= limit]

        # The launch site stays free for warm-up; the other staging slots hold aircraft that
        # have to leave a stand early so a waiting aircraft can be serviced (F4, early transfer).
        staging = [site for site in scene.slots if 'launch_staging' in site.roles
                   and site.id != launch_runway.id]
        # Overflow early-transfer targets: 13 aircraft need one more parking position
        # than the declared staging slots provide.  Free recovery/relocation slots can
        # hold a support-complete aircraft until T2; they are only used after staging
        # is full and never replace a slot occupied by another aircraft.
        overflow_sites = [site for site in scene.slots
                          if site.id != launch_runway.id
                          and 'launch_staging' not in site.roles
                          and 'support_slot' not in site.roles
                          and ('recovery_slot' in site.roles or 'relocation_target' in site.roles)]

        def reachable_service_sites(plane):
            """Stands the waiting aircraft could enter if their current holder left.

            The holder is excluded from the obstacle set for the probe: the real tow
            will only start after ``vacate`` has moved it away.  This turns the old
            "move whoever finished first" repair into a target-directed repair.
            """
            here = here_pose[plane.id]
            probes = []
            for site in _service_sites(scene, plane):
                occupant = next((other for other, held_site in here_site.items()
                                 if other != plane.id and held_site.id == site.id), None)
                if occupant is None:
                    continue
                route = path(plane.id, here, site.pose, taxi=False,
                             exclude=frozenset({occupant}))
                if route is None:
                    continue
                if len(scene.fleet) >= 12:
                    exit_min = ideal_exit_minutes(plane, site)
                    if exit_min == float('inf'):
                        continue
                    cost = route.duration_min + exit_min
                else:
                    cost = route.duration_min
                probes.append((cost, site.id, occupant))
            probes.sort(key=lambda item: (item[0], item[1]))
            return [(site_id, occupant) for _, site_id, occupant in probes]

        def vacate(needed=None):
            """Tow a stand-holder off its stand; True when one moved.

            ``needed`` is an ordered list of (site_id, holder_id) that would let a
            waiting aircraft enter.  Those holders are tried first; the fallback
            prefers the earliest **launch-order** holder, so the first aircraft to
            leave is staged near G18 instead of leaving a later aircraft in the
            launch corridor.
            """
            nonlocal clock
            preferred = []
            for site_id, occupant in needed or ():
                if occupant in held and occupant not in preferred:
                    preferred.append(occupant)
            ordered = preferred + [aid for aid in sorted(
                held, key=lambda other: (launch_rank.get(other, 10 ** 9), ready_at[other], other))
                if aid not in preferred]
            for slot in staging + overflow_sites:
                if slot.id in staged:
                    continue
                if any(here_site[other].id == slot.id for other in here_site):
                    continue
                for aid in ordered:
                    if aid not in held:
                        continue
                    if scene.aircraft_by_id[aid].type_name not in slot.supported_types:
                        continue
                    begin = max(clock, ready_at[aid])
                    finish = tow_to(aid, slot, begin)
                    if finish is None:
                        continue
                    staged[slot.id] = aid
                    held.pop(aid, None)
                    clock = finish + GAP
                    if os.environ.get('STATIC_DEBUG'):
                        print(f'[vacate] {aid} {here_site[aid].id} -> {slot.id} done={finish:.2f}',
                              flush=True)
                    return True
            return False

        def mass_vacate():
            """Early-transfer every held aircraft when staging can absorb them.

            With the expanded free staging set (12/13 aircraft) this is the
            difference between a stalled pipeline and a full service-stand
            rotation.  A partial success is still progress and is reported as
            True; the caller re-runs the free-stand scan afterwards.
            """
            nonlocal clock
            free_slots = [slot for slot in staging + overflow_sites
                          if slot.id not in staged
                          and not any(here_site[other].id == slot.id for other in here_site)]
            if len(free_slots) < len(held):
                return False
            moved = False
            for aid in sorted(list(held), key=lambda other: (
                    launch_rank.get(other, 10 ** 9), ready_at[other], other)):
                if aid not in held or not free_slots:
                    continue
                slot = next((item for item in free_slots
                             if scene.aircraft_by_id[aid].type_name in item.supported_types), None)
                if slot is None:
                    continue
                finish = tow_to(aid, slot, max(clock, ready_at[aid]))
                if finish is None:
                    continue
                free_slots.remove(slot)
                staged[slot.id] = aid
                held.pop(aid, None)
                clock = finish + GAP
                moved = True
                if os.environ.get('STATIC_DEBUG'):
                    print(f'[mass-vacate] {aid} -> {slot.id} done={finish:.2f}', flush=True)
            return moved

        # The launch site must be known while stands are chosen: a stand the aircraft can
        # never leave for the runway is useless, however good its support resources are.
        launch_site = scene.slot_by_id.get(str(launch_runway.id))
        if launch_site is None:
            return fail('没有同时具备放飞位与暖机能力的起飞阵位')

        # Aircraft already parked on a stand that covers their whole job chain never move,
        # so settling them first releases those stands for the queued aircraft.
        waiting = []
        for plane in order:
            if parking[plane.id].id in {site.id for site in _service_sites(scene, plane)}:
                settle(plane.id, parking[plane.id], parked_pose[plane.id], release)
                lay_out_jobs(plane.id, parking[plane.id], release, parked_pose[plane.id])
            else:
                waiting.append(plane)
        while waiting:
            progressed = False
            # Most constrained first: an aircraft that can reach only one of the free stands
            # must choose before the others take it.
            for plane in sorted(waiting, key=lambda item: (len(free_stands(item)), item.id)):
                aid = plane.id
                options = free_stands(plane)
                if os.environ.get('STATIC_DEBUG'):
                    print(f'[reloc] {aid} at={here_site[aid].id} options={[site.id for site in options]}',
                          flush=True)
                if options and held and ideal_exit_minutes(plane, options[0]) > bow_threshold:
                    # The only free stand has a long/dead launch exit.  Freeing a
                    # better occupied stand is worth one early transfer; otherwise
                    # the aircraft reaches T2 in a corridor it cannot leave.
                    needed = reachable_service_sites(plane)
                    if needed and vacate(needed):
                        progressed = True
                        break
                if not options:
                    needed = reachable_service_sites(plane)
                    if needed and vacate(needed):
                        progressed = True
                        break
                    if mass_vacate():
                        progressed = True
                        break
                for site in options:
                    begin = max(clock, release)
                    finish = tow_to(aid, site, begin)
                    if finish is None:
                        continue
                    settle(aid, site, here_pose[aid], finish)
                    lay_out_jobs(aid, site, finish, here_pose[aid])
                    clock = finish + GAP
                    waiting.remove(plane)
                    progressed = True
                    break
            if progressed:
                continue
            # Every free stand is taken: reclaim one so the queue can move (F4 early transfer).
            if not vacate():
                return fail(f'{waiting[0].id} 无法牵引到任何保障阵位（阵位产能不足，腾位也失败）')
        emit(f'保障阵位排完，{len(staged)} 架提前调运到放飞前阵位')

        service_gate = max(max(row.task_ends.values()) for row in rows.values())
        emit(f'全批保障完成 T2 = {service_gate:.2f} 分钟')

        # --- rho3: pre-launch staging, warm-up and a forward launch, one at a time ---
        runway = launch_runway
        departure_clock = 0.

        def launch_route(aid, plane):
            stand, here = here_site[aid], here_pose[aid]
            route = outbound_routes.get((plane.type_name, stand.id))
            if route is not None and not _same(route.poses[0], here):
                route = None
            if route is not None:
                swept = _sweep(scene, plane.type_name, route.poses, margin=0.)
                if any(swept.intersects(aircraft_polygon(scene.aircraft_type(other), other_pose, form=form)
                                        .buffer(scene.clearance_m - 1e-9))
                       for other, (other_pose, form) in stationary.items() if other != aid):
                    route = None
            if route is not None:
                # The catalogue outbound route was built without the tractor body;
                # accepting it unchanged bypassed the attached-body check and
                # produced the P06 launch_tow conflict.  Reject it here and fall
                # through to the tractor-aware path planner.
                definition = scene.aircraft_type(aid)
                bodies = tuple(aircraft_polygon(scene.aircraft_type(other), other_pose, form=other_form)
                               for other, (other_pose, other_form) in stationary.items()
                               if other != aid)
                deck, island = deck_polygon(scene), island_polygon(scene)
                for pose in route.poses:
                    if not tractor_clear_of(tractor_body_for_aircraft(definition, pose),
                                            deck=deck, island=island, obstacles=bodies,
                                            clearance_m=scene.clearance_m):
                        route = None
                        break
            if route is None:
                guide = outbound_routes.get((plane.type_name, stand.id))
                route = path(aid, here, launch_site.pose, taxi=False,
                             guide=(guide.poses if guide is not None else None))
                if route is None:
                    route = path(aid, here, launch_site.pose, taxi=False)
            return route

        def clear_the_way(aid):
            """Re-park a blocking aircraft into a stand released by an earlier launch."""
            nonlocal clock
            occupied = {here_site[other].id for other in here_site}
            freed = [site for site in scene.slots
                     if 'recovery_slot' in site.roles and site.id not in occupied]
            movers = [plane for plane in reversed(order) if plane.id in here_site and plane.id != aid]
            if clear_seed:
                clear_rng.shuffle(freed)
                clear_rng.shuffle(movers)
            for mover in movers:
                for site in freed:
                    if any(clash(mover.type_name, site.pose,
                                 scene.aircraft_by_id[other].type_name, here_pose[other])
                           for other in here_site if other != mover.id):
                        continue
                    finished = tow_to(mover.id, site, max(clock, service_gate))
                    if finished is None:
                        continue
                    clock = finished + GAP
                    emit(f'清障：{mover.id} 让出 {service_site[mover.id].id} 到 {site.id}，为 {aid} 开路')
                    if launch_route(aid, scene.aircraft_by_id[aid]) is not None:
                        return True
            return False

        def reposition_launcher(aid):
            """Move the launcher itself to a free staging slot near G18.

            ``clear_the_way`` only moves blockers.  If the launcher's own stand has
            no tractor-compatible exit (e.g. G10 at the stern), moving other
            aircraft cannot help; reposition the launcher once, then retry.
            """
            nonlocal clock
            for slot in staging:
                if slot.id == launch_site.id or slot.id in staged:
                    continue
                if any(here_site[other].id == slot.id for other in here_site if other != aid):
                    continue
                finish = tow_to(aid, slot, max(clock, service_gate, departure_clock))
                if finish is None:
                    continue
                for sid, other in list(staged.items()):
                    if other == aid:
                        staged.pop(sid, None)
                staged[slot.id] = aid
                clock = finish + GAP
                emit(f'放飞前转场：{aid} {here_site[aid].id} -> {slot.id}')
                return True
            return False

        def corridor_clear(aid):
            """Move the aircraft that actually intersect the ideal launch corridor.

            The old ``clear_the_way`` hands out arbitrary freed slots; blockers were
            often re-parked *on* the corridor.  This function computes the empty-deck
            corridor once, then moves its blockers to slots outside that corridor.
            """
            nonlocal clock
            plane = scene.aircraft_by_id[aid]
            exclude = frozenset(other for other in stationary if other != aid)
            ideal = path(aid, here_pose[aid], launch_site.pose, taxi=False, exclude=exclude)
            if ideal is None:
                return False
            corridor = _sweep(scene, plane.type_name, ideal.poses, margin=0.).buffer(scene.clearance_m)
            occupied = {here_site[other].id for other in here_site}
            freed = [site for site in scene.slots
                     if 'recovery_slot' in site.roles and site.id not in occupied]
            blockers = []
            for mover in here_site:
                if mover == aid:
                    continue
                shape = aircraft_polygon(scene.aircraft_type(mover), here_pose[mover], form='unfolded')
                if shape.intersects(corridor):
                    blockers.append((shape.intersection(corridor).area, mover))
            blockers.sort(reverse=True)
            for _, mover in blockers:
                for site in list(freed):
                    if site.id in occupied:
                        continue
                    if aircraft_polygon(scene.aircraft_type(mover), site.pose,
                                        form='unfolded').intersects(corridor):
                        continue
                    if any(clash(scene.aircraft_by_id[mover].type_name, site.pose,
                                 scene.aircraft_by_id[other].type_name, here_pose[other])
                           for other in here_site if other != mover):
                        continue
                    old_site = here_site[mover]
                    finish = tow_to(mover, site, max(clock, service_gate))
                    if finish is None:
                        continue
                    occupied.add(site.id)
                    if old_site.id not in {item.id for item in freed}:
                        freed.append(old_site)
                    clock = finish + GAP
                    emit(f'走廊清障：{mover} {old_site.id} -> {site.id}，为 {aid} 开路')
                    if launch_route(aid, plane) is not None:
                        return True
                    break
            return False

        for plane in order:
            aid = plane.id
            starts = dict(rows[aid].task_starts)
            ends = dict(rows[aid].task_ends)
            ready = max(ends.values())
            stand = here_site[aid]
            stage = max(ready, service_gate, departure_clock, release)
            route = launch_route(aid, plane)
            if route is None and corridor_clear(aid):
                stand = here_site[aid]
                route = launch_route(aid, plane)
            if route is None and clear_the_way(aid):
                stand = here_site[aid]
                route = launch_route(aid, plane)
            if route is None and reposition_launcher(aid):
                stand = here_site[aid]
                route = launch_route(aid, plane)
            if route is None:
                return fail(f'{aid} 从 {stand.id} 到起飞位没有可行牵引路线')
            _tow_start, tow_finish = move(aid, 'launch_tow', route, stage, slot_node(launch_site.id),
                                          origin=slot_node(stand.id), form='unfolded', tow=True)
            warm_start = tow_finish
            events[aid].append(EngineAction('warmup', warm_start, warm_start + 3., launch_site.id))
            roll_start = warm_start + 3.
            moves[f'launch:{aid}'] = PlannedMovement(
                aid, 'launch', roll_start, roll_start, (launch_site.pose,), 0.,
                ('launch', runway.id), runway.id, wing_form='unfolded',
                motion_model='taxi_forward', engine_on=True)
            tracks[aid], fractions[aid] = build_takeoff_track(runway, step_m=10.)
            finish = roll_start + runway.launch_duration_min
            rows[aid] = AircraftSchedule(
                aid, parking[aid].id, runway.id, rows[aid].recovery_start_min, rows[aid].recovery_end_min,
                starts, ends, max(ends.values()), roll_start, roll_start, roll_start, finish, finish,
                launch_slot_id=launch_site.id, relocation_start_min=tow_start.get(aid),
                relocation_end_min=tow_end.get(aid))
            stationary.pop(aid, None)
            here_site.pop(aid, None)
            here_pose.pop(aid, None)
            departure_clock = finish + GAP
            emit(f'{aid}：{parking[aid].id} → {service_site[aid].id} → {launch_site.id}，'
                 f'{roll_start:.2f} 分钟离开放飞位')
    except ValueError as exc:
        return fail(str(exc))

    finish = max(row.finish_min for row in rows.values())
    allocation = _allocation(scene, {aid: site.id for aid, site in parking.items()}, rows, {}, started,
                             solver_name=METHOD)
    allocation = replace(allocation, makespan_min=finish)
    launch_order = [aid for aid, _ in sorted({aid: row.launch_start_min for aid, row in rows.items()}.items(),
                                             key=lambda item: item[1])]
    context = dict(
        initial_wings={aid: 'unfolded' for aid in rows},
        recovery_gate_min=max(row.recovery_end_min for row in rows.values()),
        service_gate_min=max(max(row.task_ends.values()) for row in rows.values()),
        objective_start_min=min(row.recovery_start_min for row in rows.values()),
        objective_elapsed_min=finish - min(row.recovery_start_min for row in rows.values()),
        launch_order=launch_order,
        static_schedule_v1=dict(
            restricted_left_of_x_m=(spec or {}).get('restricted_left_of_x_m'),
            release_min=release, recovery_gate_min=max(row.recovery_end_min for row in rows.values()),
            service_gate_min=max(max(row.task_ends.values()) for row in rows.values()),
            global_mutex=[sorted(pair) for pair in mutex_pairs],
            cmax_metric='last aircraft leaving the launch position',
        ),
        ground_engine_events={aid: [asdict(action) for action in items] for aid, items in events.items()},
        support_resource_assignments=assignments,
        support_sites={aid: site.id for aid, site in service_site.items()},
        tow_attachments=attachments,
        static_curve_rrt=dict(stats))
    plan = MissionPlan(scene, allocation, allocation, moves, finish, True, (), 1,
                       time.perf_counter() - started, takeoff_tracks=tracks,
                       takeoff_roll_fraction=fractions, wing_tasks=tuple(wing), batch_context=context,
                       mobile_tracks=mobile_tracks)
    audit = audit_plan(scene, plan)
    clearance = build_clearance_report(scene, plan)
    states = audit_ground_engine_states(plan, {aid: tuple(items) for aid, items in events.items()})
    if states['status'] != 'PASS':
        return fail('发动机状态审计未通过：' + '；'.join(states['issues'][:4]))
    rear = audit_rear_sweeps(plan, states['protected_windows'],
                             rear_zone=partial(rear_clearance, from_center=True))
    if rear['status'] != 'PASS':
        return fail('机后净空审计未通过：' + str(rear['conflicts'][:3]))
    plan.batch_context['ground_engine_audit'] = states
    plan.batch_context['rear_clearance_audit'] = rear
    if (not audit.ok or not clearance.ok) and os.environ.get('STATIC_DEBUG'):
        for aid, row in rows.items():
            print(f'[sched] {aid} slot={row.slot_id} rec=({row.recovery_start_min:.2f},{row.recovery_end_min:.2f}) '
                  f'tasks={ {k: (round(v,2), round(row.task_ends[k],2)) for k, v in row.task_starts.items()} } '
                  f'tow=({row.relocation_start_min},{row.relocation_end_min}) roll={row.launch_start_min}', flush=True)
        for key, move in moves.items():
            print(f'[move] {key} ({move.start_min:.2f},{move.end_min:.2f}) engine={move.engine_on}', flush=True)
        if clearance.violations:
            from .simulator import DeckSimulatorV2
            probe = DeckSimulatorV2(plan)
            print(f'[clearance] {len(clearance.violations)} 条', flush=True)
            for violation in clearance.violations[:12]:
                print(f'   {violation}', flush=True)
            for violation in (clearance.violations[0], clearance.violations[-1]):
                found = re.search(r'at ([\d.]+) min', str(violation))
                if not found:
                    continue
                stamp = float(found.group(1))
                print(f'[clearance@{stamp}]', flush=True)
                for aid in rows:
                    frame, _ = probe._batch_aircraft_frame(aid, stamp)
                    print(f'   {aid}: ({frame.x}, {frame.y}) wings={frame.wings}', flush=True)
    if not audit.ok or not clearance.ok:
        return fail('静态调度候选未通过执行审计：' + '；'.join((*audit.issues, *clearance.violations)[:5]))
    emit(f'三级分配完成：C_max = {finish:.3f} 分钟（末架离开放飞位）')
    return ScenarioReport(str(source), scene, allocation, plan, None, audit, clearance, (), 1,
                          time.perf_counter() - started)


def _task_id(instances, aid, job):
    for item in instances.get(aid, ()):
        if item.get('jobID') == job:
            return item.get('taskID')
    return None


def _slow(scene, definition, speed=2.0):
    return replace(scene, aircraft_types={**scene.aircraft_types,
                                          definition.name: replace(definition, speed_mps=speed)})






def audit_static_deck(plan):
    """Independent recheck of F1, F2, F4 and F6 for the static-schedule profile."""
    scene = plan.scenario
    spec = profile(scene)
    if spec is None:
        return dict(status='NOT_APPLIED', issues=[])
    rows = plan.schedule.schedules
    issues = []
    t1 = (plan.batch_context.get('static_schedule_v1') or {}).get('release_min')
    if t1 is None:
        t1 = release_min(scene)
    # F1 recovery order and minimum separation. The appearance time itself is a decision
    # variable: only the first aircraft keeps the instance anchor.
    sequence = [plane.id for plane in sorted(scene.fleet, key=lambda item: item.recovery_order)]
    interval = scene.recovery_interval_min
    anchor = min(plane.arrival_time_min for plane in scene.fleet)
    previous = None
    for aid in sequence:
        row = rows.get(aid)
        if row is None:
            issues.append(f'{aid}: 缺少排程')
            continue
        appear = row.recovery_start_min
        if previous is None:
            if appear < anchor - 1e-7:
                issues.append(f'{aid}: 出现时刻早于首架锚点 {anchor:.3f} 分钟')
        elif appear < previous - 1e-7:
            issues.append(f'{aid}: 出现顺序颠倒')
        elif appear < previous + interval - 1e-7:
            issues.append(f'{aid}: 与前一架出现间隔小于 {interval:.3f} 分钟')
        previous = appear
    # F2 landing-runway area: only parking is forbidden. Towing through it, and the aircraft
    # that is itself recovering, are allowed.
    region = restricted_region(scene, spec)
    if region is not None:
        for aid in sequence:
            inbound = plan.movements.get(f'recovery:{aid}')
            if inbound is None:
                issues.append(f'{aid}: 缺少回收轨迹，无法核对禁区')
                continue
            shape = aircraft_polygon(scene.aircraft_type(aid), inbound.poses[-1], form='unfolded')
            if region.intersects(shape):
                issues.append(f'{aid}: 停放轮廓侵入着舰跑道禁区')
    # F6 is not applied: the batch definition constrains only same-aircraft job pairs (M_i).
    jobs = [(aid, job, row.task_starts[job], row.task_ends[job]) for aid, row in rows.items()
            for job in row.task_starts if job in row.task_ends]
    mutex_conflicts = []
    # F4 service gate and departure order measured at leaving the launch position
    t2 = max([t1] + [end for _, _, _, end in jobs])
    order = [aid for aid, _ in sorted(((aid, row.launch_start_min) for aid, row in rows.items()),
                                      key=lambda item: item[1])]
    expected = sorted(rows, key=lambda aid: scene.aircraft_by_id[aid].launch_order or 0)
    if len(order) == len(expected) and order != expected:
        issues.append('离开放飞位的顺序与输入放飞顺序不一致')
    offsets = [row.launch_start_min for row in rows.values()]
    if offsets and min(offsets) < t2 - 1e-7:
        issues.append('首个放飞动作早于全批保障完成门 T2')
    delta = [row.launch_start_min for row in rows.values()]
    cmax = max(delta) - min(row.recovery_start_min for row in rows.values()) if delta else None
    tractor = audit_tractor_bodies(plan)
    plan.batch_context['tractor_body_audit'] = tractor
    issues.extend(tractor['issues'])
    return dict(status='FAIL' if issues else 'PASS', issues=issues,
                release_min=t1, service_gate_min=t2,
                departure_order=list(order), expected_order=list(expected),
                launch_position_offsets_min={aid: row.launch_start_min for aid, row in rows.items()},
                cmax_min=cmax, metric='last aircraft leaving the launch position',
                mutex_conflicts=mutex_conflicts,
                restricted_left_of_x_m=spec.get('restricted_left_of_x_m'),
                restricted_areas=len(spec.get('restricted_areas_m') or ()))







































