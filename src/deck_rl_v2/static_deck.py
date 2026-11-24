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
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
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
from .path_network import PathNetwork, PathResult, build_takeoff_track, runway_node, slot_node
from .pipeline import ScenarioReport, audit_plan
from .recovery_parking import FREE_RECOVERY_ROLE
from .scenario import SlotV2
from deck_rl.domain import Pose

HEURISTIC_METHOD = 'static_deck_v1'
RL_METHOD = 'static_deck_rl_v1'
PARKING_MANOEUVER_M = 4.0
EPS = 1e-7
CHAIN_LEAF_BUDGET = 40
STATIC_DECK_CATALOG_CACHE_VERSION = 1
_POLICY_MODEL = None
_OUTLINE_CACHE = {}


def _buffered_outline(scene, kind, pose, form, radius):
    """Cache a buffered footprint without mixing different aircraft geometry."""
    definition = scene.aircraft_types[kind]
    key = (
        definition,
        round(pose.x, 1),
        round(pose.y, 1),
        round(pose.heading_deg),
        form,
        round(radius, 2),
    )
    shape = _OUTLINE_CACHE.get(key)
    if shape is None:
        shape = aircraft_polygon(definition, pose, form=form).buffer(radius)
        if len(_OUTLINE_CACHE) >= 30000:
            _OUTLINE_CACHE.clear()
        _OUTLINE_CACHE[key] = shape
    return shape


def _catalog_cache_identity(scene):
    """Stable content identity for the static route catalogue."""
    source_payload = scene.metadata.get('layout_input', {}).get('source_payload', {})
    encoded = json.dumps(
        {
            'cache_version': STATIC_DECK_CATALOG_CACHE_VERSION,
            'source_payload': source_payload,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        default=str,
        allow_nan=False,
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _catalog_cache_path(identity):
    root = Path(
        os.environ.get('STATIC_DECK_CACHE')
        or (Path(tempfile.gettempdir()) / 'static-deck-cache')
    )
    return root / f'catalog-v{STATIC_DECK_CATALOG_CACHE_VERSION}-{identity}.json'


def _path_result_payload(result):
    return {
        'node_ids': list(result.node_ids),
        'poses': [[pose.x, pose.y, pose.heading_deg] for pose in result.poses],
        'length_m': result.length_m,
        'duration_min': result.duration_min,
        'direct': result.direct,
    }


def _path_result_from_payload(payload):
    return PathResult(
        node_ids=tuple(str(item) for item in payload['node_ids']),
        poses=tuple(Pose(float(x), float(y), float(heading))
                    for x, y, heading in payload['poses']),
        length_m=float(payload['length_m']),
        duration_min=float(payload['duration_min']),
        direct=bool(payload.get('direct', False)),
    )


def _load_catalog_cache(path, identity):
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if (payload.get('schema') != 'static-deck-route-catalog/1'
                or payload.get('identity') != identity):
            return None
        catalog = {}
        for item in payload['entries']:
            key = tuple(item['key'])
            if len(key) not in (3, 4):
                return None
            catalog[key] = (
                _path_result_from_payload(item['incoming']),
                _path_result_from_payload(item['outgoing']),
            )
        return catalog
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _store_catalog_cache(path, identity, catalog):
    payload = {
        'schema': 'static-deck-route-catalog/1',
        'identity': identity,
        'entries': [
            {
                'key': list(key),
                'incoming': _path_result_payload(value[0]),
                'outgoing': _path_result_payload(value[1]),
            }
            for key, value in sorted(catalog.items(), key=lambda item: item[0])
        ],
    }
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=path.parent,
            prefix=path.name + '.',
            suffix='.tmp',
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return True
    except (OSError, TypeError, ValueError):
        return False
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _cached_route_catalog(scene, taxi_networks, tow_networks):
    identity = _catalog_cache_identity(scene)
    path = _catalog_cache_path(identity)
    catalog = _load_catalog_cache(path, identity) if path.exists() else None
    if catalog is not None:
        return catalog, {'hit': True, 'identity': identity, 'path': str(path)}
    catalog = _route_catalog(
        scene, taxi_networks, tow_networks, progress=lambda _: None
    )[0]
    stored = _store_catalog_cache(path, identity, catalog)
    return catalog, {
        'hit': False,
        'stored': stored,
        'identity': identity,
        'path': str(path),
    }


def _chain_policy(explicit=None):
    """Resolve an explicit scorer, retaining the archive environment fallback."""
    global _POLICY_MODEL
    if explicit is not None:
        if getattr(explicit, 'static_chain_policy_schema_version', None) != 1:
            raise ValueError('静态链策略与 feature schema v1 不兼容')
        return explicit
    path = os.environ.get('STATIC_CHAIN_POLICY')
    if not path:
        return None
    if _POLICY_MODEL is None:
        from .rl.static_policy import load_policy
        _POLICY_MODEL = load_policy(path)
    return _POLICY_MODEL


def _score_static_branches(policy, candidate_rows, global_row):
    """Return a finite, stable descending score order for exact branches."""
    import torch

    if not candidate_rows:
        return ()
    candidates = torch.tensor(candidate_rows, dtype=torch.float32)
    global_features = torch.tensor(global_row, dtype=torch.float32)
    with torch.no_grad():
        scores, _value = policy(candidates, global_features)
    if scores.shape != (len(candidate_rows),) or not torch.isfinite(scores).all():
        raise ValueError('静态链策略返回的候选分数无效')
    return tuple(
        sorted(
            range(len(candidate_rows)),
            key=lambda index: (-float(scores[index]), index),
        )
    )


class _OutOfTime(Exception):
    """Raised when the wall-clock budget is exhausted mid-search."""


def _departure_levels(scene):
    """Slot-linked launch priority from baseData.cursite.departureLevel (0 highest)."""
    levels = {}
    for site in (scene.metadata.get('basedata') or {}).get('cursite', ()):
        sid = site.get('ssitesID') or site.get('id')
        if sid is None:
            continue
        try:
            levels[str(sid)] = int(site.get('departureLevel') or 0)
        except (TypeError, ValueError):
            levels[str(sid)] = 0
    return levels


PACK_CORRIDOR_Y = (28., 40.)   # 舰岛上方横向走廊：西接保障专区、东至起飞位
PACK_CORRIDOR_X_END = 242.     # 走廊以东的舰艏段不受走廊带限制
PACK_WEST_X = 125.             # 西侧纵向走廊（x∈[104,116]）以东的首个可停中心线
PACK_LADDER = ((11.0, 17.5), (10.5, 17.0), (12.0, 18.5), (11.5, 17.8))
PACK_PHASES = (6.0, 5.0, 6.5, 7.0)


def _packed_pseudo_slots(scene, region, fleet_size):
    """Free-pose parking for fleets beyond the fixed-slot capacity.

    Comb layout: rows along x at heading 180 (nose west), packed east-first;
    rows stay out of the corridor band; in-row sealing is legal because the
    west corridor drains rows LIFO.  Waiting poses sit in the stern wings
    (outside the y∈[20,60] circulation lane) and the free bow.  The landing
    runway L (+margin) stays clear for the whole recovery phase.
    """
    deck = deck_polygon(scene).buffer(-.5 * scene.clearance_m)
    island = island_polygon(scene)
    widest = max(scene.aircraft_types.values(), key=lambda kind: kind.outline_width_m)
    keepout = []
    if region is not None:
        keepout.append(region.buffer(2.0))
    for site in scene.slots:
        if 'support_slot' in site.roles:
            keepout.append(aircraft_polygon(widest, site.pose, form='unfolded')
                           .buffer(scene.clearance_m + 1.0))
    for sid in ('G17', 'G18', 'TO_INTERSECTION'):
        site = scene.slot_by_id.get(sid)
        if site is not None:
            keepout.append(aircraft_polygon(widest, site.pose, form='unfolded')
                           .buffer(scene.clearance_m))

    def free(pose):
        shape = aircraft_polygon(widest, pose, form='unfolded')
        return (deck.covers(shape) and not shape.intersects(island)
                and all(not shape.intersects(zone) for zone in keepout))

    def row_poses(pitch, gap, y0):
        minx, miny, maxx, maxy = deck.bounds
        poses = []
        ys = []
        y = miny + y0
        while y < maxy - 5.:
            ys.append(y)
            y += pitch
        for y in ys:
            in_band = PACK_CORRIDOR_Y[0] - 6. <= y <= PACK_CORRIDOR_Y[1] + 6.
            x = maxx - 20.
            while x > PACK_WEST_X:
                if not (in_band and x < PACK_CORRIDOR_X_END):
                    pose = Pose(x, y, 180.)
                    if free(pose):
                        poses.append(pose)
                x -= gap
        poses.sort(key=lambda p: -p.x)
        return poses

    parking = None
    for pitch, gap in PACK_LADDER:
        for y0 in PACK_PHASES:
            poses = row_poses(pitch, gap, y0)
            if len(poses) >= fleet_size:
                parking = poses[:fleet_size + 4]
                break
        if parking is not None:
            break
    if parking is None:
        raise ValueError('前挤模式：梳状停放格容量不足（调整 PACK_LADDER 或机队规模）')

    waiting = []
    for y in (17.5, 75.):
        x = 96.
        while x > 14.:
            pose = Pose(x, y, 0.)
            if free(pose):
                waiting.append(pose)
            x -= 16.5
    for x in (255., 270.):
        for y in (27., 50.):
            pose = Pose(x, y, 180.)
            if free(pose):
                waiting.append(pose)
    if len(waiting) < 4:
        raise ValueError('前挤模式：艉部等待区生成失败')

    pseudo = []
    for index, pose in enumerate(parking + waiting):
        pseudo.append(SlotV2(id=f'__free_recovery__:PK{index + 1:02d}', zone='packed',
                             row='PK', index_in_row=index, pose=pose,
                             supported_types=tuple(scene.aircraft_types),
                             roles=('recovery_slot', FREE_RECOVERY_ROLE)))
    return tuple(pseudo)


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


def _with_packed_slots(scene):
    """Inject the deterministic packed-forward pose grid once."""
    if any(site.id.startswith('__free_recovery__:PK') for site in scene.slots):
        return scene
    region = restricted_region(scene, profile(scene))
    return replace(
        scene,
        slots=scene.slots + _packed_pseudo_slots(scene, region, len(scene.fleet)),
    )


def release_min(scene):
    """T1: the moment the last aircraft appears at the recovery point."""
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
                      require_branch_policy=False):
    """Archive-authoritative a+b search with optional learned branch ordering."""
    from .paper_ppo_rrt import CurveRRT

    explicit = (
        _policy
        if getattr(_policy, 'static_chain_policy_schema_version', None) == 1
        else None
    )
    branch_policy = _chain_policy(explicit)
    if require_branch_policy and branch_policy is None:
        raise ValueError('static_deck_rl_v1 要求显式静态链策略检查点')
    solver_name = RL_METHOD if branch_policy is not None else HEURISTIC_METHOD

    spec = profile(scene)
    region = restricted_region(scene, spec)
    deadline = time.perf_counter() + budget
    stats = Counter()
    release = release_min(scene)
    rules = scene.task_rules
    mutex_pairs = [frozenset(pair) for pair in spec.get('global_mutex') or ()]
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

    def path(aid, start, end, *, taxi, form='unfolded', guide=None, world=None):
        world = stationary if world is None else world
        if time.perf_counter() >= deadline:
            raise _OutOfTime('静态调度搜索预算已用完')
        shapes = [_buffered_outline(
            scene, scene.aircraft_type(other).name, pose, other_form,
            scene.clearance_m + .15,
        )
                  for other, (pose, other_form) in world.items() if other != aid]
        shapes.append(island_polygon(scene).buffer(scene.clearance_m + .15))
        planner = planner_for(aid, taxi=taxi, form=form)
        extra = {} if guide is None else {'guide': guide}
        if taxi:
            bodies = [aircraft_polygon(scene.aircraft_type(other), pose, form=other_form)
                      for other, (pose, other_form) in world.items() if other != aid]
            bodies.append(island_polygon(scene))
            definition = scene.aircraft_type(aid)
            zone = lambda pose, form: rear_clearance(definition, pose, wing_form=form, from_center=True)
            extra['extra_clear'] = lambda poses: _rear_clear(definition, poses, bodies, zone)
        route = planner.plan_between(start, end, obstacles=tuple(shapes), **extra)
        if route is not None:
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
        if len(local) == len(shapes):
            return None
        retry = planner.plan_between(start, end, obstacles=local, **extra)
        if retry is None:
            return None
        # The corridor-reduced retry dropped distant obstacles to find a
        # candidate; it only counts when the swept outline still clears the
        # FULL obstacle set (the executor audit enforces exactly that).
        swept = _sweep(scene, scene.aircraft_type(aid).name, retry.poses,
                       margin=0., form=form)
        if any(swept.intersects(shape) for shape in shapes):
            return None
        return retry

    def reserve_tow(aid, poses, desired_start, duration):
        """Serialise every tow (max_concurrent_movements=1) and reserve a real tractor."""
        start_pose = nose_pose(aid, poses[0])
        desired_start = max(desired_start, movement_clock[0])
        best = None
        for tug in tugs:
            pose, free = tug_state[tug]
            gap = math.hypot(start_pose.x - pose.x, start_pose.y - pose.y)
            travel = gap / (mover_speed * 60.)
            begin = max(desired_start, free + travel)
            if best is None or begin < best[0]:
                best = (begin, tug, travel)
        begin, tug, travel = best
        pose, free = tug_state[tug]
        if travel > 1e-9:
            mobile_tracks.append(dict(resourceID=tug, kind='empty', startMin=free,
                                      endMin=free + travel,
                                      poses=[[pose.x, pose.y, pose.heading_deg],
                                             [start_pose.x, start_pose.y, start_pose.heading_deg]]))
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
        end = start + route.duration_min
        moves[f'{kind}:{aid}'] = PlannedMovement(
            aid, kind, start, end, poses, length, (origin, target), runway,
            wing_form=form, motion_model='tow_reversible' if tow else 'taxi_forward',
            engine_on=not tow, tractor_id=tractor)
        return start, end

    def fail(reason):
        emit(reason)
        allocation = _allocation(
            scene, {}, {}, {}, started,
            status='search_incomplete', solver_name=solver_name,
        )
        plan = diagnostic_plan(scene, allocation, reason=reason)
        return ScenarioReport(str(source), scene, allocation, plan,
                              PlanBuildFailure((), reason, 'static_deck', plan), None, None, (), 1,
                              time.perf_counter() - started, notes=(reason,))

    packed_mode = (spec or {}).get('parking_mode') == 'packed_forward'

    try:
        # --- rho1: recovery parking outside L, chosen from the finite route catalogue ---
        # Build/cache the fixed-layout catalogue before injecting packed virtual
        # poses.  The free poses are searched by the exact dynamic planner and
        # must not multiply the fixed catalogue by every pose/type/runway.
        taxi_networks, tow_networks = _networks(scene)
        catalog, catalog_cache = _cached_route_catalog(
            scene, taxi_networks, tow_networks
        )
        emit('静态路径目录缓存：' + ('命中' if catalog_cache['hit'] else '未命中'))
        if packed_mode:
            scene = _with_packed_slots(scene)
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

        # --- common structures for the a+b flow --------------------------------
        fleet_by_recovery = sorted(scene.fleet, key=lambda item: item.recovery_order)
        fleet_ids = [plane.id for plane in fleet_by_recovery]
        support_map = {plane.id: {site.id for site in _service_sites(scene, plane)}
                       for plane in fleet_by_recovery}
        all_support_ids = set().union(*support_map.values()) if support_map else set()
        waiting_slots = [site for site in scene.slots
                         if 'launch_staging' not in site.roles
                         and site.id not in all_support_ids
                         and site.id not in scene.deck_slot_ids]
        launch_site = next((site for site in scene.slots if 'launch_staging' in site.roles
                            and site.id in {runway.id for runway in scene.runways}
                            and site.id in declared_warm_sites(scene)), None)
        if launch_site is None:
            return fail('没有同时具备放飞位与暖机能力的起飞阵位')
        runway = next(item for item in scene.runways if item.id == launch_site.id)
        levels = _departure_levels(scene)
        instances = scene.metadata.get('layout_input', {}).get('task_instances', {})
        plan_cache = {}
        successful_dominance_cache = {}
        chain_attempts = [0]

        def tow_route(aid, start, goal, world, guide=None):
            """Cache exact queries and reuse successful routes for obstacle subsets."""
            if time.perf_counter() >= deadline:
                raise _OutOfTime('静态调度搜索预算已用完')
            obstacles = frozenset(
                (other, round(pose.x, 2), round(pose.y, 2),
                 round(pose.heading_deg), other_form)
                for other, (pose, other_form) in world.items() if other != aid
            )
            pose_key = (
                aid,
                round(start.x, 2), round(start.y, 2), round(start.heading_deg),
                round(goal.x, 2), round(goal.y, 2), round(goal.heading_deg),
                guide is not None,
            )
            key = pose_key + (obstacles,)
            if key in plan_cache:
                return plan_cache[key]
            for obstacle_superset, result in successful_dominance_cache.get(
                    pose_key, ()):
                if obstacle_superset >= obstacles:
                    plan_cache[key] = result
                    return result
            answer = path(aid, start, goal, taxi=False, guide=guide, world=world)
            plan_cache[key] = answer
            # A successful route remains collision-free after obstacles are
            # removed.  Planner failure is deliberately not generalized: a
            # bounded search miss is not a physical infeasibility proof.
            if answer is not None:
                records = successful_dominance_cache.setdefault(pose_key, [])
                if len(records) >= 400:
                    del records[:200]
                records.append((obstacles, answer))
            return answer

        def snapshot(world_positions):
            return {**planned, **{aid: (site.pose, 'unfolded')
                                  for aid, site in world_positions.items()}}

        # --- rho1: parking assignment, self-support first, exit-pruned DFS -----
        def parking_options(plane, world, taken_ids):
            aid = plane.id
            definition = scene.aircraft_type(aid)
            options = []
            for site in scene.compatible_slots(aid):
                if site.id in occupied or site.id in taken_ids or 'launch_staging' in site.roles:
                    continue
                shape = aircraft_polygon(definition, site.pose, form='unfolded')
                if region is not None and region.intersects(shape):
                    continue
                if shape.intersects(island_polygon(scene).buffer(scene.clearance_m)):
                    continue
                if any(shape.distance(aircraft_polygon(scene.aircraft_type(other), other_pose, form=form))
                       < scene.clearance_m - 1e-9
                       for other, (other_pose, form) in world.items()):
                    continue
                options.append(site)
            if packed_mode:
                # 前挤：东端优先（先到者停最深处），行内密封由西走廊 LIFO 纪律解除
                options.sort(key=lambda site: -site.pose.x)
            else:
                options.sort(key=lambda site: (0 if site.id in support_map[aid] else 1,
                                               0 if 'recovery_slot' in site.roles else 1,
                                               math.hypot(site.pose.x - entry_pose.x,
                                                          site.pose.y - entry_pose.y)))
            return options

        def dfs_parking(index, assignment, routes, world):
            if time.perf_counter() >= deadline or chain_attempts[0] > CHAIN_LEAF_BUDGET:
                return None
            if index == len(fleet_by_recovery):
                chain_attempts[0] += 1
                try:
                    return build_chain(assignment, routes)
                except _OutOfTime:
                    raise
                except ValueError as exc:
                    if os.environ.get('STATIC_DEBUG'):
                        print(f'[chain-fail #{chain_attempts[0]}] {exc}', flush=True)
                    return None
            plane = fleet_by_recovery[index]
            aid = plane.id
            taken_ids = {site.id for site in assignment.values()}
            for site in parking_options(plane, world, taken_ids):
                hint = inbound_guides.get((plane.type_name, site.id))
                attempt = tow_route(aid, entry_pose, site.pose, world,
                                    guide=(hint[1] if hint else None))
                if attempt is None:
                    continue
                swept = _sweep(scene, plane.type_name, attempt.poses, margin=0., form='unfolded')
                if any(swept.intersects(aircraft_polygon(scene.aircraft_type(other), other_pose, form=form)
                                        .buffer(scene.clearance_m - 1e-9))
                       for other, (other_pose, form) in world.items()):
                    continue
                world[aid] = (site.pose, 'unfolded')
                if not packed_mode and site.id not in support_map[aid]:
                    # 出口剪枝：非自保障停放必须在当前世界至少有一条到空保障位的路
                    free = [item for item in scene.slots
                            if item.id in support_map[aid]
                            and item.id not in taken_ids
                            and item.id not in scene.deck_slot_ids]
                    if not any(tow_route(aid, site.pose, item.pose, world) is not None
                               for item in free):
                        del world[aid]
                        continue
                assignment[aid] = site
                routes[aid] = attempt
                result = dfs_parking(index + 1, assignment, routes, world)
                if result is not None:
                    return result
                del assignment[aid], routes[aid], world[aid]
            return None

        def build_chain(parking, rec_routes):
            """Event-driven service chain and launches for one parking layout.

            The geometric chain (which aircraft tows where, in which order) runs
            first against frozen world snapshots; the timeline replay then turns
            it into serial tug reservations, per-aircraft job calendars and
            serial launches.  Raises ValueError when this leaf is infeasible.
            """
            l_moves, l_rows, l_events, l_wing = {}, {}, {}, []
            l_tracks, l_fracs, l_mobile, l_attach = {}, {}, [], []
            l_tugs = dict(tug_state)
            l_clock = [0.]

            def reserve(aid, poses, desired_start, duration):
                start_pose = nose_pose(aid, poses[0])
                desired_start = max(desired_start, l_clock[0])
                best = None
                for tug in tugs:
                    pose, free = l_tugs[tug]
                    travel = math.hypot(start_pose.x - pose.x, start_pose.y - pose.y) / (mover_speed * 60.)
                    begin = max(desired_start, free + travel)
                    if best is None or begin < best[0]:
                        best = (begin, tug, travel)
                begin, tug, travel = best
                pose, free = l_tugs[tug]
                if travel > 1e-9:
                    l_mobile.append(dict(resourceID=tug, kind='empty', startMin=free,
                                         endMin=free + travel,
                                         poses=[[pose.x, pose.y, pose.heading_deg],
                                                [start_pose.x, start_pose.y, start_pose.heading_deg]]))
                l_clock[0] = begin + duration + GAP
                return begin, tug

            def do_move(aid, kind, route, start, target, *, origin=None):
                poses = route.poses
                length = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(poses, poses[1:]))
                start, tractor = reserve(aid, poses, start, route.duration_min)
                nose = [nose_pose(aid, pose) for pose in poses]
                end = start + route.duration_min
                l_mobile.append(dict(resourceID=tractor, kind='tow', aircraftID=aid,
                                     startMin=start, endMin=end,
                                     poses=[[pose.x, pose.y, pose.heading_deg] for pose in nose]))
                l_attach.append(dict(resource_id=tractor, aircraft_id=aid,
                                     start_min=start, end_min=end))
                l_tugs[tractor] = (nose[-1], end)
                l_moves[f'{kind}:{aid}'] = PlannedMovement(
                    aid, kind, start, end, poses, length, (origin, target), None,
                    wing_form='unfolded', motion_model='tow_reversible', engine_on=False,
                    tractor_id=tractor)
                return start, end

            # rho1 timeline replay -------------------------------------------------
            clock = 0.
            previous_arrival = -scene.recovery_interval_min
            for plane in fleet_by_recovery:
                aid = plane.id
                site = parking[aid]
                start = max(clock, plane.arrival_time_min,
                            previous_arrival + scene.recovery_interval_min)
                # The aircraft appears at the recovery point with the engine on,
                # shuts down there, and only then is towed: F3 ends the rear
                # protection at shutdown.
                l_moves[f'landing:{aid}'] = PlannedMovement(
                    aid, 'landing', start, start, (entry_pose,), 0.,
                    ('recovery_entry', 'recovery_entry'), None, wing_form='unfolded',
                    motion_model='taxi_forward', engine_on=True)
                l_events[aid] = [EngineAction('shutdown', start, start + 1., site.id)]
                _landing, end = do_move(aid, 'recovery', rec_routes[aid], start + 1. + GAP,
                                        slot_node(site.id), origin='recovery_entry')
                parked_at = end + 1.
                l_rows[aid] = AircraftSchedule(aid, site.id, '', start, end, {}, {}, parked_at,
                                               None, None, None, None, parked_at,
                                               relocation_start_min=None, relocation_end_min=None)
                clock, previous_arrival = parked_at + GAP, start
            recovery_gate = max(row.recovery_end_min for row in l_rows.values())
            emit(f'全批 {len(l_rows)} 架回收停放完成，停机时刻 {recovery_gate:.2f} 分钟；'
                 f'L 于 {release:.2f} 分钟（末架出现在回收点）解除')

            # geometric event chain（统一回溯搜索）--------------------------------
            # 每个决策（转场认领 / 让位）都是一个分支点；失败状态记忆化剪枝。
            # 甲板所有区域都是单行梳状结构，任何贪心侧规则最终都会自封，
            # 因此让位目标选择必须与转场选择共享同一场搜索。
            world = dict(parking)                    # aid -> site
            selfsup = {aid for aid, site in parking.items() if site.id in support_map[aid]}
            chain_memo = set()
            chain_nodes = [0]

            def _free_stand_options(world, pending):
                taken_ids = {world[other].id for other in world} | set(scene.deck_slot_ids)
                options = {}
                for aid in pending:
                    free = [item for item in scene.slots
                            if item.id in support_map[aid]
                            and item.id not in taken_ids
                            and item in scene.compatible_slots(aid)]
                    options[aid] = [item for item in free
                                    if tow_route(aid, world[aid].pose, item.pose,
                                                 snapshot(world)) is not None]
                return options

            def _chain_rec(world, pending, depth):
                chain_nodes[0] += 1
                if time.perf_counter() >= deadline:
                    raise _OutOfTime('静态调度搜索预算已用完')
                if chain_nodes[0] > 4000:
                    return None
                key = (frozenset((aid, world[aid].id) for aid in world), frozenset(pending))
                if key in chain_memo:
                    return None
                if depth > 6 * len(fleet_ids) + 12:
                    chain_memo.add(key)
                    return None
                if not pending:
                    # 放飞顺序：阵位出发等级 departureLevel（0 最高）→ 弓侧优先
                    sequence = sorted(world.items(),
                                      key=lambda kv: (levels.get(kv[1].id, 0), -kv[1].pose.x))
                    wait = dict(world)
                    routes = []
                    for aid, site in sequence:
                        route = tow_route(aid, site.pose, launch_site.pose, snapshot(wait))
                        if route is None:
                            break
                        routes.append((aid, site, route))
                        wait.pop(aid)
                    else:
                        return [], routes, {aid: site.id for aid, site in world.items()}
                    chain_memo.add(key)
                    return None
                options = _free_stand_options(world, pending)
                branches = []
                for aid in sorted((item for item in pending if options[item]),
                                  key=lambda item: len(options[item])):
                    for target in options[aid][:3]:
                        route = tow_route(aid, world[aid].pose, target.pose, snapshot(world))
                        branches.append(('to-stand', aid, target, route,
                                         [p for p in pending if p != aid]))
                if not branches:
                    taken_ids = {world[other].id for other in world} | set(scene.deck_slot_ids)
                    occupants = [other for other in world
                                 if other not in pending
                                 and world[other].id in support_map.get(other, set())]
                    for owner in occupants[:4]:
                        spots = [item for item in waiting_slots
                                 if item.id not in taken_ids
                                 and item in scene.compatible_slots(owner)]
                        for spot in spots[:5]:
                            route = tow_route(owner, world[owner].pose, spot.pose,
                                              snapshot(world))
                            if route is None:
                                continue
                            branches.append(('aside', owner, spot, route, list(pending)))
                branches = _reorder_by_policy(branches, world, pending, depth)
                jitter = os.environ.get('STATIC_CHAIN_JITTER')
                if jitter and branch_policy is None:
                    import random
                    random.Random(
                        f'{jitter}:{depth}:{len(pending)}:{len(branches)}'
                    ).shuffle(branches)
                try:
                    branch_cap = int(os.environ.get('STATIC_CHAIN_BRANCH_CAP', '8'))
                except ValueError as error:
                    raise ValueError('STATIC_CHAIN_BRANCH_CAP 必须是正整数') from error
                if branch_cap < 1:
                    raise ValueError('STATIC_CHAIN_BRANCH_CAP 必须是正整数')
                for kind, aid, target, route, rest in branches[:branch_cap]:
                    saved = world[aid]
                    world[aid] = target
                    before = chain_nodes[0]
                    result = _chain_rec(world, rest, depth + 1)
                    if result is not None:
                        events, routes, finals = result
                        # 三方共识：delta=被选分支自身子树消耗（含其内部失败回溯，
                        # 不含本层已失败兄弟——它们已计入 before）
                        delta = chain_nodes[0] - before
                        return ([(kind, aid, saved, target, route, delta)] + events,
                                routes, finals)
                    world[aid] = saved
                chain_memo.add(key)
                return None

            def _reorder_by_policy(branches, world, pending, depth):
                """RL 分支评分排序；显式 RL 模式失败时不得伪装启发式。"""
                scorer = branch_policy
                if scorer is None or not branches:
                    return branches
                try:
                    from .rl.static_policy import candidate_features, global_features
                    rows = [candidate_features(kind, world[aid].pose.x, world[aid].pose.y,
                                               target.pose.x, target.pose.y,
                                               len(pending), depth, depth)
                            for kind, aid, target, _route, _rest in branches]
                    glob = global_features(len(pending), len(world), len(scene.slots),
                                           depth, depth, depth, 6 * len(fleet_ids) + 12)
                    order = _score_static_branches(scorer, rows, glob)
                    return [branches[i] for i in order]
                except Exception as error:
                    if require_branch_policy:
                        raise ValueError(f'静态链策略分支评分失败：{error}') from error
                    return branches

            found = _chain_rec(world, [aid for aid in fleet_ids if aid not in selfsup], 0)
            if found is None:
                raise ValueError('保障链搜索穷尽（含让位回溯）')
            chain, launch_routes, final_slots = found
            aside_count = sum(1 for kind, *_ in chain if kind == 'aside')
            emit(f'保障事件链：转场 {len(chain) - aside_count} 次、让位 {aside_count} 次'
                 f'（搜索节点 {chain_nodes[0]}）；{len(selfsup)} 架原地保障；'
                 f'放飞按阵位出发等级（departureLevel，弓侧优先）')

            # rho2 timeline replay --------------------------------------------------
            support_calendar = defaultdict(list)
            resource_calendar = defaultdict(list)
            mutex_calendar = defaultdict(list)
            site_busy = {}
            jobs, assignments = {}, {}

            def schedule_jobs(aid, site, begin_floor):
                plane = scene.aircraft_by_id[aid]
                busy = max(begin_floor, site_busy.get(site.id, 0.))
                starts, ends, chosen_ids = {}, {}, {}
                for task in _topological(plane, rules):
                    groups = rules.resources_for(task, site.id)
                    release_time = max([busy] + [ends[other] for other in rules.predecessors(task, plane.tasks)
                                                 if other in ends])
                    for pair in mutex_pairs:
                        if task in pair:
                            release_time = max([release_time] + [value for key, value in
                                                                 ((other, ends.get(other)) for other in pair if other != task)
                                                                 if value is not None])
                    duration = rules.duration(task, plane)
                    pick = None
                    for ids in (product(*groups) if groups else [()]):
                        if len(set(ids)) != len(ids):
                            continue
                        guard_keys = tuple(f'@mutex:{index}' for index, pair in enumerate(mutex_pairs)
                                           if task in pair) + ('@site',)
                        calendars = dict(resource_calendar)
                        for index, pair in enumerate(mutex_pairs):
                            calendars[f'@mutex:{index}'] = mutex_calendar[tuple(sorted(pair))]
                        calendars['@site'] = support_calendar[site.id]
                        slot = _earliest_calendar_slot(calendars, tuple(ids) + guard_keys,
                                                       release_time, duration)
                        if pick is None or slot < pick[0]:
                            pick = (slot, ids)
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
                site_busy[site.id] = max(ends.values()) if ends else busy
                jobs[aid], assignments[aid] = starts, chosen_ids
                return max(ends.values()) if ends else busy

            def schedule_wings(aid, site, job_end):
                starts = jobs[aid]
                stage = max(job_end, release)
                fold_end = stage + wing_minutes
                unfold_end = fold_end + wing_minutes
                l_wing.append(WingTask(aid, 'fold', stage, fold_end, site.pose, 'unfolded', 'folded',
                                       job_id='W_FOLD', task_id=_task_id(instances, aid, 'W_FOLD')))
                l_wing.append(WingTask(aid, 'unfold', fold_end, unfold_end, site.pose, 'folded', 'unfolded',
                                       job_id='W_UNFOLD', task_id=_task_id(instances, aid, 'W_UNFOLD')))
                starts['W_FOLD'], starts['W_UNFOLD'] = stage, fold_end
                return unfold_end

            service_ready = {}
            service_site = {}
            tow_times = {}
            for aid in fleet_ids:
                if aid in selfsup:
                    service_site[aid] = parking[aid]
                    job_end = schedule_jobs(aid, parking[aid], recovery_gate + 1. + GAP)
                    service_ready[aid] = schedule_wings(aid, parking[aid], job_end)
            for kind, aid, origin_site, target_site, route, _delta in chain:
                if kind == 'to-stand':
                    start, end = do_move(aid, 'relocate', route, max(l_clock[0], release),
                                         slot_node(target_site.id), origin=slot_node(origin_site.id))
                    tow_times[aid] = (start, end)
                    service_site[aid] = target_site
                    job_end = schedule_jobs(aid, target_site, end + 1.)
                    service_ready[aid] = schedule_wings(aid, target_site, job_end)
                else:
                    desired = max(l_clock[0], release, service_ready.get(aid, 0.))
                    do_move(aid, 'relocate_step', route, desired,
                            slot_node(target_site.id), origin=slot_node(origin_site.id))
            service_gate = max(service_ready.values())
            emit(f'全批保障完成 T2 = {service_gate:.2f} 分钟')

            # rho4 timeline -----------------------------------------------------------
            departure_clock = 0.
            for aid, site, route in launch_routes:
                starts = dict(jobs[aid])
                ends = {task: starts[task] + rules.duration(task, scene.aircraft_by_id[aid])
                        for task in starts}
                ready = max(ends.values())
                stage = max(ready, service_gate, departure_clock, release)
                _tow_start, tow_finish = do_move(aid, 'launch_tow', route, stage,
                                                 slot_node(launch_site.id), origin=slot_node(site.id))
                warm_start = tow_finish
                l_events[aid].append(EngineAction('warmup', warm_start, warm_start + 3., launch_site.id))
                roll_start = warm_start + 3.
                l_moves[f'launch:{aid}'] = PlannedMovement(
                    aid, 'launch', roll_start, roll_start, (launch_site.pose,), 0.,
                    ('launch', runway.id), runway.id, wing_form='unfolded',
                    motion_model='taxi_forward', engine_on=True)
                l_tracks[aid], l_fracs[aid] = build_takeoff_track(runway, step_m=10.)
                finish = roll_start + runway.launch_duration_min
                rel = tow_times.get(aid, (None, None))
                l_rows[aid] = AircraftSchedule(
                    aid, parking[aid].id, runway.id, l_rows[aid].recovery_start_min,
                    l_rows[aid].recovery_end_min, starts, ends, max(ends.values()),
                    roll_start, roll_start, roll_start, finish, finish,
                    launch_slot_id=launch_site.id,
                    relocation_start_min=rel[0], relocation_end_min=rel[1])
                departure_clock = finish + GAP
                emit(f'{aid}：{parking[aid].id} → {service_site[aid].id} → {launch_site.id}，'
                     f'{roll_start:.2f} 分钟离开放飞位')
            return dict(moves=l_moves, rows=l_rows, events=l_events, wing=l_wing,
                        tracks=l_tracks, fractions=l_fracs, mobile=l_mobile,
                        attachments=l_attach, tugs=l_tugs, clock=l_clock[0],
                        parking=parking, service_site=service_site,
                        assignments=assignments, final_slots=final_slots,
                        chain=[(kind, aid, origin_site.id, target_site.id, _delta)
                               for kind, aid, origin_site, target_site, _route, _delta in chain],
                        chain_nodes=chain_nodes[0])

        bundle = dfs_parking(0, {}, {}, dict(planned))
        if bundle is None:
            return fail(f'停放回溯预算内未找到可行链（评估布局 {chain_attempts[0]} 个）')
        trace_path = os.environ.get('STATIC_CHAIN_TRACE')
        if trace_path:
            with open(trace_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(dict(
                    parking={a: s.id for a, s in bundle['parking'].items()},
                    chain=[list(item) for item in bundle['chain']],
                    nodes=bundle['chain_nodes']), ensure_ascii=False) + '\n')
        moves.update(bundle['moves'])
        rows.update(bundle['rows'])
        events.update(bundle['events'])
        wing.extend(bundle['wing'])
        tracks.update(bundle['tracks'])
        fractions.update(bundle['fractions'])
        mobile_tracks.extend(bundle['mobile'])
        attachments.extend(bundle['attachments'])
        tug_state.clear()
        tug_state.update(bundle['tugs'])
        movement_clock[0] = bundle['clock']
        parking = bundle['parking']
        service_site = bundle['service_site']
        assignments = bundle['assignments']
        final_slots = bundle['final_slots']
    except (ValueError, _OutOfTime) as exc:
        return fail(str(exc))

    finish = max(row.finish_min for row in rows.values())
    allocation = _allocation(scene, {aid: site.id for aid, site in parking.items()}, rows, {}, started,
                             solver_name=solver_name)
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
            final_slots=dict(final_slots),
            departure_order_basis='slot departureLevel asc, bow-first tie-break',
            branch_ordering=('learned_static_chain_policy'
                             if branch_policy is not None else 'archive_heuristic'),
            branch_policy_checkpoint=(getattr(branch_policy, 'checkpoint_metadata', None)
                                      if branch_policy is not None else None),
            route_catalog_cache=catalog_cache,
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
            import re as _re
            _m = _re.search(r'at ([0-9.]+) min', str(clearance.violations[0]))
            stamp = float(_m.group(1)) if _m else 0.
            print(f'[clearance@{stamp}] {clearance.violations[0]}', flush=True)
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
    t1 = release_min(scene)
    # F1 fixed arrivals
    arrivals = sorted((plane.arrival_time_min, plane.id) for plane in scene.fleet)
    base, interval = arrivals[0][0], scene.recovery_interval_min
    for index, (arrival, aid) in enumerate(arrivals):
        if abs(arrival - (base + index * interval)) > 1e-7:
            issues.append(f'{aid}: 到达时刻不满足固定到达过程')
        row = rows.get(aid)
        if row is None or row.recovery_start_min < arrival - 1e-7:
            issues.append(f'{aid}: 回收早于给定到达时刻')
    # F2 restricted region while the last aircraft has not yet appeared
    region = restricted_region(scene, spec)
    exempt = bool(spec.get('recovery_rollout_exempt', True))
    for aid, row in rows.items():
        if row.recovery_end_min >= t1 - 1e-7:
            continue
        inbound = plan.movements.get(f'recovery:{aid}')
        if inbound is None:
            issues.append(f'{aid}: 缺少回收轨迹，无法核对禁区')
            continue
        shape = aircraft_polygon(scene.aircraft_type(aid), inbound.poses[-1], form='unfolded')
        if region is not None and region.intersects(shape):
            issues.append(f'{aid}: 在 L 解除前把飞机停入禁区')
        for move in plan.movements.values():
            if move.aircraft_id != aid or move.kind in ('recovery', 'landing') or move.start_min >= t1 - 1e-7:
                continue
            swept = swept_outline((move.poses[0], move.wing_form), (move.poses[-1], move.wing_form),
                                 lambda pose, form: aircraft_polygon(scene.aircraft_type(aid), pose, form=form))
            if region is not None and swept is not None and region.intersects(swept):
                issues.append(f'{aid}/{move.kind}: L 解除前轨迹进入禁区')
    del exempt
    # F6 cross-aircraft global mutex
    jobs = [(aid, job, row.task_starts[job], row.task_ends[job]) for aid, row in rows.items()
            for job in row.task_starts if job in row.task_ends]
    pairs = {tuple(pair) for pair in spec.get('global_mutex') or ()}
    mutex_conflicts = []
    for index, (aid, job, start, end) in enumerate(jobs):
        for other, other_job, other_start, other_end in jobs[index + 1:]:
            if tuple(sorted((job, other_job))) in pairs and max(start, other_start) < min(end, other_end) - 1e-7:
                mutex_conflicts.append([f'{aid}/{job}', f'{other}/{other_job}'])
    if mutex_conflicts:
        issues.append(f'{len(mutex_conflicts)} 对跨机互斥工序重叠')
    # F4 service gate and departure order measured at leaving the launch position
    t2 = max([t1] + [end for _, _, _, end in jobs])
    order = [aid for aid, _ in sorted(((aid, row.launch_start_min) for aid, row in rows.items()),
                                      key=lambda item: item[1])]
    # 出发顺序口径（2026-11-23 用户确认）：由阵位出发等级 departureLevel 决定
    #（0 最高，同级的弓侧优先），不再比对输入放飞顺序。
    levels = _departure_levels(scene)
    final_slots = ((plan.batch_context.get('static_schedule_v1') or {}).get('final_slots')) or {}
    def _departure_key(aid):
        sid = final_slots.get(aid) or rows[aid].slot_id
        site = scene.slot_by_id.get(sid)
        return (levels.get(sid, 0), -(site.pose.x if site is not None else 0.))
    expected = sorted(rows, key=_departure_key)
    if len(order) == len(expected) and order != expected:
        issues.append('离开放飞位的顺序与阵位出发等级（departureLevel，弓侧优先）不一致')
    offsets = [row.launch_start_min for row in rows.values()]
    if offsets and min(offsets) < t2 - 1e-7:
        issues.append('首个放飞动作早于全批保障完成门 T2')
    delta = [row.launch_start_min for row in rows.values()]
    cmax = max(delta) - min(row.recovery_start_min for row in rows.values()) if delta else None
    return dict(status='FAIL' if issues else 'PASS', issues=issues,
                release_min=t1, service_gate_min=t2,
                departure_order=list(order), expected_order=list(expected),
                launch_position_offsets_min={aid: row.launch_start_min for aid, row in rows.items()},
                cmax_min=cmax, metric='last aircraft leaving the launch position',
                mutex_conflicts=mutex_conflicts,
                restricted_left_of_x_m=spec.get('restricted_left_of_x_m'),
                restricted_areas=len(spec.get('restricted_areas_m') or ()))







































