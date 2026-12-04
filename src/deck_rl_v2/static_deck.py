"""Shared static geometry/cache helpers and the static_deck_v1 entry point.

New solves use the optional-wing event search in static_optional. Historical
plans retain their original audit semantics; their T1, L release and Cmax
definitions must not be substituted for the new execution contract.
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
from shapely.errors import ShapelyError
from shapely.ops import unary_union
from shapely.prepared import prep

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
from .path_network import PathNetwork, PathResult, _PreparedObstacleCache, build_takeoff_track, runway_node, slot_node
from .pipeline import ScenarioReport, audit_plan
from .recovery_parking import FREE_RECOVERY_ROLE
from .scenario import SlotV2
from deck_rl.domain import Pose

HEURISTIC_METHOD = 'static_deck_v1'
RL_METHOD = 'static_deck_rl_v1'
PARKING_MANOEUVER_M = 4.0
EPS = 1e-7
CHAIN_LEAF_BUDGET = 40
STATIC_DECK_CATALOG_CACHE_VERSION = 2
_POLICY_MODEL = None
_OUTLINE_CACHE = {}


def _buffered_outline(scene, kind, pose, form, radius, *, stats=None):
    """Cache a buffered footprint without mixing different aircraft geometry."""
    definition = scene.aircraft_types[kind]
    key = (
        definition,
        pose.x,
        pose.y,
        pose.heading_deg,
        form,
        radius,
    )
    shape = _OUTLINE_CACHE.get(key)
    if stats is not None:
        stats['outline_misses' if shape is None else 'outline_hits'] += 1
    if shape is None:
        shape = aircraft_polygon(definition, pose, form=form).buffer(radius)
        if len(_OUTLINE_CACHE) >= 30000:
            _OUTLINE_CACHE.clear()
        _OUTLINE_CACHE[key] = shape
    return shape


_INSCRIBED = {}
_ERODED = {}


def _inscribed_radius(definition, form):
    """A reference-centred disk contained in this aircraft at every heading."""
    key = definition, form
    if key not in _INSCRIBED:
        from shapely.geometry import Point
        polygon = aircraft_polygon(definition, Pose(0., 0., 0.), form=form)
        minx, miny, maxx, maxy = polygon.bounds
        # Geometry rotates supplied outlines about their bounding-box centre.
        # Off-centre definitions need a separate invariant disk proof.
        if abs(minx + maxx) > 1e-7 or abs(miny + maxy) > 1e-7:
            _INSCRIBED[key] = 0.
        else:
            centre = Point(0., 0.)
            low, high = 0., min(maxx-minx, maxy-miny)*.5
            for _ in range(40):
                middle = (low + high)*.5
                if polygon.covers(centre.buffer(middle, quad_segs=64)):
                    low = middle
                else:
                    high = middle
            # Subtract enough to enclose the true disk, rather than just its
            # inscribed 256-edge polygon; keep a numerical geometry margin too.
            _INSCRIBED[key] = max(0., low*math.cos(math.pi/256.) - 1e-3)
    return _INSCRIBED[key]


def _disk_connected(network, definition, start, goal, shapes, form='unfolded'):
    """A disconnected reference-disk free space is a necessary tow failure.

    A connected/uncertain result still needs the complete path checks. This is
    a spatial precheck, never a replacement for dynamic execution or audit.
    """
    try:
        radius = _inscribed_radius(definition, form)
        if radius <= 0.:
            return True
        base = network._allowed.context
        entry = _ERODED.get(id(base))
        if entry is None or entry[0] is not base or entry[1] != radius:
            entry = base, radius, base.buffer(-radius)
            _ERODED[id(base)] = entry
        free = entry[2].difference(unary_union(shapes).buffer(radius))
        if free.is_empty:
            return False
        if free.geom_type != 'MultiPolygon':
            return True
        from shapely.geometry import Point
        home = target = None
        for index, part in enumerate(free.geoms):
            if home is None and part.covers(Point(start.x, start.y)):
                home = index
            if target is None and part.covers(Point(goal.x, goal.y)):
                target = index
        return home is not None and home == target
    except ShapelyError:
        return True


_WORKER = {}


def _available_memory_bytes():
    if os.name == 'nt':
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        *[(name, ctypes.c_ulonglong) for name in (
                            'total', 'available', 'total_page', 'available_page',
                            'total_virtual', 'available_virtual', 'extended_virtual')]]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        return status.available if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError):
        return None  # Some platforms do not expose available physical pages.


def _worker_count(fleet_size=None):
    """Choose a bounded pool size without overriding an explicit setting.

    Static path queries are CPU-bound and each child owns its geometry state.
    Keep a small reserve for the coordinator/OS, then cap the pool at the
    largest useful tier for the fleet.  ``STATIC_DECK_WORKERS`` remains an
    explicit escape hatch for reproducible runs and constrained hosts.
    """
    raw = os.environ.get('STATIC_DECK_WORKERS')
    if raw is not None:
        try:
            count = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError('STATIC_DECK_WORKERS 必须是正整数') from exc
        if count < 1:
            raise ValueError('STATIC_DECK_WORKERS 必须是正整数')
        return count

    cpu_count = os.cpu_count() or 1
    available_cores = max(1, cpu_count - 2)
    if fleet_size is None:
        target = 8
    elif fleet_size <= 20:
        target = 8
    else:
        target = 16
    available_memory = _available_memory_bytes()
    # Budget 500 MiB per child and retain 20% headroom; explicit runs keep
    # their requested size for reproducible measurements.
    memory_limit = (target if available_memory is None else
                    max(1, int(available_memory / (500 * 1024**2 * 1.2))))
    return min(target, available_cores, memory_limit)


def _worker_init(network_scene, scene, seed, deadline, iterations):
    """Bind context; build failures are returned by tasks, not initializer loops."""
    _WORKER.clear()
    _WORKER.update(network_scene=network_scene, scene=scene, seed=seed,
                   deadline=deadline, iterations=iterations, tow=None, obstacles={}, sweep_caches={})


def _query_obstacles(scene, aid, world, cache, *, stats=None):
    # A generation can contain different DFS worlds; bind every occupied pose and wing form.
    key = frozenset((other, pose, form) for other, (pose, form) in world.items() if other != aid)
    if key in cache:
        if stats is not None:
            stats['obstacle_set_hits'] += 1
        return cache[key]
    raw = tuple(_buffered_outline(scene, scene.aircraft_type(other).name, pose, form, 0., stats=stats)
                for other, (pose, form) in world.items() if other != aid) + (island_polygon(scene),)
    buffered = tuple(shape.buffer(scene.clearance_m + .15) for shape in raw)
    prepared = _PreparedObstacleCache()
    prepared.extend(prep(shape) for shape in buffered)
    if len(cache) >= 128:
        cache.clear()
    cache[key] = raw, buffered, prepared
    if stats is not None:
        stats['obstacle_set_misses'] += 1
    return cache[key]


def _query_observation_counts(observation):
    """Numeric-only counters from explicit producer evidence, never from None."""
    observation = observation if isinstance(observation, dict) else {}
    outcome = observation.get('outcome', 'unknown')
    if outcome not in {'path_found', 'iterations_exhausted', 'local_timeout',
                       'precheck_disconnected', 'proven_unreachable', 'global_deadline', 'unknown'}:
        outcome = 'unknown'
    counts = {'query_outcome_' + outcome: 1}
    origin = observation.get('origin')
    if isinstance(origin, str) and origin:
        counts['query_origin_' + origin] = 1
    return counts


def _worker_plan(task):
    """Evaluate exactly one frozen geometry query with actual wing forms."""
    import copy
    from functools import lru_cache
    from .batch_solver import _tow_networks
    from .paper_ppo_rrt import CurveRRT
    if time.perf_counter() >= _WORKER['deadline']:
        raise TimeoutError('静态调度路径预算已用完')
    query_deadline = min(_WORKER['deadline'], task[6]) if len(task) > 6 else _WORKER['deadline']
    if time.perf_counter() >= query_deadline:
        return None, 'timeout', {'query_timeouts': 1,
            **_query_observation_counts(dict(outcome='local_timeout', origin='worker_queue_deadline'))}
    if _WORKER['tow'] is None:
        _WORKER['tow'] = _tow_networks(_WORKER['network_scene'], with_edges=False)
    if len(task) > 7:
        query_deadline = min(query_deadline, time.perf_counter() + task[7])
    scene, tow = _WORKER['scene'], _WORKER['tow']
    aid, start, goal, world, form = task[:5]
    guide = task[5] if len(task) > 5 else ()
    definition = scene.aircraft_type(aid)
    _, shapes, prepared = _query_obstacles(scene, aid, world, _WORKER['obstacles'])
    network = copy.copy(tow[definition.name])
    network.wings = form
    network._cached_static_connector = lru_cache(maxsize=2048)(network._static_connector)
    stats = Counter()
    before = time.perf_counter()
    hopeless = (os.environ.get('STATIC_PRECHECK_OFF', '0') != '1'
                and not _disk_connected(network, definition, start, goal, shapes, form))
    stats['precheck_microseconds'] += round((time.perf_counter()-before)*1e6)
    if hopeless and os.environ.get('STATIC_PRECHECK_AUDIT', '0') != '1':
        stats.update(_query_observation_counts(dict(outcome='precheck_disconnected',
                                                   origin='worker_precheck')))
        return None, 'precheck', dict(stats)
    planner = None
    before = time.perf_counter()
    stats['query_compute_allowance_seconds'] = max(0.,query_deadline-before)
    try:
        planner = CurveRRT(network, task[8] if len(task) > 8 else _WORKER['seed'],
                           stats, iterations=_WORKER['iterations'])
        planner.sweep_cache = _WORKER['sweep_caches'].setdefault(
            (definition, form), planner.sweep_cache)
        planner.sweep_cache.stats = stats
        planner.last_query_observation = None
        planner.observation_global_deadline = _WORKER['deadline']
        route = planner.plan_between(
            start, goal, obstacles=shapes, guide=guide, deadline=query_deadline,
            _prepared_obstacles=prepared)
    except TimeoutError:
        if time.perf_counter() >= _WORKER['deadline']:
            raise
        route = None
    finally:
        stats['path_microseconds'] += round((time.perf_counter()-before)*1e6)
    if time.perf_counter() >= _WORKER['deadline']:
        raise TimeoutError('静态调度路径预算已用完')
    if time.perf_counter() >= query_deadline:
        stats['query_timeouts'] += 1
        stats.update(_query_observation_counts(dict(outcome='local_timeout',
                                                   origin='worker_query_deadline')))
        return None, 'timeout', dict(stats)
    stats.update(_query_observation_counts(getattr(planner, 'last_query_observation', None)))
    return route, 'violation' if hopeless and route is not None else 'planned', dict(stats)


def _catalog_cache_identity(scene):
    """Stable content identity for the static route catalogue."""
    source_payload = scene.metadata.get('layout_input', {}).get('source_payload', {})
    execution = asdict(scene) if hasattr(scene, '__dataclass_fields__') else vars(scene)
    import copy
    execution = copy.deepcopy(execution)
    execution.get('metadata', {}).get('layout_input', {}).pop('source_path', None)
    execution.get('metadata', {}).pop('saved_replay', None)
    # Task membership is unordered; _topological independently orders ready
    # jobs. The parser's set iteration must not randomize cross-process keys.
    for aircraft in execution.get('fleet', ()):
        aircraft['tasks'] = sorted(aircraft['tasks'])
    encoded = json.dumps(
        {
            'cache_version': STATIC_DECK_CATALOG_CACHE_VERSION,
            'source_payload': source_payload,
            'execution': execution,
            'catalog_parameters': {'heading_step_deg': 30, 'network_edge_m': 120,
                                   'contract': 'static-deck-optional-wings/2'},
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
    result = PathResult(
        node_ids=tuple(str(item) for item in payload['node_ids']),
        poses=tuple(Pose(float(x), float(y), float(heading))
                    for x, y, heading in payload['poses']),
        length_m=float(payload['length_m']),
        duration_min=float(payload['duration_min']),
        direct=bool(payload.get('direct', False)),
    )
    numbers = [result.length_m, result.duration_min,
               *(v for p in result.poses for v in (p.x, p.y, p.heading_deg))]
    if not result.poses or not all(math.isfinite(v) for v in numbers) or min(result.length_m, result.duration_min) < 0:
        raise ValueError('Invalid cached trajectory')
    return result


def _load_catalog_cache(path, identity):
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if (payload.get('schema') != 'static-deck-route-catalog/2'
                or payload.get('identity') != identity):
            return None
        catalog = {}
        entries_bytes = json.dumps(payload['entries'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
        if hashlib.sha256(entries_bytes).hexdigest() != payload.get('entries_sha256'):
            return None
        for item in payload['entries']:
            key = tuple(item['key'])
            if (len(key) not in (3, 4) or key in catalog or not all(isinstance(v,str) for v in key[:3])
                    or (len(key)==4 and (not isinstance(key[3],(int,float)) or not math.isfinite(key[3])))):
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
        'schema': 'static-deck-route-catalog/2',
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
    payload['entries_sha256'] = hashlib.sha256(json.dumps(
        payload['entries'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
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


def _cached_route_catalog(scene, taxi_networks, tow_networks, *, build_missing=True):
    began = time.perf_counter()
    identity = _catalog_cache_identity(scene)
    path = _catalog_cache_path(identity)
    refresh = os.environ.get('STATIC_DECK_CACHE_REFRESH', '0')
    if refresh not in {'0','1'}:
        raise ValueError('STATIC_DECK_CACHE_REFRESH 必须为 0 或 1')
    existed = path.exists()
    catalog = _load_catalog_cache(path, identity) if existed and refresh=='0' else None
    if catalog is not None:
        return catalog, {'hit': True, 'identity': identity, 'path': str(path),
                         'seconds':time.perf_counter()-began, 'entries':len(catalog)}
    if not build_missing:
        return {}, {'hit':False, 'identity':identity, 'path':str(path), 'entries':0,
                    'seconds':time.perf_counter()-began, 'deferred_to_exact_queries':True,
                    'rebuild_reason':'explicit_refresh' if refresh=='1' else
                        'invalid_schema_identity_or_structure' if existed else 'missing'}
    catalog = _route_catalog(
        scene, taxi_networks, tow_networks, progress=lambda _: None
    )[0]
    stored = _store_catalog_cache(path, identity, catalog)
    return catalog, {
        'hit': False,
        'stored': stored,
        'identity': identity,
        'path': str(path),
        'seconds': time.perf_counter()-began,
        'entries':len(catalog),
        'rebuild_reason':'explicit_refresh' if refresh=='1' else 'invalid_schema_identity_or_structure' if existed else 'missing',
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


def _unavailable_site_ids(scene):
    """Honor source declarations, compiled metadata and unavailable slot roles."""
    selected = scene.metadata.get('layout_input', {})
    declared = selected.get('unavailable_site_ids', ())
    source = selected.get('source_payload', {}).get('unAaliSiteID', ())
    return set(source) | set(declared) | {site.id for site in scene.slots if 'unavailable' in site.roles}


def _service_sites(scene, plane):
    """Sites able to host every mandatory support job of this aircraft."""
    rules = scene.task_rules
    options = []
    for site in scene.slots:
        if (site.id in _unavailable_site_ids(scene) or 'support_slot' not in site.roles
                or site.id not in {s.id for s in scene.compatible_slots(plane.id)}):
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
                      require_branch_policy=False, observer=None):
    from .static_optional import solve
    return solve(scene, _policy, source, started, budget, seed, emit,
                 require_branch_policy=require_branch_policy, observer=observer)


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
    from .static_contract import optional, audit_optional
    if optional(plan):
        return audit_optional(plan)
    scene = plan.scenario
    spec = profile(scene)
    if spec is None:
        return dict(status='NOT_APPLIED', issues=[])
    rows = plan.schedule.schedules
    issues = []
    selected = scene.metadata.get('layout_input', {})
    if ('source_payload' in selected and set(selected.get('unavailable_site_ids', ()))
            != set(selected['source_payload'].get('unAaliSiteID', ()))):
        issues.append('unavailable_site_ids: 不可用阵位与来源不一致')
    unavailable = _unavailable_site_ids(scene)
    for aid, row in rows.items():
        if row.slot_id in unavailable or row.launch_slot_id in unavailable:
            issues.append(f'{aid}: 停放/起飞使用不可用阵位（unAaliSiteID）')
    for move in plan.movements.values():
        if move.node_ids and any(node.removeprefix('slot:') in unavailable
                                 for node in (move.node_ids[0], move.node_ids[-1])):
            issues.append(f'{move.aircraft_id}/{move.kind}: 实际移动使用不可用阵位（unAaliSiteID）')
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
    from .batch_audit import launch_stands
    final_slots = launch_stands(plan)
    declared = ((plan.batch_context.get('static_schedule_v1') or {}).get('final_slots')) or {}
    if set(final_slots) != set(rows) or final_slots != declared:
        issues.append('final_slots 声明与实际离场牵引起点不一致')
    def _departure_key(aid):
        sid = final_slots.get(aid)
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







































