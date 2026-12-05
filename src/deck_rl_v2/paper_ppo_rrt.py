"""Frozen masked PPO with curve-RRT reconstruction for batch cases."""

from collections import Counter
from copy import copy
from itertools import product
import json
import math
import random
from importlib.resources import files
import time

import numpy as np

from deck_rl.domain import Pose
from deck_rl_v2.basedata_audit import audit_basedata_plan
from deck_rl_v2.batch_rl import (BatchRollout, _earliest_calendar_slot, _service,
                                  _within_availability_window)
from deck_rl_v2.batch_solver import _allocation, _construct, _launch_order, _networks, _route_catalog, _sweep, _SweepCache
from deck_rl_v2.batch_visits import HOP
from deck_rl_v2.clearance import build_clearance_report
from deck_rl_v2.geometry import aircraft_polygon
from deck_rl_v2.algorithms import algorithm_entry, UnsupportedAlgorithmError
from deck_rl_v2.ground_actions import (audit_ground_engine_states, audit_rear_sweeps,
                                       declared_warm_sites,
                                       insert_ground_engine_events, rear_clearance)
from deck_rl_v2.mission import PlanBuildFailure, diagnostic_plan
from deck_rl_v2.path_network import PathResult, _PreparedObstacleCache
from deck_rl_v2.pipeline import ScenarioReport, audit_plan
from deck_rl_v2.recovery_parking import continuous_free_recovery, is_free_recovery_site, sample_continuous_free_recovery


METHOD = 'masked_ppo_curve_rrt'
STAGES = ('recovery', 'transfer', 'service', 'departure')
# Longest sampled part of a tree edge; the rest of a connector is never checked.
EXTENSION_METRES = 7.
# A failed tree this small is replayed from its goal connections alone.
POCKET_NODES = 16


def __getattr__(name):
    # The torch-based policy now lives in ppo_policy; keep its old location working.
    if name == 'MaskedPPO':
        from .ppo_policy import MaskedPPO
        return MaskedPPO
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class CurveRRT:
    """Grow a pose tree with checked curve edges and exact goal connections."""

    def __init__(self, network, seed, stats, iterations=160):
        self.launch_network = network
        # Only RRT certifies the body between samples. Leave ordinary graph
        # sampling unchanged and retain dense checks for attached tractor bodies.
        if getattr(network, 'tow_radius_m', 0.0) == 0.0:
            network = copy(network)
            network.adaptive_sampling = True
            from functools import lru_cache
            network._cached_static_connector = lru_cache(maxsize=2048)(network._static_connector)
        self.network, self.seed, self.stats, self.iterations = network, seed, stats, iterations
        self.last_query_observation = None
        self.observation_global_deadline = None
        self.sweep_cache = _SweepCache(stats)

    def _validator(self, obstacles, prepared_obstacles, extra_clear, check_deadline, rejected_connections,
                   _edge_reach=None, _edge_origin=None):
        """Return ``valid(curve, key)`` and ``rear_clear(poses)`` for this query's frozen world.

        With ``_edge_reach`` the farthest examined pose of any tree edge, measured
        from ``_edge_origin``, is kept in ``_edge_reach[0]``.
        """
        net, stats = self.network, self.stats
        scene, kind = net.scenario, net.aircraft_type.name

        def rear_clear(poses):
            began = time.perf_counter()
            try:
                return extra_clear(poses)
            finally:
                elapsed = round((time.perf_counter()-began)*1e6)
                stats['collision_extra_checks'] += 1
                stats['collision_extra_microseconds'] += elapsed
                stats['collision_checks'] += 1
                stats['collision_microseconds'] += elapsed

        def valid(curve, connection_key):
            check_deadline()
            sample_type, sample_wings = net.aircraft_type, net.wings
            stats['curve_sample_poses'] += len(curve.poses)
            stats['curve_fixed_sample_poses'] += 1 + sum(
                max(1, math.ceil(abs(segment.length) / net._sample_step_m))
                for segment in curve.segments if abs(segment.length) > 1e-15)
            footprints = []
            clear = net._curve_ok(curve, obstacles, collision_stats=stats,
                                  _footprints=footprints, _prepared_obstacles=prepared_obstacles)
            if _edge_reach is not None and connection_key[2]:
                # An edge is examined only up to its first blocked pose.
                last = len(curve.poses)-1 if clear else min(len(footprints), len(curve.poses)-1)
                origin = connection_key[0]
                _edge_reach[0] = max(_edge_reach[0], math.hypot(origin.x-_edge_origin.x, origin.y-_edge_origin.y)
                                     + curve.sample_distances_m[last])
            if not clear:
                if len(rejected_connections) >= 2048:
                    rejected_connections.clear()
                rejected_connections.add(connection_key)
                return False
            check_deadline()
            if extra_clear is not None and not rear_clear(curve.poses):
                return False
            check_deadline()
            if len(curve.poses) == 1:
                return True
            began = time.perf_counter()
            try:
                shapes = (footprints if sample_type is scene.aircraft_types[kind]
                          and sample_wings == net.wings else None)
                nearby = obstacles
                if shapes:
                    from shapely.geometry import box
                    # A pose cleared in the open left no footprint; its bounds are still exact.
                    bounds = [shape.bounds if shape is not None else net._footprint_bounds(pose)
                              for shape, pose in zip(shapes, curve.poses)]
                    outline = aircraft_polygon(net.aircraft_type, Pose(0., 0., 0.), form=net.wings)
                    x0, y0, x1, y1 = outline.bounds
                    center = ((x0+x1)*.5, (y0+y1)*.5)
                    radius = math.hypot(*center) + max(
                        math.hypot(x-center[0], y-center[1]) for x, y in outline.exterior.coords)
                    angle = max(abs((b.heading_deg-a.heading_deg+180.) % 360.-180.) * math.pi / 180.
                                for a, b in zip(curve.poses, curve.poses[1:]))
                    padding = radius * (1 - math.cos(angle * .5)) + 1e-6
                    envelope = (min(b[0] for b in bounds)-padding, min(b[1] for b in bounds)-padding,
                                max(b[2] for b in bounds)+padding, max(b[3] for b in bounds)+padding)
                    nearby = tuple(obstacle for obstacle, bound in zip(obstacles, prepared_obstacles.bounds)
                                   if not (bound[2] < envelope[0] or bound[0] > envelope[2]
                                           or bound[3] < envelope[1] or bound[1] > envelope[3]))
                    if not nearby and net._allowed.covers(box(*envelope)):
                        stats['sweep_aabb_certified'] += 1
                        return True
                    shapes = [shape if shape is not None else aircraft_polygon(net.aircraft_type, pose, form=net.wings)
                              for shape, pose in zip(shapes, curve.poses)]
                swept = _sweep(scene, kind, curve.poses, form=net.wings, margin=0.,
                               _shapes=shapes, _cache=self.sweep_cache)
                return net._allowed.covers(swept) and not any(obstacle.intersects(swept) for obstacle in nearby)
            finally:
                elapsed = round((time.perf_counter()-began)*1e6)
                stats['collision_sweep_checks'] += 1
                stats['collision_sweep_microseconds'] += elapsed
                stats['collision_checks'] += 1
                stats['collision_microseconds'] += elapsed

        return valid, rear_clear

    @staticmethod
    def _nearest(node_x, node_y, node_heading, sample):
        """Index of the node the search would extend toward ``sample``.

        The heading term is at most .03*180, so a node farther than that from
        the nearest one cannot take the original minimum.
        """
        sx, sy, sh = sample.x, sample.y, sample.heading_deg
        spans = [math.hypot(x - sx, y - sy) for x, y in zip(node_x, node_y)]
        bound = min(spans) + 5.4 + 1e-9
        parent, best = 0, math.inf
        for candidate, span in enumerate(spans):
            if span <= bound:
                key = span + .03*abs((node_heading[candidate]-sh+180)%360-180)
                if key < best:
                    parent, best = candidate, key
        return parent

    def pocket_blocked(self, start_pose, goal_pose, pocket, obstacles, prepared_obstacles, extra_clear):
        """Whether a replayed small failed tree still cannot reach this goal.

        Only the goal-biased samples of the seeded search depend on the goal, so
        the tree is reproduced whenever each of those extensions still fails and
        the aircraft near the start are unchanged. Its goal connections are then
        checked again.
        """
        valid, _ = self._validator(obstacles, prepared_obstacles, extra_clear, lambda: None, set())
        poses = (start_pose, *pocket['tips'])
        node_x = [pose.x for pose in poses]
        node_y = [pose.y for pose in poses]
        node_heading = [pose.heading_deg for pose in poses]
        growth, added, rejected = list(pocket.get('growth', ())), 1, set()
        for index in range(0, self.iterations, 5):
            while added < len(poses) and growth[added-1][0] < index:
                added += 1
            parent = self._nearest(node_x[:added], node_y[:added], node_heading[:added], goal_pose)
            key = poses[parent], goal_pose, True
            if key in rejected:
                continue
            try:
                curve = self.network._connector(poses[parent], goal_pose, EXTENSION_METRES)
            except ValueError as exc:
                if str(exc) != 'no numerically valid Reeds-Shepp path':
                    raise
                curve = None
            if curve is not None and curve.length_m > 1e-6 and valid(curve, key):
                return False
            rejected.add(key)
        for pose in poses:
            try:
                curve = self.network._connector(pose, goal_pose)
            except ValueError as exc:
                if str(exc) != 'no numerically valid Reeds-Shepp path':
                    raise
                continue
            if curve is not None and valid(curve, (pose, goal_pose, False)):
                return False
        return True

    def plan_between(self, start_pose, goal_pose, *, obstacles=(), guide=(), extra_clear=None, deadline=None,
                     _prepared_obstacles=None):
        # This side channel describes this call only; it never decides feasibility.
        observation = dict(outcome='unknown', origin='curve_rrt',
                           iteration_limit=self.iterations, iterations_started=0)
        self.last_query_observation = observation

        def observe_deadline(observed_at):
            total = getattr(self, 'observation_global_deadline', None)
            outcome = ('unknown' if total is None else
                       'global_deadline' if observed_at >= total else 'local_timeout')
            observation.update(outcome=outcome, origin='planner_deadline', timeout=True)

        def check_deadline():
            if deadline is not None and (observed_at := time.perf_counter()) >= deadline:
                observe_deadline(observed_at)
                raise TimeoutError('curve path deadline')

        net = self.network
        scene, kind = net.scenario, net.aircraft_type.name
        self.stats['calls'] += 1
        prepared_obstacles = _PreparedObstacleCache() if _prepared_obstacles is None else _prepared_obstacles
        rejected_connections = set()
        edge_reach = [0.]
        valid, rear_clear = self._validator(obstacles, prepared_obstacles, extra_clear, check_deadline,
                                            rejected_connections, edge_reach, start_pose)

        # Every accepted curve contains both endpoints, so an endpoint that is
        # blocked is the same UNKNOWN as an exhausted search, without the search.
        check_deadline()
        for endpoint in (start_pose, goal_pose):
            if not net._curve_ok(net._zero_curve(endpoint), obstacles, collision_stats=self.stats,
                                 _prepared_obstacles=prepared_obstacles):
                self.stats['endpoint_blocked'] += 1
                blocked = True
                break
            if extra_clear is not None and not rear_clear((endpoint,)):
                self.stats['endpoint_rear_blocked'] += 1
                blocked = True
                break
        else:
            blocked = False
        if blocked:
            observation.update(outcome='iterations_exhausted', origin='endpoint_blocked',
                               iterations_completed=0)
            self.stats['failed'] += 1
            return None

        def curve_between(left, right, truncate=None):
            check_deadline()
            try:
                return net._connector(left, right, truncate)
            except ValueError as exc:
                if str(exc) != 'no numerically valid Reeds-Shepp path':
                    raise
                self.stats['numerical_connector_rejections'] += 1
                return None

        def connector(left, right, *, extension=False):
            check_deadline()
            key = left, right, extension
            if key in rejected_connections:
                self.stats['rejected_connection_hits'] += 1
                return None
            # An extension keeps only its first EXTENSION_METRES, so the connector
            # never samples the rest of a longer curve.
            curve = curve_between(left, right, EXTENSION_METRES if extension else None)
            if (curve is not None and (not extension or curve.length_m > 1e-6)
                    and valid(curve, key)):
                return curve
            # Bind failed edges to this query's frozen geometry. An external
            # callback may change state, so its results must always be checked.
            if extra_clear is None:
                if len(rejected_connections) >= 2048:
                    rejected_connections.clear()
                rejected_connections.add(key)
            return None

        def build(edges, direct=False):
            check_deadline()
            poses = [start_pose]
            for edge in edges:
                poses.extend(edge.poses[1:])
            length = sum(edge.length_m for edge in edges)
            result = PathResult(('pose:start', 'pose:goal'), tuple(poses), length,
                                length / net.speed_mps / 60., direct=direct)
            observation.update(outcome='path_found',
                               origin='direct_connector' if direct else 'guide_or_tree')
            return result

        direct = connector(start_pose, goal_pose)
        if direct is not None:
            self.stats['direct'] += 1
            return build((direct,), direct=True)
        self.stats['tree_searches'] += 1
        nodes = [(start_pose, None, None)]
        depths = [0]
        node_x, node_y, node_heading = [start_pose.x], [start_pose.y], [start_pose.heading_deg]
        rng = random.Random(self.seed)
        xmin, xmax = min(p[0] for p in scene.deck_polygon), max(p[0] for p in scene.deck_polygon)
        ymin, ymax = min(p[1] for p in scene.deck_polygon), max(p[1] for p in scene.deck_polygon)

        def extend(parent, edge):
            tip = edge.poses[-1]
            nodes.append((tip, parent, edge))
            depths.append(depths[parent] + 1)
            node_x.append(tip.x)
            node_y.append(tip.y)
            node_heading.append(tip.heading_deg)
            self.stats['nodes'] += 1
            return len(nodes) - 1

        def complete(parent, tail):
            edges = [tail]
            while parent:
                _, parent, edge = nodes[parent]
                edges.append(edge)
            self.stats['tree_successes'] += 1
            return build(tuple(reversed(edges)))

        # Replay checkpoints are samples, not paths. Regenerate and recheck each
        # connector. Keep a dense pass for short reverse/forward cusps.
        for stride in (10, 3, 1):
            parent = 0
            for sample in guide[stride:-1:stride]:
                edge = connector(nodes[parent][0], sample)
                if edge is None:
                    break
                parent = extend(parent, edge)
            if parent:
                tail = connector(nodes[parent][0], goal_pose)
                if tail is not None:
                    return complete(parent, tail)
        hints = tuple(net.nodes.values())
        growth = []
        for index in range(self.iterations):
            check_deadline()
            observation['iterations_started'] = index + 1
            if index % 5 == 0:
                sample = goal_pose
            elif index < len(hints):
                sample = hints[index]
            else:
                sample = Pose(rng.uniform(xmin, xmax), rng.uniform(ymin, ymax), rng.uniform(0, 360))
            parent = self._nearest(node_x, node_y, node_heading, sample)
            curve = connector(nodes[parent][0], sample, extension=True)
            if curve is None:
                continue
            child = extend(parent, curve)
            growth.append((index, nodes[child][0]))
            tail = connector(nodes[child][0], goal_pose)
            if tail is not None:
                return complete(child, tail)
        observation.update(outcome='iterations_exhausted', origin='rrt_iterations',
                           iterations_completed=max(0, self.iterations))
        # Each edge is checked only over EXTENSION_METRES, so a small tree is
        # reproduced exactly whenever the aircraft around the start are unchanged.
        if not guide and len(nodes) <= POCKET_NODES:
            observation['root_pocket'] = dict(tips=[node[0] for node in nodes[1:]], depth=max(depths),
                                              reach=edge_reach[0], growth=tuple(growth))
        self.stats['failed'] += 1
        return None

    def plan_launch(self, *args, **kwargs):
        # The batch model starts aligned at the runway entry, yielding zero taxi.
        return self.launch_network.plan_launch(*args, **kwargs)


def reconstruct(scene, guide, policy, taxi, tow, seed, route_catalog=None):
    """Regenerate actual inbound, support transfers and outbound motion."""
    stats = Counter()
    taxi_rrt = {kind:CurveRRT(net, seed, stats) for kind, net in taxi.items()}
    tow_rrt = {kind:CurveRRT(net, seed, stats) for kind, net in tow.items()}
    parked = {}
    catalog, arrivals, transfers = {}, {}, []
    warm_sites = declared_warm_sites(scene)
    arrangements = {}
    static = [aircraft_polygon(scene.aircraft_types[a.type_name], scene.slot_by_id[a.slot_id].pose, form=a.wings)
              for a in scene.deck_aircraft]

    def obstacles(aid):
        return tuple(shape.buffer(scene.clearance_m+.1) for shape in
                     [*static, *(aircraft_polygon(scene.aircraft_type(other), pose, form='unfolded')
                                for other, pose in parked.items() if other != aid)])

    def replan(move):
        kind = scene.aircraft_by_id[move.aircraft_id].type_name
        return tow_rrt[kind].plan_between(move.poses[0], move.poses[-1], obstacles=obstacles(move.aircraft_id),
                                          guide=move.poses)

    for a in sorted(scene.fleet, key=lambda aircraft: aircraft.recovery_order):
        inbound = guide.movement(a.id, 'recovery_tow')
        path = replan(inbound)
        if path is None:
            raise ValueError(f'{a.id}: RRT recovery path failed')
        parked[a.id] = path.poses[-1]
        sid = guide.schedule.schedules[a.id].slot_id
        arrivals[a.id] = sid
        catalog[a.type_name,sid] = (path, None)
    for move in sorted((m for m in guide.movements.values() if m.kind == HOP), key=lambda m:m.start_min):
        path = replan(move)
        if path is None:
            raise ValueError(f'{move.aircraft_id}: RRT free-point transfer failed')
        left, right = [name.removeprefix('slot:') for name in move.node_ids]
        transfers.append((move.aircraft_id, left, right, 0., 0., path))
        parked[move.aircraft_id] = path.poses[-1]
    for aid in _launch_order(scene):
        move = guide.movement(aid, 'relocate')
        final_runway_id = guide.schedule.schedules[aid].runway_id
        site = move.node_ids[0].removeprefix('slot:')
        kind = scene.aircraft_by_id[aid].type_name
        warm_site = final_runway_id
        final_path = None
        if final_runway_id not in warm_sites:
            kind = scene.aircraft_by_id[aid].type_name
            choices = []
            for warm_id in sorted(warm_sites):
                warm_pose = scene.slot_by_id[warm_id].pose
                warm_guide = ((route_catalog or {}).get(
                    (kind, site, warm_id), (None, None))[1] if route_catalog else None)
                warm_path = engine_tow_rrt[kind].plan_between(
                    move.poses[0], warm_pose, obstacles=obstacles(aid),
                    guide=(warm_guide.poses if warm_guide else move.poses))
                if warm_path is None:
                    continue
                taxi_guide = ((route_catalog or {}).get(
                    (kind, warm_id, final_runway_id), (None, None))[1] if route_catalog else None)
                taxi_path = engine_taxi_rrt[kind].plan_between(
                    warm_pose, move.poses[-1], obstacles=obstacles(aid),
                    guide=(taxi_guide.poses if taxi_guide else ()))
                if taxi_path is None:
                    continue
                choices.append((warm_path.duration_min + taxi_path.duration_min,
                                warm_id, warm_path, taxi_path))
            if not choices:
                raise ValueError(f'{aid}: no warm-up stand has a certified path to {final_runway_id}')
            _, warm_site, path, final_path = min(choices, key=lambda item: item[:2])
        else:
            path = replan(move)
        if path is None:
            raise ValueError(f'{aid}: RRT departure failed')
        stored_inbound = catalog.get((kind,site), (PathResult((), (path.poses[0],), 0., 0.), None))[0]
        catalog[kind,site] = (stored_inbound, path)
        arrangements[aid] = dict(warmup_site=warm_site, runway_id=final_runway_id,
                                 taxi_path=final_path)
        parked.pop(aid)
    plan = _construct(scene, arrivals, taxi_rrt, tow_rrt, time.perf_counter(), catalog=catalog,
                      runway_assignment={aid:values['warmup_site'] for aid,values in arrangements.items()},
                      support_actions=transfers, solver_name=METHOD,
                      service_policy=lambda sites, gate: _service(scene, policy, sites, gate, [], False))
    if isinstance(plan, PlanBuildFailure):
        raise ValueError(plan.reason)
    extensions = {}
    for aid, values in arrangements.items():
        if values['taxi_path'] is None:
            continue
        warm_runway = next(item for item in scene.runways if item.id == values['warmup_site'])
        final_runway = next(item for item in scene.runways if item.id == values['runway_id'])
        extra = values['taxi_path'].duration_min + final_runway.launch_duration_min - warm_runway.launch_duration_min
        extensions[aid] = dict(warmup_site=values['warmup_site'], runway_id=values['runway_id'],
                               poses=values['taxi_path'].poses, length_m=values['taxi_path'].length_m,
                               node_ids=(f"slot:{values['warmup_site']}", f"runway:{values['runway_id']}"),
                               taxi_duration_min=values['taxi_path'].duration_min,
                               extra_duration_min=max(0., extra))
    return plan, dict(stats), extensions


def build_ppo_search(scene, *, seed, reference_parking=None, reference_free_poses=None,
                     departure_sites=None, progress=None):
    parking = dict(reference_parking or {})
    guides = reference_free_poses or {}
    if continuous_free_recovery(scene):
        scene = sample_continuous_free_recovery(scene, random.Random(seed), guide_poses=tuple(guides.values()))
        candidates = [slot for slot in scene.slots if is_free_recovery_site(slot)]
        for aid, (x, y, heading) in guides.items():
            if aid not in scene.aircraft_by_id or not candidates:
                continue
            nearest = min(candidates, key=lambda slot: math.hypot(slot.pose.x-x, slot.pose.y-y)
                          + .05*abs((slot.pose.heading_deg-heading+180)%360-180))
            parking[aid] = (nearest.id, nearest.pose.heading_deg)
        if progress:
            progress(f'连续自由回收：本轮生成 {len(candidates)} 个实时位姿候选')
    warm_sites = declared_warm_sites(scene)
    selected_departure_sites = set(warm_sites if departure_sites is None else departure_sites)
    if not selected_departure_sites <= warm_sites:
        raise ValueError('PPO departure candidates must be declared warm-up sites')
    if scene.metadata.get('basedata') and any(plane.launch_required for plane in scene.fleet) and not warm_sites:
        raise ValueError('地面发动机约束需要至少一个 bcanWarm=true 的声明阵位')
    taxi, tow = _networks(scene)
    space = BatchRollout(scene, taxi, tow, _route_catalog(scene, taxi, tow, progress=progress), parking,
                         departure_sites=selected_departure_sites,
                         reserved_parking_sites={runway.id for runway in scene.runways})
    if scene.metadata.get('basedata') and any(plane.launch_required for plane in scene.fleet):
        reserved = [rear_clearance(scene.aircraft_types[plane.type_name], runway.entry_pose)
                    for runway in scene.runways if runway.id in selected_departure_sites
                    for plane in scene.fleet]

        def feasible(key):
            return key[2] in selected_departure_sites and not any(space.shapes[key].intersects(shape)
                                                    for shape in reserved)

        space.fixed = {aid: [key for key in keys if feasible(key)]
                       for aid, keys in space.fixed.items()}
        space.domains = {aid: [key for key in keys if feasible(key)]
                         for aid, keys in space.domains.items()}
        space.compat = space._compatibility()
    return space


def _site_key(space, aircraft_id, site_id, runway_id):
    """Pick one physical catalogue record for a PPO-selected support site."""
    aircraft = space.scene.aircraft_by_id[aircraft_id]
    candidates = [key for key in space.catalog
                  if key[0] == aircraft.type_name and key[1] == site_id and key[2] == runway_id]
    if not candidates:
        raise ValueError(f'{aircraft_id}: no physical route catalogue entry for support site {site_id}')
    return min(candidates, key=lambda key: sum(path.duration_min for path in space.catalog[key]))


def _support_sites(scene, aircraft, task, *, blocked=()):
    """Return concrete support stations that can execute one pending task."""
    blocked = set(blocked)
    return [slot.id for slot in scene.slots
            if slot.id not in blocked and 'support_slot' in slot.roles
            and not is_free_recovery_site(slot)
            and scene.task_rules.supports((task,), slot.id)
            and aircraft.type_name in slot.supported_types]


def _choose_multisite_tasks(scene, space, selection, policy, *, explore, deadline):
    """Use PPO menus to choose the task-to-station visit chain.

    The policy makes the recovery layout choice first, then repeatedly ranks
    legal ``(ready task, support station)`` actions.  A final unfold is kept
    last because it denotes the completed support state; it returns to the
    selected recovery station when that station is suitable, which releases
    scarce resource sites for later aircraft rather than occupying them until
    batch departure.
    """
    rules = scene.task_rules
    order = sorted(scene.fleet, key=lambda aircraft: (aircraft.recovery_order, aircraft.id))
    recovery_sites = {aid: key[1] for aid, key in selection.items()}
    sequences, sites, transitions = {}, {}, []
    reserved_final = set()
    traces = []
    for aircraft in order:
        if time.perf_counter() >= deadline:
            raise ValueError('PPO multi-site task-site selection exhausted its time budget')
        aid = aircraft.id
        current = recovery_sites[aid]
        done, remaining = set(), set(aircraft.tasks)
        sequences[aid], sites[aid] = [], {}
        other_recovery = {site for other, site in recovery_sites.items() if other != aid}
        while remaining:
            ready = []
            for task in sorted(remaining):
                predecessors = set(rules.predecessors(task, aircraft.tasks))
                if task == 'W_UNFOLD':
                    # The work recipe itself stays intact; this is the
                    # physical-state gate for its resource-free final action.
                    predecessors.update(set(aircraft.tasks) - {'W_UNFOLD'})
                if predecessors <= done:
                    ready.append(task)
            if not ready:
                raise ValueError(f'{aid}: no ready task while building a multi-site PPO visit chain')
            menu, features = [], []
            for task in ready:
                candidates = _support_sites(scene, aircraft, task,
                                            blocked=other_recovery | reserved_final)
                if task == 'W_FOLD' and recovery_sites[aid] in candidates:
                    candidates = [recovery_sites[aid]]
                if task == 'W_UNFOLD' and recovery_sites[aid] in candidates:
                    candidates = [recovery_sites[aid]]
                if not candidates:
                    raise ValueError(f'{aid}/{task}: no support station remains after physical occupancy exclusions')
                for site_id in candidates:
                    left, right = scene.slot_by_id[current].pose, scene.slot_by_id[site_id].pose
                    distance = math.hypot(left.x-right.x, left.y-right.y)
                    downstream = sum(task in rules.predecessors(other, aircraft.tasks)
                                     for other in aircraft.tasks)
                    menu.append((task, site_id))
                    features.append([distance / 100., rules.duration(task, aircraft) / 30.,
                                     downstream / 3., len(rules.resources_for(task, site_id)),
                                     float(task == 'W_UNFOLD')])
            choice = int(policy.ranked('service', features, explore)[0])
            traces.append(policy.gradient('service', features, choice))
            task, site_id = menu[choice]
            sequences[aid].append(task)
            sites[aid][task] = site_id
            transitions.append((aid, task, current, site_id))
            current = site_id
            done.add(task)
            remaining.remove(task)
        reserved_final.add(current)
    return sequences, sites, transitions, [trace for trace in traces if trace is not None]


def _multisite_schedule(scene, space, selection, sequences, task_sites, *, seed, deadline):
    """Materialize PPO site choices into serial, resource-respecting events.

    This is deliberately a deterministic execution layer, not CP-SAT: it
    preserves PPO's recovery and station actions, chooses concrete fixed
    resource instances, then leaves path certification to CurveRRT and the
    common execution audit.
    """
    stats = Counter()
    rrt = {kind: CurveRRT(network, seed, stats) for kind, network in space.tow.items()}
    static = [aircraft_polygon(scene.aircraft_types[item.type_name], scene.slot_by_id[item.slot_id].pose,
                                form=item.wings).buffer(scene.clearance_m + .1)
              for item in scene.deck_aircraft]
    catalog, visit_catalogs = {}, {aircraft.id: {} for aircraft in scene.fleet}
    positions, current_keys = {}, {}
    recovery, recovery_clock = {}, 0.

    def obstacles(aid):
        return tuple([*static, *(aircraft_polygon(scene.aircraft_type(other), pose, form='unfolded')
                                  .buffer(scene.clearance_m + .1)
                                  for other, pose in positions.items() if other != aid)])

    # Rebuild each inbound leg through CurveRRT in the same order in which the
    # execution plan will acquire the recovery positions.
    for aircraft in sorted(scene.fleet, key=lambda item: (item.recovery_order, item.id)):
        if time.perf_counter() >= deadline:
            raise ValueError('PPO multi-site recovery reconstruction exhausted its time budget')
        aid, key = aircraft.id, selection[aircraft.id]
        inbound, outbound = space.catalog[key]
        path = rrt[aircraft.type_name].plan_between(inbound.poses[0], inbound.poses[-1],
                                                     obstacles=obstacles(aid), guide=inbound.poses)
        if path is None:
            raise ValueError(f'{aid}: CurveRRT could not reconstruct the selected recovery parking path')
        catalog[aircraft.type_name, key[1]] = (path, outbound)
        visit_catalogs[aid][aircraft.type_name, key[1]] = (path, outbound)
        current_keys[aid] = key
        positions[aid] = path.poses[-1]
        start = max(aircraft.arrival_time_min, recovery_clock)
        recovery[aid] = (start, start, start + path.duration_min)
        # Empty tractor approach and the preceding forward recovery segment are
        # bounded conservatively so later service windows never start early.
        recovery_clock = start + path.duration_min + 5.

    transport_gap = float(scene.metadata.get('layout_input', {}).get('stage_intervals_min', {})
                          .get('transport', 0.))
    clock = recovery_clock + 5.
    calendars, task_times, resource_choices = {}, {aircraft.id: {} for aircraft in scene.fleet}, {
        aircraft.id: {} for aircraft in scene.fleet}
    hops = []
    for aircraft in sorted(scene.fleet, key=lambda item: (item.recovery_order, item.id)):
        aid, current_key = aircraft.id, current_keys[aircraft.id]
        current_site = current_key[1]
        for task in sequences[aid]:
            if time.perf_counter() >= deadline:
                raise ValueError('PPO multi-site task scheduling exhausted its time budget')
            target_site = task_sites[aid][task]
            if target_site != current_site:
                target_key = _site_key(space, aid, target_site, current_key[2])
                target_pose = space.pose(target_key)
                path = rrt[aircraft.type_name].plan_between(
                    positions[aid], target_pose, obstacles=obstacles(aid),
                    guide=space.catalog[target_key][0].poses)
                if path is None:
                    raise ValueError(f'{aid}: CurveRRT could not transfer from {current_site} to {target_site}')
                hop_start, hop_end = clock, clock + path.duration_min
                hops.append((aid, current_site, target_site, hop_start, hop_end, path))
                positions[aid] = path.poses[-1]
                current_key, current_site = target_key, target_site
                catalog.setdefault((aircraft.type_name, target_site), space.catalog[target_key])
                visit_catalogs[aid][aircraft.type_name, target_site] = catalog[aircraft.type_name, target_site]
                # Leave room for the actual attached tractor's empty approach.
                clock = hop_end + max(2., transport_gap)
            duration = scene.task_rules.duration(task, aircraft)
            predecessors = set(scene.task_rules.predecessors(task, aircraft.tasks))
            if task == 'W_UNFOLD':
                predecessors.update(set(aircraft.tasks) - {'W_UNFOLD'})
            release = max([clock] + [task_times[aid][item][1] for item in predecessors])
            groups = scene.task_rules.resources_for(task, current_site)
            choices = []
            for ids in product(*groups):
                if len(ids) != len(set(ids)):
                    continue
                start = _earliest_calendar_slot(calendars, ids, release, duration)
                start = _within_availability_window(scene, aid, start, duration, site_id=current_site)
                if start is not None:
                    choices.append((start, tuple(ids)))
            if not choices:
                raise ValueError(f'{aid}/{task}: no resource/time-window-feasible station schedule')
            start, ids = min(choices, key=lambda value: (value[0], value[1]))
            end = start + duration
            task_times[aid][task] = (start, end)
            resource_choices[aid][task] = list(ids)
            for resource_id in ids:
                calendars.setdefault(resource_id, []).append((start, end))
            clock = end
        current_keys[aid] = current_key

    # Reconstruct final tow legs after PPO's task-site choices; process them in
    # the requested launch order so each later RRT sees the earlier aircraft
    # physically leave the deck.
    for aid in _launch_order(scene):
        if time.perf_counter() >= deadline:
            raise ValueError('PPO multi-site departure reconstruction exhausted its time budget')
        aircraft = scene.aircraft_by_id[aid]
        final_key = current_keys[aid]
        inbound, outbound = space.catalog[final_key]
        path = rrt[aircraft.type_name].plan_between(positions[aid], outbound.poses[-1],
                                                     obstacles=obstacles(aid), guide=outbound.poses)
        if path is None:
            raise ValueError(f'{aid}: CurveRRT could not reconstruct the selected departure path')
        catalog[aircraft.type_name, final_key[1]] = (catalog.get((aircraft.type_name, final_key[1]), (inbound, outbound))[0],
                                                      path)
        visit_catalogs[aid][aircraft.type_name, final_key[1]] = catalog[aircraft.type_name, final_key[1]]
        positions.pop(aid)

    timing = {
        'recovery': recovery,
        'tasks': task_times,
        'moves': {},
        'optimization': {
            'status': 'PPO_POLICY_TIMING', 'uses_cp_sat': False,
            'timing_engine': 'serial resource calendar constrained by PPO task-site actions',
        },
        'support_resources': resource_choices,
        'support_hops': hops,
        'visit_locations': task_sites,
        'visit_catalogs': visit_catalogs,
    }
    return catalog, timing, dict(stats)


def _solve_multisite_ppo(scene, space, policy, *, seed, deadline, explore=False):
    """Solve a multi-station batch without delegating choices to Cmax CP-SAT."""
    choice, recovery_trace, nodes = space.choose_recovery(policy, explore=explore, deadline=deadline,
                                                           max_nodes=12000)
    if choice is None:
        raise ValueError('PPO could not find a collision-compatible multi-site recovery layout')
    sequences, task_sites, transitions, service_trace = _choose_multisite_tasks(
        scene, space, choice, policy, explore=explore, deadline=deadline)
    catalog, timing, stats = _multisite_schedule(scene, space, choice, sequences, task_sites,
                                                  seed=seed, deadline=deadline)
    plan = _construct(scene, {aid: key[1] for aid, key in choice.items()}, space.taxi, space.tow,
                      time.perf_counter(), catalog=catalog, timing=timing,
                      runway_assignment={aid: key[2] for aid, key in choice.items()},
                      solver_name=METHOD)
    if isinstance(plan, PlanBuildFailure):
        raise ValueError(plan.reason)
    plan.batch_context['support_resource_assignments'] = timing['support_resources']
    detail = {
        'recovery_nodes': nodes,
        'recovery_assignment': {aid: key[1] for aid, key in choice.items()},
        'task_site_assignment': task_sites,
        'task_visit_order': sequences,
        'site_transitions': [dict(aircraftID=aid, taskID=task, fromSite=left, toSite=right)
                             for aid, task, left, right in transitions],
        'policy_actions': len(recovery_trace) + len(service_trace),
        'uses_cp_sat': False,
    }
    return plan, stats, detail, sorted(aid for aid, key in choice.items()
                                       if is_free_recovery_site(scene.slot_by_id[key[1]]))


def _apply_ground_engine_constraints(scene, base_plan, launch_extensions, deadline, emit=None):
    """Select a certified stationary timing pattern after PPO chooses positions.

    Shutdown and warm-up are not hardwired to a runway number. The departure
    stand chosen by the rollout must itself declare warm-up capability. The
    earliest candidate is accepted first; later stationary offsets are tried only
    when clearance or occupancy needs a local repair.
    """
    patterns = ((0., 0.), (1., 0.), (0., 1.), (1., 3.))
    checked = []
    for shutdown_offset, warmup_offset in patterns:
        if checked and time.perf_counter() >= deadline:
            break
        if emit:
            emit(f'地面发动机候选：关机延迟 {shutdown_offset:g} 分钟，暖机延迟 {warmup_offset:g} 分钟')
        try:
            plan, _events = insert_ground_engine_events(
                base_plan, shutdown_offsets={aid.id: shutdown_offset for aid in scene.fleet},
                warmup_offsets={aid.id: warmup_offset for aid in scene.fleet},
                launch_extensions=launch_extensions)
            states = audit_ground_engine_states(plan, _events)
            if states['status'] != 'PASS':
                checked.append(dict(shutdown_offset=shutdown_offset, warmup_offset=warmup_offset,
                                    engine_states='FAIL', issues=states['issues'][:8]))
                continue
            sweeps = audit_rear_sweeps(plan, states['protected_windows'])
            if sweeps['status'] != 'PASS':
                checked.append(dict(shutdown_offset=shutdown_offset, warmup_offset=warmup_offset,
                                    rear_sweeps='FAIL', issues=sweeps['conflicts'][:8]))
                continue
            audit = audit_plan(scene, plan)
            clearance = build_clearance_report(scene, plan)
            business = audit_basedata_plan(scene, plan)
            feasible = audit.ok and clearance.ok and business['status'] == 'PASS'
            business_issues = []
            for name, value in business.items():
                if isinstance(value, dict):
                    business_issues.extend(f'{name}: {issue}' for issue in value.get('issues', ()))
            checked.append(dict(shutdown_offset=shutdown_offset, warmup_offset=warmup_offset,
                                execution='PASS' if audit.ok else 'FAIL',
                                business=business['status'], feasible=feasible,
                                issues=list(audit.issues[:4]) + business_issues[:4]))
            if not feasible:
                continue
            plan.batch_context['ground_engine_audit'] = states
            plan.batch_context['rear_clearance_audit'] = sweeps
            plan.batch_context['ground_engine_schedule'] = dict(
                shutdown_offset_min=shutdown_offset, warmup_offset_min=warmup_offset,
                decision='earliest certified stationary windows',
                alternatives_checked=len(checked), warm_sites=sorted(declared_warm_sites(scene)))
            return plan, audit, clearance, dict(status='PASS', business=business['status'],
                                                patterns=checked, finish_min=plan.makespan_min)
        except (ValueError, KeyError) as exc:
            checked.append(dict(shutdown_offset=shutdown_offset, warmup_offset=warmup_offset,
                                error=str(exc)))
    return None, None, None, dict(status='FAIL', patterns=checked)


@algorithm_entry(METHOD)
def solve_ppo_rrt_scenario(scene, *, scenario_path='<memory>', time_limit_seconds=20., seed=7,
                           progress=None, algorithm=METHOD):
    emit = progress or (lambda _: None)
    started = time.perf_counter()
    checkpoint = json.loads(files('deck_rl_v2').joinpath('ppo_rrt_policy.json').read_text(encoding='utf-8'))
    import torch
    from .ppo_policy import MaskedPPO
    policy = MaskedPPO(seed).eval()
    policy.load_state_dict({name: torch.tensor(values, dtype=tensor.dtype)
                            for name, tensor in policy.state_dict().items()
                            for values in [checkpoint['weights'][name]]}, strict=True)
    if 'civil_airport' in scene.metadata:
        from .civil_airport import solve_civil_airport
        return solve_civil_airport(scene, policy, scenario_path, started, time_limit_seconds, seed, emit)
    from .static_deck import profile as static_profile
    if static_profile(scene) is not None:
        from .static_deck import solve_static_deck
        return solve_static_deck(scene, policy, scenario_path, started, time_limit_seconds, seed, emit)
    same_case = scene.metadata.get('layout_input', {}).get('source_sha256') == checkpoint['source_sha256']
    warm_runways = [runway for runway in scene.runways if runway.id in declared_warm_sites(scene)]
    details = {'policy_version': checkpoint['version'], 'reference_parking_hint': same_case,
               'warm_departure_candidates': [], 'attempts': []}
    multi_site = bool(scene.metadata.get('batch', {}).get('multi_site_support'))
    if multi_site:
        details['multi_site_support'] = True
    if scene.metadata.get('basedata') and any(plane.launch_required for plane in scene.fleet):
        if not warm_runways:
            last_reason = '地面发动机约束需要至少一个 bcanWarm=true 的起飞位。'
            empty = _allocation(scene, {}, {}, {}, started, status='model_infeasible', solver_name=METHOD)
            plan = diagnostic_plan(scene, empty, reason=last_reason)
            plan.batch_context['learning'] = details
            failure = PlanBuildFailure((), last_reason, 'allocation', plan)
            return ScenarioReport(str(scenario_path), scene, empty, plan, failure, None, None, (),
                                  0, time.perf_counter()-started, notes=(last_reason,))
        passed = []
        source_scene = scene
        for runway in warm_runways:
            # Keep the complete source scene (and therefore its physical
            # contract) intact.  The candidate runway is an action-mask input,
            # not a different world to serialize or audit on reload.
            candidate_scene = source_scene
            candidate = {'departure_site': runway.id, 'attempts': []}
            details['warm_departure_candidates'].append(candidate)
            emit(f'暖机起飞位候选 {runway.id}：生成路径目录并实跑 PPO + RRT')
            try:
                space = build_ppo_search(candidate_scene, seed=seed, progress=emit,
                    reference_parking=checkpoint['parking'] if same_case else None,
                    reference_free_poses=checkpoint.get('free_pose_guides') if same_case else None,
                    departure_sites={runway.id})
            except (ValueError, KeyError) as exc:
                candidate['error'] = str(exc)
                continue
            scene = space.scene
            deadline = time.perf_counter() + max(0., time_limit_seconds)
            # Multi-site actions are a deterministic frozen-policy chain.  A
            # replay without a weight update would repeat the same choices;
            # retry only the ground-engine timing alternatives below instead.
            attempt_limit = 1 if multi_site else 4
            for index in range(attempt_limit):
                if time.perf_counter() >= deadline:
                    break
                if multi_site:
                    attempt = {'nodes': 0, 'constructed': False, 'multi_site': True}
                    try:
                        plan, stats, multi_detail, free = _solve_multisite_ppo(
                            scene, space, policy, seed=seed, deadline=deadline, explore=bool(index))
                    except ValueError as exc:
                        attempt['error'] = str(exc)
                        candidate['attempts'].append(attempt)
                        last_reason = attempt['error']
                        continue
                    attempt.update(nodes=multi_detail['recovery_nodes'], constructed=True,
                                   task_site_assignment=multi_detail['task_site_assignment'])
                    guide = None
                    launch_extensions = {}
                else:
                    result, _, nodes, failures = space.rollout(
                        policy, explore=bool(index), deadline=deadline, max_nodes=12000)
                    attempt = {'nodes': nodes, 'constructed': bool(result), 'failures': failures}
                    if not result:
                        candidate['attempts'].append(attempt)
                        continue
                    guide, _, free = result
                candidate['attempts'].append(attempt)
                if not multi_site:
                    emit(f'{runway.id}：重规划曲率 RRT 轨迹并认证发动机/净空')
                    try:
                        plan, stats, launch_extensions = reconstruct(
                            scene, guide, policy, space.taxi, space.tow, seed, route_catalog=space.catalog)
                    except ValueError as exc:
                        last_reason = attempt['error'] = str(exc)
                        continue
                else:
                    emit(f'{runway.id}：PPO 已选择多站任务访问链，认证曲率 RRT 轨迹与发动机/净空')
                plan, audit, clearance, ground = _apply_ground_engine_constraints(
                    scene, plan, launch_extensions, deadline, emit)
                attempt.update(rrt=stats, free_aircraft=free, ground_engine=ground)
                if ground['status'] != 'PASS':
                    last_reason = f'{runway.id} 候选未通过发动机状态或机后净空审计。'
                    continue
                attempt.update(ground_audit='PASS')
                if multi_site:
                    attempt['multi_site_detail'] = multi_detail
                passed.append((plan.makespan_min, runway.id, plan, audit, clearance, index+1, free))
                break
        if not passed:
            last_reason = last_reason if 'last_reason' in locals() else '预算内未找到通过审计的 PPO + RRT 排程。'
            empty = _allocation(source_scene, {}, {}, {}, started, status='search_incomplete', solver_name=METHOD)
            plan = diagnostic_plan(source_scene, empty, reason=last_reason)
            plan.batch_context['learning'] = details
            failure = PlanBuildFailure((), last_reason, 'allocation', plan)
            return ScenarioReport(str(scenario_path), source_scene, empty, plan, failure, None, None, (),
                                  len(details['attempts']), time.perf_counter()-started, notes=(last_reason,))
        passed.sort(key=lambda item: (item[0], item[1]))
        finish_min, runway_id, plan, audit, clearance, attempts, free = passed[0]
        details['selected_departure_site'] = runway_id
        details['compared_makespans_min'] = {item[1]: item[0] for item in passed}
        details['attempts'] = sum(len(item['attempts']) for item in details['warm_departure_candidates'])
        plan.batch_context['learning'] = details
        return ScenarioReport(str(scenario_path), scene, plan.allocation, plan, None, audit, clearance,
                              (), attempts, time.perf_counter()-started, deadlines=plan.deadlines)
    empty = _allocation(scene, {}, {}, {}, started, status='search_incomplete', solver_name=METHOD)
    plan = diagnostic_plan(scene, empty, reason=last_reason)
    plan.batch_context['learning'] = details
    failure = PlanBuildFailure((), last_reason, 'allocation', plan)
    return ScenarioReport(str(scenario_path), scene, empty, plan, failure, None, None, (),
                          len(details['attempts']), time.perf_counter()-started, notes=(last_reason,))




@algorithm_entry('static_deck_v1')
def solve_static_deck_scenario(scene, *, scenario_path='<memory>', time_limit_seconds=20., seed=7,
                               progress=None, algorithm='static_deck_v1', ordering=None, observer=None):
    """Static-schedule v1: recovery parking, split support and launch staging."""
    from .static_deck import solve_static_deck

    emit = progress or (lambda _: None)
    started = time.perf_counter()
    return solve_static_deck(
        scene, ordering, scenario_path, started, time_limit_seconds, seed, emit, observer=observer
    )


@algorithm_entry('static_deck_rl_v1')
def solve_static_deck_rl_scenario(
    scene,
    *,
    scenario_path='<memory>',
    time_limit_seconds=20.,
    seed=7,
    progress=None,
    algorithm='static_deck_rl_v1',
    rl_policy_path=None,
    observer=None,
):
    """Run the same exact static search with learned branch ordering."""
    from .rl.static_branch_policy import load_policy
    from .static_deck import solve_static_deck

    if not rl_policy_path:
        raise UnsupportedAlgorithmError(
            scene,
            algorithm,
            'static_deck_rl_v1 要求显式 rl_policy_path；不会静默回退启发式',
        )
    try:
        policy = load_policy(rl_policy_path)
    except (OSError, ValueError, RuntimeError) as error:
        raise UnsupportedAlgorithmError(
            scene, algorithm, f'静态链策略检查点加载失败：{error}'
        ) from error
    emit = progress or (lambda _: None)
    started = time.perf_counter()
    return solve_static_deck(
        scene,
        policy,
        scenario_path,
        started,
        time_limit_seconds,
        seed,
        emit,
        require_branch_policy=True,
        observer=observer,
    )
