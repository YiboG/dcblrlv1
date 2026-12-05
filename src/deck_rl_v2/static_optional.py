"""Bounded event search for static_deck_v1's optional-wing contract.

Moves and wing operations are serial decisions; ordinary jobs may overlap on
different aircraft with explicit resource calendars. Every branch owns its
timeline. Only fully audited snapshots can become the incumbent.
"""
from __future__ import annotations

import copy
import math
import os
import hashlib
import pickle
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from functools import partial
from itertools import product

from .allocator import AircraftSchedule
from .batch_audit import _same_pose
from .batch_rl import _earliest_calendar_slot, _within_availability_window
from .batch_solver import GAP, _allocation, _networks, _recovery_handoff, _sweep
from .clearance import build_clearance_report
from .geometry import aircraft_polygon, island_polygon, deck_polygon, tow_polygon
from .ground_actions import (EngineAction, audit_ground_engine_states, audit_rear_sweeps,
                             centered_rear_parking_core, centered_rear_path_clear,
                             declared_warm_sites, DEFAULT_REAR_DISTANCE_M, rear_clearance)
from .mission import MissionPlan, PlannedMovement, WingTask, PlanBuildFailure, diagnostic_plan
from .path_network import PathResult, build_takeoff_track, slot_node
from .parking_heading import candidates as parking_poses, policy as parking_policy
from .pipeline import ScenarioReport, audit_plan
from .static_contract import (CONTRACT, OBJECTIVE, PRECISION, WINGS, prepare, transition_clear, metrics,
                              candidate_objective_key, dynamic_launch_metrics, departure_order,
                              launch_waves as configured_launch_waves,
                              stand_levels, ordered_stands)
from .recovery_parking import is_free_recovery_site, right_of_recovery_entry
from .static_deck import _query_observation_counts
from .run_timing import CounterTiming, phase, timed

# Opt-in trace for why a departure phase produced no candidate; the counters it
# reads are cheap enough to maintain unconditionally.
_DEPARTURE_DEBUG = os.environ.get('DECK_DEPARTURE_DEBUG') == '1'


def _placement_neighbor_conflict(shape, bounds, others, clearance):
    left, bottom, right, top = bounds
    padding = clearance + 1e-9
    return any(
        other_right >= left-padding and other_left <= right+padding
        and other_top >= bottom-padding and other_bottom <= top+padding
        and shape.distance(other) < clearance
        for other, (other_left, other_bottom, other_right, other_top) in others
    )


class _RecoveryBandit:
    """A small online model for the cost of advancing one recovery prefix."""
    def __init__(self, fleet_size, entry_heading, query_seconds):
        self.fleet_size = fleet_size
        self.entry_heading = entry_heading
        self.query_seconds = query_seconds
        self.counts = Counter()
        self.rewards = Counter()
        self.metrics = Counter()

    def group(self, candidate, recovered):
        turn = abs((candidate.heading_deg-self.entry_heading+180.) % 360.-180.)
        return recovered * 2 >= self.fleet_size, turn >= 90.

    def rank(self, candidates, order, recovered):
        before = time.perf_counter()
        leading, targets = [], set()
        for index in order[:3]:
            target = candidates[index].target
            if target in targets:
                break
            targets.add(target)
            leading.append(index)
        groups = [self.group(candidates[index], recovered) for index in leading]
        self.metrics['decisions'] += 1
        if groups and sum(self.counts[groups[0][0], turn] for turn in (False, True)) >= 2:
            # Two neutral pseudo-observations and a rank penalty preserve the heuristic at low evidence.
            scores = [self.rewards[group] / (self.counts[group] + 2) - rank * .10
                      for rank, group in enumerate(groups)]
            ranked = sorted(range(len(leading)), key=lambda rank: -scores[rank])
            new_leading = [leading[rank] for rank in ranked]
            if new_leading != leading:
                self.metrics['reordered'] += 1
                order[:len(leading)] = new_leading
        self.metrics['ranking_seconds'] += time.perf_counter()-before

    def observe(self, candidate, recovered, observation, advanced):
        elapsed, allowance, outcome, within_budget = observation
        if (advanced is None or allowance + 1e-6 < self.query_seconds
                or outcome not in {'path_found', 'local_timeout', 'iterations_exhausted'}):
            self.metrics['censored'] += 1
            return
        group = self.group(candidate, recovered)
        advanced = advanced and within_budget
        self.counts[group] += 1
        self.rewards[group] += float(advanced) - min(elapsed / allowance, 1.)
        self.metrics['feedback_updates'] += 1
        self.metrics['advanced'] += int(advanced)


class _LayoutProgress:
    """A first-solution search slice; only physical high-water progress renews idle time."""
    def __init__(self, now, seconds, idle_seconds):
        self.hard_until = now + seconds
        self.idle_seconds = idle_seconds
        self.scope = [min(self.hard_until, now + idle_seconds), 'layout_progress', object()]
        self.served = self.ready = self.launched = 0
        self.rank = None

    def observe(self, served, rank, ready, launched, now):
        advanced = (served > self.served or ready > self.ready or launched > self.launched
                    or (rank is not None and (self.rank is None or rank < self.rank)))
        self.served = max(self.served, served)
        self.ready = max(self.ready, ready)
        self.launched = max(self.launched, launched)
        if rank is not None and (self.rank is None or rank < self.rank):
            self.rank = rank
        if advanced:
            self.scope[0] = min(self.hard_until, now + self.idle_seconds)
        return advanced


def _drain(steps):
    """Keep non-sliced callers on the same search implementation."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


class _SearchContinuation:
    """In-memory DFS frames; suspend only between complete physical operations."""
    def __init__(self, steps):
        self.steps = steps
        self.progress = _LayoutProgress(0., float('inf'), 0.)
        self.state = self.digest = None
        self.phase = 'recovery_complete'
        self.done = False
        self.result = None
        self.slices = self.pauses = self.checkpoints = 0
        self.active_seconds = 0.

    def advance(self, seconds, idle_seconds, clock=time.perf_counter, check=lambda:None):
        if self.digest is not None and self.digest != hashlib.sha256(pickle.dumps(self.state)).hexdigest():
            raise RuntimeError('Suspended search state changed before resume')
        began = clock()
        hard, idle = began + seconds, began + idle_seconds
        self.slices += 1
        try:
            while not self.done:
                check()
                try:
                    self.phase, self.state, progress = next(self.steps)
                except StopIteration as done:
                    check()
                    self.done, self.result = True, done.value
                    return True
                self.checkpoints += 1
                check()
                now = clock()
                if self.progress.observe(*progress, now):
                    idle = now + idle_seconds
                if now >= hard or now >= idle:
                    self.pauses += 1
                    self.digest = hashlib.sha256(pickle.dumps(self.state)).hexdigest()
                    return False
            return True
        finally:
            self.active_seconds += clock() - began


@dataclass
class SearchState:
    clock: float = 0.
    recovered: int = 0
    world: dict = field(default_factory=dict)
    positions: dict = field(default_factory=dict)
    parking: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)
    busy: dict = field(default_factory=dict)
    served: set = field(default_factory=set)
    moves: dict = field(default_factory=dict)
    wings: list = field(default_factory=list)
    events: dict = field(default_factory=dict)
    mobile: list = field(default_factory=list)
    attachments: list = field(default_factory=list)
    tugs: dict = field(default_factory=dict)
    resources: dict = field(default_factory=lambda: defaultdict(list))
    sites: dict = field(default_factory=lambda: defaultdict(list))
    mutex: dict = field(default_factory=lambda: defaultdict(list))
    assignments: dict = field(default_factory=dict)
    service_sites: dict = field(default_factory=dict)
    last_wing: dict = field(default_factory=dict)
    t1: float | None = None
    release: float | None = None
    trace: list = field(default_factory=list)
    terminal_slots: dict = field(default_factory=dict)
    terminal_headings: dict = field(default_factory=dict)


class BudgetExpired(Exception):
    pass


class LocalBudgetExpired(Exception):
    def __init__(self, scope):
        self.scope = scope
        super().__init__(scope[1])


# Values of these exact types are immutable and are shared as they are.
_SHARED = (type(None), bool, int, float, complex, str, bytes, tuple, frozenset)


def _detached(value):
    """``value`` with every dict, list and set inside it copied; every other object shared.

    A record that holds a copied container is rebuilt with it. Tuples and the
    other records are kept as they are, so the poses and paths that make a
    state large are never visited.
    """
    if type(value) in _SHARED:
        return value
    if isinstance(value, dict):
        clone = defaultdict(value.default_factory) if isinstance(value, defaultdict) else {}
        clone.update((key, item if type(item) in _SHARED else _detached(item)) for key, item in value.items())
        return clone
    if isinstance(value, list):
        return [item if type(item) in _SHARED else _detached(item) for item in value]
    if isinstance(value, set):
        return set(value)
    if is_dataclass(value) and not isinstance(value, type):
        changed = {}
        for item in fields(value):
            current = getattr(value, item.name)
            copied = current if type(current) in _SHARED else _detached(current)
            if copied is not current:
                changed[item.name] = copied
        if not changed:
            return value
        clone = copy.copy(value)
        for name, copied in changed.items():
            object.__setattr__(clone, name, copied)
        return clone
    return value


def _clone_state(state):
    """Copy every container of a search state, wherever a record keeps one.

    The search edits containers in place and replaces records, so a copy needs
    its own dicts, lists and sets and can share everything else.
    """
    clone = copy.copy(state)
    for name, value in vars(state).items():
        setattr(clone, name, _detached(value))
    return clone


def _assert_detached(original, clone, path='state'):
    """Verification aid: no mutable container is shared by a state and its copy."""
    if isinstance(original, (dict, list, set)) and original is clone:
        raise RuntimeError(f'{path}: container shared between a state and its copy')
    if isinstance(original, dict):
        for key, value in original.items():
            _assert_detached(value, clone[key], f'{path}[{key!r}]')
    elif isinstance(original, (list, tuple)):
        for index, (left, right) in enumerate(zip(original, clone)):
            _assert_detached(left, right, f'{path}[{index}]')
    elif is_dataclass(original) and not isinstance(original, type):
        for item in fields(original):
            _assert_detached(getattr(original, item.name), getattr(clone, item.name), f'{path}.{item.name}')


def _target_pose(scene, candidate):
    pose = scene.slot_by_id[candidate.target].pose
    return pose if candidate.heading_deg is None else replace(pose, heading_deg=candidate.heading_deg)


def _goal_yields(
    scene,
    st,
    candidates,
    rank_for,
    current_rank,
    check,
    ready_assignments,
    terminal_assignments,
    terminal_headings,
):
    """Suggest one-body releases for improving goals; execution still checks real paths."""
    from .static_deck import _buffered_outline, _unavailable_site_ids
    ready = set(scene.metadata['static_ready_slot_ids'])-_unavailable_site_ids(scene)-set(scene.deck_slot_ids)
    levels, order = stand_levels(scene), departure_order(scene)
    bad = {
        aid for aid in order
        if (st.positions[aid] not in ready
            or ready_assignments.get(aid, st.positions[aid]) != st.positions[aid])
    }
    bad.update(
        aid for aid, sid in terminal_assignments.items()
        if (st.positions.get(aid) != sid
            or (aid in terminal_headings and (aid not in st.world or abs(
                (st.world[aid][0].heading_deg-terminal_headings[aid]+180.) % 360.-180.
            ) > 1e-5)))
    )
    for index, aid in enumerate(order):
        for other in order[index+1:]:
            if (st.positions[aid] in levels and st.positions[other] in levels
                    and levels[st.positions[aid]]>levels[st.positions[other]]):
                bad.update((aid,other))
    movable = {c.aircraft for c in candidates if c.kind in {'aside','fold'}}
    deck, island = deck_polygon(scene), island_polygon(scene)
    outlines = {aid:_buffered_outline(scene,scene.aircraft_type(aid).name,pose,form,0.)
                for aid,(pose,form) in st.world.items()}
    goals = defaultdict(list)
    goal_order = [*order, *(aid for aid in sorted(terminal_assignments) if aid not in order)]
    for aid in goal_order:
        if aid not in bad:
            continue
        terminal_target = terminal_assignments.get(aid)
        for site in scene.compatible_slots(aid):
            check()
            if ((terminal_target is not None and site.id != terminal_target)
                    or (terminal_target is None and site.id not in ready)):
                continue
            poses = ((replace(site.pose, heading_deg=terminal_headings[aid]),)
                     if terminal_target is not None and aid in terminal_headings
                     else parking_poses(scene,site.pose))
            for pose in poses:
                check()
                rank = rank_for(aid,site.id,pose.heading_deg)
                if rank>=current_rank:
                    continue
                shape = _buffered_outline(scene,scene.aircraft_type(aid).name,pose,'unfolded',0.)
                if not deck.covers(shape.buffer(scene.clearance_m*.5)) or shape.distance(island)<scene.clearance_m:
                    continue
                blockers = [other for other,body in outlines.items() if other!=aid
                            and (st.positions.get(other)==site.id or shape.distance(body)<scene.clearance_m)]
                if len(blockers)==1 and blockers[0] in movable:
                    goals[blockers[0]].append((site.id,shape,rank))
    suggested = []
    for candidate in candidates:
        check()
        aid = candidate.aircraft
        if aid not in goals or candidate.kind not in {'aside','fold'}:
            continue
        pose,form = st.world[aid]
        if candidate.kind=='aside':
            pose,form = _target_pose(scene,candidate),candidate.to_form
        else:
            form = 'folded'
        body = _buffered_outline(scene,scene.aircraft_type(aid).name,pose,form,0.)
        cleared = [rank for sid,shape,rank in goals[aid] if sid!=candidate.target
                   and body.distance(shape)>=scene.clearance_m]
        if cleared:
            suggested.append((min(cleared),candidate.estimated_min,candidate))
    suggested.sort(key=lambda item:(item[0],item[1]))
    return [candidate for _,_,candidate in suggested]


def _unfold_yields(scene, st, candidates, rank_after, restricted, check):
    """Rank releases of the real conversion envelope; routes still execute normally."""
    allowed = scene.metadata['static_wing_capabilities']['W_UNFOLD']['allowed_slot_ids']
    deck, island = deck_polygon(scene), island_polygon(scene)
    outlines = {aid:aircraft_polygon(scene.aircraft_type(aid),pose,form=form)
                for aid,(pose,form) in st.world.items()}
    folded = {aid for aid,(_,form) in st.world.items() if aid in st.positions and form=='folded'}
    goals = []
    for aid in sorted(folded):
        check()
        if allowed is not None and st.positions[aid] not in allowed:
            continue
        shape = aircraft_polygon(scene.aircraft_type(aid),st.world[aid][0],form='transition')
        if (not deck.covers(shape.buffer(scene.clearance_m*.5))
                or shape.distance(island)<scene.clearance_m-1e-7
                or (restricted is not None and shape.intersects(restricted))):
            continue
        blockers = {other for other,body in outlines.items() if other!=aid
                    and shape.distance(body)<scene.clearance_m-1e-7}
        if blockers:
            goals.append((aid,shape,blockers))
    suggested = []
    for candidate in candidates:
        check()
        if candidate.kind not in {'aside','fold'}:
            continue
        aid = candidate.aircraft
        pose,form = st.world[aid]
        if candidate.kind=='aside':
            pose,form = _target_pose(scene,candidate),candidate.to_form
        else:
            form = 'folded'
        rank = rank_after.get(id(candidate),(0,0,0))
        priorities = []
        if (candidate.kind=='aside' and aid in folded
                and (allowed is None or candidate.target in allowed)):
            world = {**st.world,aid:(pose,form)}
            if transition_clear(scene,aid,scene.slot_by_id[candidate.target],world,restricted,pose=pose):
                priorities.append((0,1,rank,candidate.estimated_min))
        body = None
        for owner,shape,blockers in goals:
            if aid not in blockers:
                continue
            if body is None:
                body = aircraft_polygon(scene.aircraft_type(aid),pose,form=form)
            if body.distance(shape)>=scene.clearance_m-1e-7:
                # A multi-body obstruction may need more than one physical move.
                priorities.append((len(blockers)-1,2 if candidate.kind=='fold' else 0,
                                   rank,candidate.estimated_min))
        if priorities:
            suggested.append((min(priorities),candidate))
    suggested.sort(key=lambda item:item[0])
    return [candidate for _,candidate in suggested]


def _wing_progress(st, aid):
    return (st.recovered,len(st.moves),sum(len(r.task_starts) for r in st.rows.values()),
            tuple(sorted((other,(p.x,p.y,p.heading_deg),f) for other,(p,f) in st.world.items() if other!=aid)))


def _dominated(st, labels, depth):
    """An earlier equivalent future can wait to reproduce a later one.

Keep exact recovery history, all job/resource/site calendars, source service
sites, wing history and inverse-action eligibility. Vehicle/aircraft release
times and accumulated costs participate in componentwise dominance, not just
position/wing equality. Only already checked serial tow histories may differ.
    """
    calendars=lambda value:tuple(sorted((k,tuple(v)) for k,v in value.items()))
    key=(tuple(sorted(st.world.items())),tuple(sorted(st.positions.items())),frozenset(st.served),
         tuple((aid,tuple(sorted(r.task_starts.items())),tuple(sorted(r.task_ends.items()))) for aid,r in sorted(st.rows.items())),
         calendars(st.resources),calendars(st.sites),calendars(st.mutex),
         tuple(sorted(st.service_sites.items())),
         tuple((aid,tuple(sorted((j,tuple(rs)) for j,rs in values.items()))) for aid,values in sorted(st.assignments.items())),
         tuple(st.wings),tuple((aid,tuple(tuple(sorted(e.items())) for e in es)) for aid,es in sorted(st.events.items())),
         tuple(m for m in st.moves.values() if m.kind in {'recovery','landing'}),
         tuple((rid,p) for rid,(p,free,speed) in sorted(st.tugs.items())),st.t1,st.release,
         tuple(sorted(st.last_wing.items())),
         tuple((aid,tuple(sorted(j for j,end in row.task_ends.items() if end>st.clock)),st.busy[aid]>st.clock)
               for aid,row in sorted(st.rows.items())),
         tuple((aid,st.last_wing.get(aid)==(form,_wing_progress(st,aid))) for aid,(p,form) in sorted(st.world.items()) if aid in st.positions),
         tuple(sorted(getattr(st,'anchor_cursor',{}).items())))
    ground=sum(m.duration_min for m in st.moves.values() if m.kind not in {'landing','launch'})
    cost=(st.clock,*[v for aid,v in sorted(st.busy.items())],
          *[free for rid,(p,free,speed) in sorted(st.tugs.items())],depth,len(st.wings),
          sum(m.kind not in {'landing','recovery','launch'} for m in st.moves.values()),ground)
    previous=labels.setdefault(key,[])
    if any(all(a<=b for a,b in zip(old,cost)) for old in previous):
        return True
    previous[:]=[old for old in previous if not all(a<=b for a,b in zip(cost,old))]
    previous.append(cost)
    return False


class Incumbent:
    def __init__(self):
        self.report = None
        self.key = None
        self.history = []

    def accept(self, report, elapsed, generated, *, deadline=None):
        if not report.feasible:
            return False
        value = metrics(report.plan)
        key = candidate_objective_key(report.plan)
        if key is None:
            return False
        if self.key is not None and key >= self.key:
            return False
        # The immutable source scene may be shared; every mutable result object
        # and all nested event dictionaries belong to this certified snapshot.
        memo = {id(report.scenario): report.scenario}
        snapshot_started = time.perf_counter()
        snapshot = copy.deepcopy(report, memo)
        snapshot_finished = time.perf_counter()
        if deadline is not None and snapshot_finished >= deadline:
            return False
        self.report = snapshot
        self.key = key
        dynamic = dynamic_launch_metrics(report.plan)
        self.history.append(dict(
            certified_seconds=elapsed+snapshot_finished-snapshot_started,
            candidate_seconds=generated,
            metrics=value,
            dynamic_launch=dynamic,
        ))
        return True


def solve(scene, policy, source, started, budget, seed, emit, *, require_branch_policy=False,
          observer=None):
    from .paper_ppo_rrt import CurveRRT, EXTENSION_METRES
    from .static_deck import (_cached_route_catalog, _with_packed_slots, restricted_region,
                             _buffered_outline, _topological,
                             _service_sites, _catalog_cache_identity, _unavailable_site_ids,
                             _disk_connected, _inscribed_radius, _worker_count, _worker_plan,
                             _query_obstacles)
    from .static_branch import (Candidate, CANDIDATE_CONTRACT, CHECKPOINT_VERSION, SEARCH_CONTRACT,
                                features, final_action_priority, heading_coverage_order,
                                level_capacity_penalty, validate_order)
    from deck_rl.domain import Pose
    entered = time.perf_counter()
    scene = prepare(scene)
    scorer = policy
    if scorer is not None and getattr(scorer,'static_branch_policy_schema_version',None)!=CHECKPOINT_VERSION:
        raise ValueError(f'static_deck_rl_v1: 需要与当前观测匹配的 v{CHECKPOINT_VERSION} 检查点')
    if require_branch_policy and scorer is None:
        raise ValueError(f'static_deck_rl_v1 requires an explicit v{CHECKPOINT_VERSION} branch checkpoint')
    solver_name='static_deck_rl_v1' if require_branch_policy else 'static_deck_v1'
    spec = scene.metadata['static_schedule_v1']
    self_taxi = spec.get('ground_movement_policy') == 'self_taxi_outside_support'
    same_site_departure = spec.get('allow_same_site_departure', False)
    if spec.get('parking_mode') == 'packed_forward' and len(scene.fleet) <= 12:
        raise ValueError('packed_forward 自由回收仅允许超过 12 架的机队')
    stats = Counter()
    cache_stats = Counter()
    observations = CounterTiming(stats)

    state_check = os.environ.get('STATIC_DECK_STATE_CHECK') == '1'

    @observations.timed('state_deepcopy')
    def copy_state(state):
        clone = _clone_state(state)
        if state_check:
            reference = copy.deepcopy(state)
            _assert_detached(state, clone)
            if vars(clone) != vars(reference):
                raise RuntimeError('状态副本与深拷贝内容不一致')
        return clone

    limits = dict(nodes=20000, depth=8*len(scene.fleet)+24, branch_cap=8,
                  recovery_sites=len(scene.slots), path_iterations=420,
                  wing_operations=4*len(scene.fleet), transfer_sites=5)
    raw = scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('static_schedule_v1', {})
    configured = raw.get('search_limits', {})
    if set(configured)-set(limits) or any(not isinstance(v,int) or v<1 for v in configured.values()):
        raise ValueError('static search_limits 必须是已知的正整数限制')
    limits.update(configured)
    if os.environ.get('STATIC_CHAIN_BRANCH_CAP'):
        limits['branch_cap'] = int(os.environ['STATIC_CHAIN_BRANCH_CAP'])
        if limits['branch_cap'] < 1:
            raise ValueError('STATIC_CHAIN_BRANCH_CAP 必须是正整数')
    initial_fleet = sorted(
        (aircraft for aircraft in scene.fleet if aircraft.initial_slot is not None),
        key=lambda aircraft: (aircraft.recovery_order, aircraft.id),
    )
    inbound_fleet = sorted(
        (aircraft for aircraft in scene.fleet if aircraft.initial_slot is None),
        key=lambda aircraft: (aircraft.recovery_order, aircraft.id),
    )
    mixed_cycle = bool(spec.get('launch_initial_after_recovery'))
    if initial_fleet and inbound_fleet and not mixed_cycle:
        raise ValueError('静态调度混合初始甲板机与入场回收机需要 launch_initial_after_recovery')
    if mixed_cycle and (not initial_fleet or not inbound_fleet):
        raise ValueError('launch_initial_after_recovery 需要同时包含初始甲板机与入场回收机')
    fleet = [*initial_fleet, *inbound_fleet] if initial_fleet else inbound_fleet
    ids = [a.id for a in fleet]
    initial_ids = {aircraft.id for aircraft in initial_fleet}
    initial_count = len(initial_fleet)
    all_initial = initial_count == len(fleet)
    origin = fleet[0].arrival_time_min
    rules = scene.task_rules
    region = restricted_region(scene)
    incumbent = Incumbent()
    failures = []
    pre_started = time.perf_counter()
    taxi, tow = _networks(scene, with_edges=False)
    network_scene = scene
    catalog, catalog_cache = _cached_route_catalog(scene, taxi, tow, build_missing=False)
    emit('静态路径目录缓存：' + ('命中' if catalog_cache['hit'] else '未命中，直接逐候选规划'))
    if spec.get('parking_mode') == 'packed_forward':
        scene = _with_packed_slots(scene)
    preprocessing = time.perf_counter()-pre_started
    search_started = time.perf_counter()
    deadline = search_started + max(0., budget)
    diagnostics = None
    if os.environ.get('STATIC_DECK_DIAGNOSTICS'):
        from .static_diagnostics import _SearchDiagnostics
        diagnostics = _SearchDiagnostics(os.environ['STATIC_DECK_DIAGNOSTICS'], search_started, scene,
            ids, departure_order(scene), stand_levels(scene))
    local_deadlines = []
    active_layout = None
    local_seconds = {name:float(os.environ.get('STATIC_DECK_'+name.upper()+'_SECONDS',default))
                     for name,default in (('query',4),('query_probe',.5),('exit',4),('recovery',max(90,6*len(scene.fleet))),
                                          ('layout',max(45,6*len(scene.fleet))),
                                          ('final',max(15,4*len(scene.fleet))))}
    if any(not math.isfinite(value) or value < 0 or (value == 0 and name != 'query_probe')
           for name, value in local_seconds.items()):
        raise ValueError('静态局部秒数必须为正数，query_probe 可用 0 关闭')
    execution_identity = (catalog_cache['identity'] if scene is network_scene
                          else _catalog_cache_identity(scene))
    geometric_ranking = os.environ.get('STATIC_DECK_GEOMETRIC_RANKING', '0') == '1'
    unavailable = _unavailable_site_ids(scene)
    waves = configured_launch_waves(scene)
    sequence = [aid for wave in waves for aid in wave]
    wave_sizes = tuple(len(wave) for wave in waves)
    wave_interval_min = float(scene.metadata.get('static_launch_wave_interval_min', 0.))
    dynamic_profile = scene.metadata.get('dynamic_reschedule_v1')
    dynamic_bounds = {}
    warmup_remaining_min = {}
    ready_not_before_min = {}
    if dynamic_profile is not None:
        if not isinstance(dynamic_profile, dict):
            raise ValueError('dynamic_reschedule_v1 必须是对象')
        dynamic_bounds = dynamic_profile.get('launch_upper_bounds_min', {})
        if (not isinstance(dynamic_bounds, dict)
                or set(dynamic_bounds) != set(sequence)):
            raise ValueError('动态放飞上界必须逐项覆盖全部待放飞飞机')
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in dynamic_bounds.values()):
            raise ValueError('动态放飞上界必须是有限数')
        dynamic_bounds = {str(aid): float(value) for aid, value in dynamic_bounds.items()}
        raw_warmup = dynamic_profile.get('warmup_remaining_min') or {}
        if not isinstance(raw_warmup, dict):
            raise ValueError('dynamic_reschedule_v1.warmup_remaining_min 必须是对象')
        warmup_remaining_min = {}
        for aid, value in raw_warmup.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{aid}: 残余暖机时长必须是非负有限数')
            warmup_remaining_min[str(aid)] = float(value)
        raw_ready = dynamic_profile.get('ready_not_before_min') or {}
        if not isinstance(raw_ready, dict):
            raise ValueError('dynamic_reschedule_v1.ready_not_before_min 必须是对象')
        ready_not_before_min = {}
        for aid, value in raw_ready.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f'{aid}: 在途移动的到位时刻必须是有限数')
            ready_not_before_min[str(aid)] = float(value)
        raw_extra = dynamic_profile.get('extra_relocation_aircraft_ids') or []
        if (not isinstance(raw_extra, list)
                or any(not isinstance(value, str) or not value for value in raw_extra)
                or len(raw_extra) != len(set(raw_extra))
                or set(raw_extra) - set(sequence)):
            raise ValueError('动态额外调运飞机必须是待放飞飞机中的唯一 ID')
        extra_relocation_ids = set(raw_extra)
    else:
        extra_relocation_ids = set()
    allow_extra_relocation = bool(extra_relocation_ids)
    if allow_extra_relocation and not self_taxi:
        # A towed aircraft leaves its cut pose by the ordinary tow to a support
        # or warm-up stand, so it needs no special departure-phase relocation.
        extra_relocation_ids = set()
        allow_extra_relocation = False
    # The original plan's remaining operations: a preferred order for the search.
    serve_order_min, in_progress_ids, anchor_operations, anchor_warm_sites = {}, set(), (), {}
    if dynamic_profile is not None:
        raw_order = dynamic_profile.get('serve_order_min') or {}
        if (not isinstance(raw_order, dict)
                or any(key not in ids or isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for key, value in raw_order.items())):
            raise ValueError('dynamic_reschedule_v1.serve_order_min 必须是飞机到有限分钟数的对象')
        serve_order_min = {str(aid): float(value) for aid, value in raw_order.items()}
        raw_progress = dynamic_profile.get('in_progress_aircraft_ids') or []
        if (not isinstance(raw_progress, list)
                or any(value not in ids for value in raw_progress)
                or len(raw_progress) != len(set(raw_progress))):
            raise ValueError('dynamic_reschedule_v1.in_progress_aircraft_ids 必须是不重复的飞机 ID 数组')
        in_progress_ids = set(raw_progress)
        raw_operations = dynamic_profile.get('anchor_operations') or []
        if not isinstance(raw_operations, list):
            raise ValueError('dynamic_reschedule_v1.anchor_operations 必须是数组')
        for row in raw_operations:
            if (not isinstance(row, (list, tuple)) or len(row) != 4
                    or row[1] not in {'move', 'wing', 'depart'}
                    or isinstance(row[0], bool) or not isinstance(row[0], (int, float)) or not math.isfinite(row[0])
                    or (row[1] == 'depart' and (row[2] is not None or row[3] is not None))
                    or (row[1] != 'depart' and (row[2] not in ids or not isinstance(row[3], str)))):
                raise ValueError('dynamic_reschedule_v1.anchor_operations 每项须为 [分钟, move|wing|depart, 飞机, 目标]')
        anchor_operations = tuple((float(row[0]), row[1], row[2], row[3]) for row in raw_operations)
        raw_final = dynamic_profile.get('final_sites') or {}
        if (not isinstance(raw_final, dict)
                or any(key not in ids or value not in scene.slot_by_id
                       for key, value in raw_final.items())):
            raise ValueError('dynamic_reschedule_v1.final_sites 必须是飞机到阵位 ID 的对象')
        final_sites = {str(aid): str(value) for aid, value in raw_final.items()}
        raw_warm = dynamic_profile.get('launch_warm_sites') or {}
        if (not isinstance(raw_warm, dict)
                or any(key not in ids or value not in scene.slot_by_id for key, value in raw_warm.items())):
            raise ValueError('dynamic_reschedule_v1.launch_warm_sites 必须是待放飞飞机到阵位 ID 的对象')
        anchor_warm_sites = {str(aid): str(value) for aid, value in raw_warm.items()}
        raw_jobs = dynamic_profile.get('serve_jobs') or {}
        anchor_jobs = {}
        if not isinstance(raw_jobs, dict):
            raise ValueError('dynamic_reschedule_v1.serve_jobs 必须是对象')
        for key, rows in raw_jobs.items():
            if (key not in scene.aircraft_by_id or not isinstance(rows, list)
                    or any(not isinstance(row, (list, tuple)) or len(row) != 4
                           or row[0] not in scene.aircraft_by_id[key].tasks
                           or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) for value in row[1:3])
                           or not isinstance(row[3], (list, tuple))
                           or any(not isinstance(value, str) for value in row[3]) for row in rows)):
                raise ValueError('dynamic_reschedule_v1.serve_jobs 每项须为 [残余工序, 原开始分钟, 原结束分钟, [资源实例]]')
            anchor_jobs[key] = [(row[0], float(row[1]), float(row[2]), tuple(row[3])) for row in rows]
        raw_paths = dynamic_profile.get('anchor_paths') or []
        anchor_paths = []
        def _finite_triple(value):
            return (isinstance(value, (list, tuple)) and len(value) == 3
                    and all(not isinstance(item, bool) and isinstance(item, (int, float))
                            and math.isfinite(item) for item in value))
        if not isinstance(raw_paths, list):
            raise ValueError('dynamic_reschedule_v1.anchor_paths 必须是数组')
        for row in raw_paths:
            if (not isinstance(row, (list, tuple)) or len(row) != 8
                    or row[0] not in scene.aircraft_by_id or row[1] not in set(WINGS.values())
                    or row[2] not in (0, 1)
                    or not all(_finite_triple(value) for value in row[3:5])
                    or not isinstance(row[5], (list, tuple)) or not all(_finite_triple(p) for p in row[5])
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or value < 0 for value in row[6:8])):
                raise ValueError('dynamic_reschedule_v1.anchor_paths 每项须为 [飞机, 翼态, 是否滑行, 起点位姿, 终点位姿, 位姿序列, 长度米, 时长分钟]')
            anchor_paths.append((str(row[0]), row[1], bool(row[2]),
                                 *(tuple(float(c) for c in row[index]) for index in (3, 4)),
                                 tuple(tuple(float(c) for c in pose) for pose in row[5]),
                                 float(row[6]), float(row[7])))
    else:
        anchor_jobs, anchor_paths, final_sites = {}, [], {}
    anchored = bool(anchor_operations)
    # The original plan's remaining moves and wing changes per aircraft, in its
    # own order; the search consumes them one at a time.
    anchor_queue = {}
    for when, kind, aircraft, target in sorted(anchor_operations, key=lambda op: (op[0], op[1])):
        if kind != 'depart':
            anchor_queue.setdefault(aircraft, []).append((when, kind, target))
    anchor_depart_min = math.inf
    for when, kind, _aircraft, _target in anchor_operations:
        if kind == 'depart':
            anchor_depart_min = when
    order_index = {aid: index for index, aid in enumerate(sequence)}
    launch_sites = [s for s in scene.slots if s.id not in unavailable
                    and 'launch_staging' in s.roles
                    and any(r.id==s.id and all(scene.runway_allowed(aid,r.id) for aid in sequence) for r in scene.runways)]
    if sequence and not launch_sites:
        raise ValueError('没有全批允许的实际起飞位')
    warm_sites = [s for s in scene.slots if s.id not in unavailable and s.id in declared_warm_sites(scene)]
    if sequence and not warm_sites:
        raise ValueError('没有可用的开车暖车位置')
    warm_ids = {site.id for site in warm_sites}
    if self_taxi and sequence:
        # The tow from the last support stand to a warm stand is an ordinary
        # final-layout operation: the declared ready/terminal claims and the
        # first-departure-frame audit both require every launch aircraft to be
        # parked on its warm stand before the departure phase opens.
        available_ready = (warm_ids & set(scene.metadata['static_ready_slot_ids'])) - set(scene.deck_slot_ids)
        required_ready = len(sequence) - len(extra_relocation_ids)
        if len(available_ready) < required_ready:
            raise ValueError(f'离场就绪需要 {required_ready} 个独占暖机位，只有 {len(available_ready)} 个可用')
        for aid in extra_relocation_ids:
            initial = scene.aircraft_by_id[aid].initial_slot
            if initial is not None and initial in warm_ids:
                raise ValueError(f'{aid}: 切点起点已是可用暖机位，不需要额外调运')
    if self_taxi and sequence and not same_site_departure:
        # The first aircraft needs its runway entry free and must taxi there.
        def free_warm_capacity(site):
            runway = next(r for r in scene.runways if r.id == site.id)
            return sum(not _same_pose(scene.slot_by_id[sid].pose, runway.entry_pose) for sid in available_ready)

        minimum_ready = 1 if allow_extra_relocation else len(sequence)
        launch_sites = [site for site in launch_sites if free_warm_capacity(site) >= minimum_ready]
        if not launch_sites:
            raise ValueError(f'{len(sequence)} 架飞机同时暖机后需空出起飞位，现有暖机位容量不足')
    levels = stand_levels(scene)
    supports = {aid:{s.id for s in _service_sites(scene, scene.aircraft_by_id[aid])} for aid in ids}
    support_ids = set().union(*supports.values())
    entry, _ = _recovery_handoff(scene)
    recovery_sites = {
        site.id for site in scene.slots
        if site.id not in unavailable and 'launch_staging' not in site.roles
        and (spec.get('parking_mode') != 'packed_forward' or site.id.startswith('__free_recovery__:PK'))
        and (not spec.get('recovery_right_of_entry') or right_of_recovery_entry(scene, site.pose))
    }
    recovery_assignments = dict(spec.get('recovery_slot_assignments', {}))
    reserved_recovery_sites = set(recovery_assignments.values())
    ready_ids = set(scene.metadata['static_ready_slot_ids'])
    ready_assignments = dict(spec.get('ready_slot_assignments', {}))
    if allow_extra_relocation:
        # A displaced aircraft cannot hold a ready stand while it waits for a
        # free warm-up stand; its reserved stand must stay usable by the others.
        for aid in extra_relocation_ids:
            ready_assignments.pop(aid, None)
    reserved_ready_sites = set(ready_assignments.values())
    terminal_assignments = dict(spec.get('terminal_slot_assignments', {}))
    reserved_terminal_sites = set(terminal_assignments.values())
    terminal_headings = dict(spec.get('terminal_heading_assignments', {}))
    terminal_priority_order = tuple(spec.get('terminal_priority_order', ()))
    prioritized = set(terminal_priority_order)
    terminal_priority_ids = (*terminal_priority_order,
                             *(aid for aid in sorted(terminal_assignments) if aid not in prioritized))
    terminal_priority_weights = {
        aid:3 ** (len(terminal_priority_ids)-index-1)
        for index, aid in enumerate(terminal_priority_ids)
    }

    def terminal_layout_matches(state):
        return (all(state.positions.get(aid) == sid for aid, sid in terminal_assignments.items())
                and all(aid in state.world and abs(
                    (state.world[aid][0].heading_deg-heading+180.) % 360.-180.
                ) <= 1e-5 for aid, heading in terminal_headings.items()))

    def extra_origin_ok(state, aid):
        if not (allow_extra_relocation and aid in extra_relocation_ids):
            return False
        sid = state.positions.get(aid)
        site = scene.slot_by_id.get(sid)
        return (site is not None and sid not in unavailable and 'support_slot' in site.roles
                and state.world.get(aid) is not None
                and state.world[aid][1] == 'unfolded')

    def departure_preconditions(state):
        if any(state.world.get(aid) is None or state.world[aid][1] != 'unfolded'
               for aid in sequence):
            return False
        pinned = [aid for aid in sequence if aid not in extra_relocation_ids]
        if any(state.positions.get(aid) not in levels for aid in pinned):
            return False
        if not all(levels[state.positions[a]] <= levels[state.positions[b]]
                   for a, b in zip(pinned, pinned[1:])):
            return False
        if any(state.positions.get(aid) != sid for aid, sid in ready_assignments.items()):
            return False
        if any(not extra_origin_ok(state, aid) for aid in extra_relocation_ids):
            return False
        return terminal_layout_matches(state)

    def final_stands_ordered(state):
        finals = state.finals
        if any(finals.get(aid) not in levels for aid in sequence):
            return False
        return all(levels[finals[a]] <= levels[finals[b]]
                   for a, b in zip(sequence, sequence[1:]))
    poses_by_site = {s.id: parking_poses(scene, s.pose) for s in scene.slots}
    deck, island = deck_polygon(scene), island_polygon(scene)
    planners = {}
    query_cache, dominance, conversion_cache = {}, defaultdict(list), {}
    # A path the original plan already found is offered for the same query.  It
    # carries no obstacle set, so it is only ever used after
    # revalidate_dominant_path has checked it against the current world.  The
    # plan's own endpoint poses carry rounding noise, so its queries are keyed
    # by poses rounded to a micrometre.
    from deck_rl.domain import Pose
    def plan_key(aid, form, forward, start, end):
        key = (scene.aircraft_type(aid), form,
               *(tuple(round(c, 6) for c in (p.x, p.y, p.heading_deg)) for p in (start, end)), ())
        return key + ('taxi_forward',) if forward else key
    for aid, form, forward, _start, end, poses, length, duration in anchor_paths:
        dominance[plan_key(aid, form, forward, Pose(*poses[0]), Pose(*end))].append((frozenset(), PathResult(
            ('pose:start', 'pose:goal'), tuple(Pose(*pose) for pose in poses), length, duration)))
    plan_routes = bool(anchor_paths)
    # Aircraft whose original operation has failed somewhere in the search.
    anchor_failures = set()
    obstacle_sets = {}
    state_labels = {}
    candidate_audits = set()
    # A tree edge is checked only over its first EXTENSION_METRES.  A planner
    # failure whose tree never left the start therefore depends on nothing
    # farther than one edge, one body and the protected rear zone from the
    # start pose; the same seeded query fails the same way whenever every
    # aircraft inside that reach is still there.
    def body_reach(definition, form):
        minx, miny, maxx, maxy = aircraft_polygon(definition, Pose(0., 0., 0.), form=form).bounds
        return math.hypot(.5*(minx+maxx), .5*(miny+maxy)) + .5*math.hypot(maxx-minx, maxy-miny)

    body = max(body_reach(kind, form) for kind in scene.aircraft_types.values() for form in ('folded', 'unfolded'))
    # An attached tractor outline is checked against the same obstacles.
    for network in (*taxi.values(), *tow.values()):
        if network.tow_radius_m > 0.:
            for kind in scene.aircraft_types.values():
                minx, miny, maxx, maxy = tow_polygon(kind, Pose(0., 0., 0.), network.tow_radius_m, network.tow_shape).bounds
                body = max(body, math.hypot(.5*(minx+maxx), .5*(miny+maxy)) + .5*math.hypot(maxx-minx, maxy-miny))
    rear = max(math.hypot(DEFAULT_REAR_DISTANCE_M, kind.outline_width_for('folded')*.5)
               for kind in scene.aircraft_types.values())
    edge_margin = EXTENSION_METRES + body + scene.clearance_m + 1.15
    pocket_reach = {False: edge_margin + body, True: edge_margin + max(body, rear)}
    start_pockets = defaultdict(list)
    probe_mode = False
    hints = {}
    for key,(incoming,outgoing) in catalog.items():
        if (key[0],key[1]) not in hints or incoming.duration_min < hints[key[0],key[1]].duration_min:
            hints[key[0],key[1]] = incoming

    def check_global_budget():
        if time.perf_counter() >= deadline:
            raise BudgetExpired()

    def check():
        check_global_budget()
        now = time.perf_counter()
        if active_layout is not None and incumbent.report is not None:
            active_layout.scope[0] = deadline
        if local_deadlines:
            first = min(local_deadlines, key=lambda item:item[0])
            if now >= first[0]:
                raise LocalBudgetExpired(first)

    def branch_deadline():
        return min(deadline,*(item[0] for item in local_deadlines)) if local_deadlines else deadline

    def query_deadline():
        return min(branch_deadline(),time.perf_counter()+local_seconds['query'])

    @contextmanager
    def local_budget(name):
        scope = [min(deadline,time.perf_counter()+local_seconds[name]),name,object()]
        local_deadlines.append(scope)
        try:
            yield scope
        finally:
            local_deadlines.remove(scope)
            collect_paths()
            for key, item in list(pending_paths.items()):
                if item['owner'] is scope:
                    retired_paths.append((key, pending_paths.pop(key)))

    def pose_key(p):
        return p.x,p.y,p.heading_deg

    def obstacles_key(world, aid):
        return frozenset((other, scene.aircraft_type(other), *pose_key(p), form)
                         for other,(p,form) in world.items() if other != aid)

    pool = None
    # Explicit worker settings apply to every fleet size.  Without one, keep
    # tiny scenes sequential and scale larger searches with available cores.
    explicit_workers = os.environ.get('STATIC_DECK_WORKERS') is not None
    pool_workers = (_worker_count(len(scene.fleet))
                    if explicit_workers or len(scene.fleet) > 8 else 1)
    # Keep enough frozen queries queued to hide worker startup and branch
    # handoff gaps while retaining the existing per-branch retirement checks.
    pool_queue_capacity = 2 * pool_workers
    pool_batches, pool_wait = 0, 0.
    pending_paths = {}
    retired_paths = []
    query_attempts = {}
    query_compute_spent = Counter()
    query_generation = [0]
    started_attempts = {}

    def attempt_details(key):
        allowance = max(0., min(local_seconds['query'], branch_deadline()-time.perf_counter()))
        base = key, seed, limits['path_iterations'], local_seconds['query']
        prior = query_attempts.get(base)
        retry = bool(prior and prior['outcome']=='iterations_exhausted'
                     and query_generation[0] > prior.get('round',0))
        effective_seed = seed + (104729 if retry else 0)
        return (key,effective_seed,limits['path_iterations'],local_seconds['query']), effective_seed, allowance

    def start_attempt(identity, allowance, *, pooled=False):
        previous = [(old, value) for old,value in started_attempts.items() if old[0]==identity[0]]
        if identity in started_attempts:
            reason = 'budget_retry' if allowance>started_attempts[identity]+1e-6 else 'same_conditions'
        elif any(old[1]!=identity[1] for old,value in previous):
            reason = 'seed_retry'
        else:
            reason = 'first'
        cache_stats['attempt_dispatch_'+reason] += 1
        cache_stats['pool_dispatched' if pooled else 'sync_planner_started'] += 1
        started_attempts[identity] = max(allowance, started_attempts.get(identity,0.))

    def attempted(identity, allowance):
        record = query_attempts.get(identity)
        if record is None:
            return False
        # A finite attempt is UNKNOWN, never a statement that the path is impossible.
        return (record['outcome'] in {'iterations_exhausted', 'precheck_disconnected', 'proven_unreachable'}
                or record['allowance'] >= allowance)

    def remember_attempt(identity, allowance, observation):
        value = observation if isinstance(observation, dict) else {}
        outcome = value.get('outcome', 'unknown')
        if outcome not in {'iterations_exhausted', 'precheck_disconnected', 'proven_unreachable', 'local_timeout',
                           'global_deadline', 'unknown'}:
            outcome = 'unknown'
        previous = query_attempts.get(identity)
        if previous is None or allowance >= previous['allowance']:
            query_attempts[identity] = dict(outcome=outcome, allowance=allowance,round=query_generation[0])
            cache_stats['attempt_recorded_'+outcome] += 1

    def accept_query(key, item, answer, how, counters):
        cache_stats['pool_'+how] += 1
        cache_stats.update({'pool_'+name:value for name,value in counters.items()})
        if answer is not None:
            query_cache[key] = answer
            dominance[key[0]].append((key[1],answer))
        else:
            outcome = next((name.removeprefix('query_outcome_') for name,value in counters.items()
                            if name.startswith('query_outcome_') and value), 'unknown')
            remember_attempt(item['attempt'], counters.get('query_compute_allowance_seconds', 0.),
                             dict(outcome=outcome))
        if diagnostics and not probe_mode:
            reason = next((k.removeprefix('query_outcome_') for k,v in counters.items()
                           if k.startswith('query_outcome_') and v), 'unknown')
            diagnostics.result(item.get('trace'), answer, reason,
                evidence=dict(receipt=how, producer_calls=counters.get('calls')))
        return answer

    def ready_query(item):
        try:
            return item['result'].get(timeout=0.)
        except TimeoutError:
            outcome = 'global_deadline' if time.perf_counter() >= deadline else 'unknown'
            return None, 'timeout', _query_observation_counts(dict(outcome=outcome,
                                                                 origin='worker_future_exception'))

    def collect_paths():
        # Finished successes belong to frozen geometry, not the branch that warmed them.
        for key, item in list(pending_paths.items()):
            if item['result'].ready():
                pending_paths.pop(key)
                answer, how, counters = ready_query(item)
                accept_query(key,item,answer,how,counters)
                cache_stats['pool_ready_harvested'] += 1
        for key,item in list(retired_paths):
            if item['result'].ready():
                retired_paths.remove((key,item))
                answer, how, counters = ready_query(item)
                accept_query(key,item,answer,how,counters)
                cache_stats['pool_retired_harvested'] += 1

    def candidate_guide(candidate):
        if candidate.kind=='recover':
            hint = hints.get((scene.aircraft_type(candidate.aircraft).name,candidate.target))
            return hint.poses if hint is not None else ()
        return ()

    def query_key(aid, start, end, world, form, guide=()):
        return (scene.aircraft_type(aid), form, pose_key(start), pose_key(end), tuple(guide)), obstacles_key(world, aid)

    def revalidate_dominant_path(key, aid, start, end, world, form, forward=False):
        base, obs = key
        prior_paths = dominance.get(base, ())
        if not prior_paths:
            return None
        kind = scene.aircraft_type(aid).name
        network = copy.copy(taxi[kind] if forward else tow[kind])
        network.wings = form
        _, sample_obstacles, prepared = _query_obstacles(scene, aid, world, obstacle_sets, stats=cache_stats)
        began = time.perf_counter()
        for _, answer in reversed(prior_paths):
            check()
            cache_stats['path_revalidation_candidates'] += 1
            sample_started = time.perf_counter()
            try:
                clear = network._curve_samples_clear(
                    answer.poses, sample_obstacles, _prepared_obstacles=prepared)
            finally:
                elapsed = round((time.perf_counter()-sample_started)*1e6)
                cache_stats['path_revalidation_sample_checks'] += 1
                cache_stats['path_revalidation_sample_microseconds'] += elapsed
                stats['collision_sample_checks'] += 1
                stats['collision_sample_microseconds'] += elapsed
                stats['collision_checks'] += 1
                stats['collision_microseconds'] += elapsed
            check()
            if not clear:
                continue
            if len(answer.poses) > 1:
                sweep_started = time.perf_counter()
                try:
                    swept = _sweep(scene, kind, answer.poses, form=form, margin=0.)
                    clear = network._allowed.covers(swept) and not any(
                        obstacle.intersects(swept) for obstacle in sample_obstacles)
                finally:
                    elapsed = round((time.perf_counter()-sweep_started)*1e6)
                    cache_stats['path_revalidation_sweep_checks'] += 1
                    cache_stats['path_revalidation_sweep_microseconds'] += elapsed
                    stats['collision_sweep_checks'] += 1
                    stats['collision_sweep_microseconds'] += elapsed
                    stats['collision_checks'] += 1
                    stats['collision_microseconds'] += elapsed
                check()
                if not clear:
                    continue
            if forward:
                extra_started = time.perf_counter()
                try:
                    clear = engine_path_clear(aid, answer.poses, world)
                finally:
                    elapsed = round((time.perf_counter()-extra_started)*1e6)
                    cache_stats['path_revalidation_extra_checks'] += 1
                    cache_stats['path_revalidation_extra_microseconds'] += elapsed
                    stats['collision_extra_checks'] += 1
                    stats['collision_extra_microseconds'] += elapsed
                    stats['collision_checks'] += 1
                    stats['collision_microseconds'] += elapsed
                if not clear:
                    continue
            check()
            cache_stats['path_revalidation_hits'] += 1
            query_cache[key] = answer
            dominance[base].append((obs, answer))
            cache_stats['path_revalidation_microseconds'] += round((time.perf_counter()-began)*1e6)
            return answer
        cache_stats['path_revalidation_misses'] += 1
        cache_stats['path_revalidation_microseconds'] += round((time.perf_counter()-began)*1e6)
        return None

    @observations.timed('path_prewarm')
    def prewarm(tasks, candidates=()):
        nonlocal pool, pool_batches
        if probe_mode or pool_workers < 2 or len(tasks) < 2:
            return
        check()
        # Spawn startup cannot be interrupted; a partial query budget is better spent synchronously.
        if pool is None and branch_deadline() - time.perf_counter() <= local_seconds['query']:
            return
        collect_paths()
        todo, seen = [], set()
        for index, task in enumerate(tasks):
            task = (*task, ()) if len(task) == 5 else task
            key = query_key(*task)
            identity,effective_seed,allowance = attempt_details(key)
            if (key in seen or key in query_cache or key in pending_paths
                    or any(old_key == key for old_key,item in retired_paths)
                    or any(superset >= key[1] for superset, _ in dominance[key[0]])):
                continue
            if revalidate_dominant_path(key, task[0], task[1], task[2], task[3], task[4]):
                continue
            if attempted(identity,allowance):
                cache_stats['attempt_repeat_deferred'] += 1
                continue
            seen.add(key)
            # Multiprocessing queues must not observe later branch mutations.
            frozen = (*task[:3],dict(task[3]),task[4],tuple(task[5]))
            todo.append((key, frozen, identity, effective_seed, allowance,
                         candidates[index] if candidates else None))
        available = max(0, pool_queue_capacity-len(pending_paths)-len(retired_paths))
        todo = todo[:available]
        if not todo or (pool is None and len(todo) < 2):
            return
        import multiprocessing
        if pool is None:
            from deck_rl_worker import initialize
            began = time.perf_counter()
            context = pickle.dumps((network_scene, scene, seed, deadline, limits['path_iterations']),
                                   protocol=pickle.HIGHEST_PROTOCOL)
            pool = multiprocessing.get_context('spawn').Pool(pool_workers, initializer=initialize,
                initargs=(context,))
            cache_stats['pool_start_microseconds'] += round((time.perf_counter()-began)*1e6)
        owner = local_deadlines[-1] if local_deadlines else None
        for key,task,identity,effective_seed,allowance,candidate in todo:
            until = branch_deadline()
            result = pool.apply_async(_worker_plan, ((*task,until,local_seconds['query'],effective_seed),))
            start_attempt(identity,allowance,pooled=True)
            pending_paths[key] = dict(result=result, until=until, owner=owner,
                                      attempt=identity, allowance=allowance)
            if diagnostics and not probe_mode:
                pending_paths[key]['trace'] = diagnostics.task(key, identity=identity, allowance=allowance,
                                                               candidate=candidate)
            cache_stats['pool_attempt_started'] += 1
        pool_batches += 1

    @observations.timed('path_route')
    def route(aid, start, end, world, form, guide=(), *, forward=False, path_observation=None,
              query_seconds=None):
        nonlocal pool_wait
        check()
        cache_stats['query_consumed'] += 1
        obs = obstacles_key(world, aid)
        base = (scene.aircraft_type(aid), form, pose_key(start), pose_key(end), tuple(guide))
        if forward:
            base += ('taxi_forward',)
        key = base,obs
        request = (diagnostics.query(key,aid,start,end,world,form,guide,forward)
                   if diagnostics and not probe_mode else None)
        if not probe_mode:
            collect_paths()
        if key in query_cache:
            cache_stats['query_hits'] += 1
            if request: diagnostics.consumed(request,query_cache[key],'cache',task=diagnostics.sources.get(key))
            return query_cache[key]
        if plan_routes and not guide and path_observation is None:
            plan = plan_key(aid, form, forward, start, end)
            if dominance.get(plan):
                answer = revalidate_dominant_path((plan, obs), aid, start, end, world, form, forward)
                if answer is not None:
                    cache_stats['original_plan_path_reused'] += 1
                    if request: diagnostics.consumed(request, answer, 'original_plan_path')
                    return answer
        if forward and aid not in world:
            # The arriving aircraft must end at this parking pose in this world.
            # A blocked interior rules out every approach; boundary cases go to RRT.
            core = centered_rear_parking_core(scene.aircraft_type(aid), end)
            if any(core.intersects(obstacle) for obstacle in engine_obstacles(aid, world)):
                cache_stats['recovery_endpoint_rear_blocked'] += 1
                if request:
                    diagnostics.consumed(request, None, 'endpoint_check', reason='endpoint_rear_blocked')
                return None
        for superset, answer in dominance[base]:
            if superset >= obs:
                cache_stats['subset_hits'] += 1
                query_cache[key] = answer
                if request:
                    diagnostics.sources[key] = diagnostics.sources.get((base,superset))
                    diagnostics.consumed(request,answer,'subset_cache',task=diagnostics.sources[key])
                return answer
        answer = revalidate_dominant_path(key, aid, start, end, world, form, forward)
        if answer is not None:
            cache_stats['query_revalidated_hits'] += 1
            if request:
                diagnostics.consumed(request, answer, 'path_revalidated_cache')
            return answer
        identity,effective_seed,allowance = attempt_details(key)
        allowance = min(allowance, max(0., local_seconds['query']-query_compute_spent[identity]))
        if query_seconds is not None:
            allowance = min(allowance, query_seconds)
        if not probe_mode and any(old_key == key for old_key,item in retired_paths):
            cache_stats['pool_retired_pending'] += 1
            cache_stats['query_unknown'] += 1
            if request: diagnostics.consumed(request,None,'retired_pending',task=next(
                ((item.get('trace') or {}).get('id') for old_key,item in retired_paths if old_key == key),None))
            return None
        if attempted(identity,allowance):
            cache_stats['attempt_repeat_deferred'] += 1
            cache_stats['query_unknown'] += 1
            if request: diagnostics.consumed(request,None,'attempt_deferred',
                task=diagnostics.attempts.get(identity),reason=query_attempts[identity]['outcome'])
            return None
        if allowance <= 0:
            cache_stats['query_unknown'] += 1
            return None
        if not probe_mode and key in pending_paths:
            import multiprocessing
            item = pending_paths[key]
            result, until = item['result'], item['until']
            before = time.perf_counter()
            cache_stats['pool_wait_calls'] += 1
            try:
                answer, how, counters = result.get(timeout=max(0.,min(until,branch_deadline())-before))
            except (multiprocessing.TimeoutError, TimeoutError):
                now = time.perf_counter()
                observation = dict(outcome='global_deadline' if now >= deadline else
                    'local_timeout' if now >= min(until,branch_deadline()) else 'unknown',
                    origin='parent_pool_wait')
                cache_stats.update({'pool_' + name:value
                    for name,value in _query_observation_counts(observation).items()})
                if request: diagnostics.consumed(request,None,'parent_wait',
                    task=(item.get('trace') or {}).get('id'),reason=observation['outcome'])
                check()
                cache_stats['pool_query_timeouts'] += 1
                cache_stats['query_unknown'] += 1
                return None
            finally:
                pool_wait += time.perf_counter()-before
            pending_paths.pop(key, None)
            answer = accept_query(key,item,answer,how,counters)
            cache_stats['pool_ranked_consumed'] += 1
            if request: diagnostics.consumed(request,answer,'ranked_pool',task=(item.get('trace') or {}).get('id'),
                reason=next((k.removeprefix('query_outcome_') for k,v in counters.items()
                             if k.startswith('query_outcome_') and v),'unknown'))
            check()
            if answer is None:
                cache_stats['query_unknown'] += 1
            return answer
        query_started = time.perf_counter()
        cache_stats['query_misses'] += 1
        cache_stats['attempt_started'] += 1
        kind = scene.aircraft_type(aid).name
        planner_key = kind,form,forward,effective_seed,limits['path_iterations']
        if planner_key not in planners:
            # CurveRRT uses the connector and geometric checker, not the graph's
            # precomputed edges. Rebind its connector cache to the actual form.
            from functools import lru_cache
            network = copy.copy(taxi[kind] if forward else tow[kind])
            network.wings = form
            network._cached_static_connector = lru_cache(maxsize=2048)(network._static_connector)
            planners[planner_key] = CurveRRT(network, effective_seed, stats, iterations=limits['path_iterations'])
        raw_shapes, shapes, prepared = _query_obstacles(scene, aid, world, obstacle_sets, stats=cache_stats)
        if forward and identity not in query_attempts:
            from .forward_reachability import forward_prefix_status
            proof = forward_prefix_status(
                scene.aircraft_type(aid), start, end, raw_shapes, form=form,
                clearance=scene.clearance_m, rear_protected=True,
                deadline=min(branch_deadline(), query_started+allowance))
            cache_stats['forward_prefix_microseconds'] += round(proof['seconds'] * 1e6)
            cache_stats['forward_prefix_' + proof['status']] += 1
            cache_stats['forward_prefix_reason_' + proof['reason']] += 1
            check()
            if proof['status'] == 'proven_unreachable':
                observation = dict(outcome='proven_unreachable', origin='forward_prefix')
                cache_stats.update(_query_observation_counts(observation))
                remember_attempt(identity, allowance, observation)
                if request:
                    diagnostics.consumed(request, None, 'forward_prefix', reason='proven_unreachable')
                return None
        before = time.perf_counter()
        hopeless = False
        if os.environ.get('STATIC_PRECHECK_OFF', '0') != '1':
            hopeless = not _disk_connected(planners[planner_key].network, scene.aircraft_type(aid), start, end, shapes, form)
            cache_stats['precheck_microseconds'] += round((time.perf_counter()-before)*1e6)
        if hopeless:
            cache_stats['precheck_pruned'] += 1
            if os.environ.get('STATIC_PRECHECK_AUDIT', '0') != '1':
                cache_stats.update(_query_observation_counts(dict(
                    outcome='precheck_disconnected', origin='parent_precheck')))
                remember_attempt(identity,allowance,dict(outcome='precheck_disconnected'))
                if request: diagnostics.consumed(request,None,'precheck',reason='precheck_disconnected')
                check()
                return None
        extra_clear = (lambda poses: engine_path_clear(aid, poses, world)) if forward else None

        def near_world(reach):
            return frozenset((other, pose, other_form) for other, (pose, other_form) in world.items()
                             if other != aid and math.hypot(pose.x-start.x, pose.y-start.y) <= reach)

        replayable = not guide and path_observation is None and not probe_mode
        pockets = start_pockets[planner_key, pose_key(start)]
        if replayable:
            for entry in pockets:
                if entry['near'] != near_world(entry['reach']):
                    continue
                if planners[planner_key].pocket_blocked(start, end, entry, shapes, prepared, extra_clear):
                    cache_stats['start_pocket_memo_hits'] += 1
                    cache_stats.update(_query_observation_counts(dict(
                        outcome='iterations_exhausted', origin='start_pocket_memo')))
                    remember_attempt(identity, allowance, dict(outcome='iterations_exhausted'))
                    if request: diagnostics.consumed(request, None, 'start_pocket_memo', reason='iterations_exhausted')
                    check()
                    cache_stats['query_unknown'] += 1
                    return None
                # Same neighbourhood but a goal connection now passes: plan normally.
                break
        planners[planner_key].last_query_observation = None
        planners[planner_key].observation_global_deadline = deadline
        before = time.perf_counter()
        until = min(branch_deadline(),query_started+allowance)
        actual_allowance = max(0.,until-before)
        start_attempt(identity,actual_allowance)
        trace = diagnostics.task(key,identity=identity,allowance=actual_allowance) if request else None
        answer = None
        planner_started = time.perf_counter()
        try:
            try:
                answer = planners[planner_key].plan_between(start,end,obstacles=shapes,guide=guide,
                    extra_clear=extra_clear, deadline=until, _prepared_obstacles=prepared)
            finally:
                planner_ended = time.perf_counter()
        except TimeoutError:
            remember_attempt(identity,actual_allowance,getattr(planners[planner_key], 'last_query_observation', None))
            if request: diagnostics.consumed(request,None,'sync_timeout',
                task=trace['id'],reason=(planners[planner_key].last_query_observation or {}).get('outcome','unknown'))
            check()
            cache_stats['query_timeouts'] += 1
            cache_stats['query_unknown'] += 1
            return None
        finally:
            elapsed = planner_ended-planner_started
            query_compute_spent[identity] += planner_ended-query_started
            cache_stats['query_max_cumulative_microseconds'] = max(
                cache_stats['query_max_cumulative_microseconds'],
                round(query_compute_spent[identity]*1e6))
            observation = planners[planner_key].last_query_observation
            outcome = (observation or {}).get('outcome','unknown')
            cache_stats['path_microseconds'] += round((time.perf_counter()-before)*1e6)
            cache_stats.update(_query_observation_counts(observation))
            if path_observation is not None:
                path_observation.append((elapsed, actual_allowance, outcome, planner_ended <= until))
            if trace: diagnostics.result(trace,answer,outcome,
                evidence=dict(receipt='sync_planner_return_or_exception',planner_seconds=elapsed))
        if request: diagnostics.consumed(request,answer,'sync',task=trace['id'],
            reason=(planners[planner_key].last_query_observation or {}).get('outcome','unknown'))
        check()
        if answer is not None:
            query_cache[key] = answer
            dominance[base].append((obs,answer))
            if hopeless:
                cache_stats['precheck_violations'] += 1
                emit('[precheck-VIOLATION] '+aid)
        if answer is None:
            observation = getattr(planners[planner_key], 'last_query_observation', None) or {}
            remember_attempt(identity,actual_allowance,observation)
            cache_stats['query_unknown'] += 1
            pocket = observation.get('root_pocket')
            if (replayable and pocket and len(pockets) < 64):
                # The planner reports how far from the start any edge pose it examined
                # lies; one edge, one body and the protected rear zone are the margin.
                reach = pocket.get('reach', EXTENSION_METRES*pocket['depth']) + pocket_reach[forward] - EXTENSION_METRES
                pockets.append(dict(near=near_world(reach), reach=reach, tips=tuple(pocket['tips']),
                                    growth=tuple(pocket.get('growth', ())), depth=pocket['depth']))
        # Attempts are generation-bound UNKNOWN; other layouts/allowances may retry.
        return answer

    def engine_obstacles(aid, world):
        return _query_obstacles(scene, aid, world, obstacle_sets, stats=cache_stats)[0]

    def engine_path_clear(aid, poses, world):
        return centered_rear_path_clear(scene.aircraft_type(aid), poses, engine_obstacles(aid, world))

    @observations.timed('launch_path')
    def launch_path(aid, start, runway, world):
        from deck_rl.domain import Pose
        from .path_network import _straight_poses
        goal = runway.entry_pose
        same_pose = (math.hypot(start.x-goal.x, start.y-goal.y) < 1e-7
                     and abs((start.heading_deg-goal.heading_deg+180) % 360-180) < 1e-7)
        distance = 0. if same_pose else scene.launch_final_straight_m
        theta = math.radians(runway.heading_deg)
        approach = Pose(goal.x-distance*math.cos(theta), goal.y-distance*math.sin(theta), runway.heading_deg)
        result = route(aid, start, approach, world, 'unfolded', forward=True)
        if result is None:
            stats['departure_skip:taxi_route'] += 1
            return None
        straight = _straight_poses(approach, distance, runway.heading_deg)
        poses = result.poses + tuple(straight[1:]) if straight else result.poses
        collision_started = time.perf_counter()
        try:
            obstacles = [aircraft_polygon(scene.aircraft_type(other), pose, form=form).buffer(scene.clearance_m)
                         for other, (pose, form) in world.items() if other != aid]
            sweep = _sweep(scene, scene.aircraft_type(aid).name, poses, form='unfolded', margin=0.)
            if (not taxi[scene.aircraft_type(aid).name]._allowed.covers(sweep)
                    or any(sweep.intersects(obstacle) for obstacle in obstacles)
                    or not engine_path_clear(aid, poses, world)):
                stats['departure_skip:taxi_sweep'] += 1
                return None
        finally:
            cache_stats['launch_extension_collision_checks'] += 1
            cache_stats['launch_extension_collision_microseconds'] += round((time.perf_counter()-collision_started)*1e6)
        length = result.length_m + distance
        return PathResult(('warmup', 'runway:'+runway.id), poses, length,
                          length / scene.aircraft_type(aid).speed_mps / 60.)

    def level_inversions(st, aid, target):
        if aid not in order_index:
            return int(bool(sequence) and target in warm_ids),0
        if target not in scene.metadata['static_ready_slot_ids']:
            return len(ids),len(ids)
        level = levels[target]
        return level_capacity_penalty(scene,aid,target),sum((order_index[other] < order_index[aid] and levels[sid] > level)
                   or (order_index[other] > order_index[aid] and levels[sid] < level)
                   for other, sid in st.positions.items()
                   if other != aid and other in order_index and sid in levels)

    def nose(aid,p):
        from deck_rl.domain import Pose
        distance = scene.aircraft_type(aid).outline_length_m*.5
        theta = math.radians(p.heading_deg)
        return Pose(p.x+distance*math.cos(theta),p.y+distance*math.sin(theta),p.heading_deg)

    @observations.timed('dispatch')
    def dispatch(st, aid, result, desired, kind, source_id, target_id, form):
        target_nose = nose(aid,result.poses[0])
        options = []
        for rid,(position,free,speed) in st.tugs.items():
            if self_taxi:
                free = max(free, st.t1)
            travel = math.hypot(position.x-target_nose.x,position.y-target_nose.y)/(speed*60)
            options.append((max(desired,st.clock,free+travel),rid,travel))
        begin,rid,travel = min(options)
        position,free,speed = st.tugs[rid]
        if self_taxi:
            free = max(free, st.t1)
        if travel>1e-9:
            st.mobile.append(dict(resourceID=rid,kind='empty',startMin=free,endMin=free+travel,
                                  poses=(pose_key(position),pose_key(target_nose))))
        end = begin+result.duration_min
        key = f'{kind}:{aid}' if kind in {'recovery','launch_tow'} else f'{kind}:{len(st.moves)}:{aid}'
        st.moves[key] = PlannedMovement(aid,kind,begin,end,result.poses,
            sum(math.hypot(b.x-a.x,b.y-a.y) for a,b in zip(result.poses,result.poses[1:])),
            (source_id,target_id),None,form,'tow_reversible',False,rid)
        attached = [nose(aid,p) for p in result.poses]
        st.mobile.append(dict(resourceID=rid,kind='tow',aircraftID=aid,startMin=begin,endMin=end,
                              poses=tuple(pose_key(p) for p in attached)))
        st.attachments.append(dict(resource_id=rid,aircraft_id=aid,start_min=begin,end_min=end))
        st.tugs[rid] = attached[-1],end,speed
        st.clock = end+max(GAP,float(scene.metadata['layout_input']['stage_intervals_min'].get('transport',0.)))
        return begin,end

    @observations.timed('wing_change')
    def change(st, aid, to_form, *, after_job=False, at=None):
        site = scene.slot_by_id[st.positions[aid]]
        current = st.world[aid][1]
        if current == to_form:
            return True
        jid = 'W_FOLD' if to_form=='folded' else 'W_UNFOLD'
        cap = scene.metadata['static_wing_capabilities'][jid]
        if cap['allowed_slot_ids'] is not None and site.id not in cap['allowed_slot_ids']:
            return False
        if len(st.wings)>=limits['wing_operations']:
            stats['wing_limit'] += 1
            return False
        # Between two jobs of one aircraft the change follows the first job
        # itself, not the minute the search happens to schedule the aircraft.
        begin = st.busy.get(aid,0.) if after_job else max(st.clock,st.busy.get(aid,0.))
        if at is not None:
            begin = max(begin,at)
        now = begin<=st.clock+1e-9
        progress = _wing_progress(st,aid)
        if st.last_wing.get(aid)==(current,progress):
            stats['reverse_pruned'] += 1
            return False
        groups = rules.resources_for(jid,site.id)
        mutex_keys=tuple(f'@mutex:{i}' for i,pair in enumerate(spec.get('global_mutex',())) if jid in pair)
        calendars={**st.resources,**st.mutex}
        choices = []
        for resources in product(*groups) if groups else [()]:
            if len(set(resources)) != len(resources):
                continue
            first = _earliest_calendar_slot(calendars,tuple(resources)+mutex_keys,begin,cap['duration_min'])
            choices.append((first,resources))
        if not choices:
            return False
        begin, resources = min(choices)
        blocked = st.release is None or begin < st.release-1e-7
        actual_pose = st.world[aid][0]
        ckey = (aid,site.id,actual_pose,current,to_form,obstacles_key(st.world,aid),blocked)
        if ckey not in conversion_cache:
            cache_stats['conversion_misses'] += 1
            conversion_cache[ckey] = transition_clear(scene,aid,site,st.world,region if blocked else None,
                                                     pose=actual_pose)
        else:
            cache_stats['conversion_hits'] += 1
        if not conversion_cache[ckey]:
            return False
        end = begin+cap['duration_min']
        st.wings.append(WingTask(aid,'fold' if to_form=='folded' else 'unfold',begin,end,actual_pose,
                                  current,to_form,tuple(resources),job_id=jid))
        for rid in resources:
            st.resources[rid].append((begin,end))
        for key in mutex_keys:
            st.mutex[key].append((begin,end))
        st.world[aid] = actual_pose,to_form
        if after_job and not now:
            # Scheduled ahead, the change only occupies the aircraft.
            st.busy[aid] = end
        else:
            st.clock,st.busy[aid] = (max(st.clock,end+GAP) if after_job else end+GAP),end
        st.last_wing[aid] = to_form,progress
        return True

    @observations.timed('service_schedule')
    def serve(st, aid):
        site_id = st.positions[aid]
        plane = scene.aircraft_by_id[aid]
        starts,ends,chosen = {},{},{}
        replay = anchor_jobs.get(aid) if anchored else None
        under_way = aid in in_progress_ids

        def original_slot(row, busy, duration, groups, keys, calendars):
            # The original plan's minute and resource instances for one job,
            # when everything the solver checks still admits them.
            _job, start, _end, resources = row
            # Work under way at the cut continues from the cut.
            first = max(float(start), origin) if under_way and start < origin else float(start)
            if first < busy - 1e-9 or resources not in set(product(*groups) if groups else [()]):
                return None
            if (_earliest_calendar_slot(calendars, resources + tuple(keys) + ('@site',), first, duration)
                    > first + 1e-9):
                return None
            allowed = _within_availability_window(scene, aid, first, duration, site_id=site_id)
            return None if allowed is None or allowed > first + 1e-9 else (first, resources)

        # Work under way at the cut continues from the cut, whatever the search
        # has scheduled since.
        busy = (max(st.t1,st.busy[aid]) if under_way
                else max(st.t1,st.busy[aid],st.clock))
        order = [row[0] for row in replay] if replay is not None else _topological(plane,rules)
        exact = replay is not None
        for position, job in enumerate(order):
            check()
            required = scene.metadata['static_task_wing_requirements'].get(job,'either')
            if required!='either' and st.world[aid][1]!=required:
                when = next_anchor_wing(st,aid,required) if anchored else None
                st.busy[aid]=busy
                if not change(st,aid,required,after_job=anchored,at=when):
                    return False
                if when is not None:
                    consume_anchor_operation(st,aid,'wing',required)
                busy = max(busy,st.busy[aid]+GAP if anchored else st.clock)
            duration = rules.duration(job,plane)
            groups = rules.resources_for(job,site_id)
            keys = [f'@mutex:{i}' for i,pair in enumerate(spec.get('global_mutex',())) if job in pair]
            keys += [f'@job:{other}' for other in rules.mutex.get(job,())]
            calendars = dict(st.resources)
            calendars.update(st.mutex)
            calendars['@site'] = st.sites[site_id]
            pick = None
            if exact:
                pick = original_slot(replay[position], busy, duration, groups, keys, calendars)
                if pick is None:
                    # From this job on the aircraft is scheduled afresh; the
                    # jobs before it keep the original plan.
                    stats['original_job_released'] += 1
                    exact = False
                    st.anchor_broken = {*getattr(st, 'anchor_broken', ()), aid}
            if pick is None:
                for resources in product(*groups) if groups else [()]:
                    if len(set(resources))!=len(resources):
                        continue
                    first = busy
                    while True:
                        check()
                        first = _earliest_calendar_slot(calendars,tuple(resources)+tuple(keys)+('@site',),first,duration)
                        allowed = _within_availability_window(scene,aid,first,duration,site_id=site_id)
                        if allowed is None:
                            first=math.inf
                            break
                        if allowed<=first+1e-9:
                            break
                        first=allowed
                    if pick is None or first<pick[0]:
                        pick = first,resources
            if pick is None or not math.isfinite(pick[0]):
                return False
            first,resources=pick
            starts[job],ends[job],chosen[job] = first,first+duration,list(resources)
            for rid in resources:
                st.resources[rid].append((first,ends[job]))
            st.sites[site_id].append((first,ends[job]))
            for key in keys+[f'@job:{job}']:
                st.mutex[key].append((first,ends[job]))
            busy=ends[job]
            st.rows[aid] = replace(st.rows[aid], task_starts=dict(starts), task_ends=dict(ends),
                                   support_end_min=busy)
        st.rows[aid] = replace(st.rows[aid],task_starts=starts,task_ends=ends,support_end_min=busy)
        st.busy[aid]=busy
        st.served.add(aid)
        st.assignments[aid]=chosen
        st.service_sites[aid]=site_id
        return True

    def align_dynamic_departures(st):
        """Move a complete departure suffix to its latest admissible times.

        Static construction schedules every departure as early as possible.
        Dynamic rescheduling has the opposite stability objective after the
        hard upper bounds are applied.  The departure suffix is serial, so a
        backward latest-start pass can delay warmup and taxi without changing
        any path, stand, resource or earlier support decision.
        """
        if not dynamic_bounds or not sequence:
            return True
        actual = sorted(sequence, key=lambda aid: (st.rows[aid].launch_start_min, aid))
        if set(actual) != set(dynamic_bounds):
            return False
        warm_indices = {}
        for aid in actual:
            indices = [
                index for index, event in enumerate(st.events.get(aid, []))
                if event.get('kind') == 'warmup'
            ]
            if len(indices) != 1:
                return False
            warm_index = indices[0]
            warm = st.events[aid][warm_index]
            duration = warm.get('end_min', 0.) - warm.get('start_min', 0.)
            if not math.isfinite(duration) or duration < 0:
                return False
            warm_indices[aid] = warm_index
        boundaries = set()
        offset = 0
        for size in wave_sizes[:-1]:
            offset += size
            boundaries.add(offset)
        departure_gap = max(
            GAP,
            float(scene.metadata['layout_input']['stage_intervals_min'].get('departure', 0.)),
        )
        minimum_gaps = []
        for index, (left, right) in enumerate(zip(actual, actual[1:]), start=1):
            left_row = st.rows[left]
            right_row = st.rows[right]
            left_duration = left_row.launch_end_min - left_row.launch_start_min
            # Preserve the complete candidate's already-certified separation.
            # Warmup and taxi can overlap the preceding runway use, so adding
            # them again here would manufacture extra spacing and extra advance.
            gap = right_row.launch_start_min - left_row.launch_start_min
            if index in boundaries:
                gap = max(gap, left_duration + wave_interval_min)
            minimum_gaps.append(gap)
        latest = [0.0] * len(actual)
        latest[-1] = dynamic_bounds[actual[-1]]
        for index in range(len(actual) - 2, -1, -1):
            latest[index] = min(
                dynamic_bounds[actual[index]],
                latest[index + 1] - minimum_gaps[index],
            )
        earliest = [st.rows[aid].launch_start_min for aid in actual]
        if any(target < start - 1e-7 for target, start in zip(latest, earliest)):
            return False
        for aid, target, start in zip(actual, latest, earliest):
            delta = max(0.0, target - start)
            if delta <= 1e-10:
                continue
            events = st.events.get(aid, [])
            movement = st.moves.get(f'launch:{aid}')
            row = st.rows[aid]
            if movement is None:
                return False
            warm_index = warm_indices[aid]
            warm = dict(events[warm_index])
            warm['start_min'] += delta
            warm['end_min'] += delta
            events[warm_index] = warm
            st.moves[f'launch:{aid}'] = replace(
                movement,
                start_min=movement.start_min + delta,
                end_min=movement.end_min + delta,
            )
            st.rows[aid] = replace(
                row,
                launch_move_start_min=row.launch_move_start_min + delta,
                launch_move_end_min=row.launch_move_end_min + delta,
                launch_start_min=row.launch_start_min + delta,
                launch_end_min=row.launch_end_min + delta,
                finish_min=row.finish_min + delta,
            )
            st.busy[aid] = st.rows[aid].finish_min
        st.clock = max(
            [st.clock]
            + [st.rows[aid].finish_min + departure_gap for aid in actual]
        )
        return True

    def check_certification_budget():
        if time.perf_counter() >= deadline:
            stats['certification_deadline_interruptions'] += 1
            raise BudgetExpired()

    def pooled_audit(function, args):
        """Evaluate one read-only certification audit on every pool worker.

        Returns one result per shard, or ``None`` to keep the audit in this
        process. The deadline stays enforced while the main thread waits.
        """
        if pool is None or pool_workers < 2:
            return None
        import multiprocessing
        try:
            tasks = [pool.apply_async(function, (*args, shard, pool_workers)) for shard in range(pool_workers)]
            parts = []
            for task in tasks:
                while True:
                    try:
                        parts.append(task.get(timeout=0.05))
                        break
                    except multiprocessing.TimeoutError:
                        check_certification_budget()
            return parts
        except BudgetExpired:
            raise
        except Exception:
            # A worker that could not run the shard says nothing about the plan.
            stats['audit_parallel_fallbacks'] += 1
            return None

    @timed('certification')
    def certify(st, launch_site):
        if time.perf_counter() >= deadline:
            raise BudgetExpired()
        if not align_dynamic_departures(st):
            stats['dynamic_launch_bound_rejections'] += 1
            return False
        generated = time.perf_counter()-search_started
        stats['complete_candidates'] += 1
        if not first_complete_candidate:
            first_complete_candidate.append(dict(seconds=generated))
        last_checkpoint.update(phase='certification', seconds=generated)
        finish=max(r.finish_min for r in st.rows.values())
        allocation=_allocation(scene,st.parking,st.rows,{},started,solver_name=solver_name)
        tracks, fractions = {},{}
        runway=next((r for r in scene.runways if launch_site is not None and r.id==launch_site.id),None)
        for aid in sequence:
            tracks[aid],fractions[aid]=build_takeoff_track(runway,step_m=10.)
        actual_departure_order = sorted(sequence, key=lambda aid:st.rows[aid].launch_start_min)
        actual_waves = []
        offset = 0
        for wave_index, size in enumerate(wave_sizes, start=1):
            members = actual_departure_order[offset:offset + size]
            offset += size
            actual_waves.append(dict(
                index=wave_index,
                aircraft_ids=list(members),
                launch_start_min=min(st.rows[aid].launch_start_min for aid in members),
                launch_end_min=max(st.rows[aid].launch_end_min for aid in members),
            ))
        context=dict(execution_contract=CONTRACT,objective_version=OBJECTIVE,
            initial_slots={aid:scene.aircraft_by_id[aid].initial_slot for aid in ids
                           if scene.aircraft_by_id[aid].initial_slot is not None},
            initial_wings={aid:(scene.aircraft_by_id[aid].initial_wings if aid in initial_ids else 'unfolded')
                           for aid in ids},
            initial_engine_on={aid:aid not in initial_ids for aid in ids},
            launch_waves=actual_waves,
            recovery_gate_min=st.t1,service_gate_min=st.t2,
            objective_start_min=origin,objective_elapsed_min=finish-origin,
            launch_order=actual_departure_order,
            static_schedule_v1=dict(final_slots=st.finals,release_min=st.release,
                recovery_gate_min=st.t1,service_gate_min=st.t2,route_catalog_cache=catalog_cache,
                terminal_slots=st.terminal_slots,terminal_headings=st.terminal_headings,
                launch_wave_interval_min=wave_interval_min,
                branch_ordering='bounded_event_dfs',execution_identity=execution_identity,
                transition_model='convex-endpoint-projection',engineering_assumptions=scene.metadata['static_engineering_assumptions']),
            support_resource_assignments=st.assignments,support_sites=st.service_sites,
            explicit_waits=getattr(st,'waits',[]),
            ground_engine_events=st.events,tow_attachments=st.attachments,static_curve_rrt=dict(stats),
            ground_engine_arrangements=st.launch_arrangements)
        # Tractor poses are immutable tuples while a state is copied; a plan keeps lists.
        plan=MissionPlan(scene,allocation,allocation,st.moves,finish,True,(),1,time.perf_counter()-started,
                         takeoff_tracks=tracks,takeoff_roll_fraction=fractions,wing_tasks=tuple(st.wings),
                         mobile_tracks=[dict(item,poses=[list(pose) for pose in item['poses']]) for item in st.mobile],
                         batch_context=context)
        plan.batch_context['optimization_metrics']=metrics(plan)
        dynamic_metrics = dynamic_launch_metrics(plan)
        if dynamic_metrics is not None:
            plan.batch_context['dynamic_launch_evaluation'] = dynamic_metrics
        active_key = candidate_objective_key(plan)
        if active_key is None:
            stats['dynamic_launch_bound_rejections'] += 1
            return False
        # A complete unchanged candidate cannot improve if its exact objective
        # is already tied/worse; this skips work without weakening certification.
        if incumbent.key is not None and active_key >= incumbent.key:
            stats['nonimproving_complete_pruned']+=1
            return
        signature=hashlib.sha256(pickle.dumps((st.rows,st.moves,st.wings,st.events,st.assignments))).hexdigest()
        if signature in candidate_audits:
            stats['duplicate_candidate_pruned']+=1
            return
        candidate_audits.add(signature)
        from .batch_audit import _SweepAuditReuse
        sweep_audit=_SweepAuditReuse(check_budget=check_certification_budget, executor=pooled_audit)
        before=time.perf_counter()
        with phase('certification.audit_plan'):
            audit=audit_plan(scene,plan,_sweep_audit=sweep_audit,_check_budget=check_certification_budget,
                             _executor=pooled_audit)
        if time.perf_counter()>=deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        before=time.perf_counter()
        with phase('certification.clearance'):
            clearance=build_clearance_report(scene,plan,_sweep_audit=sweep_audit)
        plan.batch_context['certification_sweep_reuse']=sweep_audit.summary()
        if time.perf_counter()>=deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        before=time.perf_counter()
        with phase('certification.engine'):
            engine=audit_ground_engine_states(plan,{aid:tuple(EngineAction(**e) for e in es) for aid,es in st.events.items()})
        with phase('certification.rear_sweeps'):
            rear=audit_rear_sweeps(plan,engine['protected_windows'],
                rear_zone=partial(rear_clearance,from_center=True),_check_budget=check_certification_budget,
                _executor=pooled_audit)
        plan.batch_context.update(ground_engine_audit=engine,rear_clearance_audit=rear)
        from .basedata_audit import (audit_support_jobs, audit_site_occupancy,
                                     audit_recovery_intervals, audit_stage_intervals)
        with phase('certification.business'):
            business=audit_support_jobs(plan)
            extra = [audit_site_occupancy(plan), audit_recovery_intervals(plan), audit_stage_intervals(plan)]
            for result in extra:
                business['issues'].extend(result['issues'])
                if result['status'] != 'PASS':
                    business['status'] = result['status']
            plan.batch_context['static_job_audit']=business
        if time.perf_counter() >= deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        issues=list(audit.issues)+list(clearance.violations)+engine['issues']+rear.get('conflicts',[])+business['issues']
        if not audit.ok or not clearance.ok or engine['status']!='PASS' or rear['status']!='PASS' or business['status']!='PASS':
            stats['audit_rejections']+=1
            failures.append(str(issues[:5]))
            emit('候选审计未通过，继续探索：'+str(issues[:2]))
            return False
        report=ScenarioReport(str(source),scene,allocation,plan,None,audit,clearance,(),1,time.perf_counter()-started)
        before=time.perf_counter()
        with phase('certification.snapshot'):
            accepted=incumbent.accept(report,before-search_started,generated,deadline=deadline)
        if time.perf_counter() >= deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        if accepted:
            emit(f'已有可行方案，继续优化：Cmax={metrics(plan)["cmax_min"]:.6f} 分钟；翼态转换 {len(st.wings)} 次')
            if observer is not None and not probe_mode:
                observer.certified(dict(trace=list(st.trace),metrics=metrics(plan),
                    seconds=time.perf_counter()-search_started))
            if anchored and incumbent.key == (0, 0):
                # No launch can be earlier than its original time and later is
                # forbidden, so zero advance is the optimum of the first layer.
                raise _ZeroAdvance('original_launch_times_kept')
        return True

    def departures(st, selected=None):
        return _drain(departure_steps(st, selected))

    def departure_steps(st, selected=None, *, _frontiers=None, _source_final=None):
        if not departure_preconditions(st):
            return False
        completed = False
        for launch_site in ([selected] if selected is not None else launch_sites if sequence else [None]):
            child = copy_state(st)
            child.clock = max([child.clock,child.t1]+list(child.busy.values()))
            if not departure_preconditions(child):
                continue
            child.t2 = max([child.t1]+list(child.busy.values())+
                           [w.end_min for w in child.wings]+[m.end_min for m in child.moves.values()])
            child.finals = {aid:child.positions[aid] for aid in sequence}
            # Terminal slots are a claim about the required final layout; an
            # input without terminal declarations must not produce one, or the
            # terminal audit rejects every candidate.
            if terminal_assignments:
                child.terminal_slots = dict(child.positions)
                child.terminal_headings = {aid:child.world[aid][0].heading_deg for aid in ids}
            for aid in ids:
                if aid not in child.finals:
                    child.rows[aid] = replace(child.rows[aid], finish_min=child.busy[aid])
            child.launch_arrangements = {}
            runway = next((r for r in scene.runways if launch_site is not None and r.id==launch_site.id),None)
            departure_sequence = list(sequence)
            if runway is not None and same_site_departure:
                first_wave = list(waves[0]) if waves else []
                occupant = next((aid for aid in first_wave
                                 if _same_pose(child.world[aid][0], runway.entry_pose)), None)
                if occupant is not None:
                    departure_sequence = [occupant] + [aid for aid in first_wave if aid != occupant]
                    departure_sequence.extend(aid for wave in waves[1:] for aid in wave)
            wave_boundaries = set()
            offset = 0
            for size in wave_sizes[:-1]:
                offset += size
                wave_boundaries.add(offset)
            frontier = None
            if _frontiers is not None:
                frontier = dict(runway=runway.id if runway else None, launched=-1, next_aircraft=None,
                                reached_complete=False, source_final=_source_final, departure_source=None)
                _frontiers.append(frontier)

            def launch_next(state, index):
                if index == len(departure_sequence) and not first_complete_candidate:
                    first_complete_candidate.append(dict(seconds=time.perf_counter()-search_started))
                yield checkpoint('departures', state, rank=(0, 0, 0), launched=index)
                layout_progress(state, rank=(0, 0, 0), launched=index)
                if frontier is not None:
                    if index == len(departure_sequence):
                        frontier.update(reached_complete=True, launched=index, next_aircraft=None,
                            departure_source=dict(diagnostics.context) if diagnostics else None)
                    elif index > frontier['launched']:
                        frontier.update(launched=index, next_aircraft=departure_sequence[index],
                            departure_source=dict(diagnostics.context) if diagnostics else None)
                if index == len(departure_sequence):
                    # A complete candidate gets the remaining global audit budget.
                    if not final_stands_ordered(state):
                        stats['departure_stand_order_rejections'] += 1
                        return False
                    return certify(state,launch_site)
                check()
                aid = departure_sequence[index]
                p,form = state.world[aid]
                occupied = {sid for other,sid in state.positions.items()
                            if other!=aid and other in state.world}
                at_warm = (self_taxi and state.positions.get(aid) in warm_ids
                           and _same_pose(p, scene.slot_by_id[state.positions[aid]].pose))
                extra_tow = False
                if self_taxi:
                    if at_warm:
                        available = [site for site in warm_sites if site.id == state.positions[aid]
                                     and site.id not in occupied
                                     and scene.aircraft_type(aid).name in site.supported_types]
                    elif allow_extra_relocation and aid in extra_relocation_ids:
                        # The failed stand stays unusable; the aircraft waits at its
                        # cut-point origin until one warm-up stand is free.
                        extra_tow = True
                        available = [site for site in warm_sites if site.id not in occupied
                                     and scene.aircraft_type(aid).name in site.supported_types]
                    else:
                        available = []
                else:
                    available = [site for site in warm_sites if site.id not in occupied
                                 and scene.aircraft_type(aid).name in site.supported_types]
                original_warm = anchor_warm_sites.get(aid)
                available.sort(key=lambda site:(site.id != original_warm,
                               math.hypot(p.x-site.pose.x,p.y-site.pose.y)
                               +math.hypot(site.pose.x-runway.entry_pose.x,site.pose.y-runway.entry_pose.y),site.id))
                if not available:
                    stats['departure_skip:no_warm_site'] += 1
                for warm_site in available:
                    yield checkpoint('departure_candidate', state, rank=(0, 0, 0), launched=index)
                    if diagnostics and not probe_mode:
                        diagnostics.checkpoint('warm_departure_choice',state,candidate=dict(
                            id=f'warm:{aid}:{warm_site.id}:{runway.id}',kind='warm_departure',
                            aircraft=aid,target=warm_site.id,runway=runway.id))
                    check()
                    if (_same_pose(warm_site.pose, runway.entry_pose)
                            and not (same_site_departure and index == 0)):
                        stats['departure_skip:runway_pose'] += 1
                        continue
                    if not engine_path_clear(aid,(warm_site.pose,),state.world):
                        stats['departure_skip:engine'] += 1
                        continue
                    if self_taxi and not at_warm:
                        tow_result = route(aid,p,warm_site.pose,state.world,form)
                        if tow_result is None:
                            stats['departure_skip:tow_route'] += 1
                            continue
                    elif not self_taxi:
                        tow_result = route(aid,p,warm_site.pose,state.world,form)
                        if tow_result is None:
                            stats['departure_skip:tow_route'] += 1
                            continue
                    taxi_result = launch_path(aid,warm_site.pose,runway,state.world)
                    if taxi_result is None:
                        stats['departure_skip:taxi_path'] += 1
                        continue
                    candidate = copy_state(state)
                    end = max(candidate.clock,candidate.t2)
                    extra_record = None
                    if self_taxi and extra_tow:
                        begin,end = dispatch(candidate,aid,tow_result,end,'launch_tow',
                                             slot_node(state.positions[aid]),slot_node(warm_site.id),form)
                        extra_record = dict(
                            fromSite=str(state.positions[aid]),
                            toSite=str(warm_site.id),
                            startMin=float(begin),
                            endMin=float(end),
                            lengthM=float(candidate.moves[f'launch_tow:{aid}'].length_m),
                            durationMin=float(tow_result.duration_min),
                        )
                        candidate.positions[aid] = warm_site.id
                        candidate.world[aid] = (tow_result.poses[-1], form)
                        stats['extra_relocation_tows'] += 1
                    elif not self_taxi:
                        _,end = dispatch(candidate,aid,tow_result,end,'launch_tow',
                                         slot_node(candidate.positions[aid]),slot_node(warm_site.id),form)
                    release = scene.aircraft_by_id[aid].takeoff_time_min or 0.
                    wave_launch_min = -math.inf
                    if index in wave_boundaries:
                        previous_wave_end = max(
                            candidate.rows[previous].launch_end_min
                            for previous in departure_sequence[:index]
                        )
                        wave_launch_min = previous_wave_end + wave_interval_min
                    warm_len = warmup_remaining_min.get(aid, 3.)
                    ready_at = ready_not_before_min.get(aid, -math.inf)
                    warm_begin = max(end, ready_at, release-warm_len-taxi_result.duration_min,
                                     wave_launch_min-warm_len-taxi_result.duration_min)
                    warm_end = warm_begin+warm_len
                    candidate.events[aid].append(asdict(EngineAction('warmup',warm_begin,warm_end,warm_site.id)))
                    taxi_end = warm_end+taxi_result.duration_min
                    bound = dynamic_bounds.get(aid)
                    if bound is not None and taxi_end > bound + 1/PRECISION:
                        # This launch already misses its original time, and the
                        # later ones only follow it; nothing can repair the suffix.
                        stats['departure_bound_prunes'] += 1
                        continue
                    candidate.moves[f'launch:{aid}'] = PlannedMovement(aid,'launch',warm_end,taxi_end,
                        taxi_result.poses,taxi_result.length_m,(slot_node(warm_site.id),'runway:'+runway.id),
                        runway.id,'unfolded','taxi_forward',True)
                    finish = taxi_end+runway.launch_duration_min
                    candidate.rows[aid] = replace(candidate.rows[aid],runway_id=runway.id,launch_slot_id=launch_site.id,
                        launch_move_start_min=warm_end,launch_move_end_min=taxi_end,launch_start_min=taxi_end,
                        launch_end_min=finish,finish_min=finish)
                    arrangement = dict(warmup_site=warm_site.id,runway_id=runway.id,
                        launch_taxi_duration_min=taxi_result.duration_min)
                    if extra_record is not None:
                        arrangement['extraTow'] = extra_record
                    candidate.launch_arrangements[aid] = arrangement
                    # Towed departures retain the launch_tow origin as their final stand.
                    if self_taxi:
                        candidate.finals[aid] = warm_site.id
                    candidate.clock = max(candidate.clock,finish+max(GAP,float(
                        scene.metadata['layout_input']['stage_intervals_min'].get('departure',0.))))
                    candidate.world.pop(aid)
                    if (yield from launch_next(candidate,index+1)):
                        return True
                    stats['departure_warm_backtracks'] += 1
                return False

            completed = (yield from launch_next(child,0)) or completed
        if _DEPARTURE_DEBUG:
            trace = {k: v for k, v in sorted(stats.items())
                     if k.startswith('departure_skip:') or k.startswith('departure_warm')}
            if trace:
                emit('离场诊断：' + '，'.join(f'{k.split(":",1)[-1]}={v}' for k, v in trace.items()))
        return completed

    placement_geometry = {}
    placement_bounds = {}
    # Other aircraft footprints seen by one aircraft of one world, keyed by the world's content.
    others_by_world = {}

    def outline_bounds(kind, pose, form, shape):
        key = kind, pose, form
        if key not in placement_bounds:
            placement_bounds[key] = shape.bounds
        return placement_bounds[key]

    @observations.iterate('placements')
    def placements(st, aid, site, kind, form, start, restricted):
        world_key = frozenset(st.world.items())
        by_aircraft = others_by_world.get(world_key)
        if by_aircraft is None:
            if len(others_by_world) >= 256:
                others_by_world.clear()
            by_aircraft = others_by_world[world_key] = {}
        others = by_aircraft.get(aid)
        if others is None:
            others = []
            for other_aid, (other_pose, other_form) in st.world.items():
                if other_aid == aid:
                    continue
                other_kind = scene.aircraft_type(other_aid).name
                other = _buffered_outline(scene, other_kind, other_pose, other_form, 0., stats=cache_stats)
                others.append((other, outline_bounds(other_kind, other_pose, other_form, other)))
            by_aircraft[aid] = others
        definition = scene.aircraft_type(aid)
        poses = (site.pose,) if self_taxi and site.id in warm_ids else poses_by_site[site.id]
        for pose in poses:
            check()
            if (kind != 'recover' and math.hypot(pose.x-start.x, pose.y-start.y) < 1e-7
                    and abs((pose.heading_deg-start.heading_deg+180.) % 360.-180.) < 1e-7):
                continue
            geometry_key = definition.name, pose, form
            if geometry_key not in placement_geometry:
                shape = _buffered_outline(scene, definition.name, pose, form, 0., stats=cache_stats)
                placement_geometry[geometry_key] = (
                    shape,
                    deck.covers(shape.buffer(scene.clearance_m*.5))
                    and shape.distance(island) >= scene.clearance_m,
                    region is not None and shape.intersects(region),
                )
                cache_stats['placement_geometry_misses'] += 1
            else:
                cache_stats['placement_geometry_hits'] += 1
            shape, static_clear, in_region = placement_geometry[geometry_key]
            if (not static_clear or (restricted is not None and in_region)
                    or _placement_neighbor_conflict(
                        shape, outline_bounds(definition.name, pose, form, shape),
                        others, scene.clearance_m)):
                continue
            turn = abs((pose.heading_deg-start.heading_deg+180.) % 360.-180.)*math.pi/180.
            estimate = (math.hypot(pose.x-start.x, pose.y-start.y)
                        + tow[definition.name].aircraft_type.min_turn_radius_m*turn)/45.
            yield Candidate(kind, aid, site.id, form if kind != 'recover' else '', estimate,
                            heading_deg=pose.heading_deg)

    @observations.timed('candidates_for')
    def candidates_for(st, *, recovery_only=False):
        result=[]
        taken=set(st.positions.values())|set(scene.deck_slot_ids)
        if st.recovered<len(fleet):
            plane=fleet[st.recovered]
            fixed_target = recovery_assignments.get(plane.id)
            for site in scene.compatible_slots(plane.id):
                if site.id not in recovery_sites or site.id in taken:
                    continue
                if ((fixed_target is not None and site.id != fixed_target)
                        or (fixed_target is None and site.id in reserved_recovery_sites)):
                    continue
                result.extend(placements(st,plane.id,site,'recover','unfolded',entry,region))
        if recovery_only:
            return result
        for aid in ids[:st.recovered]:
            current=st.world[aid][1]
            target='folded' if current=='unfolded' else 'unfolded'
            cap=scene.metadata['static_wing_capabilities']['W_FOLD' if target=='folded' else 'W_UNFOLD']
            if (len(st.wings)<limits['wing_operations'] and
                    st.last_wing.get(aid)!=(current,_wing_progress(st,aid)) and
                    (cap['allowed_slot_ids'] is None or st.positions[aid] in cap['allowed_slot_ids'])):
                result.append(Candidate('fold' if target=='folded' else 'unfold',aid,st.positions[aid],target,cap['duration_min']))
            if st.t1 is not None and aid not in st.served and st.positions[aid] in supports[aid]:
                result.append(Candidate('serve',aid,st.positions[aid],estimated_min=sum(rules.duration(j,scene.aircraft_by_id[aid]) for j in scene.aircraft_by_id[aid].tasks)))
            if self_taxi and st.t1 is None:
                continue
            for site in scene.compatible_slots(aid):
                if site.id in unavailable or (site.id in taken and site.id != st.positions[aid]):
                    continue
                if 'launch_staging' in site.roles and not (self_taxi and site.id in warm_ids):
                    continue
                fixed_ready = ready_assignments.get(aid)
                if (site.id in ready_ids
                        and ((fixed_ready is not None and site.id != fixed_ready)
                             or (fixed_ready is None and site.id in reserved_ready_sites))):
                    continue
                if (site.id in reserved_terminal_sites
                        and terminal_assignments.get(aid) != site.id):
                    continue
                if st.t1 is not None and aid not in st.served and site.id in supports[aid]:
                    kind='transfer'
                else:
                    kind='aside'
                p=st.world[aid][0]
                # Reorientation at the same centre still needs a real tow path.
                result.extend(placements(st,aid,site,kind,current,p,region if st.release is None else None))
        if (st.t1 is not None and len(st.served)==len(ids)
                and all(st.world[a][1]=='unfolded' and (
                    st.positions[a] in scene.metadata['static_ready_slot_ids']
                    or extra_origin_ok(st, a)) for a in sequence)
                and departure_preconditions(st)):
            if sequence:
                result.extend(Candidate('depart',target=s.id) for s in launch_sites)
            else:
                result.append(Candidate('depart'))
        events=[end for row in st.rows.values() for end in row.task_ends.values() if end>st.clock+1e-7]
        events += [end for end in st.busy.values() if end>st.clock+1e-7]
        def anchor_when(c):
            # The minute the original plan performed this operation; inf when it did not.
            if c.kind=='serve':
                return serve_order_min.get(c.aircraft,math.inf)
            if c.kind in {'transfer','aside','fold','unfold'}:
                operation=next_anchor(st,c.aircraft)
                if operation:
                    when,kind,target=operation
                    if (target==c.target if kind=='move' else target==c.to_form):
                        return when
            if c.kind=='depart':
                return anchor_depart_min
            return math.inf
        broken, freeing = set(), set()
        def repair_rank(c):
            # 0: an affected aircraft moves where it can be served, or is served;
            # 1: another aircraft leaves a stand such an aircraft needs;
            # 2: a serviced aircraft returns to the stand the original plan keeps it on.
            if c.kind in {'transfer','serve'}:
                if c.aircraft in broken and anchor_when(c)==math.inf:
                    return 0
                return None
            if c.kind!='aside':
                return None
            here = st.positions.get(c.aircraft)
            if c.target==here:
                return None
            if c.aircraft in broken:
                return None
            if here in freeing:
                return 1
            # Only an aircraft the search itself moved off the original plan
            # is sent back; the original plan's own moves keep their minute.
            return 2 if (c.aircraft in getattr(st,'anchor_off',()) and final_sites.get(c.aircraft)==c.target) else None
        def due(c):
            # The original minute of an anchored operation; for a repair the
            # first minute its aircraft is free; otherwise never.
            when=anchor_when(c)
            if when<math.inf or repair_rank(c) is None:
                return when
            return max(st.clock,st.busy.get(c.aircraft,st.clock))
        if anchored:
            # An aircraft that still has work but can no longer be served where
            # the original plan keeps it, or whose original operation has failed.
            broken = anchor_failures | set(getattr(st,'anchor_broken',()))
            broken.update(aid for aid in ids if anchor_jobs.get(aid) and aid not in st.served
                          and st.positions.get(aid) not in supports[aid])
            # The stands such an unserviced aircraft could use.
            freeing = set().union(*(supports[aid] for aid in broken if aid not in st.served))
            # Nothing runs before its own minute; the search waits for the next
            # one instead of guessing.
            upcoming=[due(c) for c in result if st.clock+1e-7<due(c)<math.inf]
            moments=([min(events)+GAP] if events else [])+upcoming
            if moments and min(moments)>st.clock:
                result.append(Candidate('wait',estimated_min=min(moments)-st.clock))
        elif events:
            result.append(Candidate('wait',estimated_min=min(events)+GAP-st.clock))
        def priority(c):
            if c.kind=='wait':return (1 if len(st.served)==len(ids) else 5,'',0.,'')
            if c.kind=='depart':return (-1,'',0.,c.target)
            site=scene.slot_by_id[c.target]
            if c.kind=='recover':return (0,level_inversions(st,c.aircraft,c.target),site.id not in supports[c.aircraft],c.estimated_min,c.target)
            if c.kind=='serve':return (0,c.aircraft,0.,c.target)
            final_priority=final_action_priority(scene,st,c)
            if final_priority is not None:
                return (final_priority,level_inversions(st,c.aircraft,c.target),c.aircraft,c.estimated_min,c.target)
            blocking=(c.aircraft in st.served and st.positions[c.aircraft] in support_ids
                      and len(st.served)<len(ids))
            rank=1 if c.kind=='transfer' else 2 if c.kind=='aside' and blocking else 3 if c.kind in {'fold','unfold'} else 4
            return (rank,level_inversions(st,c.aircraft,c.target),c.aircraft,c.estimated_min,c.target)
        if not anchored:
            return sorted(result,key=priority)
        def anchored_priority(c):
            # Due original operations, then repairs that can start now, then the
            # wait, then everything with a minute of its own in time order, then
            # the rest.  The kind keeps unlike priority tuples from being compared.
            when, rank = due(c), repair_rank(c)
            kind = {'serve':0,'transfer':1,'aside':2,'fold':3,'unfold':3,'depart':4}.get(c.kind,5)
            if c.kind=='wait':
                return (2,st.clock+c.estimated_min,0,0,'',0.,'')
            if when<=st.clock+1e-7:
                if rank is None or anchor_when(c)<math.inf:
                    return (0,when,0,kind,*priority(c))
                return (1,rank,0,kind,*priority(c))
            if when==math.inf:
                return (4,0.,0,kind,*priority(c))
            return (3,when,-1 if rank is None else rank,kind,*priority(c))
        return sorted(result,key=anchored_priority)

    def next_anchor(st, aircraft):
        # The original plan's next operation of this aircraft that the search
        # has not done yet: [minute, move|wing, target].
        queue = anchor_queue.get(aircraft)
        if queue:
            index = getattr(st,'anchor_cursor',{}).get(aircraft,0)
            if index < len(queue):
                return queue[index]
        return None

    def next_anchor_wing(st, aircraft, to_form):
        # The minute of this aircraft's next wing change in the original plan,
        # when that change is this one.
        operation = next_anchor(st, aircraft)
        if operation and operation[1]=='wing' and operation[2]==to_form:
            return operation[0]
        return None

    def consume_anchor(st, aircraft, kind, target):
        # The original plan's next operation of this aircraft has just been done.
        operation = next_anchor(st, aircraft)
        if anchored and operation and operation[1]==kind and operation[2]==target:
            st.anchor_cursor = {**st.anchor_cursor, aircraft: getattr(st,'anchor_cursor',{}).get(aircraft,0)+1}

    def execute(st,c,depth):
        aid=c.aircraft
        if c.kind=='wait':
            first=st.clock;st.clock+=c.estimated_min
            st.waits=[*getattr(st,'waits',[]),dict(start_min=first,end_min=st.clock)]
            return st
        if c.kind=='depart':
            return False if departures(st,scene.slot_by_id.get(c.target)) else None
        if c.kind in {'fold','unfold'}:
            original = next_anchor_wing(st,aid,c.to_form) if anchored else None
            if not change(st,aid,c.to_form,at=original):
                if original is not None:
                    anchor_failures.add(aid)
                return None
            consume_anchor(st,aid,'wing',c.to_form)
            return st
        if c.kind=='serve':
            return st if serve(st,aid) else None
        site=scene.slot_by_id[c.target]
        target_pose = _target_pose(scene, c)
        if c.kind=='recover':
            plane=scene.aircraft_by_id[aid]
            stats['recovery_attempt_'+aid]+=1
            result=route(aid,entry,target_pose,st.world,'unfolded',candidate_guide(c),forward=self_taxi)
            if result is None:return None
            if not spec.get('recovery_rollout_exempt',True) and region is not None and _sweep(scene,plane.type_name,result.poses,form='unfolded',margin=0.).intersects(region):
                stats['restricted_recovery_rejections']+=1
                return None
            previous=(st.rows[ids[st.recovered-1]].recovery_start_min
                      if st.recovered > initial_count else -math.inf)
            begin=max(st.clock,plane.arrival_time_min,previous+scene.recovery_interval_min)
            st.moves[f'landing:{aid}']=PlannedMovement(aid,'landing',begin,begin,(entry,),0.,('recovery_entry','recovery_entry'),None,'unfolded','taxi_forward',True)
            if self_taxi:
                if result.length_m <= 1e-7 or result.duration_min <= 1e-7:
                    return None
                end = begin + result.duration_min
                st.moves[f'recovery:{aid}'] = PlannedMovement(
                    aid,'recovery',begin,end,result.poses,result.length_m,
                    ('recovery_entry',slot_node(site.id)),None,'unfolded','taxi_forward',True)
                st.events[aid] = [asdict(EngineAction('shutdown',end,end+1.,site.id))]
            else:
                st.events[aid]=[asdict(EngineAction('shutdown',begin,begin+1.,site.id))]
                _,end=dispatch(st,aid,result,begin+1.+GAP,'recovery','recovery_entry',slot_node(site.id),'unfolded')
            st.rows[aid]=AircraftSchedule(aid,site.id,'',begin,end,{}, {},end+1.,None,None,None,None,end+1.)
            st.world[aid]=result.poses[-1],'unfolded';st.positions[aid]=site.id;st.parking[aid]=site.id
            st.busy[aid]=end+1.;st.clock=max(st.clock,end+1.+GAP);st.recovered+=1
            if st.recovered==len(fleet):
                st.t1=max(st.busy.values());st.release=max(r.recovery_start_min for r in st.rows.values())
            return st
        p,form=st.world[aid]
        result=route(aid,p,target_pose,st.world,form)
        if result is None:
            if anchored and c.kind in {'transfer','aside'}:
                operation = next_anchor(st,aid)
                if operation and operation[1]=='move' and operation[2]==c.target:
                    anchor_failures.add(aid)
            return None
        desired=max(st.clock,st.busy[aid])
        if region is not None and (st.release is None or desired<st.release-1e-7) and _sweep(scene,scene.aircraft_type(aid).name,result.poses,form=form,margin=0.).intersects(region):
            stats['restricted_transfer_rejections']+=1
            return None
        _,end=dispatch(st,aid,result,desired,'relocate' if aid not in st.served else 'relocate_step',slot_node(st.positions[aid]),slot_node(site.id),form)
        st.positions[aid]=site.id;st.world[aid]=result.poses[-1],form;st.busy[aid]=end+1.
        if anchored:
            operation = next_anchor(st,aid)
            if not (operation and operation[1]=='move' and operation[2]==c.target):
                st.anchor_off = {*getattr(st,'anchor_off',()),aid}
        consume_anchor(st,aid,'move',c.target)
        return st

    @observations.timed('state_identity')
    def state_identity(st, context):
        # Observation history does not change physical future equivalence.
        snapshot = copy.copy(st)
        snapshot.trace = []
        return hashlib.sha256(pickle.dumps((snapshot, context))).hexdigest()

    @observations.timed('candidate_decision')
    def decision(st, candidates, phase, depth, resume, *, pending=(), park_index=None):
        check()
        candidates = list(candidates)
        before = time.perf_counter()
        pending = tuple(sorted(pending))
        context = (phase, depth, pending, park_index, incumbent.key)
        observing = observer is not None and not probe_mode
        physical_id = None
        if scorer is not None or observing:
            physical_id = state_identity(st, context)
            stats['state_identity_microseconds'] += round((time.perf_counter()-before)*1e6)
        else:
            stats['state_identity_microseconds'] += 0
        rows = glob = None
        if scorer is not None or observing:
            before = time.perf_counter()
            rows, glob = features(scene,st,candidates,incumbent,deadline-time.perf_counter(),budget,entry,
                                  phase=phase,pending=pending)
            stats['feature_microseconds'] += round((time.perf_counter()-before)*1e6)
        # The observation id binds budget/incumbent features; deterministic random
        # ordering uses the physical state id rather than wall-clock jitter.
        observation_id = (hashlib.sha256(pickle.dumps((physical_id,rows,glob))).hexdigest()
                          if observing else None)
        order = list(range(len(candidates)))
        if scorer is not None and candidates:
            before = time.perf_counter()
            order = validate_order(scorer.order(rows,glob,physical_id),len(candidates))
            stats['inference_microseconds'] += round((time.perf_counter()-before)*1e6)
            stats['scoring_calls_'+phase] += 1
        if geometric_ranking and scorer is None and dynamic_profile is None and phase == 'construct_recover':
            from .static_layout import path_proxy_rank
            ranks = {}
            for index, candidate in enumerate(candidates):
                check()
                start = entry if candidate.kind == 'recover' else st.world[candidate.aircraft][0]
                _, _, obstacles = _query_obstacles(
                    scene, candidate.aircraft, st.world, obstacle_sets, stats=cache_stats)
                ranks[index] = path_proxy_rank(start, _target_pose(scene, candidate), deck, obstacles)
                stats['proxy_rank_' + str(ranks[index])] += 1
            order.sort(key=lambda index: (*parking_priority(st, candidates[index]), ranks[index]))
        index_by_object = {id(candidate):index for index,candidate in enumerate(candidates)}
        order = [index_by_object[id(candidate)]
                 for candidate in heading_coverage_order([candidates[index] for index in order])]
        if phase == 'construct_recover' and scorer is None and not probe_mode and incumbent.report is None:
            leading = order[:3] if diagnostics else None
            if bandit is not None:
                bandit.rank(candidates, order, st.recovered-initial_count)
            if diagnostics:
                diagnostics.write('recovery_candidate_order', recovered=st.recovered,
                    heuristic=[candidates[i].identity for i in leading],
                    ordered=[candidates[i].identity for i in order[:3]])
        check()
        stats['full_candidates'] += len(candidates)
        stats['decisions_'+phase] += 1
        for c in candidates:
            stats['candidate_kind_'+c.kind] += 1
            if c.target and is_free_recovery_site(scene.slot_by_id[c.target]):
                stats['free_recovery_'+c.kind+'_candidates'] += 1
            if st.t1 is None and c.kind in {'fold','unfold'}:
                stats['pre_t1_wing_candidates'] += 1
        event = None
        if observing:
            event = dict(state_id=observation_id,search_state_id=physical_id,phase=phase,depth=depth,
                pending=pending,park_index=park_index,after_t1=st.t1 is not None,recovered=st.recovered,
                has_incumbent=incumbent.report is not None,incumbent_key=incumbent.key,
                candidate_ids=[c.identity for c in candidates],candidates=[asdict(c) for c in candidates],
                rows=rows,global_features=glob,order=order,full_count=len(candidates),
                limits=dict(limits),contract=CANDIDATE_CONTRACT,search_contract=SEARCH_CONTRACT)
            observer.decision(event,lambda indices,seconds:probe(st,depth,[candidates[i] for i in indices],
                                                                 seconds,resume,event))
        return event,[candidates[i] for i in order]

    def selected(st, candidate, depth, event):
        if diagnostics and not probe_mode:
            diagnostics.checkpoint('candidate',st,candidate=candidate)
            candidate_context = dict(diagnostics.context)
        if observer is not None and not probe_mode:
            candidate_id = candidate.identity
            st.trace.append((event['state_id'],candidate_id))
        result = execute(st,candidate,depth)
        if diagnostics and not probe_mode:
            diagnostics.write('candidate_result',context=candidate_context,
                outcome='returned_none_or_false' if result is None or result is False else 'operation_returned_success')
        if result is None or result is False:
            stats['candidate_validation_unknown_or_rejected'] += 1
        else:
            stats['executable_candidates'] += 1
            if candidate.kind=='recover':
                stats['recovery_executed_'+candidate.aircraft]+=1
            if observer is not None and not probe_mode:
                validation = ('necessary_path_checks_passed'
                              if candidate.kind in {'recover','transfer','aside','depart'}
                              else 'operation_checks_passed')
                observer.executed(dict(state_id=event['state_id'],candidate_id=candidate_id,
                    candidate=asdict(replace(candidate, validation=validation)),
                    phase=event['phase'],validation=validation))
        return result

    def finished(event, retained, owners=None):
        if observer is not None and not probe_mode:
            observer.finished(dict(state_id=event['state_id'],phase=event['phase'],
                                   retained_count=retained,targets_considered=dict(owners or {})))

    def probe(st,depth,requested,seconds,resume,event):
        nonlocal stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners
        nonlocal incumbent,deadline,search_started,probe_mode,candidate_audits,budget,diagnostics
        nonlocal construction,chain_memo,progress,construct_reason
        nonlocal local_deadlines,pending_paths,active_layout,deferred_layouts,retired_paths,query_attempts,query_generation,started_attempts,last_checkpoint,first_complete_candidate,continuation_records
        if seconds<=0 or len(requested)<2:return []
        if deadline-time.perf_counter()<len(requested)*seconds+1.:
            return []
        saved=(stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners,
               incumbent,deadline,search_started,probe_mode,candidate_audits,budget,
               construction,chain_memo,progress,construct_reason)
        saved_local_deadlines = local_deadlines
        saved_pending_paths = pending_paths
        saved_active_layout = active_layout
        saved_deferred_layouts = deferred_layouts
        saved_query_state = retired_paths, query_attempts, query_generation, started_attempts, last_checkpoint, first_complete_candidate, continuation_records
        state_digest=hashlib.sha256(pickle.dumps(st)).hexdigest()
        cache_digest=hashlib.sha256(pickle.dumps((query_cache,dominance,conversion_cache,state_labels))).hexdigest()
        construction_digest=hashlib.sha256(pickle.dumps((construction,chain_memo,progress,construct_reason))).hexdigest()
        initial_key=incumbent.key
        saved_diagnostics = diagnostics
        diagnostics = None
        base_history=len(incumbent.history);outcomes=[]
        try:
            for c in requested:
                began=time.perf_counter();deadline=began+seconds;search_started=began;probe_mode=True;budget=seconds
                local_deadlines=[]
                pending_paths={}
                active_layout=None
                deferred_layouts=deque()
                retired_paths=[];query_attempts=dict(saved_query_state[1]);query_generation=list(saved_query_state[2])
                started_attempts=dict(saved_query_state[3]);last_checkpoint=dict(saved_query_state[4]);first_complete_candidate=list(saved_query_state[5])
                continuation_records=[]
                stats=Counter();cache_stats=Counter();query_cache=dict(saved[2])
                dominance=defaultdict(list,{k:list(v) for k,v in saved[3].items()})
                conversion_cache=dict(saved[4]);state_labels=copy.deepcopy(saved[5]);planners={}
                incumbent=copy.deepcopy(saved[7],{id(scene):scene});candidate_audits=set(saved[11])
                construction=Counter(saved[13]);chain_memo=set(saved[14]);progress=dict(saved[15])
                progress['improved_at']=began;construct_reason=list(saved[16])
                reason='finite_subtree_exhausted'
                try:
                    resume(copy_state(st),c,event)
                except (BudgetExpired, LocalBudgetExpired):
                    reason='budget_unknown'
                except _ConstructionExhausted as error:
                    reason=str(error)
                elapsed=time.perf_counter()-began
                new=incumbent.history[base_history:]
                outcomes.append(dict(candidate_id=c.identity,phase=event['phase'],budget_seconds=seconds,wall_seconds=elapsed,
                    initial_state_sha256=state_digest,initial_cache_sha256=cache_digest,initial_incumbent_key=initial_key,
                    outcome='certified_improvement' if new else 'unknown',termination=reason,
                    best_key=incumbent.key,first_new_certified_seconds=new[0]['certified_seconds'] if new else None,
                    statistics=dict(stats),cache=dict(cache_stats)))
                if time.perf_counter()>=saved[8]:break
        finally:
            diagnostics = saved_diagnostics
            (stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners,
             incumbent,deadline,search_started,probe_mode,candidate_audits,budget,
             construction,chain_memo,progress,construct_reason)=saved
            local_deadlines = saved_local_deadlines
            pending_paths = saved_pending_paths
            active_layout = saved_active_layout
            deferred_layouts = saved_deferred_layouts
            retired_paths,query_attempts,query_generation,started_attempts,last_checkpoint,first_complete_candidate,continuation_records = saved_query_state
        if (state_digest!=hashlib.sha256(pickle.dumps(st)).hexdigest() or initial_key!=incumbent.key or
                cache_digest!=hashlib.sha256(pickle.dumps((query_cache,dominance,conversion_cache,state_labels))).hexdigest()):
            raise RuntimeError('Exact branch probe mutated its parent state/incumbent/cache')
        if construction_digest!=hashlib.sha256(pickle.dumps((construction,chain_memo,progress,construct_reason))).hexdigest():
            raise RuntimeError('Exact branch probe mutated its parent construction context')
        stats['probe_groups']+=1;stats['probe_microseconds']+=round(sum(o['wall_seconds'] for o in outcomes)*1e6)
        check()
        return outcomes

    def search(st,depth=0):
        check();stats['search_nodes']+=1
        if stats['search_nodes']%500==0 and not probe_mode:
            emit(f'搜索进度：节点 {stats["search_nodes"]}，回收 {st.recovered}/{len(ids)}，保障 {len(st.served)}/{len(ids)}，认证解 {incumbent.report is not None}')
        if stats['search_nodes']>limits['nodes']:raise BudgetExpired('node_limit')
        if depth>=limits['depth']:
            stats['depth_limit']+=1
            return
        if dynamic_bounds and st.clock > min(dynamic_bounds.values()) + 1/PRECISION:
            # No launch can start before the clock, so the aircraft with the
            # earliest bound can no longer be on time, nor can any later one.
            stats['launch_bound_pruned']+=1
            return
        stats['max_recovered']=max(stats['max_recovered'],st.recovered)
        if st.recovered==len(fleet) and _dominated(st,state_labels,depth):
            stats['state_dominance_pruned']+=1;return
        if (dynamic_profile is None and incumbent.key is not None
                and round((st.clock-origin)*1e6)>incumbent.key[0]):
            stats['bound_pruned']+=1;return
        before=time.perf_counter();candidates=candidates_for(st)
        stats['candidate_generation_microseconds']+=round((time.perf_counter()-before)*1e6)
        if not candidates:return
        def resume(child,c,event):
            executed=selected(child,c,depth,event)
            if executed is not None and executed is not False:
                search(executed,depth+1)
            return executed
        event,ordered=decision(st,candidates,'event',depth,resume)
        per_owner=defaultdict(set);admitted=0
        for c in ordered:
            check()
            if c.kind=='recover':
                if c.target not in per_owner[c.aircraft] and len(per_owner[c.aircraft])>=limits['recovery_sites']:
                    stats['recovery_site_limit']+=1;continue
            if c.kind in {'transfer','aside'}:
                if c.target not in per_owner[c.aircraft] and len(per_owner[c.aircraft])>=limits['transfer_sites']:
                    stats['transfer_site_limit']+=1;continue
            executed=resume(copy_state(st),c,event)
            if executed is not None and executed is not False:
                admitted+=1
                if c.kind in {'recover','transfer','aside'}:
                    per_owner[c.aircraft].add(c.target)
            if admitted>=limits['branch_cap']:
                stats['branch_limit']+=1;break
        finished(event,admitted,{aid:len(sites) for aid,sites in per_owner.items()})

    initial=SearchState(clock=origin)
    if anchored:
        # How many of each aircraft's original operations the search has consumed,
        # and which aircraft can no longer follow the original job schedule.
        initial.anchor_cursor = {}
        initial.anchor_broken = set()
        initial.anchor_off = set()
    for a in scene.deck_aircraft:
        initial.world[a.id]=scene.slot_by_id[a.slot_id].pose,a.wings
    if initial_fleet:
        initial.recovered = initial_count
        if all_initial:
            initial.t1 = initial.release = origin
        for aircraft in initial_fleet:
            slot_id = aircraft.initial_slot
            initial.world[aircraft.id] = scene.initial_pose(aircraft), aircraft.initial_wings
            initial.positions[aircraft.id] = slot_id
            initial.parking[aircraft.id] = slot_id
            initial.rows[aircraft.id] = AircraftSchedule(
                aircraft.id, slot_id, '', origin, origin, {}, {}, origin,
                None, None, None, None, origin,
            )
            initial.busy[aircraft.id] = origin
            initial.events[aircraft.id] = []
    for r in scene.metadata.get('basedata',{}).get('moveres',()):
        if r['type']=='R015':
            initial.tugs[str(r['id'])]=scene.slot_by_id[r['cspos']].pose,0.,float(r['speed'])
    if not initial.tugs:
        raise ValueError('静态调度需要真实 R015 牵引资源')
    # --- construction phase -------------------------------------------------------
    # a+b flow rebuilt on this executor's own primitives: which candidates to run is
    # decided here; every recovery, transfer, service and launch still goes through
    # the executor's execute()/departures()/certify(), so the contract, the audits
    # and the incumbent snapshot are exactly the ones the branch already ships.
    #
    # Self-support-first parking with exit pruning (rho1), then the support chain of
    # stand claims and yields (rho2).  It runs before the event DFS so that a
    # complete, certified plan exists early.
    waiting = [s for s in scene.slots if s.id in ready_ids and s.id not in support_ids and s.id not in unavailable]
    work = {aid: sum(rules.duration(j, scene.aircraft_by_id[aid]) for j in scene.aircraft_by_id[aid].tasks)
            for aid in ids}
    construction = Counter()
    chain_memo = set()
    construct_reason = ['constructive_complete']
    #   off     : the event DFS alone, exactly as before
    #   only    : construction; return as soon as a plan is certified
    #   improve : construction (default for the heuristic entry), then keep enumerating
    #             layouts and chains and keep whatever certifies better, until the tree
    #             is exhausted or no better plan certifies for a while
    #   first   : construction, then the event DFS keeps the remaining budget
    construct_mode = os.environ.get('STATIC_DECK_CONSTRUCT') or 'improve'
    if construct_mode not in {'first', 'only', 'improve', 'off'}:
        raise ValueError('STATIC_DECK_CONSTRUCT 必须是 first / only / improve / off')
    bandit = (_RecoveryBandit(len(inbound_fleet), entry.heading_deg, local_seconds['query'])
              if os.environ.get('STATIC_DECK_RECOVERY_BANDIT') == '1'
              and inbound_fleet and self_taxi and scorer is None and construct_mode in {'first', 'only'}
              else None)
    improving = construct_mode == 'improve'
    layout_cap = int(os.environ.get('STATIC_DECK_LAYOUT_CAP') or (400 if improving else 40))
    chain_cap = int(os.environ.get('STATIC_DECK_CHAIN_NODES') or (20000 if improving else 4000))
    stagnation_s = float(os.environ.get('STATIC_DECK_STAGNATION_S') or 60.)
    exit_prune = os.environ.get('STATIC_DECK_EXIT_PRUNE', '1') == '1'
    if layout_cap < 1 or chain_cap < 1 or not math.isfinite(stagnation_s) or stagnation_s <= 0:
        raise ValueError('构造布局/节点上限及停滞秒数必须为正数')
    progress = dict(certified=0, improved_at=math.inf)
    deferred_layouts = deque()
    default_layout_slice = min(local_seconds['layout'], max(15., min(60., budget * .06)))
    layout_slice_seconds = min(local_seconds['layout'],float(os.environ.get(
        'STATIC_DECK_LAYOUT_SLICE_SECONDS',default_layout_slice)))
    layout_resume_burst = int(os.environ.get('STATIC_DECK_LAYOUT_RESUME_BURST','2'))
    if (not math.isfinite(layout_slice_seconds) or layout_slice_seconds <= 0
            or layout_resume_burst < 0 or layout_resume_burst > 4):
        raise ValueError('静态布局切片秒数必须为正，续搜burst必须在0到4之间')
    layout_idle_seconds = max(10., min(30., layout_slice_seconds * .5))


    class _ConstructionExhausted(Exception):
        pass


    class _ZeroAdvance(Exception):
        pass


    def _stagnation():
        if incumbent.report is not None and time.perf_counter() - progress['improved_at'] > stagnation_s:
            raise _ConstructionExhausted('constructive_stagnant')


    def parking_priority(st, candidate):
        return (level_inversions(st, candidate.aircraft, candidate.target),
                candidate.target not in supports[candidate.aircraft],
                'recovery_slot' not in scene.slot_by_id[candidate.target].roles,
                abs((candidate.heading_deg-scene.slot_by_id[candidate.target].pose.heading_deg+180.) % 360.-180.) > 1e-7)

    @observations.timed('parking_candidates')
    def parking_candidates(st, plane):
        # Reuse the exact same cheap eligibility checks as the event search.
        options = candidates_for(st, recovery_only=True)
        options.sort(key=lambda c: (*parking_priority(st, c), c.estimated_min, c.target))
        return options


    recovery_endpoint_shapes = {}

    @observations.timed('recovery_capacity')
    def recovery_capacity(st, candidate):
        """Necessary remaining-slot matching for this fixed construction prefix."""
        began = time.perf_counter()
        construction['capacity_precheck_calls'] += 1
        try:
            future = fleet[st.recovered+1:]
            if not future:
                return True
            occupied = set(st.positions.values()) | set(scene.deck_slot_ids) | {candidate.target}
            obstacles = [_buffered_outline(scene,scene.aircraft_type(aid).name,pose,form,0.,stats=cache_stats)
                         for aid,(pose,form) in st.world.items()]
            obstacles.append(_buffered_outline(scene,scene.aircraft_type(candidate.aircraft).name,
                                                _target_pose(scene,candidate),'unfolded',0.,stats=cache_stats))
            from shapely.geometry import Point
            from shapely.ops import unary_union
            from shapely.errors import ShapelyError
            try:
                blocked = unary_union(obstacles).buffer(scene.clearance_m)
            except ShapelyError:
                blocked = None
                construction['capacity_connectivity_unknown'] += 1
            options = {}
            connectivity = {}
            future_fixed_targets = {
                recovery_assignments[plane.id]
                for plane in future
                if plane.id in recovery_assignments
            }
            for plane in future:
                check()
                available = []
                if plane.type_name not in connectivity:
                    component = None
                    disconnected = False
                    before = time.perf_counter()
                    try:
                        radius = _inscribed_radius(scene.aircraft_type(plane.id),'unfolded')
                        if blocked is not None and radius > 0.:
                            construction['capacity_component_checks'] += 1
                            free = tow[plane.type_name]._allowed.context.buffer(-radius).difference(blocked.buffer(radius))
                            disconnected = free.is_empty
                            if free.geom_type=='MultiPolygon':
                                component = next((part for part in free.geoms if part.covers(Point(entry.x,entry.y))),None)
                    except ShapelyError:
                        construction['capacity_connectivity_unknown'] += 1
                    finally:
                        construction['capacity_component_microseconds'] += round((time.perf_counter()-before)*1e6)
                    connectivity[plane.type_name] = component, disconnected
                component, disconnected = connectivity[plane.type_name]
                fixed_target = recovery_assignments.get(plane.id)
                for site in scene.compatible_slots(plane.id):
                    if site.id not in recovery_sites or site.id in occupied:
                        continue
                    if ((fixed_target is not None and site.id != fixed_target)
                            or (fixed_target is None and site.id in future_fixed_targets)):
                        continue
                    if disconnected or (component is not None and not component.covers(Point(site.pose.x,site.pose.y))):
                        construction['capacity_connectivity_edges_pruned'] += 1
                        continue
                    key = plane.type_name,site.id
                    if key not in recovery_endpoint_shapes:
                        shapes = []
                        for pose in poses_by_site[site.id]:
                            check()
                            shape = _buffered_outline(scene,plane.type_name,pose,'unfolded',0.,stats=cache_stats)
                            if (deck.covers(shape.buffer(scene.clearance_m*.5))
                                    and shape.distance(island)>=scene.clearance_m
                                    and (region is None or not shape.intersects(region))):
                                shapes.append(shape)
                        recovery_endpoint_shapes[key] = shapes
                    if any(all(shape.distance(other)>=scene.clearance_m for other in obstacles)
                           for shape in recovery_endpoint_shapes[key]):
                        available.append(site.id)
                options[plane.id] = available
            matching = {}
            def augment(plane, seen):
                for sid in options[plane.id]:
                    if sid in seen:
                        continue
                    seen.add(sid)
                    if sid not in matching or augment(matching[sid],seen):
                        matching[sid] = plane
                        return True
                return False
            for plane in sorted(future,key=lambda plane:len(options[plane.id])):
                if not augment(plane,set()):
                    construction['capacity_precheck_pruned'] += 1
                    construction['capacity_unmatched_'+plane.id] += 1
                    return False
            return True
        finally:
            construction['capacity_precheck_microseconds'] += round((time.perf_counter()-began)*1e6)

    def validated_paths(st, ordered, *, targets, site_limit, prefix_check=None, path_feedback=None):
        for item in path_steps(st,ordered,targets=targets,site_limit=site_limit,prefix_check=prefix_check,
                               path_feedback=path_feedback):
            if isinstance(item,Candidate):
                yield item

    def path_steps(st, ordered, *, targets, site_limit, prefix_check=None, path_feedback=None):
        # Bounded preheat follows ranking. Unknown paths do not consume the
        # per-owner successful-target cap or turn into infeasibility proofs.
        batch_size=max(1,pool_workers)
        deferred = []
        def eligible(c):
            return c.target in targets[c.aircraft] or len(targets[c.aircraft])<site_limit
        for offset in range(0,len(ordered),batch_size):
            portion=ordered[offset:offset+batch_size]
            batch=[c for c in portion if eligible(c) and (prefix_check is None or prefix_check(c))]
            stats['target_site_limit_pruned']+=len(portion)-len(batch)
            def source(c):
                # A recovery candidate has not entered the deck state yet; its
                # source is the common recovery entry, while all other actions
                # start from the aircraft's current world pose.
                return ((entry, 'unfolded') if c.kind == 'recover'
                        else st.world[c.aircraft])
            if diagnostics and not probe_mode:
                diagnostics.checkpoint('prewarm_batch',st)
            pool_candidates = [c for c in batch if not (self_taxi and c.kind == 'recover')]
            prewarm([(c.aircraft,source(c)[0],_target_pose(scene,c),
                      st.world,source(c)[1],candidate_guide(c)) for c in pool_candidates], pool_candidates)
            for c in batch:
                yield checkpoint('path_candidate', st, candidate=c)
                if not eligible(c):
                    stats['target_site_limit_pruned']+=1
                    continue
                start,form=source(c)
                observation = [] if path_feedback is not None else None
                has_path = None
                probing = (self_taxi and c.kind == 'recover'
                           and 0 < local_seconds['query_probe'] < local_seconds['query'])
                try:
                    has_path = route(c.aircraft,start,_target_pose(scene,c),st.world,form,candidate_guide(c),
                                     forward=self_taxi and c.kind == 'recover',
                                     path_observation=observation,
                                     query_seconds=local_seconds['query_probe'] if probing else None) is not None
                finally:
                    if observation:
                        path_feedback(c, observation[0], has_path)
                if has_path:
                    yield c
                else:
                    stats['construction_path_unknown']+=1
                    if probing:
                        deferred.append(c)
        # Cheap failures keep their place in a full-budget fallback, never an infeasibility label.
        for c in deferred:
            if not eligible(c):
                continue
            yield checkpoint('path_retry', st, candidate=c)
            stats['query_probe_full_retries'] += 1
            observation = [] if path_feedback is not None else None
            has_path = None
            try:
                has_path = route(c.aircraft, entry, _target_pose(scene, c), st.world, 'unfolded',
                                 candidate_guide(c), forward=True, path_observation=observation) is not None
            finally:
                if observation:
                    path_feedback(c, observation[0], has_path)
            if has_path:
                yield c

    def chain_step(st, pending, depth):
        return _drain(chain_steps(st, pending, depth))

    def chain_steps(st, pending, depth):
        yield checkpoint('support', st)
        layout_progress(st)
        check();_stagnation()
        if construction['chain_nodes']>=chain_cap:
            raise _ConstructionExhausted('constructive_chain_node_limit')
        if depth>6*len(ids)+12:
            construction['depth_limit']+=1;return False
        construction['chain_nodes']+=1
        unknown_before = cache_stats['query_unknown']
        key=state_identity(st,('chain',tuple(sorted(pending)),depth))
        if key in chain_memo:return False
        if not pending:
            before=len(incumbent.history)
            yield from final_steps(st,0,set(),[0])
            completed=len(incumbent.history)-before
            construction['complete']+=completed
            if len(incumbent.history)>progress['certified']:
                progress['certified']=len(incumbent.history)
                progress['improved_at']=time.perf_counter()
            return incumbent.report is not None and not improving

        before=time.perf_counter()
        menu=candidates_for(st)
        construction['candidate_generation_microseconds']+=round((time.perf_counter()-before)*1e6)
        claims=[c for c in menu if c.kind=='transfer' and c.aircraft in pending]
        counts=Counter(c.aircraft for c in claims)
        # Search v2 replaces post-path reachable counts with known cheap counts.
        # Every ordering shares this same menu, validation, caps and continuation.
        claims.sort(key=lambda c: (level_inversions(st,c.aircraft,c.target),-work[c.aircraft],counts[c.aircraft],c.aircraft)
                    if os.environ.get('STATIC_DECK_CLAIM_ORDER','work')=='work'
                    else (counts[c.aircraft],c.aircraft))
        def claim_resume(child,c,event):
            if selected(child,c,depth,event) is None:return False
            if execute(child,Candidate('serve',c.aircraft,c.target),depth) is None:return False
            if child.world[c.aircraft][1]!='unfolded':
                construction['wing_fallbacks']+=1;return False
            return (yield from chain_steps(child,pending-{c.aircraft},depth+1))
        event,ordered=decision(st,claims,'construct_claim',depth,lambda *args:_drain(claim_resume(*args)),pending=pending)
        owners=defaultdict(set);admitted=0
        for c in path_steps(st,ordered,targets=owners,site_limit=min(3,limits['transfer_sites'])):
            if not isinstance(c,Candidate):
                yield c
                continue
            owners[c.aircraft].add(c.target);admitted+=1
            if (yield from claim_resume(copy_state(st),c,event)):
                finished(event,admitted,{aid:len(sites) for aid,sites in owners.items()});return True
            if admitted>=limits['branch_cap']:
                construction['branch_limit']+=1;break
        finished(event,admitted,{aid:len(sites) for aid,sites in owners.items()})
        # Yields are alternatives after every claim continuation has been
        # explored. A claim can have a valid path and still dead-end later in
        # the chain, so path success alone cannot suppress the yield branch.
        occupants={a for a in ids if a not in pending and st.positions[a] in supports[a]}
        yields=[c for c in menu if c.kind=='aside' and c.aircraft in occupants
                and c.target in {s.id for s in waiting}]
        yields.sort(key=lambda c:(level_inversions(st,c.aircraft,c.target),ids.index(c.aircraft),list(scene.slot_by_id).index(c.target)))
        def yield_resume(child,c,event):
            if selected(child,c,depth,event) is None:return False
            return (yield from chain_steps(child,pending,depth+1))
        event,ordered=decision(st,yields,'construct_yield',depth,lambda *args:_drain(yield_resume(*args)),pending=pending)
        selected_owners=[]
        for c in ordered:
            if c.aircraft not in selected_owners and len(selected_owners)>=4:
                construction['yield_owner_limit']+=1;continue
            if c.aircraft not in selected_owners:
                selected_owners.append(c.aircraft)
        allowed=[c for c in ordered if c.aircraft in selected_owners]
        owners=defaultdict(set)
        admitted=0
        for c in path_steps(st,allowed,targets=owners,site_limit=5):
            if not isinstance(c,Candidate):
                yield c
                continue
            owners[c.aircraft].add(c.target)
            admitted+=1
            if (yield from yield_resume(copy_state(st),c,event)):
                finished(event,admitted,{aid:len(sites) for aid,sites in owners.items()});return True
            if admitted>=limits['branch_cap']:
                construction['branch_limit']+=1;break
        finished(event,admitted,{aid:len(sites) for aid,sites in owners.items()})
        if cache_stats['query_unknown'] == unknown_before:
            chain_memo.add(key)
        return False


    def finalize(st, depth, ancestors, nodes):
        return _drain(final_steps(st, depth, ancestors, nodes))

    def final_steps(st, depth, ancestors, nodes, *, _preferred_move=None):
        yield checkpoint('final_layout', st)
        source_final = dict(diagnostics.context) if diagnostics else None
        frontiers = []
        check();_stagnation()
        nodes[0] += 1
        construction['final_nodes'] += 1
        if nodes[0] > limits['nodes']:
            raise LocalBudgetExpired((time.perf_counter(),'final_nodes',None))
        if depth >= limits['depth']:
            raise LocalBudgetExpired((time.perf_counter(),'final_depth',None))
        # Match the path endpoint tolerance only for cycle detection; keep real poses untouched.
        cycle_pose = lambda pose:(round(pose.x,9),round(pose.y,9),round(pose.heading_deg%360.,9)%360.)
        physical = (tuple(sorted((aid,st.positions[aid],cycle_pose(pose),form)
                                 for aid,(pose,form) in st.world.items() if aid in st.positions)),
                    tuple(sorted((aid,max(0.,end-st.clock)) for aid,end in st.busy.items())),
                    tuple((wing.aircraft_id,wing.end_min-st.clock) for wing in st.wings
                          if wing.end_min>st.clock+1e-7))
        if physical in ancestors:
            construction['final_cycle_pruned'] += 1
            return False
        ancestors = ancestors | {physical}
        before = time.perf_counter()
        menu = candidates_for(st)
        construction['final_candidate_generation_microseconds'] += round((time.perf_counter()-before)*1e6)
        # Final construction explicitly places and unfolds the fleet before departure.
        departures_menu = [c for c in menu if c.kind=='depart']
        if departures_menu:
            def launch_resume(child,c,event):
                if observer is not None and not probe_mode:
                    child.trace.append((event['state_id'],c.identity))
                return (yield from departure_steps(child,scene.slot_by_id.get(c.target),
                    _frontiers=None if probe_mode else frontiers, _source_final=source_final))
            event,ordered = decision(st,departures_menu,'construct_depart',depth,lambda *args:_drain(launch_resume(*args)))
            for c in ordered:
                if (yield from launch_resume(copy_state(st),c,event)):
                    return True
        choices = [c for c in menu if c.kind in {'aside','fold','unfold','wait'}]
        current_headings = {aid:pose.heading_deg for aid,(pose,_) in st.world.items()}
        def final_rank(positions, headings):
            misplaced = sum(positions[aid] not in ready_ids for aid in sequence)
            if misplaced:
                # Free enough warm stands for the remaining departure aircraft.
                occupied = set(positions.values()) | set(scene.deck_slot_ids)
                misplaced += max(0, misplaced-len(ready_ids-occupied))
            if ready_assignments:
                fixed_misplaced = sum(positions.get(aid) != sid
                                      for aid, sid in ready_assignments.items())
                misplaced += fixed_misplaced * (2*len(sequence)+1)
            if terminal_assignments:
                terminal_weight = len(sequence)*(2*len(sequence)+1)+2*len(sequence)+1
                def terminal_status(aid, sid):
                    if positions.get(aid) != sid:
                        return 2
                    if (aid in terminal_headings and (aid not in headings or abs(
                            (headings[aid]-terminal_headings[aid]+180.) % 360.-180.
                    ) > 1e-5)):
                        return 1
                    return 0
                terminal_penalty = (
                    sum(
                        terminal_status(aid, terminal_assignments[aid])
                        * terminal_priority_weights[aid]
                        for aid in terminal_priority_ids
                    )
                    if terminal_priority_order else
                    sum(
                        terminal_status(aid, sid) > 0
                        for aid, sid in terminal_assignments.items()
                    )
                )
                misplaced += terminal_penalty * terminal_weight
            inversions = sum(levels[positions[a]]>levels[positions[b]]
                             for i,a in enumerate(sequence) for b in sequence[i+1:]
                             if positions[a] in levels and positions[b] in levels)
            capacity = sum(level_capacity_penalty(scene,aid,positions[aid]) for aid in sequence)
            return misplaced,inversions,capacity
        before = time.perf_counter()
        current_rank = final_rank(st.positions,current_headings)
        layout_progress(st, rank=current_rank)
        construction['final_rank_current_evaluations']+=1
        construction['final_rank_microseconds']+=round((time.perf_counter()-before)*1e6)
        rank_by_target = {}
        def rank_for(aid,sid,heading=None):
            key = aid,sid,heading if terminal_headings else None
            if key not in rank_by_target:
                before = time.perf_counter()
                headings = (current_headings if heading is None
                            else {**current_headings,aid:heading})
                rank_by_target[key] = final_rank({**st.positions,aid:sid},headings)
                construction['final_rank_unique_evaluations']+=1
                construction['final_rank_microseconds']+=round((time.perf_counter()-before)*1e6)
            else:
                construction['final_rank_cache_hits']+=1
            return rank_by_target[key]
        rank_after = {id(c):rank_for(c.aircraft,c.target,c.heading_deg)
                      for c in choices if c.kind=='aside'}
        def final_priority(c):
            if c.kind=='unfold':
                return (0,level_inversions(st,c.aircraft,c.target),c.aircraft,0.)
            if c.kind=='aside':
                rank = 1 if c.target in ready_ids else 4
                nominal = scene.slot_by_id[c.target].pose.heading_deg
                return (rank,level_inversions(st,c.aircraft,c.target),c.aircraft,
                        abs((c.heading_deg-nominal+180.)%360.-180.),c.estimated_min)
            return (2 if c.kind=='wait' else 3,(),c.aircraft,0.)
        choices.sort(key=final_priority)
        improving_moves = [c for c in choices if c.kind=='aside' and rank_after[id(c)]<current_rank]
        improving_moves.sort(key=lambda c:(rank_after[id(c)],c.aircraft,c.estimated_min))
        waits = [c for c in choices if c.kind=='wait']
        primary_ids = {id(c) for c in improving_moves+waits}
        def stages():
            if ordered_stands(scene,st.positions):
                folded = {aid for aid in sequence if st.world[aid][1]=='folded'}
                if not folded:
                    usable = ([] if any(row['reached_complete'] for row in frontiers) else
                              [row for row in frontiers if row['next_aircraft'] is not None])
                    best = max(usable,key=lambda row:row['launched'],default=None)
                    focused = ([c for c in choices if c.aircraft==best['next_aircraft']
                                and c.kind in {'aside','fold'}] if best else [])
                    if focused:
                        def direction_priority(c):
                            if c.kind!='aside' or c.target!=st.positions[c.aircraft] or c.heading_deg is None:
                                return 1
                            delta=abs((c.heading_deg-st.world[c.aircraft][0].heading_deg+180.)%360.-180.)
                            return 0 if abs(delta-180.)<1e-7 else 1
                        focused.sort(key=direction_priority)
                        if diagnostics and not probe_mode:
                            diagnostics.write('departure_frontier',frontier=best)
                        yield 'departure_frontier',focused
                    retained = {id(c) for c in focused}
                    # Equal-rank shifts must not take the place of an event wait.
                    yield 'progress',[c for c in improving_moves if id(c) not in retained]
                    yield 'wait',waits
                    yield 'ordered',[c for c in choices if id(c) not in retained | primary_ids]
                    return
                unfolds = [c for c in choices if c.kind=='unfold']
                yield 'unfold',unfolds
                restricted = region if st.release is None or st.clock<st.release-1e-7 else None
                before = time.perf_counter()
                try:
                    releases = _unfold_yields(scene,st,choices,rank_after,restricted,check)
                finally:
                    construction['final_unfold_yield_microseconds']+=round((time.perf_counter()-before)*1e6)
                construction['final_unfold_yield_candidates']+=len(releases)
                intended = [c for c in releases if _preferred_move is not None
                            and (c.aircraft,c.target,c.heading_deg)==_preferred_move]
                yield 'folded_target',intended
                intended_ids = {id(c) for c in intended}
                yield 'unfold_yield',[c for c in releases if id(c) not in intended_ids]
                retained = {id(c) for c in unfolds+releases}
                yield 'fallback',[c for c in choices if id(c) not in retained]
                return
            fallback = [c for c in choices if id(c) not in primary_ids]
            yield 'progress',improving_moves
            yield 'wait',waits
            before = time.perf_counter()
            try:
                releases = _goal_yields(
                    scene,
                    st,
                    fallback,
                    rank_for,
                    current_rank,
                    check,
                    ready_assignments,
                    terminal_assignments,
                    terminal_headings,
                )
            finally:
                construction['final_goal_yield_microseconds']+=round((time.perf_counter()-before)*1e6)
            construction['final_goal_yield_candidates']+=len(releases)
            yield 'goal_yield',releases
            release_ids = {id(c) for c in releases}
            yield 'fallback',[c for c in fallback if id(c) not in release_ids]
        def resume(child,c,event, *, _preferred_move=None):
            if selected(child,c,depth,event) is None:
                return False
            options = {} if _preferred_move is None else {'_preferred_move':_preferred_move}
            return (yield from final_steps(child,depth+1,ancestors,list(nodes) if probe_mode else nodes,**options))
        owners=defaultdict(set);admitted=0;fold_retried=set()
        for stage,stage_menu in stages():
            if not stage_menu:
                continue
            construction['final_stage_'+stage]+=1
            event,ordered = decision(st,stage_menu,'construct_depart',depth,lambda *args:_drain(resume(*args)))
            stage_admitted=0
            for c in ordered:
                yield checkpoint('final_candidate', st, rank=current_rank, candidate=c)
                if c.kind=='aside' and c.target not in owners[c.aircraft] and len(owners[c.aircraft])>=limits['transfer_sites']:
                    continue
                if c.kind=='fold':
                    if c.aircraft in fold_retried:
                        continue
                    fold_retried.add(c.aircraft)
                child=copy_state(st)
                if selected(child,c,depth,event) is None:
                    if (stage in {'progress','goal_yield','unfold_yield','departure_frontier'} and c.kind=='aside'
                            and st.world[c.aircraft][1]=='unfolded' and c.aircraft not in fold_retried):
                        fold_retried.add(c.aircraft)
                        retry = [option for option in choices if option.kind=='fold' and option.aircraft==c.aircraft]
                        if retry:
                            construction['final_fold_retries']+=1
                            intended = ((c.aircraft,c.target,c.heading_deg) if stage=='departure_frontier' else None)
                            retry_options = {} if intended is None else {'_preferred_move':intended}
                            retry_event,folds = decision(st,retry,'construct_depart',depth,
                                lambda *args,target=intended:_drain(resume(*args,_preferred_move=target)))
                            retained=0
                            for fold in folds:
                                folded=copy_state(st)
                                if selected(folded,fold,depth,retry_event) is None:
                                    continue
                                admitted+=1;retained+=1
                                construction['final_fold_retry_executions']+=1
                                if (yield from final_steps(folded,depth+1,ancestors,nodes,**retry_options)):
                                    finished(retry_event,retained)
                                    finished(event,stage_admitted,{aid:len(sites) for aid,sites in owners.items()})
                                    return True
                            finished(retry_event,retained)
                            if admitted>=limits['branch_cap']:
                                construction['final_branch_limit']+=1
                                finished(event,stage_admitted,{aid:len(sites) for aid,sites in owners.items()})
                                return False
                    continue
                if c.kind=='aside':
                    owners[c.aircraft].add(c.target)
                admitted+=1;stage_admitted+=1
                if (yield from final_steps(child,depth+1,ancestors,nodes)):
                    finished(event,stage_admitted,{aid:len(sites) for aid,sites in owners.items()})
                    return True
                if admitted>=limits['branch_cap']:
                    construction['final_branch_limit']+=1
                    finished(event,stage_admitted,{aid:len(sites) for aid,sites in owners.items()})
                    return False
            finished(event,stage_admitted,{aid:len(sites) for aid,sites in owners.items()})
        return False

    last_checkpoint = {}
    first_complete_candidate = []
    continuation_records = []

    def checkpoint(stage, st, *, rank=None, launched=0, candidate=None):
        ready = (sum(st.world[aid][1] == 'unfolded' for aid in sequence if aid in st.world)
                 if rank is not None and rank[:2] == (0, 0) else 0)
        last_checkpoint.update(phase=stage, recovered=st.recovered, served=len(st.served),
            ready=ready, launched=launched, seconds=time.perf_counter()-search_started)
        for name, value in (('max_served',len(st.served)),('max_ready',ready),('max_launched',launched)):
            last_checkpoint[name] = max(last_checkpoint.get(name,0),value)
        if diagnostics and not probe_mode:
            diagnostics.checkpoint(stage,st,progress=(len(st.served),rank,ready,launched),candidate=candidate)
        return stage, st, (len(st.served),rank,ready,launched)

    def layout_progress(st, *, rank=None, launched=0):
        if active_layout is None or probe_mode or incumbent.report is not None:
            return
        ready = (sum(st.world[aid][1] == 'unfolded' for aid in sequence if aid in st.world)
                 if rank is not None and rank[:2] == (0, 0) else 0)
        if active_layout.observe(len(st.served), rank, ready, launched, time.perf_counter()):
            construction['layout_physical_progress'] += 1

    def retry_layout(st, attempt=0):
        recovery_scopes = [scope for scope in local_deadlines if scope[1] == 'recovery']
        local_deadlines[:] = [scope for scope in local_deadlines if scope[1] != 'recovery']
        session = st if isinstance(st, _SearchContinuation) else _SearchContinuation(support_steps(st))
        if not hasattr(session,'identity'):
            construction['layout_sessions'] += 1
            session.identity = construction['layout_sessions']
        seconds = min(local_seconds['layout'], layout_slice_seconds * 2 ** min(attempt,3))
        began = time.perf_counter()
        construction['layout_attempts'] += 1
        construction['layout_revisits'] += int(session.slices > 0)
        query_generation[0] = session.slices  # Only failed exact tasks opt into a new seed.
        if diagnostics and not probe_mode:
            resumed_from = getattr(session,'diagnostic_context',None)
            prior_context = diagnostics.activate(session.identity,session.slices+1,
                                                  resumed_from)
            if session.state is not None:
                diagnostics.checkpoint('resume_state',session.state,candidate=(dict(
                    id=resumed_from['candidate'],source=resumed_from) if resumed_from['candidate'] is not None else None))
            diagnostics.write('slice_begin', resumed_from=resumed_from,
                              resume_checkpoint=diagnostics.context['checkpoint'])
        record = dict(session=session.identity,resume=session.slices,phase_before=session.phase,
            preserved_served=session.progress.served,preserved_launched=session.progress.launched,
            preserved_max_ready=session.progress.ready,preserved_best_rank=session.progress.rank,
            start_seconds=began-search_started)
        emit(f"布局尝试 {construction['layout_attempts']}：续搜 {session.slices}，搜索额度 {seconds:.1f} 秒")
        try:
            done = session.advance(seconds, min(seconds,layout_idle_seconds*2**min(attempt,3)),
                                   time.perf_counter, check)
            if not done:
                construction['continuation_pauses'] += 1
                if len(deferred_layouts) < 16:
                    item = (session,attempt+1)
                    if attempt:
                        deferred_layouts.appendleft(item)
                    else:
                        deferred_layouts.append(item)
                else:
                    construction['continuation_capacity_unknown'] += 1
                    session.steps.close()
                emit(f'保留续搜：{session.phase}，已完成保障 {session.progress.served}，离场 {session.progress.launched}')
            return bool(session.result)
        except BudgetExpired:
            session.steps.close()
            raise
        except LocalBudgetExpired as error:
            construction['local_timeout_'+error.scope[1]] += 1
            return False
        finally:
            if diagnostics and not probe_mode:
                diagnostics.write('slice_end', phase=session.phase, done=session.done, checkpoint_sha256=session.digest)
                session.diagnostic_context = dict(diagnostics.context)
                diagnostics.context = prior_context
            elapsed = time.perf_counter()-began
            record.update(end_seconds=time.perf_counter()-search_started,active_seconds=elapsed,
                phase_after=session.phase,served=session.progress.served,launched=session.progress.launched,
                max_ready=session.progress.ready,best_rank=session.progress.rank,
                done=session.done,checkpoint_sha256=session.digest)
            continuation_records.append(record)
            construction['layout_attempt_microseconds'] += round(elapsed*1e6)
            construction['continuation_checkpoints'] = max(construction['continuation_checkpoints'],session.checkpoints)
            for scope in recovery_scopes:
                scope[0] += elapsed
            local_deadlines.extend(recovery_scopes)

    def revisit_layout():
        if not deferred_layouts:
            return False
        session, attempt = deferred_layouts.popleft()
        return retry_layout(session, attempt)

    def support_chain(st):
        return _drain(support_steps(st))

    def support_steps(st):
        base = copy_state(st)
        for aid in ids:
            yield checkpoint('support_initial', base)
            if not scene.aircraft_by_id[aid].tasks:
                ready = max(base.t1, base.busy[aid])
                row = base.rows[aid]
                base.rows[aid] = replace(
                    row,
                    support_end_min=max(row.support_end_min, ready),
                    finish_min=max(row.finish_min, ready),
                )
                base.busy[aid] = ready
                base.served.add(aid)
                base.assignments[aid] = {}
                base.service_sites[aid] = base.positions[aid]
                continue
            if base.positions[aid] in supports[aid] and execute(base, Candidate('serve', aid, base.positions[aid]), 0) is None:
                return False
        if any(base.world[aid][1] != 'unfolded' for aid in ids):
            construction['wing_fallbacks'] += 1
            return False
        return (yield from chain_steps(
            base,
            frozenset(a for a in ids if a not in base.served and base.positions[a] not in supports[a]),
            0,
        ))


    def park(index, st):
        check();_stagnation()
        if index==len(fleet):
            if construction['layouts']>=layout_cap:
                raise _ConstructionExhausted('constructive_layout_limit')
            construction['layouts']+=1
            emit(f"构造回收布列 {construction['layouts']}：已真实回收 {st.recovered} 架，进入有界保障与离场")
            solved = retry_layout(st)
            if solved:
                return True
            for _ in range(layout_resume_burst):
                if not deferred_layouts:
                    break
                if revisit_layout():
                    return True
            return False
        plane=fleet[index]
        candidates=parking_candidates(st,plane)
        construction['recovery_decisions_'+plane.id]+=1
        learning = bandit is not None and incumbent.report is None and not probe_mode
        pending_observation = None
        def path_feedback(candidate, observation, has_path):
            nonlocal pending_observation
            if incumbent.report is not None:
                return
            if has_path:
                pending_observation = observation
            else:
                bandit.observe(candidate, st.recovered-initial_count, observation, has_path)

        def prefix_feedback(candidate, advanced):
            nonlocal pending_observation
            if pending_observation is not None:
                bandit.observe(candidate, st.recovered-initial_count, pending_observation, advanced)
                pending_observation = None

        def resume(child,c,event):
            if selected(child,c,index,event) is None:
                prefix_feedback(c, False)
                construction['parking_route_failures']+=1;return False
            move=child.moves[f'recovery:{plane.id}']
            swept=_sweep(scene,plane.type_name,move.poses,margin=0.,form='unfolded')
            if any(swept.intersects(aircraft_polygon(scene.aircraft_type(a),p,form=f).buffer(scene.clearance_m-1e-9))
                   for a,(p,f) in st.world.items()):
                prefix_feedback(c, False)
                construction['recovery_sweep_rejected_'+plane.id]+=1
                return False
            if exit_prune and c.target not in supports[plane.id]:
                taken=set(child.positions.values())|set(scene.deck_slot_ids)
                free=[s for s in scene.slots if s.id in supports[plane.id] and s.id not in taken]
                if child.recovered==len(fleet):
                    construction['exit_deferred_final_recovery']+=1
                elif not free:
                    # A served occupant may yield its stand in the support chain.
                    construction['exit_deferred_no_free_support']+=1
                else:
                    start = child.world[plane.id][0]
                    free.sort(key=lambda site:math.hypot(site.pose.x-start.x,site.pose.y-start.y))
                    try:
                        with local_budget('exit') as scope:
                            exits = heading_coverage_order([option for site in free[:2]
                                for option in placements(child,plane.id,site,'transfer','unfolded',start,None)])[:4]
                            found = False
                            for option in exits:
                                if diagnostics and not probe_mode:
                                    diagnostics.checkpoint('recovery_exit_probe',child,candidate=option)
                                if route(plane.id,start,_target_pose(scene,option),child.world,'unfolded') is not None:
                                    found = True
                                    break
                            construction['exit_probe_success' if found else 'exit_unknown_deferred']+=1
                    except LocalBudgetExpired as error:
                        if error.scope is not scope:
                            raise
                        construction['exit_probe_timeouts']+=1
                        construction['exit_unknown_deferred']+=1
            with local_budget('recovery') as scope:
                try:
                    if pending_observation is not None:
                        check()
                        prefix_feedback(c, True)
                    return park(index+1,child)
                except LocalBudgetExpired as error:
                    if error.scope is not scope:
                        raise
                    construction['local_timeout_recovery']+=1
                    construction['recovery_prefix_timeout_'+c.aircraft]+=1
                    emit('回收前缀局部额度用完，回溯候选：'+c.aircraft+'/'+c.target)
                    return False
        event,ordered=decision(st,candidates,'construct_recover',index,resume,park_index=index)
        admitted=0;targets=defaultdict(set)
        for c in validated_paths(st,ordered,targets=targets,site_limit=limits['recovery_sites'],
                                 prefix_check=lambda candidate:recovery_capacity(st,candidate),
                                 path_feedback=path_feedback if learning else None):
            targets[c.aircraft].add(c.target)
            admitted+=1
            try:
                if resume(copy_state(st),c,event) and not improving:
                    finished(event,admitted);return True
            finally:
                prefix_feedback(c, None)
        finished(event,admitted)
        return False


    def construct(initial):
        progress['improved_at'] = time.perf_counter()
        try:
            try:
                if park(initial.recovered, initial) and not improving:
                    construction['solved'] = 1
            except _ConstructionExhausted as done:
                if str(done) != 'constructive_layout_limit':
                    raise
                construction[str(done)] = 1
                construct_reason[0] = str(done)
            while deferred_layouts and incumbent.report is None:
                check()
                if revisit_layout() and not improving:
                    construction['solved'] = 1
                    break
        except _ConstructionExhausted as done:
            construction[str(done)] = 1
            construct_reason[0] = str(done)
        finally:
            stats.update({'construct_'+name: value for name, value in construction.items()})
        emit(f"构造阶段：评估布局 {construction['layouts']}，保障链节点 {construction['chain_nodes']}，"
             f"完整候选 {construction['complete']}，出口剪枝 {construction['exit_pruned']}，"
             f"回收路径失败 {construction['parking_route_failures']}；"
             + (f'已有认证解 {len(incumbent.history)} 个' if incumbent.report is not None else '尚无认证解，转入事件搜索'))
    reason='finite_search_exhausted'
    with observations.activate(), phase('solver.search'):
        try:
            if anchored:
                # The original plan's own order is tried first, without the
                # layout heuristics that a search from recovery relies on.
                try:
                    search(initial)
                except _ZeroAdvance as done:
                    reason = str(done)
            else:
                if construct_mode!='off':
                    construct(initial)
                if not (construct_mode in {'only','improve'} and incumbent.report is not None):
                    search(initial)
        except BudgetExpired as error:
            reason=str(error) or 'wall_clock_budget'
            construct_reason[0]=reason
            if diagnostics: diagnostics.write('search_stop',reason=reason)
        else:
            if not anchored and construct_mode in {'only','improve'} and incumbent.report is not None:
                reason=construct_reason[0]
        finally:
            cleanup_started = time.perf_counter()
            for session, _ in deferred_layouts:
                session.steps.close()
            if pool is not None:
                pool.terminate()
                pool.join()
            stats['pool_cleanup_microseconds'] = round((time.perf_counter()-cleanup_started)*1e6)
            stats['return_overrun_microseconds'] = max(0, round((time.perf_counter()-deadline)*1e6))
            if diagnostics:
                diagnostics.write('search_end',reason=reason)
                diagnostics.close()
    elapsed=time.perf_counter()-search_started
    stats['state_deepcopy_microseconds'] = round(stats['state_deepcopy_nanoseconds'] / 1000)
    stats['placements_microseconds'] = round(stats['placements_advance_nanoseconds'] / 1000)
    stats['candidates_for_microseconds'] = round(stats['candidates_for_nanoseconds'] / 1000)
    stats['certification_microseconds'] = round(stats['certification_nanoseconds'] / 1000)
    stats['certification_sweep_microseconds'] = round(
        (stats['audit.continuous_sweeps_nanoseconds']
         + stats['certification.rear_sweeps_nanoseconds']) / 1000)
    stats['certification_clearance_microseconds'] = round(
        stats['certification.clearance_self_nanoseconds'] / 1000)
    stats['certification_other_microseconds'] = (
        stats['certification_microseconds'] - stats['certification_sweep_microseconds']
        - stats['certification_clearance_microseconds'])
    summary=dict(execution_contract=CONTRACT,objective_version=OBJECTIVE,termination_reason=reason,
        candidate_contract=CANDIDATE_CONTRACT,search_contract=SEARCH_CONTRACT,
        parking_heading_search=dict(policy=parking_policy(scene),
            candidates_per_site={sid:len(poses) for sid,poses in poses_by_site.items()},
            same_site_reorientation='validated tow; no in-place rotation',
            claim='finite heading candidates; no continuous-angle optimality claim'),
        construction=dict(construction,mode=construct_mode,reason=construct_reason[0],
            ordering='learned' if require_branch_policy else 'random' if scorer is not None else 'heuristic',limits=dict(layouts=layout_cap,chain_nodes=chain_cap,
            claim_targets=min(3,limits['transfer_sites']),yield_owners=4,yield_targets=5,
            site_limit_unit='distinct_site',local_seconds=dict(local_seconds),
            final_nodes=limits['nodes'],final_depth=limits['depth'],
            branches=limits['branch_cap'],stagnation_seconds=stagnation_s,
            first_layout_slice_seconds=layout_slice_seconds,layout_idle_seconds=layout_idle_seconds,
            layout_resume_burst=layout_resume_burst,layout_retries='until_global_budget',deferred_layout_capacity=16),
            exit_prune_is_heuristic=True,
            recovery_bandit=dict(enabled=bandit is not None,
                **{name:bandit.metrics[name] if bandit is not None else 0 for name in
                   ('decisions','reordered','feedback_updates','censored','ranking_seconds','advanced')},
                extra_path_queries=0)),
        pool=dict(workers=pool_workers,armed=pool is not None,batches=pool_batches,wait_seconds=pool_wait,fallbacks=0),
        timing_contract=dict(main_wait='pool.wait_seconds; main thread blocked only',
            synchronous_planning='cache.path_microseconds; includes statistics.collision_microseconds',
            worker_planning='cache.pool_path_microseconds; sum across workers, overlaps main thread',
            worker_collision='cache.pool_collision_microseconds; included in worker planning',
            collision_components='sample + extra + sweep are disjoint batches, not GEOS predicate counts',
            launch_extension='cache.launch_extension_collision_microseconds; outside planner time',
            excluded='candidate geometry, wing transitions, and certification have separate or unmeasured time'),
        fallback_used=False,
        geometric_ranking=geometric_ranking,
        ordering='learned' if require_branch_policy else 'random' if scorer is not None else 'heuristic',
        policy_metadata=getattr(scorer,'checkpoint_metadata',None),
        budget_seconds=budget,search_and_certification_seconds=elapsed,
        input_seconds=entered-started,contract_seconds=pre_started-entered,catalog_seconds=preprocessing,
        end_to_end_solver_seconds=time.perf_counter()-started,
        uncertified_deadline_candidate_discarded=bool(
            stats['certification_overrun_microseconds'] or stats['certification_deadline_interruptions']),
        limits=limits,statistics=dict(stats),cache=dict(cache_stats),route_catalog_cache=catalog_cache,
        first_complete_candidate=first_complete_candidate[0] if first_complete_candidate else None,
        last_phase=dict(last_checkpoint),
        diagnostics=diagnostics.summary() if diagnostics is not None else None,
        continuation=dict(pending=len(deferred_layouts),checkpoint_storage='in_memory_generator_frames',
            paused=construction['continuation_pauses'],resumed=construction['layout_revisits'],
            slices=continuation_records),
        improvements=incumbent.history,first_solution=incumbent.history[0] if incumbent.history else None,
        execution_identity=execution_identity,source_sha256=scene.metadata['layout_input'].get('source_sha256'),
        audit_rejection_examples=failures[-5:],
        search_model=('bounded complete construction (parking, claim/yield, ranked final placement, warm/taxi departure) then '
                      if construct_mode!='off' else '')+'unified cheap candidate ranking before per-owner target and executable-branch caps; lazy exact paths; serial-move event DFS; whole-job support visits; stable topological job order and earliest resource assignment; implicit event waits; complete-calendar state dominance after T1',
        claim='本次预算内已找到并认证的最好解' if incumbent.report else 'search_incomplete; no certified feasibility evidence')
    if incumbent.report is not None:
        report=incumbent.report
        report.plan.batch_context['optimization']=summary
        report.wall_seconds=time.perf_counter()-started
        emit('返回当前最好认证方案：'+reason)
        return report
    allocation=_allocation(scene,{}, {},{},started,status='search_incomplete',solver_name=solver_name)
    message='search_incomplete：本次有限搜索尚无完整认证解；'+reason
    plan=diagnostic_plan(scene,allocation,reason=message)
    plan.batch_context['optimization']=summary
    return ScenarioReport(str(source),scene,allocation,plan,PlanBuildFailure((),message,'static_deck',plan),
                          None,None,(),1,time.perf_counter()-started,notes=(message,))
