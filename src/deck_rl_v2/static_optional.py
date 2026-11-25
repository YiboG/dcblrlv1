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
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import product

from .allocator import AircraftSchedule
from .batch_rl import _earliest_calendar_slot, _within_availability_window
from .batch_solver import GAP, _allocation, _networks, _recovery_handoff, _sweep
from .clearance import build_clearance_report
from .geometry import aircraft_polygon, island_polygon, deck_polygon
from .ground_actions import EngineAction, audit_ground_engine_states, audit_rear_sweeps, declared_warm_sites, rear_clearance
from .mission import MissionPlan, PlannedMovement, WingTask, PlanBuildFailure, diagnostic_plan
from .path_network import build_takeoff_track, slot_node
from .pipeline import ScenarioReport, audit_plan
from .static_contract import CONTRACT, OBJECTIVE, WINGS, prepare, transition_clear, metrics, objective_key
from .recovery_parking import is_free_recovery_site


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


class BudgetExpired(Exception):
    pass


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
         tuple((aid,st.last_wing.get(aid)==(form,_wing_progress(st,aid))) for aid,(p,form) in sorted(st.world.items()) if aid in st.positions))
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
        key = objective_key(value)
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
        self.history.append(dict(certified_seconds=elapsed+snapshot_finished-snapshot_started,
                                 candidate_seconds=generated, metrics=value))
        return True


def solve(scene, policy, source, started, budget, seed, emit, *, require_branch_policy=False,
          observer=None):
    from .paper_ppo_rrt import CurveRRT
    from .static_deck import (_cached_route_catalog, _with_packed_slots, restricted_region,
                             _buffered_outline, _departure_levels, _topological,
                             _service_sites, _catalog_cache_identity, _unavailable_site_ids,
                             _disk_connected, _worker_count, _worker_init, _worker_plan)
    from .static_branch import Candidate, CANDIDATE_CONTRACT, features, validate_order
    entered = time.perf_counter()
    scene = prepare(scene)
    # v1 observations omit wings, ongoing jobs and recovery progress. Explicitly
    # reject them rather than silently scoring the new action space as v1.
    scorer = policy
    if scorer is not None and getattr(scorer,'static_branch_policy_schema_version',None)!=2:
        raise ValueError('static_deck_rl_v1: 旧静态链 feature schema v1 不兼容按需翼态执行契约 v2；需要重新训练匹配新动作/状态的检查点')
    if require_branch_policy and scorer is None:
        raise ValueError('static_deck_rl_v1 requires an explicit v2 branch checkpoint')
    solver_name='static_deck_rl_v1' if require_branch_policy else 'static_deck_v1'
    spec = scene.metadata['static_schedule_v1']
    if spec.get('parking_mode') == 'packed_forward' and len(scene.fleet) <= 12:
        raise ValueError('packed_forward 自由回收仅允许超过 12 架的机队')
    stats = Counter()
    cache_stats = Counter()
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
    fleet = sorted(scene.fleet, key=lambda a:(a.recovery_order,a.id))
    ids = [a.id for a in fleet]
    origin = fleet[0].arrival_time_min
    rules = scene.task_rules
    region = restricted_region(scene)
    incumbent = Incumbent()
    failures = []
    pre_started = time.perf_counter()
    taxi, tow = _networks(scene)
    network_scene = scene
    catalog, catalog_cache = _cached_route_catalog(scene, taxi, tow)
    emit('静态路径目录缓存：' + ('命中' if catalog_cache['hit'] else '未命中并构建'))
    if spec.get('parking_mode') == 'packed_forward':
        scene = _with_packed_slots(scene)
        if 'ready_slot_ids' not in raw:
            scene.metadata['static_ready_slot_ids'] += [s.id for s in scene.slots if s.id.startswith('__free_recovery__:PK')]
    preprocessing = time.perf_counter()-pre_started
    search_started = time.perf_counter()
    deadline = search_started + max(0., budget)
    execution_identity = _catalog_cache_identity(scene)
    unavailable = _unavailable_site_ids(scene)
    launch_sites = [s for s in scene.slots if s.id not in unavailable
                    and 'launch_staging' in s.roles and s.id in declared_warm_sites(scene)
                    and any(r.id==s.id and all(scene.runway_allowed(aid,r.id) for aid in ids) for r in scene.runways)]
    if not launch_sites:
        raise ValueError('没有全批允许且同时具备暖机能力的起飞位')
    levels = _departure_levels(scene)
    supports = {aid:{s.id for s in _service_sites(scene, scene.aircraft_by_id[aid])} for aid in ids}
    support_ids = set().union(*supports.values())
    entry, _ = _recovery_handoff(scene)
    planners = {}
    query_cache, dominance, conversion_cache = {}, defaultdict(list), {}
    state_labels = {}
    candidate_audits = set()
    probe_mode = False
    hints = {}
    for key,(incoming,outgoing) in catalog.items():
        if (key[0],key[1]) not in hints or incoming.duration_min < hints[key[0],key[1]].duration_min:
            hints[key[0],key[1]] = incoming

    def check():
        if time.perf_counter() >= deadline:
            raise BudgetExpired()

    def pose_key(p):
        return p.x,p.y,p.heading_deg

    def obstacles_key(world, aid):
        return frozenset((other, scene.aircraft_type(other), *pose_key(p), form)
                         for other,(p,form) in world.items() if other != aid)

    pool = None
    pool_workers = _worker_count() if len(scene.fleet) > 8 else 1
    pool_batches, pool_wait = 0, 0.
    prefetched_unknown = set()

    def query_key(aid, start, end, world, form, guide=()):
        return (scene.aircraft_type(aid), form, pose_key(start), pose_key(end), tuple(guide)), obstacles_key(world, aid)

    def prewarm(tasks):
        nonlocal pool, pool_batches, pool_wait
        if probe_mode or pool_workers < 2 or len(tasks) < 2:
            return
        check()
        todo, seen = [], set()
        for task in tasks:
            task = (*task, ()) if len(task) == 5 else task
            key = query_key(*task)
            if (key in seen or key in query_cache or key in prefetched_unknown
                    or any(superset >= key[1] for superset, _ in dominance[key[0]])):
                continue
            seen.add(key)
            todo.append((key, task))
        if len(todo) < 2:
            return
        import multiprocessing
        began = time.perf_counter()
        if pool is None:
            pool = multiprocessing.get_context('spawn').Pool(pool_workers, initializer=_worker_init,
                initargs=(network_scene, scene, seed, deadline, limits['path_iterations']))
        try:
            result = pool.map_async(_worker_plan, [task for _, task in todo], chunksize=1)
            answers = result.get(timeout=max(0., deadline-time.perf_counter()))
        except (multiprocessing.TimeoutError, TimeoutError):
            raise BudgetExpired() from None
        finally:
            pool_wait += time.perf_counter()-began
        check()
        if len(answers) != len(todo):
            raise RuntimeError('Incomplete static path preheat batch')
        for (key, _task), (answer, how, counters) in zip(todo, answers):
            cache_stats['pool_'+how] += 1
            cache_stats.update({'pool_'+name:value for name,value in counters.items()})
            if answer is None:
                # One-shot prefetch of an exact finite query, never an infeasibility
                # proof or a persistent failure cache. Probes cannot consume it.
                prefetched_unknown.add(key)
            else:
                query_cache[key] = answer
                dominance[key[0]].append((key[1], answer))
        pool_batches += 1

    def route(aid, start, end, world, form, guide=()):
        check()
        obs = obstacles_key(world, aid)
        base = (scene.aircraft_type(aid), form, pose_key(start), pose_key(end), tuple(guide))
        key = base,obs
        if key in query_cache:
            cache_stats['query_hits'] += 1
            return query_cache[key]
        for superset, answer in dominance[base]:
            if superset >= obs:
                cache_stats['subset_hits'] += 1
                query_cache[key] = answer
                return answer
        if not probe_mode and key in prefetched_unknown:
            prefetched_unknown.remove(key)
            cache_stats['prefetched_unknown_hits'] += 1
            return None
        cache_stats['query_misses'] += 1
        kind = scene.aircraft_type(aid).name
        planner_key = kind,form
        if planner_key not in planners:
            # CurveRRT uses the connector and geometric checker, not the graph's
            # precomputed edges. Rebind its connector cache to the actual form.
            from functools import lru_cache
            network = copy.copy(tow[kind])
            network.wings = form
            network._cached_static_connector = lru_cache(maxsize=2048)(network._static_connector)
            planners[planner_key] = CurveRRT(network, seed, stats, iterations=limits['path_iterations'])
        shapes = tuple(_buffered_outline(scene,scene.aircraft_type(other).name,p,f,scene.clearance_m+.15,stats=cache_stats)
                       for other,(p,f) in world.items() if other!=aid) + (island_polygon(scene).buffer(scene.clearance_m+.15),)
        before = time.perf_counter()
        hopeless = False
        if os.environ.get('STATIC_PRECHECK_OFF', '0') != '1':
            hopeless = not _disk_connected(tow[kind], scene.aircraft_type(aid), start, end, shapes, form)
            cache_stats['precheck_microseconds'] += round((time.perf_counter()-before)*1e6)
        if hopeless:
            cache_stats['precheck_pruned'] += 1
            if os.environ.get('STATIC_PRECHECK_AUDIT', '0') != '1':
                check()
                return None
        before = time.perf_counter()
        try:
            answer = planners[planner_key].plan_between(start,end,obstacles=shapes,guide=guide,deadline=deadline)
        except TimeoutError:
            raise BudgetExpired() from None
        finally:
            cache_stats['path_microseconds'] += round((time.perf_counter()-before)*1e6)
        check()
        if answer is not None:
            query_cache[key] = answer
            dominance[base].append((obs,answer))
            if hopeless:
                cache_stats['precheck_violations'] += 1
                emit('[precheck-VIOLATION] '+aid)
        # A finite failure is never stored: another branch/budget may succeed.
        return answer

    def nose(aid,p):
        from deck_rl.domain import Pose
        distance = scene.aircraft_type(aid).outline_length_m*.5
        theta = math.radians(p.heading_deg)
        return Pose(p.x+distance*math.cos(theta),p.y+distance*math.sin(theta),p.heading_deg)

    def dispatch(st, aid, result, desired, kind, source_id, target_id, form):
        target_nose = nose(aid,result.poses[0])
        options = []
        for rid,(position,free,speed) in st.tugs.items():
            travel = math.hypot(position.x-target_nose.x,position.y-target_nose.y)/(speed*60)
            options.append((max(desired,st.clock,free+travel),rid,travel))
        begin,rid,travel = min(options)
        position,free,speed = st.tugs[rid]
        if travel>1e-9:
            st.mobile.append(dict(resourceID=rid,kind='empty',startMin=free,endMin=free+travel,
                                  poses=[list(pose_key(position)),list(pose_key(target_nose))]))
        end = begin+result.duration_min
        key = f'{kind}:{aid}' if kind in {'recovery','launch_tow'} else f'{kind}:{len(st.moves)}:{aid}'
        st.moves[key] = PlannedMovement(aid,kind,begin,end,result.poses,
            sum(math.hypot(b.x-a.x,b.y-a.y) for a,b in zip(result.poses,result.poses[1:])),
            (source_id,target_id),None,form,'tow_reversible',False,rid)
        attached = [nose(aid,p) for p in result.poses]
        st.mobile.append(dict(resourceID=rid,kind='tow',aircraftID=aid,startMin=begin,endMin=end,
                              poses=[list(pose_key(p)) for p in attached]))
        st.attachments.append(dict(resource_id=rid,aircraft_id=aid,start_min=begin,end_min=end))
        st.tugs[rid] = attached[-1],end,speed
        st.clock = end+max(GAP,float(scene.metadata['layout_input']['stage_intervals_min'].get('transport',0.)))
        return begin,end

    def change(st, aid, to_form):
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
        begin = max(st.clock,st.busy.get(aid,0.))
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
        ckey = (aid,site.id,current,to_form,obstacles_key(st.world,aid),blocked)
        if ckey not in conversion_cache:
            cache_stats['conversion_misses'] += 1
            conversion_cache[ckey] = transition_clear(scene,aid,site,st.world,region if blocked else None)
        else:
            cache_stats['conversion_hits'] += 1
        if not conversion_cache[ckey]:
            return False
        end = begin+cap['duration_min']
        st.wings.append(WingTask(aid,'fold' if to_form=='folded' else 'unfold',begin,end,site.pose,
                                  current,to_form,tuple(resources),job_id=jid))
        for rid in resources:
            st.resources[rid].append((begin,end))
        for key in mutex_keys:
            st.mutex[key].append((begin,end))
        st.world[aid] = site.pose,to_form
        st.clock,st.busy[aid] = end+GAP,end
        st.last_wing[aid] = to_form,progress
        return True

    def serve(st, aid):
        site_id = st.positions[aid]
        plane = scene.aircraft_by_id[aid]
        starts,ends,chosen = {},{},{}
        busy = max(st.t1,st.busy[aid],st.clock)
        for job in _topological(plane,rules):
            check()
            required = scene.metadata['static_task_wing_requirements'].get(job,'either')
            if required!='either' and st.world[aid][1]!=required:
                st.busy[aid]=busy
                if not change(st,aid,required):
                    return False
                busy = max(busy,st.clock)
            duration = rules.duration(job,plane)
            groups = rules.resources_for(job,site_id)
            keys = [f'@mutex:{i}' for i,pair in enumerate(spec.get('global_mutex',())) if job in pair]
            keys += [f'@job:{other}' for other in rules.mutex.get(job,())]
            calendars = dict(st.resources)
            calendars.update(st.mutex)
            calendars['@site'] = st.sites[site_id]
            pick = None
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

    def certify(st, launch_site):
        check()
        generated = time.perf_counter()-search_started
        stats['complete_candidates'] += 1
        finish=max(r.finish_min for r in st.rows.values())
        allocation=_allocation(scene,st.parking,st.rows,{},started,solver_name=solver_name)
        order=sorted(ids,key=lambda a:st.rows[a].launch_start_min)
        tracks, fractions = {},{}
        runway=next(r for r in scene.runways if r.id==launch_site.id)
        for aid in ids:
            tracks[aid],fractions[aid]=build_takeoff_track(runway,step_m=10.)
        context=dict(execution_contract=CONTRACT,objective_version=OBJECTIVE,
            initial_wings={aid:'unfolded' for aid in ids},recovery_gate_min=st.t1,service_gate_min=st.t2,
            objective_start_min=origin,objective_elapsed_min=finish-origin,launch_order=order,
            static_schedule_v1=dict(final_slots=st.finals,release_min=st.release,
                recovery_gate_min=st.t1,service_gate_min=st.t2,route_catalog_cache=catalog_cache,
                branch_ordering='bounded_event_dfs',execution_identity=execution_identity,
                transition_model='convex-endpoint-projection',engineering_assumptions=scene.metadata['static_engineering_assumptions']),
            support_resource_assignments=st.assignments,support_sites=st.service_sites,
            explicit_waits=getattr(st,'waits',[]),
            ground_engine_events=st.events,tow_attachments=st.attachments,static_curve_rrt=dict(stats))
        plan=MissionPlan(scene,allocation,allocation,st.moves,finish,True,(),1,time.perf_counter()-started,
                         takeoff_tracks=tracks,takeoff_roll_fraction=fractions,wing_tasks=tuple(st.wings),
                         mobile_tracks=st.mobile,batch_context=context)
        plan.batch_context['optimization_metrics']=metrics(plan)
        # A complete unchanged candidate cannot improve if its exact objective
        # is already tied/worse; this skips work without weakening certification.
        if incumbent.key is not None and objective_key(metrics(plan))>=incumbent.key:
            stats['nonimproving_complete_pruned']+=1
            return
        signature=hashlib.sha256(pickle.dumps((st.rows,st.moves,st.wings,st.events,st.assignments))).hexdigest()
        if signature in candidate_audits:
            stats['duplicate_candidate_pruned']+=1
            return
        candidate_audits.add(signature)
        before=time.perf_counter()
        audit=audit_plan(scene,plan)
        stats['certification_microseconds']+=round((time.perf_counter()-before)*1e6)
        if time.perf_counter()>=deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        before=time.perf_counter()
        clearance=build_clearance_report(scene,plan)
        stats['certification_microseconds']+=round((time.perf_counter()-before)*1e6)
        if time.perf_counter()>=deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        before=time.perf_counter()
        engine=audit_ground_engine_states(plan,{aid:tuple(EngineAction(**e) for e in es) for aid,es in st.events.items()})
        rear=audit_rear_sweeps(plan,engine['protected_windows'],rear_zone=partial(rear_clearance,from_center=True))
        plan.batch_context.update(ground_engine_audit=engine,rear_clearance_audit=rear)
        from .basedata_audit import (audit_support_jobs, audit_site_occupancy,
                                     audit_recovery_intervals, audit_stage_intervals)
        business=audit_support_jobs(plan)
        extra = [audit_site_occupancy(plan), audit_recovery_intervals(plan), audit_stage_intervals(plan)]
        for result in extra:
            business['issues'].extend(result['issues'])
            if result['status'] != 'PASS':
                business['status'] = result['status']
        plan.batch_context['static_job_audit']=business
        stats['certification_microseconds']+=round((time.perf_counter()-before)*1e6)
        if time.perf_counter() >= deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        issues=list(audit.issues)+list(clearance.violations)+engine['issues']+rear.get('conflicts',[])+business['issues']
        if not audit.ok or not clearance.ok or engine['status']!='PASS' or rear['status']!='PASS' or business['status']!='PASS':
            stats['audit_rejections']+=1
            failures.append(str(issues[:5]))
            emit('候选审计未通过，继续探索：'+str(issues[:2]))
            return
        report=ScenarioReport(str(source),scene,allocation,plan,None,audit,clearance,(),1,time.perf_counter()-started)
        before=time.perf_counter()
        accepted=incumbent.accept(report,before-search_started,generated,deadline=deadline)
        stats['certification_microseconds']+=round((time.perf_counter()-before)*1e6)
        if time.perf_counter() >= deadline:
            stats['certification_overrun_microseconds']+=round((time.perf_counter()-deadline)*1e6)
            raise BudgetExpired()
        if accepted:
            emit(f'已有可行方案，继续优化：Cmax={metrics(plan)["cmax_min"]:.6f} 分钟；翼态转换 {len(st.wings)} 次')
            if observer is not None and not probe_mode:
                observer.certified(dict(trace=list(st.trace),metrics=metrics(plan),
                    seconds=time.perf_counter()-search_started))

    def departures(st, selected=None):
        # A common launch-site branch preserves the established batch contract.
        completed=False
        for launch_site in ([selected] if selected is not None else launch_sites):
            child=copy.deepcopy(st)
            child.clock=max([child.clock,child.t1]+list(child.busy.values()))
            if any(child.positions[aid] not in scene.metadata['static_ready_slot_ids'] for aid in ids):
                continue
            if any(child.world[aid][1]!='unfolded' for aid in ids):
                continue
            child.t2=max([child.t1]+list(child.busy.values())+
                         [w.end_min for w in child.wings]+[m.end_min for m in child.moves.values()])
            child.finals=dict(child.positions)
            sequence=sorted(ids,key=lambda aid:(levels.get(child.positions[aid],0),-scene.slot_by_id[child.positions[aid]].pose.x,aid))
            runway=next(r for r in scene.runways if r.id==launch_site.id)
            ahead,tasks=dict(child.world),[]
            for aid in sequence:
                p,form=child.world[aid]
                tasks.append((aid,p,launch_site.pose,dict(ahead),form))
                ahead.pop(aid)
            prewarm(tasks)
            for aid in sequence:
                p,form=child.world[aid]
                result=route(aid,p,launch_site.pose,child.world,form)
                if result is None:
                    break
                _,end=dispatch(child,aid,result,max(child.clock,child.t2), 'launch_tow',slot_node(child.positions[aid]),slot_node(launch_site.id),form)
                release=scene.aircraft_by_id[aid].takeoff_time_min or 0.
                warm_begin=max(end,release-3.)
                warm_end=warm_begin+3.
                child.events[aid].append(asdict(EngineAction('warmup',warm_begin,warm_end,launch_site.id)))
                child.moves[f'launch:{aid}']=PlannedMovement(aid,'launch',warm_end,warm_end,(launch_site.pose,),0.,
                    ('launch',runway.id),runway.id,'unfolded','taxi_forward',True)
                finish=warm_end+runway.launch_duration_min
                row=child.rows[aid]
                child.rows[aid]=replace(row,runway_id=runway.id,launch_slot_id=launch_site.id,
                    launch_move_start_min=warm_end,launch_move_end_min=warm_end,launch_start_min=warm_end,
                    launch_end_min=finish,finish_min=finish)
                child.clock=max(child.clock,finish+max(GAP,float(scene.metadata['layout_input']['stage_intervals_min'].get('departure',0.))))
                child.world.pop(aid)
            else:
                certify(child,launch_site)
                completed=True
        return completed

    def candidates_for(st):
        result=[]
        taken=set(st.positions.values())|set(scene.deck_slot_ids)
        if st.recovered<len(fleet):
            plane=fleet[st.recovered]
            for site in scene.compatible_slots(plane.id):
                if site.id in unavailable or site.id in taken or 'launch_staging' in site.roles:
                    continue
                if spec.get('parking_mode') == 'packed_forward' and not site.id.startswith('__free_recovery__:PK'):
                    continue
                shape=aircraft_polygon(scene.aircraft_type(plane.id),site.pose,form='unfolded')
                if region is not None and shape.intersects(region):
                    continue
                if not deck_polygon(scene).covers(shape.buffer(scene.clearance_m*.5)) or shape.distance(island_polygon(scene))<scene.clearance_m:
                    continue
                if any(shape.distance(aircraft_polygon(scene.aircraft_type(a),p,form=f))<scene.clearance_m
                       for a,(p,f) in st.world.items()):
                    continue
                result.append(Candidate('recover',plane.id,site.id,estimated_min=math.hypot(site.pose.x-entry.x,site.pose.y-entry.y)/45.))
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
            for site in scene.compatible_slots(aid):
                if site.id in unavailable or site.id in taken or 'launch_staging' in site.roles:
                    continue
                if st.t1 is not None and aid not in st.served and site.id in supports[aid]:
                    kind='transfer'
                else:
                    kind='aside'
                # Endpoint checks are cheap; the complete route and time-dependent
                # restrictions are still checked by execute below.
                shape=aircraft_polygon(scene.aircraft_type(aid),site.pose,form=current)
                if not deck_polygon(scene).covers(shape.buffer(scene.clearance_m*.5)) or shape.distance(island_polygon(scene))<scene.clearance_m:
                    continue
                if region is not None and st.release is None and shape.intersects(region):
                    continue
                if any(shape.distance(aircraft_polygon(scene.aircraft_type(a),p,form=f))<scene.clearance_m for a,(p,f) in st.world.items() if a!=aid):
                    continue
                p=st.world[aid][0]
                result.append(Candidate(kind,aid,site.id,current,math.hypot(site.pose.x-p.x,site.pose.y-p.y)/45.))
        if (st.t1 is not None and len(st.served)==len(ids)
                and all(st.world[a][1]=='unfolded' and st.positions[a] in scene.metadata['static_ready_slot_ids']
                        for a in ids)):
            result.extend(Candidate('depart',target=s.id) for s in launch_sites)
        events=[end for row in st.rows.values() for end in row.task_ends.values() if end>st.clock+1e-7]
        events += [end for end in st.busy.values() if end>st.clock+1e-7]
        if events:
            result.append(Candidate('wait',estimated_min=min(events)+GAP-st.clock))
        def priority(c):
            if c.kind=='wait':return (1 if len(st.served)==len(ids) else 5,'',c.estimated_min,'')
            site=scene.slot_by_id[c.target]
            if c.kind=='depart':return (-1,'',0.,c.target)
            if c.kind=='recover':return (0,site.id not in supports[c.aircraft],c.estimated_min,c.target)
            if c.kind=='serve':return (0,c.aircraft,0.,c.target)
            if c.kind=='unfold' and len(st.served)==len(ids):return (0,c.aircraft,0.,c.target)
            blocking=(c.aircraft in st.served and st.positions[c.aircraft] in support_ids
                      and len(st.served)<len(ids))
            rank=1 if c.kind=='transfer' else 2 if c.kind=='aside' and blocking else 3 if c.kind in {'fold','unfold'} else 4
            return (rank,c.aircraft,c.estimated_min,c.target)
        return sorted(result,key=priority)

    def execute(st,c,depth):
        aid=c.aircraft
        if c.kind=='wait':
            first=st.clock;st.clock+=c.estimated_min
            st.waits=[*getattr(st,'waits',[]),dict(start_min=first,end_min=st.clock)]
            return st
        if c.kind=='depart':
            return False if departures(st,scene.slot_by_id[c.target]) else None
        if c.kind in {'fold','unfold'}:
            return st if change(st,aid,c.to_form) else None
        if c.kind=='serve':
            return st if serve(st,aid) else None
        site=scene.slot_by_id[c.target]
        if c.kind=='recover':
            plane=scene.aircraft_by_id[aid]
            hint=hints.get((plane.type_name,site.id))
            result=route(aid,entry,site.pose,st.world,'unfolded',hint.poses if hint else ())
            if result is None:return None
            if not spec.get('recovery_rollout_exempt',True) and region is not None and _sweep(scene,plane.type_name,result.poses,form='unfolded',margin=0.).intersects(region):
                stats['restricted_recovery_rejections']+=1
                return None
            previous=st.rows[ids[st.recovered-1]].recovery_start_min if st.recovered else -math.inf
            begin=max(st.clock,plane.arrival_time_min,previous+scene.recovery_interval_min)
            st.moves[f'landing:{aid}']=PlannedMovement(aid,'landing',begin,begin,(entry,),0.,('recovery_entry','recovery_entry'),None,'unfolded','taxi_forward',True)
            st.events[aid]=[asdict(EngineAction('shutdown',begin,begin+1.,site.id))]
            _,end=dispatch(st,aid,result,begin+1.+GAP,'recovery','recovery_entry',slot_node(site.id),'unfolded')
            st.rows[aid]=AircraftSchedule(aid,site.id,'',begin,end,{}, {},end+1.,None,None,None,None,end+1.)
            st.world[aid]=site.pose,'unfolded';st.positions[aid]=site.id;st.parking[aid]=site.id
            st.busy[aid]=end+1.;st.clock=max(st.clock,end+1.+GAP);st.recovered+=1
            if st.recovered==len(fleet):
                st.t1=max(st.busy.values());st.release=max(r.recovery_start_min for r in st.rows.values())
            return st
        p,form=st.world[aid]
        result=route(aid,p,site.pose,st.world,form)
        if result is None:return None
        desired=max(st.clock,st.busy[aid])
        if region is not None and (st.release is None or desired<st.release-1e-7) and _sweep(scene,scene.aircraft_type(aid).name,result.poses,form=form,margin=0.).intersects(region):
            stats['restricted_transfer_rejections']+=1
            return None
        _,end=dispatch(st,aid,result,desired,'relocate' if aid not in st.served else 'relocate_step',slot_node(st.positions[aid]),slot_node(site.id),form)
        st.positions[aid]=site.id;st.world[aid]=site.pose,form;st.busy[aid]=end+1.
        return st

    def probe(st,depth,requested,seconds):
        nonlocal stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners
        nonlocal incumbent,deadline,search_started,probe_mode,candidate_audits,budget
        if seconds<=0 or len(requested)<2:return []
        if deadline-time.perf_counter()<len(requested)*seconds+1.:
            return []
        saved=(stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners,
               incumbent,deadline,search_started,probe_mode,candidate_audits,budget)
        state_digest=hashlib.sha256(pickle.dumps(st)).hexdigest()
        cache_digest=hashlib.sha256(pickle.dumps((query_cache,dominance,conversion_cache,state_labels))).hexdigest()
        initial_key=incumbent.key
        base_history=len(incumbent.history);outcomes=[]
        try:
            for c in requested:
                began=time.perf_counter();deadline=began+seconds;search_started=began;probe_mode=True;budget=seconds
                stats=Counter();cache_stats=Counter();query_cache=dict(saved[2])
                dominance=defaultdict(list,{k:list(v) for k,v in saved[3].items()})
                conversion_cache=dict(saved[4]);state_labels=copy.deepcopy(saved[5]);planners={}
                incumbent=copy.deepcopy(saved[7],{id(scene):scene});candidate_audits=set(saved[11])
                reason='finite_subtree_exhausted'
                try:
                    child=execute(copy.deepcopy(st),c,depth)
                    if child is not None and child is not False:search(child,depth+1)
                except BudgetExpired:
                    reason='budget_unknown'
                elapsed=time.perf_counter()-began
                new=incumbent.history[base_history:]
                outcomes.append(dict(candidate_id=c.identity,budget_seconds=seconds,wall_seconds=elapsed,
                    initial_state_sha256=state_digest,initial_cache_sha256=cache_digest,initial_incumbent_key=initial_key,
                    outcome='certified_improvement' if new else 'unknown',termination=reason,
                    best_key=incumbent.key,first_new_certified_seconds=new[0]['certified_seconds'] if new else None,
                    statistics=dict(stats),cache=dict(cache_stats)))
                if time.perf_counter()>=saved[8]:break
        finally:
            (stats,cache_stats,query_cache,dominance,conversion_cache,state_labels,planners,
             incumbent,deadline,search_started,probe_mode,candidate_audits,budget)=saved
        if (state_digest!=hashlib.sha256(pickle.dumps(st)).hexdigest() or initial_key!=incumbent.key or
                cache_digest!=hashlib.sha256(pickle.dumps((query_cache,dominance,conversion_cache,state_labels))).hexdigest()):
            raise RuntimeError('Exact branch probe mutated its parent state/incumbent/cache')
        stats['probe_groups']+=1;stats['probe_microseconds']+=round(sum(o['wall_seconds'] for o in outcomes)*1e6)
        check()
        return outcomes

    def search(st,depth=0):
        check();stats['search_nodes']+=1
        if stats['search_nodes']%500==0 and not probe_mode:
            emit(f'搜索进度：节点 {stats["search_nodes"]}，回收 {st.recovered}/{len(ids)}，保障 {len(st.served)}/{len(ids)}，认证解 {incumbent.report is not None}')
        if stats['search_nodes']>limits['nodes']:raise BudgetExpired('node_limit')
        if depth>=limits['depth']:
            stats['depth_limit']+=1;return
        stats['max_recovered']=max(stats['max_recovered'],st.recovered)
        if st.recovered==len(fleet) and _dominated(st,state_labels,depth):
            stats['state_dominance_pruned']+=1;return
        if incumbent.key is not None and round((st.clock-origin)*1e6)>incumbent.key[0]:
            stats['bound_pruned']+=1;return
        before=time.perf_counter();candidates=candidates_for(st)
        stats['candidate_generation_microseconds']+=round((time.perf_counter()-before)*1e6)
        if not candidates:return
        before=time.perf_counter();state_id=hashlib.sha256(pickle.dumps(st)).hexdigest()
        stats['state_identity_microseconds']+=round((time.perf_counter()-before)*1e6)
        rows=glob=None
        if scorer is not None or (observer is not None and not probe_mode):
            before=time.perf_counter()
            rows,glob=features(scene,st,candidates,incumbent,deadline-time.perf_counter(),budget,entry)
            stats['feature_microseconds']+=round((time.perf_counter()-before)*1e6)
        order=list(range(len(candidates)))
        if scorer is not None:
            before=time.perf_counter();order=validate_order(scorer.order(rows,glob,state_id),len(candidates))
            stats['inference_microseconds']+=round((time.perf_counter()-before)*1e6)
        check();stats['full_candidates']+=len(candidates)
        for c in candidates:
            stats['candidate_kind_'+c.kind]+=1
            if c.target and is_free_recovery_site(scene.slot_by_id[c.target]):
                stats['free_recovery_'+c.kind+'_candidates']+=1
            if st.t1 is None and c.kind in {'fold','unfold'}:
                stats['pre_t1_wing_candidates']+=1
        event=dict(state_id=state_id,depth=depth,after_t1=st.t1 is not None,recovered=st.recovered,
            has_incumbent=incumbent.report is not None,incumbent_key=incumbent.key,
            candidate_ids=[c.identity for c in candidates],candidates=[asdict(c) for c in candidates],
            rows=rows,global_features=glob,order=order,full_count=len(candidates),
            limits=dict(limits),contract=CANDIDATE_CONTRACT)
        if observer is not None and not probe_mode:
            observer.decision(event,lambda indices,seconds:probe(st,depth,[candidates[i] for i in indices],seconds))
        per_owner=Counter();recovery_count=0;admitted=0
        for index in order:
            check();c=candidates[index]
            if c.kind=='recover':
                if recovery_count>=limits['recovery_sites']:
                    stats['recovery_site_limit']+=1;continue
                recovery_count+=1
            if c.kind in {'transfer','aside'}:
                if per_owner[c.aircraft]>=limits['transfer_sites']:
                    stats['transfer_site_limit']+=1;continue
                per_owner[c.aircraft]+=1
            child=copy.deepcopy(st);child.trace.append((state_id,c.identity))
            executed=execute(child,c,depth)
            if executed is None:
                stats['candidate_validation_unknown_or_rejected']+=1
                continue
            stats['executable_candidates']+=1;admitted+=1
            if observer is not None and not probe_mode:
                observer.executed(dict(state_id=state_id,candidate_id=c.identity,
                    validation='necessary_path_checks_passed' if c.kind in {'recover','transfer','aside','depart'} else 'operation_checks_passed'))
            if executed is not False:search(executed,depth+1)
            if admitted>=limits['branch_cap']:
                stats['branch_limit']+=1;break
        if observer is not None and not probe_mode:
            observer.finished(dict(state_id=state_id,retained_count=admitted,targets_considered=dict(per_owner)))

    initial=SearchState(clock=origin)
    for a in scene.deck_aircraft:
        initial.world[a.id]=scene.slot_by_id[a.slot_id].pose,a.wings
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
    ready_ids = set(scene.metadata['static_ready_slot_ids'])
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
    construct_mode = os.environ.get('STATIC_DECK_CONSTRUCT') or ('off' if scorer is not None or observer is not None else 'improve')
    if construct_mode not in {'first', 'only', 'improve', 'off'}:
        raise ValueError('STATIC_DECK_CONSTRUCT 必须是 first / only / improve / off')
    if scorer is not None and construct_mode in {'only', 'improve'}:
        raise ValueError('学习排序不能只运行未评分构造；使用 off 或 first')
    improving = construct_mode == 'improve'
    layout_cap = int(os.environ.get('STATIC_DECK_LAYOUT_CAP') or (400 if improving else 40))
    chain_cap = int(os.environ.get('STATIC_DECK_CHAIN_NODES') or (20000 if improving else 4000))
    stagnation_s = float(os.environ.get('STATIC_DECK_STAGNATION_S') or 60.)
    exit_prune = os.environ.get('STATIC_DECK_EXIT_PRUNE', '1') == '1'
    if layout_cap < 1 or chain_cap < 1 or not math.isfinite(stagnation_s) or stagnation_s <= 0:
        raise ValueError('构造布局/节点上限及停滞秒数必须为正数')
    progress = dict(certified=0, improved_at=math.inf)


    class _ConstructionExhausted(Exception):
        pass


    def _stagnation():
        if incumbent.report is not None and time.perf_counter() - progress['improved_at'] > stagnation_s:
            raise _ConstructionExhausted('constructive_stagnant')


    def parking_sites(st, plane):
        # Reuse the exact same cheap eligibility checks as the event search.
        options = [scene.slot_by_id[c.target] for c in candidates_for(st) if c.kind == 'recover']
        options.sort(key=lambda site: (site.id not in supports[plane.id],
            'recovery_slot' not in site.roles,
            math.hypot(site.pose.x-entry.x, site.pose.y-entry.y), site.id))
        return options


    def chain_step(st, pending, depth):
        check()
        _stagnation()
        if construction['chain_nodes'] >= chain_cap:
            raise _ConstructionExhausted('constructive_chain_node_limit')
        if depth > 6*len(ids)+12:
            construction['depth_limit'] += 1
            return False
        construction['chain_nodes'] += 1
        # Bind resources, jobs, vehicles, wings and the exact timeline too.
        key = hashlib.sha256(pickle.dumps((st, pending, depth))).digest()
        if key in chain_memo:
            return False
        if not pending:
            if not departures(st):
                return False
            construction['complete'] += 1
            if len(incumbent.history) > progress['certified']:
                progress['certified'] = len(incumbent.history)
                progress['improved_at'] = time.perf_counter()
            return incumbent.report is not None and not improving
        taken = set(st.positions.values()) | set(scene.deck_slot_ids)
        options = {}
        free = {aid: [site for site in scene.slots if site.id in supports[aid] and site.id not in taken]
                for aid in pending}
        prewarm([(aid, st.world[aid][0], site.pose, st.world, 'unfolded')
                 for aid in pending for site in free[aid]])
        for aid in pending:
            options[aid] = [site for site in free[aid]
                            if route(aid, st.world[aid][0], site.pose, st.world, 'unfolded') is not None]
        if construction['chain_nodes'] <= 40 or construction['chain_nodes'] % 200 == 0:
            emit(f"构造链节点 {construction['chain_nodes']}：待保障 {sorted(pending)}；"
                 f"可达空保障位 { {aid: [s.id for s in reach] for aid, reach in sorted(options.items())} }")
        if os.environ.get('STATIC_DECK_CLAIM_ORDER', 'work') == 'work':
            # Longest service first: a stand opened at T1 goes to whoever needs it longest.
            order = sorted(pending, key=lambda a: (-work[a], len(options[a]), a))
        else:
            order = sorted(pending, key=lambda a: (len(options[a]), a))
        construction['claim_target_limit'] += sum(max(0,len(options[aid])-min(3,limits['transfer_sites'])) for aid in order)
        branches = [('claim', aid, site) for aid in order
                    for site in options[aid][:min(3, limits['transfer_sites'])]]
        if not branches:
            # Nobody can reach a free stand: a served neighbour must give one up.
            occupants = [a for a in ids if a not in pending and st.positions[a] in supports[a]]
            construction['yield_owner_limit'] += max(0,len(occupants)-4)
            pairs = []
            for owner in occupants[:4]:
                spots = [s for s in waiting if s.id not in taken
                         and s.id in {x.id for x in scene.compatible_slots(owner)}]
                construction['yield_target_limit'] += max(0,len(spots)-5)
                pairs.extend((owner,s) for s in spots[:5])
            prewarm([(owner, st.world[owner][0], s.pose, st.world, 'unfolded') for owner, s in pairs])
            branches.extend(('yield', owner, s) for owner, s in pairs
                            if route(owner, st.world[owner][0], s.pose, st.world, 'unfolded') is not None)
        construction['branch_limit'] += max(0,len(branches)-limits['branch_cap'])
        for kind, aid, site in branches[:limits['branch_cap']]:
            check()
            child = copy.deepcopy(st)
            if kind == 'claim':
                if execute(child, Candidate('transfer', aid, site.id, 'unfolded'), 0) is None:
                    continue
                if execute(child, Candidate('serve', aid, site.id), 0) is None:
                    continue
                if child.world[aid][1] != 'unfolded':
                    construction['wing_fallbacks'] += 1
                    continue
                rest = pending - {aid}
            else:
                if execute(child, Candidate('aside', aid, site.id, 'unfolded'), 0) is None:
                    continue
                rest = pending
            if chain_step(child, rest, depth+1):
                return True
        chain_memo.add(key)
        return False


    def support_chain(st):
        base = copy.deepcopy(st)
        for aid in ids:
            if base.positions[aid] in supports[aid] and execute(base, Candidate('serve', aid, base.positions[aid]), 0) is None:
                return False
        if any(base.world[aid][1] != 'unfolded' for aid in ids):
            construction['wing_fallbacks'] += 1
            return False
        return chain_step(base, frozenset(a for a in ids if base.positions[a] not in supports[a]), 0)


    def park(index, st):
        check()
        _stagnation()
        if index == len(fleet):
            if construction['layouts'] >= layout_cap:
                raise _ConstructionExhausted('constructive_layout_limit')
            construction['layouts'] += 1
            if construction['layouts'] == 1 or construction['layouts'] % 25 == 0:
                emit(f"构造：已评估布局 {construction['layouts']}，认证解 {len(incumbent.history)} 个，"
                     f"保障链节点 {construction['chain_nodes']}")
            return support_chain(st)
        plane = fleet[index]
        options = parking_sites(st, plane)
        construction['recovery_site_limit'] += max(0,len(options)-limits['recovery_sites'])
        for site in options[:limits['recovery_sites']]:
            check()
            child = copy.deepcopy(st)
            if execute(child, Candidate('recover', plane.id, site.id), 0) is None:
                construction['parking_route_failures'] += 1
                continue
            move = child.moves[f'recovery:{plane.id}']
            swept = _sweep(scene, plane.type_name, move.poses, margin=0., form='unfolded')
            if any(swept.intersects(aircraft_polygon(scene.aircraft_type(a),p,form=f).buffer(scene.clearance_m-1e-9))
                   for a,(p,f) in st.world.items()):
                continue
            if exit_prune and site.id not in supports[plane.id]:
                # Exit pruning: parking off a support stand is only allowed while a
                # free stand is still reachable from it in the world as it is now.
                taken = set(child.positions.values()) | set(scene.deck_slot_ids)
                free = [s for s in scene.slots if s.id in supports[plane.id] and s.id not in taken]
                if not any(route(plane.id, child.world[plane.id][0], s.pose, child.world, 'unfolded') is not None
                           for s in free):
                    construction['exit_pruned'] += 1
                    continue
            if park(index+1, child) and not improving:
                return True
        return False


    def construct(initial):
        progress['improved_at'] = time.perf_counter()
        try:
            if park(0, initial) and not improving:
                construction['solved'] = 1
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
    try:
        if construct_mode!='off':
            construct(initial)
        if not (construct_mode in {'only','improve'} and incumbent.report is not None):
            search(initial)
    except BudgetExpired as error:
        reason=str(error) or 'wall_clock_budget'
    else:
        if construct_mode in {'only','improve'} and incumbent.report is not None:
            reason=construct_reason[0]
    finally:
        cleanup_started = time.perf_counter()
        if pool is not None:
            pool.terminate()
            pool.join()
        stats['pool_cleanup_microseconds'] = round((time.perf_counter()-cleanup_started)*1e6)
        stats['return_overrun_microseconds'] = max(0, round((time.perf_counter()-deadline)*1e6))
    elapsed=time.perf_counter()-search_started
    summary=dict(execution_contract=CONTRACT,objective_version=OBJECTIVE,termination_reason=reason,
        candidate_contract=CANDIDATE_CONTRACT,
        construction=dict(construction,mode=construct_mode,reason=construct_reason[0],
            ordering='unscored_heuristic',limits=dict(layouts=layout_cap,chain_nodes=chain_cap,
            claim_targets=min(3,limits['transfer_sites']),yield_owners=4,yield_targets=5,
            branches=limits['branch_cap'],stagnation_seconds=stagnation_s),
            exit_prune_is_heuristic=True),
        pool=dict(workers=pool_workers,armed=pool is not None,batches=pool_batches,wait_seconds=pool_wait,fallbacks=0),
        fallback_used=False,
        ordering='learned' if require_branch_policy else 'random' if scorer is not None else 'heuristic',
        policy_metadata=getattr(scorer,'checkpoint_metadata',None),
        budget_seconds=budget,search_and_certification_seconds=elapsed,
        input_seconds=entered-started,contract_seconds=pre_started-entered,catalog_seconds=preprocessing,
        end_to_end_solver_seconds=time.perf_counter()-started,
        uncertified_deadline_candidate_discarded=bool(stats['certification_overrun_microseconds']),
        limits=limits,statistics=dict(stats),cache=dict(cache_stats),route_catalog_cache=catalog_cache,
        improvements=incumbent.history,first_solution=incumbent.history[0] if incumbent.history else None,
        execution_identity=execution_identity,source_sha256=scene.metadata['layout_input'].get('source_sha256'),
        audit_rejection_examples=failures[-5:],
        search_model=('a+b construction (exit-pruned parking, claim/yield chain) then '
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
