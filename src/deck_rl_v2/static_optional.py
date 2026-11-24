"""Bounded event search for static_deck_v1's optional-wing contract.

Moves and wing operations are serial decisions; ordinary jobs may overlap on
different aircraft with explicit resource calendars. Every branch owns its
timeline. Only fully audited snapshots can become the incumbent.
"""
from __future__ import annotations

import copy
import math
import os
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

    def accept(self, report, elapsed, generated):
        if not report.feasible:
            return False
        value = metrics(report.plan)
        key = objective_key(value)
        if self.key is not None and key >= self.key:
            return False
        # The immutable source scene may be shared; every mutable result object
        # and all nested event dictionaries belong to this certified snapshot.
        memo = {id(report.scenario): report.scenario}
        self.report = copy.deepcopy(report, memo)
        self.key = key
        self.history.append(dict(certified_seconds=elapsed, candidate_seconds=generated, metrics=value))
        return True


def solve(scene, policy, source, started, budget, seed, emit, *, require_branch_policy=False):
    from .paper_ppo_rrt import CurveRRT
    from .static_deck import (_cached_route_catalog, _with_packed_slots, restricted_region,
                             _buffered_outline, _departure_levels, _topological,
                             _service_sites, _catalog_cache_identity, _chain_policy)
    entered = time.perf_counter()
    scene = prepare(scene)
    # v1 observations omit wings, ongoing jobs and recovery progress. Explicitly
    # reject them rather than silently scoring the new action space as v1.
    scorer = _chain_policy(policy) if policy is not None else None
    if require_branch_policy or scorer is not None:
        raise ValueError('static_deck_rl_v1: 旧静态链 feature schema v1 不兼容按需翼态执行契约 v2；需要重新训练匹配新动作/状态的检查点')
    spec = scene.metadata['static_schedule_v1']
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
    catalog, catalog_cache = _cached_route_catalog(scene, taxi, tow)
    emit('静态路径目录缓存：' + ('命中' if catalog_cache['hit'] else '未命中并构建'))
    if spec.get('parking_mode') == 'packed_forward':
        scene = _with_packed_slots(scene)
        scene.metadata['static_ready_slot_ids'] += [s.id for s in scene.slots if s.id.startswith('__free_recovery__:PK')]
    preprocessing = time.perf_counter()-pre_started
    search_started = time.perf_counter()
    deadline = search_started + max(0., budget)
    execution_identity = _catalog_cache_identity(scene)
    launch_sites = [s for s in scene.slots if 'launch_staging' in s.roles and s.id in declared_warm_sites(scene)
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
        try:
            answer = planners[planner_key].plan_between(start,end,obstacles=shapes,guide=guide,deadline=deadline)
        except TimeoutError:
            raise BudgetExpired() from None
        cache_stats['path_microseconds'] += round((time.perf_counter()-before)*1e6)
        check()
        if answer is not None:
            query_cache[key] = answer
            dominance[base].append((obs,answer))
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
        allocation=_allocation(scene,st.parking,st.rows,{},started,solver_name='static_deck_v1')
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
            ground_engine_events=st.events,tow_attachments=st.attachments,static_curve_rrt=dict(stats))
        plan=MissionPlan(scene,allocation,allocation,st.moves,finish,True,(),1,time.perf_counter()-started,
                         takeoff_tracks=tracks,takeoff_roll_fraction=fractions,wing_tasks=tuple(st.wings),
                         mobile_tracks=st.mobile,batch_context=context)
        plan.batch_context['optimization_metrics']=metrics(plan)
        before=time.perf_counter()
        audit=audit_plan(scene,plan)
        clearance=build_clearance_report(scene,plan)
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
        if incumbent.accept(report,time.perf_counter()-search_started,generated):
            emit(f'已有可行方案，继续优化：Cmax={metrics(plan)["cmax_min"]:.6f} 分钟；翼态转换 {len(st.wings)} 次')

    def departures(st):
        # A common launch-site branch preserves the established batch contract.
        for launch_site in launch_sites:
            child=copy.deepcopy(st)
            child.clock=max([child.clock,child.t1]+list(child.busy.values()))
            if any(child.positions[aid] not in scene.metadata['static_ready_slot_ids'] for aid in ids):
                continue
            if any(child.world[aid][1]!='unfolded' for aid in ids):
                continue
            child.t2=max([child.t1]+list(child.busy.values())+
                         [w.end_min for w in child.wings]+[m.end_min for m in child.moves.values()])
            child.finals=dict(child.positions)
            sequence=sorted(ids,key=lambda aid:(levels.get(child.positions[aid],0),-child.world[aid][0].x))
            runway=next(r for r in scene.runways if r.id==launch_site.id)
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

    def search(st,depth=0):
        check()
        stats['search_nodes']+=1
        if stats['search_nodes']>limits['nodes']:
            raise BudgetExpired('node_limit')
        if depth>=limits['depth']:
            stats['depth_limit']+=1
            return
        stats['max_recovered']=max(stats['max_recovered'],st.recovered)
        if st.recovered==len(fleet) and _dominated(st,state_labels,depth):
            stats['state_dominance_pruned']+=1
            return
        if incumbent.key is not None and round((st.clock-origin)*1e6)>incumbent.key[0]:
            stats['bound_pruned']+=1
            return
        if st.recovered<len(fleet):
            plane=fleet[st.recovered]
            aid=plane.id
            taken=set(st.positions.values())|set(scene.deck_slot_ids)
            options=[]
            for site in scene.compatible_slots(aid):
                if site.id in taken or 'launch_staging' in site.roles:
                    continue
                shape=aircraft_polygon(scene.aircraft_type(aid),site.pose,form='unfolded')
                if region is not None and shape.intersects(region):
                    continue
                if not deck_polygon(scene).covers(shape.buffer(scene.clearance_m*.5)) or shape.distance(island_polygon(scene))<scene.clearance_m:
                    continue
                if any(shape.distance(aircraft_polygon(scene.aircraft_type(other),p,form=f))<scene.clearance_m
                       for other,(p,f) in st.world.items()):
                    continue
                options.append(site)
            options.sort(key=lambda s:(s.id not in supports[aid], 'recovery_slot' not in s.roles,
                                      math.hypot(s.pose.x-entry.x,s.pose.y-entry.y)))
            for site in options[:limits['recovery_sites']]:
                hint=hints.get((plane.type_name,site.id))
                result=route(aid,entry,site.pose,st.world,'unfolded',hint.poses if hint else ())
                if result is None:
                    continue
                if not spec.get('recovery_rollout_exempt',True) and region is not None and _sweep(
                        scene,plane.type_name,result.poses,form='unfolded',margin=0.).intersects(region):
                    stats['restricted_recovery_rejections']+=1
                    continue
                child=copy.deepcopy(st)
                previous=child.rows[ids[st.recovered-1]].recovery_start_min if st.recovered else -math.inf
                begin=max(child.clock,plane.arrival_time_min,previous+scene.recovery_interval_min)
                child.moves[f'landing:{aid}']=PlannedMovement(aid,'landing',begin,begin,(entry,),0.,
                    ('recovery_entry','recovery_entry'),None,'unfolded','taxi_forward',True)
                child.events[aid]=[asdict(EngineAction('shutdown',begin,begin+1.,site.id))]
                _,end=dispatch(child,aid,result,begin+1.+GAP,'recovery','recovery_entry',slot_node(site.id),'unfolded')
                child.rows[aid]=AircraftSchedule(aid,site.id,'',begin,end,{}, {},end+1.,None,None,None,None,end+1.)
                child.world[aid]=site.pose,'unfolded'
                child.positions[aid]=site.id
                child.parking[aid]=site.id
                child.busy[aid]=end+1.
                child.clock=max(child.clock,end+1.+GAP)
                child.recovered+=1
                if child.recovered==len(fleet):
                    child.t1=max(child.busy.values())
                    child.release=max(r.recovery_start_min for r in child.rows.values())
                search(child,depth+1)
            # Fold/unfold are genuine alternatives before choosing the next
            # recovery site; failures recurse back through both earlier choices.
            for other in ids[:st.recovered]:
                child=copy.deepcopy(st)
                target='folded' if st.world[other][1]=='unfolded' else 'unfolded'
                if change(child,other,target):
                    search(child,depth+1)
            return
        # Schedule jobs on occupied support sites first, retaining simultaneous
        # resource calendars. Their future completion times remain in the state.
        for aid in ids:
            if aid not in st.served and st.positions[aid] in supports[aid]:
                child=copy.deepcopy(st)
                if serve(child,aid):
                    search(child,depth+1)
                return
        if len(st.served)==len(ids):
            departures(st)
        pending=[aid for aid in ids if aid not in st.served]
        taken=set(st.positions.values())|set(scene.deck_slot_ids)
        choices=[]
        for aid in pending:
            for site in scene.compatible_slots(aid):
                if site.id in supports[aid] and site.id not in taken:
                    choices.append((0,aid,site))
        # Let served aircraft vacate a stand; optional moves elsewhere also
        # remain branches even when a direct support route exists.
        for aid in ids:
            for site in scene.compatible_slots(aid):
                if site.id not in taken and site.id not in support_ids and 'launch_staging' not in site.roles:
                    choices.append((1,aid,site))
        choices.sort(key=lambda v:(v[0],v[1],math.hypot(v[2].pose.x-st.world[v[1]][0].x,v[2].pose.y-st.world[v[1]][0].y)))
        admitted=0
        per_owner=Counter()
        for priority,aid,site in choices:
            if per_owner[aid]>=limits['transfer_sites']:
                stats['transfer_site_limit']+=1
                continue
            per_owner[aid]+=1
            result=route(aid,st.world[aid][0],site.pose,st.world,st.world[aid][1])
            if result is None:
                continue
            child=copy.deepcopy(st)
            start,end=dispatch(child,aid,result,max(child.clock,child.busy[aid]),'relocate' if aid not in st.served else 'relocate_step',
                               slot_node(child.positions[aid]),slot_node(site.id),st.world[aid][1])
            child.positions[aid]=site.id
            child.world[aid]=site.pose,st.world[aid][1]
            child.busy[aid]=end+1.
            search(child,depth+1)
            admitted+=1
            if admitted>=limits['branch_cap']:
                stats['branch_limit']+=1
                break
        for aid in ids:
            child=copy.deepcopy(st)
            target='folded' if st.world[aid][1]=='unfolded' else 'unfolded'
            if change(child,aid,target):
                search(child,depth+1)

    initial=SearchState(clock=origin)
    for a in scene.deck_aircraft:
        initial.world[a.id]=scene.slot_by_id[a.slot_id].pose,a.wings
    for r in scene.metadata.get('basedata',{}).get('moveres',()):
        if r['type']=='R015':
            initial.tugs[str(r['id'])]=scene.slot_by_id[r['cspos']].pose,0.,float(r['speed'])
    if not initial.tugs:
        raise ValueError('静态调度需要真实 R015 牵引资源')
    reason='finite_search_exhausted'
    try:
        search(initial)
    except BudgetExpired as error:
        reason=str(error) or 'wall_clock_budget'
    elapsed=time.perf_counter()-search_started
    summary=dict(execution_contract=CONTRACT,objective_version=OBJECTIVE,termination_reason=reason,
        budget_seconds=budget,search_and_certification_seconds=elapsed,
        input_seconds=entered-started,contract_seconds=pre_started-entered,catalog_seconds=preprocessing,
        end_to_end_solver_seconds=time.perf_counter()-started,
        uncertified_deadline_candidate_discarded=bool(stats['certification_overrun_microseconds']),
        limits=limits,statistics=dict(stats),cache=dict(cache_stats),route_catalog_cache=catalog_cache,
        improvements=incumbent.history,first_solution=incumbent.history[0] if incumbent.history else None,
        execution_identity=execution_identity,source_sha256=scene.metadata['layout_input'].get('source_sha256'),
        audit_rejection_examples=failures[-5:],search_model='bounded serial-move event DFS; whole-job support visits; stable topological job order, earliest resource assignment, eager on-site service; implicit waits to resource/activity completion; complete-calendar state dominance after T1',
        claim='本次预算内已找到并认证的最好解' if incumbent.report else 'search_incomplete; no certified feasibility evidence')
    if incumbent.report is not None:
        report=incumbent.report
        report.plan.batch_context['optimization']=summary
        report.wall_seconds=time.perf_counter()-started
        emit('返回当前最好认证方案：'+reason)
        return report
    allocation=_allocation(scene,{}, {},{},started,status='search_incomplete',solver_name='static_deck_v1')
    message='search_incomplete：本次有限搜索尚无完整认证解；'+reason
    plan=diagnostic_plan(scene,allocation,reason=message)
    plan.batch_context['optimization']=summary
    return ScenarioReport(str(source),scene,allocation,plan,PlanBuildFailure((),message,'static_deck',plan),
                          None,None,(),1,time.perf_counter()-started,notes=(message,))
