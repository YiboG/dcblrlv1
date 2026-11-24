"""Masked policy-gradient search and physical rollout for one-stop batch service."""
from __future__ import annotations

from itertools import product
import math
import time

import numpy as np
from shapely import distance, intersects

from .algorithms import algorithm_entry
from .basedata_audit import audit_site_occupancy, audit_support_jobs
from .batch_solver import _allocation, _construct, _launch_order, _networks, _recovery_handoff, _route_catalog, _settings, _sweep
from .clearance import build_clearance_report
from .geometry import aircraft_polygon
from .ground_actions import declared_warm_sites
from .landing_route import parking_allowed, recovery_forward
from .mission import MissionPlan, PlanBuildFailure
from .pipeline import ScenarioReport, audit_plan
from .recovery_parking import is_free_recovery_site, recovery_parking_allowed


ALGORITHM = "batch_route_rl"


class MaskedPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.weights = {
            "recovery": np.array([2., -.1, .7, 1., .4]),
            "transfer": np.array([-1., -.25, .2, 0., 0.]),
            "service": np.array([-1., .1, .5, 0., 0.]),
            "departure": np.array([-1., 0., 0., 0., 0.]),
        }
        self.baseline = 0.

    def ranked(self, stage, features, explore):
        matrix = np.asarray(features, dtype=float)
        logits = matrix @ self.weights[stage]
        if explore and len(logits)>1:
            logits = logits + self.rng.gumbel(0., .6, len(logits))
        return np.argsort(-logits, kind="stable")

    def gradient(self, stage, features, choice):
        matrix = np.asarray(features, dtype=float)
        if len(matrix)<2:
            return None
        logits = matrix @ self.weights[stage] / .6
        weights = np.exp(logits-np.max(logits))
        return stage, (matrix[choice] - (weights / weights.sum()) @ matrix) / .6

    def update(self, trajectory, reward):
        advantage = float(np.clip(reward-self.baseline, -2., 2.))
        self.baseline += .2*(reward-self.baseline)
        counts = {}
        totals = {}
        for stage, gradient in trajectory:
            totals[stage] = totals.get(stage, np.zeros(5)) + gradient
            counts[stage] = counts.get(stage, 0) + 1
        for stage, gradient in totals.items():
            self.weights[stage] = np.clip(self.weights[stage] + .15*advantage*gradient/counts[stage], -6., 6.)
        return sum(counts.values())


def _record(trace, transition):
    return trace if transition is None else [*trace, transition]


def _earliest_calendar_slot(calendars, resource_ids, release, duration):
    while True:
        conflicts = [end for resource_id in resource_ids for start, end in calendars.get(resource_id, ())
                     if start<release+duration-1e-9 and end>release+1e-9]
        if not conflicts:
            return release
        release = max(conflicts)


def _next_window_start(windows, release, duration):
    """Return the first legal start in one optional family of windows."""
    if not windows:
        return release
    for left, right in windows:
        start = max(release, float(left))
        if start + duration <= float(right) + 1e-9:
            return start
    return None


def _within_availability_window(scene, aircraft_id, release, duration, *, site_id=None):
    """Return the earliest support start legal for both aircraft and station.

    Aircraft and station windows are independently declared in the selected
    JSON.  A task has to fit wholly inside one window of *each* declaration;
    this loop walks the finite window boundaries to find their first overlap.
    """
    layout = scene.metadata.get("layout_input", {})
    aircraft_windows = layout.get("availability_windows_min", {}).get(aircraft_id, ())
    site_windows = (layout.get("site_availability_windows_min", {}).get(site_id, ())
                    if site_id is not None else ())
    candidate = float(release)
    # Each successful iteration advances to a declared boundary.  The bound is
    # defensive for malformed hand-built metadata; parser-produced windows are
    # non-overlapping and terminate much sooner.
    for _ in range(len(aircraft_windows) + len(site_windows) + 2):
        aircraft_start = _next_window_start(aircraft_windows, candidate, duration)
        if aircraft_start is None:
            return None
        site_start = _next_window_start(site_windows, aircraft_start, duration)
        if site_start is None:
            return None
        if site_start <= aircraft_start + 1e-9:
            return site_start
        candidate = site_start
    return None


def _service(scene, policy, sites, gate, trace, explore):
    rules = scene.task_rules
    pending = [(plane, task) for plane in scene.fleet for task in plane.tasks]
    tasks = {plane.id: {} for plane in scene.fleet}
    resources = {plane.id: {} for plane in scene.fleet}
    calendars = {}
    while pending:
        menu, features = [], []
        for plane, task in pending:
            finished = tasks[plane.id]
            predecessors = set(rules.predecessors(task, plane.tasks))
            if task=="W_UNFOLD":
                predecessors.add("W_FOLD")
            if not predecessors <= finished.keys():
                continue
            mutex = {other for other in finished if other in rules.mutex.get(task, ()) or task in rules.mutex.get(other, ())}
            release = max([gate] + [finished[other][1] for other in predecessors | mutex])
            duration = rules.duration(task, plane)
            groups = rules.resources_for(task, sites[plane.id])
            for ids in product(*groups):
                if len(set(ids))!=len(ids):
                    continue
                start = _earliest_calendar_slot(calendars, ids, release, duration)
                start = _within_availability_window(scene, plane.id, start, duration,
                                                    site_id=sites[plane.id])
                if start is None:
                    continue
                downstream = sum(task in rules.predecessors(other, plane.tasks) for other in plane.tasks)
                menu.append((plane,task,start,start+duration,ids))
                features.append([(start-gate)/30.,duration/30.,downstream/3.,len(ids),float(task=="W_FOLD")])
        if not menu:
            raise ValueError("no valid support action in the configured task graph")
        chosen = policy.ranked("service",features,explore)[0]
        transition = policy.gradient("service",features,chosen)
        if transition is not None:
            trace.append(transition)
        plane,task,start,end,ids = menu[chosen]
        tasks[plane.id][task] = (start,end)
        resources[plane.id][task] = list(ids)
        for resource_id in ids:
            calendars.setdefault(resource_id, []).append((start,end))
        pending.remove((plane,task))
    return tasks,resources


class BatchRollout:
    def __init__(self, scene, taxi, tow, physical, reference_parking, departure_sites=None,
                 reserved_parking_sites=None):
        self.scene,self.taxi,self.tow = scene,taxi,tow
        self.catalog,self.shapes,self.inbound,self.outbound,self.static = physical
        self.departure_sites = None if departure_sites is None else set(departure_sites)
        self.reserved_parking_sites = None if reserved_parking_sites is None else set(reserved_parking_sites)
        self.order = sorted(scene.fleet,key=lambda plane:(plane.recovery_order,plane.id))
        self.departure = _launch_order(scene)
        self.rank = {aid:index for index,aid in enumerate(self.departure)}
        self.free = {slot.id for slot in scene.slots if is_free_recovery_site(slot)}
        self.multi_site = bool(_settings(scene).get("multi_site_support", False))
        self.warm_sites = declared_warm_sites(scene)
        self.reference = reference_parking or {}
        self.fixed = {
            plane.id: [key for key in self.catalog if key[0]==plane.type_name and key[1] not in self.free
                       and scene.runway_allowed(plane.id,key[2])
                       and (("support_slot" in scene.slot_by_id[key[1]].roles) if self.multi_site
                            else scene.task_rules.supports(plane.tasks,key[1]))
                       and (self.departure_sites is None or key[2] in self.departure_sites)]
            for plane in self.order
        }
        self.domains = {}
        for plane in self.order:
            options = self.fixed[plane.id]+[key for key in self.catalog if key[0]==plane.type_name and key[1] in self.free
                                             and scene.runway_allowed(plane.id,key[2])
                                             and (self.departure_sites is None or key[2] in self.departure_sites)]
            prescribed = _settings(scene).get("parking_assignment") or {}
            self.domains[plane.id] = [key for key in options
                                      if recovery_parking_allowed(scene,self.pose(key),free=key[1] in self.free)
                                      and parking_allowed(scene,plane.id,self.shapes[key])
                                      and (not prescribed or key[1]==prescribed[plane.id])]
        self.compat = self._compatibility()

    def pose(self, key):
        return self.catalog[key][0].poses[-1]

    def _compatibility(self):
        _,handoff = _recovery_handoff(self.scene)
        taxi_sweeps = {kind:_sweep(self.scene,kind,recovery_forward(self.scene,kind,net,handoff).poses)
                       for kind,net in self.taxi.items() if any(plane.type_name==kind for plane in self.order)}
        compat = {}
        cache = {}
        for index,first in enumerate(self.order):
            for second in self.order[index+1:]:
                first_keys,second_keys = self.domains[first.id],self.domains[second.id]
                first_leaves = self.rank[first.id]<self.rank[second.id]
                signature = (tuple(first_keys),tuple(second_keys),first_leaves)
                if signature in cache:
                    compat[first.id,second.id] = cache[signature]
                    compat[second.id,first.id] = cache[signature].T
                    continue
                if not first_keys or not second_keys:
                    allowed = np.zeros((len(first_keys), len(second_keys)), dtype=bool)
                    cache[signature] = allowed
                    compat[first.id,second.id] = allowed
                    compat[second.id,first.id] = allowed.T
                    continue
                first_shapes = np.asarray([self.shapes[key] for key in first_keys],dtype=object)[:,None]
                second_shapes = np.asarray([self.shapes[key] for key in second_keys],dtype=object)[None,:]
                occupied_same = np.asarray([key[1] for key in first_keys])[:,None]==np.asarray([key[1] for key in second_keys])[None,:]
                allowed = (distance(first_shapes,second_shapes)>=self.scene.clearance_m+.1) & ~occupied_same
                incoming = np.asarray([self.inbound[key] for key in second_keys],dtype=object)[None,:]
                allowed &= ~intersects(first_shapes,incoming)
                allowed &= ~intersects(first_shapes,taxi_sweeps[second.type_name])
                free_parking = (np.asarray([key[1] in self.free for key in first_keys], dtype=bool)[:,None]
                                | np.asarray([key[1] in self.free for key in second_keys], dtype=bool)[None,:])
                # In a one-stop rollout the recovery site is also the final
                # departure site, so an outbound sweep conflict is terminal.
                # A multi-site visit chain may tow the aircraft elsewhere
                # before departure; keep the physical collision check for the
                # final RRT reconstruction instead of pruning that layout now.
                if not self.multi_site:
                    if first_leaves:
                        blocked = intersects(np.asarray([self.outbound[key] for key in first_keys],dtype=object)[:,None],second_shapes)
                    else:
                        blocked = intersects(first_shapes,np.asarray([self.outbound[key] for key in second_keys],dtype=object)[None,:])
                    allowed &= free_parking | ~blocked
                cache[signature] = allowed
                compat[first.id,second.id] = allowed
                compat[second.id,first.id] = allowed.T
        return compat

    def _fits_departure(self, aid, candidate, others):
        for other, key in others.items():
            if other==aid or key[1] in self.free:
                continue
            outgoing, parked = (candidate,key) if self.rank[aid]<self.rank[other] else (key,candidate)
            if self.outbound[outgoing].intersects(self.shapes[parked]):
                return False
        return True

    def choose_recovery(self, policy, *, explore, deadline, max_nodes=4000):
        """Let the masked policy choose only a collision-compatible recovery layout.

        Multi-site service cannot use the one-stop rollout's final-site rule,
        but it shares the same physical recovery candidates and pairwise
        occupancy/landing-path masks.  This separate phase keeps PPO's layout
        decision explicit instead of substituting a CP assignment.
        """
        nodes = 0
        last_trace = []

        def search(domains, recovery, trace):
            nonlocal nodes, last_trace
            if time.perf_counter() >= deadline or nodes >= max_nodes:
                return None
            nodes += 1
            if not domains:
                return recovery, trace
            if any(not len(options) for options in domains.values()):
                last_trace = trace
                return None
            aid = min(domains, key=lambda item: (len(domains[item]), self.rank[item]))
            indices = domains[aid]
            others = {other: remaining for other, remaining in domains.items() if other != aid}
            neighbors = {other: self.compat[aid, other][np.ix_(indices, remaining)]
                         for other, remaining in others.items()}
            fractions = (np.ones(len(indices)) if not others else
                         sum(mask.mean(axis=1) for mask in neighbors.values()) / len(others))
            menu = []
            for index, fraction in zip(indices, fractions):
                key = self.domains[aid][index]
                ref = self.reference.get(aid)
                hint = 0. if ref is None or key[1] != ref[0] else 1. + .65 * float(
                    abs((self.pose(key).heading_deg-ref[1]+180) % 360-180) < 1e-5)
                menu.append([float(fraction), sum(path.duration_min for path in self.catalog[key]) / 10.,
                             self.pose(key).x / 300., hint, float(key[1] in self.free)])
            for choice in policy.ranked("recovery", menu, explore):
                if nodes >= max_nodes or time.perf_counter() >= deadline:
                    break
                index = indices[choice]
                narrowed = {other: remaining[neighbors[other][choice]]
                            for other, remaining in others.items()}
                result = search(narrowed, {**recovery, aid: self.domains[aid][index]},
                                _record(trace, policy.gradient("recovery", menu, choice)))
                if result is not None:
                    return result
            last_trace = trace
            return None

        result = search({aid: np.arange(len(options)) for aid, options in self.domains.items()}, {}, [])
        if result is None:
            return None, last_trace, nodes
        recovery, trace = result
        return recovery, trace, nodes

    def rollout(self, policy, *, explore, deadline, require_free=False, max_nodes=4000):
        nodes = 0
        last_trace = []
        failed = {"assignment":0,"transfer":0,"execution":0}

        def finish(recovery, trace):
            nonlocal last_trace
            final = dict(recovery)
            transfers = []
            while any(key[1] in self.free for key in final.values()):
                if time.perf_counter()>=deadline:
                    return None
                menu,features = [],[]
                for aid,key in final.items():
                    if key[1] not in self.free:
                        continue
                    for target in self.fixed[aid]:
                        if (target[2]!=key[2] or not self._fits_departure(aid,target,final)
                                or any(other!=aid and (target[1]==parked[1] or self.shapes[target].distance(self.shapes[parked])<self.scene.clearance_m+.1)
                                       for other,parked in final.items())):
                            continue
                        length = math.hypot(self.pose(key).x-self.pose(target).x,self.pose(key).y-self.pose(target).y)
                        menu.append((aid,key,target))
                        features.append([length/100.,self.catalog[target][1].duration_min/5.,self.pose(target).x/300.,0.,0.])
                for option in policy.ranked("transfer",features,explore) if menu else ():
                    if time.perf_counter()>=deadline:
                        return None
                    aid,key,target = menu[option]
                    obstacles = tuple(shape.buffer(self.scene.clearance_m+.1) for shape in
                                      [*self.static,*(aircraft_polygon(self.scene.aircraft_type(other),self.pose(parked),form="unfolded")
                                                     for other,parked in final.items() if other!=aid)])
                    path = self.tow[key[0]].plan_between(self.pose(key),self.pose(target),obstacles=obstacles)
                    if path is None or any(_sweep(self.scene,key[0],path.poses,margin=0.).intersects(shape) for shape in obstacles):
                        continue
                    trace = _record(trace,policy.gradient("transfer",features,option))
                    final[aid] = target
                    transfers.append((aid,key[1],target[1],0.,0.,path))
                    break
                else:
                    failed["transfer"]+=1
                    last_trace=trace
                    return None
            for aid in self.departure:
                key = final[aid]
                remaining = {other:point for other,point in final.items() if self.rank[other]>self.rank[aid]}
                departures = [candidate for candidate in self.fixed[aid] if candidate[1]==key[1]
                              and self.pose(candidate)==self.pose(key) and self._fits_departure(aid,candidate,remaining)]
                available = []
                clearance = self.scene.clearance_m + .1
                for site in sorted(self.warm_sites):
                    shape = self.scene.slot_by_id[site].collision_shape.buffer(clearance) if hasattr(
                        self.scene.slot_by_id[site], 'collision_shape') else aircraft_polygon(
                        self.scene.aircraft_types[key[0]], self.scene.slot_by_id[site].pose,
                        clearance, form='unfolded')
                    if not any(self.shapes[point].intersects(shape) for point in remaining.values()):
                        available.append(site)
                departures = [candidate for candidate in departures
                              if (candidate[2] in available if candidate[2] in self.warm_sites
                                  else bool(available))]
                if not departures:
                    failed["execution"]+=1
                    last_trace=trace
                    return None
                features = [[self.catalog[candidate][1].duration_min/5.,0.,0.,0.,0.] for candidate in departures]
                chosen = policy.ranked("departure",features,explore)[0]
                trace = _record(trace,policy.gradient("departure",features,chosen))
                final[aid] = departures[chosen]
            paths = {key[:2]:self.catalog[key] for key in final.values()}
            for aid,key in recovery.items():
                if key[1]!=final[aid][1]:
                    paths[key[:2]]=self.catalog[key]
            try:
                plan = _construct(self.scene,{aid:key[1] for aid,key in recovery.items()},self.taxi,self.tow,
                                  time.perf_counter(),catalog=paths,runway_assignment={aid:key[2] for aid,key in final.items()},
                                  support_actions=transfers,solver_name=ALGORITHM,
                                  service_policy=lambda sites,gate:_service(self.scene,policy,sites,gate,trace,explore))
            except ValueError:
                failed["execution"]+=1
                last_trace=trace
                return None
            if isinstance(plan,PlanBuildFailure):
                failed["execution"]+=1
                last_trace=trace
                return None
            return plan,trace,sorted(aid for aid,key in recovery.items() if key[1] in self.free)

        def search(domains, recovery, trace):
            nonlocal nodes,last_trace
            if time.perf_counter()>=deadline or nodes>=max_nodes:
                return None
            nodes+=1
            if not domains:
                return finish(recovery,trace)
            if any(not len(options) for options in domains.values()):
                failed["assignment"]+=1
                last_trace=trace
                return None
            has_free = any(key[1] in self.free for key in recovery.values())
            if require_free and not has_free and not any(self.domains[aid][index][1] in self.free
                                                        for aid,indices in domains.items() for index in indices):
                return None
            aid = min(domains,key=lambda item:(len(domains[item]),self.rank[item]))
            indices = domains[aid]
            others = {other:remaining for other,remaining in domains.items() if other!=aid}
            neighbors = {other:self.compat[aid,other][np.ix_(indices,remaining)] for other,remaining in others.items()}
            fractions = np.ones(len(indices)) if not others else sum(mask.mean(axis=1) for mask in neighbors.values())/len(others)
            menu = []
            for index,fraction in zip(indices,fractions):
                key = self.domains[aid][index]
                ref = self.reference.get(aid)
                hint = 0. if ref is None or key[1]!=ref[0] else 1.+.65*float(abs((self.pose(key).heading_deg-ref[1]+180)%360-180)<1e-5)
                free = key[1] in self.free
                menu.append([float(fraction),sum(path.duration_min for path in self.catalog[key])/10.,
                             self.pose(key).x/300.,hint,float(free and not has_free and require_free)])
            for choice in policy.ranked("recovery",menu,explore):
                if nodes>=max_nodes or time.perf_counter()>=deadline:
                    break
                index = indices[choice]
                key = self.domains[aid][index]
                if require_free and not has_free and not others and key[1] not in self.free:
                    continue
                narrowed = {other:remaining[neighbors[other][choice]] for other,remaining in others.items()}
                result = search(narrowed,{**recovery,aid:key},_record(trace,policy.gradient("recovery",menu,choice)))
                if result is not None:
                    return result
            return None

        result = search({aid:np.arange(len(options)) for aid,options in self.domains.items()},{},[])
        return result,last_trace,nodes,failed


@algorithm_entry(ALGORITHM)
def solve_batch_rl_scenario(scene, *, scenario_path="<memory>", time_limit_seconds=180., seed=7,
                            progress=None, algorithm=ALGORITHM, reference_parking=None, require_free=False):
    emit = progress or (lambda _:None)
    started = time.perf_counter()
    taxi,tow = _networks(scene)
    physical = _route_catalog(scene,taxi,tow,progress=emit)
    env = BatchRollout(scene,taxi,tow,physical,reference_parking)
    policy = MaskedPolicy(seed)
    deadline = time.perf_counter()+time_limit_seconds
    training_end = time.perf_counter()+time_limit_seconds*.65
    history,candidates = [],[]
    changed = 0
    for episode in range(12):
        if time.perf_counter()>=training_end:
            break
        result,trace,nodes,failures = env.rollout(policy,explore=True,deadline=min(training_end,time.perf_counter()+20),require_free=require_free)
        if result:
            plan,trace,free_aircraft = result
            history.append(dict(episode=episode,nodes=nodes,candidate_makespan_min=plan.makespan_min,free_aircraft=free_aircraft))
            reward = 1.-plan.makespan_min/scene.max_time_min
        else:
            history.append(dict(episode=episode,nodes=nodes,failed=failures))
            reward = -1.
        changed += policy.update(trace,reward)
        emit(f"Batch RL training {history[-1]}")
    evaluations = []
    for evaluation in range(6):
        if time.perf_counter()>=deadline:
            break
        result,_,nodes,failures = env.rollout(policy,explore=bool(evaluation),deadline=min(deadline,time.perf_counter()+35),require_free=require_free)
        evaluations.append(dict(episode=evaluation,nodes=nodes,constructed=result is not None,failed=failures))
        emit(f"Batch RL frozen evaluation {evaluations[-1]}")
        if result:
            plan,_,free_aircraft = result
            candidates.append((plan,free_aircraft))
            break
    details = dict(status="SEARCH_INCOMPLETE",seed=seed,method="masked REINFORCE with policy-ranked bounded backtracking",
                   training=history,frozen_evaluation=evaluations,policy_updates=changed,
                   reference_parking_hint=bool(reference_parking),uses_cp_sat=False,
                   weights={stage:values.tolist() for stage,values in policy.weights.items()})
    if candidates:
        plan,free_aircraft = candidates[0]
        details["free_recovery_aircraft"]=free_aircraft
        plan.batch_context["learning"]=details
        audit = audit_plan(scene,plan)
        service_audit, site_audit = audit_support_jobs(plan), audit_site_occupancy(plan)
        audit.issues += tuple(service_audit["issues"] + site_audit["issues"])
        details["service_audit"] = service_audit["status"]
        details["site_audit"] = site_audit["status"]
        clearance = build_clearance_report(scene,plan)
        details["status"]="FEASIBLE" if audit.ok and clearance.ok else "EXECUTION_AUDIT_FAILED"
        return ScenarioReport(str(scenario_path),scene,plan.allocation,plan,None,audit,clearance,(),len(history)+len(evaluations),
                              time.perf_counter()-started,notes=("RL-guided independent finite-catalogue search.",),deadlines=plan.deadlines)
    empty = _allocation(scene,{}, {},{},started,status="search_incomplete",solver_name=ALGORITHM)
    reason="No executable frozen-policy rollout within the learning/search budget."
    first=min(scene.fleet,key=lambda plane:plane.recovery_order)
    plan=MissionPlan(scene,empty,empty,{},first.arrival_time_min,False,(reason,),0,time.perf_counter()-started,
                     batch_context={"learning":details},diagnostic_only=True)
    failure=PlanBuildFailure((),reason,"allocation",plan)
    return ScenarioReport(str(scenario_path),scene,empty,plan,failure,None,None,(),len(history)+len(evaluations),
                          time.perf_counter()-started,notes=(reason,))
