"""Independent batch-flow, wing-state, kinematic and swept-aircraft audit.

This mode deliberately ignores tractor collision volumes. A real configured
tractor identity and nonoverlapping attachment reservation are still required
for every reversible aircraft movement.
"""
from __future__ import annotations

from .landing_route import recovery_start_pose,audit_landing_route
from .recovery_parking import is_free_recovery_site, recovery_boundary_x, recovery_parking_allowed, uses_support_visits
from .parking_heading import allowed as parking_pose_allowed
from .run_timing import phase, timed

import math
import os
from copy import deepcopy
from functools import lru_cache

from shapely.geometry import Polygon

from .geometry import aircraft_polygon
from .simulator import DeckSimulatorV2

EPS = 1e-6


def _angle(a, b):
    return abs((b-a+180.) % 360.-180.) * math.pi / 180.


def _distance(a, b):
    return math.hypot(a.x-b.x, a.y-b.y)


def wing_state_at(plan, aid, time_min):
    result = _initial_wings(plan, aid)
    for task in sorted((w for w in plan.wing_tasks if w.aircraft_id == aid), key=lambda w:w.start_min):
        if time_min >= task.end_min-EPS:
            result = task.to_form
        elif time_min >= task.start_min-EPS:
            return 'transition'
        else:
            break
    return result


def _source_aircraft(plan):
    meta = plan.scenario.metadata.get('layout_input', {})
    for batch in meta.get('source_payload', {}).get('batches', ()):
        if str(batch.get('batchID')) != str(meta.get('batch_id')):
            continue
        for layout in batch.get('layouts', ()):
            if str(layout.get('layoutID')) == str(meta.get('layout_id')):
                return {str(a['sid']):a for a in layout['aircrafts']}
    return {}


def _settings(scene):
    return scene.metadata.get('batch') or scene.metadata.get('layout_input', {}).get(
        'source_payload', {}).get('baseData', {}).get('geometry', {}).get('batch', {})


def _initial_wings(plan, aid):
    """Read the physical starting state from the input, never the plan's claim."""
    value = _source_aircraft(plan).get(aid, {}).get('ewingStatus', 'unfolded')
    return {'展开': 'unfolded', '折叠': 'folded', '': 'unfolded'}.get(value, value)


def _same_pose(left, right, tolerance=1e-5):
    return _distance(left, right) <= tolerance and _angle(left.heading_deg, right.heading_deg) <= tolerance


def stationary_pose_matches(plan, aid, pose, start, end):
    """Bind a ground operation to movement endpoints, independent of replay labels."""
    moves=sorted((m for m in plan.movements.values() if m.aircraft_id==aid and m.poses),
                 key=lambda m:(m.start_min,m.end_min))
    if any(min(m.end_min,end)>max(m.start_min,start)+EPS for m in moves):
        return False
    before=[m for m in moves if m.end_min<=start+EPS]
    after=[m for m in moves if m.start_min>=end-EPS]
    aircraft = plan.scenario.aircraft_by_id[aid]
    initial = plan.scenario.initial_pose(aircraft) if not before and aircraft.initial_slot else None
    anchor = before[-1].poses[-1] if before else initial
    return bool(anchor is not None and _same_pose(anchor,pose)
                and (not after or _same_pose(after[0].poses[0],pose)))


def _nose(scene, aid, pose):
    from deck_rl.domain import Pose
    theta = math.radians(pose.heading_deg)
    offset = scene.aircraft_type(aid).outline_length_m * .5
    return Pose(pose.x + offset * math.cos(theta), pose.y + offset * math.sin(theta), pose.heading_deg)


def launch_stands(plan, *, departure_kind='launch_tow'):
    """Rebuild pre-launch stands from actual departure movement origins."""
    stands = {}
    for aid in plan.schedule.schedules:
        moves = [m for m in plan.movements.values() if m.aircraft_id == aid and m.kind == departure_kind]
        if len(moves) != 1 or not moves[0].poses:
            continue
        move = moves[0]
        sid = move.node_ids[0].removeprefix('slot:') if move.node_ids else ''
        site = plan.scenario.slot_by_id.get(sid)
        if site is not None and parking_pose_allowed(plan.scenario, move.poses[0], site.pose):
            stands[aid] = sid
    return stands


class _SweepAuditReuse:
    """One validation round's actual sweep result; never restored from disk."""

    def __init__(self, *, check_budget=None, executor=None):
        self._check_budget = check_budget
        self._executor = executor
        self.reset()

    def reset(self):
        self._plan = self._snapshot = self._required = self._result = None
        self._computations = self._reuses = 0

    def audit(self, plan, *, clearance_m=None):
        required = plan.scenario.clearance_m if clearance_m is None else float(clearance_m)
        stride = _requested_sweep_stride()
        with phase('audit.sweep_binding'):
            # Replay reads these context inputs; later audit-output dictionaries are not physical data.
            context = {key: plan.batch_context.get(key) for key in
                       ('initial_slots', 'initial_wings', 'initial_engine_on',
                        'support_task_sites', 'staged_flow', 'takeoff_dynamics_traces')}
            physical = (plan.scenario, plan.schedule, tuple(plan.movements.items()), plan.makespan_min,
                        plan.wing_tasks, plan.takeoff_tracks, plan.takeoff_roll_fraction,
                        plan.mobile_tracks, context, stride)
            matches = (plan is self._plan and required == self._required and physical == self._snapshot)
            snapshot = None if matches else deepcopy(physical)
        if matches:
            with phase('audit.continuous_sweeps_reuse'):
                result = deepcopy(self._result)
                if self._check_budget is not None:
                    self._check_budget()
                self._reuses += 1
                return result
        self._computations += 1
        result = audit_batch_aircraft_sweeps(
            plan, clearance_m=clearance_m, _check_budget=self._check_budget, _executor=self._executor)
        cached_result = deepcopy(result)
        if self._check_budget is not None:
            self._check_budget()
        self._plan, self._snapshot, self._required = plan, snapshot, required
        self._result = cached_result
        return result

    def summary(self):
        result = self._result or {}
        return dict(computations=self._computations, reuses=self._reuses, required_m=self._required,
                    sampled_min_separation_m=result.get('sampled_min_separation_m'),
                    certified_min_separation_m=result.get('certified_min_separation_m'))


@timed('audit.batch_plan')
def audit_batch_plan(plan, *, _sweep_audit=None, _executor=None):
    """Fail closed if the requested complete-batch contract is not proved."""
    from .static_contract import optional
    optional_wings = optional(plan)
    scene = plan.scenario
    issues = []
    rows = plan.schedule.schedules
    expected = {a.id for a in scene.fleet}
    departing = {a.id for a in scene.fleet if a.launch_required}
    if set(rows) != expected:
        return {'status':'FAIL','issues':['Batch schedule does not contain the exact complete fleet.']}
    if plan.diagnostic_only:
        return {'status':'NOT_RUN','issues':['Partial diagnostic replay cannot certify a complete batch.']}
    if not math.isfinite(plan.makespan_min) or plan.makespan_min<0:
        return {'status':'FAIL','issues':['Invalid complete-batch replay horizon.']}
    ordered = sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id))
    if not ordered:
        return {'status':'FAIL','issues':['A complete batch requires at least one aircraft.']}
    initial = [aircraft for aircraft in ordered if aircraft.initial_slot]
    inbound = [aircraft for aircraft in ordered if not aircraft.initial_slot]
    mixed_initial_recovery = bool(
        (scene.metadata.get('static_schedule_v1') or {}).get(
            'launch_initial_after_recovery'
        )
    )
    if initial and inbound and not mixed_initial_recovery:
        issues.append('Initial-deck and inbound-recovery aircraft cannot share one batch')
    if inbound:
        if abs(rows[inbound[0].id].recovery_start_min-inbound[0].arrival_time_min)>EPS:
            issues.append('First recovery must start at its source arrival time; objective cannot hide a delayed start')
        for previous,current in zip(inbound,inbound[1:]):
            if rows[current.id].recovery_start_min < rows[previous.id].recovery_start_min + scene.recovery_interval_min-EPS:
                issues.append(f'{current.id}: arrival order/minimum start interval violated')
    if initial:
        origins = {aircraft.arrival_time_min for aircraft in initial}
        if len(origins) != 1:
            issues.append('Initial-deck aircraft must share one scenario origin')
    gate = (max(rows[aircraft.id].recovery_end_min for aircraft in inbound)
            + (1. if optional_wings else 0.)
            if inbound else min(aircraft.arrival_time_min for aircraft in initial))
    declared_gate = plan.batch_context.get('recovery_gate_min')
    if (declared_gate is not None
            and (not isinstance(declared_gate, (int, float))
                 or abs(float(declared_gate) - gate) > EPS)):
        issues.append('Declared recovery gate differs from the independently reconstructed gate')
    initial_ids = {aircraft.id for aircraft in initial}
    invalid_initial_recovery = [
        f'{movement.aircraft_id}/{movement.kind}'
        for movement in plan.movements.values()
        if movement.aircraft_id in initial_ids
        and movement.kind in {'landing', 'recovery'}
    ]
    if invalid_initial_recovery:
        issues.append(
            'Initial-deck aircraft must not contain landing or recovery movements: '
            + ', '.join(invalid_initial_recovery)
        )
    from .batch_visits import HOP
    for movement in plan.movements.values():
        if movement.kind == HOP and (not uses_support_visits(scene)
                                     or movement.start_min < gate-EPS):
            issues.append(f'{movement.aircraft_id}: support transfer is disabled or precedes complete-batch recovery')
    task_end = []
    for aircraft in scene.fleet:
        row = rows[aircraft.id]
        is_initial = aircraft.initial_slot is not None
        if is_initial and (
            row.slot_id != aircraft.initial_slot
            or abs(row.recovery_start_min - aircraft.arrival_time_min) > EPS
            or abs(row.recovery_end_min - aircraft.arrival_time_min) > EPS
        ):
            issues.append(
                f'{aircraft.id}: initial-deck schedule must begin at its declared slot and origin'
            )
        if ((not is_initial and row.recovery_start_min < aircraft.arrival_time_min-EPS)
                or row.recovery_end_min < row.recovery_start_min-EPS):
            issues.append(f'{aircraft.id}: recovery precedes source arrival or has a negative duration')
        if row.slot_id not in scene.slot_by_id:
            issues.append(f'{aircraft.id}: recovery references an unknown physical slot')
        if set(row.task_starts) != set(aircraft.tasks) or set(row.task_ends) != set(aircraft.tasks):
            issues.append(f'{aircraft.id}: missing or fabricated original/wing tasks')
        for task in aircraft.tasks:
            if task not in row.task_starts or task not in row.task_ends:
                continue
            start,end = row.task_starts[task],row.task_ends[task]
            if not all(math.isfinite(v) for v in (start,end)) or end<start-EPS:
                issues.append(f'{aircraft.id}/{task}: invalid original operation interval')
            if start < gate-EPS:
                issues.append(f'{aircraft.id}/{task}: service starts before complete batch recovery')
            if abs(end-start-scene.task_rules.duration(task,aircraft))>EPS:
                issues.append(f'{aircraft.id}/{task}: original operation duration changed')
            for predecessor in scene.task_rules.predecessors(task,aircraft.tasks):
                if predecessor not in row.task_ends or start < row.task_ends[predecessor]-EPS:
                    issues.append(f'{aircraft.id}/{task}: predecessor {predecessor} not completed')
            task_end.append(end)
        if abs(row.support_end_min-max(row.task_ends.values(),default=gate))>EPS:
            issues.append(f'{aircraft.id}: support completion does not match the scheduled jobs')
        if not aircraft.launch_required and optional_wings:
            if (row.runway_id or row.launch_slot_id or any(t is not None for t in
                 (row.launch_move_start_min, row.launch_move_end_min, row.launch_start_min, row.launch_end_min))):
                issues.append(f'{aircraft.id}: retained aircraft has a departure assignment or time')
            retained_end = max([row.support_end_min] +
                [m.end_min for m in plan.movements.values() if m.aircraft_id == aircraft.id] +
                [task.end_min for task in plan.wing_tasks if task.aircraft_id == aircraft.id])
            if row.finish_min < retained_end-EPS:
                issues.append(f'{aircraft.id}: retained aircraft finish precedes its last operation')
    all_service_end = max(task_end+[task.end_min for task in plan.wing_tasks],default=gate)
    launch_rows = [row for row in rows.values() if row.launch_start_min is not None]
    actual_departures = {row.aircraft_id for row in launch_rows}
    if actual_departures != departing:
        issues.append('Actual departure intervals must match the requested aircraft')
    if set(plan.takeoff_tracks) - departing or set(plan.takeoff_roll_fraction) - departing:
        issues.append('Takeoff tracks or roll fractions include an aircraft designated to remain on deck')
    if any(move.kind in {'launch_tow','launch'} and move.aircraft_id not in departing
           for move in plan.movements.values()):
        issues.append('A departure movement belongs to an aircraft designated to remain on deck')
    for row in launch_rows:
        if row.launch_start_min < all_service_end-EPS:
            issues.append(f'{row.aircraft_id}: takeoff precedes complete-fleet service gate')
        runway=next((r for r in scene.runways if r.id==row.runway_id),None)
        if runway is None or not scene.runway_allowed(row.aircraft_id,row.runway_id):
            issues.append(f'{row.aircraft_id}: departure uses an unknown or forbidden runway')
        elif row.launch_end_min is None or abs(row.launch_end_min-row.launch_start_min-runway.launch_duration_min)>EPS:
            issues.append(f'{row.aircraft_id}: takeoff duration does not match the source runway task')
        aircraft=scene.aircraft_by_id[row.aircraft_id]
        if aircraft.takeoff_time_min is not None and row.launch_start_min<aircraft.takeoff_time_min-EPS:
            issues.append(f'{row.aircraft_id}: takeoff precedes the source release time')
        if row.launch_end_min is not None and abs(row.finish_min-row.launch_end_min)>EPS:
            issues.append(f'{row.aircraft_id}: aircraft finish time does not match its actual final takeoff')
    if abs(plan.makespan_min-max((r.finish_min for r in rows.values()),default=0.))>EPS:
        issues.append('Plan horizon does not contain the complete fleet finish time')
    source = _source_aircraft(plan)
    static_final = (plan.batch_context.get('static_schedule_v1') or {}).get('final_slots')
    from .static_contract import CONTRACT, RANKED_CONTRACT
    if plan.batch_context.get('execution_contract') in {RANKED_CONTRACT, CONTRACT}:
        from .layout_input import compile_layout_input
        from .static_contract import departure_issues, expected_departure_order, prepare
        selected = scene.metadata['layout_input']
        source_scene = prepare(compile_layout_input(selected['source_payload'],
            batch_id=selected.get('batch_id'), layout_id=selected.get('layout_id')),
            execution_contract=plan.batch_context['execution_contract'])
        issues.extend(departure_issues(plan, source_scene))
        self_taxi = source_scene.metadata['static_schedule_v1'].get('ground_movement_policy') == 'self_taxi_outside_support'
        stands = launch_stands(plan, departure_kind='launch' if self_taxi else 'launch_tow')
        launch_order = expected_departure_order(plan, source_scene, stands)
    elif scene.metadata.get('static_schedule_v1') is not None:
        # 静态调度口径（2026-11-23 用户确认）：放飞顺序由阵位出发等级 departureLevel
        # 决定（0 最高，同级弓侧优先），不比对输入 postOrder。
        levels = {}
        for site in (scene.metadata.get('basedata') or {}).get('cursite', ()):
            sid = site.get('ssitesID') or site.get('id')
            if sid is None:
                continue
            try:
                levels[str(sid)] = int(site.get('departureLevel') or 0)
            except (TypeError, ValueError):
                levels[str(sid)] = 0
        stands = launch_stands(plan)
        for aid in sorted(departing):
            if aid not in stands:
                issues.append(f'{aid}: cannot rebuild the actual pre-launch stand')
            elif (static_final or {}).get(aid) != stands[aid]:
                issues.append(f'{aid}: declared final slot differs from the actual launch-tow origin')
        def _static_departure_key(aid):
            sid = stands.get(aid)
            site = scene.slot_by_id.get(sid)
            return (levels.get(sid, 0), -(site.pose.x if site is not None else 0.), aid)
        launch_order = sorted(departing, key=_static_departure_key)
    else:
        priorities = {a.id:getattr(a,'launch_order',None) for a in scene.fleet if a.launch_required}
        if not all(isinstance(v,int) and v>0 for v in priorities.values()):
            priorities = {aid:source.get(aid,{}).get('postOrder') for aid in departing}
        if not all(isinstance(v,int) and v>0 for v in priorities.values()) or len(set(priorities.values()))!=len(departing):
            issues.append('Source does not define one explicit unique launch order for the requested aircraft')
            launch_order = list(plan.batch_context.get('launch_order', ()))
        else:
            launch_order = sorted(departing,key=lambda aid:priorities[aid])
    if len(launch_order) != len(departing) or set(launch_order) != departing:
        issues.append('Launch order does not contain exactly the requested aircraft')
    else:
        for previous,current in zip(launch_order,launch_order[1:]):
            if rows[current].launch_start_min is None or rows[previous].launch_end_min is None or rows[current].launch_start_min < rows[previous].launch_end_min-EPS:
                issues.append(f'{current}: preset launch sequence violated after {previous}')

    flow_issues = tuple(issues)
    wing_jobs = {}
    simulator=DeckSimulatorV2(plan)
    wing_by_aircraft = {aid:[] for aid in expected}
    for task in plan.wing_tasks:
        if task.aircraft_id not in expected:
            issues.append('Wing operation references an unknown aircraft');continue
        wing_by_aircraft[task.aircraft_id].append(task)
        if (task.operation not in {'fold','unfold'} or task.from_form not in {'folded','unfolded'}
                or task.to_form != ('folded' if task.operation=='fold' else 'unfolded')
                or task.to_form==task.from_form or task.end_min<=task.start_min
                or not all(math.isfinite(v) for v in (task.start_min,task.end_min,task.pose.x,task.pose.y,task.pose.heading_deg))):
            issues.append(f'{task.aircraft_id}: invalid physical wing operation')
        if not optional_wings and (task.resource_ids or task.predecessors):
            issues.append(f'{task.aircraft_id}: wing operation must be resource/predecessor free')
        if not optional_wings and task.start_min < gate-EPS:
            issues.append(f'{task.aircraft_id}: wing service precedes complete-batch recovery')
        item,_=simulator._batch_aircraft_frame(task.aircraft_id,task.start_min)
        from deck_rl.domain import Pose
        if item.x is None or not _same_pose(task.pose,Pose(item.x,item.y,item.heading_deg or 0.)):
            issues.append(f'{task.aircraft_id}: wing operation pose differs from the actual stationary aircraft')
        if not stationary_pose_matches(plan,task.aircraft_id,task.pose,task.start_min,task.end_min):
            issues.append(f'{task.aircraft_id}: wing operation changes the actual parked pose or overlaps movement')
        row = rows[task.aircraft_id]
        if optional_wings:
            pass  # Capabilities may execute zero or many times; static audit binds their source.
        elif task.job_id:
            if task.job_id not in row.task_starts or task.job_id not in row.task_ends or abs(row.task_starts[task.job_id]-task.start_min)>EPS or abs(row.task_ends[task.job_id]-task.end_min)>EPS:
                issues.append(f'{task.aircraft_id}/{task.job_id}: wing task and job schedule disagree')
            wing_jobs[(task.aircraft_id,task.job_id)] = task
            instances=scene.metadata.get('layout_input',{}).get('task_instances',{}).get(task.aircraft_id,())
            instance=next((item for item in instances if item.get('jobID')==task.job_id),None)
            if instance is not None and str(task.task_id)!=str(instance.get('taskID')):
                issues.append(f'{task.aircraft_id}/{task.job_id}: physical wing operation changed the source task identity')
            if scene.task_rules.required_resource_types.get(task.job_id) or scene.task_rules.precedence.get(task.job_id):
                issues.append(f'{task.aircraft_id}/{task.job_id}: source wing job is not free of resources/predecessors')
        else:
            issues.append(f'{task.aircraft_id}: physical wing operation has no source job identity')
    for aid,tasks in wing_by_aircraft.items():
        if not optional_wings and sorted(task.operation for task in tasks) != ['fold','unfold']:
            issues.append(f'{aid}: both explicit folding and unfolding operations are required')
        tasks.sort(key=lambda w:w.start_min)
        state = _initial_wings(plan,aid)
        claimed=plan.batch_context.get('initial_wings',{})
        if (claimed.get(aid,'unfolded') if isinstance(claimed,dict) else claimed)!=state:
            issues.append(f'{aid}: initial wing state differs from the source input')
        free = -math.inf
        for task in tasks:
            if task.start_min < free-EPS or task.from_form != state:
                issues.append(f'{aid}: overlapping/discontinuous wing state operations')
            state,free = task.to_form,task.end_min
        for name in scene.aircraft_by_id[aid].tasks:
            if name in {'W_FOLD','W_UNFOLD'} and (aid,name) not in wing_jobs:
                issues.append(f'{aid}/{name}: declared wing job has no physical operation')

    wing_issues = tuple(issues[len(flow_issues):])
    motion_issue_start = len(issues)
    vehicles = {str(r['id']):r for r in scene.metadata.get('basedata',{}).get('moveres',()) if r['type']=='R015'}
    attachments = plan.batch_context.get('tow_attachments', [])
    reservations = {rid:[] for rid in vehicles}
    for entry in attachments:
        rid = str(entry.get('resource_id',entry.get('resourceID','')))
        aid = entry.get('aircraft_id',entry.get('aircraftID'))
        start,end = entry.get('start_min',entry.get('startMin')),entry.get('end_min',entry.get('endMin'))
        if rid not in vehicles or aid not in expected or not isinstance(start,(int,float)) or not isinstance(end,(int,float)) or not math.isfinite(start) or not math.isfinite(end) or start<0 or end<start:
            issues.append('Invalid real-tractor attachment reservation');continue
        reservations[rid].append((start,end,aid))
    for rid,entries in reservations.items():
        entries.sort()
        for previous,current in zip(entries,entries[1:]):
            if current[0]<previous[1]-EPS:
                issues.append(f'{rid}: tractor assigned to overlapping aircraft')
    settings = _settings(scene)
    for move in plan.movements.values():
        aid = move.aircraft_id
        if aid not in expected or not move.poses:
            issues.append('Movement has no actual aircraft poses');continue
        numbers=[move.start_min,move.end_min,move.length_m,
                 *(v for p in move.poses for v in (p.x,p.y,p.heading_deg))]
        if not all(math.isfinite(v) for v in numbers) or move.end_min<move.start_min or move.start_min<0:
            issues.append(f'{aid}/{move.kind}: invalid motion times/poses');continue
        if move.wing_form not in {'folded','unfolded'}:
            issues.append(f'{aid}/{move.kind}: movement lacks an explicit wing form')
        if move.motion_model not in {'taxi_forward','tow_reversible'}:
            issues.append(f'{aid}/{move.kind}: movement lacks a supported physical motion model')
        if move.motion_model == 'taxi_forward' and move.engine_on is not True:
            issues.append(f'{aid}/{move.kind}: forward taxi must declare engine-on state')
        if move.motion_model == 'tow_reversible':
            if move.engine_on is not False or str(move.tractor_id) not in vehicles:
                issues.append(f'{aid}/{move.kind}: reversible motion needs configured attached tractor and engine off')
            if not any(start<=move.start_min+EPS and end>=move.end_min-EPS and own==aid for start,end,own in reservations.get(str(move.tractor_id),())):
                issues.append(f'{aid}/{move.kind}: movement is not covered by a tractor attachment')
        for task in wing_by_aircraft.get(aid,()):
            if min(task.end_min,move.end_min)>max(task.start_min,move.start_min)+EPS:
                issues.append(f'{aid}/{move.kind}: aircraft moves during wing folding/unfolding')
        if move.wing_form != wing_state_at(plan,aid,move.start_min+EPS):
            issues.append(f'{aid}/{move.kind}: movement wing outline disagrees with physical wing state')
        radius = settings.get('tow_radius_m',3.) if move.motion_model=='tow_reversible' else scene.aircraft_type(aid).min_turn_radius_m
        speed = settings.get('tow_speed_mps',.75) if move.motion_model=='tow_reversible' else scene.aircraft_type(aid).speed_mps
        if not isinstance(radius,(int,float)) or not math.isfinite(radius) or radius<=0 or not isinstance(speed,(int,float)) or not math.isfinite(speed) or speed<=0:
            issues.append(f'{aid}/{move.kind}: invalid source kinematic parameters');continue
        distance_sum = 0.
        for a,b in zip(move.poses,move.poses[1:]):
            distance = _distance(a,b);angle = _angle(a.heading_deg,b.heading_deg)
            distance_sum += distance
            middle = math.radians(a.heading_deg + ((b.heading_deg-a.heading_deg+180)%360-180)*.5)
            forward = (b.x-a.x)*math.cos(middle)+(b.y-a.y)*math.sin(middle)
            lateral = abs(-(b.x-a.x)*math.sin(middle)+(b.y-a.y)*math.cos(middle))
            if distance<=EPS and angle>1e-5:
                issues.append(f'{aid}/{move.kind}: aircraft rotates in place')
            if lateral > .02*distance+.01:
                issues.append(f'{aid}/{move.kind}: lateral displacement violates nonholonomic motion')
            if forward < -1e-5 and move.motion_model!='tow_reversible':
                issues.append(f'{aid}/{move.kind}: engine-on taxi reverses without a tractor')
            if angle>1e-7 and distance/(2*math.sin(angle/2)) < float(radius)-.02:
                issues.append(f'{aid}/{move.kind}: minimum turning radius violated')
        if distance_sum>float(speed)*move.duration_min*60+EPS:
            issues.append(f'{aid}/{move.kind}: movement exceeds declared model speed')
        if abs(distance_sum-move.length_m)>.01+distance_sum*.005:
            issues.append(f'{aid}/{move.kind}: reported path length differs from the actual polyline')
    entry=recovery_start_pose(scene)
    for aircraft in scene.fleet:
        aid=aircraft.id;row=rows[aid]
        chain=sorted((m for m in plan.movements.values() if m.aircraft_id==aid and m.poses),key=lambda m:(m.start_min,m.end_min))
        if not chain:
            if aircraft.launch_required:
                issues.append(f'{aid}: no executable aircraft movement chain')
            continue
        is_initial = aircraft.initial_slot is not None
        if is_initial:
            if (aircraft.initial_slot not in scene.slot_by_id
                    or not _same_pose(chain[0].poses[0], scene.initial_pose(aircraft))):
                issues.append(f'{aid}: movement chain does not begin at its initial deck slot')
        elif entry is None or not _same_pose(chain[0].poses[0],entry) or abs(chain[0].start_min-row.recovery_start_min)>EPS:
            issues.append(f'{aid}: movement chain does not begin at the real recovery entry/time')
        for before,after in zip(chain,chain[1:]):
            if after.start_min<before.end_min-EPS or not _same_pose(before.poses[-1],after.poses[0]):
                issues.append(f'{aid}: aircraft movements overlap or teleport between endpoints')
        recovery=[] if is_initial else [m for m in chain if m.start_min<row.recovery_end_min-EPS]
        slot = scene.slot_by_id.get(row.slot_id)
        if recovery and slot and not recovery_parking_allowed(scene,recovery[-1].poses[-1],free=is_free_recovery_site(slot)):
            issues.append(f'{aid}: actual recovery parking violates the boundary or free-parking threshold')
        if recovery and slot and is_free_recovery_site(slot) and not parking_pose_allowed(scene,recovery[-1].poses[-1],slot.pose):
            issues.append(f'{aid}: recovery endpoint differs from its sampled free pose')
        if (not is_initial and (not recovery or abs(recovery[-1].end_min-row.recovery_end_min)>EPS
                or row.slot_id not in scene.slot_by_id
                or not parking_pose_allowed(scene,recovery[-1].poses[-1],scene.slot_by_id[row.slot_id].pose))):
            issues.append(f'{aid}: recovery does not end at its assigned original physical slot/time')
        for move in chain:
            for job,start in row.task_starts.items():
                if job not in row.task_ends:continue
                if min(move.end_min,row.task_ends[job])>max(move.start_min,start)+EPS:
                    issues.append(f'{aid}/{job}: original support operation overlaps aircraft motion')
        if aircraft.launch_required:
            runway=next((r for r in scene.runways if r.id==row.runway_id),None)
            if runway is not None and (not _same_pose(chain[-1].poses[-1],runway.entry_pose)
                    or row.launch_move_end_min is None or abs(chain[-1].end_min-row.launch_move_end_min)>EPS
                    or row.launch_start_min is None or abs(row.launch_move_end_min-row.launch_start_min)>EPS):
                issues.append(f'{aid}: departure movement does not connect to the real runway/time')
            track=plan.takeoff_tracks.get(aid,())
            if not track or not _same_pose(chain[-1].poses[-1],track[0]):
                issues.append(f'{aid}: takeoff has no continuous physical track from the aircraft')
            if runway is not None and track:
                total=max(0.,runway.takeoff_roll_m)+max(0.,runway.climb_out_m)
                fraction=0. if total<=EPS else max(0.,runway.takeoff_roll_m)/total
                if abs(plan.takeoff_roll_fraction.get(aid,-1.)-fraction)>EPS:
                    issues.append(f'{aid}: takeoff roll/airborne boundary differs from the source runway distances')
                theta=math.radians(runway.heading_deg)
                from deck_rl.domain import Pose
                endpoint=Pose(runway.entry_pose.x+total*math.cos(theta),runway.entry_pose.y+total*math.sin(theta),runway.heading_deg)
                if not _same_pose(track[-1],endpoint):
                    issues.append(f'{aid}: takeoff track does not span the source roll and climb distances')
            for a,b in zip(track,track[1:]):
                theta=math.radians(a.heading_deg+((b.heading_deg-a.heading_deg+180)%360-180)*.5)
                forward=(b.x-a.x)*math.cos(theta)+(b.y-a.y)*math.sin(theta)
                lateral=abs(-(b.x-a.x)*math.sin(theta)+(b.y-a.y)*math.cos(theta))
                if forward<-EPS or lateral>.02*_distance(a,b)+.01:
                    issues.append(f'{aid}: engine-on takeoff track reverses or moves laterally')
                    break
    mobile_execution=audit_batch_mobile_execution(plan)
    issues.extend(mobile_execution['issues'])
    motion_issues = tuple(issues[motion_issue_start:])
    landing=audit_landing_route(plan)
    issues.extend(landing['issues'])
    continuous = (audit_batch_aircraft_sweeps(plan, _executor=_executor) if _sweep_audit is None
                  else _sweep_audit.audit(plan))
    issues.extend(continuous['issues'])
    return {'status':'FAIL' if issues else 'PASS','issues':list(dict.fromkeys(issues)),
            'audit_contract_version':'batch-ground-roll-v2','landing_route':landing,
            'recovery_gate_min':gate,'all_service_gate_min':all_service_end,
            'recovery_parking_min_x_m':recovery_boundary_x(scene),
            'arrival_order':[a.id for a in ordered],'launch_order':launch_order,
            'objective_elapsed_min':plan.makespan_min-ordered[0].arrival_time_min,
            'objective_anchor_min':ordered[0].arrival_time_min,
            'requirements':{'batch_recovery_before_service':all(start>=gate-EPS for row in rows.values() for start in row.task_starts.values()) and (optional_wings or all(w.start_min>=gate-EPS for w in plan.wing_tasks)),
                'all_service_before_takeoff':actual_departures==departing and all(row.launch_start_min>=all_service_end-EPS for row in launch_rows),
                'preset_orders_and_original_task_timing':not flow_issues,
                'explicit_resource_free_wing_operations':not wing_issues,
                'forward_engine_taxi_and_attached_reverse_tow':not motion_issues,
                'continuous_aircraft_clearance':continuous['status']=='PASS'},
            'wing_operations':len(plan.wing_tasks),'tractor_attachments':len(attachments),
            'tractor_collision_volume':'ignored by explicit user requirement','continuous_aircraft':continuous,
            'mobile_execution':mobile_execution}


def audit_batch_mobile_execution(plan):
    """Audit configured tractor travel and physical hitch continuity, without a body volume."""
    from deck_rl.domain import Pose
    scene=plan.scenario;issues=[];checked=0
    base=scene.metadata.get('basedata',{})
    vehicles={str(r['id']):r for r in base.get('moveres',()) if r['type']=='R015'}
    sites={s['ssitesID']:s for s in base.get('cursite',())}
    tracks={rid:[] for rid in vehicles};tow_matches={}
    for item in plan.mobile_tracks:
        rid=str(item.get('resourceID',''))
        if rid not in vehicles:
            issues.append(f'{rid}: mobile trajectory has no configured tractor');continue
        raw=item.get('poses',())
        start,end=item.get('startMin'),item.get('endMin')
        if (not isinstance(start,(int,float)) or not isinstance(end,(int,float)) or not math.isfinite(start)
                or not math.isfinite(end) or start<0 or end<start or not raw
                or any(len(p)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in raw)):
            issues.append(f'{rid}: invalid mobile trajectory times/poses');continue
        poses=tuple(Pose(*p) for p in raw)
        tracks[rid].append((start,end,poses,item));checked+=len(poses)
        kind=item.get('kind')
        if kind not in {'empty','tow'}:
            issues.append(f'{rid}: unsupported mobile trajectory kind {kind!r}');continue
        if kind=='empty':
            distance=sum(_distance(a,b) for a,b in zip(poses,poses[1:]))
            speed=vehicles[rid].get('speed')
            if not isinstance(speed,(int,float)) or not math.isfinite(speed) or speed<=0 or distance>speed*(end-start)*60+EPS:
                issues.append(f'{rid}: empty tractor travel exceeds its configured speed')
            if item.get('aircraftID') not in (None,''):
                issues.append(f'{rid}: empty tractor trajectory incorrectly carries an aircraft')
        else:
            aid=item.get('aircraftID')
            matching=[m for m in plan.movements.values() if m.motion_model=='tow_reversible'
                      and m.aircraft_id==aid and str(m.tractor_id)==rid
                      and abs(m.start_min-start)<=EPS and abs(m.end_min-end)<=EPS]
            if len(matching)!=1:
                issues.append(f'{rid}/{aid}: mobile tow track has no unique actual aircraft movement');continue
            move=matching[0];tow_matches[id(move)]=tow_matches.get(id(move),0)+1
            if len(poses)!=len(move.poses) or any(not _same_pose(p,_nose(scene,aid,a)) for p,a in zip(poses,move.poses)):
                issues.append(f'{rid}/{aid}: tractor is not physically attached along the actual aircraft tow path')
    for rid,items in tracks.items():
        vehicle=vehicles[rid];site=sites.get(vehicle.get('cspos'))
        if site is None:
            issues.append(f'{rid}: tractor initial position is not a configured BaseData site');continue
        location=site['location'];previous_pose=Pose(location['x'],location['y'],location['angle']);free=0.
        for start,end,poses,item in sorted(items,key=lambda v:(v[0],v[1])):
            if start<free-EPS:
                issues.append(f'{rid}: actual tractor trajectories overlap')
            # Empty vehicles may steer while stationary. Position continuity is
            # still mandatory; the tow track heading and hitch are exact.
            if _distance(previous_pose,poses[0])>1e-5:
                issues.append(f'{rid}: tractor teleports from its initial/previous position')
            previous_pose,free=poses[-1],max(free,end)
    for move in plan.movements.values():
        if move.motion_model=='tow_reversible' and tow_matches.get(id(move),0)!=1:
            issues.append(f'{move.aircraft_id}/{move.kind}: attached aircraft has no unique executed tractor tow trajectory')
    return {'status':'FAIL' if issues else 'PASS','issues':list(dict.fromkeys(issues)),
            'configured_tractors':len(vehicles),'executed_tracks':sum(map(len,tracks.values())),
            'checked_path_poses':checked,'collision_volume':'ignored by explicit user requirement',
            'hitch_model':'front centre of declared folded silhouette bounding length; fixed offset while attached'}


def _sweep_sample_stride(required_m, max_speed_mps, frame_interval_min, requested=5):
    """Bound temporal sampling by maximum relative speed and required clearance.

    A sampled gap is admissible only while the worst-case relative displacement
    ``2 * max_speed * interval`` stays within the minimum allowed clearance.
    Otherwise the caller must fall back to per-frame knots.
    """
    if requested not in (1, 5, 10):
        raise ValueError('sweep sample stride must be 1, 5 or 10')
    if required_m <= 0 or max_speed_mps <= 0 or frame_interval_min <= 0:
        return 1
    max_interval = required_m / (2. * max_speed_mps)
    return max(1, min(requested, int(max_interval / frame_interval_min)))


def _requested_sweep_stride():
    stride = int(os.environ.get('STATIC_SWEEP_SAMPLE_STRIDE', '10') or 10)
    if stride not in (1, 5, 10):
        raise ValueError('STATIC_SWEEP_SAMPLE_STRIDE 只能是 1、5 或 10')
    return stride


class _ContinuousSweep:
    """Exact-event and continuous-interval clearance checks for one replayed plan.

    Each time point or interval returns plain records, so one implementation
    serves the serial pass and the time-interleaved shards of a worker pool.
    """

    # A bounding-box bound this close to a threshold is still measured exactly.
    BOX_MARGIN = 1e-9

    def __init__(self, plan, required):
        from deck_rl.domain import Pose
        self.plan, self.scene, self.required = plan, plan.scenario, required
        self.simulator = DeckSimulatorV2(plan)
        self.deck, self.island, self.pose_type = Polygon(plan.scenario.deck_polygon), Polygon(plan.scenario.island_polygon), Pose
        self.bodies = lru_cache(maxsize=16384)(self._bodies)
        self.radius = lru_cache(maxsize=16384)(self._radius)
        self.island_distance = lru_cache(maxsize=8192)(self._island_distance)
        self.pair_distance = lru_cache(maxsize=8192)(self._pair_distance)
        self.cover_limits = lru_cache(maxsize=8192)(lambda shape: [None, None])
        # Smallest exact gap measured so far per aircraft pair. Only a strictly
        # smaller gap can change a reported pair minimum, so a footprint pair
        # whose bounding boxes are already that far apart is not measured.
        self.pair_min = {}

    def _bodies(self, time_min):
        # The pairwise sampler is not used as certification; omit its expensive
        # min-gap calculation while taking the exact same state/pose replay.
        output = {}
        for aircraft in self.scene.fleet:
            item, _ = self.simulator._batch_aircraft_frame(aircraft.id, time_min)
            if item.x is None:
                continue
            pose = self.pose_type(item.x, item.y, item.heading_deg or 0.)
            shape = aircraft_polygon(self.scene.aircraft_type(aircraft.id), pose, form=item.wings)
            output[aircraft.id] = (shape, pose, item, self.radius(shape, pose), shape.bounds)
        for occupant in self.scene.deck_aircraft:
            pose = self.scene.slot_by_id[occupant.slot_id].pose
            shape = aircraft_polygon(self.scene.aircraft_types[occupant.type_name], pose, form=occupant.wings)
            output[occupant.id] = (shape, pose, None, self.radius(shape, pose), shape.bounds)
        return output

    @staticmethod
    def _radius(shape, pose):
        return max(math.hypot(x-pose.x, y-pose.y) for x, y in shape.exterior.coords)

    @staticmethod
    def _box_gap(left, right):
        """Distance between two footprints' bounding boxes, a lower bound of their distance."""
        return math.hypot(max(0., left[0]-right[2], right[0]-left[2]), max(0., left[1]-right[3], right[1]-left[3]))

    def _island_distance(self, shape):
        return shape.distance(self.island)

    @staticmethod
    def _pair_distance(left, right):
        return left.distance(right)

    def deck_covers(self, shape, margin):
        covered, exposed = self.cover_limits(shape)
        # The buffered footprint grows with its margin, so one answer settles the
        # whole range on its side of the threshold.
        if covered is not None and margin <= covered:
            return True
        if exposed is not None and margin >= exposed:
            return False
        result = self.deck.covers(shape.buffer(margin))
        limits = self.cover_limits(shape)
        if result:
            limits[0] = margin if covered is None else max(covered, margin)
        else:
            limits[1] = margin if exposed is None else min(exposed, margin)
        return result

    def airborne(self, aid, item, time_min):
        # A ground roll is still an aircraft on the physical deck. Only the
        # source-defined climb interval may leave it; a replay label alone
        # cannot move the takeoff boundary earlier.
        if (item is not None and item.state=='landing_approach' and aid in self.simulator._landing_times
                and time_min<self.simulator._landing_times[aid][0]):
            return True
        row = self.plan.schedule.schedules.get(aid)
        if item is None or item.state!='climb_out' or row is None or row.launch_start_min is None or row.launch_end_min is None:
            return False
        runway = next((r for r in self.scene.runways if r.id==row.runway_id), None)
        if runway is None:
            return False
        total = max(0., runway.takeoff_roll_m)+max(0., runway.climb_out_m)
        fraction = 0. if total<=EPS else max(0., runway.takeoff_roll_m)/total
        return time_min >= row.launch_start_min+(row.launch_end_min-row.launch_start_min)*fraction

    @staticmethod
    def _observe(seen, key, gap, context):
        # The first occurrence of a pair's smallest gap keeps its context.
        previous = seen.get(key)
        if previous is None or gap < previous[0]:
            seen[key] = (gap, context)

    def point(self, time_min):
        """``(issues, {pair: (smallest gap, its first context)})`` for one exact event time."""
        issues, seen = [], {}
        items = self.bodies(time_min)
        names = sorted(items)
        for aid, (shape, pose, item, radius, box) in items.items():
            flying = self.airborne(aid, item, time_min)
            if not flying and not self.deck_covers(shape, self.required*.5):
                issues.append(f'{aid}: exact event footprint leaves deck at {time_min:.8f} min')
            if self.island_distance(shape) < self.required-EPS:
                issues.append(f'{aid}: exact event island clearance at {time_min:.8f} min')
        required, margin, best, context = self.required, self.BOX_MARGIN, self.pair_min, None
        for i, left_id in enumerate(names):
            left_body = items[left_id]
            for right_id in names[i+1:]:
                key = left_id, right_id
                box = self._box_gap(left_body[4], items[right_id][4])
                if box >= required-EPS+margin and box >= best.get(key, math.inf)+margin:
                    # Neither a violation nor a new minimum of this pair.
                    continue
                gap = self.pair_distance(left_body[0], items[right_id][0])
                if gap < best.get(key, math.inf):
                    best[key] = gap
                    if context is None:
                        context = f'batch replay at {time_min:.8f} min'
                    seen[key] = (gap, context)
                if gap < required-EPS:
                    issues.append(f'{left_id}/{right_id}: exact event aircraft clearance at {time_min:.8f} min')
        return issues, seen

    def interval(self, left, right, depth=0):
        """``(ok, issues, checks, certified lower bound, seen pair minima)`` for one interval."""
        checks = 1
        end = math.nextafter(right, left) if right > left else right
        start_bodies, end_bodies = self.bodies(left), self.bodies(end)
        bounds = {}
        for aid, (shape, pose, item, radius, box) in start_bodies.items():
            if aid not in end_bodies:
                continue
            other = end_bodies[aid][1]
            if pose == other:
                bounds[aid] = 0.
                continue
            bounds[aid] = _distance(pose, other) + radius*_angle(pose.heading_deg, other.heading_deg)
        unresolved = []
        for aid, (shape, pose, item, radius, box) in start_bodies.items():
            bound = bounds.get(aid, 0.)
            flying = self.airborne(aid, item, left)
            if not flying and not self.deck_covers(shape, bound+self.required*.5):
                unresolved.append(f'{aid}: aircraft swept footprint leaves deck near {left:.6f} min')
            if self.island_distance(shape) < bound+self.required-EPS:
                unresolved.append(f'{aid}: aircraft swept island clearance near {left:.6f} min')
        names = sorted(start_bodies)
        required, margin, best = self.required, self.BOX_MARGIN, self.pair_min
        seen, lower_bounds, skipped, context = {}, [], [], None

        def measure(key):
            nonlocal context
            gap = self.pair_distance(start_bodies[key[0]][0], start_bodies[key[1]][0])
            lower_bounds.append(gap-bounds.get(key[0], 0.)-bounds.get(key[1], 0.))
            if gap < best.get(key, math.inf):
                best[key] = gap
                if context is None:
                    context = f'batch replay at {left:.8f} min'
                seen[key] = (gap, context)
            return lower_bounds[-1]

        for i, left_id in enumerate(names):
            left_body = start_bodies[left_id]
            left_bound = bounds.get(left_id, 0.)
            for right_id in names[i+1:]:
                key = left_id, right_id
                box = self._box_gap(left_body[4], start_bodies[right_id][4])-left_bound-bounds.get(right_id, 0.)
                if box >= required-EPS+margin and box >= best.get(key, math.inf)+margin:
                    skipped.append((box, key))
                    continue
                if measure(key) < required-EPS:
                    unresolved.append(f'{left_id}/{right_id}: continuous aircraft clearance near {left:.6f} min')
        if not unresolved:
            # The interval's certified bound is the smallest exact bound over
            # every pair; a skipped pair is farther than that once its boxes are.
            running = min(lower_bounds) if lower_bounds else math.inf
            for box, key in sorted(skipped):
                if box >= running+margin:
                    break
                lower = measure(key)
                if lower < running:
                    running = lower
            return True, [], checks, None if running is math.inf else running, seen
        if depth >= 20 or right-left <= 1e-8:
            return False, unresolved[:6], checks, None, seen
        middle = (left+right)*.5
        ok, issues, deeper, certified, below = self.interval(left, middle, depth+1)
        checks += deeper
        for key, (gap, where) in below.items():
            self._observe(seen, key, gap, where)
        if not ok:
            return False, issues, checks, None, seen
        ok, issues, deeper, certified_right, below = self.interval(middle, right, depth+1)
        checks += deeper
        for key, (gap, where) in below.items():
            self._observe(seen, key, gap, where)
        if not ok:
            return False, issues, checks, None, seen
        lower = [value for value in (certified, certified_right) if value is not None]
        return True, [], checks, min(lower) if lower else None, seen

    def _accept(self, pair_minima, seen):
        for key, (gap, context) in seen.items():
            if key not in pair_minima or gap < pair_minima[key]['distance_m']:
                pair_minima[key] = {'aircraft_a': key[0], 'aircraft_b': key[1], 'distance_m': gap, 'context': context}


def _sweep_shard(plan, required, ordered, shard, shards):
    """Evaluate the interleaved time slice ``index % shards == shard`` of one plan.

    Points precede intervals exactly as in the serial pass: a pair minimum a
    unit skips here was recorded by an earlier unit of this shard, which the
    main process accepts first.
    """
    check = _ContinuousSweep(plan, required)
    indices = range(shard, len(ordered), shards)
    points = {index: check.point(ordered[index]) for index in indices}
    intervals = {index: check.interval(ordered[index], ordered[index+1])
                 for index in indices if index+1 < len(ordered)}
    return dict(points=points, intervals=intervals)


@timed('audit.continuous_sweeps')
def audit_batch_aircraft_sweeps(plan, *, clearance_m=None, _check_budget=None, _executor=None):
    """Prove each continuous interpolated interval, not just sampled poses.

    ``_executor(_sweep_shard, (plan, required, ordered))`` has worker
    processes evaluate the exact event points and the top-level intervals as
    time-interleaved shards.  Merging them in timeline order reproduces the
    serial pass including its first-failure stop; ``None`` keeps it serial.
    """
    scene = plan.scenario
    required = scene.clearance_m if clearance_m is None else float(clearance_m)
    simulator = DeckSimulatorV2(plan)
    knots = {0.,plan.makespan_min}
    sampled_paths=[]
    for move in plan.movements.values():
        distances=[0.]
        for a,b in zip(move.poses,move.poses[1:]):distances.append(distances[-1]+_distance(a,b))
        if distances[-1] > EPS:
            times=[move.start_min+move.duration_min*d/distances[-1] for d in distances]
            sampled_paths.append((move,times))
        else:knots.update((move.start_min,move.end_min))
    for task in plan.wing_tasks:knots.update((task.start_min,task.end_min))
    for row in plan.schedule.schedules.values():
        knots.update(v for v in (row.recovery_start_min,row.recovery_end_min,row.launch_move_start_min,row.launch_move_end_min,row.launch_start_min,row.launch_end_min) if v is not None)
        track=plan.takeoff_tracks.get(row.aircraft_id,())
        if track and row.launch_start_min is not None:
            fraction=plan.takeoff_roll_fraction.get(row.aircraft_id,.5)
            runway=next((r for r in scene.runways if r.id==row.runway_id),None)
            if runway is not None:
                total=max(0.,runway.takeoff_roll_m)+max(0.,runway.climb_out_m)
                fraction=0. if total<=EPS else max(0.,runway.takeoff_roll_m)/total
            duration=row.launch_end_min-row.launch_start_min
            for i in range(len(track)):
                portion=i/max(1,len(track)-1)
                t=row.launch_start_min+duration*portion
                knots.add(t)
            knots.add(row.launch_start_min+duration*fraction)
    for times in simulator._landing_times.values():knots.update(times)
    # Temporal sampling on top of the existing per-pair distance coarse pass.
    # Movement path frames are sampled every `stride` poses (10 by default); the
    # interval sweep still certifies the full continuous span between samples.
    # The stride is bounded by maximum relative speed and the minimum allowed
    # clearance: max_relative_speed * sample_interval <= required.  Whenever
    # that bound would be exceeded the path falls back to per-frame knots, so a
    # skipped frame can never be reported as collision-free.
    stride = _requested_sweep_stride()
    settings = _settings(scene)
    max_speed = max(
        [float(scene.aircraft_type(aircraft.id).speed_mps) for aircraft in scene.fleet]
        + [float(settings.get('tow_speed_mps', .75)), 0.])
    max_relative_speed = 2. * max_speed
    max_sample_interval = required / max_relative_speed if max_relative_speed > 0 else math.inf
    sampling = dict(stride=stride, effective_strides=[], fallbacks=0,
                    max_relative_speed_mps=max_relative_speed,
                    min_allowed_clearance_m=required,
                    max_sample_interval_min=max_sample_interval)
    for move, times in sampled_paths:
        span = times[-1] - times[0]
        frame_interval = span / max(1, len(times) - 1)
        effective = _sweep_sample_stride(
            required, max_relative_speed / 2., frame_interval, requested=stride)
        sampling['effective_strides'].append(effective)
        if effective < stride:
            sampling['fallbacks'] += 1
        for index, time_min in enumerate(times):
            if index % effective == 0 or index == len(times) - 1:
                knots.add(time_min)
    ordered=sorted(t for t in knots if 0<=t<=plan.makespan_min)
    check = _ContinuousSweep(plan, required)

    def budget():
        if _check_budget is not None:
            _check_budget()

    issues=[];checks=0;point_checks=0;pair_minima={};certified_min=math.inf
    shards = None
    if _executor is not None and len(ordered) >= 128:
        budget()
        parts = _executor(_sweep_shard, (plan, required, ordered))
        if parts is not None:
            shards = {'points': {}, 'intervals': {}}
            for part in parts:
                shards['points'].update(part['points'])
                shards['intervals'].update(part['intervals'])

    def point_at(index):
        if shards is None:
            budget()
            return check.point(ordered[index])
        return shards['points'][index]

    def interval_at(index):
        if shards is None:
            budget()
            return check.interval(ordered[index], ordered[index+1])
        return shards['intervals'][index]

    def certify(certified):
        nonlocal certified_min
        if certified is not None:
            certified_min = min(certified_min, certified)

    # New arrivals and wing-state changes occur exactly at an event. Testing
    # only open intervals would miss a footprint introduced at the last knot.
    for index in range(len(ordered)):
        new, pairs = point_at(index)
        check._accept(pair_minima, pairs)
        point_checks += 1
        if new:
            issues.extend(new)
            break
    for index in range(len(ordered)-1):
        if issues:break
        ok, new, deeper, certified, pairs = interval_at(index)
        check._accept(pair_minima, pairs)
        checks += deeper
        if not ok:
            issues.extend(new)
            break
        certify(certified)
    if len(ordered)<2:
        ok, new, deeper, certified, pairs = check.interval(0.,0.)
        check._accept(pair_minima, pairs)
        checks += deeper
        if not ok:
            issues.extend(new)
        else:
            certify(certified)
    budget()
    return {'status':'FAIL' if issues else 'PASS','issues':issues,'continuous_intervals_checked':checks,
            'exact_event_states_checked':point_checks,'required_m':required,
            'sampled_min_separation_m':min((p['distance_m'] for p in pair_minima.values()),default=None),
            'certified_min_separation_m':None if issues or not math.isfinite(certified_min) else certified_min,
            'pair_minima':sorted(pair_minima.values(),key=lambda p:p['distance_m']),
            'sampling':sampling,
            'ground_roll_policy':'Source-defined ground takeoff roll must keep its full silhouette and half-clearance inside the deck; only climb_out may leave.',
            'method':'Conservative translation/rotation displacement envelopes with adaptive interval subdivision; full wing-transition envelope; movement frames sampled with a max-relative-speed/min-clearance bound and per-frame fallback.'}
