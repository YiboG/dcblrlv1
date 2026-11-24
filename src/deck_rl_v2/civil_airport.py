"""Engine-aware PPO and curve-RRT execution for synthetic civil airport cases."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import partial
import math
import time

from shapely.geometry import Polygon

from .allocator import AircraftSchedule
from .batch_rl import _earliest_calendar_slot, _service
from .batch_audit import _same_pose
from .batch_solver import GAP, _allocation, _launch_order, _sweep
from .clearance import build_clearance_report
from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .ground_actions import EngineAction, audit_ground_engine_states, audit_rear_sweeps, rear_clearance, swept_outline
from .landing_route import poses_before
from .mission import MissionPlan, PlanBuildFailure, PlannedMovement, WingTask, diagnostic_plan
from .path_network import PathNetwork, build_takeoff_track, runway_node, slot_node
from .pipeline import ScenarioReport, audit_plan

METHOD = 'masked_ppo_curve_rrt'


def _inputs(scene):
    spec = scene.metadata['civil_airport']
    entries = {point.id: point for point in scene.keypoints}
    gates = {aid: entries[point] for aid, point in spec['arrivals'].items()}
    if (gates.keys() != scene.aircraft_by_id.keys() or scene.collision_wings != 'stateful'
            or any(not a.launch_required or a.initial_slot for a in scene.fleet)):
        raise ValueError('civil airport profile requires ground arrivals, departures and stateful wing geometry')
    if any(not point.corridor for point in gates.values()):
        raise ValueError('civil airport arrivals require a ground access corridor')
    widths = spec.get('tow_lane_width_m', {})
    if any(site not in scene.slot_by_id or not math.isfinite(width) or width <= 0
           for site, width in widths.items()):
        raise ValueError('invalid civil airport tow lane width')
    return gates, widths


def _static_rules(scene):
    profile = scene.metadata['civil_airport'].get('static_schedule_v1')
    if profile is None:
        return None
    restricted = tuple(Polygon(points) for points in profile['restricted_areas_m'])
    if not restricted or any(not area.is_valid or area.is_empty or area.area <= 0 for area in restricted):
        raise ValueError('民用机场进场禁区必须是有效多边形')
    mutex = tuple(sorted({tuple(sorted(pair)) for pair in profile.get('global_mutex', ())}))
    known_jobs = scene.task_rules.durations_min.keys()
    if any(len(pair) != 2 or not set(pair) <= known_jobs for pair in mutex):
        raise ValueError('民用机场全局互斥必须引用已声明的两个工序')
    arrivals = sorted(scene.fleet, key=lambda plane: plane.recovery_order)
    if any(plane.recovery_order != index + 1 or not math.isclose(
            plane.arrival_time_min, arrivals[0].arrival_time_min + index * scene.recovery_interval_min,
            rel_tol=0., abs_tol=1e-7) for index, plane in enumerate(arrivals)):
        raise ValueError('民用机场到达输入须按给定间隔等距排列')
    return restricted, mutex


def _civil_service(scene, policy, sites, gate, mutex):
    if not mutex:
        return _service(scene, policy, sites, gate, [], False)
    rules = scene.task_rules
    requirements = dict(rules.required_resource_types)
    fixed = list(rules.fixed_resources)
    markers = set()
    existing = {str(resource['id']) for resource in fixed} | {str(resource['type']) for resource in fixed}
    for index, pair in enumerate(mutex):
        marker = f'civil-static-mutex-{index}'
        if marker in existing:
            raise ValueError(f'民用机场互斥资源标识冲突：{marker}')
        markers.add(marker)
        fixed.append({'id': marker, 'type': marker, 'slot_ids': tuple(set(sites.values()))})
        for job in set(pair):
            requirements[job] = (*requirements.get(job, ()), marker)
    augmented = replace(scene, task_rules=replace(rules, required_resource_types=requirements,
                                                  fixed_resources=tuple(fixed)))
    jobs, resources = _service(augmented, policy, sites, gate, [], False)
    selected = {aid: {job: [resource for resource in values if resource not in markers]
                      for job, values in bookings.items()} for aid, bookings in resources.items()}
    return jobs, selected


def _rear_path_clear(definition, poses, obstacles, rear_zone):
    def zone(pose, form):
        return rear_zone(definition, pose, wing_form=form)

    for a, b in zip(poses, poses[1:]):
        hull = swept_outline((a, 'unfolded'), (b, 'unfolded'), zone)
        if any(hull.intersects(obstacle) for obstacle in obstacles):
            return False
    return not any(zone(poses[0], 'unfolded').intersects(obstacle) for obstacle in obstacles)


def solve_civil_airport(scene, policy, source, started, budget, seed, emit):
    from .paper_ppo_rrt import CurveRRT

    gates, widths = _inputs(scene)
    static = _static_rules(scene)
    restricted, mutex = static or ((), ())
    rear_zone = partial(rear_clearance, from_center=True) if static else rear_clearance
    deadline = time.perf_counter() + budget
    stats = Counter()
    fixed = {a.id: (scene.slot_by_id[a.slot_id].pose, a.wings) for a in scene.deck_aircraft}
    stationary = dict(fixed)
    occupied = set(scene.deck_slot_ids)
    moves, rows, sites, wing, events, tracks, fractions = {}, {}, {}, [], {}, {}, {}
    tow_bookings = {}
    tugs = tuple(r for r in scene.task_rules.fixed_resources if r['type'] == 'airport_tug')
    planner = {}

    def path(aid, start, end, *, taxi, form='unfolded', forbidden=()):
        if time.perf_counter() >= deadline:
            raise ValueError('民用机场搜索预算已用完')
        definition = scene.aircraft_type(aid)
        key = (definition.name, taxi, form)
        if key not in planner:
            physical = scene if taxi else replace(scene, aircraft_types={
                **scene.aircraft_types, definition.name: replace(definition, speed_mps=2.0)})
            network = PathNetwork(physical, physical.aircraft_types[definition.name], sample_step_m=4.,
                                  curve_model='dubins' if taxi else 'reeds_shepp', wings=form)
            planner[key] = CurveRRT(network, seed, stats, iterations=48)
        aircraft = [aircraft_polygon(scene.aircraft_type(other), pose, form=other_form)
                    for other, (pose, other_form) in stationary.items() if other != aid]
        obstacles = (*tuple(shape.buffer(scene.clearance_m) for shape in aircraft), *forbidden)
        plume_obstacles = (*aircraft, island_polygon(scene))
        return planner[key].plan_between(start, end, obstacles=obstacles,
                                         extra_clear=(lambda poses: _rear_path_clear(definition, poses, plume_obstacles, rear_zone))
                                         if taxi else None)

    def movement(aid, kind, route, start, source_id, target_id, *, form='unfolded', tractor=None, runway=None):
        end = start + route.duration_min
        moves[f'{kind}:{aid}'] = PlannedMovement(
            aid, kind, start, end, route.poses, route.length_m, (source_id, target_id), runway,
            wing_form=form, motion_model='tow_reversible' if tractor else 'taxi_forward',
            engine_on=tractor is None, tractor_id=tractor)
        return end

    def fail(reason):
        emit(reason)
        allocation = _allocation(scene, {}, {}, {}, started, status='search_incomplete', solver_name=METHOD)
        plan = diagnostic_plan(scene, allocation, reason=reason)
        return ScenarioReport(str(source), scene, allocation, plan, PlanBuildFailure((), reason, 'airport', plan),
                              None, None, (), 1, time.perf_counter()-started, notes=(reason,))

    try:
        if any(aircraft_polygon(scene.aircraft_type(aid), pose, form=form).intersects(area)
               for aid, (pose, form) in fixed.items() for area in restricted):
            return fail('民用机场初始停机侵入进场禁区')
        clock = 0.
        previous_arrival = -scene.recovery_interval_min
        for plane in scene.fleet:
            aid = plane.id
            gate = gates[aid]
            available = [slot for slot in scene.compatible_slots(aid)
                         if slot.zone == gate.corridor and slot.id not in occupied and 'support_slot' in slot.roles
                         and scene.task_rules.supports(plane.tasks, slot.id)]
            menu = [slot for slot in available if slot.pose != gate.pose]
            features = [[1., math.hypot(slot.pose.x-gate.pose.x, slot.pose.y-gate.pose.y)/1000.,
                         0., 0., 0.] for slot in menu]
            for index in policy.ranked('recovery', features, False) if menu else ():
                stand = menu[index]
                route = path(aid, gate.pose, stand.pose, taxi=True, forbidden=restricted)
                if route is not None:
                    break
            else:
                return fail(f'{aid} 无可用进场路线或保障位')
            start = max(clock, plane.arrival_time_min, previous_arrival+scene.recovery_interval_min)
            end = movement(aid, 'recovery', route, start, gate.id, slot_node(stand.id))
            events[aid] = [EngineAction('shutdown', end, end+1., stand.id)]
            rows[aid] = AircraftSchedule(aid, stand.id, '', start, end, {}, {}, end+1.,
                                         None, None, None, None, end+1.)
            stationary[aid] = (stand.pose, 'unfolded')
            sites[aid] = stand.id
            occupied.add(stand.id)
            clock, previous_arrival = end+1.+GAP, start

        jobs, resources = _civil_service(scene, policy, sites, clock, mutex)
        service_gate = max((end for tasks in jobs.values() for _, end in tasks.values()), default=clock)
        calendars = defaultdict(list)
        departure_clock = clock
        for aid in _launch_order(scene):
            row = rows[aid]
            plane = scene.aircraft_by_id[aid]
            definition = scene.aircraft_type(aid)
            stand = scene.slot_by_id[row.slot_id]
            start_jobs = {job: interval[0] for job, interval in jobs[aid].items()}
            end_jobs = {job: interval[1] for job, interval in jobs[aid].items()}
            ready = max([events[aid][0].end_min, *end_jobs.values()])
            pads = [slot for slot in scene.compatible_slots(aid)
                    if slot.zone == stand.zone and 'engine_warmup' in slot.roles
                    and (slot.id not in occupied or slot.id == stand.id)]
            options, features = [], []
            for pad in pads:
                if pad.id == stand.id:
                    modes = [(None, 'unfolded')]
                else:
                    modes = [(tug['id'], form) for tug in tugs
                             if {stand.id, pad.id} <= set(tug['slot_ids'])
                             for form in ('unfolded','folded')
                             if definition.outline_width_for(form)+2*scene.clearance_m <= widths.get(pad.id, math.inf)
                             and (form == 'unfolded' or definition.outline_width_for('folded') < definition.outline_width_for('unfolded'))]
                for tug, form in modes:
                    tow_distance = math.hypot(pad.pose.x-stand.pose.x, pad.pose.y-stand.pose.y)
                    for runway in scene.runways:
                        if not scene.runway_allowed(aid, runway.id):
                            continue
                        taxi_distance = math.hypot(runway.entry_pose.x-pad.pose.x, runway.entry_pose.y-pad.pose.y)
                        estimate = tow_distance/120. + taxi_distance/(60.*definition.speed_mps) + (2. if form=='folded' else 0.)
                        options.append((pad, tug, form, runway))
                        features.append([estimate/5., 0., 0., 0., 0.])
            parked = [aircraft_polygon(scene.aircraft_type(other), pose, form=form)
                      for other, (pose, form) in stationary.items() if other != aid]
            for index in policy.ranked('departure', features, False) if options else ():
                pad, tug, form, runway = options[index]
                ground_roll, _ = build_takeoff_track(replace(runway, climb_out_m=0.), step_m=10.)
                body_roll = _sweep(scene, definition.name, ground_roll, margin=scene.clearance_m)
                if (not deck_polygon(scene).covers(body_roll)
                        or any(body_roll.intersects(shape) for shape in (*parked, island_polygon(scene)))
                        or not _rear_path_clear(definition, ground_roll, (*parked, island_polygon(scene)), rear_zone)):
                    continue
                outbound = path(aid, pad.pose, runway.entry_pose, taxi=True)
                if outbound is None:
                    continue
                transfer = path(aid, stand.pose, pad.pose, taxi=False, form=form) if tug else None
                if tug and transfer is None:
                    continue
                break
            else:
                return fail(f'{aid} 无通过净空检查的暖机位、调运路线和跑道组合')
            stage = max(ready, departure_clock)
            fold = float(scene.metadata['civil_airport']['wing_action_min'])
            if form == 'folded':
                wing.append(WingTask(aid, 'fold', stage, stage+fold, stand.pose, 'unfolded', 'folded'))
                stage += fold
            tow_start = tow_end = None
            if transfer is not None:
                tow_start = _earliest_calendar_slot(calendars, (tug,), stage, transfer.duration_min)
                tow_end = movement(aid, 'relocate', transfer, tow_start, slot_node(stand.id),
                                   slot_node(pad.id), form=form, tractor=tug)
                calendars[tug].append((tow_start,tow_end))
                tow_bookings[aid] = tug
                stage = tow_end
            if form == 'folded':
                wing.append(WingTask(aid, 'unfold', stage, stage+fold, pad.pose, 'folded', 'unfolded'))
                stage += fold
            if static:
                stage = max(stage, service_gate - 3.)
            events[aid].append(EngineAction('warmup', stage, stage+3., pad.id))
            taxi_start = stage+3.
            launch = movement(aid, 'launch', outbound, taxi_start, slot_node(pad.id), runway_node(runway.id),
                              runway=runway.id)
            roll_start = max(launch, plane.takeoff_time_min or 0.)
            finish = roll_start+runway.launch_duration_min
            rows[aid] = replace(row, runway_id=runway.id, task_starts=start_jobs, task_ends=end_jobs,
                                support_end_min=ready, launch_move_start_min=taxi_start, launch_move_end_min=launch,
                                launch_start_min=roll_start, launch_end_min=finish, finish_min=finish,
                                relocation_start_min=tow_start, relocation_end_min=tow_end)
            tracks[aid], fractions[aid] = build_takeoff_track(runway, step_m=10.)
            stationary.pop(aid)
            occupied.remove(stand.id)
            departure_clock = finish+GAP
            emit(f'{aid}：{stand.id} → {pad.id} → {runway.id}，{finish:.2f} 分钟离场')
    except ValueError as exc:
        return fail(str(exc))

    allocation = _allocation(scene, sites, rows, {}, started, solver_name=METHOD)
    if allocation.makespan_min > scene.max_time_min:
        return fail('完整离场时序超出机场算例时限')
    context = dict(ground_engine_events={aid:[asdict(action) for action in items] for aid,items in events.items()},
                   support_resource_assignments=resources, civil_tow_bookings=tow_bookings, curve_rrt=dict(stats))
    plan = MissionPlan(scene, allocation, allocation, moves, allocation.makespan_min, True, (), 1,
                       time.perf_counter()-started, takeoff_tracks=tracks, takeoff_roll_fraction=fractions,
                       wing_tasks=tuple(wing), batch_context=context)
    audit = audit_plan(scene, plan)
    clearance = build_clearance_report(scene, plan)
    if not audit.ok or not clearance.ok:
        return fail('民用机场候选未通过执行审计：'+'；'.join((*audit.issues, *clearance.violations)[:5]))
    certificate = context['civil_airport_audit']
    emit(f"机后净空、保障资源和离场顺序均通过检查，净空扫掠共 {certificate['rear']['checked_intervals']} 段")
    return ScenarioReport(str(source), scene, allocation, plan, None, audit, clearance, (), 1,
                          time.perf_counter()-started)

def audit_civil_airport(plan):
    """Recheck saved action timing and resource use independently of PPO scores."""
    scene = plan.scenario
    context = plan.batch_context
    gates, widths = _inputs(scene)
    static = _static_rules(scene)
    rows = plan.schedule.schedules
    issues, reservations = [], defaultdict(list)
    assignments = context.get('support_resource_assignments', {})
    tug_bookings = context.get('civil_tow_bookings', {})
    expected = _launch_order(scene)
    actual = tuple(sorted(rows, key=lambda aid: rows[aid].launch_start_min))
    if expected != actual:
        issues.append('民用机场离场顺序与算例要求不一致')

    def overlap(start, end, later_start, later_end):
        return max(start, later_start) < min(end, later_end)-1e-7

    def close(a, b):
        return abs(a-b) < 1e-7

    raw_events = context.get('ground_engine_events', {})
    engine = {aid:[EngineAction(**item) for item in values] for aid,values in raw_events.items()}
    runways = {runway.id:runway for runway in scene.runways}
    for aid, row in rows.items():
        plane = scene.aircraft_by_id[aid]
        stand = scene.slot_by_id[row.slot_id]
        actions = engine.get(aid, ())
        inbound, transfer, outbound = (plan.movement(aid, name) for name in ('recovery','relocate','launch'))
        if not inbound or not outbound or len(actions) != 2 or tuple(action.kind for action in actions) != ('shutdown','warmup'):
            issues.append(f'{aid}：进场、关机、暖机或离场滑行缺失')
            continue
        shutdown, warm = actions
        pad = scene.slot_by_id.get(warm.site)
        runway = runways.get(row.runway_id)
        if not pad or not runway:
            issues.append(f'{aid}：不明暖机位或跑道')
            continue
        if (not _same_pose(inbound.poses[0], gates[aid].pose) or not _same_pose(inbound.poses[-1], stand.pose)
                or not _same_pose(outbound.poses[0], pad.pose) or not _same_pose(outbound.poses[-1], runway.entry_pose)
                or inbound.start_min < plane.arrival_time_min-1e-7
                or not close(inbound.start_min,row.recovery_start_min) or not close(inbound.end_min,row.recovery_end_min)
                or shutdown.site != stand.id or shutdown.start_min < inbound.end_min-1e-7
                or not close(outbound.start_min,row.launch_move_start_min)
                or not close(outbound.end_min,row.launch_move_end_min)
                or row.launch_start_min < max(outbound.end_min, plane.takeoff_time_min or 0.)-1e-7
                or not close(row.launch_end_min-row.launch_start_min,runway.launch_duration_min)
                or inbound.engine_on is not True or outbound.engine_on is not True):
            issues.append(f'{aid}：进场、关机、暖机、滑行或跑道时序不连续')
        reservations['stand:'+stand.id].append((inbound.end_min, transfer.start_min if transfer else outbound.start_min, aid))
        reservations['runway:'+runway.id].append((row.launch_start_min,row.launch_end_min,aid))
        if stand.id != pad.id:
            reservations['stand:'+pad.id].append((transfer.end_min if transfer else warm.start_min, outbound.start_min, aid))
        wing = sorted((task for task in plan.wing_tasks if task.aircraft_id == aid), key=lambda task:task.start_min)
        if transfer:
            allowed = {resource['id'] for resource in scene.task_rules.fixed_resources
                       if resource['type']=='airport_tug' and {stand.id,pad.id} <= set(resource['slot_ids'])}
            if (not _same_pose(transfer.poses[0], stand.pose) or not _same_pose(transfer.poses[-1], pad.pose)
                    or transfer.tractor_id not in allowed
                    or transfer.tractor_id != tug_bookings.get(aid) or transfer.engine_on is not False
                    or transfer.start_min < row.support_end_min-1e-7 or warm.start_min < transfer.end_min-1e-7
                    or scene.aircraft_type(aid).outline_width_for(transfer.wing_form)+2*scene.clearance_m
                       > widths.get(pad.id, math.inf)):
                issues.append(f'{aid}：牵引状态、资源、路线或通道宽度不合规')
            reservations['tug:'+str(transfer.tractor_id)].append((transfer.start_min,transfer.end_min,aid))
        elif stand.id != pad.id:
            issues.append(f'{aid}：没有调运记录却更换了暖机位')
        if transfer and transfer.wing_form == 'folded':
            if (len(wing)!=2 or [task.operation for task in wing]!=['fold','unfold']
                    or wing[0].pose != stand.pose or wing[1].pose != pad.pose
                    or wing[0].start_min < row.support_end_min-1e-7 or wing[0].end_min > transfer.start_min+1e-7
                    or wing[1].start_min < transfer.end_min-1e-7 or wing[1].end_min > warm.start_min+1e-7
                    or any(not close(task.end_min-task.start_min,scene.metadata['civil_airport']['wing_action_min'])
                           for task in wing)):
                issues.append(f'{aid}：折翼牵引缺少匹配的折展翼动作')
        elif wing:
            issues.append(f'{aid}：存在没有匹配动作需求的折展翼记录')

        if (set(row.task_starts) != set(plane.tasks) or set(row.task_ends) != set(plane.tasks)
                or set(assignments.get(aid, {})) != set(plane.tasks)):
            issues.append(f'{aid}：缺少必做保障工序或资源记录')
            continue
        for task, start in row.task_starts.items():
            end = row.task_ends[task]
            selected = assignments[aid][task]
            groups = scene.task_rules.resources_for(task,stand.id)
            if (not close(end-start,scene.task_rules.duration(task,plane)) or start < shutdown.end_min-1e-7
                    or end > min(warm.start_min, transfer.start_min if transfer else math.inf)+1e-7
                    or any(row.task_ends[left] > start+1e-7 for left in scene.task_rules.predecessors(task,plane.tasks))
                    or len(selected)!=len(groups) or len(set(selected))!=len(selected)
                    or any(resource not in group for resource,group in zip(selected,groups))):
                issues.append(f'{aid}/{task}：工序时长、前置条件或资源不合规')
            for other in scene.task_rules.mutex.get(task, ()):
                if other in row.task_starts and overlap(start,end,row.task_starts[other],row.task_ends[other]):
                    issues.append(f'{aid}/{task}：互斥工序 {other} 重叠')
            for resource in selected:
                reservations['service:'+resource].append((start,end,f'{aid}/{task}'))

    conflicts = []
    for resource, intervals in reservations.items():
        intervals.sort()
        for index, (start,end,user) in enumerate(intervals):
            for left,right,other in intervals[index+1:]:
                if left >= end:
                    break
                if overlap(start,end,left,right):
                    conflicts.append(dict(resource=resource, first=user, second=other, start_min=left))
    if conflicts:
        issues.append(f'{len(conflicts)} 项保障资源、牵引设备或阵位占用发生重叠')
    states = audit_ground_engine_states(plan, engine)
    issues.extend(states['issues'])
    rear_zone = partial(rear_clearance, from_center=True) if static else rear_clearance
    rear = (audit_rear_sweeps(plan, states['protected_windows'], rear_zone=rear_zone)
            if states['status']=='PASS' else {'status':'SKIPPED'})
    if rear['status']=='FAIL':
        issues.append(f"机后 20 米连续扫掠查出 {len(rear['conflicts'])} 项冲突")
    static_checks = _audit_static_schedule(plan, expected, *static) if static else None
    if static_checks:
        issues.extend(static_checks['issues'])
    return dict(status='FAIL' if issues else 'PASS', issues=issues, engine=states, rear=rear,
                resource_conflicts=conflicts, resource_reservations=dict(reservations),
                expected_departure_order=list(expected), actual_departure_order=list(actual),
                runway_counts=dict(Counter(row.runway_id for row in rows.values())),
                static_schedule_v1=static_checks)


def _audit_static_schedule(plan, expected_order, restricted, mutex):
    scene = plan.scenario
    rows = plan.schedule.schedules
    recovery_gate = max(row.recovery_end_min for row in rows.values())
    jobs = [(aid, job, start, row.task_ends[job]) for aid, row in rows.items()
            for job, start in row.task_starts.items() if job in row.task_ends]
    service_gate = max((end for _, _, _, end in jobs), default=recovery_gate)
    issues = []
    for move in plan.movements.values():
        if move.start_min >= recovery_gate:
            continue
        footprint = _sweep(scene, scene.aircraft_by_id[move.aircraft_id].type_name,
                           poses_before(move, recovery_gate), form=move.wing_form, margin=0.)
        if any(footprint.intersects(area) for area in restricted):
            issues.append(f'{move.aircraft_id}/{move.kind}：飞机轨迹侵入进场禁区')
    for plane in scene.deck_aircraft:
        footprint = aircraft_polygon(scene.aircraft_types[plane.type_name],
                                     scene.slot_by_id[plane.slot_id].pose, form=plane.wings)
        if any(footprint.intersects(area) for area in restricted):
            issues.append(f'{plane.id}：初始停机侵入进场禁区')
    for aid, job, start, _ in jobs:
        if start < recovery_gate - 1e-7:
            issues.append(f'{aid}/{job}：保障早于全批进场完成')
    if any(row.launch_move_start_min < service_gate - 1e-7 for row in rows.values()):
        issues.append('有飞机在全批保障完成前开始离场滑行')
    liftoff = {aid: row.launch_start_min + (row.launch_end_min - row.launch_start_min)
               * plan.takeoff_roll_fraction[aid] for aid, row in rows.items()}
    if any(liftoff[prior] > liftoff[later] + 1e-7 for prior, later in zip(expected_order, expected_order[1:])):
        issues.append('实际离地顺序与输入不符')
    mutex_conflicts = []
    for index, (aid, job, start, end) in enumerate(jobs):
        for other, next_job, next_start, next_end in jobs[index + 1:]:
            if (tuple(sorted((job, next_job))) in mutex
                    and max(start, next_start) < min(end, next_end) - 1e-7):
                mutex_conflicts.append([f'{aid}/{job}', f'{other}/{next_job}'])
    if mutex_conflicts:
        issues.append(f'{len(mutex_conflicts)} 对全局互斥工序重叠')
    arrivals = {plane.id: plane.arrival_time_min for plane in sorted(scene.fleet, key=lambda p: p.recovery_order)}
    early_transfers = [aid for aid, row in rows.items() if row.relocation_start_min is not None
                       and row.relocation_start_min < service_gate - 1e-7]
    return dict(status='FAIL' if issues else 'PASS', issues=issues, arrivals_min=arrivals,
                recovery_gate_min=recovery_gate, service_gate_min=service_gate, liftoff_min=liftoff,
                makespan_to_liftoff_min=max(liftoff.values()) - min(arrivals.values()),
                early_transfers=early_transfers, mutex_conflicts=mutex_conflicts)
