"""Independent four-stage mission audit against the selected JSON source."""
from __future__ import annotations

from .landing_route import recovery_start_pose,audit_landing_route

import math

from deck_rl.domain import Pose

from .batch_audit import (_angle, _distance, _initial_wings, _same_pose,
                          _source_aircraft, audit_batch_aircraft_sweeps,
                          audit_batch_mobile_execution, wing_state_at)
from .simulator import DeckSimulatorV2

EPS = 1e-6


def staged_source(plan):
    return plan.scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {})


def is_staged(plan):
    return staged_source(plan).get('simulation', {}).get('scheduling_mode') == 'staged_batch'


def _interval(move, start, end):
    return (all(isinstance(v,(int,float)) and math.isfinite(v) for v in (start,end))
            and abs(move.start_min-start) <= EPS and abs(move.end_min-end) <= EPS)


def _site_pose(source_sites, sid):
    location = source_sites[sid]['location']
    return Pose(location['x'], location['y'], location['angle'])


def audit_staged_plan(plan):
    """Check all four business locations and actual executable movements.

    Context is only a serialization claim. Source destinations/roles, movement
    endpoints, scheduled task intervals and simulator poses are independent
    evidence; no context flag can suppress these checks.
    """
    if plan.diagnostic_only:
        return {'status':'NOT_RUN', 'issues':['Partial diagnostic replay cannot certify a complete four-stage mission.']}
    scene = plan.scenario
    rows = plan.schedule.schedules
    source_aircraft = _source_aircraft(plan)
    expected = {a.id for a in scene.fleet}
    geometry = staged_source(plan)
    source = scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {})
    source_sites = {s['ssitesID']:s for s in source.get('cursite', ())}
    config = geometry.get('staged_flow', {})
    context = plan.batch_context.get('staged_flow', {})
    claims = context.get('aircraft', {})
    issues = []
    if scene.metadata.get('basedata') != source:
        issues.append('Compiled BaseData differs from the selected source payload.')
    if not is_staged(plan) or config.get('schema') != 'four_stage_v1':
        issues.append('Source does not declare staged_batch/four_stage_v1.')
    if config.get('final_support_jobs') != ['W_UNFOLD']:
        issues.append('Source must explicitly select W_UNFOLD as the final prelaunch support job.')
    if context.get('schema') != 'four_stage_v1':
        issues.append('Missing four-stage replay context schema.')
    if set(rows) != expected or set(claims) != expected or set(source_aircraft) != expected:
        return {'status':'FAIL', 'issues':issues+['Four-stage schedules/context/source do not contain the exact selected fleet.']}
    if not expected or not math.isfinite(plan.makespan_min) or plan.makespan_min < 0:
        return {'status':'FAIL','issues':issues+['Invalid complete mission fleet or horizon.']}
    horizon=geometry.get('simulation',{}).get('max_time_min')
    if not isinstance(horizon,(int,float)) or not math.isfinite(horizon) or horizon<=0:
        issues.append('Selected source has no valid positive max_time_min horizon.')
    elif plan.makespan_min>horizon+EPS:
        issues.append(f'Actual mission finish {plan.makespan_min:.6f} min exceeds source max_time_min={horizon:.6f} min.')
    for row in rows.values():
        required=(row.recovery_start_min,row.recovery_end_min,row.support_end_min,
            row.relocation_start_min,row.relocation_end_min,row.launch_move_start_min,
            row.launch_move_end_min,row.launch_start_min,row.launch_end_min,row.finish_min,
            *row.task_starts.values(),*row.task_ends.values())
        if not all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in required):
            return {'status':'FAIL','issues':issues+[f'{row.aircraft_id}: missing/nonfinite physical stage times.']}
    for sid in {row.slot_id for row in rows.values()} | {row.launch_slot_id for row in rows.values()}:
        if sid not in source_sites or sid not in scene.slot_by_id or not _same_pose(scene.slot_by_id[sid].pose, _site_pose(source_sites,sid)):
            issues.append(f'{sid}: assigned site pose differs from the original source site.')
    gate = max(row.recovery_end_min for row in rows.values())
    ready_gate = max(row.task_ends.get('W_UNFOLD', math.inf) for row in rows.values())
    if any(not isinstance(context.get(key),(int,float)) or not math.isfinite(context[key]) or abs(context[key]-actual)>EPS for key,actual in [('recovery_gate_min',gate),('readiness_gate_min',ready_gate)]):
        issues.append('Claimed stage gates differ from the actual recovery/final-support completion times.')
    simulator = DeckSimulatorV2(plan)
    ordered = sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id))
    source_order = sorted(source_aircraft,key=lambda aid:source_aircraft[aid]['preOrder'])
    if [a.id for a in ordered] != source_order:
        issues.append('Compiled recovery order differs from the selected source order.')
    if abs(rows[ordered[0].id].recovery_start_min-ordered[0].arrival_time_min)>EPS:
        issues.append('First recovery is delayed relative to the source objective anchor.')
    for before, after in zip(ordered,ordered[1:]):
        if rows[after.id].recovery_start_min < rows[before.id].recovery_start_min+scene.recovery_interval_min-EPS:
            issues.append(f'{after.id}: recovery order/start interval violated.')
    vehicles={str(r['id']):r for r in source.get('moveres',()) if r['type']=='R015'}
    attachments=plan.batch_context.get('tow_attachments',())
    reservations={rid:[] for rid in vehicles}
    for item in attachments:
        rid=str(item.get('resource_id','')); aid=item.get('aircraft_id')
        start,end=item.get('start_min'),item.get('end_min')
        if rid not in vehicles or aid not in expected or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (start,end)) or start<0 or end<start:
            issues.append('Invalid configured tractor attachment reservation.');continue
        reservations[rid].append((start,end,aid))
    for rid,items in reservations.items():
        items.sort()
        if any(a[1]>b[0]+EPS for a,b in zip(items,items[1:])):
            issues.append(f'{rid}: overlapping attached aircraft reservations.')

    for aircraft in scene.fleet:
        aid=aircraft.id;row=rows[aid];claim=claims[aid]
        claimed_wings=plan.batch_context.get('initial_wings',{})
        if not isinstance(claimed_wings,dict) or claimed_wings.get(aid)!=_initial_wings(plan,aid):
            issues.append(f'{aid}: replay initial wings differ from the selected source state.')
        rec_sid=claim.get('recovery_slot_id');support_sid=row.slot_id;pre_sid=row.launch_slot_id
        if claim.get('support_slot_id')!=support_sid or claim.get('prelaunch_slot_id')!=pre_sid:
            issues.append(f'{aid}: context stage sites differ from actual schedule destinations.')
        for role,sid in [('recovery',rec_sid),('support',support_sid),('prelaunch',pre_sid)]:
            if sid not in source_sites or sid not in config.get(role+'_slot_ids',()):
                issues.append(f'{aid}/{role}: destination is not an allowed source stage site.')
        reuse=config.get('reuse_recovery_for_prelaunch') is True
        if support_sid in {rec_sid,pre_sid} or (rec_sid==pre_sid and not reuse):
            issues.append(f'{aid}: stage destinations collapse without an explicit source reuse policy.')
        chain=sorted((m for m in plan.movements.values() if m.aircraft_id==aid), key=lambda m:(m.start_min,m.end_min))
        movements={kind:[m for m in chain if m.kind==kind] for kind in ('recovery','recovery_tow','support_transfer','prelaunch_transfer','launch')}
        recovery=movements['recovery']+movements['recovery_tow']
        recovery.sort(key=lambda m:(m.start_min,m.end_min))
        if not recovery or any(len(movements[k])!=1 for k in ('support_transfer','prelaunch_transfer','launch')) or any(m.kind not in movements for m in chain):
            issues.append(f'{aid}: missing/fabricated executable stage movement.');continue
        support_move=movements['support_transfer'][0];pre_move=movements['prelaunch_transfer'][0];launch_move=movements['launch'][0]
        if any(not m.poses for m in chain):
            issues.append(f'{aid}: movement missing physical poses.');continue
        entry=recovery_start_pose(scene)
        if entry is None or not _same_pose(recovery[0].poses[0],entry) or not _interval(recovery[0],row.recovery_start_min,recovery[0].end_min) or abs(recovery[-1].end_min-row.recovery_end_min)>EPS:
            issues.append(f'{aid}: recovery does not start at the hook-separation pose and stop at the actual recovery completion.')
        if row.recovery_start_min<aircraft.arrival_time_min-EPS:
            issues.append(f'{aid}: recovery precedes its source arrival release.')
        for before,after in zip(chain,chain[1:]):
            if after.start_min<before.end_min-EPS or not _same_pose(before.poses[-1],after.poses[0]):
                issues.append(f'{aid}: actual movement chain overlaps or teleports.')
        expected_legs=[(recovery[-1],None,rec_sid), (support_move,rec_sid,support_sid), (pre_move,support_sid,pre_sid)]
        for move,start_sid,end_sid in expected_legs:
            if end_sid in source_sites and not _same_pose(move.poses[-1],_site_pose(source_sites,end_sid)):
                issues.append(f'{aid}/{move.kind}: endpoint differs from the source stage site.')
            if start_sid in source_sites and not _same_pose(move.poses[0],_site_pose(source_sites,start_sid)):
                issues.append(f'{aid}/{move.kind}: start differs from the source stage site.')
        if support_move.start_min<gate-EPS:
            issues.append(f'{aid}: transfer to support begins before the entire recovery formation is parked.')
        if pre_move.start_min<support_move.end_min-EPS or launch_move.start_min<pre_move.end_min-EPS:
            issues.append(f'{aid}: stage transfers occur in the wrong physical sequence.')
        for key,actual in [('support_move_start_min',support_move.start_min),('support_move_end_min',support_move.end_min),('prelaunch_move_start_min',pre_move.start_min),('prelaunch_move_end_min',pre_move.end_min),('ready_min',row.task_ends.get('W_UNFOLD',math.inf))]:
            if not isinstance(claim.get(key),(int,float)) or abs(claim[key]-actual)>EPS:
                issues.append(f'{aid}: claimed {key} differs from the executed trajectory/task.')
        if not _interval(pre_move,row.relocation_start_min,row.relocation_end_min) or not _interval(launch_move,row.launch_move_start_min,row.launch_move_end_min):
            issues.append(f'{aid}: transfer trajectory times differ from the actual schedule.')
        if launch_move.motion_model!='taxi_forward' or launch_move.engine_on is not True:
            issues.append(f'{aid}: final prelaunch-to-runway movement must be forward engine-on taxi.')
        runway=next((r for r in scene.runways if r.id==row.runway_id),None)
        if runway is None or not scene.runway_allowed(aid,row.runway_id):
            issues.append(f'{aid}: unknown or source-forbidden departure runway.')
        elif not _same_pose(launch_move.poses[-1],runway.entry_pose) or row.launch_start_min is None or row.launch_end_min is None or abs(launch_move.end_min-row.launch_start_min)>EPS or abs(row.launch_end_min-row.launch_start_min-runway.launch_duration_min)>EPS:
            issues.append(f'{aid}: final taxi and actual takeoff interval/endpoint disagree.')
        takeoff=plan.takeoff_tracks.get(aid,())
        if not takeoff or not _same_pose(takeoff[0],launch_move.poses[-1]):
            issues.append(f'{aid}: takeoff has no continuous physical track from final taxi.')
        if runway is not None and takeoff:
            total=max(0.,runway.takeoff_roll_m)+max(0.,runway.climb_out_m)
            fraction=0. if total<=EPS else max(0.,runway.takeoff_roll_m)/total
            theta=math.radians(runway.heading_deg)
            end_pose=Pose(runway.entry_pose.x+total*math.cos(theta),runway.entry_pose.y+total*math.sin(theta),runway.heading_deg)
            if not _same_pose(takeoff[-1],end_pose) or abs(plan.takeoff_roll_fraction.get(aid,-1)-fraction)>EPS:
                issues.append(f'{aid}: physical takeoff distances or roll/airborne boundary differ from source.')
            for left,right in zip(takeoff,takeoff[1:]):
                heading=math.radians(left.heading_deg+((right.heading_deg-left.heading_deg+180)%360-180)*.5)
                forward=(right.x-left.x)*math.cos(heading)+(right.y-left.y)*math.sin(heading)
                lateral=abs(-(right.x-left.x)*math.sin(heading)+(right.y-left.y)*math.cos(heading))
                if forward<-EPS or lateral>.02*_distance(left,right)+.01:
                    issues.append(f'{aid}: takeoff moves backwards or laterally.');break
        if pre_sid in source_sites and not _same_pose(launch_move.poses[0],_site_pose(source_sites,pre_sid)):
            issues.append(f'{aid}: final taxi does not start at its real prelaunch parking site.')
        if launch_move.start_min<ready_gate-EPS:
            issues.append(f'{aid}: final taxi begins before the requested complete-fleet readiness barrier.')
        if set(row.task_starts)!=set(aircraft.tasks) or set(row.task_ends)!=set(aircraft.tasks):
            issues.append(f'{aid}: missing/fabricated original BaseData tasks.')
        for job,start in row.task_starts.items():
            end=row.task_ends.get(job,math.nan)
            if job not in aircraft.tasks:
                issues.append(f'{aid}/{job}: invented non-source task.');continue
            if not all(math.isfinite(v) for v in (start,end)) or end<start or abs(end-start-scene.task_rules.duration(job,aircraft))>EPS:
                issues.append(f'{aid}/{job}: source task duration changed.');continue
            lower=pre_move.end_min if job=='W_UNFOLD' else support_move.end_min
            upper=launch_move.start_min if job=='W_UNFOLD' else pre_move.start_min
            site=pre_sid if job=='W_UNFOLD' else support_sid
            if start<lower-EPS or end>upper+EPS:
                issues.append(f'{aid}/{job}: task outside its required stationary stage.')
            frame=simulator.frame_at((start+end)*.5).pose(aid)
            if frame is None or site not in source_sites or not _same_pose(frame,_site_pose(source_sites,site)):
                issues.append(f'{aid}/{job}: actual task pose differs from required source stage site.')
            for predecessor in scene.task_rules.predecessors(job,aircraft.tasks):
                if start<row.task_ends.get(predecessor,math.inf)-EPS:
                    issues.append(f'{aid}/{job}: original predecessor {predecessor} incomplete.')
            if any(min(end,m.end_min)>max(start,m.start_min)+EPS for m in chain):
                issues.append(f'{aid}/{job}: stationary operation overlaps aircraft movement.')
        if row.task_starts.get('W_UNFOLD',-math.inf)<max((end for job,end in row.task_ends.items() if job!='W_UNFOLD'),default=gate)-EPS:
            issues.append(f'{aid}: last support W_UNFOLD precedes ordinary support or folding completion.')
        if abs(row.support_end_min-max(row.task_ends.values(),default=gate))>EPS:
            issues.append(f'{aid}: support completion does not include the real final prelaunch support.')
        wing_tasks=sorted((w for w in plan.wing_tasks if w.aircraft_id==aid),key=lambda w:w.start_min)
        if len(wing_tasks)!=2 or [w.job_id for w in wing_tasks]!=['W_FOLD','W_UNFOLD']:
            issues.append(f'{aid}: two source physical fold/unfold operations are required.')
        form=_initial_wings(plan,aid)
        for wing in wing_tasks:
            jid=wing.job_id;destination=pre_sid if jid=='W_UNFOLD' else support_sid
            if (jid not in row.task_starts or abs(wing.start_min-row.task_starts[jid])>EPS or abs(wing.end_min-row.task_ends[jid])>EPS or wing.from_form!=form or wing.to_form!=('folded' if jid=='W_FOLD' else 'unfolded') or wing.operation!=('fold' if jid=='W_FOLD' else 'unfold') or wing.resource_ids or wing.predecessors or destination not in source_sites or not _same_pose(wing.pose,_site_pose(source_sites,destination))):
                issues.append(f'{aid}/{jid}: physical wing operation/source schedule/pose disagreement.')
            matching=next((t for t in source_aircraft[aid]['tasks'] if t['jobID']==jid),None)
            if matching is None or str(wing.task_id)!=str(matching['taskID']):
                issues.append(f'{aid}/{jid}: physical wing task identity differs from source.')
            form=wing.to_form
        for move in chain:
            _audit_motion(plan,move,vehicles,reservations,issues)
        if row.launch_end_min is None or abs(row.finish_min-row.launch_end_min)>EPS:
            issues.append(f'{aid}: aircraft finish does not match final takeoff.')
    launch_order=sorted(source_aircraft,key=lambda aid:source_aircraft[aid]['postOrder'])
    if len({source_aircraft[aid]['postOrder'] for aid in expected})!=len(expected) or any(source_aircraft[aid]['postOrder']<=0 for aid in expected):
        issues.append('Selected source has no unique positive launch order for the whole fleet.')
    for before,after in zip(launch_order,launch_order[1:]):
        if rows[before].launch_end_min is None or rows[after].launch_start_min is None or rows[after].launch_start_min<rows[before].launch_end_min-EPS:
            issues.append(f'{after}: source launch order violated after {before}.')
    if abs(plan.makespan_min-max(row.finish_min for row in rows.values()))>EPS:
        issues.append('Mission horizon differs from the final executed departure.')
    mobile=audit_batch_mobile_execution(plan)
    issues.extend(mobile['issues'])
    landing=audit_landing_route(plan)
    issues.extend(landing['issues'])
    continuous=audit_batch_aircraft_sweeps(plan)
    issues.extend(continuous['issues'])
    return dict(status='FAIL' if issues else 'PASS',issues=list(dict.fromkeys(issues)),
        landing_route=landing,audit_contract_version='four-stage-v1',recovery_gate_min=gate,readiness_gate_min=ready_gate,
        all_service_gate_min=ready_gate,arrival_order=source_order,launch_order=launch_order,
        objective_anchor_min=ordered[0].arrival_time_min,objective_elapsed_min=plan.makespan_min-ordered[0].arrival_time_min,
        support_scheduling_end_min=ready_gate,wing_operations=len(plan.wing_tasks),
        tractor_attachments=len(attachments),mobile_execution=mobile,continuous_aircraft=continuous,
        tractor_collision_volume='ignored by explicit source simulation setting')


def _audit_motion(plan,move,vehicles,reservations,issues):
    scene=plan.scenario;aid=move.aircraft_id
    values=[move.start_min,move.end_min,move.length_m,*(v for p in move.poses for v in (p.x,p.y,p.heading_deg))]
    if not all(math.isfinite(v) for v in values) or move.start_min<0 or move.end_min<move.start_min:
        issues.append(f'{aid}/{move.kind}: invalid movement times/poses.');return
    if move.wing_form not in {'folded','unfolded'} or move.wing_form!=wing_state_at(plan,aid,move.start_min+EPS):
        issues.append(f'{aid}/{move.kind}: movement contour disagrees with actual wing state.')
    if move.motion_model not in {'taxi_forward','tow_reversible'}:
        issues.append(f'{aid}/{move.kind}: unsupported physical movement model.');return
    if move.motion_model=='tow_reversible':
        if move.engine_on is not False or str(move.tractor_id) not in vehicles:
            issues.append(f'{aid}/{move.kind}: reversible transfer requires real tractor and engine off.')
        if not any(start<=move.start_min+EPS and end>=move.end_min-EPS and owner==aid for start,end,owner in reservations.get(str(move.tractor_id),())):
            issues.append(f'{aid}/{move.kind}: no actual attachment reservation covers the transfer.')
    elif move.engine_on is not True:
        issues.append(f'{aid}/{move.kind}: forward taxi must be engine on.')
    source=staged_source(plan);tow=move.motion_model=='tow_reversible'
    radius=source.get('batch',{}).get('tow_radius_m',3.) if tow else scene.aircraft_type(aid).min_turn_radius_m
    speed=source.get('batch',{}).get('tow_speed_mps',.75) if tow else scene.aircraft_type(aid).speed_mps
    distance_sum=0.
    for left,right in zip(move.poses,move.poses[1:]):
        d=_distance(left,right);angle=_angle(left.heading_deg,right.heading_deg);distance_sum+=d
        heading=math.radians(left.heading_deg+((right.heading_deg-left.heading_deg+180)%360-180)*.5)
        forward=(right.x-left.x)*math.cos(heading)+(right.y-left.y)*math.sin(heading)
        lateral=abs(-(right.x-left.x)*math.sin(heading)+(right.y-left.y)*math.cos(heading))
        if d<=EPS and angle>1e-5 or lateral>.02*d+.01 or (forward<-1e-5 and not tow):
            issues.append(f'{aid}/{move.kind}: nonholonomic/forward-only movement violated.')
        if angle>1e-7 and d/(2*math.sin(angle/2))<radius-.02:
            issues.append(f'{aid}/{move.kind}: source minimum turn radius violated.')
    if distance_sum>speed*move.duration_min*60+EPS or abs(distance_sum-move.length_m)>.01+distance_sum*.005:
        issues.append(f'{aid}/{move.kind}: source speed or reported actual path length violated.')
