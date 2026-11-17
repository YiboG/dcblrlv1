"""Independent source-parameter, articulated-trace and continuous body audit."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache

from deck_rl.domain import Pose
from .custom_config import configuration, profile, reference_state, tractor_polygon
from .custom_replay import DocumentPoseTrack
from .geometry import aircraft_polygon,deck_polygon,island_polygon
from .simulator import DeckSimulatorV2

EPS=1e-6


def _same(a,b):
    return math.hypot(a.x-b.x,a.y-b.y)<=EPS and abs((a.heading_deg-b.heading_deg+180)%360-180)<=1e-5


def audit_custom_execution(plan):
    if plan.diagnostic_only:
        return {'status':'NOT_RUN','issues':['自定义模型失败诊断不认证完整任务']}
    signature=hashlib.sha256(repr((plan.scenario,plan.movements,plan.schedule,plan.wing_tasks,
        plan.mobile_tracks,plan.mobile_initial_positions,plan.batch_context,plan.takeoff_tracks,
        plan.takeoff_roll_fraction,plan.makespan_min,plan.valid)).encode('utf-8')).hexdigest()
    cached=getattr(plan,'_custom_audit_cache',None)
    if cached and cached[0]==signature:return cached[1]
    scene=plan.scenario;cfg=configuration(scene);issues=[];parsed={};mobile_parsed={};takeoff_parsed={}
    fleet=scene.aircraft_by_id;rows=plan.schedule.schedules;vehicles={str(r['id']):r for r in scene.metadata['basedata']['moveres'] if r['type']=='R015'}
    if set(rows)!=set(fleet):issues.append('Actual schedule does not cover the complete source fleet')

    def parse(packet,expected,component,offset,label):
        try:
            track=DocumentPoseTrack.from_packet(packet)
            if track.trace.profile.to_dict()!=expected.to_dict():issues.append(label+': trace profile differs from authoritative layout parameters')
            if track.component!=component or tuple(track.body_offset_m)!=tuple(offset):issues.append(label+': body/reference coordinates differ from source')
            return track
        except (ValueError,TypeError,KeyError) as exc:
            issues.append(label+': invalid document RK4 trace: '+str(exc));return None

    for key,m in plan.movements.items():
        if m.aircraft_id not in fleet or m.motion_model not in {'document_taxi','document_articulated_tow'}:
            issues.append(key+': no supported document motion model');continue
        kind=fleet[m.aircraft_id].type_name;coupled=m.motion_model=='document_articulated_tow'
        expected=profile(scene,kind,coupled=coupled);offset=[-v for v in cfg['aircraft'][kind]['reference_from_body_center_m']]
        track=parse(m.dynamics_trace,expected,'aircraft',offset,key)
        if track is None:continue
        parsed[key]=track
        if (len(track.trace.initial_state)!=(6 if coupled else 3) or
                abs(track.trace.duration_s-(m.end_min-m.start_min)*60)>EPS):issues.append(key+': wrong state dimension or time span')
        if coupled:
            if m.engine_on is not False or str(m.tractor_id) not in vehicles:issues.append(key+': reverse towing requires configured attached tractor and engine off')
            limit=math.radians(cfg['aircraft'][kind]['tow_max_articulation_deg'])
            if any(abs(math.atan2(math.sin(s[2]-s[5]),math.cos(s[2]-s[5])))>limit+EPS for s in track.trace.states):issues.append(key+': articulation limit violated')
        elif m.engine_on is not True or track.trace.allow_reverse or any(s.control.v<0 for s in track.trace.segments):
            issues.append(key+': autonomous taxi reverses or has engine off')
        if m.wing_form!='unfolded':issues.append(key+': this document route requires explicit unfolded movement shape')
        if not m.poses or len(m.poses)!=len(track.trace.states) or any(not _same(p,track.pose_at_seconds(t)) for p,t in zip(m.poses,track.trace.times_s)):
            issues.append(key+': saved aircraft poses do not match integrated document states')
    car_offset=cfg['tractor']['body_center_from_rear_axle_m']
    for i,t in enumerate(plan.mobile_tracks):
        rid=str(t.get('resourceID'));aid=t.get('aircraftID');tow=t.get('kind')=='tow'
        if rid not in vehicles or (tow and aid not in fleet):issues.append('Vehicle trace has an unknown configured actor');continue
        expected=profile(scene,fleet[aid].type_name,coupled=True) if tow else profile(scene)
        track=parse(t.get('dynamics_trace'),expected,'tractor',car_offset,f'tractor {rid}/{i}')
        if track is None:continue
        mobile_parsed[i]=track
        if abs(track.trace.duration_s-(t['endMin']-t['startMin'])*60)>EPS:issues.append(f'{rid}: vehicle trace time span changed')
        poses=t.get('poses',[])
        if len(poses)!=len(track.trace.states) or any(not _same(Pose(*p),track.pose_at_seconds(tm)) for p,tm in zip(poses,track.trace.times_s)):
            issues.append(f'{rid}: vehicle pose was replaced by an aircraft nose or unrelated interpolation')
        if tow:
            matches=[m for m in plan.movements.values() if m.aircraft_id==aid and str(m.tractor_id)==rid
                and abs(m.start_min-t['startMin'])<EPS and abs(m.end_min-t['endMin'])<EPS and m.motion_model=='document_articulated_tow']
            if len(matches)!=1 or matches[0].dynamics_trace['trace']!=t['dynamics_trace']['trace']:
                issues.append(f'{rid}/{aid}: tractor and aircraft do not share the same six-state attachment trace')
    sites={s['ssitesID']:s for s in scene.metadata['basedata']['cursite']}
    for rid,v in vehicles.items():
        loc=sites[v['cspos']]['location'];last_pose=Pose(loc['x'],loc['y'],loc['angle']);last_end=0.
        for i,t in sorted(enumerate(plan.mobile_tracks),key=lambda item:item[1]['startMin']):
            if str(t['resourceID'])!=rid or i not in mobile_parsed:continue
            tr=mobile_parsed[i]
            if t['startMin']<last_end-EPS or not _same(last_pose,tr.pose_at_seconds(0.)):issues.append(rid+': vehicle overlaps another booking or teleports')
            last_end=t['endMin'];last_pose=tr.pose_at_seconds(tr.trace.duration_s)

    gate=max((r.recovery_end_min for r in rows.values()),default=0.)
    service=max((e for r in rows.values() for e in r.task_ends.values()),default=gate)
    launch_order=[a.id for a in sorted(scene.fleet,key=lambda a:a.launch_order)]
    actual_launch=[r.aircraft_id for r in sorted(rows.values(),key=lambda r:r.launch_start_min or float('inf'))]
    if launch_order!=actual_launch:issues.append('Actual launch sequence differs from source postOrder')
    if any(v<gate-EPS for r in rows.values() for v in r.task_starts.values()):issues.append('Support precedes complete batch recovery')
    if any(r.launch_start_min is None or r.launch_start_min<service-EPS for r in rows.values()):issues.append('Takeoff precedes complete batch service')
    for a in scene.fleet:
        if a.id not in rows:continue
        row=rows[a.id];chain=sorted((m for m in plan.movements.values() if m.aircraft_id==a.id),key=lambda m:(m.start_min,m.end_min))
        for prev,cur in zip(chain,chain[1:]):
            if cur.start_min<prev.end_min-EPS or not _same(prev.poses[-1],cur.poses[0]):issues.append(a.id+': actual motion chain is discontinuous')
        if not chain:issues.append(a.id+': no actual recovery/departure chain');continue
        entry=next(p.pose for p in scene.keypoints if p.id=='recovery_entry')
        if not _same(chain[0].poses[0],entry):issues.append(a.id+': recovery does not start at the source entry')
        recovery=next((m for m in chain if m.kind=='recovery_tow'),None)
        if recovery is None:issues.append(a.id+': missing articulated recovery');continue
        target=scene.slot_by_id[row.slot_id].pose
        if math.hypot(recovery.poses[-1].x-target.x,recovery.poses[-1].y-target.y)>cfg['endpoint_position_tolerance_m']+EPS:issues.append(a.id+': recovery misses source site')
        if abs((recovery.poses[-1].heading_deg-target.heading_deg+180)%360-180)>cfg['endpoint_heading_tolerance_deg']+EPS:issues.append(a.id+': recovery heading misses source site')
        wing=sorted((w for w in plan.wing_tasks if w.aircraft_id==a.id),key=lambda w:w.start_min)
        if [w.operation for w in wing]!=['fold','unfold']:issues.append(a.id+': missing explicit fold/unfold operations')
        for w in wing:
            if w.start_min<gate-EPS or w.end_min>service+EPS or w.resource_ids or w.predecessors:issues.append(a.id+': invalid resource-free wing operation/barrier')
            if not _same(w.pose,recovery.poses[-1]):issues.append(a.id+': wing operation teleports to nominal site')
            if any(min(m.end_min,w.end_min)>max(m.start_min,w.start_min)+EPS for m in chain):issues.append(a.id+': aircraft moves while changing wing form')
            if row.task_starts.get(w.job_id)!=w.start_min or row.task_ends.get(w.job_id)!=w.end_min:issues.append(a.id+': wing time differs from actual task instance')
        if len(wing)==2 and wing[1].start_min<wing[0].end_min-EPS:issues.append(a.id+': unfold overlaps folding')
        runway=next(r for r in scene.runways if r.id==row.runway_id)
        packet=plan.batch_context.get('takeoff_dynamics_traces',{}).get(a.id)
        speed=(runway.takeoff_roll_m+runway.climb_out_m)/(runway.launch_duration_min*60)
        tr=parse(packet,profile(scene,a.type_name,takeoff_speed=speed),'aircraft',[-v for v in cfg['aircraft'][a.type_name]['reference_from_body_center_m']],a.id+'/takeoff')
        if tr:
            takeoff_parsed[a.id]=tr
            poses=plan.takeoff_tracks.get(a.id,())
            if len(poses)!=len(tr.trace.states) or any(not _same(p,tr.pose_at_seconds(t)) for p,t in zip(poses,tr.trace.times_s)):
                issues.append(a.id+': saved takeoff poses differ from document time trace')
            if not _same(chain[-1].poses[-1],tr.pose_at_seconds(0.)):issues.append(a.id+': takeoff snaps away from actual ground endpoint')
            if abs(tr.trace.duration_s-runway.launch_duration_min*60)>EPS:issues.append(a.id+': takeoff job duration changed')
            if any(seg.control.v<0 or abs(seg.control.delta)>EPS for seg in tr.trace.segments):issues.append(a.id+': takeoff must continue straight forward')
            nominal=runway.entry_pose;actual=tr.pose_at_seconds(0.)
            if math.hypot(actual.x-nominal.x,actual.y-nominal.y)>cfg['endpoint_position_tolerance_m']+EPS:issues.append(a.id+': takeoff misses source runway')
            frac=runway.takeoff_roll_m/(runway.takeoff_roll_m+runway.climb_out_m)
            if abs(plan.takeoff_roll_fraction.get(a.id,-1)-frac)>EPS:issues.append(a.id+': airborne boundary changed')
    if issues:
        result={'status':'FAIL','issues':list(dict.fromkeys(issues)),'continuous_aircraft':{'status':'NOT_RUN','issues':['Invalid model/flow trace']}}
    else:
        continuous=_continuous(plan,parsed,mobile_parsed,takeoff_parsed)
        result={'status':continuous['status'],'issues':continuous['issues'],'audit_contract_version':'document-articulated-v1',
            'recovery_gate_min':gate,'all_service_gate_min':service,'launch_order':launch_order,
            'objective_anchor_min':min(a.arrival_time_min for a in scene.fleet),
            'objective_elapsed_min':plan.makespan_min-min(a.arrival_time_min for a in scene.fleet),
            'wing_operations':len(plan.wing_tasks),'document_movement_count':len(parsed),
            'continuous_aircraft':continuous,'mobile_execution':{'status':'PASS','issues':[],'executed_tracks':len(plan.mobile_tracks)}}
    plan._custom_audit_cache=(signature,result)
    return result


def _continuous(plan,parsed,mobile,takeoffs):
    from .mobile_dispatch import mobile_resource_states
    from .custom_solver import joint_contact_allowed
    scene=plan.scenario;cfg=configuration(scene);sim=DeckSimulatorV2(plan);deck=deck_polygon(scene);island=island_polygon(scene);required=scene.clearance_m
    knots={0.,plan.makespan_min}
    for m in plan.movements.values():knots.update((m.start_min,m.end_min))
    for t in plan.mobile_tracks:knots.update((t['startMin'],t['endMin']))
    for w in plan.wing_tasks:knots.update((w.start_min,w.end_min))
    for aid,row in plan.schedule.schedules.items():
        knots.update((row.launch_start_min,row.launch_end_min,row.launch_start_min+(row.launch_end_min-row.launch_start_min)*plan.takeoff_roll_fraction[aid]))
    # Control boundaries are required; numeric knots need not all be materialized
    # because each interval gets a conservative speed/rotation envelope.
    for key,tr in parsed.items():
        start=plan.movements[key].start_min;at=0.
        for segment in tr.trace.segments:knots.add(start+at/60);at+=segment.duration_s
    for i,tr in mobile.items():
        start=plan.mobile_tracks[i]['startMin'];at=0.
        for segment in tr.trace.segments:knots.add(start+at/60);at+=segment.duration_s
    issues=[];checks=0;minimum=math.inf;certified=math.inf;pair_minima={}

    def active_car(rid,t):
        return next(((i,track) for i,track in enumerate(plan.mobile_tracks)
            if str(track['resourceID'])==rid and track['startMin']-1e-12<=t<track['endMin']-1e-12),None)

    @lru_cache(maxsize=32768)
    def bodies(t):
        result={}
        for a in scene.fleet:
            item,_=sim._batch_aircraft_frame(a.id,t)
            if item.x is None:continue
            pose=Pose(item.x,item.y,item.heading_deg);shape=aircraft_polygon(scene.aircraft_type(a.id),pose,form=item.wings)
            moving=next((m for m in plan.movements.values() if m.aircraft_id==a.id and m.start_min<=t<m.end_min),None)
            if row:=plan.schedule.schedules.get(a.id):
                flying=row.launch_start_min<=t<row.launch_end_min
            else:flying=False
            radius=max(math.hypot(x,y) for x,y in scene.aircraft_type(a.id).outline_points('unfolded'))+math.hypot(*cfg['aircraft'][a.type_name]['reference_from_body_center_m'])
            if flying:speed=(scene.runways[0].takeoff_roll_m+scene.runways[0].climb_out_m)/(scene.runways[0].launch_duration_min*60)
            elif moving:
                p=parsed[next(k for k,v in plan.movements.items() if v is moving)].trace.profile
                v=max(p.max_forward_speed_mps,p.max_reverse_speed_mps)
                speed=v+radius*(v/p.L2_m if len(parsed[next(k for k,vv in plan.movements.items() if vv is moving)].trace.initial_state)==6 else v*math.tan(p.max_steer_rad)/p.L1_m)
            else:speed=0.
            result['plane:'+a.id]=(shape,speed,item.state=='climb_out',pose)
        for a in scene.deck_aircraft:
            pose=scene.slot_by_id[a.slot_id].pose
            result['plane:'+a.id]=(aircraft_polygon(scene.aircraft_types[a.type_name],pose,form=a.wings),0.,False,pose)
        for rid,state in mobile_resource_states(plan,t,simulator=sim).items():
            active=active_car(rid,t);speed=0.
            if active:
                p=mobile[active[0]].trace.profile;v=max(p.max_forward_speed_mps,p.max_reverse_speed_mps)
                radius=max(math.hypot(x+cfg['tractor']['body_center_from_rear_axle_m'][0],y+cfg['tractor']['body_center_from_rear_axle_m'][1]) for x,y in cfg['tractor']['outline_points_m'])
                speed=v+radius*v*math.tan(p.max_steer_rad)/p.L1_m
            result['tractor:'+rid]=(tractor_polygon(scene,state['pose']),speed,False,state['pose'])
        return result

    def exempt(left,right,t,duration=0.):
        if not left.startswith('plane:') or not right.startswith('tractor:'):return False
        aid=left[6:];rid=right[8:];active=active_car(rid,t)
        if active is None:return False
        i,track=active
        if track['kind']=='tow':return track.get('aircraftID')==aid
        if track.get('contact_aircraft_id')!=aid or aid not in scene.aircraft_by_id:return False
        a=scene.aircraft_by_id[aid];point=bodies(t)[left][3];q=reference_state(scene,point,a.type_name);state=mobile[i].trace.sample((t-track['startMin'])*60)
        if not joint_contact_allowed(scene,state,q,a.type_name):return False
        if duration<=0:return True
        # An entire interval is exempt only if its aligned front-joint channel
        # inequalities are proved with translational/yaw displacement bounds.
        p=mobile[i].trace.profile;v=max(p.max_forward_speed_mps,p.max_reverse_speed_mps);d=v*duration;w=v*math.tan(p.max_steer_rad)/p.L1_m*duration
        dx,dy=state[0]-q[0],state[1]-q[1];along=dx*math.cos(q[2])+dy*math.sin(q[2]);across=-dx*math.sin(q[2])+dy*math.cos(q[2])
        L2=cfg['aircraft'][a.type_name]['wheelbase_m'];angle=abs(math.atan2(math.sin(state[2]-q[2]),math.cos(state[2]-q[2])))
        contact=cfg['contact_policy']
        return (L2+contact['approach_min_joint_longitudinal_m']+d<=along<=L2+contact['approach_max_joint_longitudinal_m']-d
            and abs(across)+d<=contact['approach_max_lateral_m'] and angle+w<=math.radians(contact['approach_max_heading_error_deg']))

    def interval(left,right,depth=0):
        nonlocal checks,minimum,certified
        checks+=1;end=math.nextafter(right,left);items=bodies(left);names=sorted(items);dt=(right-left)*60;unresolved=[];lower=[]
        for name,(shape,speed,airborne,_) in items.items():
            bound=speed*dt
            if not airborne and not deck.covers(shape.buffer(bound+required*.5)):unresolved.append(name+': continuous body footprint leaves deck')
            if island.distance(shape)<bound+required-EPS:unresolved.append(name+': continuous island clearance')
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if exempt(a,b,left,dt) or exempt(b,a,left,dt):continue
                gap=items[a][0].distance(items[b][0]);value=gap-(items[a][1]+items[b][1])*dt
                if not (exempt(a,b,left) or exempt(b,a,left)):
                    minimum=min(minimum,gap);pair=(a,b)
                    if pair not in pair_minima or gap<pair_minima[pair]['distance_m']:pair_minima[pair]={'aircraft_a':a,'aircraft_b':b,'distance_m':gap,'context':f'document bodies at {left:.8f} min'}
                if value<required-EPS:unresolved.append(a+'/'+b+': continuous body clearance')
                lower.append(value)
        if not unresolved:
            certified=min([certified]+lower);return True
        if depth>=34 or right-left<=1e-11:
            issues.extend(message+f' near {left:.10f}..{right:.10f} min' for message in unresolved[:6]);return False
        mid=(left+right)*.5
        return interval(left,mid,depth+1) and interval(mid,right,depth+1)
    ordered=sorted(t for t in knots if t is not None and 0<=t<=plan.makespan_min)
    # Check exact knots by degenerate intervals too, including new appearances.
    for t in ordered:
        if not interval(t,t):break
    if not issues:
        for a,b in zip(ordered,ordered[1:]):
            if not interval(a,b):break
    return {'status':'FAIL' if issues else 'PASS','issues':list(dict.fromkeys(issues)),
        'sampled_min_separation_m':minimum if math.isfinite(minimum) else None,
        'certified_min_separation_m':certified if not issues and math.isfinite(certified) else None,
        'continuous_intervals_checked':checks,'exact_event_states_checked':len(ordered),'pair_minima':list(pair_minima.values()),
        'tractor_collision_volume':'document rectangle enabled; only own articulated assembly/front-joint contact exempt'}


def audit_custom_frames(plan,dt_min=None):
    from .pipeline import FrameAudit
    result=audit_custom_execution(plan);sim=DeckSimulatorV2(plan);states={k:v.state for k,v in sim.frame_at(plan.makespan_min+1).aircraft.items()}
    c=result.get('continuous_aircraft',{})
    return FrameAudit(c.get('continuous_intervals_checked',0),len(plan.movements),c.get('sampled_min_separation_m'),None,states,tuple(result['issues']))


def custom_clearance_report(plan,required):
    from .clearance import ClearanceReport,PairClearance
    result=audit_custom_execution(plan);c=result.get('continuous_aircraft',{})
    return ClearanceReport(required,None,(),c.get('sampled_min_separation_m'),tuple(PairClearance(**p) for p in c.get('pair_minima',())),
        len(plan.schedule.schedules),c.get('continuous_intervals_checked',0),tuple(result['issues']))


def audit_custom_business(plan):
    from .basedata_audit import audit_support_jobs,audit_site_occupancy,audit_recovery_intervals,audit_site_interference
    batch=audit_custom_execution(plan);jobs=audit_support_jobs(plan);sites=audit_site_occupancy(plan);recovery=audit_recovery_intervals(plan)
    mobile=batch.get('mobile_execution',{'status':'NOT_RUN','issues':batch['issues']})
    status='PASS' if all(x['status']=='PASS' for x in (batch,jobs,sites,recovery,mobile)) else 'FAIL'
    return {'status':status,'jobs':jobs,'sites':sites,'recoveries':recovery,'mobile':mobile,'batch':batch,'site_interference':audit_site_interference(plan)}
