"""Ordered whole-batch recovery, service, towing and departure optimization.

Every aircraft is on deck before original service or wing work starts. Every
service/wing operation finishes before the first departure. Route candidates
are genuine forward Dubins or reversible attached-tow paths, not row labels.
"""
from __future__ import annotations

from .algorithms import algorithm_entry
from .parking_heading import candidates as heading_candidates,policy as heading_policy
from .landing_route import recovery_forward,route_nodes,parking_allowed,reservation_payload

import math
import time
from dataclasses import replace
from typing import Any

from ortools.sat.python import cp_model
from shapely.geometry import Polygon
from shapely.ops import unary_union

from deck_rl.domain import Pose
from .allocator import AircraftSchedule, AllocationResult, TravelOption, schedule_support_tasks
from .allocator import add_instance_resource_constraints, add_task_mutex_constraints, _scaled, _unscaled
from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .mission import MissionPlan, PlanBuildFailure, PlannedMovement, WingTask, _deadline_report
from .path_network import build_taxi_network, build_network_cached, build_takeoff_track, slot_node, runway_node
from .pipeline import ScenarioReport, audit_plan
from .clearance import build_clearance_report

GAP = .02
WING_IDS = {'W_FOLD', 'W_UNFOLD'}


def _settings(scene):
    return scene.metadata.get('batch') or scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('batch', {})


def _sweep(scene, kind, poses, form='unfolded', margin=None):
    """Conservative continuous enclosure of interpolated body silhouettes."""
    shapes = [aircraft_polygon(scene.aircraft_types[kind], p, form=form) for p in poses]
    pieces = list(shapes)
    for a, b, pa, pb in zip(shapes, shapes[1:], poses, poses[1:]):
        angle = abs((pb.heading_deg-pa.heading_deg+180)%360-180)*math.pi/180
        radius = max(math.hypot(x-pa.x,y-pa.y) for x,y in a.exterior.coords)
        deviation = radius*(1-math.cos(min(math.pi,angle)*.5))
        pieces.append(a.union(b).convex_hull.buffer(deviation+1e-7))
    answer=unary_union(pieces)
    return answer.buffer(scene.clearance_m+.1 if margin is None else margin)


def _networks(scene):
    settings=_settings(scene)
    tow_types={name:replace(kind,min_turn_radius_m=float(settings.get('tow_radius_m',3.)),
                           speed_mps=float(settings.get('tow_speed_mps',.75)))
               for name,kind in scene.aircraft_types.items()}
    tow_scene=replace(scene,aircraft_types=tow_types,tow_collision_radius_m=0.)
    taxi={name:build_taxi_network(scene,name,wings='unfolded') for name in scene.aircraft_types}
    tow={name:build_network_cached(tow_scene,name,120.,curve_model='reeds_shepp',
                                   tow_radius_m=0.,wings='unfolded') for name in scene.aircraft_types}
    return taxi,tow


def _launch_order(scene):
    order=_settings(scene).get('launch_order')
    if not order:
        order=[a.id for a in sorted(scene.fleet,key=lambda a:(getattr(a,'launch_order',None) or a.recovery_order,a.id))]
    if len(order)!=len(scene.fleet) or set(order)!=set(scene.aircraft_by_id):
        raise ValueError('batch.launch_order must list every aircraft exactly once')
    return tuple(order)


def _permitted_runways(scene,aid):
    return tuple(r for r in scene.runways if scene.runway_allowed(aid,r.id))


def _tractor_nose(kind,pose):
    offset=kind.outline_length_m*.5;theta=math.radians(pose.heading_deg)
    return Pose(pose.x+offset*math.cos(theta),pose.y+offset*math.sin(theta),pose.heading_deg)


def _recovery_handoff(scene):
    entry=next(p.pose for p in scene.keypoints if p.id=='recovery_entry')
    distance=float(_settings(scene).get('recovery_taxi_straight_m',3.))
    if distance<0:raise ValueError('recovery_taxi_straight_m cannot be negative')
    theta=math.radians(entry.heading_deg)
    return entry,Pose(entry.x+distance*math.cos(theta),entry.y+distance*math.sin(theta),entry.heading_deg)


def _parking_pose(scene,catalog,kind,sid):
    return catalog[kind,sid][0].poses[-1] if catalog else scene.slot_by_id[sid].pose


def _allocation(scene,assignments,rows,travel,started,notes=(),status='feasible'):
    end=max((r.finish_min for r in rows.values()),default=0.)
    return AllocationResult(status,dict(assignments),dict(rows),end,None,None,
        'batch-route-cp',time.perf_counter()-started,dict(travel),notes=tuple(notes),
        launch_assignments={aid:row.launch_slot_id for aid,row in rows.items() if row.launch_slot_id})


def _construct(scene,assignment,taxi,tow,started,*,progress=None,catalog=None,timing=None):
    emit=progress or (lambda _:None)
    arrival=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));launch_order=_launch_order(scene)
    settings=_settings(scene);entry,handoff=_recovery_handoff(scene)
    moves={};rows={};travel={};parked={};wing=[];takeoffs={};fractions={};attachments=[];mobile=[];wing_tie_break=[]
    clock=arrival[0].arrival_time_min;previous_start=None
    base=scene.metadata.get('basedata',{});sites={s['ssitesID']:s for s in base.get('cursite',[])}
    vehicles={str(r['id']):r for r in base.get('moveres',[]) if r['type']=='R015'}
    cars={rid:Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle'))) for rid,r in vehicles.items()}
    car_initial=dict(cars);car_free={rid:0. for rid in cars}
    def dispatch(aid,path,source_pose,earliest,kind,key,source_id,goal_id,runway_id=None):
        nose=_tractor_nose(scene.aircraft_type(aid),source_pose)
        choices=[]
        prescribed=None if timing is None else timing['moves'].get(key)
        for rid,resource in vehicles.items():
            if prescribed and rid!=prescribed['tractor_id']:continue
            speed=float(resource['speed']);distance=math.hypot(nose.x-cars[rid].x,nose.y-cars[rid].y)
            duration=distance/(speed*60)
            # Empty prepositioning can run while another aircraft taxis/services.
            start=car_free[rid];choices.append((max(earliest,start+duration),rid,start,duration))
        start,rid,empty_start,empty_duration=min(choices)
        if prescribed:
            if prescribed['start']+1e-6<start:raise ValueError(f'{key}: CP tractor dispatch is physically too early')
            start=prescribed['start']
        mobile.append({'resourceID':rid,'kind':'empty','aircraftID':None,'startMin':empty_start,
                       'endMin':empty_start+empty_duration,
                       'poses':[[cars[rid].x,cars[rid].y,cars[rid].heading_deg],[nose.x,nose.y,nose.heading_deg]]})
        end=start+path.duration_min if prescribed is None else prescribed['end']
        moves[key]=PlannedMovement(aid,kind,start,end,tuple(path.poses),path.length_m,
            (source_id,goal_id),runway_id,wing_form='unfolded',motion_model='tow_reversible',engine_on=False,tractor_id=rid)
        attachments.append({'resource_id':rid,'aircraft_id':aid,'start_min':start,'end_min':end})
        mobile.append({'resourceID':rid,'kind':'tow','aircraftID':aid,'startMin':start,'endMin':end,
                       'poses':[[(_tractor_nose(scene.aircraft_type(aid),p)).x,
                                 (_tractor_nose(scene.aircraft_type(aid),p)).y,p.heading_deg] for p in path.poses]})
        cars[rid]=_tractor_nose(scene.aircraft_type(aid),path.poses[-1]);car_free[rid]=end
        return start,end
    static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,
                             scene.clearance_m+.1,form=a.wings) for a in scene.deck_aircraft]
    def obstacles(exclude=None):
        return tuple(static+[aircraft_polygon(scene.aircraft_type(aid),pose,scene.clearance_m+.1,form='unfolded')
                             for aid,pose in parked.items() if aid!=exclude])
    def fail(aid,sid,reason,stage):
        allocation=_allocation(scene,assignment,rows,travel,started,status='model_infeasible')
        partial=MissionPlan(scene,allocation,allocation,dict(moves),clock,False,(reason,),0,
                            time.perf_counter()-started,diagnostic_only=True,
                            wing_tasks=tuple(wing),mobile_tracks=mobile,mobile_initial_positions=car_initial,
                            batch_context={'arrival_order':[a.id for a in arrival],
                              'launch_order':list(launch_order),'initial_wings':{a.id:'unfolded' for a in arrival},
                              'physical_waypoints':{'recovery_handoff':[handoff.x,handoff.y,handoff.heading_deg]}})
        return PlanBuildFailure(((aid,sid),),reason,stage,partial)
    if not vehicles:return fail(arrival[0].id,assignment[arrival[0].id],'attached tractor required for reversible recovery','tractor')
    for aircraft in arrival:
        sid=assignment[aircraft.id];slot=scene.slot_by_id[sid]
        parking_pose=_parking_pose(scene,catalog,aircraft.type_name,sid)
        release=max(aircraft.arrival_time_min,clock)
        if previous_start is not None:release=max(release,previous_start+scene.recovery_interval_min)
        if timing is not None:release=timing['recovery'][aircraft.id][0]
        forward=recovery_forward(scene,aircraft.type_name,taxi[aircraft.type_name],handoff,obstacles=obstacles())
        if forward is None:return fail(aircraft.id,sid,f'{aircraft.id}: forward recovery handoff blocked','recovery')
        path=(catalog[aircraft.type_name,sid][0] if catalog else
              tow[aircraft.type_name].plan_between(handoff,parking_pose,obstacles=obstacles()))
        if path is None:return fail(aircraft.id,sid,f'{aircraft.id}: attached unfolded recovery to {sid} blocked','recovery')
        actual_sweep=_sweep(scene,aircraft.type_name,path.poses,margin=0.)
        if any(actual_sweep.intersects(p) for p in obstacles()):
            return fail(aircraft.id,sid,f'{aircraft.id}: continuous unfolded recovery to {sid} blocked','recovery')
        taxi_end=release+forward.duration_min
        moves[f'recovery:{aircraft.id}']=PlannedMovement(aircraft.id,'recovery',release,taxi_end,
            tuple(forward.poses),forward.length_m,(forward.node_ids if route_nodes(scene) else ('recovery_entry','recovery_handoff')),
            wing_form='unfolded',motion_model='taxi_forward',engine_on=True)
        _,end=dispatch(aircraft.id,path,handoff,taxi_end,'recovery_tow',f'recovery_tow:{aircraft.id}',
                       'recovery_handoff',slot_node(sid))
        rows[aircraft.id]=AircraftSchedule(aircraft.id,sid,'',release,end,{}, {},end,None,None,None,None,end)
        travel[aircraft.id]={sid:TravelOption(sid,end-release,0.,'')}
        parked[aircraft.id]=parking_pose;previous_start=release;clock=end+GAP
        emit(f'{aircraft.id}: recovered unfolded by attached tow at {sid}, {end:.3f} min')
    recovery_gate=max(r.recovery_end_min for r in rows.values())
    resources={}
    # Longest original recipe first is a deterministic resource-scheduling hint;
    # CP candidate generation below also has explicit resource calendars.
    for aircraft in sorted(arrival,key=lambda a:(-sum(scene.task_rules.duration(t,a) for t in a.tasks),a.id)):
        aid=aircraft.id;row=rows[aid];tasks=tuple(t for t in aircraft.tasks if t not in WING_IDS)
        work=replace(aircraft,tasks=tasks)
        if timing is None:
            starts,ends,last=schedule_support_tasks(scene,work,recovery_gate,resources,slot_id=row.slot_id)
        else:
            starts={t:timing['tasks'][aid][t][0] for t in tasks}
            ends={t:timing['tasks'][aid][t][1] for t in tasks};last=max(ends.values(),default=recovery_gate)
        required={t for t in aircraft.tasks if t in WING_IDS}
        if required!=WING_IDS:return fail(aid,row.slot_id,'batch requires explicit W_FOLD and W_UNFOLD task instances','wing_tasks')
        instances={str(t['jobID']):str(t['taskID']) for t in scene.metadata['layout_input']['task_instances'][aid]}
        folded_end=recovery_gate+scene.task_rules.duration('W_FOLD',aircraft)
        unfold_start=folded_end
        if timing is not None:
            folded_end=timing['tasks'][aid]['W_FOLD'][1]
            unfold_start=timing['tasks'][aid]['W_UNFOLD'][0]
        # Among schedules with identical completion, retain a visible folded
        # state for 0.5 min. This is a display tie-break, not a source job edge
        # or a minimum dwell constraint; it is used only inside existing slack.
        display_start=folded_end+.5
        if unfold_start<display_start and display_start+scene.task_rules.duration('W_UNFOLD',aircraft)<=last+1e-9:
            unfold_start=display_start;wing_tie_break.append(aid)
        unfolded_end=unfold_start+scene.task_rules.duration('W_UNFOLD',aircraft)
        starts.update(W_FOLD=recovery_gate,W_UNFOLD=unfold_start)
        ends.update(W_FOLD=folded_end,W_UNFOLD=unfolded_end)
        pose=_parking_pose(scene,catalog,aircraft.type_name,row.slot_id)
        wing.extend((WingTask(aid,'fold',recovery_gate,folded_end,pose,'unfolded','folded',task_id=instances['W_FOLD'],job_id='W_FOLD'),
                     WingTask(aid,'unfold',unfold_start,unfolded_end,pose,'folded','unfolded',task_id=instances['W_UNFOLD'],job_id='W_UNFOLD')))
        rows[aid]=replace(row,task_starts=starts,task_ends=ends,support_end_min=max(last,unfolded_end))
    service_gate=max(r.support_end_min for r in rows.values());clock=service_gate
    for aid in launch_order:
        aircraft=scene.aircraft_by_id[aid];row=rows[aid];source=replace(scene.slot_by_id[row.slot_id],pose=_parking_pose(scene,catalog,aircraft.type_name,row.slot_id))
        choices=[]
        for runway in _permitted_runways(scene,aid):
            path=(catalog[aircraft.type_name,row.slot_id][1] if catalog else
                  tow[aircraft.type_name].plan_between(source.pose,runway.entry_pose,obstacles=obstacles(aid)))
            if path is None:continue
            actual_sweep=_sweep(scene,aircraft.type_name,path.poses,margin=0.)
            if any(actual_sweep.intersects(p) for p in obstacles(aid)):continue
            poses,_=build_takeoff_track(runway)
            # Obstacles already carry the required clearance. Applying it to
            # both bodies incorrectly rejects physically separated aircraft.
            takeoff_sweep=_sweep(scene,aircraft.type_name,poses,margin=0.)
            if any(takeoff_sweep.intersects(poly) for poly in obstacles(aid)):continue
            choices.append((path.duration_min,runway.id,path,runway))
        if not choices:return fail(aid,row.slot_id,f'{aid}: attached unfolded towing / takeoff clearance blocked','relocate')
        _,rid_runway,path,runway=min(choices,key=lambda x:x[:2])
        earliest=clock
        if timing is None and aircraft.takeoff_time_min is not None:
            earliest=max(earliest,aircraft.takeoff_time_min-path.duration_min)
        tow_start,tow_end=dispatch(aid,path,source.pose,earliest,'relocate',f'relocate:{aid}',
                                   slot_node(row.slot_id),runway_node(runway.id),runway.id)
        rid=moves[f'relocate:{aid}'].tractor_id
        forward=taxi[aircraft.type_name].plan_launch(runway.entry_pose,runway.entry_pose,runway.heading_deg,
            final_straight_m=scene.launch_final_straight_m,obstacles=obstacles(aid),
            start_id=runway_node(runway.id),goal_id=runway_node(runway.id))
        if forward is None:return fail(aid,row.slot_id,'aligned forward launch entry blocked','launch')
        launch_end=tow_end+forward.duration_min
        moves[f'launch:{aid}']=PlannedMovement(aid,'launch',tow_end,launch_end,tuple(forward.poses),forward.length_m,
            tuple(forward.node_ids),runway.id,wing_form='unfolded',motion_model='taxi_forward',engine_on=True)
        finish=launch_end+runway.launch_duration_min
        rows[aid]=replace(row,runway_id=runway.id,launch_slot_id=runway.id,relocation_start_min=tow_start,
            relocation_end_min=tow_end,launch_move_start_min=tow_end,launch_move_end_min=launch_end,
            launch_start_min=launch_end,launch_end_min=finish,finish_min=finish)
        takeoffs[aid],fractions[aid]=build_takeoff_track(runway)
        del parked[aid];clock=finish+GAP
        emit(f'{aid}: tractor {rid} -> {runway.id}, departed {finish:.3f} min')
    if max(r.finish_min for r in rows.values())>scene.max_time_min:
        return fail(launch_order[-1],assignment[launch_order[-1]],'batch completion exceeds explicit horizon','horizon')
    allocation=_allocation(scene,assignment,rows,travel,started)
    first_arrival=arrival[0].arrival_time_min
    context={'arrival_order':[a.id for a in arrival],'launch_order':list(launch_order),
        'recovery_gate_min':recovery_gate,'service_gate_min':service_gate,
        'initial_wings':{a.id:'unfolded' for a in arrival},'tow_attachments':attachments,
        'ignore_tractor_volume':True,'require_batch_recovery_before_wing_tasks':True,
        'physical_waypoints':{'recovery_handoff':[handoff.x,handoff.y,handoff.heading_deg]},
        'equivalent_schedule_wing_timing':{'reason':'Visible folded state chosen inside existing service slack; no source job predecessor added',
                                         'aircraft_ids':wing_tie_break,'folded_display_min':.5},
        'parking_heading_policy':dict(heading_policy(scene)),'parking_poses':{aid:[p.x,p.y,p.heading_deg] for aid in assignment for p in [_parking_pose(scene,catalog,scene.aircraft_by_id[aid].type_name,assignment[aid])]},
        'objective':'last_launch_end - first_scheduled_arrival','objective_start_min':first_arrival,
        'objective_elapsed_min':allocation.makespan_min-first_arrival}
    if timing is not None:context['optimization']=timing['optimization']
    plan=MissionPlan(scene,allocation,allocation,moves,allocation.makespan_min,True,(),1,
        time.perf_counter()-started,takeoff_tracks=takeoffs,takeoff_roll_fraction=fractions,
        deadlines=_deadline_report(scene,allocation),wing_tasks=tuple(wing),batch_context=context,
        mobile_tracks=mobile,mobile_initial_positions=car_initial)
    if route_nodes(scene):plan.batch_context['landing_route']=reservation_payload(plan)
    return plan


def _catalog_and_assignment(scene,taxi,tow,*,time_limit_seconds,seed,progress):
    """Minimize true whole-flow Cmax in a documented finite route/policy set.

    One validated path is retained per type/site in each direction. Aircraft
    moves are serialized; the configured tractors alternate in a fixed cycle
    and may preposition while other work runs. CP includes their empty travel,
    the unchanged support recipes/resources, both batch gates and launch order.
    This finite search does not claim optimality over every geometric path.
    """
    emit=progress or (lambda _:None)
    entry,handoff=_recovery_handoff(scene);deck=deck_polygon(scene).buffer(-.5*scene.clearance_m)
    island=island_polygon(scene);catalog={};shapes={};ins={};outs={}
    # Current unified reference inputs have one fixed launch entry. Refuse to
    # optimize with a hidden selection of an incompatible runway.
    if len(scene.runways)!=1:raise ValueError('batch route catalog currently requires one explicitly configured runway')
    runway=scene.runways[0];takeoff,_=build_takeoff_track(runway)
    launch_paths={kind:taxi[kind].plan_launch(runway.entry_pose,runway.entry_pose,runway.heading_deg,
                    final_straight_m=scene.launch_final_straight_m) for kind in scene.aircraft_types}
    if any(path is None or path.duration_min>1e-9 for path in launch_paths.values()):
        raise ValueError('batch finite catalog requires a launch entry already aligned with the runway heading')
    static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings)
            for a in scene.deck_aircraft]
    for kind,definition in scene.aircraft_types.items():
        for slot in scene.slots:
            for pose in heading_candidates(scene,slot.pose):
                key=(kind,slot.id);shape=aircraft_polygon(definition,pose,form='transition')
                if not deck.covers(shape) or shape.distance(island)<scene.clearance_m+.1:continue
                cache=getattr(tow[kind],'_batch_incoming_cache',None)
                if cache is None:cache={};tow[kind]._batch_incoming_cache=cache
                cache_key=(handoff,pose,scene.clearance_m)
                if cache_key not in cache:
                    path=tow[kind].plan_between(handoff,pose)
                    cache[cache_key]=(path,_sweep(scene,kind,path.poses) if path is not None else None)
                incoming,sweep_in=cache[cache_key]
                outgoing=tow[kind].plan_between(pose,runway.entry_pose)
                if incoming is None or outgoing is None:continue
                sweep_out=_sweep(scene,kind,outgoing.poses).union(_sweep(scene,kind,takeoff))
                if any(sweep_in.intersects(p) or sweep_out.intersects(p) or shape.distance(p)<scene.clearance_m+.1 for p in static):continue
                if key not in catalog or incoming.duration_min+outgoing.duration_min < sum(p.duration_min for p in catalog[key]):
                    catalog[key]=(incoming,outgoing);shapes[key]=shape;ins[key]=sweep_in;outs[key]=sweep_out
        emit(f'Batch catalog: {kind}, {sum(k[0]==kind for k in catalog)} genuine route pairs')
    fleet=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));depart=[scene.aircraft_by_id[a] for a in _launch_order(scene)]
    taxi_sweeps={kind:_sweep(scene,kind,recovery_forward(scene,kind,taxi[kind],handoff).poses) for kind in scene.aircraft_types}
    options={a.id:[s.id for s in scene.slots if (a.type_name,s.id) in catalog
                   and s.id not in scene.deck_slot_ids and a.type_name in s.supported_types
                   and scene.task_rules.supports(a.tasks,s.id) and scene.runway_allowed(a.id,runway.id)
                   and parking_allowed(scene,a.id,shapes[a.type_name,s.id])] for a in fleet}
    if any(not v for v in options.values()):return catalog,None,None,{'status':'MODEL_INFEASIBLE','reason':'no compatible route pairs for an aircraft'}
    model=cp_model.CpModel();horizon=_scaled(scene.max_time_min)
    x={(a.id,sid):model.NewBoolVar(f'park_{a.id}_{sid}') for a in fleet for sid in options[a.id]}
    for a in fleet:model.AddExactlyOne(x[a.id,sid] for sid in options[a.id])
    prescribed=_settings(scene).get('parking_assignment') or {}
    if prescribed:
        if set(prescribed)!=set(scene.aircraft_by_id):raise ValueError('batch.parking_assignment must cover the exact complete fleet')
        for aid,sid in prescribed.items():
            if (aid,sid) not in x:return catalog,None,None,{'status':'MODEL_INFEASIBLE','reason':f'fixed parking assignment {aid}/{sid} has no compatible route pair'}
            model.Add(x[aid,sid]==1)
    parking_hint=_settings(scene).get('parking_hint') or {}
    for key,var in x.items():
        if key[0] in parking_hint:model.AddHint(var,int(parking_hint[key[0]]==key[1]))
    arrival_rank={a.id:i for i,a in enumerate(fleet)};launch_rank={a.id:i for i,a in enumerate(depart)}
    for i,a in enumerate(fleet):
        for b in fleet[i+1:]:
            for sa in options[a.id]:
                for sb in options[b.id]:
                    ka=(a.type_name,sa);kb=(b.type_name,sb)
                    conflict=(sa==sb or shapes[ka].distance(shapes[kb])<scene.clearance_m+.1
                              or ins[kb].intersects(shapes[ka]) or taxi_sweeps[b.type_name].intersects(shapes[ka]))
                    early,late=(ka,kb) if launch_rank[a.id]<launch_rank[b.id] else (kb,ka)
                    conflict=conflict or outs[early].intersects(shapes[late])
                    if conflict:model.Add(x[a.id,sa]+x[b.id,sb]<=1)
    base=scene.metadata['basedata'];sites={s['ssitesID']:s for s in base['cursite']}
    vehicles={str(r['id']):r for r in base['moveres'] if r['type']=='R015'}
    vehicle_ids=sorted(vehicles)
    if not vehicle_ids:raise ValueError('batch requires at least one configured tractor')
    initial={rid:Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle'))) for rid,r in vehicles.items()}
    def empty_time(rid,left,right):return math.hypot(right.x-left.x,right.y-left.y)/(float(vehicles[rid]['speed'])*60)
    rs={};rt={};re={};car_for={};last_recovery={}
    for index,a in enumerate(fleet):
        aid=a.id;rid=vehicle_ids[index%len(vehicle_ids)];car_for['recovery_tow:'+aid]=rid
        rs[aid]=model.NewIntVar(_scaled(a.arrival_time_min),horizon,'rs_'+aid)
        rt[aid]=model.NewIntVar(0,horizon,'rt_'+aid);re[aid]=model.NewIntVar(0,horizon,'re_'+aid)
        taxi_duration=_scaled(recovery_forward(scene,a.type_name,taxi[a.type_name],handoff).duration_min)
        model.Add(rt[aid]>=rs[aid]+taxi_duration)
        if index:
            previous=fleet[index-1];model.Add(rs[aid]>=re[previous.id]+_scaled(GAP))
            model.Add(rs[aid]>=rs[previous.id]+_scaled(scene.recovery_interval_min))
        else:model.Add(rs[aid]==_scaled(a.arrival_time_min))
        target=_tractor_nose(scene.aircraft_type(aid),handoff)
        if rid in last_recovery:
            previous=last_recovery[rid]
            model.Add(rt[aid]>=re[previous.id]+sum(_scaled(empty_time(rid,_tractor_nose(scene.aircraft_type(previous.id),_parking_pose(scene,catalog,previous.type_name,sid)),target))*x[previous.id,sid] for sid in options[previous.id]))
        else:model.Add(rt[aid]>=_scaled(empty_time(rid,initial[rid],target)))
        model.Add(re[aid]==rt[aid]+sum(_scaled(catalog[a.type_name,sid][0].duration_min)*x[aid,sid] for sid in options[aid]))
        last_recovery[rid]=a
    gate=re[fleet[-1].id];starts={};ends={};calendars={};all_ends=[]
    for a in fleet:
        aid=a.id
        for task in a.tasks:
            starts[aid,task]=model.NewIntVar(0,horizon,'s_'+aid+'_'+task)
            ends[aid,task]=model.NewIntVar(0,horizon,'e_'+aid+'_'+task)
        for task in a.tasks:
            duration=scene.task_rules.duration(task,a)
            model.Add(ends[aid,task]==starts[aid,task]+_scaled(duration));model.Add(starts[aid,task]>=gate)
            for predecessor in scene.task_rules.predecessors(task,a.tasks):model.Add(starts[aid,task]>=ends[aid,predecessor])
            if task not in WING_IDS:
                add_instance_resource_constraints(model,scene,a,task,starts[aid,task],ends[aid,task],duration,
                                                  {sid:x[aid,sid] for sid in options[aid]},calendars)
            all_ends.append(ends[aid,task])
        # Physical state order does not alter the source job predecessor graph.
        model.Add(starts[aid,'W_FOLD']==gate)
        model.Add(starts[aid,'W_UNFOLD']>=ends[aid,'W_FOLD'])
        add_task_mutex_constraints(model,scene,a,starts,ends)
    for rid,intervals in calendars.items():
        capacity=scene.task_rules.capacities.get(rid,1)
        if capacity==1:model.AddNoOverlap(intervals)
        else:model.AddCumulative(intervals,[1]*len(intervals),capacity)
    service_gate=model.NewIntVar(0,horizon,'all_service_done');model.AddMaxEquality(service_gate,all_ends)
    ds={};de={};finish={};last_depart={}
    for index,a in enumerate(depart):
        aid=a.id;rid=vehicle_ids[index%len(vehicle_ids)];car_for['relocate:'+aid]=rid
        ds[aid]=model.NewIntVar(0,horizon,'ds_'+aid);de[aid]=model.NewIntVar(0,horizon,'de_'+aid)
        finish[aid]=model.NewIntVar(0,horizon,'finish_'+aid)
        model.Add(ds[aid]>=service_gate)
        if index:model.Add(ds[aid]>=finish[depart[index-1].id]+_scaled(GAP))
        if rid in last_depart:
            previous=last_depart[rid];origin=_tractor_nose(scene.aircraft_type(previous.id),runway.entry_pose)
            model.Add(ds[aid]>=de[previous.id]+sum(_scaled(empty_time(rid,origin,_tractor_nose(scene.aircraft_type(aid),_parking_pose(scene,catalog,a.type_name,sid))))*x[aid,sid] for sid in options[aid]))
        else:
            previous=last_recovery.get(rid)
            for sid in options[aid]:
                destination=_tractor_nose(scene.aircraft_type(aid),_parking_pose(scene,catalog,a.type_name,sid))
                if previous:
                    for psid in options[previous.id]:
                        origin=_tractor_nose(scene.aircraft_type(previous.id),_parking_pose(scene,catalog,previous.type_name,psid))
                        model.Add(ds[aid]>=re[previous.id]+_scaled(empty_time(rid,origin,destination))).OnlyEnforceIf([x[aid,sid],x[previous.id,psid]])
                else:model.Add(ds[aid]>=_scaled(empty_time(rid,initial[rid],destination))).OnlyEnforceIf(x[aid,sid])
        model.Add(de[aid]==ds[aid]+sum(_scaled(catalog[a.type_name,sid][1].duration_min)*x[aid,sid] for sid in options[aid]))
        model.Add(finish[aid]==de[aid]+_scaled(runway.launch_duration_min))
        if a.takeoff_time_min is not None:model.Add(de[aid]>=_scaled(a.takeoff_time_min))
        last_depart[rid]=a
    # Keep a feasible route-distance incumbent and optimize the requested
    # whole-process completion objective as a separate, explicit second solve.
    model.Minimize(sum(_scaled(catalog[a.type_name,sid][0].duration_min+catalog[a.type_name,sid][1].duration_min)*x[a.id,sid] for a in fleet for sid in options[a.id]))
    warm=cp_model.CpSolver();warm.parameters.max_time_in_seconds=max(1.,min(10.,time_limit_seconds*.2))
    warm.parameters.random_seed=seed;warm.parameters.num_search_workers=4
    warm_status=warm.Solve(model);warm_assignment=None
    if warm_status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        warm_assignment={a.id:next(sid for sid in options[a.id] if warm.Value(x[a.id,sid])) for a in fleet}
        model.ClearHints()
        for key,var in x.items():model.AddHint(var,warm.Value(var))
    model.Minimize(finish[depart[-1].id])
    solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=max(1.,time_limit_seconds)
    solver.parameters.random_seed=seed;solver.parameters.num_search_workers=4
    status=solver.Solve(model)
    info={'status':solver.StatusName(status),'seed':seed,'time_limit_seconds':time_limit_seconds,
          'scope':'One real route per type/site/direction; serialized aircraft moves with off-deck waiting after scheduled arrival releases; fixed cyclic tractor policy; original support resources and job graph; 0.01 min conservative durations',
          'objective':'last_launch_end - first_scheduled_arrival','anchor_min':fleet[0].arrival_time_min,
          'route_pairs':len(catalog),'candidate_assignment_variables':len(x),
          'wall_seconds':solver.WallTime(),'grid_objective_bound_min':solver.BestObjectiveBound()/100.-fleet[0].arrival_time_min,
          'grid_quantum_min':.01,'warm_start_status':warm.StatusName(warm_status)}
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return catalog,warm_assignment,None,info
    assignment={a.id:next(sid for sid in options[a.id] if solver.Value(x[a.id,sid])) for a in fleet}
    info['objective_elapsed_min']=_unscaled(solver.Value(finish[depart[-1].id]))-fleet[0].arrival_time_min
    timing={'recovery':{a.id:(_unscaled(solver.Value(rs[a.id])),_unscaled(solver.Value(rt[a.id])),_unscaled(solver.Value(re[a.id]))) for a in fleet},
            'tasks':{a.id:{t:(_unscaled(solver.Value(starts[a.id,t])),_unscaled(solver.Value(ends[a.id,t]))) for t in a.tasks} for a in fleet},
            'moves':{},'optimization':info,'incumbent_assignment':warm_assignment}
    for a in fleet:timing['moves']['recovery_tow:'+a.id]={'tractor_id':car_for['recovery_tow:'+a.id],'start':_unscaled(solver.Value(rt[a.id])),'end':_unscaled(solver.Value(re[a.id]))}
    for a in depart:timing['moves']['relocate:'+a.id]={'tractor_id':car_for['relocate:'+a.id],'start':_unscaled(solver.Value(ds[a.id])),'end':_unscaled(solver.Value(de[a.id]))}
    return catalog,assignment,timing,info


def _solve_batch_for_runway(scene, *, scenario_path='<memory>', time_limit_seconds=60.,seed=7,progress=None,algorithm: str='batch_cmax_cp',networks=None):
    started=time.perf_counter();emit=progress or (lambda _:None)
    emit('Batch: building distinct forward-taxi / reversible-attached-tow geometry')
    taxi,tow=networks or _networks(scene)
    catalog,assignment,timing,optimization=_catalog_and_assignment(scene,taxi,tow,
        time_limit_seconds=time_limit_seconds,seed=seed,progress=emit)
    if assignment is None:
        empty=_allocation(scene,{}, {},{},started,status='model_infeasible')
        reason=f"Batch route/schedule search returned {optimization['status']}"
        first=min(scene.fleet,key=lambda a:(a.recovery_order,a.id))
        partial=MissionPlan(scene,empty,empty,{},first.arrival_time_min,False,(reason,),0,
            time.perf_counter()-started,diagnostic_only=True,
            batch_context={'arrival_order':[a.id for a in sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id))],
                           'launch_order':list(_launch_order(scene)),
                           'initial_wings':{a.id:'unfolded' for a in scene.fleet},'optimization':optimization})
        failure=PlanBuildFailure((),reason,'allocation',partial)
        return ScenarioReport(str(scenario_path),scene,empty,partial,failure,None,None,(),1,time.perf_counter()-started,notes=(reason,))
    emit(f"Batch Cmax CP: {optimization['status']}, grid elapsed objective {optimization.get('objective_elapsed_min')} min; grid bound {optimization.get('grid_objective_bound_min')} min")
    plan=_construct(scene,assignment,taxi,tow,started,progress=emit,catalog=catalog,timing=timing)
    if isinstance(plan,PlanBuildFailure):
        allocation=plan.partial_plan.allocation
        return ScenarioReport(str(scenario_path),scene,allocation,plan.partial_plan,plan,None,None,
            plan.forbidden,1,time.perf_counter()-started,notes=(plan.reason,))
    candidates=[('grid_cmax_cp' if timing else 'route_distance_fallback',plan)]
    seen=set()
    for label,choice in [('cmax_assignment_exact_dispatch',assignment),('route_distance_incumbent',(timing or {}).get('incumbent_assignment'))]:
        if not choice:continue
        signature=tuple(sorted(choice.items()))
        if signature in seen:continue
        seen.add(signature)
        exact=_construct(scene,choice,taxi,tow,started,progress=None,catalog=catalog)
        if not isinstance(exact,PlanBuildFailure):candidates.append((label,exact))
    anchor=min(scene.fleet,key=lambda a:(a.recovery_order,a.id)).arrival_time_min
    comparison=[{'candidate':label,'makespan_min':candidate.makespan_min,'audit_status':'NOT_RUN',
                 'objective_elapsed_min':candidate.makespan_min-anchor}
                for label,candidate in candidates]
    candidates.sort(key=lambda item:item[1].makespan_min)
    rejected=[]
    for label,candidate in candidates:
        emit(f'Batch: audit {label}, actual Cmax {candidate.makespan_min:.9f} min')
        candidate.batch_context['optimization']={**optimization,'candidates':comparison,'selected_candidate':label,
            'selected_actual_objective_elapsed_min':candidate.batch_context['objective_elapsed_min'],
            'grid_bound_scope':'The bound applies only to the conservative 0.01 min CP grid model, not the continuous refined candidates.'}
        checked=audit_plan(scene,candidate,dt_min=scene.dt_min);clear=build_clearance_report(scene,candidate)
        for entry in comparison:
            if entry['candidate']==label:entry['audit_status']='PASS' if checked.ok and clear.ok else 'FAIL'
        if checked.ok and clear.ok:
            plan,audit,clearance=candidate,checked,clear
            break
        rejected.append((candidate,checked,clear))
    else:
        plan,audit,clearance=rejected[0]
    return ScenarioReport(str(scenario_path),scene,plan.allocation,plan,None,audit,clearance,(),1,
        time.perf_counter()-started,notes=(optimization['scope'],f"Finite-catalog Cmax CP {optimization['status']}; no claim of global geometric optimality."),deadlines=plan.deadlines)


@algorithm_entry('batch_cmax_cp')
def solve_batch_scenario(scene,*,scenario_path='<memory>',time_limit_seconds=60.,seed=7,progress=None,algorithm='batch_cmax_cp'):
    """Search common-runway alternatives explicitly within this algorithm."""
    started=time.perf_counter()
    if len(scene.runways)==1:
        return _solve_batch_for_runway(scene,scenario_path=scenario_path,time_limit_seconds=time_limit_seconds,seed=seed,progress=progress)
    networks=_networks(scene);reports=[];summary=[]
    for runway in scene.runways:
        if not all(scene.runway_allowed(a.id,runway.id) for a in scene.fleet):continue
        if progress:progress(f'路径目录：评估共同起飞位 {runway.id}')
        sub=replace(scene,runways=(runway,))
        report=_solve_batch_for_runway(sub,scenario_path=scenario_path,time_limit_seconds=max(1.,time_limit_seconds/max(1,len(scene.runways))),seed=seed,progress=progress,networks=networks)
        reports.append(report);summary.append(dict(runway_id=runway.id,feasible=report.feasible,makespan_min=report.makespan_min))
    if not reports:raise ValueError('当前路径目录策略需要一个全批均允许使用的起飞位；未实现逐机混合起飞位联合分配')
    good=[r for r in reports if r.feasible]
    chosen=min(good,key=lambda r:r.makespan_min) if good else max(reports,key=lambda r:len(r.plan.movements) if r.plan else 0)
    if chosen.plan:chosen.plan.batch_context['runway_search']=dict(policy='one common runway per candidate batch; no mixed-runway global optimality claim',candidates=summary)
    chosen.wall_seconds=time.perf_counter()-started
    chosen.notes=tuple(getattr(chosen,'notes',()))+('Explicit common-runway alternatives; finite parking-heading catalog, not continuous-angle or mixed-runway global optimization.',)
    return chosen
