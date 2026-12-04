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
from .batch_visits import HOP, SupportVisits, empty_budget
from .recovery_parking import has_free_recovery_sites, is_free_recovery_site, recovery_boundary_x, recovery_parking_allowed, uses_support_visits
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
from .path_network import PathNetwork, build_taxi_network, build_network_cached, build_takeoff_track, slot_node, runway_node
from .pipeline import ScenarioReport, audit_plan
from .clearance import build_clearance_report

GAP = .02
WING_IDS = {'W_FOLD', 'W_UNFOLD'}


def _settings(scene):
    return scene.metadata.get('batch') or scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('batch', {})


class _SweepCache:
    """Geometry-only prefix and segment reuse, bound to exact body and poses."""
    def __init__(self, stats):
        self.paths = {}
        self.segments = {}
        self.stats = stats


def _sweep(scene, kind, poses, form='unfolded', margin=None, *, _shapes=None, _cache=None):
    """Conservative continuous enclosure of interpolated body silhouettes."""
    if _shapes is not None and len(_shapes) != len(poses):
        raise ValueError(f'_shapes must contain one footprint per pose (got {len(_shapes)} for {len(poses)} poses)')
    shapes = ([aircraft_polygon(scene.aircraft_types[kind], p, form=form) for p in poses]
              if _shapes is None else _shapes)
    prefix_length = 0
    prefix = None
    definition = scene.aircraft_types[kind]
    pose_tuple = tuple(poses)
    if _cache is not None:
        for length in range(len(poses), 1, -1):
            prefix = _cache.paths.get((definition, form, pose_tuple[:length]))
            if prefix is not None:
                prefix_length = length
                _cache.stats['sweep_prefix_hits'] += 1
                break
    pieces = list(shapes[prefix_length:])
    if prefix is not None:
        pieces.append(prefix)
    first = max(0, prefix_length - 1)
    for a, b, pa, pb in zip(shapes[first:], shapes[first+1:], poses[first:], poses[first+1:]):
        key = definition, form, pa, pb
        piece = _cache.segments.get(key) if _cache is not None else None
        if piece is None:
            angle = abs((pb.heading_deg-pa.heading_deg+180)%360-180)*math.pi/180
            radius = max(math.hypot(x-pa.x,y-pa.y) for x,y in a.exterior.coords)
            deviation = radius*(1-math.cos(min(math.pi,angle)*.5))
            piece = a.union(b).convex_hull.buffer(deviation+1e-7)
            if _cache is not None:
                if len(_cache.segments) >= 4096:
                    _cache.segments.clear()
                _cache.segments[key] = piece
                _cache.stats['sweep_segment_misses'] += 1
        elif _cache is not None:
            _cache.stats['sweep_segment_hits'] += 1
        pieces.append(piece)
    answer=unary_union(pieces)
    if _cache is not None:
        if len(_cache.paths) >= 128:
            _cache.paths.clear()
        _cache.paths[definition, form, pose_tuple] = answer
    return answer.buffer(scene.clearance_m+.1 if margin is None else margin)


def _tow_networks(scene, *, with_edges=True):
    """Use identical tow geometry/nodes while optionally skipping graph edges."""
    settings=_settings(scene)
    tow_types={name:replace(kind,min_turn_radius_m=float(settings.get('tow_radius_m',3.)),
                           speed_mps=float(settings.get('tow_speed_mps',.75)))
               for name,kind in scene.aircraft_types.items()}
    tow_scene=replace(scene,aircraft_types=tow_types,tow_collision_radius_m=0.)
    if with_edges:
        return {name:build_network_cached(tow_scene,name,120.,curve_model='reeds_shepp',
                                         tow_radius_m=0.,wings='unfolded') for name in scene.aircraft_types}
    return {name:PathNetwork(tow_scene,tow_types[name],max_edge_m=120.,curve_model='reeds_shepp',
                            tow_radius_m=0.,wings='unfolded',build_edges=False)
            for name in scene.aircraft_types}


def _networks(scene, *, with_edges=True):
    if not with_edges:
        return ({name:PathNetwork(scene,kind,curve_model='dubins',wings='unfolded',build_edges=False)
                 for name,kind in scene.aircraft_types.items()},_tow_networks(scene,with_edges=False))
    taxi={name:build_taxi_network(scene,name,wings='unfolded') for name in scene.aircraft_types}
    return taxi,_tow_networks(scene)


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


def _allocation(scene,assignments,rows,travel,started,notes=(),status='feasible',solver_name='batch-route-cp'):
    end=max((r.finish_min for r in rows.values()),default=0.)
    return AllocationResult(status,dict(assignments),dict(rows),end,None,None,
        solver_name,time.perf_counter()-started,dict(travel),notes=tuple(notes),
        launch_assignments={aid:row.launch_slot_id for aid,row in rows.items() if row.launch_slot_id})


def _construct(scene,assignment,taxi,tow,started,*,progress=None,catalog=None,timing=None,runway_assignment=None,
               support_actions=(),service_policy=None,solver_name='batch-route-cp'):
    emit=progress or (lambda _:None)
    arrival=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));launch_order=_launch_order(scene)
    settings=_settings(scene);entry,handoff=_recovery_handoff(scene)
    declared_intervals=(scene.metadata.get('layout_input', {}).get('stage_intervals_min', {}))
    transport_interval=float(declared_intervals.get('transport', 0.))
    departure_interval=float(declared_intervals.get('departure', 0.))
    moves={};rows={};travel={};parked={};wing=[];takeoffs={};fractions={};attachments=[];mobile=[]
    clock=arrival[0].arrival_time_min;previous_start=None
    base=scene.metadata.get('basedata',{});sites={s['ssitesID']:s for s in base.get('cursite',[])}
    vehicles={str(r['id']):r for r in base.get('moveres',[]) if r['type']=='R015'}
    cars={rid:Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle'))) for rid,r in vehicles.items()}
    car_initial=dict(cars);car_free={rid:0. for rid in cars}
    def dispatch(aid,path,source_pose,earliest,kind,key,source_id,goal_id,runway_id=None,wing_form='unfolded'):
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
            (source_id,goal_id),runway_id,wing_form=wing_form,motion_model='tow_reversible',engine_on=False,tractor_id=rid)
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
        allocation=_allocation(scene,assignment,rows,travel,started,status='model_infeasible',solver_name=solver_name)
        partial=MissionPlan(scene,allocation,allocation,dict(moves),clock,False,(reason,),0,
                            time.perf_counter()-started,diagnostic_only=True,
                            wing_tasks=tuple(wing),mobile_tracks=mobile,mobile_initial_positions=car_initial,
                            batch_context={'arrival_order':[a.id for a in arrival],
                              'launch_order':list(launch_order),'initial_wings':{a.id:'unfolded' for a in arrival},
                              'recovery_parking_min_x_m':recovery_boundary_x(scene),
                              'physical_waypoints':{'recovery_handoff':[handoff.x,handoff.y,handoff.heading_deg]}})
        return PlanBuildFailure(((aid,sid),),reason,stage,partial)
    if not vehicles:return fail(arrival[0].id,assignment[arrival[0].id],'attached tractor required for reversible recovery','tractor')
    for aircraft in arrival:
        sid=assignment[aircraft.id];slot=scene.slot_by_id[sid]
        parking_pose=_parking_pose(scene,catalog,aircraft.type_name,sid)
        if not recovery_parking_allowed(scene,parking_pose,free=is_free_recovery_site(slot)):
            return fail(aircraft.id,sid,'recovery parking is left of recovery_entry','recovery')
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
        parked[aircraft.id]=parking_pose;previous_start=release;clock=end+GAP+transport_interval
        emit(f'{aircraft.id}: recovered unfolded by attached tow at {sid}, {end:.3f} min')
    recovery_gate=max(r.recovery_end_min for r in rows.values())
    final_sites=dict(assignment)
    visit_locations=(timing or {}).get('visit_locations',{})
    def route_catalog(aid):
        return (timing or {}).get('visit_catalogs',{}).get(aid,catalog)
    hops = (timing or {}).get('support_hops',support_actions)
    service_start = recovery_gate
    for index,(aid,left,right,planned_start,_,path) in enumerate(hops):
        if final_sites[aid]!=left or any(_sweep(scene,scene.aircraft_by_id[aid].type_name,path.poses,margin=0.).intersects(p)
                                        for p in obstacles(aid)):
            return fail(aid,left,'scheduled support transfer is physically blocked','support_transfer')
        earliest=service_start if timing is None else max(recovery_gate, float(planned_start))
        task_times = (timing or {}).get('tasks', {})
        fold_end = task_times.get(aid, {}).get('W_FOLD', (math.inf, math.inf))[1]
        unfold_start = task_times.get(aid, {}).get('W_UNFOLD', (math.inf, math.inf))[0]
        wing_form = 'folded' if fold_end <= earliest + 1e-6 < unfold_start else 'unfolded'
        _,end=dispatch(aid,path,path.poses[0],earliest,
                       HOP,f'{HOP}:{index}',slot_node(left),slot_node(right),wing_form=wing_form)
        service_start=max(service_start,end+GAP+transport_interval)
        parked[aid]=path.poses[-1]
        final_sites[aid]=right
    resources={}
    learned_tasks, learned_resources = {}, {}
    if service_policy is not None:
        learned_tasks, learned_resources = service_policy(final_sites, service_start)
        visit_locations={a.id:{task:final_sites[a.id] for task in a.tasks} for a in arrival}
    # Longest original recipe first is a deterministic resource-scheduling hint;
    # CP candidate generation below also has explicit resource calendars.
    for aircraft in sorted(arrival,key=lambda a:(-sum(scene.task_rules.duration(t,a) for t in a.tasks),a.id)):
        aid=aircraft.id;row=rows[aid];tasks=tuple(t for t in aircraft.tasks if t not in WING_IDS)
        work=replace(aircraft,tasks=tasks)
        task_times = (timing or {}).get('tasks', learned_tasks)
        if not task_times:
            starts,ends,last=schedule_support_tasks(scene,work,recovery_gate,resources,slot_id=row.slot_id)
        else:
            starts={t:task_times[aid][t][0] for t in tasks}
            ends={t:task_times[aid][t][1] for t in tasks};last=max(ends.values(),default=recovery_gate)
        required={t for t in aircraft.tasks if t in WING_IDS}
        if required!=WING_IDS:return fail(aid,row.slot_id,'batch requires explicit W_FOLD and W_UNFOLD task instances','wing_tasks')
        instances={str(t['jobID']):str(t['taskID']) for t in scene.metadata['layout_input']['task_instances'][aid]}
        fold_start=task_times[aid]['W_FOLD'][0] if task_times else recovery_gate
        folded_end=fold_start+scene.task_rules.duration('W_FOLD',aircraft)
        unfold_start=folded_end
        if task_times:
            unfold_start=task_times[aid]['W_UNFOLD'][0]
        unfolded_end=unfold_start+scene.task_rules.duration('W_UNFOLD',aircraft)
        starts.update(W_FOLD=fold_start,W_UNFOLD=unfold_start)
        ends.update(W_FOLD=folded_end,W_UNFOLD=unfolded_end)
        wing_site=visit_locations.get(aid,{}).get('W_FOLD',row.slot_id)
        pose=_parking_pose(scene,route_catalog(aid),aircraft.type_name,wing_site)
        wing.extend((WingTask(aid,'fold',fold_start,folded_end,pose,'unfolded','folded',task_id=instances['W_FOLD'],job_id='W_FOLD'),
                     WingTask(aid,'unfold',unfold_start,unfolded_end,pose,'folded','unfolded',task_id=instances['W_UNFOLD'],job_id='W_UNFOLD')))
        rows[aid]=replace(row,task_starts=starts,task_ends=ends,support_end_min=max(last,unfolded_end))
    service_gate=max(r.support_end_min for r in rows.values());clock=service_gate
    for aid in launch_order:
        aircraft=scene.aircraft_by_id[aid];row=rows[aid];final_site=final_sites[aid]
        final_catalog=route_catalog(aid)
        source=replace(scene.slot_by_id[final_site],pose=_parking_pose(scene,final_catalog,aircraft.type_name,final_site))
        choices=[]
        for runway in _permitted_runways(scene,aid):
            if runway_assignment is not None and runway.id!=runway_assignment[aid]:continue
            path=(final_catalog[aircraft.type_name,final_site][1] if final_catalog else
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
                                   slot_node(final_site),runway_node(runway.id),runway.id)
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
        del parked[aid];clock=finish+GAP+departure_interval
        emit(f'{aid}: tractor {rid} -> {runway.id}, departed {finish:.3f} min')
    if max(r.finish_min for r in rows.values())>scene.max_time_min:
        return fail(launch_order[-1],assignment[launch_order[-1]],'batch completion exceeds explicit horizon','horizon')
    allocation=_allocation(scene,assignment,rows,travel,started,solver_name=solver_name)
    first_arrival=arrival[0].arrival_time_min
    context={'arrival_order':[a.id for a in arrival],'launch_order':list(launch_order),
        'recovery_parking_min_x_m':recovery_boundary_x(scene),
        'recovery_gate_min':recovery_gate,'service_gate_min':service_gate,
        'initial_wings':{a.id:'unfolded' for a in arrival},'tow_attachments':attachments,
        'ignore_tractor_volume':True,'require_batch_recovery_before_wing_tasks':True,
        'physical_waypoints':{'recovery_handoff':[handoff.x,handoff.y,handoff.heading_deg]},
        'stage_intervals_min':{'transport':transport_interval,'departure':departure_interval},
        'parking_heading_policy':dict(heading_policy(scene)),'parking_poses':{aid:[p.x,p.y,p.heading_deg] for aid in assignment for p in [_parking_pose(scene,catalog,scene.aircraft_by_id[aid].type_name,assignment[aid])]},
        'objective':'last_launch_end - first_scheduled_arrival','objective_start_min':first_arrival,
        'objective_elapsed_min':allocation.makespan_min-first_arrival}
    if timing is not None:
        context['optimization']=timing['optimization']
        context['support_resource_assignments']=timing['support_resources']
        if solver_name == 'batch_cmax_cp':
            context['cp_support_resources']=timing['support_resources']
    if service_policy is not None:
        context['support_resource_assignments']=learned_resources
    if visit_locations:
        context['support_task_sites']=visit_locations
    plan=MissionPlan(scene,allocation,allocation,moves,allocation.makespan_min,True,(),1,
        time.perf_counter()-started,takeoff_tracks=takeoffs,takeoff_roll_fraction=fractions,
        deadlines=_deadline_report(scene,allocation),wing_tasks=tuple(wing),batch_context=context,
        mobile_tracks=mobile,mobile_initial_positions=car_initial)
    if route_nodes(scene):plan.batch_context['landing_route']=reservation_payload(plan)
    return plan


def _route_catalog(scene,taxi,tow,*,progress=None):
    """Build physical candidates without assigning them or calling a solver."""
    emit=progress or (lambda _:None)
    entry,handoff=_recovery_handoff(scene);deck=deck_polygon(scene).buffer(-.5*scene.clearance_m)
    island=island_polygon(scene);catalog={};shapes={};ins={};outs={}
    runways={r.id:r for r in scene.runways}
    multi=uses_support_visits(scene)
    heading_limit=int(_settings(scene).get('fixed_heading_alternatives',1))
    static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings)
            for a in scene.deck_aircraft]
    for kind,definition in scene.aircraft_types.items():
        runway_sweeps={}
        for rid,runway in runways.items():
            if not any(a.type_name==kind and scene.runway_allowed(a.id,rid) for a in scene.fleet):continue
            launch=taxi[kind].plan_launch(runway.entry_pose,runway.entry_pose,runway.heading_deg,
                                          final_straight_m=scene.launch_final_straight_m)
            if launch is None or launch.duration_min>1e-9:continue
            ground,_=build_takeoff_track(replace(runway,climb_out_m=0.))
            ground_sweep=_sweep(scene,kind,ground,margin=0.)
            if not deck.covers(ground_sweep) or ground_sweep.distance(island)<scene.clearance_m:continue
            takeoff,_=build_takeoff_track(runway)
            runway_sweeps[rid]=_sweep(scene,kind,takeoff)
        for slot in scene.slots:
            if kind not in slot.supported_types or slot.id in scene.deck_slot_ids:continue
            if not multi and not recovery_parking_allowed(scene,slot.pose):continue
            heading_routes={}
            for pose in (slot.pose,) if is_free_recovery_site(slot) else heading_candidates(scene,slot.pose):
                shape=aircraft_polygon(definition,pose,form='transition')
                if not deck.covers(shape) or shape.distance(island)<scene.clearance_m+.1:continue
                if any(shape.distance(p)<scene.clearance_m+.1 for p in static):continue
                incoming=tow[kind].plan_between(handoff,pose)
                if incoming is None:continue
                sweep_in=_sweep(scene,kind,incoming.poses)
                if any(sweep_in.intersects(p) for p in static):continue
                for rid,takeoff_sweep in runway_sweeps.items():
                    outgoing=tow[kind].plan_between(pose,runways[rid].entry_pose)
                    if outgoing is None:continue
                    cost=incoming.duration_min+outgoing.duration_min
                    alternatives=heading_routes.setdefault(rid,[])
                    if len(alternatives)>=heading_limit and cost>=alternatives[-1][0]:continue
                    sweep_out=_sweep(scene,kind,outgoing.poses).union(takeoff_sweep)
                    if any(sweep_out.intersects(p) for p in static):continue
                    alternatives.append((cost,incoming,outgoing,shape,sweep_in,sweep_out))
                    alternatives.sort(key=lambda item:item[0])
                    del alternatives[heading_limit:]
            for rid,alternatives in heading_routes.items():
                for index,(_,incoming,outgoing,shape,sweep_in,sweep_out) in enumerate(alternatives):
                    key=(kind,slot.id,rid) if heading_limit==1 else (kind,slot.id,rid,index)
                    catalog[key]=(incoming,outgoing);shapes[key]=shape;ins[key]=sweep_in;outs[key]=sweep_out
        emit(f'Batch catalog: {kind}, {sum(k[0]==kind for k in catalog)} parking/runway route pairs')
    return catalog,shapes,ins,outs,static


def _reference_seed_model(model,scene,catalog,options,first,final,reference):
    """Restrict only a temporary CP warm-start solve to verified route endpoints."""
    if reference is None or reference.diagnostic_only:
        return None
    source = scene.metadata.get('layout_input',{}).get('source_sha256')
    if not source or source != reference.scenario.metadata.get('layout_input',{}).get('source_sha256'):
        raise ValueError('CP warm reference must use exactly the same source input')
    from .batch_audit import _same_pose
    clone = model.Clone()
    for aid, keys in options.items():
        row = reference.schedule.schedules.get(aid)
        arrival = reference.movement(aid,'recovery_tow')
        departure = reference.movement(aid,'relocate')
        if row is None or arrival is None or departure is None or not arrival.poses or not departure.poses:
            return None
        incoming = [first[aid,key] for key in keys if key[1]==row.slot_id and key[2]==row.runway_id
                    and _same_pose(catalog[key][0].poses[-1],arrival.poses[-1])]
        outgoing = [final[aid][key] for key in keys if departure.node_ids and slot_node(key[1])==departure.node_ids[0]
                    and key[2]==row.runway_id and _same_pose(catalog[key][0].poses[-1],departure.poses[0])]
        if not incoming or not outgoing:
            return None
        clone.AddExactlyOne(incoming)
        clone.AddExactlyOne(outgoing)
    return clone


def _catalog_and_assignment(scene,taxi,tow,*,time_limit_seconds,seed,progress,warm_reference=None):
    """Minimize whole-flow Cmax within the finite physical route catalogue."""
    emit=progress or (lambda _:None)
    _,handoff=_recovery_handoff(scene)
    runways={r.id:r for r in scene.runways}
    free_recovery=has_free_recovery_sites(scene)
    multi=uses_support_visits(scene)
    multi_service=_settings(scene).get('multi_site_support',False)
    heading_limit=int(_settings(scene).get('fixed_heading_alternatives',1))
    catalog,shapes,ins,outs,static=_route_catalog(scene,taxi,tow,progress=emit)
    fleet=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));depart=[scene.aircraft_by_id[a] for a in _launch_order(scene)]
    taxi_sweeps={kind:_sweep(scene,kind,recovery_forward(scene,kind,taxi[kind],handoff).poses) for kind in scene.aircraft_types}
    options={a.id:[key for key in catalog if key[0]==a.type_name
                   and ((free_recovery and is_free_recovery_site(scene.slot_by_id[key[1]]))
                        or ('support_slot' in scene.slot_by_id[key[1]].roles if multi_service
                            else scene.task_rules.supports(a.tasks,key[1])))
                   and scene.runway_allowed(a.id,key[2])
                   and (multi or (recovery_parking_allowed(scene,catalog[key][0].poses[-1])
                                  and parking_allowed(scene,a.id,shapes[key])))] for a in fleet}
    if any(not v for v in options.values()):return catalog,None,None,{'status':'MODEL_INFEASIBLE','reason':'no compatible route pairs for an aircraft'}
    model=cp_model.CpModel();horizon=_scaled(scene.max_time_min)
    x={(a.id,key):model.NewBoolVar(f'route_{a.id}_{"_".join(map(str,key[1:]))}') for a in fleet for key in options[a.id]}
    parking={};launch_site={}
    for a in fleet:
        aid=a.id
        model.AddExactlyOne(x[aid,key] for key in options[aid])
        if multi:
            for key in options[aid]:
                if (not recovery_parking_allowed(scene,catalog[key][0].poses[-1])
                        or not parking_allowed(scene,aid,shapes[key])):
                    model.Add(x[aid,key]==0)
        for index,groups in ((1,parking),(2,launch_site)):
            groups[aid]={}
            for value in dict.fromkeys(key[index] for key in options[aid]):
                literals=[x[aid,key] for key in options[aid] if key[index]==value]
                var=literals[0] if len(literals)==1 else model.NewBoolVar(f'group_{index}_{aid}_{value}')
                if len(literals)>1:model.Add(var==sum(literals))
                groups[aid][value]=var
    prescribed=_settings(scene).get('parking_assignment') or {}
    if heading_limit>1:
        for slot_id in {site for groups in parking.values() for site in groups}:
            model.AddAtMostOne(groups[slot_id] for groups in parking.values() if slot_id in groups)
    if prescribed:
        if set(prescribed)!=set(scene.aircraft_by_id):raise ValueError('batch.parking_assignment must cover the exact complete fleet')
        for aid,sid in prescribed.items():
            if sid not in parking[aid]:return catalog,None,None,{'status':'MODEL_INFEASIBLE','reason':f'fixed parking assignment {aid}/{sid} has no compatible route pair'}
            model.Add(parking[aid][sid]==1)
    parking_hint=_settings(scene).get('parking_hint') or {}
    for aid,hint in parking_hint.items():
        for sid,var in parking.get(aid,{}).items():model.AddHint(var,int(sid==hint))
    launch_rank={a.id:i for i,a in enumerate(depart)}
    conflicts={};departure_cuts=[]
    for i,a in enumerate(fleet):
        for b in fleet[i+1:]:
            a_first=launch_rank[a.id]<launch_rank[b.id]
            for ka in options[a.id]:
                forbidden=[]
                departure_forbidden=[]
                for kb in options[b.id]:
                    signature=(ka,kb,a_first)
                    if signature not in conflicts:
                        early,late=(ka,kb) if a_first else (kb,ka)
                        conflicts[signature]=(ka[1]==kb[1] or shapes[ka].distance(shapes[kb])<scene.clearance_m+.1
                                              or ins[kb].intersects(shapes[ka]) or taxi_sweeps[kb[0]].intersects(shapes[ka]),
                                              not multi and outs[early].intersects(shapes[late]))
                    recovery_conflict,departure_conflict=conflicts[signature]
                    if recovery_conflict:forbidden.append(x[b.id,kb].Not())
                    elif departure_conflict:departure_forbidden.append(x[b.id,kb].Not())
                if forbidden:model.AddBoolAnd(forbidden).OnlyEnforceIf(x[a.id,ka])
                if departure_forbidden:departure_cuts.append((x[a.id,ka],departure_forbidden))
    def pose_for(key):
        return catalog[key][0].poses[-1]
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
            model.Add(rt[aid]>=re[previous.id]+sum(_scaled(empty_time(rid,_tractor_nose(scene.aircraft_type(previous.id),pose_for(sid)),target))*x[previous.id,sid] for sid in options[previous.id]))
        else:model.Add(rt[aid]>=_scaled(empty_time(rid,initial[rid],target)))
        model.Add(re[aid]==rt[aid]+sum(_scaled(catalog[sid][0].duration_min)*x[aid,sid] for sid in options[aid]))
        last_recovery[rid]=a
    recovery_model=model.Clone()
    for var,forbidden in departure_cuts:
        model.AddBoolAnd(forbidden).OnlyEnforceIf(var)
    gate=re[fleet[-1].id];starts={};ends={};calendars={};all_ends=[];resource_choices={}
    ds={a.id:model.NewIntVar(0,horizon,'ds_'+a.id) for a in depart}
    visits=None
    final={(a.id):{key:x[a.id,key] for key in options[a.id]} for a in fleet}
    if multi:
        support_tractor=vehicle_ids[0]
        noses=[_tractor_nose(scene.aircraft_type(a.id),pose_for(key)) for a in fleet for key in options[a.id]]
        tractor_budget=empty_budget(noses+[initial[support_tractor]],float(vehicles[support_tractor]['speed']))
        def valid_sweep(kind,poses):
            swept=_sweep(scene,kind,poses)
            return swept if not any(swept.intersects(poly) for poly in static) else None
        emit('Batch: building finite support-transfer catalogue and occupancy intervals')
        visits=SupportVisits(model,scene,fleet,options,x,launch_site,horizon,gate,re,ds,shapes,
                             valid_sweep,tow,pose_for,empty_budget=tractor_budget,tractor=support_tractor,
                             free_only=free_recovery and not multi_service)
        emit(f'Batch: {len(visits.hops)} optional support transfers')
        final=visits.final
        for index,a in enumerate(depart):
            for b in depart[index+1:]:
                for left,left_choice in final[a.id].items():
                    blocked=[choice.Not() for right,choice in final[b.id].items() if outs[left].intersects(shapes[right])]
                    if blocked:model.AddBoolAnd(blocked).OnlyEnforceIf(left_choice)
    for a in fleet:
        aid=a.id
        for task in a.tasks:
            starts[aid,task]=model.NewIntVar(0,horizon,'s_'+aid+'_'+task)
            ends[aid,task]=model.NewIntVar(0,horizon,'e_'+aid+'_'+task)
        for task in a.tasks:
            duration=scene.task_rules.duration(task,a)
            model.Add(ends[aid,task]==starts[aid,task]+_scaled(duration));model.Add(starts[aid,task]>=gate)
            for predecessor in scene.task_rules.predecessors(task,a.tasks):model.Add(starts[aid,task]>=ends[aid,predecessor])
            sites_for_task=visits.job_sites(aid,task,starts[aid,task],ends[aid,task]) if visits else parking[aid]
            if task not in WING_IDS:
                resource_choices[aid,task]=add_instance_resource_constraints(
                    model,scene,a,task,starts[aid,task],ends[aid,task],duration,sites_for_task,calendars)
            all_ends.append(ends[aid,task])
        # Physical state order does not alter the source job predecessor graph.
        model.Add(starts[aid,'W_UNFOLD']>=ends[aid,'W_FOLD'])
        add_task_mutex_constraints(model,scene,a,starts,ends)
    for rid,intervals in calendars.items():
        capacity=scene.task_rules.capacities.get(rid,1)
        if capacity==1:model.AddNoOverlap(intervals)
        else:model.AddCumulative(intervals,[1]*len(intervals),capacity)
    service_gate=model.NewIntVar(0,horizon,'all_service_done');model.AddMaxEquality(service_gate,all_ends)
    de={};finish={};last_depart={}
    for index,a in enumerate(depart):
        aid=a.id;rid=vehicle_ids[index%len(vehicle_ids)];car_for['relocate:'+aid]=rid
        de[aid]=model.NewIntVar(0,horizon,'de_'+aid)
        finish[aid]=model.NewIntVar(0,horizon,'finish_'+aid)
        model.Add(ds[aid]>=service_gate)
        if index:model.Add(ds[aid]>=finish[depart[index-1].id]+_scaled(GAP))
        if rid in last_depart:
            previous=last_depart[rid]
            for previous_runway,literal in launch_site[previous.id].items():
                origin=_tractor_nose(scene.aircraft_type(previous.id),runways[previous_runway].entry_pose)
                model.Add(ds[aid]>=de[previous.id]+sum(
                    _scaled(empty_time(rid,origin,_tractor_nose(scene.aircraft_type(aid),pose_for(key))))*final[aid][key]
                    for key in options[aid])).OnlyEnforceIf(literal)
        else:
            if visits and rid==visits.tractor:
                visits.hold_departure_tractor(ds[aid],tractor_budget)
            previous=last_recovery.get(rid)
            for sid in options[aid]:
                destination=_tractor_nose(scene.aircraft_type(aid),pose_for(sid))
                if previous:
                    for psid in options[previous.id]:
                        origin=_tractor_nose(scene.aircraft_type(previous.id),pose_for(psid))
                        model.Add(ds[aid]>=re[previous.id]+_scaled(empty_time(rid,origin,destination))).OnlyEnforceIf([final[aid][sid],x[previous.id,psid]])
                else:model.Add(ds[aid]>=_scaled(empty_time(rid,initial[rid],destination))).OnlyEnforceIf(final[aid][sid])
        model.Add(de[aid]==ds[aid]+sum(_scaled(catalog[sid][1].duration_min)*final[aid][sid] for sid in options[aid]))
        model.Add(finish[aid]==de[aid]+sum(_scaled(runways[rid].launch_duration_min)*var for rid,var in launch_site[aid].items()))
        if a.takeoff_time_min is not None:model.Add(de[aid]>=_scaled(a.takeoff_time_min))
        last_depart[rid]=a
    # Keep a feasible route-distance incumbent and optimize the requested
    # whole-process completion objective as a separate, explicit second solve.
    model.Minimize(sum(_scaled(catalog[sid][0].duration_min+catalog[sid][1].duration_min)*x[a.id,sid] for a in fleet for sid in options[a.id]))
    warm=cp_model.CpSolver();warm.parameters.max_time_in_seconds=max(1.,min(10.,time_limit_seconds*.2))
    warm.parameters.random_seed=seed;warm.parameters.num_search_workers=4
    seeded=_reference_seed_model(model,scene,catalog,options,x,final,warm_reference)
    warm_status=warm.Solve(seeded if seeded is not None else model);warm_assignment=None
    reference_status=warm.StatusName(warm_status) if seeded is not None else ('UNMATCHED' if warm_reference is not None else None)
    if seeded is not None:
        emit(f'Batch CP restricted warm reference: {reference_status}')
        if warm_status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
            warm_status=warm.Solve(model)
    if warm_status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        warm_assignment={a.id:next(sid for sid in options[a.id] if warm.Value(x[a.id,sid])) for a in fleet}
        model.ClearHints()
        hint_vars={var.Index():var for group in (x,starts,ends,rs,rt,re,ds,de,finish,*final.values()) for var in group.values()}
        for var in hint_vars.values():model.AddHint(var,warm.Value(var))
    if visits:
        max_hops=sum(len(a.tasks) for a in fleet)
        if free_recovery:
            positions=[catalog[key][0].poses[-1].x for key in catalog]
            front=max(positions)
            compactness=sum(int(round((front-catalog[key][0].poses[-1].x)*100))*chosen
                            for (_,key),chosen in x.items())
            compactness_bound=len(fleet)*int(math.ceil((front-min(positions))*100))+1
        else:
            compactness=0;compactness_bound=1
        model.Minimize(((max_hops+1)*finish[depart[-1].id]+sum(hop[3] for hop in visits.hops))
                       *compactness_bound+compactness)
    else:
        model.Minimize(finish[depart[-1].id])
    solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=max(1.,time_limit_seconds)
    solver.parameters.random_seed=seed;solver.parameters.num_search_workers=4
    status=solver.Solve(model)
    info={'status':solver.StatusName(status),'seed':seed,'time_limit_seconds':time_limit_seconds,
          'scope':f'Up to {heading_limit} real route pairs per type/parking site/runway; joint per-aircraft parking and runway selection; serialized aircraft moves with off-deck waiting after scheduled arrival releases; fixed cyclic tractor policy; original support resources and job graph; 0.01 min conservative durations',
          'fixed_heading_alternatives':heading_limit,
          'objective':'last_launch_end - first_scheduled_arrival','anchor_min':fleet[0].arrival_time_min,
          'route_pairs':len(catalog),'candidate_assignment_variables':len(x),
          'wall_seconds':solver.WallTime(),'grid_objective_bound_min':(math.floor(solver.BestObjectiveBound()/((max_hops+1)*compactness_bound)) if visits else solver.BestObjectiveBound())/100.-fleet[0].arrival_time_min,
          'grid_quantum_min':.01,'warm_start_status':warm.StatusName(warm_status)}
    if reference_status is not None:info['warm_reference_status']=reference_status
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        if status==cp_model.INFEASIBLE:
            diagnostic=cp_model.CpSolver()
            diagnostic.parameters.max_time_in_seconds=max(1.,min(20.,time_limit_seconds))
            diagnostic.parameters.num_search_workers=4
            diagnostic.parameters.random_seed=seed
            recovery_status=diagnostic.Solve(recovery_model)
            info['recovery_only_status']=diagnostic.StatusName(recovery_status)
            info['recovery_only_scope']='Same fixed pose catalog, inbound moves and recovery timing only; no support or departure scheduling constraints'
            emit(f"Batch recovery-only (same catalog): {info['recovery_only_status']}")
        if visits and status==cp_model.UNKNOWN and warm_assignment:
            solver=warm
            info.update(status='FEASIBLE',incumbent_source='route_distance_warm_start')
        else:
            return catalog,warm_assignment,None,info
    assignment={a.id:next(sid for sid in options[a.id] if solver.Value(x[a.id,sid])) for a in fleet}
    info['objective_elapsed_min']=_unscaled(solver.Value(finish[depart[-1].id]))-fleet[0].arrival_time_min
    timing={'recovery':{a.id:(_unscaled(solver.Value(rs[a.id])),_unscaled(solver.Value(rt[a.id])),_unscaled(solver.Value(re[a.id]))) for a in fleet},
            'tasks':{a.id:{t:(_unscaled(solver.Value(starts[a.id,t])),_unscaled(solver.Value(ends[a.id,t]))) for t in a.tasks} for a in fleet},
            'moves':{},'optimization':info,'incumbent_assignment':warm_assignment,
            'support_resources':{a.id:{task:[rid for (site,index,rid),literal in sorted(resource_choices[a.id,task].items())
                                               if solver.Value(literal)] for task in a.tasks if task not in WING_IDS}
                                 for a in fleet}}
    for a in fleet:timing['moves']['recovery_tow:'+a.id]={'tractor_id':car_for['recovery_tow:'+a.id],'start':_unscaled(solver.Value(rt[a.id])),'end':_unscaled(solver.Value(re[a.id]))}
    for a in depart:timing['moves']['relocate:'+a.id]={'tractor_id':car_for['relocate:'+a.id],'start':_unscaled(solver.Value(ds[a.id])),'end':_unscaled(solver.Value(de[a.id]))}
    if visits:
        hops,locations,keys=visits.extract(solver)
        timing.update(support_hops=hops,visit_locations=locations,
                      visit_catalogs={aid:{key[:2]:catalog[key] for key in path_keys} for aid,path_keys in keys.items()})
        info['free_recovery_aircraft']=[aid for aid,key in assignment.items() if is_free_recovery_site(scene.slot_by_id[key[1]])]
        for index,(_,_,_,start,end,_) in enumerate(hops):
            timing['moves'][f'{HOP}:{index}']={'tractor_id':visits.tractor,'start':start,'end':end}
        info.update(support_transfers=len(hops),secondary_objective='minimize support transfers at equal Cmax',
                    support_transfer_policy='serialized unfolded towing with one shared tractor and conservative empty travel allowance')
    return catalog,assignment,timing,info


@algorithm_entry('batch_cmax_cp')
def solve_batch_scenario(scene,*,scenario_path='<memory>',time_limit_seconds=60.,seed=7,progress=None,algorithm='batch_cmax_cp',
                         warm_reference=None):
    started=time.perf_counter();emit=progress or (lambda _:None)
    from random import Random
    from .recovery_parking import sample_continuous_free_recovery
    scene=sample_continuous_free_recovery(scene, Random(seed))
    emit('Batch: building distinct forward-taxi / reversible-attached-tow geometry')
    taxi,tow=_networks(scene)
    catalog,assignment,timing,optimization=_catalog_and_assignment(scene,taxi,tow,
        time_limit_seconds=time_limit_seconds,seed=seed,progress=emit,warm_reference=warm_reference)
    require_cp_timing=uses_support_visits(scene) or bool(scene.metadata.get('layout_input',{}).get('generated_task_aircraft'))
    if assignment is None or (require_cp_timing and timing is None):
        confirmed_infeasible=optimization['status'] in {'INFEASIBLE','MODEL_INFEASIBLE'}
        empty=_allocation(scene,{}, {},{},started,status='model_infeasible' if confirmed_infeasible else 'search_incomplete')
        reason=f"Batch route/schedule search returned {optimization['status']}"
        first=min(scene.fleet,key=lambda a:(a.recovery_order,a.id))
        partial=MissionPlan(scene,empty,empty,{},first.arrival_time_min,False,(reason,),0,
            time.perf_counter()-started,diagnostic_only=True,
            batch_context={'arrival_order':[a.id for a in sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id))],
                           'recovery_parking_min_x_m':recovery_boundary_x(scene),
                           'launch_order':list(_launch_order(scene)),
                           'initial_wings':{a.id:'unfolded' for a in scene.fleet},'optimization':optimization})
        failure=PlanBuildFailure((),reason,'allocation',partial)
        return ScenarioReport(str(scenario_path),scene,empty,partial,failure,None,None,(),1,time.perf_counter()-started,notes=(reason,))
    emit(f"Batch Cmax CP: {optimization['status']}, grid elapsed objective {optimization.get('objective_elapsed_min')} min; grid bound {optimization.get('grid_objective_bound_min')} min")
    def construct(selection, schedule=None, progress=None):
        parking_assignment={aid:key[1] for aid,key in selection.items()}
        runway_assignment={aid:key[2] for aid,key in selection.items()}
        selected_catalog={key[:2]:catalog[key] for key in selection.values()}
        return _construct(scene,parking_assignment,taxi,tow,started,progress=progress,
                          catalog=selected_catalog,timing=schedule,runway_assignment=runway_assignment)

    candidates=[]
    seen=set()
    if timing:
        grid=construct(assignment,timing,emit)
        if not isinstance(grid,PlanBuildFailure):candidates.append(('grid_cmax_cp',grid))
    alternatives=[] if require_cp_timing else [('cmax_assignment_exact_dispatch',assignment),
                                                ('route_distance_incumbent',(timing or {}).get('incumbent_assignment'))]
    for label,choice in alternatives:
        if not choice:continue
        signature=tuple(sorted(choice.items()))
        if signature in seen:continue
        seen.add(signature)
        exact=construct(choice)
        if not isinstance(exact,PlanBuildFailure):candidates.append((label,exact))
    if not candidates:
        failure=grid if timing else exact
        partial=failure.partial_plan
        return ScenarioReport(str(scenario_path),scene,partial.allocation,partial,failure,None,None,
            failure.forbidden,1,time.perf_counter()-started,notes=(failure.reason,))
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
