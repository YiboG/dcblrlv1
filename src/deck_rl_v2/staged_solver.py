"""Four-stage batch flow with real transfers and a source-defined final job.

Recovery parking can be reused as prelaunch parking after a real round trip
through the support station. This conservative policy avoids moving sites or
inventing space. Every chosen route is checked against all parked aircraft.
"""
from __future__ import annotations

from .algorithms import algorithm_entry
from .landing_route import recovery_forward,route_nodes,parking_allowed,reservation_payload

import time
from dataclasses import replace

from ortools.sat.python import cp_model

from .allocator import AircraftSchedule, schedule_support_tasks
from .batch_solver import (_allocation, _launch_order, _networks, _recovery_handoff,
                           _settings, _sweep, _tractor_nose, GAP, WING_IDS)
from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .mission import MissionPlan, PlannedMovement, WingTask, PlanBuildFailure
from .path_network import build_takeoff_track, slot_node, runway_node


def flow_settings(scene):
    return scene.metadata['layout_input']['source_payload']['baseData']['geometry']['staged_flow']


def _catalog(scene, taxi, tow, emit):
    config=flow_settings(scene);entry,handoff=_recovery_handoff(scene)
    if config.get('schema')!='four_stage_v1' or config.get('final_support_jobs')!=['W_UNFOLD']:
        raise ValueError('Four-stage flow requires explicit W_UNFOLD as the final support job')
    if config.get('reuse_recovery_for_prelaunch') is not True:
        raise ValueError('Current four-stage policy requires explicit recovery/prelaunch parking reuse')
    if len(config['support_slot_ids'])!=1 or len(scene.runways)!=1:
        raise ValueError('Current four-stage policy requires one explicit shared support station and runway')
    station=scene.slot_by_id[config['support_slot_ids'][0]];runway=scene.runways[0]
    allowed=set(config['recovery_slot_ids']) & set(config['prelaunch_slot_ids'])
    static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings)
            for a in scene.deck_aircraft]
    deck=deck_polygon(scene).buffer(-scene.clearance_m*.5);island=island_polygon(scene)
    takeoff,_=build_takeoff_track(runway);catalog={}
    station_shapes=[aircraft_polygon(definition,station.pose,form='transition')
                    for definition in scene.aircraft_types.values()]
    spines=[]
    for kind in scene.aircraft_types:
        spine=tow[kind].plan_between(handoff,station.pose)
        if spine is not None:spines.append(_sweep(scene,kind,spine.poses))
    for kind,definition in scene.aircraft_types.items():
        for slot in scene.slots:
            if slot.id not in allowed or slot.id==station.id or kind not in slot.supported_types:continue
            shape=aircraft_polygon(definition,slot.pose,form='transition')
            if not deck.covers(shape) or shape.distance(island)<scene.clearance_m:continue
            if any(shape.distance(p)<scene.clearance_m+.1 for p in station_shapes):continue
            # Reserve one geometrically verified access corridor for every
            # configured type. Parking across the shared station approach can
            # otherwise trap the entire fleet despite nonoverlapping sites.
            if any(shape.intersects(p) for p in spines):continue
            incoming=tow[kind].plan_between(handoff,slot.pose)
            support=tow[kind].plan_between(slot.pose,station.pose)
            departure=taxi[kind].plan_launch(slot.pose,runway.entry_pose,runway.heading_deg,
                final_straight_m=scene.launch_final_straight_m)
            if incoming is None or support is None or departure is None:continue
            ins=_sweep(scene,kind,incoming.poses)
            # Returned towing path is precisely reversed, so its sweep is identical.
            outs=_sweep(scene,kind,support.poses).union(_sweep(scene,kind,departure.poses)).union(_sweep(scene,kind,takeoff))
            if any(shape.distance(p)<scene.clearance_m or ins.intersects(p) or outs.intersects(p) for p in static):continue
            catalog[kind,slot.id]=(incoming,support,departure,shape,ins,outs)
        emit(f'四阶段候选 {kind}: {sum(k[0]==kind for k in catalog)} 条回收/保障往返/前进滑行路径组')
    return catalog


def _assignment(scene,catalog,seconds,seed,forbidden=()):
    config=flow_settings(scene);station=config['support_slot_ids'][0]
    fleet=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));model=cp_model.CpModel();x={};cost=[]
    launch_rank={aid:i for i,aid in enumerate(_launch_order(scene))}
    takeoff,_=build_takeoff_track(scene.runways[0])
    takeoff_sweeps={kind:_sweep(scene,kind,takeoff) for kind in scene.aircraft_types}
    for a in fleet:
        jobs=tuple(t for t in a.tasks if t!='W_UNFOLD')
        if not scene.task_rules.supports(jobs,station):return None,'UNSUPPORTED_STATION'
        for (kind,sid),paths in catalog.items():
            if kind!=a.type_name or (a.id,sid) in forbidden or sid in scene.deck_slot_ids:continue
            if not scene.task_rules.supports(('W_UNFOLD',),sid):continue
            if not parking_allowed(scene,a.id,paths[3]):continue
            var=model.NewBoolVar(a.id+'_'+sid);x[a.id,sid]=var
            cost.append(round((paths[0].duration_min+2*paths[1].duration_min+paths[2].duration_min)*1000)*var)
        choices=[v for (aid,sid),v in x.items() if aid==a.id]
        if not choices:return None,'NO_ROUTE_CANDIDATE'
        model.AddExactlyOne(choices)
    for index,a in enumerate(fleet):
        for b in fleet[index+1:]:
            for (aid,sa),va in x.items():
                if aid!=a.id:continue
                ca=catalog[a.type_name,sa]
                for (bid,sb),vb in x.items():
                    if bid!=b.id:continue
                    cb=catalog[b.type_name,sb]
                    earlier,later=(a,b) if launch_rank[a.id]<launch_rank[b.id] else (b,a)
                    late_shape=cb[3] if later is b else ca[3]
                    # The entire fleet is still parked when support starts, and
                    # remains parked again before launch; route clearance is symmetric.
                    if (sa==sb or ca[3].distance(cb[3])<max(4.,scene.clearance_m+.1)
                            or cb[4].intersects(ca[3]) or takeoff_sweeps[earlier.type_name].intersects(late_shape)):
                        model.Add(va+vb<=1)
    model.Minimize(sum(cost));solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=max(1.,seconds);solver.parameters.num_search_workers=4;solver.parameters.random_seed=seed
    status=solver.Solve(model)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,solver.StatusName(status)
    return {a.id:next(sid for (aid,sid),v in x.items() if aid==a.id and solver.Value(v)) for a in fleet},solver.StatusName(status)


def _replan(scene,assignment,catalog,taxi,tow,emit):
    """Generate routes against actual occupancy, rather than treating one
    shortest path through an occupied site as a proof of inaccessibility."""
    config=flow_settings(scene);station=scene.slot_by_id[config['support_slot_ids'][0]]
    runway=scene.runways[0];entry,handoff=_recovery_handoff(scene);updated=dict(catalog)
    fleet=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id))
    shapes={a.id:aircraft_polygon(scene.aircraft_type(a.id),scene.slot_by_id[assignment[a.id]].pose,
        scene.clearance_m+.1,form='unfolded') for a in fleet}
    static=tuple(aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,
        scene.clearance_m+.1,form=a.wings) for a in scene.deck_aircraft)
    prior=[]
    for a in fleet:
        slot=scene.slot_by_id[assignment[a.id]]
        blockers=static+tuple(shapes[x] for x in prior)
        if recovery_forward(scene,a.type_name,taxi[a.type_name],handoff,blockers) is None:return None,(a.id,slot.id),'landing_route'
        incoming=tow[a.type_name].plan_between(handoff,slot.pose,obstacles=blockers)
        if incoming is None:return None,(a.id,slot.id),'recovery'
        updated[a.type_name,slot.id]=(incoming,*updated[a.type_name,slot.id][1:]);prior.append(a.id)
    departed=set();track,_=build_takeoff_track(runway)
    for aid in _launch_order(scene):
        a=scene.aircraft_by_id[aid];slot=scene.slot_by_id[assignment[aid]]
        obstacles=static+tuple(p for other,p in shapes.items() if other!=aid)
        support=tow[a.type_name].plan_between(slot.pose,station.pose,obstacles=obstacles)
        if support is None:return None,(aid,slot.id),'support_transfer'
        late=static+tuple(p for other,p in shapes.items() if other!=aid and other not in departed)
        departure=taxi[a.type_name].plan_launch(slot.pose,runway.entry_pose,runway.heading_deg,
            final_straight_m=scene.launch_final_straight_m,obstacles=late)
        sweep=_sweep(scene,a.type_name,track,margin=0.)
        if departure is None or any(sweep.intersects(p) for p in late):return None,(aid,slot.id),'launch'
        old=updated[a.type_name,slot.id]
        updated[a.type_name,slot.id]=(old[0],support,departure,*old[3:]);departed.add(aid)
        emit(f'{aid}/{slot.id}: 动态占用下三段转场路径已找到')
    return updated,None,None


def _construct(scene,assignment,catalog,started,emit):
    from deck_rl.domain import Pose
    config=flow_settings(scene);station=scene.slot_by_id[config['support_slot_ids'][0]];runway=scene.runways[0]
    fleet=sorted(scene.fleet,key=lambda a:(a.recovery_order,a.id));entry,handoff=_recovery_handoff(scene)
    taxi,tow=_networks(scene);moves={};rows={};travel={};wings=[];mobile=[];attachments=[];details={};takeoffs={};fractions={}
    base=scene.metadata['basedata'];sites={s['ssitesID']:s for s in base['cursite']}
    vehicles={str(r['id']):r for r in base['moveres'] if r['type']=='R015'}
    if not vehicles:raise ValueError('Four-stage reversible transfers require a configured tractor')
    cars={rid:Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle'))) for rid,r in vehicles.items()}
    initial=dict(cars);free={rid:0. for rid in cars};clock=fleet[0].arrival_time_min

    def transfer(aid,kind,path,poses,earliest,left,right,form='unfolded'):
        import math
        nose=_tractor_nose(scene.aircraft_type(aid),poses[0]);options=[]
        for rid,res in vehicles.items():
            duration=math.hypot(nose.x-cars[rid].x,nose.y-cars[rid].y)/(float(res['speed'])*60)
            options.append((max(earliest,free[rid]+duration),rid,duration))
        start,rid,duration=min(options);end=start+path.duration_min
        mobile.append(dict(resourceID=rid,kind='empty',aircraftID=None,startMin=free[rid],endMin=free[rid]+duration,
            poses=[[cars[rid].x,cars[rid].y,cars[rid].heading_deg],[nose.x,nose.y,nose.heading_deg]]))
        key=kind+':'+aid
        moves[key]=PlannedMovement(aid,kind,start,end,tuple(poses),path.length_m,(left,right),
            wing_form=form,motion_model='tow_reversible',engine_on=False,tractor_id=rid)
        mobile.append(dict(resourceID=rid,kind='tow',aircraftID=aid,startMin=start,endMin=end,
            poses=[[p.x,p.y,p.heading_deg] for p in (_tractor_nose(scene.aircraft_type(aid),pose) for pose in poses)]))
        attachments.append(dict(resource_id=rid,aircraft_id=aid,start_min=start,end_min=end))
        cars[rid]=_tractor_nose(scene.aircraft_type(aid),poses[-1]);free[rid]=end
        return start,end

    for a in fleet:
        aid=a.id;sid=assignment[aid];paths=catalog[a.type_name,sid]
        release=max(a.arrival_time_min,clock)
        forward=recovery_forward(scene,a.type_name,taxi[a.type_name],handoff)
        end=release+forward.duration_min
        moves['recovery:'+aid]=PlannedMovement(aid,'recovery',release,end,forward.poses,forward.length_m,
            (forward.node_ids if route_nodes(scene) else ('recovery_entry','recovery_handoff')),wing_form='unfolded',motion_model='taxi_forward',engine_on=True)
        _,parked=transfer(aid,'recovery_tow',paths[0],paths[0].poses,end,'recovery_handoff',slot_node(sid))
        rows[aid]=AircraftSchedule(aid,station.id,runway.id,release,parked,{}, {},parked,None,None,None,None,parked,launch_slot_id=sid)
        details[aid]=dict(recovery_slot_id=sid,support_slot_id=station.id,prelaunch_slot_id=sid)
        clock=max(parked+GAP,release+scene.recovery_interval_min)
        emit(f'{aid}: 回收停妥 {sid}, {parked:.3f} min')
    gate=max(r.recovery_end_min for r in rows.values());clock=max(clock,gate);resources={}
    for aid in _launch_order(scene):
        a=scene.aircraft_by_id[aid];sid=assignment[aid];paths=catalog[a.type_name,sid];d=details[aid]
        start,end=transfer(aid,'support_transfer',paths[1],paths[1].poses,clock,slot_node(sid),slot_node(station.id))
        d.update(support_move_start_min=start,support_move_end_min=end)
        instances={str(t['jobID']):str(t['taskID']) for t in scene.metadata['layout_input']['task_instances'][aid]}
        fold_end=end+scene.task_rules.duration('W_FOLD',a)
        wings.append(WingTask(aid,'fold',end,fold_end,station.pose,'unfolded','folded',task_id=instances['W_FOLD'],job_id='W_FOLD'))
        work=replace(a,tasks=tuple(t for t in a.tasks if t not in WING_IDS))
        starts,ends,last=schedule_support_tasks(scene,work,fold_end,resources,slot_id=station.id)
        starts['W_FOLD']=end;ends['W_FOLD']=fold_end
        back_start,back_end=transfer(aid,'prelaunch_transfer',paths[1],tuple(reversed(paths[1].poses)),max(last,fold_end),
            slot_node(station.id),slot_node(sid),form='folded')
        ready=back_end+scene.task_rules.duration('W_UNFOLD',a)
        starts['W_UNFOLD']=back_end;ends['W_UNFOLD']=ready
        wings.append(WingTask(aid,'unfold',back_end,ready,scene.slot_by_id[sid].pose,'folded','unfolded',
            task_id=instances['W_UNFOLD'],job_id='W_UNFOLD'))
        rows[aid]=replace(rows[aid],task_starts=starts,task_ends=ends,support_end_min=ready,
            relocation_start_min=back_start,relocation_end_min=back_end,finish_min=ready)
        d.update(prelaunch_move_start_min=back_start,prelaunch_move_end_min=back_end,ready_min=ready)
        clock=ready+GAP;emit(f'{aid}: 保障站 {station.id} → 起飞前停机 {sid}, 展翼完成 {ready:.3f} min')
    ready_gate=max(r.support_end_min for r in rows.values())
    for aid in _launch_order(scene):
        a=scene.aircraft_by_id[aid];path=catalog[a.type_name,assignment[aid]][2]
        start=max(clock,ready_gate,a.takeoff_time_min or 0.);end=start+path.duration_min;finish=end+runway.launch_duration_min
        moves['launch:'+aid]=PlannedMovement(aid,'launch',start,end,path.poses,path.length_m,
            (slot_node(assignment[aid]),runway_node(runway.id)),runway.id,
            wing_form='unfolded',motion_model='taxi_forward',engine_on=True)
        rows[aid]=replace(rows[aid],launch_move_start_min=start,launch_move_end_min=end,launch_start_min=end,
            launch_end_min=finish,finish_min=finish)
        takeoffs[aid],fractions[aid]=build_takeoff_track(runway)
        clock=finish+GAP;emit(f'{aid}: 自行滑行至 {runway.id} 并放飞 {finish:.3f} min')
    allocation=_allocation(scene,{a.id:station.id for a in fleet},rows,travel,started)
    allocation.solver='four-stage-route-cp'
    context=dict(arrival_order=[a.id for a in fleet],launch_order=list(_launch_order(scene)),
        initial_wings={a.id:'unfolded' for a in fleet},tow_attachments=attachments,
        recovery_gate_min=gate,service_gate_min=ready_gate,ignore_tractor_volume=True,
        readiness_gate_min=ready_gate,
        objective_start_min=fleet[0].arrival_time_min,objective_elapsed_min=allocation.makespan_min-fleet[0].arrival_time_min,
        staged_flow=dict(schema='four_stage_v1',aircraft=details,recovery_gate_min=gate,readiness_gate_min=ready_gate))
    plan=MissionPlan(scene,allocation,allocation,moves,allocation.makespan_min,True,(),1,time.perf_counter()-started,
        wing_tasks=tuple(wings),mobile_tracks=mobile,mobile_initial_positions=initial,
        takeoff_tracks=takeoffs,takeoff_roll_fraction=fractions,batch_context=context)
    if route_nodes(scene):plan.batch_context['landing_route']=reservation_payload(plan)
    return plan


@algorithm_entry('occupancy_route_cp')
def solve_staged_scenario(scene,*,scenario_path='<memory>',time_limit_seconds=60.,seed=7,progress=None,algorithm: str='occupancy_route_cp'):
    from .pipeline import ScenarioReport,audit_plan
    from .clearance import build_clearance_report
    started=time.perf_counter();emit=progress or (lambda _:None)
    emit('四阶段：全批回收布列 → 保障站位 → 起飞前停机展翼 → 前进滑行放飞')
    taxi,tow=_networks(scene);catalog=_catalog(scene,taxi,tow,emit)
    # As in the existing V2 entry point, the solver budget covers assignment
    # and route search; geometry preprocessing and acceptance/export are
    # reported separately rather than consuming the GUI's search budget.
    preprocessing_seconds=time.perf_counter()-started
    deadline=time.perf_counter()+max(1.,time_limit_seconds)
    emit(f'路径目录预处理 {preprocessing_seconds:.2f}s 完成；开始分配/路径搜索预算 {time_limit_seconds:g}s')
    forbidden=set();assignment=None;status='NOT_RUN'
    for attempt in range(24):
        remaining=deadline-time.perf_counter()
        if remaining<=0:
            assignment=None;status='BUDGET_EXHAUSTED';break
        assignment,status=_assignment(scene,catalog,min(8.,remaining),seed+attempt,forbidden)
        if assignment is None:break
        refined,blocked,stage=_replan(scene,assignment,catalog,taxi,tow,emit)
        if refined is not None:
            catalog=refined;break
        emit(f'四阶段路径修复{attempt+1}: {blocked} 在 {stage} 暂未找到路径，重分配')
        forbidden.add(blocked);assignment=None
    if assignment is None:
        if status in {'OPTIMAL','FEASIBLE'}:status='PATH_SEARCH_EXHAUSTED'
        reason='四阶段有界路径目录分配未找到可行解：'+status
        allocation=_allocation(scene,{}, {},{},started,status='budget_exhausted')
        allocation.solver='four-stage-route-cp'
        partial=MissionPlan(scene,allocation,allocation,{},min(a.arrival_time_min for a in scene.fleet),False,(reason,),1,
            time.perf_counter()-started,diagnostic_only=True,batch_context=dict(staged_flow={'schema':'four_stage_v1'},
                initial_wings={a.id:'unfolded' for a in scene.fleet},catalog_status=status,catalog_route_groups=len(catalog)))
        failure=PlanBuildFailure((),reason,'staged_allocation',partial)
        return ScenarioReport(str(scenario_path),scene,allocation,partial,failure,None,None,(),1,time.perf_counter()-started,notes=(reason,))
    emit('四阶段路径分配 '+status+' '+str(assignment))
    plan=_construct(scene,assignment,catalog,started,emit)
    plan.batch_context['search_budget']={'seconds':time_limit_seconds,'preprocessing_seconds':preprocessing_seconds,
        'scope':'assignment and occupancy-aware route search; excludes geometry preprocessing, audit and export'}
    audit=audit_plan(scene,plan);clearance=build_clearance_report(scene,plan)
    if not audit.ok or not clearance.ok:
        reasons=tuple(dict.fromkeys(tuple(audit.issues)+tuple(clearance.violations)))
        partial=replace(plan,valid=False,diagnostic_only=True,issues=reasons)
        failure=PlanBuildFailure((),'; '.join(reasons[:5]),'staged_audit',partial)
        return ScenarioReport(str(scenario_path),scene,plan.allocation,partial,failure,audit,clearance,(),1,time.perf_counter()-started,notes=reasons)
    return ScenarioReport(str(scenario_path),scene,plan.allocation,plan,None,audit,clearance,(),1,time.perf_counter()-started,
        notes=('Four-stage conservative route catalog; no global optimality claim. Tractor collision volume ignored as explicitly configured.',))
