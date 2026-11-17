"""Whole-batch scheduling with document-equation integrated motion only."""
from __future__ import annotations

from .algorithms import algorithm_entry

import math
import time
from dataclasses import replace

from ortools.sat.python import cp_model
from shapely.geometry import Polygon

from deck_rl.domain import Pose
from .allocator import AircraftSchedule, AllocationResult, TravelOption, schedule_support_tasks
from .custom_config import (BACKEND, body_pose, configuration, prepare_custom_scenario,
                            profile, reference_state, trace_packet, tractor_polygon)
from .document_dynamics import Control, ControlSegment, integrate_controls
from .document_motion_planner import plan_motion
from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .mission import MissionPlan, PlanBuildFailure, PlannedMovement, WingTask, _deadline_report


def _angle(a,b):
    return abs(math.atan2(math.sin(a-b),math.cos(a-b)))


def joint_contact_allowed(scene, car_state, plane_state, kind):
    """Only a narrow, aligned docking channel at the front-gear joint."""
    dx,dy=car_state[0]-plane_state[0],car_state[1]-plane_state[1]
    t=plane_state[2];along=dx*math.cos(t)+dy*math.sin(t);across=-dx*math.sin(t)+dy*math.cos(t)
    L2=configuration(scene)['aircraft'][kind]['wheelbase_m']
    contact=configuration(scene)['contact_policy']
    return (L2+contact['approach_min_joint_longitudinal_m']-1e-7<=along<=L2+contact['approach_max_joint_longitudinal_m']+1e-7
            and abs(across)<=contact['approach_max_lateral_m']+1e-7
            and _angle(car_state[2],t)<=math.radians(contact['approach_max_heading_error_deg'])+1e-7)


def _allocation(scene,assignments,rows,started,status='feasible'):
    return AllocationResult(status=status,assignments=dict(assignments),schedules=dict(rows),
        makespan_min=max((r.finish_min for r in rows.values()),default=0.),objective=None,best_bound=None,
        solver='document-custom-rk4',wall_seconds=time.perf_counter()-started,travel={},
        launch_assignments={aid:r.launch_slot_id for aid,r in rows.items() if r.launch_slot_id})


def _packing(scene,forbidden,seconds,seed):
    fleet=sorted(scene.fleet,key=lambda a:a.recovery_order);model=cp_model.CpModel();variables={};shapes={}
    deck,island=deck_polygon(scene),island_polygon(scene)
    static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings) for a in scene.deck_aircraft]
    runway=scene.runways[0]
    costs=[]
    for a in fleet:
        choices=[]
        for slot in scene.slots:
            if ((a.id,slot.id) in forbidden or slot.id in scene.deck_slot_ids or a.type_name not in slot.supported_types
                    or not scene.task_rules.supports(a.tasks,slot.id)):
                continue
            shape=aircraft_polygon(scene.aircraft_type(a.id),slot.pose,form='transition')
            if not deck.covers(shape.buffer(scene.clearance_m*.5)) or island.distance(shape)<scene.clearance_m:
                continue
            if any(shape.distance(other)<scene.clearance_m for other in static):continue
            var=model.NewBoolVar(a.id+'_'+slot.id);variables[a.id,slot.id]=var;shapes[a.id,slot.id]=shape;choices.append(var)
            # A geometric assignment objective is a seed; actual control paths
            # and complete elapsed time are checked afterwards.
            dist=math.hypot(slot.pose.x-runway.entry_pose.x,slot.pose.y-runway.entry_pose.y)
            heading_penalty=_angle(math.radians(slot.pose.heading_deg),math.radians(runway.heading_deg))*20
            costs.append(int(round((dist+heading_penalty)*100))*var)
        if not choices:return None,'NO_STATIC_CANDIDATE'
        model.AddExactlyOne(choices)
    for i,a in enumerate(fleet):
        for b in fleet[i+1:]:
            for ka,va in variables.items():
                if ka[0]!=a.id:continue
                for kb,vb in variables.items():
                    if kb[0]==b.id and (ka[1]==kb[1] or shapes[ka].distance(shapes[kb])<scene.clearance_m+.05):
                        model.Add(va+vb<=1)
    model.Minimize(sum(costs));solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=max(.1,seconds)
    solver.parameters.num_search_workers=4;solver.parameters.random_seed=seed
    status=solver.Solve(model)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,solver.StatusName(status)
    return {a.id:next(sid for (aid,sid),v in variables.items() if aid==a.id and solver.Value(v)) for a in fleet},solver.StatusName(status)


@algorithm_entry('document_control_search')
def solve_custom_scenario(scene,*,scenario_path='<memory>',time_limit_seconds=60.,seed=7,progress=None,algorithm: str='document_control_search'):
    from .pipeline import ScenarioReport, audit_plan
    from .clearance import build_clearance_report
    scene=prepare_custom_scenario(scene);cfg=configuration(scene);started=time.perf_counter();emit=progress or (lambda _:None)
    deadline=started+max(1.,float(time_limit_seconds));forbidden=set();last=None
    emit('自定义动力学：文档六状态RK4积分；展开/折翼多边形与牵引车矩形参与检查')
    if len(scene.runways)!=1:
        raise ValueError('当前文档模型批次需要一个显式起飞位，不会隐式选择其他起飞点')
    for attempt in range(3):
        assignment,status=_packing(scene,forbidden,min(3.,max(.1,deadline-time.perf_counter())),seed+attempt)
        if assignment is None:
            reason='文档轮廓的全批静态分配未找到可行解：'+status
            # Only the static CP proof can establish model infeasibility.
            # A time/node-limited search is an exhausted search budget.
            allocation_status='model_infeasible' if status in {'INFEASIBLE','NO_STATIC_CANDIDATE'} else 'budget_exhausted'
            empty=_allocation(scene,{}, {},started,status=allocation_status)
            partial=MissionPlan(scene,empty,empty,{},min(a.arrival_time_min for a in scene.fleet),False,(reason,),attempt+1,
                time.perf_counter()-started,diagnostic_only=True,batch_context={'motion_backend':BACKEND,'static_status':status})
            failure=PlanBuildFailure((),reason,'custom_allocation',partial)
            return ScenarioReport(str(scenario_path),scene,empty,partial,failure,None,None,tuple(forbidden),attempt+1,time.perf_counter()-started,notes=(reason,))
        emit(f'文档轮廓静态分配{status}；开始真实控制轨迹尝试{attempt+1}')
        plan=_construct(scene,assignment,started,deadline,emit)
        if isinstance(plan,PlanBuildFailure):
            last=plan;forbidden.update(plan.forbidden)
            if time.perf_counter()>=deadline or not plan.forbidden:break
            continue
        emit('审计文档方程、挂接几何、车辆独立航向、整批门限和连续净空')
        audit=audit_plan(scene,plan);clearance=build_clearance_report(scene,plan)
        if not audit.ok or not clearance.ok:
            reasons=tuple(dict.fromkeys(tuple(audit.issues)+tuple(clearance.violations)))
            diagnostic=replace(plan,valid=False,diagnostic_only=True,issues=reasons)
            failure=PlanBuildFailure((),'; '.join(reasons[:5]),'custom_execution_audit',diagnostic)
            return ScenarioReport(str(scenario_path),scene,plan.allocation,diagnostic,failure,audit,clearance,
                tuple(forbidden),attempt+1,time.perf_counter()-started,notes=('完整候选审计失败，仅作诊断回放。',))
        return ScenarioReport(str(scenario_path),scene,plan.allocation,plan,None,audit,clearance,
            tuple(forbidden),attempt+1,time.perf_counter()-started,notes=('Document RK4 controls; bounded assignment/path search, no global optimality certificate.',),deadlines=plan.deadlines)
    return ScenarioReport(str(scenario_path),scene,last.partial_plan.allocation,last.partial_plan,last,None,None,
        tuple(forbidden),attempt+1,time.perf_counter()-started,notes=(last.reason,))


def _construct(scene,assignment,started,deadline,emit):
    cfg=configuration(scene);runway=scene.runways[0];moves={};rows={};wings=[];tracks=[];parked={};references={}
    takeoffs={};fractions={};takeoff_traces={};clock=0.;current_aid=None
    arrival=sorted(scene.fleet,key=lambda a:a.recovery_order)
    launch=sorted(scene.fleet,key=lambda a:a.launch_order)
    base=scene.metadata['basedata'];sites={s['ssitesID']:s for s in base['cursite']}
    vehicles={str(r['id']):r for r in base['moveres'] if r['type']=='R015'}
    carposes={rid:Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle'))) for rid,r in vehicles.items()}
    initial_cars=dict(carposes);carrefs={rid:reference_state(scene,p) for rid,p in carposes.items()}
    deck,island=deck_polygon(scene),island_polygon(scene);static=[aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings) for a in scene.deck_aircraft]
    entry=next(p.pose for p in scene.keypoints if p.id=='recovery_entry')
    step=float(cfg['integration_step_s']);gap=.02

    def fail(aid,stage,reason):
        allocation=_allocation(scene,assignment,rows,started,status='budget_exhausted')
        context={'motion_backend':BACKEND,'arrival_order':[a.id for a in arrival],
            'launch_order':[a.id for a in launch],'initial_wings':{a.id:'unfolded' for a in arrival},
            'takeoff_dynamics_traces':takeoff_traces,'contact_policy':'own configured coupling assembly only'}
        partial=MissionPlan(scene,allocation,allocation,dict(moves),clock,False,(reason,),1,time.perf_counter()-started,
            takeoff_tracks=dict(takeoffs),takeoff_roll_fraction=dict(fractions),diagnostic_only=True,
            mobile_tracks=list(tracks),mobile_initial_positions=initial_cars,wing_tasks=tuple(wings),batch_context=context)
        return PlanBuildFailure(((aid,assignment[aid]),),reason,stage,partial)

    def checker(kind=None,rid=None,aid=None,contact=None):
        def valid(state):
            if kind is None:
                bodies=[tractor_polygon(scene,body_pose(scene,state))]
            else:
                bodies=[aircraft_polygon(scene.aircraft_types[kind],body_pose(scene,state,kind),form='unfolded')]
                if len(state)==6:
                    if _angle(state[2],state[5])>math.radians(cfg['aircraft'][kind]['tow_max_articulation_deg']):return False
                    bodies.append(tractor_polygon(scene,body_pose(scene,state)))
            obstacles=list(static)
            for other,p in parked.items():
                if other==aid:continue
                if other==contact and joint_contact_allowed(scene,state,references[other],scene.aircraft_by_id[other].type_name):continue
                obstacles.append(aircraft_polygon(scene.aircraft_type(other),p,form='unfolded'))
            obstacles.extend(tractor_polygon(scene,p) for car,p in carposes.items() if car!=rid)
            for shape in bodies:
                if not deck.covers(shape.buffer(scene.clearance_m*.5)) or island.distance(shape)<scene.clearance_m-1e-7:return False
                if any(shape.distance(other)<scene.clearance_m-1e-7 for other in obstacles):return False
            return True
        return valid

    def plan_path(start,goal,model,check,*,reverse=False,tractor_heading=None,precision=None):
        left=deadline-time.perf_counter()
        if left<=0:return None
        return plan_motion(start,goal,model,check,allow_reverse=reverse,time_limit_s=min(8.,left),
            integration_step_s=step,position_tolerance_m=precision or cfg['endpoint_position_tolerance_m'],
            heading_tolerance_rad=math.radians(cfg['endpoint_heading_tolerance_deg']) if precision is None else 1e-8,
            goal_tractor_heading_rad=tractor_heading,
            max_articulation_rad=(math.radians(cfg['aircraft'][model.profile_id.split('+',1)[1]]['tow_max_articulation_deg'])
                                  if model.L2_m is not None else None))

    def add_air_move(aid,kind,trace,start,model,rid=None):
        name=scene.aircraft_by_id[aid].type_name;packet=trace_packet(scene,trace,name)
        poses=tuple(body_pose(scene,s,name) for s in trace.states)
        length=sum(math.hypot(b.x-a.x,b.y-a.y) for a,b in zip(poses,poses[1:]))
        end=start+trace.duration_s/60
        moves[kind+':'+aid]=PlannedMovement(aid,kind,start,end,poses,length,('custom:start','custom:goal'),
            runway.id if kind in {'relocate','launch'} else None,'unfolded',model,model!='document_articulated_tow',rid,packet)
        return end

    def add_car(rid,trace,start,*,kind='empty',aid=None,contact=None):
        poses=[body_pose(scene,s) for s in trace.states]
        tracks.append({'resourceID':rid,'kind':kind,'aircraftID':aid,'contact_aircraft_id':contact,
            'startMin':start,'endMin':start+trace.duration_s/60,
            'poses':[[p.x,p.y,p.heading_deg] for p in poses],
            'timesMin':[start+t/60 for t in trace.times_s], 'dynamics_trace':trace_packet(scene,trace)})
        carrefs[rid]=tuple(trace.states[-1][:3]);carposes[rid]=poses[-1]
        return start+trace.duration_s/60

    def release(rid,aid):
        nonlocal clock
        start=carrefs[rid];distance=8.;speed=cfg['tractor']['empty_max_speed_mps']
        trace=integrate_controls(start,(ControlSegment(distance/speed,Control(speed,0.)),),profile(scene),actor_profile_id='tractor:'+rid,
            step_s=step,allow_reverse=True)
        check=checker(rid=rid,contact=aid)
        if not all(check(s) for s in trace.states):return False
        clock=add_car(rid,trace,clock,contact=aid)
        return True

    def tow(aid,goal_pose,kind):
        nonlocal clock
        name=scene.aircraft_by_id[aid].type_name;q=references[aid];L2=cfg['aircraft'][name]['wheelbase_m']
        hitch=(q[0]+L2*math.cos(q[2]),q[1]+L2*math.sin(q[2]),q[2])
        choices=sorted(carrefs,key=lambda rid:math.hypot(carrefs[rid][0]-hitch[0],carrefs[rid][1]-hitch[1]))
        for rid in choices:
            emit(f'{aid}/{kind}：规划车辆{rid}空驶接近与六状态牵引，剩余预算{max(0.,deadline-time.perf_counter()):.1f}s')
            check_empty=checker(rid=rid,contact=aid)
            empty=None
            for dock_distance in (16.,8.,26.):
                staging=(hitch[0]+dock_distance*math.cos(hitch[2]),hitch[1]+dock_distance*math.sin(hitch[2]),hitch[2])
                if not check_empty(staging):continue
                approach=plan_path(carrefs[rid],staging,profile(scene),check_empty,reverse=True,precision=1e-7)
                if approach is not None:
                    docking=ControlSegment(dock_distance/cfg['tractor']['empty_max_speed_mps'],Control(-cfg['tractor']['empty_max_speed_mps'],0.))
                    candidate=integrate_controls(carrefs[rid],tuple(approach.segments)+(docking,),profile(scene),
                        actor_profile_id='tractor:'+rid,step_s=step,allow_reverse=True)
                    if all(check_empty(s) for s in candidate.states):empty=candidate;break
            if empty is None:
                emit(f'  车辆{rid}空驶/倒车对接未找到通过控制与碰撞检查的解')
                continue
            coupled=tuple(empty.states[-1][:3])+tuple(q)
            target=reference_state(scene,goal_pose,name)
            path=plan_path(coupled,target,profile(scene,name,coupled=True),checker(name,rid,aid),reverse=True,tractor_heading=target[2])
            if path is None:
                emit(f'  车辆{rid}对接成功；牵引段未找到通过控制与碰撞检查的解')
                continue
            clock=add_car(rid,empty,clock,contact=aid)
            begin=clock
            clock=add_air_move(aid,kind,path,begin,'document_articulated_tow',rid)
            add_car(rid,path,begin,kind='tow',aid=aid)
            references[aid]=tuple(path.states[-1][3:6]);parked[aid]=body_pose(scene,path.states[-1],name)
            if not release(rid,aid):return False
            if kind=='relocate' and not clear_runway_vehicle(rid,aid):return False
            return True
        return False

    def clear_runway_vehicle(rid,aid):
        nonlocal clock
        name=scene.aircraft_by_id[aid].type_name;start_plane=parked[aid]
        forward=math.radians(start_plane.heading_deg)
        roll_shapes=[aircraft_polygon(scene.aircraft_type(aid),Pose(start_plane.x+d*math.cos(forward),start_plane.y+d*math.sin(forward),start_plane.heading_deg),form='unfolded')
                     for d in range(0,int(runway.takeoff_roll_m+runway.climb_out_m)+2,2)]
        def outside_lane(state):
            shape=tractor_polygon(scene,body_pose(scene,state))
            return all(shape.distance(p)>=scene.clearance_m+.05 for p in roll_shapes)
        if outside_lane(carrefs[rid]):return True
        check=checker(rid=rid,contact=aid)
        car_model=profile(scene);speed=cfg['tractor']['empty_max_speed_mps']
        for side in (1,-1):
            for retreat in (0.,1.,2.):
                for radius in (5.5,6.,6.5,7.,7.25,7.3,7.5,8.):
                    steering=side*math.atan(car_model.L1_m/radius)
                    if abs(steering)>car_model.max_steer_rad:continue
                    segments=[]
                    if retreat:segments.append(ControlSegment(retreat/speed,Control(-speed,0.)))
                    segments.append(ControlSegment(math.pi*radius/speed,Control(speed,steering)))
                    trace=integrate_controls(carrefs[rid],segments,car_model,actor_profile_id='tractor:'+rid,step_s=step,allow_reverse=True)
                    if outside_lane(trace.states[-1]) and all(check(s) for s in trace.states):
                        clock=add_car(rid,trace,clock,contact=aid)
                        emit(f'车辆{rid}按文档转向控制驶离起飞通道')
                        return True
        for side in (1,-1):
            for along in (24.,16.,32.):
                for across in (18.,22.):
                    goal=(runway.entry_pose.x+along,runway.entry_pose.y+side*across,side*math.pi/2)
                    check=checker(rid=rid,contact=aid)
                    if not check(goal) or not outside_lane(goal):continue
                    trace=plan_path(carrefs[rid],goal,profile(scene),check,reverse=True)
                    if trace is not None:
                        clock=add_car(rid,trace,clock,contact=aid)
                        emit(f'车辆{rid}按文档单车模型驶离起飞通道')
                        return True
        return False

    previous=None
    for a in arrival:
        current_aid=a.id;release_time=max(a.arrival_time_min,clock)
        if previous is not None:release_time=max(release_time,previous+scene.recovery_interval_min)
        clock=release_time;start=reference_state(scene,entry,a.type_name)
        trace=integrate_controls(start,(ControlSegment(3./cfg['aircraft'][a.type_name]['taxi_max_speed_mps'],Control(cfg['aircraft'][a.type_name]['taxi_max_speed_mps'],0.)),),
            profile(scene,a.type_name),actor_profile_id=a.id,step_s=step,allow_reverse=False)
        if not all(checker(a.type_name,aid=a.id)(s) for s in trace.states):
            return fail(a.id,'custom_recovery','文档展开轮廓在回收入口直行段被阻挡')
        clock=add_air_move(a.id,'recovery',trace,clock,'document_taxi')
        references[a.id]=tuple(trace.states[-1]);parked[a.id]=body_pose(scene,trace.states[-1],a.type_name)
        if not tow(a.id,scene.slot_by_id[assignment[a.id]].pose,'recovery_tow'):
            return fail(a.id,'custom_recovery_tow',a.id+'：有界文档铰接控制搜索未找到入位/车体净空轨迹')
        recovery_end=moves['recovery_tow:'+a.id].end_min
        rows[a.id]=AircraftSchedule(a.id,assignment[a.id],'',release_time,recovery_end,{}, {},recovery_end,None,None,None,None,recovery_end)
        previous=release_time;clock+=gap
        emit(f'{a.id} 文档铰接入位 {assignment[a.id]}，{recovery_end:.3f}分钟')
    recovery_gate=max(r.recovery_end_min for r in rows.values());resources={}
    for a in arrival:
        work=replace(a,tasks=tuple(t for t in a.tasks if t not in {'W_FOLD','W_UNFOLD'}))
        starts,ends,last=schedule_support_tasks(scene,work,recovery_gate,resources,slot_id=assignment[a.id])
        fold_end=recovery_gate+scene.task_rules.duration('W_FOLD',a)
        unfold_start=fold_end+(.5 if fold_end+.5+scene.task_rules.duration('W_UNFOLD',a)<=last else 0.)
        unfold_end=unfold_start+scene.task_rules.duration('W_UNFOLD',a)
        starts.update(W_FOLD=recovery_gate,W_UNFOLD=unfold_start);ends.update(W_FOLD=fold_end,W_UNFOLD=unfold_end)
        instances={t['jobID']:t['taskID'] for t in scene.metadata['layout_input']['task_instances'][a.id]}
        wings.extend((WingTask(a.id,'fold',recovery_gate,fold_end,parked[a.id],'unfolded','folded',task_id=instances['W_FOLD'],job_id='W_FOLD'),
            WingTask(a.id,'unfold',unfold_start,unfold_end,parked[a.id],'folded','unfolded',task_id=instances['W_UNFOLD'],job_id='W_UNFOLD')))
        rows[a.id]=replace(rows[a.id],task_starts=starts,task_ends=ends,support_end_min=max(last,unfold_end))
    service_gate=max(r.support_end_min for r in rows.values());clock=max(clock,service_gate)
    for a in launch:
        begin=clock
        if not tow(a.id,runway.entry_pose,'relocate'):
            return fail(a.id,'custom_departure_tow',a.id+'：有界文档铰接控制搜索未找到起飞位/脱开轨迹')
        move=moves['relocate:'+a.id];q=references[a.id]
        zero=integrate_controls(q,(),profile(scene,a.type_name),actor_profile_id=a.id,step_s=step)
        add_air_move(a.id,'launch',zero,clock,'document_taxi')
        takeoff_start=max(clock,a.takeoff_time_min or 0.)
        speed=(runway.takeoff_roll_m+runway.climb_out_m)/(runway.launch_duration_min*60)
        trace=integrate_controls(q,(ControlSegment(runway.launch_duration_min*60,Control(speed,0.)),),
            profile(scene,a.type_name,takeoff_speed=speed),actor_profile_id=a.id,step_s=step)
        takeoffs[a.id]=tuple(body_pose(scene,s,a.type_name) for s in trace.states)
        takeoff_traces[a.id]=trace_packet(scene,trace,a.type_name)
        fractions[a.id]=runway.takeoff_roll_m/(runway.takeoff_roll_m+runway.climb_out_m)
        finish=takeoff_start+runway.launch_duration_min
        rows[a.id]=replace(rows[a.id],runway_id=runway.id,launch_slot_id=runway.id,
            relocation_start_min=move.start_min,relocation_end_min=move.end_min,
            launch_move_start_min=clock,launch_move_end_min=clock,launch_start_min=takeoff_start,launch_end_min=finish,finish_min=finish)
        del parked[a.id];clock=finish+gap
        emit(f'{a.id} 文档模型放飞完成 {finish:.3f}分钟')
    allocation=_allocation(scene,assignment,rows,started)
    context={'motion_backend':BACKEND,'arrival_order':[a.id for a in arrival],'launch_order':[a.id for a in launch],
        'initial_wings':{a.id:'unfolded' for a in arrival},'recovery_gate_min':recovery_gate,'service_gate_min':service_gate,
        'takeoff_dynamics_traces':takeoff_traces,'objective_start_min':arrival[0].arrival_time_min,
        'objective_elapsed_min':allocation.makespan_min-arrival[0].arrival_time_min,
        'contact_policy':'Only configured tractor and its own attached aircraft form one assembly; approach/release use the bounded aligned front-gear contact channel.',
        'search_scope':'CP static packing and bounded RK4 control shooting/Hybrid A*; no claim of global optimality'}
    return MissionPlan(scene,allocation,allocation,moves,allocation.makespan_min,True,(),1,time.perf_counter()-started,
        takeoff_tracks=takeoffs,takeoff_roll_fraction=fractions,wing_tasks=tuple(wings),mobile_tracks=tracks,
        mobile_initial_positions=initial_cars,batch_context=context,deadlines=_deadline_report(scene,allocation))
