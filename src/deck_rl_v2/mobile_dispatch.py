"""Explicit tractor dispatch and conservative continuous collision certification.

Tractors are present while idle, start at BaseData positions, and may only
contact their own stationary aircraft during bounded nose coupling operations.
No sampled-only clearance is promoted to PASS.
"""
from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass, replace

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from deck_rl.domain import Pose
from .geometry import aircraft_polygon, collision_form_for_state
from .mission import MissionPlan, PlannedMovement
from .path_network import build_taxi_network, build_tow_network, build_takeoff_track, slot_node
from .simulator import DeckSimulatorV2, Frame, AircraftFrame

EPS = 1e-6


def _frame_without_pair_scan(simulator, time_min):
    """Reuse authoritative interpolation without repeating the O(N²) audit."""
    aircraft={}
    for definition in simulator.scenario.fleet:
        if simulator.plan.batch_context:
            aircraft[definition.id]=simulator._batch_aircraft_frame(definition.id,time_min)[0]
        elif simulator.plan.diagnostic_only:
            aircraft[definition.id]=simulator._diagnostic_frame(definition.id,time_min)
        else:
            aircraft[definition.id]=simulator._aircraft_frame(definition.id,
                simulator.plan.schedule.schedules[definition.id],time_min)[0]
    for occupant in simulator.scenario.deck_aircraft:
        pose=simulator.scenario.slot_by_id[occupant.slot_id].pose
        aircraft[occupant.id]=AircraftFrame(occupant.id,'parked',pose.x,pose.y,pose.heading_deg,
            occupant.slot_id,None,wings=occupant.wings)
    return Frame(time_min,aircraft,(),None)


@dataclass(frozen=True)
class MobileDispatchFailure:
    reason: str
    stage: str = 'mobile_dispatch'
    resource_id: str | None = None
    aircraft_id: str | None = None


def _distance(a, b):
    return math.hypot(b.x-a.x, b.y-a.y)


def _angle(a, b):
    return abs((b-a+180)%360-180)*math.pi/180


def _nose(kind, pose):
    offset = kind.outline_length_m*.5
    angle = math.radians(pose.heading_deg)
    return Pose(pose.x+offset*math.cos(angle), pose.y+offset*math.sin(angle), pose.heading_deg)


def _length(poses):
    return sum(_distance(a,b) for a,b in zip(poses, poses[1:]))


def _times(poses, start, end):
    lengths = [0.]
    for a,b in zip(poses,poses[1:]):
        lengths.append(lengths[-1]+_distance(a,b))
    return [start+(end-start)*v/lengths[-1] if lengths[-1] else start for v in lengths]


def _lerp(poses, times, t):
    if t <= times[0] or len(poses)==1:
        return poses[0]
    if t >= times[-1]:
        return poses[-1]
    i = min(len(poses)-2, max(0,bisect.bisect_right(times,t)-1))
    f = (t-times[i])/max(1e-15,times[i+1]-times[i])
    a,b=poses[i:i+2]
    return Pose(a.x+(b.x-a.x)*f,a.y+(b.y-a.y)*f,
                a.heading_deg+((b.heading_deg-a.heading_deg+180)%360-180)*f)


def _vehicle_shape(scene, pose):
    r=scene.tow_collision_radius_m
    if scene.tow_collision_shape=='circle':
        return Point(pose.x,pose.y).buffer(r,quad_segs=16)
    angle=math.radians(pose.heading_deg)
    return Polygon([(pose.x+x*math.cos(angle)-y*math.sin(angle),
                     pose.y+x*math.sin(angle)+y*math.cos(angle))
                    for x,y in ((r,r),(r,-r),(-r,-r),(-r,r))])


def mobile_resource_footprint(scene, pose):
    """Shared world-space tractor polygon for audit and visual presentation."""
    if scene.metadata.get('motion_backend') == 'document_custom_v1':
        from .custom_config import tractor_polygon
        return tractor_polygon(scene,pose)
    return _vehicle_shape(scene,pose)


def mobile_resource_states(plan, time_min, *, simulator=None, frame=None):
    """Actual states for all tractors, including unused/idle resources.

    Returns ``{resource_id: {pose: Pose, kind: str, aircraftID: str|None}}``.
    Tow poses follow the actual aircraft nose rather than independently
    interpolating the nose samples at a different speed. The optional frame
    is the caller's already generated display frame for this same plan/time.
    """
    if not math.isfinite(time_min) or time_min<0:
        raise ValueError('time_min must be finite and nonnegative')
    base=plan.scenario.metadata.get('basedata',{})
    sites={s['ssitesID']:s for s in base.get('cursite',[])}
    simulator=simulator or DeckSimulatorV2(plan)
    states={}
    for resource in base.get('moveres',[]):
        if resource['type']!='R015':continue
        rid=str(resource['id']);location=sites[resource['cspos']]['location']
        pose=getattr(plan,'mobile_initial_positions',{}).get(rid, Pose(location['x'],location['y'],location['angle']))
        kind='idle';aircraft=None
        for track in sorted((t for t in plan.mobile_tracks if str(t['resourceID'])==rid),key=lambda t:t['startMin']):
            if time_min<track['startMin']:break
            poses=tuple(Pose(*p) for p in track['poses'])
            if time_min<track['endMin'] and track['endMin']>track['startMin']:
                kind=track['kind'];aircraft=track.get('aircraftID')
                if track.get('dynamics_trace') is not None:
                    pose=simulator._document_mobile_tracks[id(track)].pose_at_seconds((time_min-track['startMin'])*60.)
                elif plan.scenario.metadata.get('motion_backend') == 'document_custom_v1':
                    raise ValueError('自定义牵引车轨迹缺少实际时间积分状态，不能用鼻部同航向代替')
                elif kind=='tow':
                    current=(frame if frame is not None else _frame_without_pair_scan(simulator,time_min)).pose(aircraft)
                    if current is None:raise ValueError(f'{rid}: towing aircraft has no pose')
                    pose=_nose(plan.scenario.aircraft_type(aircraft),current)
                else:
                    pose=_lerp(poses,track.get('timesMin') or _times(poses,track['startMin'],track['endMin']),time_min)
                break
            pose=poses[-1]
        states[rid]={'pose':pose,'kind':kind,'aircraftID':aircraft}
    return states


def _point_route(scene, start, goal, obstacles, *, spacing=2.):
    """Holonomic empty tractor route in buffered free space, with safe edges."""
    r=scene.tow_collision_radius_m
    if scene.tow_collision_shape=='square':
        r *= math.sqrt(2)
    free=Polygon(scene.deck_polygon).buffer(-r-scene.clearance_m*.5-.01)
    blocked=[Polygon(scene.island_polygon).buffer(r+scene.clearance_m+.01)]
    blocked.extend(shape.buffer(r+scene.clearance_m+.01) for shape in obstacles if not shape.is_empty)
    free=free.difference(unary_union(blocked))
    valid=prep(free)
    if not valid.covers(Point(start.x,start.y)) or not valid.covers(Point(goal.x,goal.y)):
        return None
    def clear(a,b):
        return valid.covers(LineString(((a.x,a.y),(b.x,b.y))))
    if _distance(start,goal)<=EPS:
        return (start,)
    if clear(start,goal):
        return (start,goal)
    minx,miny,maxx,maxy=free.bounds
    def pose(key):
        return Pose(minx+key[0]*spacing,miny+key[1]*spacing,0.)
    def nearest(p):
        x,y=round((p.x-minx)/spacing),round((p.y-miny)/spacing)
        candidates=[]
        for dx in range(-2,3):
            for dy in range(-2,3):
                key=x+dx,y+dy; q=pose(key)
                if valid.covers(Point(q.x,q.y)) and clear(p,q):
                    candidates.append((_distance(p,q),key))
        return sorted(candidates)[:6]
    starts,goals=nearest(start),dict((k,d) for d,k in nearest(goal))
    if not starts or not goals:
        return None
    queue=[]; costs={}; parent={}
    for d,k in starts:
        costs[k]=d; parent[k]=None
        heapq.heappush(queue,(d+_distance(pose(k),goal),d,k))
    target=None
    for _ in range(60000):
        if not queue: break
        _,cost,key=heapq.heappop(queue)
        if cost > costs[key]+EPS: continue
        if key in goals:
            target=key; break
        a=pose(key)
        for dx,dy in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            neighbor=key[0]+dx,key[1]+dy; b=pose(neighbor)
            if not clear(a,b): continue
            c=cost+_distance(a,b)
            if c+EPS < costs.get(neighbor,math.inf):
                costs[neighbor]=c;parent[neighbor]=key
                heapq.heappush(queue,(c+_distance(b,goal),c,neighbor))
    if target is None: return None
    keys=[]
    while target is not None:
        keys.append(target);target=parent[target]
    points=[start]+[pose(k) for k in reversed(keys)]+[goal]
    # Visibility shortcutting preserves the buffered free-space proof.
    result=[points[0]]; i=0
    while i<len(points)-1:
        j=len(points)-1
        while j>i+1 and not clear(points[i],points[j]):j-=1
        result.append(points[j]);i=j
    return tuple(result)


def dispatch_mobile_resources(plan: MissionPlan, *, progress=None) -> MissionPlan | MobileDispatchFailure:
    """Replan serial departures with actual tractor empty/couple/tow/egress legs.

    Original recovery trajectories and all job durations/dependencies survive.
    All aircraft clocks are delayed for initial tractor repositioning; departure
    movements are rebuilt against the actual remaining parked aircraft.
    """
    if plan.diagnostic_only or not plan.valid:
        return MobileDispatchFailure('A valid complete aircraft candidate is required')
    scene=plan.scenario
    def emit(message):
        if progress is not None:progress(message)
    base=scene.metadata.get('basedata',{})
    vehicles={str(r['id']):r for r in base.get('moveres',[]) if r['type']=='R015'}
    if not any(m.kind=='relocate' for m in plan.movements.values()):
        return replace(plan,mobile_tracks=[])
    if not vehicles or scene.tow_collision_radius_m<=0:
        return MobileDispatchFailure('No configured physical tractor/positive footprint')
    if scene.deck_aircraft:
        return MobileDispatchFailure('Initial static aircraft are not yet supported by serial mobile dispatch')
    sites={s['ssitesID']:s for s in base['cursite']}
    current={rid:getattr(plan,'mobile_initial_positions',{}).get(rid, Pose(*(sites[r['cspos']]['location'][k] for k in ('x','y','angle')))) for rid,r in vehicles.items()}
    if any(float(r.get('speed',0))<=0 for r in vehicles.values()):
        return MobileDispatchFailure('Each tractor requires a positive speed in m/s')
    # Holding places must avoid all previously generated swept aircraft routes.
    swept=[]
    deck=Polygon(scene.deck_polygon);island=Polygon(scene.island_polygon)
    for move in plan.movements.values():
        kind=scene.aircraft_type(move.aircraft_id)
        form='folded' if move.kind=='relocate' else scene.collision_wings
        swept.extend(aircraft_polygon(kind,p,form=form).buffer(.25) for p in move.poses)
    for a in scene.fleet:
        row=plan.schedule.schedules[a.id]
        swept.append(aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[row.slot_id].pose))
    # A waiting tractor must also remain clear when a jet leaves the deck.
    # Candidate exclusion is conservative; the final continuous audit remains
    # authoritative and checks these same departures against every idle car.
    for aid,poses in plan.takeoff_tracks.items():
        kind=scene.aircraft_type(aid)
        extent=math.hypot(kind.length_m,kind.unfolded_span_m or kind.width_m)
        swept.extend(aircraft_polygon(kind,p,form=scene.collision_wings).buffer(.25)
                     for p in poses if deck.distance(Point(p.x,p.y))<extent+scene.tow_collision_radius_m+scene.clearance_m)
    occupied=unary_union(swept)
    radius=scene.tow_collision_radius_m
    candidates=[]
    minx,miny,maxx,maxy=deck.bounds
    for x in range(math.ceil(minx),math.floor(maxx)+1,4):
        for y in range(math.ceil(miny),math.floor(maxy)+1,4):
            p=Pose(float(x),float(y),0.);shape=_vehicle_shape(scene,p)
            if (deck.covers(shape.buffer(scene.clearance_m*.5+.02))
                    and shape.distance(island)>scene.clearance_m+.05
                    and shape.distance(occupied)>scene.clearance_m+.1):
                candidates.append(p)
    tracks=[];holding={};clock=0.
    def add(rid,kind,poses,start,duration,aid=None):
        end=start+duration
        tracks.append({'resourceID':rid,'kind':kind,'aircraftID':aid,
                       'startMin':start,'endMin':end,'poses':[[p.x,p.y,p.heading_deg] for p in poses],
                       'timesMin':_times(poses,start,end)})
        current[rid]=poses[-1]
        return end
    for rid in vehicles:
        emit(f'Tractor {rid}: planning initial repositioning')
        obstacles=[_vehicle_shape(scene,p) for key,p in current.items() if key!=rid]
        answer=None
        for p in sorted(candidates,key=lambda p:_distance(current[rid],p))[:80]:
            if any(_distance(p,h)<2*radius+scene.clearance_m+.1 for h in holding.values()):continue
            route=_point_route(scene,current[rid],p,obstacles)
            if route:
                answer=p,route;break
        if answer is None:
            return MobileDispatchFailure('No safe initial holding place/route outside aircraft sweeps',resource_id=rid)
        point,route=answer
        clock=add(rid,'empty',route,clock,_length(route)/(float(vehicles[rid]['speed'])*60))+.02
        holding[rid]=point
        emit(f'Tractor {rid}: holding ({point.x:.1f},{point.y:.1f}), ready at {clock:.2f} min')
    shift=clock+.05
    rows={aid:replace(row,recovery_start_min=row.recovery_start_min+shift,recovery_end_min=row.recovery_end_min+shift,
        task_starts={k:v+shift for k,v in row.task_starts.items()},task_ends={k:v+shift for k,v in row.task_ends.items()},
        support_end_min=row.support_end_min+shift) for aid,row in plan.schedule.schedules.items()}
    movements={key:replace(m,start_min=m.start_min+shift,end_min=m.end_min+shift)
               for key,m in plan.movements.items() if m.kind=='recovery'}
    clock=max(row.support_end_min for row in rows.values())+.05
    parked={aid:scene.slot_by_id[row.slot_id].pose for aid,row in rows.items()}
    launched=set();takeoffs={};fractions={}
    tow_networks={kind:build_tow_network(scene,kind) for kind in {a.type_name for a in scene.fleet}}
    taxi_networks={kind:build_taxi_network(scene,kind,wings=scene.collision_wings) for kind in tow_networks}
    order=sorted((a for a in scene.fleet if a.launch_required),
                 key=lambda a:(plan.schedule.schedules[a.id].relocation_start_min or 0,a.id))
    for aircraft in order:
        emit(f'{aircraft.id}: planning tractor empty/couple/tow/egress and departure')
        aid=aircraft.id;row=rows[aid];kind=scene.aircraft_types[aircraft.type_name]
        source=parked[aid]; target_id=row.launch_slot_id or row.slot_id
        target=scene.slot_by_id[target_id].pose
        runway=next((r for r in scene.runways if r.id==row.runway_id),None)
        if runway is None:return MobileDispatchFailure('Missing selected runway',aircraft_id=aid)
        plane_obstacles=[aircraft_polygon(scene.aircraft_type(other),pose) for other,pose in parked.items() if other!=aid]
        nose=_nose(kind,source);d=2*radius+scene.clearance_m+.25
        def approaches(p):
            n=_nose(kind,p)
            return tuple(Pose(n.x+d*math.cos(math.radians(p.heading_deg+angle)),
                              n.y+d*math.sin(math.radians(p.heading_deg+angle)),p.heading_deg)
                         for angle in (0,90,-90,45,-45,135,-135,180))
        own=aircraft_polygon(kind,source)
        options=[]
        for rid in vehicles:
            obstacles=plane_obstacles+[own]+[_vehicle_shape(scene,p) for key,p in current.items() if key!=rid]
            for pickup in approaches(source):
                route=_point_route(scene,current[rid],pickup,obstacles)
                if route:options.append((_length(route)/float(vehicles[rid]['speed']),rid,route,pickup))
        if not options:return MobileDispatchFailure('No empty tractor route to pickup',aircraft_id=aid)
        _,rid,route,pickup=min(options,key=lambda o:o[:2]);speed=float(vehicles[rid]['speed'])
        clock=add(rid,'empty',route,clock,_length(route)/(speed*60))
        clock=add(rid,'couple',(pickup,nose),clock,d/(speed*60),aid)
        obstacles=tuple(p.buffer(scene.clearance_m+.1) for p in plane_obstacles+[
            _vehicle_shape(scene,p) for key,p in current.items() if key!=rid])
        tow=tow_networks[aircraft.type_name].shortest_path(slot_node(row.slot_id),slot_node(target_id),obstacles=obstacles)
        if tow is None:return MobileDispatchFailure('No real tow route under serial dispatch',resource_id=rid,aircraft_id=aid)
        # A tractor on the nose travels farther during turns than the aircraft
        # centre. Slow the tow so every segment obeys its declared speed.
        factors=[1.]
        for a,b in zip(tow.poses,tow.poses[1:]):
            distance=_distance(a,b)
            factors.append((distance+kind.outline_length_m*.5*_angle(a.heading_deg,b.heading_deg))/max(distance,1e-12))
        duration=max(tow.duration_min,tow.length_m*max(factors)/(speed*60))
        start=clock;end=start+duration
        movements[f'relocate:{aid}']=PlannedMovement(aid,'relocate',start,end,tuple(tow.poses),tow.length_m,tuple(tow.node_ids))
        noses=tuple(_nose(kind,p) for p in tow.poses)
        clock=add(rid,'tow',noses,start,duration,aid)
        # Tow sample timestamps follow aircraft-centre arc length; interpolation
        # for tow tracks uses the actual aircraft trajectory at arbitrary time.
        tracks[-1]['timesMin']=_times(tow.poses,start,end)
        parked[aid]=target
        obstacles=[aircraft_polygon(scene.aircraft_type(other),pose) for other,pose in parked.items()]
        obstacles.extend(_vehicle_shape(scene,p) for key,p in current.items() if key!=rid)
        exits=[]
        for drop in approaches(target):
            egress=_point_route(scene,drop,holding[rid],obstacles)
            if egress:exits.append((_length(egress),drop,egress))
        if not exits:return MobileDispatchFailure('No post-tow tractor egress',resource_id=rid,aircraft_id=aid)
        _,drop,egress=min(exits,key=lambda item:item[0])
        clock=add(rid,'uncouple',(_nose(kind,target),drop),clock,d/(speed*60),aid)
        clock=add(rid,'empty',egress,clock,_length(egress)/(speed*60))+.02
        plane_obstacles=[aircraft_polygon(scene.aircraft_type(other),pose).buffer(scene.clearance_m+.1)
                         for other,pose in parked.items() if other!=aid]
        plane_obstacles.extend(_vehicle_shape(scene,p).buffer(scene.clearance_m+.1) for p in current.values())
        taxi=taxi_networks[aircraft.type_name].plan_launch(target,runway.entry_pose,runway.heading_deg,
            final_straight_m=scene.launch_final_straight_m,obstacles=tuple(plane_obstacles),
            start_id=slot_node(target_id),goal_id=f'runway:{runway.id}')
        if taxi is None:return MobileDispatchFailure('No launch taxi after tractor egress',aircraft_id=aid)
        taxi_start=clock;taxi_end=clock+taxi.duration_min
        movements[f'launch:{aid}']=PlannedMovement(aid,'launch',taxi_start,taxi_end,tuple(taxi.poses),taxi.length_m,tuple(taxi.node_ids),runway.id)
        finish=taxi_end+runway.launch_duration_min
        rows[aid]=replace(row,relocation_start_min=start,relocation_end_min=end,
            launch_move_start_min=taxi_start,launch_move_end_min=taxi_end,launch_start_min=taxi_end,
            launch_end_min=finish,finish_min=finish)
        takeoffs[aid],fractions[aid]=build_takeoff_track(runway)
        del parked[aid];launched.add(aid);clock=finish+.05
        emit(f'{aid}: tractor {rid} egress complete; departure ends {finish:.2f} min')
    makespan=max(row.finish_min if scene.aircraft_by_id[aid].launch_required else row.support_end_min for aid,row in rows.items())
    schedule=replace(plan.schedule,schedules=rows,makespan_min=makespan,
                     notes=plan.schedule.notes+('Explicit serial tractor dispatch with prepositioning and egress.',))
    result=replace(plan,schedule=schedule,movements=movements,makespan_min=makespan,
        takeoff_tracks=takeoffs,takeoff_roll_fraction=fractions,mobile_tracks=tracks,
        scenario=replace(scene,max_concurrent_movements=1))
    certificate=audit_mobile_dispatch(result)
    if certificate['status']!='PASS':
        return MobileDispatchFailure('; '.join(certificate['issues'][:4]),stage='mobile_audit')
    return result


def audit_mobile_dispatch(plan, mobile_tracks=None):
    """Validate continuity, speed, attachment and every swept vehicle interval.

    On each piecewise-smooth interval an endpoint shape plus a translation /
    angular displacement bound encloses the entire sweep. Adaptive bisection
    only tightens that conservative bound. Failure to prove clearance fails.
    """
    scene=plan.scenario;base=scene.metadata.get('basedata',{})
    vehicles={str(r['id']):r for r in base.get('moveres',[]) if r['type']=='R015'}
    sites={s['ssitesID']:s for s in base.get('cursite',[])}
    tracks=mobile_tracks if mobile_tracks is not None else plan.mobile_tracks
    relocations={m.aircraft_id:m for m in plan.movements.values() if m.kind=='relocate'}
    if not vehicles and not relocations:
        return dict(status='PASS',issues=[],tracks=tracks,assumptions=['No mobile vehicles or towing movements exist.'])
    if not tracks and relocations:return dict(status='NOT_IMPLEMENTED',issues=['No explicit tractor trajectories'],tracks=[])
    if not hasattr(plan, 'makespan_min'):
        return dict(status='NOT_IMPLEMENTED',issues=['Complete aircraft timing is required to certify idle vehicle clearance.'],tracks=tracks)
    if scene.tow_collision_radius_m<=0:
        return dict(status='NOT_IMPLEMENTED',issues=['No positive tractor footprint radius'],tracks=tracks)
    issues=[];by_resource={rid:[] for rid in vehicles};coverage={};knots={0.,plan.makespan_min}
    simulator=DeckSimulatorV2(plan)
    for item in tracks:
        rid=str(item.get('resourceID'))
        if rid not in vehicles:
            issues.append(f'Unknown tractor {rid}');continue
        try:
            poses=tuple(Pose(*p) for p in item['poses']);start=float(item['startMin']);end=float(item['endMin'])
            times=tuple(item.get('timesMin') or _times(poses,start,end))
            if (not poses or len(times)!=len(poses) or end<start or start<0 or end>plan.makespan_min+EPS
                    or not all(math.isfinite(v) for v in (start,end,*times,*(n for p in poses for n in (p.x,p.y,p.heading_deg))))
                    or abs(times[0]-start)>EPS or abs(times[-1]-end)>EPS
                    or any(b<a for a,b in zip(times,times[1:]))):raise ValueError('invalid times/poses')
            kind=item['kind'];aid=item.get('aircraftID')
            if kind not in {'empty','tow','couple','uncouple'}:raise ValueError('unknown operation')
            speed=float(vehicles[rid].get('speed',0))
            if speed<=0:raise ValueError('nonpositive speed')
            if kind=='tow':
                movement=relocations.get(aid)
                if movement is None or abs(movement.start_min-start)>EPS or abs(movement.end_min-end)>EPS:raise ValueError('tow does not match relocation times')
                expected=tuple(_nose(scene.aircraft_type(aid),p) for p in movement.poses)
                if len(expected)!=len(poses) or any(_distance(a,b)>EPS for a,b in zip(expected,poses)):raise ValueError('tow does not follow aircraft nose')
                coverage[aid]=coverage.get(aid,0)+1
                for a,b,ta,tb in zip(movement.poses,movement.poses[1:],times,times[1:]):
                    bound=_distance(a,b)+scene.aircraft_type(aid).outline_length_m*.5*_angle(a.heading_deg,b.heading_deg)
                    if bound>speed*(tb-ta)*60+EPS:raise ValueError('tractor turning speed exceeded')
            elif any(_distance(a,b)>speed*(tb-ta)*60+EPS for a,b,ta,tb in zip(poses,poses[1:],times,times[1:])):raise ValueError('tractor speed exceeded')
            if kind in {'couple','uncouple'}:
                if aid not in scene.aircraft_by_id or len(poses)!=2:raise ValueError('invalid coupling operation')
                a=_frame_without_pair_scan(simulator,start).pose(aid);b=_frame_without_pair_scan(simulator,max(start,math.nextafter(end,start))).pose(aid)
                if a is None or b is None or _distance(a,b)>EPS or _angle(a.heading_deg,b.heading_deg)>EPS:raise ValueError('coupling aircraft is not stationary')
                if any(m.aircraft_id==aid and min(m.end_min,end)>max(m.start_min,start)+EPS
                       for m in plan.movements.values()):raise ValueError('coupling overlaps aircraft movement')
                row=plan.schedule.schedules[aid]
                if row.launch_start_min is not None and min(row.launch_end_min,end)>max(row.launch_start_min,start)+EPS:
                    raise ValueError('coupling overlaps takeoff')
                nose=_nose(scene.aircraft_type(aid),a);limit=2*scene.tow_collision_radius_m+scene.clearance_m+.25
                expected_nose=poses[-1] if kind=='couple' else poses[0]
                if _distance(expected_nose,nose)>EPS or any(_distance(p,nose)>limit+EPS for p in poses):raise ValueError('coupling outside bounded nose zone')
            parsed={**item,'_poses':poses,'_times':times};by_resource[rid].append(parsed);knots.update(times)
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            issues.append(f'{rid}: {exc}')
    initial={}
    for rid,resource in vehicles.items():
        p=sites[resource['cspos']]['location'];initial[rid]=getattr(plan,'mobile_initial_positions',{}).get(rid,Pose(p['x'],p['y'],p['angle']))
        previous=initial[rid];free=0.
        by_resource[rid].sort(key=lambda t:t['startMin'])
        for track in by_resource[rid]:
            if track['startMin']<free-EPS:issues.append(f'{rid}: overlapping assignments')
            if _distance(previous,track['_poses'][0])>EPS:issues.append(f'{rid}: teleportation between assignments')
            if _angle(previous.heading_deg,track['_poses'][0].heading_deg)>EPS:issues.append(f'{rid}: heading discontinuity between assignments')
            previous=track['_poses'][-1];free=track['endMin']
    for aid in relocations:
        if coverage.get(aid,0)!=1:issues.append(f'{aid}: relocation requires exactly one tractor')
    if issues:return dict(status='FAIL',issues=issues,tracks=tracks)
    # Split at every movement interpolation breakpoint and every state change.
    for movement in plan.movements.values():
        knots.update(_times(movement.poses,movement.start_min,movement.end_min))
    for row in plan.schedule.schedules.values():
        knots.update(v for v in (row.recovery_start_min,row.recovery_end_min,row.relocation_start_min,row.relocation_end_min,
            row.launch_move_start_min,row.launch_move_end_min,row.launch_start_min,row.launch_end_min) if v is not None)
        track=plan.takeoff_tracks.get(row.aircraft_id,())
        if track and row.launch_start_min is not None:
            knots.update(row.launch_start_min+(row.launch_end_min-row.launch_start_min)*i/max(1,len(track)-1) for i in range(len(track)))
    knots=sorted(t for t in knots if 0<=t<=plan.makespan_min)
    def resource_state(rid,t):
        previous=initial[rid]
        for track in by_resource[rid]:
            if t<track['startMin']:return previous,None
            if t<track['endMin'] and track['endMin']>track['startMin']:
                if track['kind']=='tow':
                    pose=_frame_without_pair_scan(simulator,t).pose(track['aircraftID'])
                    if pose is not None:return _nose(scene.aircraft_type(track['aircraftID']),pose),track
                return _lerp(track['_poses'],track['_times'],t),track
            previous=track['_poses'][-1]
        return previous,None
    deck=Polygon(scene.deck_polygon);island=Polygon(scene.island_polygon);clearance=scene.clearance_m
    checks=0
    def interval(left,right,depth=0):
        nonlocal checks
        checks+=1
        # Right-open avoids replacing a departing aircraft by its launched state
        # before certifying the final continuous interval.
        end=math.nextafter(right,left) if right>left else right
        frames=(_frame_without_pair_scan(simulator,left),_frame_without_pair_scan(simulator,end))
        cars={};bounds={};active={}
        for rid in vehicles:
            a,operation=resource_state(rid,left);b,_=resource_state(rid,end)
            bound=_distance(a,b)
            if operation and operation['kind']=='tow':
                aid=operation['aircraftID'];pa=frames[0].pose(aid);pb=frames[1].pose(aid)
                if pa is not None and pb is not None:bound=_distance(pa,pb)+scene.aircraft_type(aid).outline_length_m*.5*_angle(pa.heading_deg,pb.heading_deg)
            if scene.tow_collision_shape=='square':bound+=scene.tow_collision_radius_m*math.sqrt(2)*_angle(a.heading_deg,b.heading_deg)
            cars[rid]=_vehicle_shape(scene,a);bounds[rid]=bound;active[rid]=operation
        unresolved=[]
        for rid,shape in cars.items():
            # GEOS round buffers are inscribed regular arcs. A factor above
            # sec(pi/64) encloses the requested displacement disk rather than
            # allowing an approximation sliver outside the certified deck.
            if not deck.covers(shape.buffer((bounds[rid]+clearance*.5)*1.002)) or shape.distance(island)<bounds[rid]+clearance-EPS:
                unresolved.append(f'{rid}: deck/island swept clearance near {left:.6f}')
            for aid,item in frames[0].aircraft.items():
                if item.x is None:continue
                operation=active[rid]
                if operation and operation.get('aircraftID')==aid and operation['kind'] in {'tow','couple','uncouple'}:continue
                other=frames[1].aircraft[aid]
                if other.x is None:continue
                definition=scene.aircraft_type(aid);pa=Pose(item.x,item.y,item.heading_deg or 0);pb=Pose(other.x,other.y,other.heading_deg or 0)
                form=collision_form_for_state(item.state,scene.collision_wings,wings=item.wings)
                body=aircraft_polygon(definition,pa,form=form)
                outline=definition.outline_points(form)
                if outline:
                    cx=.5*(min(x for x,y in outline)+max(x for x,y in outline))
                    cy=.5*(min(y for x,y in outline)+max(y for x,y in outline))
                    radius=max(math.hypot(x-cx,y-cy) for x,y in outline)
                else:
                    radius=math.hypot(definition.length_m,definition.unfolded_span_m or definition.width_m)
                bound=_distance(pa,pb)+radius*_angle(pa.heading_deg,pb.heading_deg)
                if shape.distance(body)<bounds[rid]+bound+clearance-EPS:unresolved.append(f'{rid}/{aid}: swept clearance near {left:.6f}')
            for other in vehicles:
                if other<=rid:continue
                if shape.distance(cars[other])<bounds[rid]+bounds[other]+clearance-EPS:unresolved.append(f'{rid}/{other}: tractor swept clearance near {left:.6f}')
        if not unresolved:return True
        if depth>=18 or right-left<=1e-8:
            issues.extend(unresolved[:3]);return False
        middle=(left+right)/2
        return interval(left,middle,depth+1) and interval(middle,right,depth+1)
    for left,right in zip(knots,knots[1:]):
        if not interval(left,right):break
    if not knots or len(knots)==1:interval(0.,0.)
    return dict(status='FAIL' if issues else 'PASS',issues=issues,tracks=tracks,
        continuous_intervals_checked=checks,
        assumptions=['Circle/square tractor is centred at the aircraft nose when attached.',
                     'Couple/uncouple permits contact only with its own stationary aircraft in a bounded nose zone.',
                     'Empty tractors are holonomic; BaseData speed is interpreted as m/s.'],
        certification='Conservative swept displacement bounds with adaptive interval subdivision; idle tractors included.')
