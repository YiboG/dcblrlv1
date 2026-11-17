"""Mandatory landing waypoints and temporary landing-corridor reservation.

Waypoints are traversed in input-array order, followed by recovery_entry.
The first leg may enter from outside the deck. Once the full footprint has
entered, the usual deck boundary applies. Only recovery operations may use
the corridor until the last aircraft reaches recovery_entry.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

from shapely.geometry import Polygon
from shapely.ops import unary_union

from deck_rl.curves import dubins_path, validate_curvature
from deck_rl.domain import Pose
from .geometry import aircraft_polygon
from .path_network import PathResult

EPS=1e-6


def _source_points(scene):
    geometry=scene.metadata.get('layout_input',{}).get('source_payload',{}).get('baseData',{}).get('geometry',{})
    return geometry.get('keypoints')


def route_nodes(scene):
    raw=_source_points(scene)
    if raw is not None:
        return tuple((str(p['id']),Pose(*p['pose'])) for p in raw
            if p.get('kind')=='recovery_route_node' or str(p['id']).startswith('recovery_route_node_'))
    return tuple((p.id,p.pose) for p in getattr(scene,'keypoints',())
        if p.kind=='recovery_route_node' or p.id.startswith('recovery_route_node_'))


def recovery_start_pose(scene):
    nodes=route_nodes(scene)
    return nodes[0][1] if nodes else next(p.pose for p in scene.keypoints if p.id=='recovery_entry')


def _same(a,b):
    return math.hypot(a.x-b.x,a.y-b.y)<EPS and abs((a.heading_deg-b.heading_deg+180)%360-180)<EPS


def sweep(definition,poses,margin=0.):
    shapes=[aircraft_polygon(definition,p,form='unfolded') for p in poses]
    pieces=list(shapes)
    for a,b,pa,pb in zip(shapes,shapes[1:],poses,poses[1:]):
        angle=abs((pb.heading_deg-pa.heading_deg+180)%360-180)*math.pi/180
        radius=max(math.hypot(x-pa.x,y-pa.y) for x,y in a.exterior.coords)
        pieces.append(a.union(b).convex_hull.buffer(radius*(1-math.cos(angle*.5))+1e-7))
    return unary_union(pieces).buffer(margin)


@dataclass(frozen=True)
class LandingPath:
    path: PathResult
    distances: tuple[float,...]
    deck_entry_distance_m: float
    corridor: object
    swept_body: object


@lru_cache(maxsize=64)
def _landing_path(nodes,entry,definition,deck_points,island_points,clearance):
    waypoints=nodes+(('recovery_entry',entry),)
    poses=[];length=0.;first_leg_end=0
    for index,((_,start),(_,end)) in enumerate(zip(waypoints,waypoints[1:])):
        curve=dubins_path(start,end,definition.min_turn_radius_m,step_m=.25)
        if not validate_curvature(curve,definition.min_turn_radius_m,allow_reverse=False):
            raise ValueError('着舰必经点之间无法满足前进转弯半径约束')
        poses.extend(curve.poses if not poses else curve.poses[1:]);length+=curve.length_m
        if index==0:first_leg_end=len(poses)-1
    if not poses:raise ValueError('着舰必经点未形成有效路径')
    deck=Polygon(deck_points);island=Polygon(island_points)
    admitted=None;distances=[0.]
    for a,b in zip(poses,poses[1:]):distances.append(distances[-1]+math.hypot(b.x-a.x,b.y-a.y))
    # Keep a small interior margin at the airborne/ground transition so the
    # continuous displacement certificate also covers its first ground interval.
    for i,p in enumerate(poses):
        shape=aircraft_polygon(definition,p,form='unfolded')
        if shape.distance(island)<clearance-EPS:
            raise ValueError(f'着舰必经路线与舰岛净空不足：{definition.name}，采样点{i}')
        if admitted is None and deck.covers(shape.buffer(clearance*.5+.15)):
            admitted=i
        if admitted is not None and not deck.covers(shape.buffer(clearance*.5)):
            raise ValueError(f'着舰必经路线进入甲板后再次越界：{definition.name}，采样点{i}')
    if admitted is None or admitted>first_leg_end:
        raise ValueError(f'着舰首段必须在第二个必经点前完全进入甲板：{definition.name}')
    path=PathResult(tuple(k for k,p in waypoints),tuple(poses),length,length/(definition.speed_mps*60),direct=False)
    body=sweep(definition,path.poses)
    return LandingPath(path,tuple(distances),distances[admitted],body.buffer(clearance),body)


def landing_path(scene,kind):
    nodes=route_nodes(scene)
    if not nodes:return None
    active={p.id:p.pose for p in scene.keypoints}
    source=_source_points(scene)
    entry=Pose(*next(p['pose'] for p in source if p['id']=='recovery_entry')) if source is not None else active['recovery_entry']
    for key,pose in (*nodes,('recovery_entry',entry)):
        if key not in active or not _same(pose,active[key]):
            raise ValueError('运行时着舰点位与输入声明不一致：'+key)
    return _landing_path(nodes,entry,scene.aircraft_types[kind],tuple(scene.deck_polygon),tuple(scene.island_polygon),scene.clearance_m)


def recovery_forward(scene,kind,network,handoff,obstacles=()):
    entry=next(p.pose for p in scene.keypoints if p.id=='recovery_entry')
    tail=network.plan_between(entry,handoff,obstacles=obstacles)
    landing=landing_path(scene,kind)
    if landing is None:return tail
    if tail is None or any(landing.swept_body.intersects(p) for p in obstacles):return None
    return PathResult(landing.path.node_ids+('recovery_handoff',),landing.path.poses+tail.poses[1:],
        landing.path.length_m+tail.length_m,landing.path.duration_min+tail.duration_min,False)


def reservation(scene):
    if not route_nodes(scene):return None
    kinds=sorted({a.type_name for a in scene.fleet})
    return unary_union([landing_path(scene,k).corridor for k in kinds])


def parking_allowed(scene,aid,shape):
    corridor=reservation(scene)
    if corridor is None:return True
    last=max(scene.fleet,key=lambda a:(a.recovery_order,a.id)).id
    # The last aircraft reaches its parking location after the protection ends.
    return aid==last or not corridor.intersects(shape)


def movement_times(scene,move):
    """Derive approach/landing endpoints from the source-generated prefix.

    A forged state or context cannot grant an off-deck exemption. Any changed
    or omitted prefix gets no exemption and fails the independent audit.
    """
    if move.kind!='recovery' or not route_nodes(scene):return None
    landing=landing_path(scene,scene.aircraft_by_id[move.aircraft_id].type_name)
    prefix=landing.path.poses
    if len(move.poses)<len(prefix) or any(not _same(a,b) for a,b in zip(prefix,move.poses)):
        return None
    total=sum(math.hypot(b.x-a.x,b.y-a.y) for a,b in zip(move.poses,move.poses[1:]))
    if total<=EPS:return None
    def at(distance):return move.start_min+move.duration_min*distance/total
    return at(landing.deck_entry_distance_m),at(landing.distances[-1])


def reservation_payload(plan):
    if not route_nodes(plan.scenario):return None
    corridor=reservation(plan.scenario)
    times={m.aircraft_id:movement_times(plan.scenario,m) for m in plan.movements.values() if m.kind=='recovery'}
    complete=len(times)==len(plan.scenario.fleet) and all(times.values())
    polygons=[corridor] if corridor.geom_type=='Polygon' else list(corridor.geoms)
    return dict(schema='landing-route-v1',node_ids=[k for k,p in route_nodes(plan.scenario)]+['recovery_entry'],
        protected_until_min=max(t[1] for t in times.values()) if complete else None,
        polygons=[[[x,y] for x,y in p.exterior.coords] for p in polygons],
        clearance_m=plan.scenario.clearance_m,allow_offdeck_initial_entry=True,
        path_model='forward Dubins; source headings, turning radius and declared taxi speed; no aerodynamic landing model')


def poses_before(move,end_min):
    if end_min>=move.end_min:return move.poses
    if end_min<=move.start_min:return (move.poses[0],)
    distances=[0.]
    for a,b in zip(move.poses,move.poses[1:]):distances.append(distances[-1]+math.hypot(b.x-a.x,b.y-a.y))
    limit=distances[-1]*(end_min-move.start_min)/move.duration_min
    result=[move.poses[0]]
    for i in range(1,len(move.poses)):
        a,b=move.poses[i-1],move.poses[i]
        if distances[i]<=limit:result.append(b);continue
        span=distances[i]-distances[i-1]
        f=0. if span<=EPS else (limit-distances[i-1])/span
        result.append(Pose(a.x+f*(b.x-a.x),a.y+f*(b.y-a.y),a.heading_deg+f*((b.heading_deg-a.heading_deg+180)%360-180)))
        break
    return tuple(result)


def audit_landing_route(plan):
    scene=plan.scenario
    if not route_nodes(scene):return dict(status='NOT_APPLIED',issues=[])
    if plan.diagnostic_only:return dict(status='NOT_RUN',issues=['诊断轨迹不能证明全批着舰通道约束'])
    issues=[];corridor=reservation(scene);times={}
    for a in scene.fleet:
        moves=[m for m in plan.movements.values() if m.aircraft_id==a.id and m.kind=='recovery']
        if len(moves)!=1 or movement_times(scene,moves[0]) is None:
            issues.append(f'{a.id}: 未按顺序完整经过着舰必经点并到达recovery_entry');continue
        move=moves[0];times[a.id]=movement_times(scene,move)
        if move.motion_model!='taxi_forward' or move.engine_on is not True or move.wing_form!='unfolded':
            issues.append(f'{a.id}: 着舰段必须使用展开轮廓和前进运动模型')
    if len(times)!=len(scene.fleet):return dict(status='FAIL',issues=issues)
    gate=max(t[1] for t in times.values())
    if plan.batch_context.get('landing_route')!=reservation_payload(plan):
        issues.append('保存的着舰通道/释放门限与源点位及实际轨迹不一致')
    for a in scene.deck_aircraft:
        shape=aircraft_polygon(scene.aircraft_types[a.type_name],scene.slot_by_id[a.slot_id].pose,form=a.wings)
        if corridor.intersects(shape):issues.append(f'{a.id}: 初始停放飞机占用受保护着舰通道')
    for a in scene.fleet:
        row=plan.schedule.schedules.get(a.id)
        if row is None:issues.append(f'{a.id}: 缺少回收时序');continue
        if row.recovery_end_min<gate-EPS:
            detail=plan.batch_context.get('staged_flow',{}).get('aircraft',{}).get(a.id,{})
            sid=detail.get('recovery_slot_id',row.slot_id)
            recovery=[m for m in plan.movements.values() if m.aircraft_id==a.id and m.kind in {'recovery','recovery_tow'}
                and m.end_min<=row.recovery_end_min+EPS]
            actual=max(recovery,key=lambda m:m.end_min).poses[-1] if recovery else scene.slot_by_id[sid].pose
            from .parking_heading import allowed as parking_pose_allowed
            if not parking_pose_allowed(scene,actual,scene.slot_by_id[sid].pose):
                issues.append(f'{a.id}: 回收停放位置/朝向与源阵位及实际轨迹不一致')
            shape=aircraft_polygon(scene.aircraft_type(a.id),actual,form='unfolded')
            if corridor.intersects(shape):issues.append(f'{a.id}@{sid}: 全批着舰完成前占用着舰通道停放')
        for move in (m for m in plan.movements.values() if m.aircraft_id==a.id):
            if move.start_min>=gate-EPS:continue
            if (move.kind in {'recovery','recovery_tow'} and move.start_min>=row.recovery_start_min-EPS
                    and move.end_min<=row.recovery_end_min+EPS):continue
            if corridor.intersects(sweep(scene.aircraft_type(a.id),poses_before(move,gate))):
                issues.append(f'{a.id}/{move.kind}: 全批着舰完成前无关转场占用着舰通道')
    return dict(status='FAIL' if issues else 'PASS',issues=issues,protected_until_min=gate,
        node_ids=[k for k,p in route_nodes(scene)]+['recovery_entry'],
        aircraft_landing_end_min={aid:t[1] for aid,t in times.items()},
        rule='Only landing/recovery evacuation may traverse; no parking/support/unrelated transfer until the last aircraft reaches recovery_entry')
