"""Explicit document parameters and coordinate-reference conversions."""
from __future__ import annotations

import copy
import math
from dataclasses import replace

from shapely.geometry import Polygon
from deck_rl.domain import Pose
from .document_dynamics import DocumentDynamicsProfile

BACKEND = 'document_custom_v1'


def configuration(scene):
    raw = scene.metadata.get('custom_dynamics')
    if not isinstance(raw, dict):
        raise ValueError('当前输入没有文档动力学配置，请选择layout_input_15ac_document_dynamics.json或3机文档示例')
    if raw.get('schema') != BACKEND or raw.get('model') != 'articulated_kinematics':
        raise ValueError('仅支持document_custom_v1的文档六状态铰接运动学；未闭合的受力方程不能自动替代')
    return raw


def _positive(raw, key):
    v = raw.get(key)
    if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f'文档模型参数{key}必须为显式正数')
    return float(v)


def _vector(raw, key):
    v = raw.get(key)
    if not isinstance(v, (tuple,list)) or len(v) != 2 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in v):
        raise ValueError(f'文档模型参数{key}必须为显式二维向量')
    return tuple(v)


def prepare_custom_scenario(scene):
    cfg = configuration(scene)
    if cfg.get('ignore_tractor_collision') is not False:
        raise ValueError('自定义文档模式需要启用牵引车矩形碰撞检测：ignore_tractor_collision应为false')
    contact=cfg.get('contact_policy',{})
    if contact.get('attached_pair_self_contact') is not True:
        raise ValueError('文档无杆夹持模型需要显式声明自身挂接接触策略')
    for key in ('approach_max_joint_longitudinal_m','approach_max_lateral_m','approach_max_heading_error_deg'):
        _positive(contact,key)
    if not isinstance(contact.get('approach_min_joint_longitudinal_m'),(float,int)) or not math.isfinite(contact['approach_min_joint_longitudinal_m']):
        raise ValueError('接近通道纵向下界必须显式给定')
    _positive(cfg, 'integration_step_s')
    _positive(cfg, 'endpoint_position_tolerance_m')
    _positive(cfg, 'endpoint_heading_tolerance_deg')
    car = cfg.get('tractor', {})
    for key in ('wheelbase_m','empty_max_speed_mps','tow_max_speed_mps','max_reverse_speed_mps','max_steer_deg'):
        _positive(car,key)
    if car['max_steer_deg'] >= 90:
        raise ValueError('牵引车最大转角必须小于90度')
    _vector(car,'body_center_from_rear_axle_m')
    shape = Polygon(car.get('outline_points_m', ()))
    if not shape.is_valid or shape.area <= 0:
        raise ValueError('文档牵引车碰撞多边形无效')
    for name in scene.aircraft_types:
        if name not in cfg.get('aircraft', {}):
            raise ValueError(f'文档模型缺少{name}的参数')
        a = cfg['aircraft'][name]
        for key in ('wheelbase_m','taxi_max_speed_mps','taxi_max_steer_deg','tow_max_articulation_deg'):
            _positive(a,key)
        if a['taxi_max_steer_deg'] >= 90 or a['tow_max_articulation_deg'] >= 90:
            raise ValueError('转角和铰接角限制必须小于90度')
        _vector(a,'reference_from_body_center_m')
    metadata = copy.deepcopy(scene.metadata)
    metadata['motion_backend'] = BACKEND
    return replace(scene,metadata=metadata)


def profile(scene, type_name=None, *, coupled=False, takeoff_speed=None):
    cfg=configuration(scene);car=cfg['tractor'];a=cfg['aircraft'].get(type_name)
    if coupled:
        L1=car['wheelbase_m'];L2=a['wheelbase_m'];speed=car['tow_max_speed_mps'];reverse=car['max_reverse_speed_mps'];steer=car['max_steer_deg']
        actor='tractor+'+type_name
    elif a is not None:
        L1=a['wheelbase_m'];L2=None;speed=takeoff_speed or a['taxi_max_speed_mps'];reverse=0.;steer=a['taxi_max_steer_deg'];actor='taxi:'+type_name
    else:
        L1=car['wheelbase_m'];L2=None;speed=car['empty_max_speed_mps'];reverse=speed;steer=car['max_steer_deg'];actor='tractor-empty'
    source=cfg['source_document']
    return DocumentDynamicsProfile(actor,float(L1),None if L2 is None else float(L2),float(speed),float(reverse),
        math.radians(steer),'document_equations_with_explicit_layout_engineering_assumptions',
        source_document=source['path'],source_paragraph_zero_based=240,source_sha256=source['sha256'])


def reference_state(scene, pose, type_name=None):
    if type_name is None:
        offset=configuration(scene)['tractor']['body_center_from_rear_axle_m'];sign=-1
    else:
        offset=configuration(scene)['aircraft'][type_name]['reference_from_body_center_m'];sign=1
    angle=math.radians(pose.heading_deg);dx,dy=offset
    return (pose.x+sign*(dx*math.cos(angle)-dy*math.sin(angle)),
            pose.y+sign*(dx*math.sin(angle)+dy*math.cos(angle)),angle)


def body_pose(scene,state,type_name=None):
    if type_name is None:
        x,y,angle=state[:3];offset=configuration(scene)['tractor']['body_center_from_rear_axle_m'];sign=1
    else:
        x,y,angle=state[3:6] if len(state)==6 else state[:3]
        offset=configuration(scene)['aircraft'][type_name]['reference_from_body_center_m'];sign=-1
    dx,dy=offset
    return Pose(x+sign*(dx*math.cos(angle)-dy*math.sin(angle)),y+sign*(dx*math.sin(angle)+dy*math.cos(angle)),math.degrees(angle)%360)


def trace_packet(scene,trace,type_name=None):
    if type_name is None:
        component='tractor';offset=configuration(scene)['tractor']['body_center_from_rear_axle_m']
    else:
        component='aircraft';offset=[-v for v in configuration(scene)['aircraft'][type_name]['reference_from_body_center_m']]
    return {'trace':trace.to_dict(),'component':component,'body_offset_m':list(offset)}


def tractor_polygon(scene,pose):
    points=configuration(scene)['tractor']['outline_points_m'];t=math.radians(pose.heading_deg);c,s=math.cos(t),math.sin(t)
    return Polygon([(pose.x+x*c-y*s,pose.y+x*s+y*c) for x,y in points])
