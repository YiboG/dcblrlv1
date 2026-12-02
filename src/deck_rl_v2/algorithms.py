"""Explicit algorithm selection and source-authoritative business capabilities.

No source field selects an implementation. A direct entry point is bound to
one registered algorithm and rejects business constraints it cannot enforce.
"""
from __future__ import annotations

from functools import wraps
import importlib
import json
import hashlib
from pathlib import Path

SCHEMA='deck.algorithm-execution.v1'
_ALGORITHM_METADATA={
    'two_phase_cp':dict(label='两阶段 CP-SAT（分配→路径重排）',module='two_phase',function='solve_two_phase_scenario',
        flows={'two_site_support'},stages=['CP-SAT recovery/prelaunch assignment and operation schedule (greedy hints only)',
            'occupancy-aware physical paths and rescheduling', 'execution audit']),
    'single_phase_hybrid':dict(label='单阶段混合搜索（对照）',module='pipeline',function='solve_scenario',
        flows={'two_site_support'},stages=['CP-SAT and deterministic incumbent search','route repair','execution audit']),
    'batch_cmax_cp':dict(label='路径目录 Cmax CP-SAT',module='batch_solver',function='solve_batch_scenario',
        flows={'batch_one_stop','batch_multi_site','batch_free_recovery'},stages=['finite route catalog','joint assignment and batch Cmax CP-SAT','execution audit']),
    'batch_route_rl':dict(label='整批强化学习引导搜索',module='batch_rl',function='solve_batch_rl_scenario',
        flows={'batch_one_stop','batch_free_recovery'},stages=['finite route catalog','masked policy training and frozen rollout','execution audit']),
    'masked_ppo_curve_rrt':dict(label='掩码 PPO + 曲率 RRT',module='paper_ppo_rrt',function='solve_ppo_rrt_scenario',
        flows={'batch_one_stop','batch_multi_site','batch_free_recovery','civil_airport'},stages=['frozen masked PPO search','curve RRT','execution audit']),
    'static_deck_v1':dict(label='启发式静态联合调度',module='paper_ppo_rrt',function='solve_static_deck_scenario',
        flows={'static_deck'},stages=['finite route catalogue','optional-wing recovery and service event search',
            'curve RRT','independent certification and best-incumbent optimization']),
    'static_deck_rl_v1':dict(label='强化学习引导静态联合调度',module='paper_ppo_rrt',function='solve_static_deck_rl_scenario',
        flows={'static_deck'},stages=['shared optional-wing event candidate catalogue',
            'versioned learned branch ordering before branch limits','curve RRT',
            'independent certification and best-incumbent optimization']),
    'occupancy_route_cp':dict(label='占用避障 CP 分配与重规划',module='staged_solver',function='solve_staged_scenario',
        flows={'four_stage'},stages=['route catalog and access corridor','CP assignment with occupancy-aware route repair',
            'serial support policy and final prelaunch work','forward departure and execution audit']),
    'document_control_search':dict(label='文档运动学控制搜索',module='custom_solver',function='solve_custom_scenario',
        flows={'batch_one_stop'},stages=['bounded static assignment','RK4 articulated control search','execution audit']),
    'rolling_serial_policy':dict(label='逐机串行规则搜索',module='rolling_solver',function='solve_rolling_scenario',
        flows={'serial_one_stop'},stages=['serial recovery/support/departure policy','physical route search','execution audit']),
}
DEFAULT_ALGORITHM = 'static_deck_v1'
ALGORITHMS = {
    key: _ALGORITHM_METADATA[key]
    for key in (DEFAULT_ALGORITHM, 'static_deck_rl_v1')
}
LEGACY_LABELS={'两阶段（回收位→起飞位）':'two_phase_cp','单阶段（对照）':'single_phase_hybrid',
               '自定义动力学模型':'document_control_search',
               '纯启发式三级分配 + 曲率 RRT 路径规划':'static_deck_v1',
               '静态链 RL 分支排序 + 精确回溯执行':'static_deck_rl_v1'}
FLOW_LABELS={'two_site_support':'回收/保障停位→起飞前停位→放飞', 'batch_one_stop':'整批回收→原位保障→放飞',
             'static_deck':'静态调度 v1：回收停放→拆分保障→暖机放飞',
             'four_stage':'回收布列→保障站→起飞前停机最后保障→滑行放飞','serial_one_stop':'逐机回收→原位保障→放飞'}


def _recorded_algorithm_id(value):
    if value in _ALGORITHM_METADATA:return value
    if value in LEGACY_LABELS:return LEGACY_LABELS[value]
    for key,item in _ALGORITHM_METADATA.items():
        if value==item['label']:return key
    raise ValueError(f'未知求解算法：{value!r}')


def algorithm_id(value):
    selected = _recorded_algorithm_id(value)
    if selected not in ALGORITHMS:
        raise ValueError(f'求解算法 {selected} 已停用。可选算法：{algorithm_help()}')
    return selected


def algorithm_help():
    return '；'.join(f"{key}={item['label']}" for key, item in ALGORITHMS.items())


def business_flow(scene):
    if 'civil_airport' in scene.metadata:
        return {'id':'civil_airport','label':'民用机场进场→地面保障→顺序离场','source_scheduling_mode':'civil_airport'}
    from .recovery_parking import continuous_free_recovery, has_free_recovery_sites
    geometry=scene.metadata.get('layout_input',{}).get('source_payload',{}).get('baseData',{}).get('geometry',{})
    mode=geometry.get('simulation',{}).get('scheduling_mode','two_phase')
    if scene.metadata.get('static_schedule_v1') is not None:
        label = ('静态轮转：初始甲板机等待→新增飞机回收→原初始机放飞'
                 if scene.metadata['static_schedule_v1'].get('launch_initial_after_recovery')
                 else FLOW_LABELS['static_deck'])
        return {'id':'static_deck','label':label,'source_scheduling_mode':mode}
    mapping={'two_phase':'two_site_support','batch':'batch_one_stop','staged_batch':'four_stage','rolling_serial':'serial_one_stop'}
    if mode=='batch' and (has_free_recovery_sites(scene) or continuous_free_recovery(scene)):
        policy='multi_site' if geometry.get('batch', {}).get('multi_site_support') else 'one_fixed_support_stop'
        return {'id':'batch_free_recovery','label':'整批混合布列→固定阵位保障→放飞','source_scheduling_mode':mode,
                'support_policy':policy}
    if mode=='batch' and geometry.get('batch', {}).get('multi_site_support'):
        return {'id':'batch_multi_site','label':'整批回收→多阵位保障→放飞','source_scheduling_mode':mode,
                'support_policy':'multi_site'}
    return {'id':mapping.get(mode,'unsupported:'+str(mode)),'label':FLOW_LABELS.get(mapping.get(mode),'未知业务流程'),
            'source_scheduling_mode':mode}


def record(scene,selected,executed=None,status='rejected',reason=None):
    return dict(schema=SCHEMA,selected_algorithm=selected,executed_algorithm=executed,
        business_flow=business_flow(scene),status=status,reason=reason,
        source_sha256=scene.metadata.get('layout_input',{}).get('source_sha256'),
        business_input_sha256=business_input_hash(scene),
        stages=list(_ALGORITHM_METADATA[selected]['stages']),provenance='explicit_selection')


def business_input_hash(scene):
    payload=scene.metadata.get('layout_input',{}).get('source_payload')
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()


class UnsupportedAlgorithmError(ValueError):
    def __init__(self,scene,selected,reason):
        self.execution=record(scene,selected,reason=reason)
        super().__init__(f"算法“{_ALGORITHM_METADATA[selected]['label']}”不支持业务“{business_flow(scene)['label']}”：{reason}")


def validate_selection(scene,selected):
    return _validate_business_selection(scene, algorithm_id(selected))


def _validate_business_selection(scene, selected):
    flow=business_flow(scene)['id']
    layout=scene.metadata.get('layout_input',{})
    availability=layout.get('availability_windows_min',{})
    site_availability=layout.get('site_availability_windows_min',{})
    stage_intervals=layout.get('stage_intervals_min',{})
    if selected=='batch_cmax_cp' and (any(availability.values()) or any(site_availability.values())
                                         or any(float(value) > 0 for value in stage_intervals.values())):
        raise UnsupportedAlgorithmError(
            scene,selected,
            '逐机/阵位保障可用时间窗及阶段间隔当前由 PPO + 曲率 RRT 的事件调度器执行；路径目录 Cmax CP-SAT 尚未接入该约束')
    from .recovery_parking import continuous_free_recovery
    static_algorithms = {'static_deck_v1', 'static_deck_rl_v1'}
    if flow == 'static_deck' and selected not in static_algorithms:
        raise UnsupportedAlgorithmError(
            scene,selected,
            '输入声明了 static_schedule_v1，只能由已注册的静态启发式或静态链 RL 算法执行；其它算法会忽略 F1–F6 约束')
    if selected in static_algorithms and flow != 'static_deck':
        raise UnsupportedAlgorithmError(scene,selected,'该算法要求输入包含 baseData.geometry.static_schedule_v1')
    if flow == 'static_deck':
        static = scene.metadata['static_schedule_v1']
        if static.get('ground_movement_policy') != 'self_taxi_outside_support':
            if (any(not aircraft.launch_required for aircraft in scene.fleet)
                    and not static.get('launch_initial_after_recovery')):
                raise UnsupportedAlgorithmError(scene, selected, '逐机选择放飞要求静态自行滑行流程')
            if static.get('allow_same_site_departure'):
                raise UnsupportedAlgorithmError(scene, selected, '在起飞位原地暖车放飞要求静态自行滑行流程')
    if continuous_free_recovery(scene) and selected not in {'batch_cmax_cp','masked_ppo_curve_rrt',*static_algorithms}:
        raise UnsupportedAlgorithmError(scene,selected,'该算法未接入连续自由回收位姿采样')
    geometry=scene.metadata.get('layout_input',{}).get('source_payload',{}).get('baseData',{}).get('geometry',{})
    if geometry.get('batch', {}).get('multi_site_support') and selected not in {'batch_cmax_cp','masked_ppo_curve_rrt',*static_algorithms}:
        raise UnsupportedAlgorithmError(scene,selected,'该算法未接入多阵位保障访问链、任务站位选择与资源复核')
    if geometry.get('batch', {}).get('fixed_heading_alternatives',1)>1 and selected not in {'batch_cmax_cp','batch_route_rl','masked_ppo_curve_rrt',*static_algorithms}:
        raise UnsupportedAlgorithmError(scene,selected,'该算法不支持多个停放朝向候选')
    if geometry.get('staged_flow') and flow!='four_stage':
        raise UnsupportedAlgorithmError(scene,selected,'staged_flow四阶段约束与业务流程标识不一致，不能忽略这些约束')
    if geometry.get('parking_heading') and selected not in {'batch_cmax_cp','batch_route_rl','masked_ppo_curve_rrt',*static_algorithms}:
        raise UnsupportedAlgorithmError(scene,selected,'该算法未接入自由停放朝向搜索，不能静默按固定朝向处理此输入')
    if flow not in _ALGORITHM_METADATA[selected]['flows']:
        missing=('缺少独立保障站与起飞前停位分配、两次转场、最后保障及阶段门限建模能力'
                 if flow=='four_stage' else '尚未实现该业务的全批/逐机阶段门限、资源与停位占用约束')
        raise UnsupportedAlgorithmError(scene,selected,missing+'；未调用其他求解算法')
    from .landing_route import route_nodes
    if route_nodes(scene) and selected not in {'batch_cmax_cp','batch_route_rl','masked_ppo_curve_rrt','occupancy_route_cp'}:
        raise UnsupportedAlgorithmError(scene,selected,'尚未实现着舰必经点路径与全批着舰前的通道保护；不允许忽略或切换算法')
    custom=bool(geometry.get('custom_dynamics') or scene.metadata.get('required_motion_backend')=='document_custom_v1')
    if custom != (selected=='document_control_search'):
        raise UnsupportedAlgorithmError(scene,selected,'输入运动学模型与算法能力不兼容；文档控制搜索要求显式文档参数，其他算法暂不支持该模型')
    if selected=='occupancy_route_cp':
        cfg=scene.metadata['layout_input']['source_payload']['baseData']['geometry'].get('staged_flow',{})
        if (len(cfg.get('support_slot_ids',()))!=1 or cfg.get('reuse_recovery_for_prelaunch') is not True
                or cfg.get('final_support_jobs')!=['W_UNFOLD']):
            raise UnsupportedAlgorithmError(scene,selected,
                '当前策略仅支持一个共享保障站、显式回收位复用为起飞前停位，以及最后W_UNFOLD；尚缺多保障站分配和独立起飞前位分配能力')
    return selected


def algorithm_capability(scene, selected) -> dict:
    """Expose load success and selected-algorithm capability as separate states."""
    selected = algorithm_id(selected)
    try:
        validate_selection(scene, selected)
    except UnsupportedAlgorithmError as error:
        return {
            "status": "capability_mismatch",
            "selected_algorithm": selected,
            "reason": str(error),
            "execution": error.execution,
        }
    return {
        "status": "ready",
        "selected_algorithm": selected,
        "execution": record(scene, selected, None, "ready"),
    }


def algorithm_entry(bound_id):
    def decorate(function):
        @wraps(function)
        def run(scene,*args,**kwargs):
            selected=algorithm_id(kwargs.get('algorithm',bound_id))
            if selected!=bound_id:
                raise UnsupportedAlgorithmError(scene,selected,f'该入口仅执行{bound_id}，请调用显式算法分派入口')
            validate_selection(scene,selected)
            report=function(scene,*args,**kwargs)
            report.execution=record(scene,selected,bound_id,'passed' if report.feasible else 'failed')
            return report
        return run
    return decorate


def solve_with_algorithm(scene,*,algorithm,**kwargs):
    selected=validate_selection(scene,algorithm)
    from .physical_constraints import attach_physical_constraints
    scene=attach_physical_constraints(scene)
    item=ALGORITHMS[selected]
    function=getattr(importlib.import_module('deck_rl_v2.'+item['module']),item['function'])
    return function(scene,algorithm=selected,**kwargs)


def execution_record(report):
    if report.execution:return report.execution
    # Historical signatures identify an implementation, never the user's choice.
    solver=report.allocation.solver
    actual=('occupancy_route_cp' if solver=='four-stage-route-cp' else 'batch_cmax_cp' if solver=='batch-route-cp'
        else 'document_control_search' if solver=='document-custom-rk4' else None)
    return dict(schema='historical_unknown',selected_algorithm=None,executed_algorithm=actual,
        business_flow=business_flow(report.scenario),status='historical',provenance='historical_solver_signature',
        reason='历史文件未记录用户选择的算法，不能据JSON或界面名称倒推')


def execution_text(data):
    def label(key):
        value=data.get(key)
        pending = {'rejected', 'capability_mismatch', 'ready'}
        return _ALGORITHM_METADATA.get(value,{}).get(
            'label',
            value or ('未执行' if key == 'executed_algorithm' and data.get('status') in pending else '历史未知'),
        )
    return f"所选算法：{label('selected_algorithm')}；实际算法：{label('executed_algorithm')}；业务：{data['business_flow']['label']}"


def execution_label(report):
    return execution_text(execution_record(report))


def restore_execution(scene,*payloads):
    values=[p.get('execution') for p in payloads]
    if not any(v and v.get('schema')==SCHEMA for v in values):return {}
    if any(v!=values[0] for v in values):raise ValueError('保存文件的算法执行记录不一致')
    value = values[0]
    selected = _recorded_algorithm_id(value['selected_algorithm'])
    _validate_business_selection(scene, selected)
    if (value.get('executed_algorithm')!=selected or value.get('business_flow')!=business_flow(scene)
            or value.get('source_sha256')!=scene.metadata.get('layout_input',{}).get('source_sha256')
            or value.get('business_input_sha256')!=business_input_hash(scene)):
        raise ValueError('保存的所选/实际算法、业务流程或源哈希不一致')
    return dict(value)


def export_rejection(error,directory):
    path=Path(directory)/'algorithm_rejection.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(status='UNSUPPORTED',execution=error.execution,error=str(error)),
        ensure_ascii=False,indent=2),encoding='utf-8')
    return path


