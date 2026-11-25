"""Optional wing actions and the versioned static execution contract.

The transition envelope assumes a fixed body and monotone contraction of the
planar wing projection inside the convex hull of the supplied silhouettes.
It is an engineering enclosure, not a calibrated continuous hinge model.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

from .geometry import aircraft_polygon, deck_polygon, island_polygon
from .recovery_parking import FREE_RECOVERY_ROLE

CONTRACT = 'static-deck-optional-wings/2'
OBJECTIVE = 'fixed-arrival-to-last-launch-complete/2'
WINGS = {'W_FOLD': 'folded', 'W_UNFOLD': 'unfolded'}
PRECISION = 1_000_000  # integer micro-minutes; ties retain the earlier snapshot


def optional(plan):
    return plan.batch_context.get('execution_contract') == CONTRACT


def prepare(scene):
    """Project legacy wing instances into capabilities without editing sources."""
    if scene.metadata.get('static_execution_contract') == CONTRACT:
        return scene
    meta = copy.deepcopy(scene.metadata)
    source = meta.get('layout_input', {}).get('source_payload', {})
    raw = source.get('baseData', {}).get('geometry', {}).get('static_schedule_v1', {})
    jobs = {str(j['id']): j for j in meta.get('basedata', {}).get('job', ())}
    cfg = raw.get('wing_operations', {})
    if not isinstance(cfg,dict) or set(cfg)-set(WINGS) or any(not isinstance(v,dict) for v in cfg.values()):
        raise ValueError('wing_operations 必须按 W_FOLD/W_UNFOLD 声明转换能力')
    abilities = {}
    for jid, form in WINGS.items():
        job = jobs.get(jid)
        if job is None:
            raise ValueError(f'{jid}: 缺少折展翼能力来源')
        item = cfg.get(jid, {})
        if set(item)-{'duration_min','allowed_slot_ids','engine','tractor','envelope'}:
            raise ValueError(f'{jid}: 不支持的转换能力字段')
        duration = item.get('duration_min', job['mtime'])
        if not isinstance(duration, (float, int)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f'{jid}: 无效转换时长')
        sites = item.get('allowed_slot_ids')
        if sites is not None and (not isinstance(sites, list) or set(sites) - set(scene.slot_by_id)):
            raise ValueError(f'{jid}: 转换允许位置无效')
        if item.get('engine', 'off') != 'off' or item.get('tractor', 'detached') != 'detached':
            raise ValueError('当前转换契约仅支持发动机关闭且牵引车脱开')
        if item.get('envelope', 'convex-endpoint-projection') != 'convex-endpoint-projection':
            raise ValueError('不支持的折展翼包络模型')
        abilities[jid] = dict(duration_min=float(duration), to_form=form,
                              allowed_slot_ids=sites, engine='off', tractor='detached',
                              resource_types=list(scene.task_rules.required_resource_types.get(jid, ())),
                              envelope='convex-endpoint-projection',
                              source=f'baseData.job[{jid}].mtime/vneedResTypes; geometry.static_schedule_v1.wing_operations')
    requirements = copy.deepcopy(raw.get('task_wing_requirements', {}))
    if not isinstance(requirements,dict):
        raise ValueError('task_wing_requirements 必须是工序到翼态的映射')
    if any(j not in jobs or j in WINGS or v not in {'folded', 'unfolded', 'either'}
           for j, v in requirements.items()):
        raise ValueError('task_wing_requirements 必须指定普通工序及 folded/unfolded/either')
    precedence = dict(scene.task_rules.precedence)
    projected = {}

    def ordinary_predecessors(jid, stack=()):
        if jid in stack:
            raise ValueError('翼态依赖迁移遇到环')
        result = set()
        for parent in precedence.get(jid, ()):
            if parent in WINGS:
                result.update(ordinary_predecessors(parent, stack + (jid,)))
            else:
                result.add(parent)
        return result

    for jid in precedence:
        if jid in WINGS:
            continue
        wing_parents = {WINGS[p] for p in precedence[jid] if p in WINGS}
        if len(wing_parents) > 1:
            raise ValueError(f'{jid}: 同时依赖矛盾翼态，不能无歧义迁移')
        if wing_parents and not jobs.get(jid, {}).get('bifOccupy'):
            required = next(iter(wing_parents))
            if requirements.get(jid, required) not in {required, 'either'}:
                raise ValueError(f'{jid}: 显式翼态与旧 DAG 冲突')
            requirements[jid] = required
        projected[jid] = tuple(sorted(ordinary_predecessors(jid)))
    for jid in WINGS:
        if scene.task_rules.mutex.get(jid):
            raise ValueError(f'{jid}: 翼任务互斥依赖不能无歧义迁移')
        if precedence.get(jid) and not any(jid in ps for ps in precedence.values()):
            raise ValueError(f'{jid}: 带前驱的终端翼任务缺少可迁移的翼态使用者')
    instances = meta.get('layout_input', {}).get('task_instances', {})
    for aid, items in instances.items():
        if any(item.get('jobID') in WINGS and str(item.get('statue', '0')) != '0' for item in items):
            raise ValueError(f'{aid}: 已完成/跳过翼任务无法确定当前回收翼态')
    ready_ids = raw.get('ready_slot_ids')
    if ready_ids is None:
        ready_ids = [s.id for s in scene.slots if set(s.roles) & {'recovery_slot', 'support_slot', FREE_RECOVERY_ROLE}]
    if not ready_ids or set(ready_ids) - set(scene.slot_by_id):
        raise ValueError('ready_slot_ids 必须是非空有效起飞前位置集合')
    meta.update(static_execution_contract=CONTRACT, static_wing_capabilities=abilities,
                static_task_wing_requirements=requirements, static_ready_slot_ids=list(ready_ids),
                static_wing_migration=dict(version=2, projected_precedence={j:list(p) for j,p in projected.items()},
                    source_instances=copy.deepcopy(instances)),
                static_engineering_assumptions=[
                    '翼面平面投影在展开/折叠轮廓凸包内单调收缩；全过程占用该凸包，不声称真实铰链认证。',
                    '旧输入未限定转换位置时允许所有兼容静止阵位；发动机关闭且牵引车脱开；资源沿用源翼任务。',
                    '旧输入未声明 ready_slot_ids 时，合法回收位或保障位允许作为起飞前位置；全批同时展开并完成普通保障才开放 T2。',
                    '关机1分钟、停妥准备1分钟、暖机3分钟沿用静态模型工程时长；牵引车体积沿用输入显式约定。'])
    fleet = tuple(replace(a, tasks=tuple(j for j in a.tasks if j not in WINGS)) for a in scene.fleet)
    return replace(scene, metadata=meta, fleet=fleet,
                   task_rules=replace(scene.task_rules, precedence={**precedence, **projected}))


def transition_clear(scene, aid, site, world, restricted=None):
    body = aircraft_polygon(scene.aircraft_type(aid), site.pose, form='transition')
    if not deck_polygon(scene).covers(body.buffer(scene.clearance_m * .5)):
        return False
    if body.distance(island_polygon(scene)) < scene.clearance_m - 1e-7:
        return False
    if restricted is not None and body.intersects(restricted):
        return False
    return all(body.distance(aircraft_polygon(scene.aircraft_type(other), pose, form=form))
               >= scene.clearance_m - 1e-7 for other, (pose, form) in world.items() if other != aid)


def metrics(plan):
    origin = min(a.arrival_time_min for a in plan.scenario.fleet)
    finish = max(r.launch_end_min for r in plan.schedule.schedules.values())
    transfers = [m for m in plan.movements.values() if m.kind not in {'landing', 'recovery', 'launch'}]
    moving = [m for m in plan.movements.values() if m.kind not in {'landing', 'launch'}]
    elapsed = finish - origin
    return dict(version=OBJECTIVE, precision_min=1/PRECISION, absolute_start_min=origin,
                absolute_finish_min=finish, cmax_min=elapsed, wing_transitions=len(plan.wing_tasks),
                total_transfers=len(transfers), ground_movement_min=sum(m.duration_min for m in moving),
                transfer_basis='total transfers; no reliable mandatory-visit baseline')


def objective_key(value):
    return (round(value['cmax_min'] * PRECISION), value['wing_transitions'],
            value['total_transfers'], round(value['ground_movement_min'] * PRECISION))


def audit_optional(plan):
    """Rebuild gate readiness, operations and objective from the event stream."""
    from .batch_audit import wing_state_at, launch_stands
    from .simulator import DeckSimulatorV2
    from .static_deck import restricted_region
    scene = plan.scenario
    rows = plan.schedule.schedules
    issues = []
    from .layout_input import compile_layout_input
    selected = scene.metadata['layout_input']
    expected = prepare(compile_layout_input(selected['source_payload'],
                       batch_id=selected.get('batch_id'),layout_id=selected.get('layout_id')))
    if scene.task_rules != expected.task_rules or scene.metadata.get('basedata') != expected.metadata.get('basedata'):
        issues.append('普通工序/资源契约与来源重新编译不一致')
    for name in ('static_wing_capabilities','static_task_wing_requirements','static_wing_migration'):
        if scene.metadata.get(name) != expected.metadata.get(name):
            issues.append(f'{name}: 执行契约与来源输入重新编译不一致')
    raw = selected['source_payload']['baseData']['geometry'].get('static_schedule_v1', {})
    ready_ids = set(expected.metadata['static_ready_slot_ids'])
    if raw.get('parking_mode') == 'packed_forward':
        from .static_deck import _with_packed_slots
        expected = _with_packed_slots(expected)
        if 'ready_slot_ids' not in raw:
            ready_ids.update(s.id for s in expected.slots if s.id.startswith('__free_recovery__:PK'))
    if set(scene.metadata.get('static_ready_slot_ids', ())) != ready_ids:
        issues.append('static_ready_slot_ids: 执行就绪位置与来源不一致')
    if any(s not in scene.slot_by_id or scene.slot_by_id[s].pose != expected.slot_by_id[s].pose for s in ready_ids):
        issues.append('static_ready_slot_ids: 就绪位置姿态与来源不一致')
    unavailable = set(selected['source_payload'].get('unAaliSiteID', ()))
    if set(selected.get('unavailable_site_ids', ())) != unavailable:
        issues.append('unavailable_site_ids: 不可用阵位与来源不一致')
    for aid, row in rows.items():
        if raw.get('parking_mode') == 'packed_forward' and not row.slot_id.startswith('__free_recovery__:PK'):
            issues.append(f'{aid}: packed_forward 回收未使用前挤位置')
        if row.slot_id in unavailable or row.launch_slot_id in unavailable:
            issues.append(f'{aid}: 停放/起飞使用不可用阵位')
    for move in plan.movements.values():
        endpoints = (move.node_ids[0], move.node_ids[-1]) if move.node_ids else ()
        if any(node.removeprefix('slot:') in unavailable for node in endpoints):
            issues.append(f'{move.aircraft_id}/{move.kind}: 实际移动使用不可用阵位')
    for wing in plan.wing_tasks:
        if any(s in scene.slot_by_id and scene.slot_by_id[s].pose == wing.pose for s in unavailable):
            issues.append(f'{wing.aircraft_id}: 翼态转换使用不可用阵位')
    stands = launch_stands(plan)
    final_claim = (plan.batch_context.get('static_schedule_v1') or {}).get('final_slots', {})
    if set(stands) != set(rows) or stands != final_claim:
        issues.append('final_slots: 声明起飞前站位与实际离场牵引起点不一致')
    if set(stands) == set(rows):
        from .static_deck import _departure_levels
        levels = _departure_levels(expected)
        expected_order = sorted(rows, key=lambda aid:(levels.get(stands[aid], 0),
                                -scene.slot_by_id[stands[aid]].pose.x, aid))
        actual_order = sorted(rows, key=lambda aid:(rows[aid].launch_start_min, aid))
        if actual_order != expected_order:
            issues.append('实际放飞顺序与真实起飞前站位的出发等级/弓侧优先不一致')
    simulator = DeckSimulatorV2(plan)
    t1 = max(r.recovery_end_min + 1. for r in rows.values())
    landings = [m.start_min for m in plan.movements.values() if m.kind == 'landing']
    release = max(landings, default=math.inf)
    knots = {t1}
    for m in plan.movements.values():
        if m.kind != 'launch':
            knots.update((m.start_min, m.end_min))
        if m.kind in {'recovery', 'relocate', 'relocate_step'}:
            knots.add(m.end_min+1.)
    for w in plan.wing_tasks:
        knots.update((w.start_min, w.end_min))
    for row in rows.values():
        knots.update(row.task_ends.values())
    ready_ids &= set(scene.slot_by_id)
    requirements = scene.metadata['static_task_wing_requirements']

    def ready(t):
        for aid, row in rows.items():
            if max(row.task_ends.values(), default=t1) > t + 1e-7:
                return False
            if wing_state_at(plan, aid, t+2e-6) != 'unfolded':
                return False
            active = [m for m in plan.movements.values() if m.aircraft_id == aid and
                      m.start_min <= t+1e-7 and m.end_min > t+1e-7
                      and not (m.kind == 'launch_tow' and abs(m.start_min-t)<1e-7)]
            if active:
                return False
            if any(m.end_min+1.>t+1e-7 for m in plan.movements.values() if m.aircraft_id==aid
                   and m.kind in {'recovery','relocate','relocate_step'} and m.start_min<=t+1e-7):
                return False
            frame, _ = simulator._batch_aircraft_frame(aid, t)
            if frame.x is None or not any(abs(frame.x-scene.slot_by_id[s].pose.x)<1e-5 and
                    abs(frame.y-scene.slot_by_id[s].pose.y)<1e-5 for s in ready_ids):
                return False
        return True

    warm = [e['start_min'] for es in plan.batch_context.get('ground_engine_events', {}).values()
            for e in es if e['kind'] == 'warmup']
    first_warm = min(warm, default=math.inf)
    # Search all event boundaries; the most recent ready interval must persist
    # until departure begins, so a transient first-ready time cannot open T2.
    departure = min((m.start_min for m in plan.movements.values() if m.kind == 'launch_tow'), default=first_warm)
    t2 = None
    previous_ready_intervals = []
    for t in sorted(knots):
        if t < t1-1e-7 or t > departure+1e-7:
            continue
        if ready(t):
            if t2 is None:
                t2 = t
        else:
            if t2 is not None:
                previous_ready_intervals.append(dict(start_min=t2,end_min=t))
            t2 = None
    if t2 is None:
        issues.append('不存在全批同时完成保障、静止、展开且位于允许位置的 T2')
    elif any(w.start_min >= t2-1e-7 and w.to_form != 'unfolded' for w in plan.wing_tasks):
        issues.append('T2 后再次折翼使准备条件失效')
    if t2 is not None and (first_warm < t2-1e-7 or any(r.launch_start_min < t2-1e-7 for r in rows.values())):
        issues.append('暖机/放飞早于实际 T2')
    if t2 is not None and any(m.kind not in {'launch_tow','launch'} and m.start_min>=t2-1e-7
                             and m.duration_min>1e-7 for m in plan.movements.values()):
        issues.append('T2 后的非离场移动使准备条件失效')
    region = restricted_region(scene)
    if region is not None:
        from .batch_solver import _sweep
        from .landing_route import poses_before
        spec = scene.metadata['static_schedule_v1']
        for t in sorted(knots):
            if t>=release-1e-7:
                continue
            for aid,row in rows.items():
                if t<row.recovery_start_min-1e-7:
                    continue
                if t<row.recovery_end_min-1e-7 and spec.get('recovery_rollout_exempt',True):
                    continue
                frame,_=simulator._batch_aircraft_frame(aid,t)
                if frame.x is not None:
                    from deck_rl.domain import Pose
                    footprint=aircraft_polygon(scene.aircraft_type(aid),Pose(frame.x,frame.y,frame.heading_deg),form=frame.wings)
                    if footprint.intersects(region):
                        issues.append(f'{aid}: 禁区解除前的实际停放占用进入回收禁区')
        for move in plan.movements.values():
            if move.start_min>=release-1e-7:
                continue
            if move.kind in {'recovery','landing'} and spec.get('recovery_rollout_exempt',True):
                continue
            poses = poses_before(move,release)
            if poses and _sweep(scene,scene.aircraft_type(move.aircraft_id).name,poses,
                                form=move.wing_form,margin=0.).intersects(region):
                issues.append(f'{move.aircraft_id}/{move.kind}: 解除前进入回收禁区')
    for aid, row in rows.items():
        for job, begin in row.task_starts.items():
            end = row.task_ends[job]
            if begin < t1-1e-7:
                issues.append(f'{aid}/{job}: 普通保障早于停妥门 T1')
            sid=plan.batch_context.get('support_sites',{}).get(aid)
            site=scene.slot_by_id.get(sid)
            from .parking_heading import allowed as pose_allowed
            from deck_rl.domain import Pose
            for t in (begin+2e-6,max(begin+2e-6,end-2e-6)):
                frame,_=simulator._batch_aircraft_frame(aid,t)
                if (site is None or 'support_slot' not in site.roles or frame.x is None or
                        not pose_allowed(scene,Pose(frame.x,frame.y,frame.heading_deg),site.pose)):
                    issues.append(f'{aid}/{job}: 普通工序站位与实际静止位置不一致')
                    break
            required = requirements.get(job, 'either')
            points = [begin+2e-6, max(begin+2e-6, end-2e-6)] + [w.start_min+2e-6 for w in plan.wing_tasks
                     if w.aircraft_id == aid and begin < w.start_min < end]
            if required != 'either' and any(wing_state_at(plan, aid, t) != required for t in points):
                issues.append(f'{aid}/{job}: 工序翼态条件不满足')
    for w in plan.wing_tasks:
        aid = w.aircraft_id
        jid = 'W_FOLD' if w.operation == 'fold' else 'W_UNFOLD'
        cap = scene.metadata['static_wing_capabilities'][jid]
        shutdown = [e['end_min'] for e in plan.batch_context.get('ground_engine_events',{}).get(aid,())
                    if e['kind']=='shutdown']
        if not shutdown or w.start_min<min(shutdown)-1e-7:
            issues.append(f'{aid}: 关机完成前执行转换')
        site = next((s for s in scene.compatible_slots(aid) if abs(s.pose.x-w.pose.x)<1e-5 and
                     abs(s.pose.y-w.pose.y)<1e-5 and abs((s.pose.heading_deg-w.pose.heading_deg+180)%360-180)<1e-5), None)
        if site is None or (cap['allowed_slot_ids'] is not None and site.id not in cap['allowed_slot_ids']):
            issues.append(f'{aid}: 转换位置不允许')
        if abs(w.end_min-w.start_min-cap['duration_min'])>1e-7:
            issues.append(f'{aid}: 转换时长与能力来源不符')
        world = {}
        for other in [*rows, *(a.id for a in scene.deck_aircraft)]:
            if other in rows:
                frame, _ = simulator._batch_aircraft_frame(other, w.start_min)
                if frame.x is None:
                    continue
                from deck_rl.domain import Pose
                world[other] = (Pose(frame.x, frame.y, frame.heading_deg), frame.wings)
            else:
                occupant = next(a for a in scene.deck_aircraft if a.id == other)
                world[other] = (scene.slot_by_id[occupant.slot_id].pose, occupant.wings)
        if site is not None and not transition_clear(scene, aid, site, world, region if w.start_min<release-1e-7 else None):
            issues.append(f'{aid}: 转换全过程包络与空间/禁区冲突')
        groups = scene.task_rules.resources_for(jid, site.id) if site is not None else ()
        if len(w.resource_ids) != len(groups) or len(set(w.resource_ids)) != len(w.resource_ids) or any(r not in g for r,g in zip(w.resource_ids,groups)):
            issues.append(f'{aid}: 转换资源与能力来源不符')
        for move in plan.movements.values():
            if move.aircraft_id == aid and max(move.start_min,w.start_min)<min(move.end_min,w.end_min)-1e-7:
                issues.append(f'{aid}: 转换期间移动')
        for job, begin in rows[aid].task_starts.items():
            if max(begin,w.start_min)<min(rows[aid].task_ends[job],w.end_min)-1e-7:
                issues.append(f'{aid}: 转换期间执行不兼容工序')
        for attach in plan.batch_context.get('tow_attachments', ()):
            if attach['aircraft_id']==aid and max(attach['start_min'],w.start_min)<min(attach['end_min'],w.end_min)-1e-7:
                issues.append(f'{aid}: 转换期间牵引车仍挂接')
        for event in plan.batch_context.get('ground_engine_events', {}).get(aid, ()):
            if event['kind']=='warmup' and event['start_min'] < w.end_min-1e-7:
                issues.append(f'{aid}: 发动机运行后转换')
    reservations = [(rid, w.start_min, w.end_min) for w in plan.wing_tasks for rid in w.resource_ids]
    reservations += [(rid, row.task_starts[j], row.task_ends[j]) for aid,row in rows.items()
                     for j,ids in plan.batch_context.get('support_resource_assignments', {}).get(aid, {}).items() for rid in ids]
    for i,(rid,a,b) in enumerate(reservations):
        if any(rid==other and max(a,c)<min(b,d)-1e-7 for other,c,d in reservations[i+1:]):
            issues.append(f'{rid}: 转换/保障资源重叠')
    operations=[(aid,j,begin,row.task_ends[j]) for aid,row in rows.items() for j,begin in row.task_starts.items()]
    operations += [(w.aircraft_id,'W_FOLD' if w.operation=='fold' else 'W_UNFOLD',w.start_min,w.end_min) for w in plan.wing_tasks]
    mutex={frozenset(pair) for pair in scene.metadata['static_schedule_v1'].get('global_mutex',())}
    for i,(aid,j,a,b) in enumerate(operations):
        for other,k,c,d in operations[i+1:]:
            if frozenset((j,k)) in mutex and max(a,c)<min(b,d)-1e-7:
                issues.append(f'{aid}/{j} 与 {other}/{k}: 来源全局互斥工序重叠')
    value = metrics(plan)
    claimed = plan.batch_context.get('optimization_metrics')
    if claimed is not None and value != claimed:
        issues.append('优化指标与实际计划重算不一致')
    for name, actual in [('recovery_gate_min',t1), ('service_gate_min',t2)]:
        if actual is not None and abs(plan.batch_context.get(name, -1)-actual)>1e-5:
            issues.append(f'{name}: 声明门槛与独立重建不一致')
    return dict(status='FAIL' if issues else 'PASS', issues=issues, recovery_gate_min=t1,
                release_min=release, service_gate_min=t2, metrics=value,
                readiness_invalidations=len(previous_ready_intervals),
                previous_ready_intervals=previous_ready_intervals,
                transition_model='conservative projection envelope; no physical hinge certification')
