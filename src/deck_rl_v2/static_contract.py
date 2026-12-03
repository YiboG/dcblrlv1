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

LEGACY_CONTRACT = 'static-deck-optional-wings/2'
RANKED_CONTRACT = 'static-deck-optional-wings/3'
CONTRACT = 'static-deck-optional-wings/4'
OBJECTIVE = 'fixed-arrival-to-last-launch-complete/2'
WINGS = {'W_FOLD': 'folded', 'W_UNFOLD': 'unfolded'}
PRECISION = 1_000_000  # integer micro-minutes; ties retain the earlier snapshot


def optional(plan):
    return plan.batch_context.get('execution_contract') in {LEGACY_CONTRACT, RANKED_CONTRACT, CONTRACT}


def stand_levels(scene):
    """Read the source parking priority without inventing missing levels."""
    levels = {}
    for site in scene.metadata.get('basedata', {}).get('cursite', ()):
        value = site.get('nLevel')
        if value is None:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"{site['ssitesID']}: nLevel 必须是非负整数")
        levels[str(site['ssitesID'])] = value
    return levels


def departure_order(scene):
    """Use the source postOrder already compiled into each aircraft."""
    aircraft = [a for a in scene.fleet if a.launch_required]
    values = [a.launch_order for a in aircraft]
    if any(type(value) is not int or value < 1 for value in values) or len(values) != len(set(values)):
        raise ValueError('静态联合调度要求唯一且明确的 postOrder')
    return [a.id for a in sorted(aircraft, key=lambda a: a.launch_order)]


def launch_waves(scene):
    """Partition the source departure order into configured consecutive waves."""
    order = departure_order(scene)
    if not order:
        return ()
    profile = scene.metadata.get('static_schedule_v1') or {}
    explicit_sizes = profile.get('launch_wave_sizes')
    if explicit_sizes is not None:
        if (not isinstance(explicit_sizes, (list, tuple)) or not explicit_sizes
                or any(type(size) is not int or size < 1 for size in explicit_sizes)
                or sum(explicit_sizes) != len(order)):
            raise ValueError('launch_wave_sizes 必须是正整数数组且总和等于待放飞飞机数')
        result = []
        offset = 0
        for size in explicit_sizes:
            result.append(tuple(order[offset:offset + size]))
            offset += size
        return tuple(result)
    size = profile.get('launch_wave_size', len(order))
    if type(size) is not int or size < 1:
        raise ValueError('launch_wave_size 必须是正整数')
    return tuple(tuple(order[index:index + size]) for index in range(0, len(order), size))


def ordered_stands(scene, positions):
    order = departure_order(scene)
    levels = stand_levels(scene)
    if any(positions.get(aid) not in levels for aid in order):
        return False
    return all(levels[positions[a]] <= levels[positions[b]] for a, b in zip(order, order[1:]))


def expected_departure_order(plan, scene, stands):
    """Move a first-wave runway occupant to the head without crossing waves."""
    order = departure_order(scene)
    if not scene.metadata['static_schedule_v1'].get('allow_same_site_departure'):
        return order
    waves = launch_waves(scene)
    if not waves:
        return order
    first_wave = list(waves[0])
    rows = plan.schedule.schedules
    runway_ids = {rows[aid].runway_id for aid in order if aid in rows}
    if len(runway_ids) == 1:
        runway_id, = runway_ids
        for aid in first_wave:
            if stands.get(aid) == runway_id:
                return [aid, *(other for other in first_wave if other != aid),
                        *(other for wave in waves[1:] for other in wave)]
    return order


def prepare(scene, *, execution_contract=CONTRACT):
    """Project legacy wing instances into capabilities without editing sources."""
    if scene.metadata.get('static_execution_contract') == execution_contract:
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
        aircraft = scene.aircraft_by_id.get(aid)
        if (aircraft is not None and aircraft.initial_slot is None
                and any(item.get('jobID') in WINGS and str(item.get('statue', '0')) != '0'
                        for item in items)):
            raise ValueError(f'{aid}: 已完成/跳过翼任务无法确定当前回收翼态')
    ready_ids = raw.get('ready_slot_ids')
    departure_required = any(a.launch_required for a in scene.fleet)
    if (meta.get('static_schedule_v1') or {}).get('ground_movement_policy') == 'self_taxi_outside_support':
        from .ground_actions import declared_warm_sites
        warm_sites = declared_warm_sites(scene)
        if ready_ids is None:
            ready_ids = [slot.id for slot in scene.slots if slot.id in warm_sites]
        elif set(ready_ids) - warm_sites:
            raise ValueError('自行滑行流程的 ready_slot_ids 必须全部是暖机位')
    elif ready_ids is None:
        ready_ids = [s.id for s in scene.slots if set(s.roles) & {'recovery_slot', 'support_slot', FREE_RECOVERY_ROLE}]
    if (departure_required and not ready_ids) or set(ready_ids) - set(scene.slot_by_id):
        raise ValueError('ready_slot_ids 必须是非空有效起飞前位置集合')
    waves = launch_waves(scene)
    wave_interval = (meta.get('static_schedule_v1') or {}).get('launch_wave_interval_min', 0)
    if (not isinstance(wave_interval, (int, float)) or isinstance(wave_interval, bool)
            or not math.isfinite(wave_interval) or wave_interval < 0):
        raise ValueError('launch_wave_interval_min 必须是非负有限数')
    if execution_contract in {RANKED_CONTRACT, CONTRACT}:
        levels = stand_levels(scene)
        if raw.get('ready_slot_ids') is not None and any(sid not in levels for sid in ready_ids):
            raise ValueError('起飞前 ready_slot_ids 中的阵位必须声明 nLevel')
        ready_ids = [sid for sid in ready_ids if sid in levels]
        if departure_required and not ready_ids:
            raise ValueError('没有声明 nLevel 的可用起飞前阵位')
        meta.update(static_nlevels=levels, static_launch_order=departure_order(scene))
    ready_assignments = (meta.get('static_schedule_v1') or {}).get(
        'ready_slot_assignments', {}
    )
    if set(ready_assignments.values()) - set(ready_ids):
        raise ValueError('ready_slot_assignments 必须使用有效起飞前位置')
    meta.update(static_execution_contract=execution_contract, static_wing_capabilities=abilities,
                static_launch_waves=[list(wave) for wave in waves],
                static_launch_wave_interval_min=float(wave_interval),
                static_task_wing_requirements=requirements, static_ready_slot_ids=list(ready_ids),
                static_wing_migration=dict(version=2, projected_precedence={j:list(p) for j,p in projected.items()},
                    source_instances=copy.deepcopy(instances)),
                static_engineering_assumptions=[
                    '翼面平面投影在展开/折叠轮廓凸包内单调收缩；全过程占用该凸包，不声称真实铰链认证。',
                    '旧输入未限定转换位置时允许所有兼容静止阵位；发动机关闭且牵引车脱开；资源沿用源翼任务。',
                    '旧输入未声明 ready_slot_ids 时，合法回收位或保障位允许作为起飞前位置；全批同时展开并完成普通保障才开放 T2。',
                    '关机1分钟、停妥准备1分钟、暖机3分钟沿用静态模型工程时长；牵引车体积沿用输入显式约定。'])
    if execution_contract in {RANKED_CONTRACT, CONTRACT}:
        meta['static_engineering_assumptions'][2] = (
            '全批完成保障后，放飞飞机须同时展开并按来源 postOrder 在 nLevel 非递减的起飞前位置就绪。')
        departure_assumption = '飞机在来源声明的可暖车位置暖车后，自行前进滑行至实际起飞位放飞。'
        if raw.get('allow_same_site_departure'):
            departure_assumption += '占用所选起飞位的飞机可原地暖车后首飞。'
        meta['static_engineering_assumptions'].append(departure_assumption)
    if raw.get('launch_wave_sizes') is not None:
        meta['static_engineering_assumptions'].append(
            f"放飞按来源 postOrder 依次划分为 {list(raw['launch_wave_sizes'])} 架的波次；后波不得跨越前波，"
            f"相邻波最小间隔 {float(wave_interval):g} 分钟。")
    elif raw.get('launch_wave_size') is not None:
        meta['static_engineering_assumptions'].append(
            f"放飞按来源 postOrder 每 {raw['launch_wave_size']} 架划分一波；后波不得跨越前波，"
            f"相邻波最小间隔 {float(wave_interval):g} 分钟。")
    if raw.get('launch_initial_after_recovery'):
        meta['static_engineering_assumptions'].append(
            '初始甲板机保持占位，新增入场机全部停妥后才开放保障与原初始机放飞；新增回收机本轮留场。')
    fleet = tuple(replace(a, tasks=tuple(j for j in a.tasks if j not in WINGS)) for a in scene.fleet)
    return replace(scene, metadata=meta, fleet=fleet,
                   task_rules=replace(scene.task_rules, precedence={**precedence, **projected}))


def transition_clear(scene, aid, site, world, restricted=None, *, pose=None):
    body = aircraft_polygon(scene.aircraft_type(aid), site.pose if pose is None else pose, form='transition')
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
    finish = max(r.finish_min for r in plan.schedule.schedules.values())
    transfers = [m for m in plan.movements.values() if m.kind not in {'landing', 'recovery', 'launch'}]
    moving = [m for m in plan.movements.values() if m.kind != 'landing'
              and (m.kind != 'launch' or plan.batch_context.get('execution_contract') in {RANKED_CONTRACT, CONTRACT})]
    elapsed = finish - origin
    return dict(version=OBJECTIVE, precision_min=1/PRECISION, absolute_start_min=origin,
                absolute_finish_min=finish, cmax_min=elapsed, wing_transitions=len(plan.wing_tasks),
                total_transfers=len(transfers), ground_movement_min=sum(m.duration_min for m in moving),
                transfer_basis='total transfers; no reliable mandatory-visit baseline')


def objective_key(value):
    return (round(value['cmax_min'] * PRECISION), value['wing_transitions'],
            value['total_transfers'], round(value['ground_movement_min'] * PRECISION))


def dynamic_launch_metrics(plan):
    """Evaluate the optional rescheduling launch-start objective.

    The residual dynamic scenario stores every still-pending original launch
    upper bound in the residual clock.  A complete candidate is admissible
    only when every matching launch starts no later than that bound.
    """
    profile = plan.scenario.metadata.get('dynamic_reschedule_v1')
    if not profile:
        return None
    bounds = profile.get('launch_upper_bounds_min', {})
    if not isinstance(bounds, dict):
        raise ValueError('dynamic_reschedule_v1.launch_upper_bounds_min 必须是对象')
    rows = plan.schedule.schedules
    advances = []
    entries = []
    issues = []
    for aircraft_id, raw_bound in sorted(bounds.items()):
        if (isinstance(raw_bound, bool) or not isinstance(raw_bound, (int, float))
                or not math.isfinite(raw_bound)):
            raise ValueError(f'{aircraft_id}: 动态放飞上界必须是有限数')
        row = rows.get(aircraft_id)
        start = None if row is None else row.launch_start_min
        if start is None:
            issues.append(f'{aircraft_id}: 缺少动态放飞开始时刻')
            continue
        advance = float(raw_bound) - float(start)
        if advance < -1 / PRECISION:
            issues.append(
                f'{aircraft_id}: 放飞开始 {start:.6f} 晚于原计划上界 {float(raw_bound):.6f}'
            )
            continue
        advance = max(0.0, advance)
        advances.append(advance)
        entries.append(dict(
            aircraft_id=aircraft_id,
            baseline_start_min=float(raw_bound),
            revised_start_min=float(start),
            advance_min=advance,
        ))
    return dict(
        status='PASS' if not issues else 'FAIL',
        issues=issues,
        entries=entries,
        max_advance_min=max(advances, default=0.0),
        total_advance_min=sum(advances),
    )


def candidate_objective_key(plan):
    """Return the active objective key, or ``None`` for a late dynamic plan."""
    dynamic = dynamic_launch_metrics(plan)
    if dynamic is None:
        return objective_key(metrics(plan))
    if dynamic['status'] != 'PASS':
        return None
    return (
        round(dynamic['max_advance_min'] * PRECISION),
        round(dynamic['total_advance_min'] * PRECISION),
    )


def departure_issues(plan, expected):
    """Reconstruct source-ranked stands and the actual departure chain."""
    from .batch_audit import _same_pose, launch_stands, stationary_pose_matches
    from .ground_actions import declared_warm_sites
    from .parking_heading import allowed as pose_allowed

    issues = []
    strict = plan.batch_context.get('execution_contract',expected.metadata.get('static_execution_contract',CONTRACT)) == CONTRACT
    self_taxi = expected.metadata['static_schedule_v1'].get('ground_movement_policy') == 'self_taxi_outside_support'
    stands = launch_stands(plan, departure_kind='launch' if self_taxi else 'launch_tow')
    same_site_enabled = expected.metadata['static_schedule_v1'].get('allow_same_site_departure', False)
    order = expected_departure_order(plan, expected, stands)
    levels = stand_levels(expected)
    claimed = (plan.batch_context.get('static_schedule_v1') or {}).get('final_slots', {})
    if stands != claimed:
        issues.append('final_slots: 声明起飞前站位与实际离场起点不一致')
    if not ordered_stands(expected, stands):
        issues.append('实际起飞前站位的 nLevel 未按来源 postOrder 非递减排列')
    rows = plan.schedule.schedules
    actual = sorted((aid for aid, row in rows.items() if row.launch_start_min is not None),
                    key=lambda aid: (rows[aid].launch_start_min, aid))
    if actual != order:
        issues.append('实际放飞顺序与来源 postOrder 或起飞位占用优先规则不一致')
    configured_waves = launch_waves(expected)
    wave_members = []
    offset = 0
    for configured_wave in configured_waves:
        size = len(configured_wave)
        wave_members.append(order[offset:offset + size])
        offset += size
    wave_interval = float(expected.metadata.get('static_launch_wave_interval_min', 0.))
    for previous, following in zip(wave_members, wave_members[1:]):
        if any(rows.get(aid) is None or rows[aid].launch_end_min is None for aid in previous):
            issues.append('前一放飞波次缺少完成时刻')
            continue
        if any(rows.get(aid) is None or rows[aid].launch_start_min is None for aid in following):
            issues.append('后一放飞波次缺少开始时刻')
            continue
        previous_end = max(rows[aid].launch_end_min for aid in previous)
        following_start = min(rows[aid].launch_start_min for aid in following)
        if following_start < previous_end + wave_interval - 1e-7:
            issues.append('后一放飞波次早于前一波全部完成及配置间隔')
    if any(expected.metadata['static_schedule_v1'].get(field) is not None
           for field in ('launch_wave_size', 'launch_wave_sizes')):
        declared_waves = plan.batch_context.get('launch_waves')
        if not isinstance(declared_waves, list) or len(declared_waves) != len(wave_members):
            issues.append('launch_waves: 缺少实际波次记录或波次数量不一致')
        else:
            for index, (declared, members) in enumerate(zip(declared_waves, wave_members), start=1):
                if any(rows.get(aid) is None for aid in members):
                    issues.append(f'launch_waves: 第 {index} 波缺少排程记录')
                    continue
                starts = [rows[aid].launch_start_min for aid in members]
                ends = [rows[aid].launch_end_min for aid in members]
                if not isinstance(declared, dict):
                    issues.append(f'launch_waves: 第 {index} 波声明与实际排程不一致')
                    continue
                declared_start = declared.get('launch_start_min')
                declared_end = declared.get('launch_end_min')
                if (any(value is None for value in starts + ends)
                        or not isinstance(declared_start, (int, float))
                        or not isinstance(declared_end, (int, float))
                        or declared.get('index') != index
                        or declared.get('aircraft_ids') != members
                        or abs(declared_start - min(starts)) > 1e-7
                        or abs(declared_end - max(ends)) > 1e-7):
                    issues.append(f'launch_waves: 第 {index} 波声明与实际排程不一致')
    if same_site_enabled and len({rows[aid].runway_id for aid in order if aid in rows}) > 1:
        issues.append('起飞位原地放飞规则要求使用同一选定起飞位')
    warm_sites = declared_warm_sites(expected)
    arrangements = plan.batch_context.get('ground_engine_arrangements') or {}
    for aid in order:
        row = rows.get(aid)
        if row is None or None in (row.launch_start_min, row.launch_move_start_min, row.launch_move_end_min):
            issues.append(f'{aid}: 缺少实际离场时间')
            continue
        tows = [m for m in plan.movements.values() if m.aircraft_id == aid and m.kind == 'launch_tow']
        taxis = [m for m in plan.movements.values() if m.aircraft_id == aid and m.kind == 'launch']
        warms = [e for e in plan.batch_context.get('ground_engine_events', {}).get(aid, ())
                 if e.get('kind') == 'warmup']
        extra = (arrangements.get(aid) or {}).get('extraTow')
        if not isinstance(extra, dict):
            extra = None
        expected_tows = 1 if (not self_taxi or extra is not None) else 0
        if len(tows) != expected_tows or len(taxis) != 1 or len(warms) != 1:
            required = '一次暖车和一次前进滑行（另可一次声明的额外调运）' if self_taxi else '一次牵引、一次暖车和一次前进滑行'
            issues.append(f'{aid}: 离场要求{required}')
            continue
        taxi, warm = taxis[0], warms[0]
        warm_site = expected.slot_by_id.get(warm.get('site'))
        runway = next((r for r in expected.runways if r.id == row.runway_id), None)
        if warm_site is None or warm_site.id not in warm_sites:
            issues.append(f'{aid}: 暖车位置未由来源声明为可暖车位')
            continue
        if self_taxi:
            if extra is not None:
                tow = tows[0]
                from_node = tow.node_ids[0].removeprefix('slot:') if tow.node_ids else ''
                to_node = tow.node_ids[-1].removeprefix('slot:') if tow.node_ids else ''
                if (not tow.poses or str(extra.get('fromSite')) != from_node
                        or str(extra.get('toSite')) != warm_site.id or to_node != warm_site.id
                        or not _same_pose(tow.poses[-1], warm_site.pose)
                        or abs(float(extra.get('startMin')) - tow.start_min) > 1e-7
                        or abs(float(extra.get('endMin')) - tow.end_min) > 1e-7
                        or abs(float(extra.get('lengthM')) - tow.length_m) > 1e-3
                        or tow.engine_on is not False or tow.motion_model != 'tow_reversible'):
                    issues.append(f'{aid}: 额外调运声明与实际牵引运动不一致')
                if warm['start_min'] < tow.end_min - 1e-7:
                    issues.append(f'{aid}: 暖车早于额外调运结束')
            if (stands.get(aid) != warm_site.id or not taxi.poses or not _same_pose(taxi.poses[0], warm_site.pose)
                    or not stationary_pose_matches(plan,aid,warm_site.pose,warm['start_min'],warm['end_min'])):
                issues.append(f'{aid}: 暖车位与实际静止位置或自行滑行起点不一致')
        else:
            tow = tows[0]
            if (not tow.poses or not taxi.poses
                    or not (_same_pose(tow.poses[-1], warm_site.pose) if strict else pose_allowed(expected,tow.poses[-1],warm_site.pose))
                    or not _same_pose(taxi.poses[0], tow.poses[-1])):
                issues.append(f'{aid}: 牵引终点、暖车位与滑行起点不连续')
            if tow.engine_on is not False or tow.motion_model != 'tow_reversible':
                issues.append(f'{aid}: 暖车前调运未使用发动机关机的牵引模式')
            if warm['start_min'] < tow.end_min-1e-7:
                issues.append(f'{aid}: 暖车早于离场牵引结束')
        if runway is None or not taxi.poses or not _same_pose(taxi.poses[-1], runway.entry_pose):
            issues.append(f'{aid}: 滑行未到达实际起飞位')
        elif same_site_enabled and warm_site.id == runway.id:
            if (aid != order[0] or stands.get(aid) != runway.id or not _same_pose(warm_site.pose, runway.entry_pose)
                    or len(taxi.poses) != 1 or taxi.length_m != 0. or taxi.duration_min != 0.):
                issues.append(f'{aid}: 同址放飞须由起飞位原地暖机的飞机率先执行并保留零长滑行事件')
        elif ((strict or math.hypot(warm_site.pose.x-runway.entry_pose.x,warm_site.pose.y-runway.entry_pose.y)>1e-5)
              and (taxi.length_m <= 1e-7 or taxi.duration_min <= 1e-7 or len(taxi.poses) < 2)):
            issues.append(f'{aid}: 暖车完成后没有真实滑行轨迹；必须非零前进滑行到实际起飞位')
        if taxi.engine_on is not True or taxi.motion_model != 'taxi_forward':
            issues.append(f'{aid}: 暖车后滑行未使用发动机开启的前进模式')
        if (abs(warm['end_min']-warm['start_min']-3.) > 1e-7
                or taxi.start_min < warm['end_min']-1e-7 or row.launch_start_min < taxi.end_min-1e-7):
            issues.append(f'{aid}: 暖车完成、滑行和放飞的时间顺序不满足')
        if (abs(row.launch_move_start_min-taxi.start_min) > 1e-7
                or abs(row.launch_move_end_min-taxi.end_min) > 1e-7):
            issues.append(f'{aid}: 排程滑行时间与实际轨迹不一致')
        if stands.get(aid) not in levels:
            issues.append(f'{aid}: 实际起飞前站位缺少 nLevel')
    return issues


def _self_taxi_movement_issues(plan, t1, t2):
    from .batch_audit import stationary_pose_matches

    issues = []
    declared_extra = {}
    for aid, arrangement in (plan.batch_context.get('ground_engine_arrangements') or {}).items():
        tow = (arrangement or {}).get('extraTow')
        if isinstance(tow, dict):
            declared_extra.setdefault(str(aid), []).append(tow)

    def within(aid, start, end):
        return in_support(start, end) or any(
            start is not None and end is not None
            and abs(float(start) - float(tow['startMin'])) <= 1e-7
            and abs(float(end) - float(tow['endMin'])) <= 1e-7
            for tow in declared_extra.get(str(aid), ())
        )
    initial_slots = plan.batch_context.get('initial_slots', {})
    for aid, row in plan.schedule.schedules.items():
        if aid in initial_slots:
            continue
        recovery = [m for m in plan.movements.values() if m.aircraft_id == aid and m.kind == 'recovery']
        if (len(recovery) != 1 or len(recovery[0].poses) < 2 or recovery[0].length_m <= 1e-7
                or recovery[0].duration_min <= 1e-7 or recovery[0].motion_model != 'taxi_forward'
                or recovery[0].engine_on is not True or recovery[0].tractor_id is not None
                or abs(recovery[0].end_min-row.recovery_end_min) > 1e-7):
            issues.append(f'{aid}: 回收必须由发动机开启的前进滑行到实际停妥时刻')
            continue
        shutdown = [e for e in plan.batch_context.get('ground_engine_events', {}).get(aid, ())
                    if e['kind'] == 'shutdown']
        if (len(shutdown) != 1 or shutdown[0].get('site') != row.slot_id
                or abs(shutdown[0]['start_min']-row.recovery_end_min) > 1e-7
                or not stationary_pose_matches(plan,aid,recovery[0].poses[-1],
                                               shutdown[0]['start_min'],shutdown[0]['end_min'])):
            issues.append(f'{aid}: 必须在回收停妥位静止关车')
    if t2 is None:
        return issues

    def in_support(start, end):
        return (isinstance(start, (int, float)) and isinstance(end, (int, float))
                and t1-1e-7 <= start <= end <= t2+1e-7)

    for move in plan.movements.values():
        if move.start_min < t1-1e-7 and move.duration_min > 1e-7 and move.kind not in {'landing','recovery'}:
            issues.append(f'{move.aircraft_id}/{move.kind}: 回收阶段仅允许滑入回收位')
        if ((move.motion_model == 'tow_reversible' or move.tractor_id is not None)
                and not within(move.aircraft_id, move.start_min, move.end_min)):
            issues.append(f'{move.aircraft_id}/{move.kind}: 调运必须在全批保障阶段或声明的额外调运窗口内')
    # An empty tractor run feeding a declared extra tow is part of that
    # exception, but only when it physically ends at the tow's first aircraft nose.
    extra_empty = []
    attachments = plan.batch_context.get('tow_attachments', ())
    from deck_rl.domain import Pose as _Pose
    for aid, tows in declared_extra.items():
        for tow in tows:
            for attach in attachments:
                if str(attach.get('aircraft_id')) != str(aid):
                    continue
                try:
                    attach_start = float(attach.get('start_min', attach.get('startMin')))
                    tow_start = float(tow['startMin'])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(attach_start - tow_start) > 1e-7:
                    continue
                move = next((m for m in plan.movements.values()
                             if m.aircraft_id == str(aid) and m.kind == 'launch_tow'
                             and abs(m.start_min - tow_start) <= 1e-7 and m.poses), None)
                if move is None:
                    continue
                first = move.poses[0]
                theta = math.radians(first.heading_deg)
                offset = plan.scenario.aircraft_type(move.aircraft_id).outline_length_m * .5
                nose = _Pose(first.x + offset * math.cos(theta),
                             first.y + offset * math.sin(theta), first.heading_deg)
                extra_empty.append((str(attach.get('resource_id', attach.get('resourceID'))),
                                    tow_start, nose))
    for track in plan.mobile_tracks:
        start, end = track.get('startMin'), track.get('endMin')
        if in_support(start, end) or within(track.get('aircraftID'), start, end):
            continue
        allowed = False
        if track.get('kind') == 'empty' and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            poses = track.get('poses') or ()
            if poses:
                last = _Pose(*poses[-1])
                allowed = any(
                    str(track.get('resourceID')) == rid and end <= tow_start + 1e-7
                    and abs((last.heading_deg - nose.heading_deg + 180.) % 360. - 180.) <= 1e-5
                    and math.hypot(last.x - nose.x, last.y - nose.y) <= 1e-5
                    for rid, tow_start, nose in extra_empty)
        if not allowed:
            issues.append(f"{track.get('resourceID')}: 调运车轨迹必须在全批保障阶段或声明的额外调运窗口内")
    for attach in plan.batch_context.get('tow_attachments', ()):
        if not within(attach.get('aircraft_id'),
                      attach.get('start_min',attach.get('startMin')),
                      attach.get('end_min',attach.get('endMin'))):
            issues.append(f"{attach.get('resource_id',attach.get('resourceID'))}: 调运车挂接必须在全批保障阶段或声明的额外调运窗口内")
    return issues


def audit_optional(plan):
    """Rebuild gate readiness, operations and objective from the event stream."""
    from .batch_audit import _same_pose, wing_state_at, launch_stands, stationary_pose_matches
    from .simulator import DeckSimulatorV2
    from .static_deck import restricted_region
    from .parking_heading import allowed as pose_allowed
    from .recovery_parking import right_of_recovery_entry
    from deck_rl.domain import Pose
    scene = plan.scenario
    rows = plan.schedule.schedules
    issues = []
    from .layout_input import compile_layout_input
    selected = scene.metadata['layout_input']
    contract = plan.batch_context.get('execution_contract')
    expected = prepare(compile_layout_input(selected['source_payload'],
                       batch_id=selected.get('batch_id'),layout_id=selected.get('layout_id')),
                       execution_contract=contract)
    departing = set(departure_order(expected))
    if {a.id for a in scene.fleet if a.launch_required} != departing:
        issues.append('执行场景的放飞选择与来源重新编译不一致')
    if scene.task_rules != expected.task_rules or scene.metadata.get('basedata') != expected.metadata.get('basedata'):
        issues.append('普通工序/资源契约与来源重新编译不一致')
    raw = selected['source_payload']['baseData']['geometry'].get('static_schedule_v1', {})
    metadata_fields = ['static_wing_capabilities','static_task_wing_requirements','static_wing_migration']
    if 'launch_wave_size' in raw or 'launch_wave_sizes' in raw:
        metadata_fields.extend(('static_launch_waves','static_launch_wave_interval_min'))
    for name in metadata_fields:
        if scene.metadata.get(name) != expected.metadata.get(name):
            issues.append(f'{name}: 执行契约与来源输入重新编译不一致')
    ground_movement_policy = expected.metadata['static_schedule_v1'].get('ground_movement_policy')
    self_taxi = ground_movement_policy == 'self_taxi_outside_support'
    if scene.metadata['static_schedule_v1'].get('ground_movement_policy') != ground_movement_policy:
        issues.append('ground_movement_policy: 执行契约与来源输入重新编译不一致')
    if (scene.metadata['static_schedule_v1'].get('allow_same_site_departure', False)
            != expected.metadata['static_schedule_v1'].get('allow_same_site_departure', False)):
        issues.append('allow_same_site_departure: 执行契约与来源输入重新编译不一致')
    if (scene.metadata['static_schedule_v1'].get('launch_initial_after_recovery', False)
            != expected.metadata['static_schedule_v1'].get('launch_initial_after_recovery', False)):
        issues.append('launch_initial_after_recovery: 执行契约与来源输入重新编译不一致')
    recovery_assignments = expected.metadata['static_schedule_v1'].get(
        'recovery_slot_assignments', {}
    )
    if (scene.metadata['static_schedule_v1'].get('recovery_slot_assignments', {})
            != recovery_assignments):
        issues.append('recovery_slot_assignments: 执行契约与来源输入重新编译不一致')
    ready_assignments = expected.metadata['static_schedule_v1'].get(
        'ready_slot_assignments', {}
    )
    if (scene.metadata['static_schedule_v1'].get('ready_slot_assignments', {})
            != ready_assignments):
        issues.append('ready_slot_assignments: 执行契约与来源输入重新编译不一致')
    terminal_assignments = expected.metadata['static_schedule_v1'].get(
        'terminal_slot_assignments', {}
    )
    if (scene.metadata['static_schedule_v1'].get('terminal_slot_assignments', {})
            != terminal_assignments):
        issues.append('terminal_slot_assignments: 执行契约与来源输入重新编译不一致')
    terminal_headings = expected.metadata['static_schedule_v1'].get(
        'terminal_heading_assignments', {}
    )
    if (scene.metadata['static_schedule_v1'].get('terminal_heading_assignments', {})
            != terminal_headings):
        issues.append('terminal_heading_assignments: 执行契约与来源输入重新编译不一致')
    terminal_priority_order = expected.metadata['static_schedule_v1'].get(
        'terminal_priority_order', []
    )
    if (scene.metadata['static_schedule_v1'].get('terminal_priority_order', [])
            != terminal_priority_order):
        issues.append('terminal_priority_order: 执行契约与来源输入重新编译不一致')
    recovery_right_of_entry = expected.metadata['static_schedule_v1'].get('recovery_right_of_entry')
    inbound_ids = {
        aircraft.id for aircraft in expected.fleet if aircraft.initial_slot is None
    }
    if scene.metadata['static_schedule_v1'].get('recovery_right_of_entry') != recovery_right_of_entry:
        issues.append('recovery_right_of_entry: 执行契约与来源输入重新编译不一致')
    if self_taxi and contract != CONTRACT:
        issues.append('自行滑行流程要求当前静态执行契约')
    ready_ids = set(expected.metadata['static_ready_slot_ids'])
    if raw.get('parking_mode') == 'packed_forward':
        from .static_deck import _with_packed_slots
        expected = _with_packed_slots(expected)
        if contract == LEGACY_CONTRACT and 'ready_slot_ids' not in raw:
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
        if recovery_right_of_entry and aid in inbound_ids:
            site = expected.slot_by_id.get(row.slot_id)
            if site is None or not right_of_recovery_entry(expected, site.pose):
                issues.append(f'{aid}: 回收位中心必须在来源回收点右侧')
    for move in plan.movements.values():
        endpoints = (move.node_ids[0], move.node_ids[-1]) if move.node_ids else ()
        if any(node.removeprefix('slot:') in unavailable for node in endpoints):
            issues.append(f'{move.aircraft_id}/{move.kind}: 实际移动使用不可用阵位')
        if move.kind in {'landing', 'recovery'} and move.aircraft_id not in inbound_ids:
            issues.append(f'{move.aircraft_id}/{move.kind}: 初始甲板机不得生成入场或回收运动')
        if (recovery_right_of_entry and move.kind == 'recovery'
                and (not move.poses or not right_of_recovery_entry(expected, move.poses[-1]))):
            issues.append(f'{move.aircraft_id}: 实际回收终点必须在来源回收点右侧')
    recovery_moves = {
        move.aircraft_id: move
        for move in plan.movements.values()
        if move.kind == 'recovery'
    }
    for aid, sid in recovery_assignments.items():
        row = rows.get(aid)
        if row is None or row.slot_id != sid:
            issues.append(f'{aid}: 排程回收位与来源指定阵位 {sid} 不一致')
        move = recovery_moves.get(aid)
        target = expected.slot_by_id[sid].pose
        if (move is None or not move.node_ids or move.node_ids[-1] != f'slot:{sid}'
                or not move.poses or not pose_allowed(expected, move.poses[-1], target)):
            issues.append(f'{aid}: 实际回收终点与来源指定阵位 {sid} 不一致')
    for wing in plan.wing_tasks:
        if any(s in expected.slot_by_id and math.hypot(expected.slot_by_id[s].pose.x-wing.pose.x,
                   expected.slot_by_id[s].pose.y-wing.pose.y)<1e-5 for s in unavailable):
            issues.append(f'{wing.aircraft_id}: 翼态转换使用不可用阵位')
    stands = launch_stands(plan, departure_kind='launch' if self_taxi else 'launch_tow')
    for aid, sid in ready_assignments.items():
        if stands.get(aid) != sid:
            issues.append(f'{aid}: 实际起飞前阵位与来源指定阵位 {sid} 不一致')
    terminal_claim = (plan.batch_context.get('static_schedule_v1') or {}).get(
        'terminal_slots', {}
    )
    if terminal_claim != terminal_assignments:
        issues.append('terminal_slots: 计划声明与来源指定终态阵位不一致')
    heading_claim = (plan.batch_context.get('static_schedule_v1') or {}).get(
        'terminal_headings', {}
    )
    if (set(heading_claim) != set(terminal_headings)
            or any(abs(
                (heading_claim[aid] - heading + 180.0) % 360.0 - 180.0
            ) > 1e-5 for aid, heading in terminal_headings.items())):
        issues.append('terminal_headings: 计划声明与来源指定终态朝向不一致')
    final_claim = (plan.batch_context.get('static_schedule_v1') or {}).get('final_slots', {})
    if set(stands) != departing or stands != final_claim:
        issues.append('final_slots: 声明起飞前站位与实际离场起点不一致')
    if contract in {RANKED_CONTRACT, CONTRACT}:
        issues.extend(departure_issues(plan, expected))
    elif set(stands) == departing:
        from .static_deck import _departure_levels
        levels = _departure_levels(expected)
        expected_order = sorted(departing, key=lambda aid:(levels.get(stands[aid], 0),
                                -scene.slot_by_id[stands[aid]].pose.x, aid))
        actual_order = sorted((aid for aid, row in rows.items() if row.launch_start_min is not None),
                              key=lambda aid: (rows[aid].launch_start_min, aid))
        if actual_order != expected_order:
            issues.append('实际放飞顺序与真实起飞前站位的出发等级/弓侧优先不一致')
    simulator = DeckSimulatorV2(plan)
    if terminal_assignments:
        first_departure = min(
            (move.start_min for move in plan.movements.values()
             if move.kind in {'launch_tow', 'launch'}),
            default=None,
        )
        if first_departure is None:
            issues.append('terminal_slot_assignments: 缺少可复核的离场运动')
        else:
            frame = simulator.frame_at(first_departure, include_min_separation=False)
            for aid, sid in terminal_assignments.items():
                aircraft = frame.aircraft.get(aid)
                site = expected.slot_by_id[sid]
                actual = (None if aircraft is None or aircraft.x is None or aircraft.y is None
                          else Pose(aircraft.x, aircraft.y, aircraft.heading_deg))
                heading = terminal_headings.get(aid)
                if (aircraft is None or aircraft.x is None or aircraft.y is None
                        or not pose_allowed(expected, actual, site.pose)
                        or (heading is not None and abs(
                            (actual.heading_deg - heading + 180.0) % 360.0 - 180.0
                        ) > 1e-5)):
                    issues.append(f'{aid}: 首次离场开始时未位于来源指定终态阵位 {sid}')
    if not inbound_ids:
        t1 = min(aircraft.arrival_time_min for aircraft in expected.fleet)
        release = t1
    else:
        t1 = max(rows[aid].recovery_end_min + 1. for aid in inbound_ids)
        landings = [
            m.start_min for m in plan.movements.values()
            if m.kind == 'landing' and m.aircraft_id in inbound_ids
        ]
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
    # A displaced aircraft waits on its cut-point origin until a warm-up stand
    # frees; it is not a T2-blocking occupant of the launch-ready set.
    declared_extra_departure = {
        str(aid)
        for aid, arrangement in (plan.batch_context.get('ground_engine_arrangements') or {}).items()
        if isinstance(arrangement, dict) and isinstance(arrangement.get('extraTow'), dict)
    }

    def ready(t):
        for aid, row in rows.items():
            if max(row.task_ends.values(), default=t1) > t + 1e-7:
                return False
            wings = wing_state_at(plan, aid, t+2e-6)
            if wings == 'transition' or (aid in departing and wings != 'unfolded'):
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
            if frame.x is None:
                return False
            if aid not in departing:
                continue
            if aid in declared_extra_departure:
                continue
            pose = Pose(frame.x,frame.y,frame.heading_deg)
            at_ready_stand = (any(_same_pose(pose,expected.slot_by_id[s].pose) for s in ready_ids) if self_taxi
                              else any(pose_allowed(expected,pose,expected.slot_by_id[s].pose) for s in ready_ids))
            if not at_ready_stand:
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
        issues.append('不存在全批同时完成保障且待放飞飞机就绪的 T2')
    elif any(w.end_min > t2+1e-7 for w in plan.wing_tasks):
        issues.append('T2 后仍有翼态转换')
    if t2 is not None and (first_warm < t2-1e-7 or any(
            r.launch_start_min is not None and r.launch_start_min < t2-1e-7 for r in rows.values())):
        issues.append('暖机/放飞早于实际 T2')
    if t2 is not None and any(m.kind not in {'launch_tow','launch'} and m.start_min>=t2-1e-7
                             and m.duration_min>1e-7 for m in plan.movements.values()):
        issues.append('T2 后的非离场移动使准备条件失效')
    if self_taxi:
        issues.extend(_self_taxi_movement_issues(plan,t1,t2))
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
            site=expected.slot_by_id.get(sid)
            for t in (begin+2e-6,max(begin+2e-6,end-2e-6)):
                frame,_=simulator._batch_aircraft_frame(aid,t)
                if (site is None or 'support_slot' not in site.roles or frame.x is None or
                        not pose_allowed(expected,Pose(frame.x,frame.y,frame.heading_deg),site.pose)):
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
        if not stationary_pose_matches(plan,aid,w.pose,w.start_min,w.end_min):
            issues.append(f'{aid}: 翼态转换未保持真实停放位姿')
        shutdown = [e['end_min'] for e in plan.batch_context.get('ground_engine_events',{}).get(aid,())
                    if e['kind']=='shutdown']
        initially_on = plan.batch_context.get('initial_engine_on', {}).get(aid, True)
        if initially_on and (not shutdown or w.start_min<min(shutdown)-1e-7):
            issues.append(f'{aid}: 关机完成前执行转换')
        site = next((s for s in expected.compatible_slots(aid) if pose_allowed(expected,w.pose,s.pose)), None)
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
        if site is not None and not transition_clear(scene, aid, site, world,
                region if w.start_min<release-1e-7 else None,pose=w.pose):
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
