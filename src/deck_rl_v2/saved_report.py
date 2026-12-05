"""Read an audited V2 result bundle for replay, without invoking a solver."""
from __future__ import annotations

from .algorithms import restore_execution
from .run_timing import phase, timed

import json
import math
from functools import partial
from dataclasses import fields, replace
from pathlib import Path

from deck_rl.domain import Pose

from .allocator import AircraftSchedule, AllocationResult, TravelOption
from .clearance import ClearanceReport, PairClearance
from .mission import MissionPlan, PlannedMovement, WingTask
from .path_network import build_takeoff_track
from .pipeline import FrameAudit, ScenarioReport
from .scenario import load_scenario_v2


class SavedReportError(ValueError):
    """A saved bundle is incomplete, inconsistent, or not a passed replay."""


def _wing_tasks(raw: dict) -> tuple[WingTask, ...]:
    tasks = []
    for item in raw.get('wing_tasks', ()):
        data = dict(item)
        data['pose'] = Pose(*data['pose'])
        data['resource_ids'] = tuple(data.get('resource_ids', ()))
        data['predecessors'] = tuple(data.get('predecessors', ()))
        if not all(math.isfinite(v) for v in (data['start_min'], data['end_min'],
                data['pose'].x, data['pose'].y, data['pose'].heading_deg)) or data['end_min'] < data['start_min']:
            raise SavedReportError('保存的折叠/展开任务时间或位置无效')
        tasks.append(WingTask(**data))
    return tuple(tasks)


def _movement_state(raw: dict) -> dict:
    return {key: raw.get(key) for key in ('wing_form', 'motion_model', 'engine_on', 'tractor_id', 'dynamics_trace')}


def _load_diagnostic_report(path: Path) -> ScenarioReport:
    from .layout_input import compile_layout_input
    from .execution_input import prepare_execution_scenario
    from .mission import PlanBuildFailure

    data = _read(path)
    scene = compile_layout_input(data['input'],batch_id=data['batch_id'],layout_id=data['layout_id'])
    if data.get('motion_backend') == 'document_custom_v1':
        from .custom_config import prepare_custom_scenario
        scene=prepare_custom_scenario(scene)
    scene=prepare_execution_scenario(scene, selected_algorithm=data.get('execution', {}).get('selected_algorithm'))
    scene.metadata['layout_input']['source_path'] = data.get('source_path') or str(path)
    if data.get('execution',{}).get('schema') == 'deck.algorithm-execution.v1':
        scene.metadata['layout_input']['source_sha256']=data['execution']['source_sha256']
    raw, plan_raw = data['allocation'], data['plan']
    if not plan_raw.get('diagnostic_only') or plan_raw.get('feasible'):
        raise SavedReportError('不是失败诊断回放快照')
    stop = float(plan_raw['makespan_min'])
    if not math.isfinite(stop) or stop < 0:
        raise SavedReportError('诊断停止时间无效')
    allocation = AllocationResult(status=raw['status'], assignments=raw['assignments'],
        schedules={aid: _schedule(row) for aid,row in raw['schedules'].items()},
        makespan_min=raw.get('makespan_min'), objective=None,best_bound=None,
        solver=raw['solver'],wall_seconds=raw.get('wall_seconds',0),travel={},
        launch_assignments=raw.get('launch_assignments',{}))
    schedule = replace(allocation, schedules={aid:_schedule(row) for aid,row in plan_raw['schedule'].items()})
    movements = {}
    for key, item in plan_raw['movements'].items():
        poses = tuple(Pose(*p) for p in item['poses'])
        numbers = [item['start_min'], item['end_min'], item['length_m'],
                   *(v for p in poses for v in (p.x,p.y,p.heading_deg))]
        if (item['aircraft_id'] not in scene.aircraft_by_id or not poses
                or not all(math.isfinite(v) for v in numbers)
                or item['start_min'] < 0 or item['end_min'] < item['start_min'] or item['length_m'] < 0
                or item['kind'] not in {'recovery','recovery_tow','relocate','launch','support_transfer','prelaunch_transfer'}):
            raise SavedReportError(f'诊断轨迹 {key} 无效')
        movements[key] = PlannedMovement(item['aircraft_id'],item['kind'],item['start_min'],
            item['end_min'],poses,item['length_m'],tuple(item['node_ids']),item.get('runway_id'),
            **_movement_state(item))
    tracks, fractions = {}, {}
    for aid in plan_raw.get('known_takeoff_aircraft', []):
        row = schedule.schedules[aid]
        runway = next(r for r in scene.runways if r.id == row.runway_id)
        tracks[aid], fractions[aid] = build_takeoff_track(runway)
    if plan_raw.get('takeoff_tracks'):
        tracks = {aid:tuple(Pose(*p) for p in poses) for aid,poses in plan_raw['takeoff_tracks'].items()}
        fractions = dict(plan_raw['takeoff_roll_fraction'])
    plan = MissionPlan(scene,allocation,schedule,movements,stop,False,
        tuple(plan_raw.get('issues',())),0,0,diagnostic_only=True,
        takeoff_tracks=tracks,takeoff_roll_fraction=fractions,
        mobile_tracks=plan_raw.get('mobile_tracks', []),
        wing_tasks=_wing_tasks(plan_raw),batch_context=plan_raw.get('batch_context', {}))
    failure_raw = plan_raw.get('failure')
    failure = None if not failure_raw else PlanBuildFailure(
        tuple(tuple(p) for p in failure_raw['forbidden']), failure_raw['reason'],failure_raw['stage'])
    return ScenarioReport(str(path),scene,allocation,plan,failure,None,None,(),1,0,
        notes=tuple(data.get('notes',()))+('已加载失败诊断；未通过认证，未重新求解。',),
        candidate_source='saved-diagnostic',execution=restore_execution(scene,data,raw,plan_raw))


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise SavedReportError(f'无法读取已保存结果 {path.name}：{exc}') from exc
    if not isinstance(value, dict):
        raise SavedReportError(f'{path.name} 不是结果对象')
    return value


def _schedule(raw: dict) -> AircraftSchedule:
    row = AircraftSchedule(**{f.name: raw[f.name] for f in fields(AircraftSchedule) if f.name in raw})
    times = [row.recovery_start_min, row.recovery_end_min, row.support_end_min, row.finish_min,
             *row.task_starts.values(), *row.task_ends.values()]
    times.extend(v for v in (row.relocation_start_min, row.relocation_end_min,
                            row.launch_move_start_min, row.launch_move_end_min,
                            row.launch_start_min, row.launch_end_min) if v is not None)
    if not all(math.isfinite(v) and v >= 0 for v in times):
        raise SavedReportError(f'{row.aircraft_id} 包含无效时间')
    if row.recovery_start_min > row.recovery_end_min or row.recovery_end_min > row.support_end_min:
        raise SavedReportError(f'{row.aircraft_id} 回收/保障时间顺序错误')
    for key, start in row.task_starts.items():
        if key not in row.task_ends or start > row.task_ends[key]:
            raise SavedReportError(f'{row.aircraft_id}/{key} 作业时间不完整')
    return row


@timed('saved.load')
def load_saved_report(run_dir: str | Path, *, allow_failed: bool = False, _sweep_audit=None,
                      _executor=None) -> ScenarioReport:
    """Restore real movement samples and *actual* schedule from a saved bundle.

    A geometric pass is not upgraded to a full BaseData resource pass. Vehicle
    limitations remain in metadata and the original attempt document.
    ``_executor(function, args)`` lets worker processes evaluate the reload
    audits as shards, exactly as the solver's own certification does.
    """
    if _sweep_audit is not None:
        _sweep_audit.reset()  # Every independent deserialize must earn a new sweep result.
    run_dir = Path(run_dir).resolve()
    if allow_failed and (run_dir / 'diagnostic_replay.json').exists():
        return _load_diagnostic_report(run_dir / 'diagnostic_replay.json')
    attempt = _read(run_dir / 'attempt.json')
    if not attempt.get('geometric_plan_feasible'):
        raise SavedReportError('该任务没有通过飞机轨迹验证的已保存方案，请查看失败诊断。')
    scene_path = run_dir / 'execution_scenario.yaml'
    try:
        scene = load_scenario_v2(scene_path)
    except (OSError, ValueError) as exc:
        raise SavedReportError(f'保存场景不可用：{exc}') from exc
    stem = scene.name
    allocation_raw = _read(run_dir / f'{stem}_allocation.json')
    plan_raw = _read(run_dir / f'{stem}_plan.json')
    summary = _read(run_dir / f'{stem}_summary.json')
    execution = restore_execution(scene,allocation_raw,plan_raw,summary)
    clearance_raw = _read(run_dir / f'{stem}_clearance.json')
    if not all(item.get('scenario') == stem for item in (allocation_raw, plan_raw, summary)):
        raise SavedReportError('保存文件的场景名称不一致')
    if not (summary.get('feasible') and plan_raw.get('feasible')
            and (summary.get('audit') or {}).get('ok') and clearance_raw.get('ok')):
        raise SavedReportError('保存的计划、轨迹或间距检查未全部通过，不能加载为成功回放。')
    notes = tuple(summary.get('notes', ()))
    serial = any('serial' in note.lower() and ('selected' in note.lower() or 'used' in note.lower())
                 for note in notes)
    scene = replace(scene, max_concurrent_movements=1 if serial else scene.max_concurrent_movements,
                    metadata={**scene.metadata, 'saved_replay': {
                        'run_dir': str(run_dir), 'source': 'saved movement samples and actual plan schedule',
                        'serial_restored_from_notes': serial,
                        'full_basedata_execution_passed': bool(attempt.get('full_basedata_execution_passed')),
                        'basedata_audit': attempt.get('basedata_audit', {}),
                    }})
    allocation = AllocationResult(
        status=allocation_raw['status'], assignments=dict(allocation_raw['assignments']),
        schedules={aid: _schedule(row) for aid, row in allocation_raw['schedules'].items()},
        makespan_min=allocation_raw.get('makespan_min'), objective=allocation_raw.get('objective'),
        best_bound=allocation_raw.get('best_bound'), solver=allocation_raw['solver'],
        wall_seconds=allocation_raw.get('wall_seconds', 0),
        travel={aid: {sid: TravelOption(**option) for sid, option in options.items()}
                for aid, options in allocation_raw.get('travel', {}).items()},
        notes=tuple(allocation_raw.get('notes', ())),
        forbidden=tuple(tuple(p) for p in allocation_raw.get('forbidden', ())),
        launch_assignments=dict(allocation_raw.get('launch_assignments', {})),
    )
    actual = {aid: _schedule(row) for aid, row in plan_raw['schedule'].items()}
    expected = {a.id for a in scene.fleet}
    if set(actual) != expected or set(allocation.schedules) != expected:
        raise SavedReportError('保存计划的飞机集合与场景不一致')
    slot_ids = set(scene.slot_by_id)
    runways = {r.id: r for r in scene.runways}
    for aid, row in actual.items():
        if row.aircraft_id != aid or row.slot_id not in slot_ids:
            raise SavedReportError(f'{aid} 保存保障位无效')
        if row.launch_slot_id is not None and row.launch_slot_id not in slot_ids:
            raise SavedReportError(f'{aid} 保存起飞位无效')
        if scene.aircraft_by_id[aid].launch_required and row.runway_id not in runways:
            raise SavedReportError(f'{aid} 保存跑道无效')
    makespan = float(plan_raw['makespan_min'])
    if not math.isfinite(makespan) or makespan < 0 or abs(max(r.finish_min for r in actual.values()) - makespan) > 1e-6:
        raise SavedReportError('保存的实际时序与总时间不一致')
    schedule = replace(allocation, schedules=actual, makespan_min=makespan,
                       assignments={aid: row.slot_id for aid, row in actual.items()},
                       launch_assignments={aid: row.launch_slot_id for aid, row in actual.items() if row.launch_slot_id})
    movements = {}
    for key, raw in plan_raw['movements'].items():
        poses = tuple(Pose(*p) for p in raw['poses'])
        if raw['aircraft_id'] not in expected or not poses or raw['end_min'] < raw['start_min']:
            raise SavedReportError(f'保存轨迹 {key} 无效')
        if not all(math.isfinite(v) for p in poses for v in (p.x, p.y, p.heading_deg)):
            raise SavedReportError(f'保存轨迹 {key} 包含非有限坐标')
        movements[key] = PlannedMovement(
            aircraft_id=raw['aircraft_id'], kind=raw['kind'], start_min=raw['start_min'],
            end_min=raw['end_min'], poses=poses, length_m=raw['length_m'],
            node_ids=tuple(raw['node_ids']), runway_id=raw.get('runway_id'),
            **_movement_state(raw),
        )
    tracks, fractions = {}, {}
    for aircraft in scene.fleet:
        if aircraft.launch_required:
            tracks[aircraft.id], fractions[aircraft.id] = build_takeoff_track(runways[actual[aircraft.id].runway_id])
    if plan_raw.get('takeoff_tracks'):
        tracks = {aid:tuple(Pose(*p) for p in poses) for aid,poses in plan_raw['takeoff_tracks'].items()}
        fractions = dict(plan_raw['takeoff_roll_fraction'])
    plan = MissionPlan(scene, allocation, schedule, movements, makespan, True,
                       tuple(plan_raw.get('issues', ())), int(plan_raw.get('iterations', 0)),
                       float(summary.get('wall_seconds', 0)),
                       takeoff_tracks=tracks, takeoff_roll_fraction=fractions,
                       mobile_tracks=plan_raw.get('mobile_tracks', []),
                       wing_tasks=_wing_tasks(plan_raw),batch_context=plan_raw.get('batch_context', {}))
    if scene.metadata.get('static_schedule_v1') is not None:
        from .static_deck import audit_static_deck
        with phase('saved.static_contract'):
            rebuilt = audit_static_deck(plan)
        if rebuilt['status'] != 'PASS':
            raise SavedReportError('保存计划未通过当前静态翼态契约：' + '；'.join(rebuilt['issues'][:5]))
    batch_mode = scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode') in {'batch','staged_batch'}
    if batch_mode and not plan.batch_context:
        raise SavedReportError('保存的整批计划缺少阶段与翼状态上下文')
    if plan.batch_context or batch_mode:
        if 'civil_airport' in scene.metadata:
            from .civil_airport import audit_civil_airport
            current = audit_civil_airport(plan)
            plan.batch_context['civil_airport_audit'] = current
        elif scene.metadata.get('motion_backend') == 'document_custom_v1':
            from .custom_audit import audit_custom_execution
            current = audit_custom_execution(plan)
        elif scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode') == 'staged_batch':
            from .staged_audit import audit_staged_plan
            current = audit_staged_plan(plan)
        else:
            from .batch_audit import audit_batch_plan
            current = audit_batch_plan(plan, _sweep_audit=_sweep_audit, _executor=_executor)
        if current['status'] != 'PASS':
            raise SavedReportError('保存批次未通过当前整批执行检查：' + '；'.join(current['issues'][:5]))
        engine_events = plan.batch_context.get('ground_engine_events')
        if scene.metadata.get('static_schedule_v1') is not None:
            missing = sorted(set(plan.schedule.schedules) - set(engine_events or {}))
            if missing:
                raise SavedReportError('保存的静态调度计划缺少发动机事件，无法复核：' + '、'.join(missing[:6]))
        if engine_events:
            from .ground_actions import (EngineAction, audit_ground_engine_states,
                                         audit_rear_sweeps, rear_clearance)
            events = {
                aid: tuple(EngineAction(**item) for item in values)
                for aid, values in plan.batch_context['ground_engine_events'].items()
            }
            with phase('saved.engine_rear'):
                engine = audit_ground_engine_states(plan, events)
                zone = (partial(rear_clearance, from_center=True)
                        if scene.metadata.get('static_schedule_v1') is not None else rear_clearance)
                sweeps = audit_rear_sweeps(plan, engine['protected_windows'], rear_zone=zone,
                                           _executor=_executor)
            plan.batch_context['ground_engine_audit'] = engine
            plan.batch_context['rear_clearance_audit'] = sweeps
            if engine['status'] != 'PASS' or sweeps['status'] != 'PASS':
                raise SavedReportError('保存批次未通过发动机状态或机后净空检查')
    audit_raw = summary['audit']
    audit = FrameAudit(**{f.name: (tuple(audit_raw[f.name]) if f.name == 'issues' else audit_raw[f.name])
                          for f in fields(FrameAudit) if f.name in audit_raw})
    clearance = ClearanceReport(
        required_m=clearance_raw['required_m'], final_min_m=clearance_raw.get('final_min_m'),
        final_pairs=tuple(PairClearance(**p) for p in clearance_raw.get('final_pairs', ())),
        path_min_m=clearance_raw.get('path_min_m'),
        path_pairs=tuple(PairClearance(**p) for p in clearance_raw.get('path_pairs', ())),
        checked_slots=clearance_raw['checked_slots'], checked_path_poses=clearance_raw['checked_path_poses'],
        violations=tuple(clearance_raw.get('violations', ())), warnings=tuple(clearance_raw.get('warnings', ())),
    )
    return ScenarioReport(
        scenario_path=str(scene_path), scenario=scene, allocation=allocation, plan=plan, failure=None,
        audit=audit, clearance=clearance, forbidden=tuple(tuple(p) for p in summary.get('forbidden', ())),
        attempts=int(summary['attempts']), wall_seconds=float(summary['wall_seconds']),
        notes=notes + ('已加载保存的审计结果，未重新求解；车辆调配认证状态见本次结果总览。',),
        candidate_source='saved-result',execution=execution,
    )


