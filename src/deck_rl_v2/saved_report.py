"""Read an audited V2 result bundle for replay, without invoking a solver."""
from __future__ import annotations

import json
import math
from dataclasses import fields, replace
from pathlib import Path

from deck_rl.domain import Pose

from .allocator import AircraftSchedule, AllocationResult, TravelOption
from .clearance import ClearanceReport, PairClearance
from .mission import MissionPlan, PlannedMovement
from .path_network import build_takeoff_track
from .pipeline import FrameAudit, ScenarioReport
from .scenario import load_scenario_v2


class SavedReportError(ValueError):
    """A saved bundle is incomplete, inconsistent, or not a passed replay."""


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


def load_saved_report(run_dir: str | Path) -> ScenarioReport:
    """Restore real movement samples and *actual* schedule from a saved bundle.

    A geometric pass is not upgraded to a full BaseData resource pass. Vehicle
    limitations remain in metadata and the original attempt document.
    """
    run_dir = Path(run_dir).resolve()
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
        )
    tracks, fractions = {}, {}
    for aircraft in scene.fleet:
        if aircraft.launch_required:
            tracks[aircraft.id], fractions[aircraft.id] = build_takeoff_track(runways[actual[aircraft.id].runway_id])
    plan = MissionPlan(scene, allocation, schedule, movements, makespan, True,
                       tuple(plan_raw.get('issues', ())), int(plan_raw.get('iterations', 0)),
                       float(summary.get('wall_seconds', 0)),
                       takeoff_tracks=tracks, takeoff_roll_fraction=fractions)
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
        candidate_source='saved-result',
    )
