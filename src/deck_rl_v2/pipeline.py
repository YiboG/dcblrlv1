"""End-to-end V2 solve: finite-slot allocation, route repair, replay, audit.

The allocation is a scheduling model that ignores parked aircraft on the taxi
network.  The mission builder replans against the aircraft that are actually
parked at each movement time.  When a route is blocked, the (aircraft, slot)
pair is forbidden and the allocation is re-solved.  This is the same
repair loop as ``allocate_layout(path_validator=...)`` but it pays the plan
build only for the candidate that is actually returned.
"""

from __future__ import annotations

from .algorithms import algorithm_entry, execution_record
from .run_timing import timed

import csv
import json
import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from deck_rl.domain import Pose

from .allocator import AllocationResult, allocate_layout
from .clearance import (
    ClearanceReport,
    build_clearance_report,
    clearance_payload,
    write_clearance_report,
)
from .geometry import (
    aircraft_polygon,
    deck_polygon,
    collision_form_for_state,
    island_polygon,
    tow_footprint,
    validate_layout,
)
from .mission import MissionPlan, PlanBuildFailure, build_mission_plan, PlannedMovement
from .scenario import ScenarioV2, load_scenario_v2
from .simulator import DeckSimulatorV2, Frame


@dataclass
class FrameAudit:
    frames: int
    moved_frames: int
    min_separation_m: float | None
    min_separation_time_min: float | None
    final_states: dict[str, str]
    issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass
class ScenarioReport:
    scenario_path: str
    scenario: ScenarioV2
    allocation: AllocationResult
    plan: MissionPlan | None
    failure: PlanBuildFailure | None
    audit: FrameAudit | None
    clearance: ClearanceReport | None
    forbidden: tuple[tuple[str, str], ...]
    attempts: int
    wall_seconds: float
    notes: tuple[str, ...] = ()
    candidate_source: str = "baseline"
    #: Deadline attainment of the final plan; ``None`` when no aircraft carries
    #: a launch deadline.
    deadlines: Any = None
    execution: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return (
            self.plan is not None
            and self.plan.valid
            and self.audit is not None
            and self.audit.ok
            and self.clearance is not None
            and self.clearance.ok
        )

    @property
    def makespan_min(self) -> float | None:
        return None if self.plan is None else self.plan.makespan_min


@algorithm_entry('single_phase_hybrid')
def solve_scenario(
    scenario: ScenarioV2,
    *,
    scenario_path: str = "<memory>",
    time_limit_seconds: float = 30.0,
    seed: int = 7,
    max_repairs: int = 3,
    progress: Callable[[str], None] | None = None,
    algorithm: str = 'single_phase_hybrid',
) -> ScenarioReport:
    """Solve one scenario and audit the replayed trajectory."""

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    started = time.perf_counter()
    emit("校验静态布局")
    layout_errors = validate_layout(scenario)
    if layout_errors:
        raise ValueError(
            "scenario layout is invalid:\n  " + "\n  ".join(layout_errors[:20])
        )

    forbidden: set[tuple[str, str]] = set()
    allocation: AllocationResult | None = None
    plan: MissionPlan | PlanBuildFailure | None = None
    notes: list[str] = []
    attempts = 0
    for attempt in range(max_repairs + 1):
        attempts = attempt + 1
        emit(f"阶段 1/3：CP-SAT 布局分配（尝试 {attempts}）")
        allocation = allocate_layout(
            scenario,
            max_time_seconds=time_limit_seconds,
            seed=seed + attempt,
            forbidden=tuple(forbidden),
            max_repairs=0,
        )
        emit(f"分配结果：{allocation.status}，makespan {allocation.makespan_min}")
        if not allocation.feasible:
            notes.append(f"allocation {allocation.status} on attempt {attempts}")
            break
        emit("阶段 2/3：回收/放飞轨迹与重排")
        plan = build_mission_plan(scenario, allocation)
        if not isinstance(plan, PlanBuildFailure):
            break
        notes.append(f"attempt {attempts}: {plan.stage} failure: {plan.reason}")
        if not plan.forbidden:
            break
        new_pairs = [pair for pair in plan.forbidden if pair not in forbidden]
        if not new_pairs:
            break
        forbidden.update(new_pairs)
    assert allocation is not None

    if isinstance(plan, MissionPlan):
        emit("阶段 3/3：逐帧审计与逐对间距检查")
        audit = audit_plan(scenario, plan, dt_min=scenario.dt_min)
        clearance = build_clearance_report(scenario, plan)
    else:
        audit = None
        clearance = None

    return ScenarioReport(
        scenario_path=scenario_path,
        scenario=scenario,
        allocation=allocation,
        plan=plan if isinstance(plan, MissionPlan) else plan.partial_plan if isinstance(plan, PlanBuildFailure) else None,
        failure=plan if isinstance(plan, PlanBuildFailure) else None,
        audit=audit,
        clearance=clearance,
        forbidden=tuple(sorted(forbidden)),
        attempts=attempts,
        wall_seconds=time.perf_counter() - started,
        notes=tuple(notes),
        deadlines=(
            plan.deadlines if isinstance(plan, MissionPlan) else None
        ),
    )


def solve_scenario_file(
    path: str | Path,
    **kwargs: Any,
) -> ScenarioReport:
    return solve_scenario(load_scenario_v2(path), scenario_path=str(path), **kwargs)


def _fixed_step_times(plan: MissionPlan, step: float) -> list[float]:
    end_time = plan.makespan_min + step
    times = [0.0]
    while times[-1] + step < end_time:
        times.append(times[-1] + step)
    times.append(end_time)
    return times


def _audit_frames(plan: MissionPlan, times: list[float], first: int, last: int, *,
                  _check_budget=None) -> dict[str, Any]:
    """Replay frames ``times[first:last]``.

    A block starts from the key of the frame before it, so the static-frame
    skip and every reported number are the same wherever the block is cut.
    """
    scenario = plan.scenario
    simulator = DeckSimulatorV2(plan)
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    clearance = scenario.clearance_m

    @lru_cache(maxsize=8192)
    def distance(left, right):
        return left.distance(right)

    def key_at(time_min: float):
        frame = simulator.frame_at(min(time_min, plan.makespan_min + 1.0), include_min_separation=False)
        key = tuple(
            (aircraft_id, item.x, item.y, item.heading_deg, item.state, item.wings)
            for aircraft_id, item in sorted(frame.aircraft.items())
        )
        return frame, key

    previous_key = key_at(times[first - 1])[1] if first else None
    issues: list[str] = []
    frames = moved_frames = 0
    min_gap: float | None = None
    min_gap_time: float | None = None
    final_states: dict[str, str] = {}
    for time_min in times[first:last]:
        if _check_budget is not None:
            _check_budget()
        frame, key = key_at(time_min)
        frames += 1
        final_states = {aircraft_id: item.state for aircraft_id, item in frame.aircraft.items()}
        if key == previous_key:
            continue
        previous_key = key
        moved_frames += 1
        gap, footprint_issue = _frame_gap(
            scenario,
            frame,
            deck=deck,
            island=island,
            clearance=clearance,
            _distance=distance,
        )
        if footprint_issue:
            issues.append(f"{time_min:.2f} min: {footprint_issue}")
        if gap is not None and (min_gap is None or gap < min_gap):
            min_gap = gap
            min_gap_time = frame.time_min
        if gap is not None and gap < clearance - 1e-6:
            issues.append(
                f"{frame.time_min:.2f} min: separation {gap:.3f} m < {clearance:g} m"
            )
    return dict(issues=issues, frames=frames, moved_frames=moved_frames, min_gap=min_gap,
                min_gap_time=min_gap_time, final_states=final_states)


def _frame_shard(plan: MissionPlan, step: float, shard: int, shards: int) -> dict[str, Any]:
    """Replay the contiguous frame block ``shard`` of the fixed-step audit in a worker."""
    times = _fixed_step_times(plan, step)
    return _audit_frames(plan, times, len(times) * shard // shards, len(times) * (shard + 1) // shards)


@timed('audit.frame_plan')
def audit_plan(
    scenario: ScenarioV2,
    plan: MissionPlan,
    *,
    dt_min: float | None = None,
    _sweep_audit=None,
    _check_budget=None,
    _executor=None,
) -> FrameAudit:
    """Sample the fixed-step replay and check separation and containment.

    Static frames reuse the previous result: if no aircraft moved, the
    pairwise distances cannot change.  Moving frames check every pair of
    on-deck aircraft and every footprint against the deck and island.

    ``_executor(function, args)`` evaluates a read-only audit on worker
    processes and returns one result per shard, or ``None`` to stay serial.
    """

    if scenario.metadata.get('motion_backend') == 'document_custom_v1':
        from .custom_audit import audit_custom_frames
        return audit_custom_frames(plan, dt_min=dt_min)
    issues = list(plan.issues)
    _check_movement_endpoints(scenario, plan, issues)
    for aircraft in scenario.fleet:
        row = plan.schedule.schedules.get(aircraft.id)
        if aircraft.launch_required and row is not None and not scenario.runway_allowed(aircraft.id, row.runway_id):
            issues.append(f"{aircraft.id}: launch point {row.runway_id} violates selected layout")

    step = scenario.dt_min if dt_min is None else float(dt_min)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("dt_min must be positive and finite")

    end_time = plan.makespan_min + step
    times = [0.0]
    while times[-1] + step < end_time:
        if _check_budget is not None:
            _check_budget()
        times.append(times[-1] + step)
    times.append(end_time)

    blocks = _executor(_frame_shard, (plan, step)) if _executor is not None else None
    if blocks is None:
        blocks = [_audit_frames(plan, times, 0, len(times), _check_budget=_check_budget)]
    for block in blocks:
        issues.extend(block['issues'])
    frames = sum(block['frames'] for block in blocks)
    moved_frames = sum(block['moved_frames'] for block in blocks)
    min_gap: float | None = None
    min_gap_time: float | None = None
    for block in blocks:
        if block['min_gap'] is not None and (min_gap is None or block['min_gap'] < min_gap):
            min_gap, min_gap_time = block['min_gap'], block['min_gap_time']
    final_states = blocks[-1]['final_states']

    for aircraft in scenario.fleet:
        state = final_states.get(aircraft.id)
        expected = "launched" if aircraft.launch_required else "parked"
        if state != expected:
            issues.append(f"{aircraft.id}: final state {state!r}, expected {expected!r}")

    batch_mode = scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode') in {'batch','staged_batch'}
    if (plan.batch_context or batch_mode) and not plan.diagnostic_only:
        mode = scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode')
        if 'civil_airport' in scenario.metadata:
            from .civil_airport import audit_civil_airport
            batch = audit_civil_airport(plan)
            plan.batch_context['civil_airport_audit'] = batch
        elif mode == 'staged_batch':
            from .staged_audit import audit_staged_plan
            batch = audit_staged_plan(plan)
        else:
            from .batch_audit import audit_batch_plan
            batch = audit_batch_plan(plan, _sweep_audit=_sweep_audit, _executor=_executor)
        issues.extend(batch['issues'])
        if ('civil_airport' not in scenario.metadata
                and scenario.metadata.get('static_schedule_v1') is not None):
            from .static_deck import audit_static_deck
            static_batch = audit_static_deck(plan)
            plan.batch_context['static_schedule_audit'] = static_batch
            issues.extend(static_batch['issues'])
        from .physical_constraints import audit_physical_constraints
        physical = audit_physical_constraints(plan)
        plan.batch_context['physical_constraints_audit'] = physical
        issues.extend(physical['issues'])

    return FrameAudit(
        frames=frames,
        moved_frames=moved_frames,
        min_separation_m=min_gap,
        min_separation_time_min=min_gap_time,
        final_states=final_states,
        issues=tuple(issues),
    )


def _frame_gap(
    scenario: ScenarioV2,
    frame: Frame,
    *,
    deck: Any,
    island: Any,
    clearance: float,
    _distance=None,
) -> tuple[float | None, str | None]:
    distance = _distance or (lambda left, right: left.distance(right))
    footprints: list[tuple[str, Any]] = []
    for aircraft_id, item in frame.aircraft.items():
        if item.x is None or item.y is None:
            continue
        type_name = scenario.type_name_for(aircraft_id)
        pose = Pose(item.x, item.y, item.heading_deg or 0.0)
        if item.state == "relocating" and not scenario.collision_wings == 'stateful':
            footprint = tow_footprint(
                scenario.aircraft_types[type_name],
                pose,
                scenario.tow_collision_radius_m,
                scenario.tow_collision_shape,
            )
        else:
            footprint = aircraft_polygon(
                scenario.aircraft_types[type_name],
                pose,
                form=collision_form_for_state(
                    item.state,
                    scenario.collision_wings,
                    wings=item.wings,
                ),
            )
        airborne = item.state == 'climb_out' or (scenario.collision_wings != 'stateful' and item.state == 'takeoff_roll')
        if not airborne and item.state!='landing_approach' and not deck.covers(footprint):
            return None, f"{aircraft_id} leaves the deck"
        if (
            not airborne
            and distance(island, footprint) < clearance - 1e-6
        ):
            return None, f"{aircraft_id} is closer than {clearance:g} m to the island"
        footprints.append((aircraft_id, footprint))
    if len(footprints) < 2:
        return None, None
    best = math.inf
    for index, (_, left) in enumerate(footprints):
        for _, right in footprints[index + 1 :]:
            best = min(best, distance(left, right))
    if best is math.inf:
        return None, None
    return best, None


def _check_movement_endpoints(
    scenario: ScenarioV2,
    plan: MissionPlan,
    issues: list[str],
) -> None:
    if plan.batch_context:
        # Batch recovery may contain taxi and attached-tow legs. The independent
        # batch audit checks the whole physical chain against source endpoints.
        return
    node_poses: dict[str, Pose] = {"recovery_entry": _recovery_entry_pose(scenario)}
    for slot in scenario.slots:
        node_poses[f"slot:{slot.id}"] = slot.pose
    for runway in scenario.runways:
        node_poses[f"runway:{runway.id}"] = runway.entry_pose
    for movement in plan.movements.values():
        if not movement.poses:
            issues.append(f"{movement.kind}:{movement.aircraft_id}: empty path")
            continue
        if not movement.node_ids or any(n not in node_poses for n in (movement.node_ids[0], movement.node_ids[-1])):
            issues.append(f"{movement.kind}:{movement.aircraft_id}: unknown path endpoint node")
            continue
        start_node = movement.node_ids[0]
        goal_node = movement.node_ids[-1]
        if not _same_pose(movement.poses[0], node_poses[start_node]):
            issues.append(
                f"{movement.kind}:{movement.aircraft_id}: start pose != {start_node}"
            )
        if not _same_pose(movement.poses[-1], node_poses[goal_node]):
            issues.append(
                f"{movement.kind}:{movement.aircraft_id}: goal pose != {goal_node}"
            )


def _recovery_entry_pose(scenario: ScenarioV2) -> Pose:
    for keypoint in scenario.keypoints:
        if keypoint.id == "recovery_entry":
            return keypoint.pose
    raise ValueError("scenario defines no recovery_entry keypoint")


def _same_pose(left: Pose, right: Pose) -> bool:
    return (
        abs(left.x - right.x) < 1e-6
        and abs(left.y - right.y) < 1e-6
        and _heading_delta(left.heading_deg, right.heading_deg) < 1e-6
    )


def _heading_delta(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


@timed('export.report')
def export_report(report: ScenarioReport, output_dir: str | Path, *, dt_min: float | None = None,
                  _display_frames=None, _components=None) -> dict[str, Path]:
    """Write allocation, candidate/diagnostic plan, frames and audit summaries."""
    export_started = time.perf_counter()
    if report.plan is None:
        from .mission import diagnostic_plan
        report.plan = (report.failure.partial_plan if report.failure else None) or diagnostic_plan(
            report.scenario, report.allocation,
            reason=report.failure.reason if report.failure else '; '.join(report.notes) or '求解失败，未生成轨迹')

    from .landing_route import route_nodes,reservation_payload
    if report.plan is not None and route_nodes(report.scenario) and 'landing_route' not in report.plan.batch_context:
        report.plan.batch_context['landing_route']=reservation_payload(report.plan)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if 'civil_airport' in report.scenario.metadata:
        import yaml
        from .scenario import _load_yaml_with_inheritance

        snapshot = _load_yaml_with_inheritance(Path(report.scenario_path))
        (out/'execution_scenario.yaml').write_text(yaml.safe_dump(snapshot, allow_unicode=True), encoding='utf-8')
        _write_json(out/'attempt.json', dict(geometric_plan_feasible=report.feasible,
                                           execution=execution_record(report)))
    if report.execution and report.scenario.metadata.get('layout_input',{}).get('source_payload'):
        from .basedata_benchmark import _write_execution_snapshot
        from .layout_input import layout_to_scenario_dict
        selected=report.scenario.metadata['layout_input']
        snapshot=out/'execution_scenario.yaml'
        if not snapshot.exists():
            _write_execution_snapshot(report.scenario,layout_to_scenario_dict(selected['source_payload'],
                batch_id=selected['batch_id'],layout_id=selected['layout_id']),snapshot)
        attempt=out/'attempt.json'
        if not attempt.exists():
            _write_json(attempt,dict(geometric_plan_feasible=report.feasible,
                source_sha256=selected['source_sha256'],execution=execution_record(report),
                status='GEOMETRIC_PLAN_PASSED' if report.feasible else 'PLAN_FAILED'))
    stem = report.scenario.name
    paths = {
        "allocation": out / f"{stem}_allocation.json",
        "plan": out / f"{stem}_plan.json",
        "frames": out / f"{stem}_frames.csv",
        "clearance": out / f"{stem}_clearance.json",
        "summary": out / f"{stem}_summary.json",
    }
    _write_json(paths["allocation"], _allocation_payload(report))
    _write_json(paths["plan"], _plan_payload(report))
    if report.clearance is not None:
        write_clearance_report(report.clearance, paths["clearance"])
    _write_json(paths["summary"], _summary_payload(report, paths))
    if report.plan is not None:
        if _display_frames is None and _components is None:
            write_frames_csv(paths["frames"], report, dt_min=dt_min)
        else:
            write_frames_csv(paths["frames"], report, dt_min=dt_min,
                             _display_frames=_display_frames, _components=_components)
        source = report.scenario.metadata.get('layout_input', {})
        if report.plan.diagnostic_only and source.get('source_payload'):
            paths['diagnostic'] = out / 'diagnostic_replay.json'
            _write_json(paths['diagnostic'], {
                'execution': execution_record(report),
                'input': source['source_payload'], 'batch_id': source['batch_id'],
                'motion_backend': report.scenario.metadata.get('motion_backend', 'legacy'),
                'layout_id': source['layout_id'], 'source_path': source.get('source_path'),
                'allocation': _allocation_payload(report), 'plan': _plan_payload(report),
                'notes': list(report.notes),
            })
    if report.plan.batch_context.get('optimization'):
        optimization = report.plan.batch_context['optimization']
        paths['timing'] = out / 'timing.json'
        export_seconds = time.perf_counter()-export_started
        _write_json(paths['timing'], dict(export_seconds=export_seconds,
            solver_seconds=report.wall_seconds,solver_and_export_seconds=report.wall_seconds+export_seconds,
            search_and_certification_seconds=optimization['search_and_certification_seconds'],
            catalog_seconds=optimization['catalog_seconds'],input_seconds=optimization['input_seconds'],
            contract_seconds=optimization['contract_seconds']))
    return paths


def _record_work(components, name, started):
    if components is not None:
        row = components.setdefault(name, dict(calls=0, seconds=0.))
        row['calls'] += 1
        row['seconds'] += time.perf_counter()-started


def _frame_times(report, dt_min=None):
    if report.plan is None:
        return []
    step = report.scenario.dt_min if dt_min is None else float(dt_min)
    times = []
    time_min = 0.
    while time_min <= report.plan.makespan_min + 1e-9:
        times.append(time_min)
        time_min += step
    if not times or times[-1] < report.plan.makespan_min - 1e-6:
        times.append(report.plan.makespan_min)
    return times


def _write_csv_frame(writer, time_min, frame):
    for aircraft_id, item in sorted(frame.aircraft.items()):
        writer.writerow(
            [
                f"{time_min:.4f}",
                aircraft_id,
                item.state,
                "" if item.x is None else f"{item.x:.4f}",
                "" if item.y is None else f"{item.y:.4f}",
                "" if item.heading_deg is None else f"{item.heading_deg:.4f}",
                item.slot_id or "",
                item.runway_id or "",
                item.task or "",
                item.wings,
                "" if getattr(item, 'wing_progress', None) is None else item.wing_progress,
                "" if frame.min_separation_m is None else f"{frame.min_separation_m:.4f}",
            ]
        )


@timed('export.frames_csv')
def write_frames_csv(path: str | Path, report: ScenarioReport, *,
                     dt_min: float | None = None, _display_frames=None, _components=None) -> None:
    if report.plan is None:
        return
    if _display_frames is not None:
        from .viewer import _display_frame
    simulator = DeckSimulatorV2(report.plan)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "time_min", "aircraft_id", "state", "x_m", "y_m", "heading_deg",
            "slot_id", "runway_id", "task", "wings", "wing_progress", "min_separation_m",
        ])
        for time_min in _frame_times(report, dt_min):
            started = time.perf_counter() if _components is not None else 0.
            frame = simulator.frame_at(time_min)
            _record_work(_components, 'frame_generation', started)
            started = time.perf_counter() if _components is not None else 0.
            _write_csv_frame(writer, time_min, frame)
            _record_work(_components, 'csv_format_write', started)
            if _display_frames is not None:
                started = time.perf_counter() if _components is not None else 0.
                _display_frames.append(_display_frame(report, time_min, frame, simulator))
                _record_work(_components, 'html_display_projection', started)


def _allocation_payload(report: ScenarioReport) -> dict[str, Any]:
    allocation = report.allocation
    return {
        "execution": execution_record(report),
        "scenario": report.scenario.name,
        "scenario_path": report.scenario_path,
        "status": allocation.status,
        "solver": allocation.solver,
        "feasible": allocation.feasible,
        "makespan_min": allocation.makespan_min,
        "objective": allocation.objective,
        "best_bound": allocation.best_bound,
        "wall_seconds": allocation.wall_seconds,
        "assignments": dict(sorted(allocation.assignments.items())),
        "launch_assignments": dict(sorted(allocation.launch_assignments.items())),
        "schedules": {
            key: _schedule_payload(value)
            for key, value in sorted(allocation.schedules.items())
        },
        "travel": {
            aircraft_id: {
                slot_id: {
                    "slot_id": option.slot_id,
                    "recovery_min": option.recovery_min,
                    "launch_min": option.launch_min,
                    "runway_id": option.runway_id,
                }
                for slot_id, option in sorted(options.items())
            }
            for aircraft_id, options in sorted(allocation.travel.items())
        },
        "forbidden": [list(pair) for pair in allocation.forbidden],
        "notes": list(allocation.notes),
    }


def _schedule_payload(schedule: Any) -> dict[str, Any]:
    return {
        "aircraft_id": schedule.aircraft_id,
        "slot_id": schedule.slot_id,
        "runway_id": schedule.runway_id,
        "recovery_start_min": schedule.recovery_start_min,
        "recovery_end_min": schedule.recovery_end_min,
        "task_starts": dict(sorted(schedule.task_starts.items())),
        "task_ends": dict(sorted(schedule.task_ends.items())),
        "support_end_min": schedule.support_end_min,
        "launch_move_start_min": schedule.launch_move_start_min,
        "launch_move_end_min": schedule.launch_move_end_min,
        "launch_start_min": schedule.launch_start_min,
        "launch_end_min": schedule.launch_end_min,
        "finish_min": schedule.finish_min,
        "launch_slot_id": schedule.launch_slot_id,
        "relocation_start_min": schedule.relocation_start_min,
        "relocation_end_min": schedule.relocation_end_min,
    }


def _plan_payload(report: ScenarioReport) -> dict[str, Any]:
    plan = report.plan
    if plan is None:
        return {
            "execution": execution_record(report),
            "scenario": report.scenario.name,
            "feasible": False,
            "failure": {
                "stage": report.failure.stage if report.failure else None,
                "reason": report.failure.reason if report.failure else None,
                "forbidden": (
                    [list(pair) for pair in report.failure.forbidden]
                    if report.failure
                    else []
                ),
            },
            "notes": list(report.notes),
        }
    return {
        "execution": execution_record(report),
        "scenario": report.scenario.name,
        "feasible": plan.valid,
        "diagnostic_only": plan.diagnostic_only,
        "mobile_tracks": plan.mobile_tracks,
        "batch_context": plan.batch_context,
        "wing_tasks": [
            {"aircraft_id": task.aircraft_id, "operation": task.operation,
             "start_min": task.start_min, "end_min": task.end_min,
             "pose": [task.pose.x, task.pose.y, task.pose.heading_deg],
             "from_form": task.from_form, "to_form": task.to_form,
             "resource_ids": list(task.resource_ids), "predecessors": list(task.predecessors),
             "task_id": task.task_id, "job_id": task.job_id}
            for task in plan.wing_tasks
        ],
        "known_takeoff_aircraft": list(plan.takeoff_tracks),
        "takeoff_tracks": {aid:[[p.x,p.y,p.heading_deg] for p in poses] for aid,poses in plan.takeoff_tracks.items()},
        "takeoff_roll_fraction": dict(plan.takeoff_roll_fraction),
        "failure": None if report.failure is None else {
            'stage': report.failure.stage, 'reason': report.failure.reason,
            'forbidden': [list(pair) for pair in report.failure.forbidden],
        },
        "makespan_min": plan.makespan_min,
        "iterations": plan.iterations,
        "issues": list(plan.issues),
        "movements": {
            key: _movement_payload(value)
            for key, value in plan.movements.items()
        },
        "schedule": {
            key: _schedule_payload(value)
            for key, value in sorted(plan.schedule.schedules.items())
        },
        "deadlines": (
            None if plan.deadlines is None else plan.deadlines.as_dict()
        ),
    }


def _movement_payload(movement: PlannedMovement) -> dict[str, Any]:
    return {
        "aircraft_id": movement.aircraft_id,
        "kind": movement.kind,
        "start_min": movement.start_min,
        "end_min": movement.end_min,
        "duration_min": movement.duration_min,
        "length_m": movement.length_m,
        "node_ids": list(movement.node_ids),
        "runway_id": movement.runway_id,
        "wing_form": movement.wing_form,
        "motion_model": movement.motion_model,
        "engine_on": movement.engine_on,
        "tractor_id": movement.tractor_id,
        "dynamics_trace": movement.dynamics_trace,
        "poses": [[pose.x, pose.y, pose.heading_deg] for pose in movement.poses],
    }


def _summary_payload(report: ScenarioReport, paths: dict[str, Path]) -> dict[str, Any]:
    audit = report.audit
    plan = report.plan
    return {
        "execution": execution_record(report),
        "scenario": report.scenario.name,
        "scenario_path": report.scenario_path,
        "aircraft_count": len(report.scenario.fleet),
        "launch_required": sum(
            1 for aircraft in report.scenario.fleet if aircraft.launch_required
        ),
        "slot_count": len(report.scenario.slots),
        "row_count": len(report.scenario.rows),
        "feasible": report.feasible,
        "attempts": report.attempts,
        "forbidden": [list(pair) for pair in report.forbidden],
        "notes": list(report.notes),
        "allocation": {
            "status": report.allocation.status,
            "solver": report.allocation.solver,
            "makespan_min": report.allocation.makespan_min,
            "objective": report.allocation.objective,
            "best_bound": report.allocation.best_bound,
        },
        "plan": None
        if plan is None
        else {
            "valid": plan.valid,
            "makespan_min": plan.makespan_min,
            "batch_context": plan.batch_context,
            "iterations": plan.iterations,
            "issues": list(plan.issues),
        },
        "audit": None
        if audit is None
        else {
            "ok": audit.ok,
            "frames": audit.frames,
            "moved_frames": audit.moved_frames,
            "min_separation_m": audit.min_separation_m,
            "min_separation_time_min": audit.min_separation_time_min,
            "final_states": dict(sorted(audit.final_states.items())),
            "issues": list(audit.issues),
        },
        "clearance": None
        if report.clearance is None
        else {
            "ok": report.clearance.ok,
            "required_m": report.clearance.required_m,
            "final_min_m": report.clearance.final_min_m,
            "path_min_m": report.clearance.path_min_m,
            "checked_slots": report.clearance.checked_slots,
            "checked_path_poses": report.clearance.checked_path_poses,
            "violations": list(report.clearance.violations),
            "warnings": list(report.clearance.warnings),
        },
        "wall_seconds": report.wall_seconds,
        "artifacts": {key: str(value) for key, value in paths.items()},
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
