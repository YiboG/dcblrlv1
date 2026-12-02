"""Reproducible V2 attempts from the unified BaseData/layout JSON.

Compile the selected batch and prepare legal candidates in memory. Saved YAML
is an explicit replay snapshot, not a second business input. Legacy YAML is
accepted only when selected explicitly. Geometry and safety margins remain
unchanged, and scheduling results are audited separately from execution.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
import traceback
from dataclasses import replace
from pathlib import Path

import yaml

from .geometry import aircraft_polygon, deck_polygon, island_polygon, validate_layout
from .scenario import load_scenario_v2


def execution_projection(source_path: Path, output_path: Path) -> dict:
    """Activate only safe, resource-configured candidates, preserving poses."""
    scene = load_scenario_v2(source_path)
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    raw_errors = validate_layout(scene)
    deck, island = deck_polygon(scene), island_polygon(scene)
    half = scene.clearance_m / 2
    pools = scene.metadata["two_phase_slots"]
    configured = set(pools["recovery"]) | set(pools["launch"])
    accepted = []
    restrictions, excluded = [], []
    # Takeoff points are mandatory. No other candidate may invalidate them.
    ordered = sorted(scene.slots, key=lambda s: (s.id not in pools["launch"], s.id))
    for slot in ordered:
        if slot.id not in configured:
            excluded.append({"slot": slot.id, "reason": "no configured BaseData support resources/launch role"})
            continue
        types = []
        for kind in slot.supported_types:
            craft = scene.aircraft_types[kind]
            shape = aircraft_polygon(craft, slot.pose, half)
            reason = None
            if not deck.covers(shape):
                reason = "footprint outside deck"
            elif island.intersects(shape) or island.distance(shape) < half:
                reason = "island clearance"
            elif not craft.fits_envelope(slot.envelope_length_m, slot.envelope_width_m):
                reason = "slot envelope"
            if reason:
                restrictions.append({"slot": slot.id, "aircraft_type": kind, "reason": reason})
            else:
                types.append(kind)
        if not types:
            excluded.append({"slot": slot.id, "reason": "no individually legal aircraft type"})
            continue
        slot = replace(slot, supported_types=tuple(types))
        # Keep mutually exclusive positions as alternatives. Whether another
        # aircraft actually occupies the conflicting footprint is a scheduling
        # and route query condition, not a permanent catalogue prohibition.
        accepted.append(slot)
    active = {s.id: s for s in accepted}
    assert set(pools['launch']) <= set(active), 'A mandatory launch point is invalid'
    raw['slots'] = [dict(s, supported_types=list(active[s['id']].supported_types))
                    for s in raw['slots'] if s['id'] in active]
    row_changes = []
    rows = []
    for row in raw['rows']:
        row['slot_ids'] = [sid for sid in row['slot_ids'] if sid in active]
        if not row['slot_ids']:
            continue
        # Keep grouping annotations unchanged. An annotated row entrance is
        # neither a mandatory waypoint nor a physical reachability gate.
        rows.append(row)
    raw['rows'] = rows
    for slot in raw['slots']:
        row = next(r for r in rows if r['id'] == slot['row'])
        slot['index'] = row['slot_ids'].index(slot['id'])
    raw['metadata']['two_phase_slots'] = {key: [sid for sid in ids if sid in active] for key, ids in pools.items()}
    raw['metadata']['slot_catalogue_mode'] = 'alternatives'
    # The immutable BaseData in metadata retains all coverage. The executable
    # projection only references active positions, without creating instances.
    for resource in raw['task_rules'].get('fixed_resources', []):
        resource['slot_ids'] = [sid for sid in resource['slot_ids'] if sid in active]
    projection = {'source_catalogue_count': len(scene.slots), 'active_catalogue_count': len(active),
                  'active_slot_ids': sorted(active), 'excluded': excluded, 'type_restrictions': restrictions,
                  'row_entrance_changes': row_changes, 'original_layout_errors': raw_errors,
                  'coordinates_changed': False, 'clearance_changed': False}
    raw['metadata']['execution_projection'] = copy.deepcopy(projection)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding='utf-8')
    derived = load_scenario_v2(output_path)
    errors = validate_layout(derived)
    projection['execution_layout_errors'] = errors
    if errors:
        raise ValueError('Execution projection remains invalid: ' + '; '.join(errors[:20]))
    return projection


def _write_execution_snapshot(scene, raw: dict, output_path: Path) -> None:
    """Save a replay snapshot; the solver receives the in-memory scene."""
    snapshot = copy.deepcopy(raw)
    active = {slot.id: slot for slot in scene.slots}
    original_slots = {item['id'] for item in snapshot['slots']}
    snapshot['slots'] = [dict(item, supported_types=list(active[item['id']].supported_types),
                              index=active[item['id']].index_in_row)
                         for item in snapshot['slots'] if item['id'] in active]
    snapshot['slots'].extend(dict(id=slot.id, zone=slot.zone, row=slot.row, index=slot.index_in_row,
                                  pose=[slot.pose.x, slot.pose.y, slot.pose.heading_deg],
                                  supported_types=list(slot.supported_types), roles=list(slot.roles),
                                  envelope_length_m=slot.envelope_length_m, envelope_width_m=slot.envelope_width_m)
                             for slot in scene.slots if slot.id not in original_slots)
    rows = {row.id: row for row in scene.rows}
    original_rows = {item['id'] for item in snapshot['rows']}
    snapshot['rows'] = [dict(item, slot_ids=list(rows[item['id']].slot_ids))
                        for item in snapshot['rows'] if item['id'] in rows]
    snapshot['rows'].extend(dict(id=row.id, zone=row.zone, slot_ids=list(row.slot_ids),
                                 entrance_pose=[row.entrance_pose.x, row.entrance_pose.y, row.entrance_pose.heading_deg])
                            for row in scene.rows if row.id not in original_rows)
    snapshot['task_rules']['fixed_resources'] = [
        dict(resource, slot_ids=list(resource['slot_ids'])) for resource in scene.task_rules.fixed_resources
    ]
    snapshot['metadata'] = copy.deepcopy(scene.metadata)
    from .static_contract import CONTRACT
    if scene.metadata.get('static_execution_contract') == CONTRACT:
        tasks = {a.id:list(a.tasks) for a in scene.fleet}
        for aircraft in snapshot['fleet']:
            aircraft['tasks'] = tasks[aircraft['id']]
        snapshot['task_rules']['precedence'] = {j:list(p) for j,p in scene.task_rules.precedence.items()}
    output_path.write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding='utf-8')


def run_attempt(source: Path, output: Path, *, batch_id: str | None = None,
                layout_id: str | None = None, time_limit: float = 30., motion_backend: str = 'legacy',
                algorithm: str | None = None, rl_policy_path: str | None = None) -> dict:
    from .algorithms import ALGORITHMS, DEFAULT_ALGORITHM, algorithm_id, execution_record, solve_with_algorithm
    from .pipeline import export_report

    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    payload = {'source': str(source), 'status': 'ERROR',
               'full_basedata_execution_passed': False}
    try:
        if motion_backend != 'legacy':
            raise ValueError('静态联合调度要求 motion_backend=legacy')
        selected_algorithm = DEFAULT_ALGORITHM if algorithm is None else algorithm_id(algorithm)
        derived = output / 'execution_scenario.yaml'
        payload['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        if source.suffix.lower() == '.json':
            from .layout_input import compile_layout_input, layout_to_scenario_dict
            from .execution_input import prepare_execution_scenario
            scene = compile_layout_input(source, batch_id=batch_id, layout_id=layout_id)
            scene=prepare_execution_scenario(scene, selected_algorithm)
            payload['input_kind'] = 'layout_input'
            selected = scene.metadata['layout_input']
            payload['source_sha256'] = selected['source_sha256']
            payload['batch_id'] = selected.get('batch_id', batch_id)
            payload['layout_id'] = selected.get('layout_id', layout_id)
            payload['projection'] = scene.metadata.get('execution_projection', {
                'source_catalogue_count': len(scene.slots), 'active_catalogue_count': len(scene.slots),
                'active_slot_ids': sorted(slot.id for slot in scene.slots),
                'coordinates_changed': False, 'clearance_changed': False,
            })
            snapshot_template = layout_to_scenario_dict(selected['source_payload'],
                                                        batch_id=payload['batch_id'], layout_id=payload['layout_id'])
            _write_execution_snapshot(scene, snapshot_template, derived)
        else:
            if batch_id is not None or layout_id is not None:
                raise ValueError('batch_id/layout_id are only available for the unified layout JSON input')
            payload['input_kind'] = 'legacy_yaml'
            payload['projection'] = execution_projection(source, derived)
            scene = load_scenario_v2(derived)
        print('Projection prepared: ' + str(payload['projection']['active_catalogue_count']) + ' active candidates', flush=True)
        mode = scene.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode', 'two_phase')
        payload['scheduling_mode'] = mode
        if mode == 'batch':
            payload['route'] = 'V2 ordered whole-batch'
        elif mode == 'staged_batch':
            payload['route'] = 'V2 four-stage batch'
        payload['motion_backend']=motion_backend
        policy_options = {'rl_policy_path': rl_policy_path} if selected_algorithm == 'static_deck_rl_v1' else {}
        report=solve_with_algorithm(scene,algorithm=selected_algorithm,scenario_path=str(derived),time_limit_seconds=time_limit,
            progress=lambda msg:print(msg,flush=True),**policy_options)
        if (payload['input_kind'] == 'layout_input' and report.feasible
                and report.scenario.metadata.get('static_execution_contract')):
            _write_execution_snapshot(report.scenario, snapshot_template, derived)
        payload['execution']=execution_record(report)
        payload['route']=ALGORITHMS[selected_algorithm]['label']
        repairs = []
        forbidden = set()
        # Repair a concrete failed recovery/launch assignment, rather than
        # interpreting a scheduling optimum as an executable geometric plan.
        payload['route_repairs'] = repairs
        from .viewer import write_viewer, _shared_display_frames
        from .run_timing import phase
        display_frames = _shared_display_frames(report)
        components = {}
        export_options = dict(_display_frames=display_frames, _components=components)
        with phase('export.replay', shared_frames=display_frames is not None, components=components):
            paths = export_report(report, output, **export_options)
            payload.update(status='GEOMETRIC_PLAN_PASSED' if report.feasible else 'PLAN_FAILED',
                           geometric_plan_feasible=report.feasible, allocation_status=report.allocation.status,
                           allocation_solver=report.allocation.solver, notes=list(report.notes),
                           failure=None if report.failure is None else report.failure.reason,
                           makespan_min=report.makespan_min, artifacts={k: str(v) for k, v in paths.items()},
                           audit_issues=[] if report.audit is None else list(report.audit.issues),
                           clearance_violations=[] if report.clearance is None else list(report.clearance.violations))
            if report.plan is not None:
                if report.plan.batch_context:
                    payload['batch_context'] = report.plan.batch_context
                from .basedata_audit import audit_basedata_plan
                payload['basedata_audit'] = audit_basedata_plan(scene, report.plan)
                payload['full_basedata_execution_passed'] = bool(
                    report.feasible and payload['basedata_audit'].get('status') == 'PASS'
                )
            if report.plan is not None:
                from .figure import write_layout_svg
                payload['artifacts']['viewer'] = str(write_viewer(report, output / 'viewer.html', **export_options))
                payload['artifacts']['figure'] = str(write_layout_svg(report, output / 'layout.svg', include_images=False))
    except Exception as exc:
        from .algorithms import UnsupportedAlgorithmError,export_rejection
        if isinstance(exc,UnsupportedAlgorithmError):
            payload['execution']=exc.execution
            export_rejection(exc,output)
        payload.update(status='ERROR', error=str(exc), traceback=traceback.format_exc())
        print(payload['traceback'], flush=True)
    payload['elapsed_seconds'] = time.perf_counter() - started
    (output / 'attempt.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in payload.items() if k not in ('projection', 'traceback', 'basedata_audit')}, ensure_ascii=False), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--layout-input', type=Path, help='unified layout_input.json; the default business input')
    inputs.add_argument('--input-dir', type=Path, help='explicit legacy directory containing scenario_Nac.yaml')
    parser.add_argument('--output-dir', type=Path, default=root / '.bawooha-docs/experiments/basedata29-routes/artifacts/runs')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--counts', nargs='+', type=int, help='select batch-Nac (default: 4 10 15)')
    selection.add_argument('--batch-id', help='select an explicit batch in the unified JSON')
    parser.add_argument('--layout-id', help='select an explicit layout in the selected batch')
    parser.add_argument('--time-limit', type=float, default=30.)
    from .algorithms import ALGORITHMS, DEFAULT_ALGORITHM, algorithm_help
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS), default=DEFAULT_ALGORITHM,
                        help="algorithm identity; " + algorithm_help())
    parser.add_argument("--rl-policy", help="checkpoint required by static_deck_rl_v1")
    args = parser.parse_args()
    results = []
    if args.input_dir is not None:
        if args.batch_id is not None or args.layout_id is not None:
            parser.error('--batch-id/--layout-id require --layout-input')
        for count in args.counts or [4, 10, 15]:
            results.append(run_attempt(args.input_dir / f'scenario_{count}ac.yaml', args.output_dir / f'v2_{count}ac',
                                       time_limit=args.time_limit, algorithm=args.algorithm, rl_policy_path=args.rl_policy))
    else:
        from .layout_input import DEFAULT_LAYOUT_INPUT
        if args.layout_input is not None:
            # An explicit file is authoritative: never switch to a sibling
            # example to make its batch selection succeed.
            batches = ([args.batch_id] if args.batch_id else
                       [f'batch-{count}ac' for count in args.counts] if args.counts else [None])
            requests = [(args.layout_input, batch_id) for batch_id in batches]
        elif args.batch_id is not None:
            requests = [(DEFAULT_LAYOUT_INPUT, args.batch_id)]
        else:
            requests = [
                (DEFAULT_LAYOUT_INPUT if count == 4 else DEFAULT_LAYOUT_INPUT.with_name(f'layout_input_{count}ac.json'),
                 f'batch-{count}ac')
                for count in args.counts or [4, 10, 15]
            ]
        for source, batch_id in requests:
            label = re.sub(r'[^\w.-]', '_', batch_id.removeprefix('batch-') if batch_id else 'selected')
            results.append(run_attempt(source, args.output_dir / f'v2_{label}', batch_id=batch_id,
                                       layout_id=args.layout_id, time_limit=args.time_limit,
                                       algorithm=args.algorithm, rl_policy_path=args.rl_policy))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'benchmark_summary.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    if any(result['status'] == 'ERROR' for result in results):
        return 1
    return 0 if all(result['full_basedata_execution_passed'] for result in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
