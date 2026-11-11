"""Reproduce the desktop dynamic experiment from saved V2 baseline artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deck_rl_v2.dynamic import (Disturbance, export_dynamic_result, make_preset,
                               run_dynamic_experiment)
from render_v2_artifacts import load_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', required=True, type=Path)
    parser.add_argument('--baseline-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--preset', choices=('mild', 'conflict', 'multi'), default='conflict')
    parser.add_argument('--disturbances', type=Path, help='JSON array of aircraft_id/kind/mode/value')
    parser.add_argument('--mode', choices=('controlled', 'unchecked', 'both'), default='both')
    args = parser.parse_args()
    prefix = args.scenario.stem
    summary = args.baseline_dir / f'{prefix}_summary.json'
    report = load_report(args.scenario,
        args.baseline_dir / f'{prefix}_allocation.json',
        args.baseline_dir / f'{prefix}_plan.json', summary if summary.exists() else None)
    if report.plan is None or not report.feasible:
        parser.error('saved baseline must be feasible and audited')
    if args.disturbances:
        deviations = tuple(Disturbance(**row) for row in json.loads(args.disturbances.read_text(encoding='utf-8')))
    else:
        preset = make_preset(report.plan, args.preset, progress=print)
        print(preset.note)
        deviations = preset.disturbances
    modes = ('unchecked', 'controlled') if args.mode == 'both' else (args.mode,)
    for mode in modes:
        result = run_dynamic_experiment(report.plan, deviations, controlled=mode == 'controlled', progress=print)
        paths = export_dynamic_result(result, args.output_dir / mode)
        print(json.dumps({
            'mode': mode, 'status': result.status, 'audit': result.audit.feasible,
            'baseline_min': result.baseline.makespan_min, 'makespan_min': result.makespan_min,
            'end_time_min': result.end_time_min, 'launched': result.finished_count,
            'unresolved': result.unresolved_count, 'seconds': round(result.wall_seconds, 3),
            'summary': str(paths['summary']),
        }, ensure_ascii=False))


if __name__ == '__main__':
    main()
