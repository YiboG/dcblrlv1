"""最小可运行示例：静态调度 a+b 流程（1/4/6/12/13 档 + packed_forward 前挤）。

用法：
  python -m deck_rl_v2 program --scenario <输入.json> ...   # 原有 CLI
  python run_static.py examples/13ac_input.json --sizes 12 13 --budget 600
依赖：pip install shapely ortools numpy torch（torch 仅 RL 可选；本脚本不需要）
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from deck_rl_v2.algorithms import solve_with_algorithm
from deck_rl_v2.layout_input import compile_layout_input

RATIOS = {1: (1, 0, 0), 4: (2, 1, 1), 6: (2, 2, 2), 12: (5, 4, 3), 13: (5, 5, 3)}
TYPES = ('A类飞机', 'B类飞机', 'C类飞机')

def build(raw, count):
    payload = json.loads(json.dumps(raw, ensure_ascii=False))
    layout = payload['batches'][0]['layouts'][0]
    chosen = []
    for name, quota in zip(TYPES, RATIOS[count]):
        chosen += [p for p in layout['aircrafts'] if p['stype'] == name][:quota]
    chosen.sort(key=lambda p: p['recoveryOrder'])
    for i, p in enumerate(chosen, 1):
        p['recoveryOrder'] = p['preOrder'] = p['postOrder'] = i
        p['arrivalTimeMin'] = 3.0 + 2.0 * (i - 1)
    layout['aircrafts'] = chosen
    geom = payload['baseData']['geometry']
    order = [p['sid'] for p in chosen]
    geom['batch']['launch_order'] = [a for a in geom['batch'].get('launch_order', order) if a in order] or order
    if geom['batch'].get('objective_anchor_min') is not None:
        geom['batch']['objective_anchor_min'] = 3.0
    mutex = set()
    for job in payload['baseData']['job']:
        for other in job.get('vmutexJobs') or []:
            if other: mutex.add(tuple(sorted((job['id'], other))))
    geom['static_schedule_v1'] = {'schema': 'static_schedule_v1',
        'restricted_slot_ids': ['G08','G09','G10','G11','G12','A09'],
        'global_mutex': [list(p) for p in sorted(mutex)], 'recovery_rollout_exempt': True}
    layout['layoutID'] = f'static-deck-{count}ac'
    return payload

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('--sizes', type=int, nargs='+', default=[12, 13])
    ap.add_argument('--budget', type=float, default=600.)
    ap.add_argument('--packed', action='store_true', help='>13 机前挤模式（自动克隆机队）')
    ap.add_argument('--out', default='out')
    a = ap.parse_args()
    raw = json.loads(Path(a.source).read_text(encoding='utf-8'))
    ok = True
    for count in a.sizes:
        cfg = Path(a.out) / f'{count}ac'
        cfg.mkdir(parents=True, exist_ok=True)
        payload = build(raw, min(count, 13))
        if a.packed and count > 13:
            def deep(o, old, new):
                if isinstance(o, dict): return {k: deep(v, old, new) for k, v in o.items()}
                if isinstance(o, list): return [deep(v, old, new) for v in o]
                return o.replace(old, new) if isinstance(o, str) and old in o else o
            base = payload['batches'][0]['layouts'][0]['aircrafts']
            for k in range(count - 13):
                proto = base[k % len(base)]; nid = f'Q{k+1:02d}'
                clone = deep(json.loads(json.dumps(proto)), proto['sid'], nid); clone['sid'] = nid
                base.append(clone)
            base.sort(key=lambda p: p['sid'])
            for i, p in enumerate(base, 1):
                p['recoveryOrder'] = p['preOrder'] = p['postOrder'] = i
                p['arrivalTimeMin'] = 3.0 + 2.0 * (i - 1)
            payload['batches'][0]['layouts'][0]['aircrafts'] = base
            payload['baseData']['geometry']['batch']['launch_order'] = [p['sid'] for p in base]
            payload['baseData']['geometry']['static_schedule_v1']['parking_mode'] = 'packed_forward'
        p = cfg / 'input.json'; p.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        scene = compile_layout_input(p)
        t = time.perf_counter()
        rep = solve_with_algorithm(scene, algorithm='static_deck_v1', scenario_path=str(p),
                                   time_limit_seconds=a.budget, seed=7, progress=lambda m: print(' |', m, flush=True))
        print(f'{count}ac: feasible={rep.feasible} cmax=', rep.allocation.makespan_min,
              f'({time.perf_counter()-t:.0f}s)', flush=True)
        ok &= rep.feasible
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
