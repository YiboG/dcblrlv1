"""Smoke-scale training/validation entry for the StaticChainEnv prototype.

Phase 1 (this script): heuristic-policy validation harness — epsilon-greedy
over the same hand rules used by the solver's chain search (fewest-options
first, west-first spots), reporting success rate / tow counts versus random
and rule baselines on repeated rollouts.  The masked PPO trainer plugs into
the same env once demonstrations exist (see RL-DESIGN.md §3).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ..layout_input import compile_layout_input
from ..static_deck import _service_sites
from .static_env import StaticChainEnv


def _parking_from_greedy(scene):
    """Deterministic greedy parking, mirroring solve_static_deck's preference."""
    import math
    from ..static_deck import profile, restricted_region
    from ..geometry import aircraft_polygon, island_polygon
    spec = profile(scene) or {}
    region = restricted_region(scene, spec)
    island = island_polygon(scene).buffer(scene.clearance_m)
    entry = next(k for k in scene.keypoints if k.id == 'recovery_entry')
    support = {p.id: {s.id for s in _service_sites(scene, p)} for p in scene.fleet}
    occupied = set(scene.deck_slot_ids)
    world, shapes = {}, {}
    for plane in sorted(scene.fleet, key=lambda x: x.recovery_order):
        options = []
        for site in scene.compatible_slots(plane.id):
            if site.id in occupied or 'launch_staging' in site.roles:
                continue
            shape = aircraft_polygon(scene.aircraft_type(plane.id), site.pose, form='unfolded')
            if region is not None and region.intersects(shape):
                continue
            if shape.intersects(island):
                continue
            if any(shape.distance(o) < scene.clearance_m for o in shapes.values()):
                continue
            options.append(site)
        options.sort(key=lambda s: (0 if s.id in support[plane.id] else 1,
                                    0 if 'recovery_slot' in s.roles else 1,
                                    math.hypot(s.pose.x - entry.pose.x, s.pose.y - entry.pose.y)))
        if not options:
            return None
        world[plane.id] = options[0].id
        shapes[plane.id] = aircraft_polygon(scene.aircraft_type(plane.id),
                                            options[0].pose, form='unfolded')
    return world


def run_baseline(scene, parking, policy, seed):
    env = StaticChainEnv(scene, parking)
    rng = random.Random(seed)
    while True:
        actions = env.actions()
        if not actions:
            reward, done, info = env._finish('dead_end')
            break
        if policy == 'random':
            action = rng.choice(actions)
        else:  # rule：候选最少的飞机先动；等待位西端优先
            counts = Counter(a[1] for a in actions if a[0] == 'to-stand')
            tos = [a for a in actions if a[0] == 'to-stand'] or actions
            aid = min(counts) if counts else None
            pool = [a for a in tos if a[1] == aid] or tos
            action = min(pool, key=lambda a: scene.slot_by_id[a[2]].pose.x)
        reward, done, info = env.step(action)
        if done:
            break
    return info, env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    scene = compile_layout_input(args.input)
    parking = _parking_from_greedy(scene)
    if parking is None:
        raise SystemExit('贪心停放失败，无法构造环境')
    report = {}
    for policy in ('rule', 'random'):
        stats = []
        for episode in range(args.episodes):
            info, _env = run_baseline(scene, parking, policy, args.seed + episode)
            stats.append(info)
        ok = sum(1 for s in stats if s['valid'])
        tows = sum(s['tows'] for s in stats) / max(1, len(stats))
        asides = sum(s['asides'] for s in stats) / max(1, len(stats))
        report[policy] = dict(episodes=len(stats), success=ok, success_rate=ok / len(stats),
                              avg_tows=round(tows, 2), avg_asides=round(asides, 2))
        print(f'{policy}: 成功率 {ok}/{len(stats)}，平均转场 {tows:.2f}，平均让位 {asides:.2f}')
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
