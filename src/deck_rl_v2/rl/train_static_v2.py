"""Train the v2 chain policy: BC(rule expert) + masked PPO, then evaluate.

Phases: (1) BC on rule-policy rollouts over jittered parkings; (2) PPO with
clipped objective, terminal-return advantage and entropy bonus; (3) eval on
held-out seeds against rule/random baselines.  Output: policy .pt + metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..layout_input import compile_layout_input
from ..geometry import aircraft_polygon, island_polygon
from ..static_deck import _service_sites, _with_packed_slots, profile, restricted_region
from .static_env import StaticChainEnv
from .static_policy import ChainPolicyValue, save_policy


def parking_options_for(scene, plane, world_shapes, occupied):
    region = restricted_region(scene, profile(scene))
    island = island_polygon(scene).buffer(scene.clearance_m)
    support = {s.id for s in _service_sites(scene, plane)}
    entry = next(k for k in scene.keypoints if k.id == 'recovery_entry')
    options = []
    packed_slots = {
        site.id for site in scene.slots
        if site.id.startswith('__free_recovery__:PK')
    }
    for site in scene.compatible_slots(plane.id):
        if site.id in occupied or 'launch_staging' in site.roles:
            continue
        if packed_slots and site.id not in packed_slots:
            continue
        shape = aircraft_polygon(scene.aircraft_type(plane.id), site.pose, form='unfolded')
        if region is not None and region.intersects(shape):
            continue
        if shape.intersects(island):
            continue
        if any(shape.distance(o) < scene.clearance_m for o in world_shapes.values()):
            continue
        options.append((site, shape, support))
    if packed_slots:
        options.sort(key=lambda item: -item[0].pose.x)
    else:
        options.sort(key=lambda t: (0 if t[0].id in t[2] else 1,
                                    0 if 'recovery_slot' in t[0].roles else 1,
                                    math.hypot(t[0].pose.x - entry.pose.x,
                                               t[0].pose.y - entry.pose.y)))
    return options


def prepare_training_scene(scene, *, packed=False):
    """Apply the solver's deterministic packed-forward pose grid for training."""
    return _with_packed_slots(scene) if packed else scene


def build_parking(scene, rng=None, jitter=0.0):
    occupied = set(scene.deck_slot_ids)
    world, shapes = {}, {}
    for plane in sorted(scene.fleet, key=lambda x: x.recovery_order):
        options = parking_options_for(scene, plane, shapes, occupied)
        if not options:
            return None
        pick = 0
        if rng is not None and options[1:] and rng.random() < jitter:
            pick = rng.randrange(min(4, len(options)))
        site, shape, _ = options[pick]
        world[plane.id] = site.id
        shapes[plane.id] = shape
        occupied.add(site.id)
    return world


def rule_action(env, scene):
    actions = env.actions()
    if not actions:
        return None
    counts = Counter(a[1] for a in actions if a[0] == 'to-stand')
    tos = [a for a in actions if a[0] == 'to-stand'] or actions
    aid = min(counts) if counts else None
    pool = [a for a in tos if a[1] == aid] or tos
    return min(pool, key=lambda a: scene.slot_by_id[a[2]].pose.x)


def rollout(env, scene, policy=None, rng=None, greedy=False):
    """Return proxy transitions with behavior log-probability/value evidence."""
    traj = []
    while True:
        if not env.pending:
            reward, done, info = env._finish('ok')
            return traj, reward, info
        actions = env.actions()
        if not actions:
            reward, done, info = env._finish('dead_end')
            return traj, reward, info
        cand, glob = env.featurize(actions)
        if policy is None:
            choice = (rule_action(env, scene) if rng is None
                      else rng.choice(actions))
            idx = actions.index(choice)
            old_logp = None
            old_value = None
        else:
            with torch.no_grad():
                scores, value = policy(cand, glob)
            probs = torch.softmax(scores, dim=0).clamp_min(1e-8)
            if greedy or rng is None:
                idx = int(torch.argmax(probs))
            else:
                idx = int(torch.multinomial(probs, 1))
            old_logp = torch.log(probs[idx]).detach()
            old_value = value.detach()
        traj.append((cand, glob, idx, len(actions), old_logp, old_value))
        reward, done, info = env.step(actions[idx])
        if done:
            return traj, reward, info


def bc_train(policy, scenes, episodes, rng, jitter, opt):
    losses = []
    for _ in range(episodes):
        scene = scenes[rng.randrange(len(scenes))]
        parking = build_parking(scene, rng, jitter)
        if parking is None:
            continue
        env = StaticChainEnv(scene, parking)
        traj, _, info = rollout(env, scene, None, None)  # rule expert
        for cand, glob, idx, _n, _old_logp, _old_value in traj:
            scores, _ = policy(cand, glob)
            losses.append(F.cross_entropy(scores.unsqueeze(0), torch.tensor([idx])))
        if not info['valid']:
            continue
    if not losses:
        return None
    loss = torch.stack(losses).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    opt.step()
    return float(loss.detach())


def ppo_train(policy, scenes, episodes, rng, jitter, opt, clip=0.2, entropy=0.01):
    batch = []
    for _ in range(episodes):
        scene = scenes[rng.randrange(len(scenes))]
        parking = build_parking(scene, rng, jitter)
        if parking is None:
            continue
        env = StaticChainEnv(scene, parking)
        traj, reward, info = rollout(env, scene, policy, rng)
        for cand, glob, idx, n, old_logp, old_value in traj:
            if old_logp is None or old_value is None:
                continue
            batch.append((cand, glob, idx, old_logp, reward, old_value, n))
    if not batch:
        return None
    stats = []
    for cand, glob, idx, old_logp, ret, old_value, n in batch:
        scores, v = policy(cand, glob)
        logp = torch.log_softmax(scores, dim=0)[idx]
        ratio = torch.exp(logp - old_logp)
        target = torch.as_tensor(ret, dtype=v.dtype, device=v.device)
        adv = target - old_value.to(v.device)
        surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
        ent = -(torch.softmax(scores, dim=0) * torch.log_softmax(scores, dim=0)).sum()
        loss = -surr + 0.5 * (v - target).pow(2) - entropy * ent
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
        stats.append(float(loss.detach()))
    return float(np.mean(stats))


def evaluate(scene, policy, seeds, jitter):
    results = {}
    for name in ('rule', 'random', 'policy'):
        ok, tows, asides = 0, 0., 0.
        for seed in seeds:
            rng = random.Random(seed)
            parking = build_parking(scene, rng, jitter)
            if parking is None:
                continue
            env = StaticChainEnv(scene, parking)
            if name == 'rule':
                _, _, info = rollout(env, scene, None, None)
            elif name == 'random':
                _, _, info = rollout(env, scene, None, rng)
            else:
                _, _, info = rollout(env, scene, policy, None, greedy=True)
            ok += 1 if info['valid'] else 0
            tows += info['tows']
            asides += info['asides']
        results[name] = dict(success=ok, total=len(seeds), rate=round(ok / len(seeds), 3),
                             avg_tows=round(tows / len(seeds), 2),
                             avg_asides=round(asides / len(seeds), 2))
        print(f'{name}: {ok}/{len(seeds)}，转场 {results[name]["avg_tows"]}，'
              f'让位 {results[name]["avg_asides"]}')
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path, nargs='+')
    parser.add_argument('--bc-episodes', type=int, default=200)
    parser.add_argument('--ppo-iters', type=int, default=60)
    parser.add_argument('--ppo-episodes', type=int, default=16)
    parser.add_argument('--jitter', type=float, default=0.35)
    parser.add_argument('--packed', action='store_true',
                        help='前挤模式：向场景注入梳状自由位姿格')
    parser.add_argument('--out', type=Path,
                        default=Path(r'.bawooha-docs/experiments/static-schedule-ship/artifacts/runs/chain-policy.pt'))
    parser.add_argument('--metrics', type=Path,
                        default=Path(r'.bawooha-docs/experiments/static-schedule-ship/artifacts/runs/chain-metrics.json'))
    args = parser.parse_args()
    torch.manual_seed(7)
    rng = random.Random(7)
    scenes = [
        prepare_training_scene(compile_layout_input(path), packed=args.packed)
        for path in args.input
    ]
    policy = ChainPolicyValue()
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    print('== BC（规则专家）==')
    for chunk in range(4):
        loss = bc_train(policy, scenes, args.bc_episodes // 4, rng, args.jitter, opt)
        print(f'  bc[{chunk}] loss={loss}')
    print('== PPO ==')
    for it in range(args.ppo_iters):
        loss = ppo_train(policy, scenes, args.ppo_episodes, rng, args.jitter, opt)
        if it % 10 == 0 or it == args.ppo_iters - 1:
            print(f'  ppo[{it}] loss={loss}')
    print('== Held-out 评测（seed 100-149，jitter 0.5）==')
    results = {}
    for scene in scenes:
        print(f'-- {scene.name} --')
        results[scene.name] = evaluate(scene, policy, list(range(100, 150)), 0.5)
    save_policy(
        policy,
        args.out,
        training_config={
            'bc_episodes': args.bc_episodes,
            'ppo_iters': args.ppo_iters,
            'ppo_episodes': args.ppo_episodes,
            'jitter': args.jitter,
            'seed': 7,
        },
        dataset_identity='static-chain-proxy-v1',
        scenario_identities=tuple(scene.name for scene in scenes),
        metrics=results,
    )
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(
        dict(config={k: str(v) for k, v in vars(args).items()}, results=results),
        ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'策略已保存 {args.out}')


if __name__ == '__main__':
    main()
