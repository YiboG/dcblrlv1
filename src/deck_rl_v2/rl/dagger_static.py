"""DAGGER-style fine-tune on real solver traces (search-cost aligned labels).

Reads STATIC_CHAIN_TRACE jsonl (parking + chain events from successful
solves), replays each chain through StaticChainEnv state machinery to
featurize (state, chosen-action) pairs — bypassing the L1 mask so that
mask-false-negative expert actions are still learned (superset principle) —
then BC-fine-tunes the policy and re-evaluates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ..layout_input import compile_layout_input
from .static_env import StaticChainEnv
from .static_policy import ChainPolicyValue, candidate_features, global_features, load_policy, save_policy
from .train_static_v2 import evaluate


def replay_trace(scene, trace, node_target=None):
    """Yield (cand_tensor, glob_tensor, label_idx, node_target) pairs."""
    env = StaticChainEnv(scene, trace['parking'])
    samples = []
    items = trace['chain']
    deltas = [float(item[4]) if len(item) > 4 else 0. for item in items]
    scale = max(1., sum(deltas))
    for index in range(len(items)):
        kind, aid, _origin_id, target_id = items[index][:4]
        ctg = sum(deltas[index:]) / scale
        actions = env.actions()
        chosen = (kind, aid, target_id)
        # 掩码超集原则：专家动作不在 L1 候选内（假阴性）也照样学
        if chosen not in actions:
            actions = actions + [chosen]
        rows, tows, asides = [], env.tows, env.asides
        for a_kind, a_aid, slot_id in actions:
            site = env.scene.slot_by_id[slot_id]
            cur = env.world[a_aid].pose
            rows.append(candidate_features(a_kind, cur.x, cur.y, site.pose.x, site.pose.y,
                                           len(env.pending), tows, asides))
        glob = global_features(len(env.pending), len({s.id for s in env.world.values()}),
                               len(env.scene.slots), tows, asides,
                               env.steps, env.max_steps)
        samples.append((torch.tensor(rows, dtype=torch.float32),
                        torch.tensor(glob, dtype=torch.float32),
                        actions.index(chosen), node_target))
        env.step(chosen)  # 专家动作在 env 语义下必然可执行
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('traces', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--policy', type=Path,
                        default=Path(r'.bawooha-docs/test/static-schedule-ship/runs/chain-policy-v21.pt'))
    parser.add_argument('--out', type=Path,
                        default=Path(r'.bawooha-docs/test/static-schedule-ship/runs/chain-policy-v22.pt'))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    scenes = {}
    for path in args.inputs:
        scene = compile_layout_input(path)
        scenes[scene.name] = scene
    policy = load_policy(args.policy)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    samples = []
    for line in args.traces.read_text(encoding='utf-8').splitlines():
        trace = json.loads(line)
        scene = next((s for s in scenes.values()
                      if set(trace['parking']) <= {p.id for p in s.fleet}), None)
        if scene is None:
            continue
        samples.extend(replay_trace(scene, trace))
    print(f'DAGGER 样本 {len(samples)}（来自 {len(args.traces.read_text(encoding="utf-8").splitlines())} 条轨迹）')
    policy.train()
    for epoch in range(args.epochs):
        total = 0.
        for cand, glob, idx, node_target in samples:
            scores, value = policy(cand, glob)
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([idx]))
            if node_target is not None:
                loss = loss + 0.5 * (float(value) - float(node_target)) ** 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            total += float(loss)
        print(f'  epoch {epoch}: loss {total / max(1, len(samples)):.4f}')
    policy.eval()
    print('== 微调后 held-out 评测 ==')
    for scene in scenes.values():
        print(f'-- {scene.name} --')
        evaluate(scene, policy, list(range(100, 150)), 0.5)
    save_policy(policy, args.out)
    print(f'已保存 {args.out}')


if __name__ == '__main__':
    main()
