"""Event-chain environment for the static a+b deck flow (RL prototype).

One episode = the service-chain stage of a static-deck instance: parking comes
from the deterministic greedy; every step chooses a masked composite action
('to-stand' aircraft->stand or 'aside' occupant->waiting slot) until every
aircraft has been serviced or the chain deadlocks.  Feasibility uses the L1
geometric proxy (straight / one-bend corridor check against buffered parked
outlines — conservative, no RRT); rewards use tow/aside counts and a serial
timeline proxy.  The real solver and audits remain the only executors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from shapely.geometry import LineString

from ..geometry import aircraft_polygon
from ..scenario import ScenarioV2
from ..static_deck import _departure_levels, _service_sites


@dataclass
class ChainOutcome:
    valid: bool
    serviced: int
    tows: int
    asides: int
    reward: float
    events: list = field(default_factory=list)
    reason: str = ""


class StaticChainEnv:
    """Masked sequential decision env over the a+b service chain."""

    policy_candidate_limit = 24

    def __init__(self, scene: ScenarioV2, parking: dict[str, str]):
        self.scene = scene
        self.parking = dict(parking)
        self.support_map = {plane.id: {site.id for site in _service_sites(scene, plane)}
                            for plane in scene.fleet}
        all_support = set().union(*self.support_map.values()) if self.support_map else set()
        self.waiting_slots = [s for s in scene.slots
                              if 'launch_staging' not in s.roles
                              and s.id not in all_support
                              and s.id not in scene.deck_slot_ids]
        self.stands = [s for s in scene.slots if s.id in all_support]
        self.fleet_ids = [p.id for p in sorted(scene.fleet, key=lambda x: x.recovery_order)]
        self.max_steps = 6 * len(self.fleet_ids) + 12
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.world = {aid: self.scene.slot_by_id[sid] for aid, sid in self.parking.items()}
        self.selfsup = {aid for aid, s in self.world.items() if s.id in self.support_map[aid]}
        self.pending = [a for a in self.fleet_ids if a not in self.selfsup]
        self.steps = 0
        self.tows = 0
        self.asides = 0
        self.dead = False
        self.complete_legal_action_count = 0
        self.candidate_catalog_truncated = False
        return self.observation()

    # ------------------------------------------------------- L1 proxy checks
    def _proxy_reach(self, aid, start, goal) -> bool:
        """Straight or one-bend corridor vs buffered parked outlines (no RRT)."""
        lines = [LineString([(start.x, start.y), (goal.x, goal.y)])]
        for frac in (0.25, 0.5, 0.75):
            mx = start.x + frac * (goal.x - start.x)
            my = start.y + frac * (goal.y - start.y)
            lines.append(LineString([(start.x, start.y), (mx, my), (goal.x, goal.y)]))
        for other, site in self.world.items():
            if other == aid:
                continue
            outline = aircraft_polygon(self.scene.aircraft_type(other), site.pose,
                                       form='unfolded').buffer(self.scene.clearance_m + .15)
            if any(line.intersects(outline) for line in lines):
                return False
        return True

    # ----------------------------------------------------------- action space
    def _all_actions(self):
        """Complete proxy-legal composite action catalogue."""
        taken = {s.id for s in self.world.values()} | set(self.scene.deck_slot_ids)
        acts = []
        for aid in self.pending:
            for stand in self.stands:
                if stand.id in taken or stand.id not in self.support_map[aid]:
                    continue
                if self._proxy_reach(aid, self.world[aid].pose, stand.pose):
                    acts.append(('to-stand', aid, stand.id))
        if not acts:
            occupants = [o for o in self.world if o not in self.pending
                         and self.world[o].id in self.support_map.get(o, set())]
            # Kimi 评审修正：aside 带因果前提——只有腾出的保障位能服务某架待转场机
            # （且该机代理可达该位）时，该让位动作才进入掩码。
            for owner in occupants[:6]:
                freed = self.world[owner]
                if not any(freed.id in self.support_map[a] for a in self.pending):
                    continue
                for spot in self.waiting_slots:
                    if spot.id in taken:
                        continue
                    if self._proxy_reach(owner, self.world[owner].pose, spot.pose):
                        acts.append(('aside', owner, spot.id))
        return acts

    def actions(self):
        """Policy catalogue, bounded exactly as in the imported prototype."""
        actions = self._all_actions()
        self.complete_legal_action_count = len(actions)
        self.candidate_catalog_truncated = (
            len(actions) > self.policy_candidate_limit
        )
        return actions[: self.policy_candidate_limit]

    def step(self, action):
        kind, aid, slot_id = action
        self.steps += 1
        self.world[aid] = self.scene.slot_by_id[slot_id]
        if kind == 'to-stand':
            self.pending.remove(aid)
            self.tows += 1
        else:
            self.asides += 1
        if not self.pending:
            return self._finish('ok')
        if self.steps >= self.max_steps or not self.actions():
            return self._finish('dead_end')
        return 0.0, False, {}

    def _finish(self, reason):
        serviced = len(self.fleet_ids) - len(self.pending)
        n = max(1, len(self.fleet_ids))
        # 评审修订：按机队规模归一化，避免量纲混杂淹没可行性信号
        cmax_proxy = 60. + 5.3 * (len(self.fleet_ids) + self.tows + self.asides)
        reward = ((1.0 if reason == 'ok' else -0.5)
                  - 0.02 * self.tows / n - 0.01 * self.asides / n
                  - 0.001 * cmax_proxy / 100.)
        return reward, True, ChainOutcome(reason == 'ok', serviced, self.tows, self.asides,
                                          reward, reason=reason).__dict__

    # ---------------------------------------------------- shared featurization
    def featurize(self, actions):
        """(cand_batch Tensor(C,10), glob Tensor(6)) for policy scoring."""
        import torch
        from .static_policy import candidate_features, global_features
        rows, tows, asides = [], self.tows, self.asides
        for kind, aid, slot_id in actions:
            site = self.scene.slot_by_id[slot_id]
            cur = self.world[aid].pose
            rows.append(candidate_features(kind, cur.x, cur.y, site.pose.x, site.pose.y,
                                           len(self.pending), tows, asides))
        glob = global_features(len(self.pending), len({s.id for s in self.world.values()}),
                               len(self.scene.slots), tows, asides,
                               self.steps, self.max_steps)
        return torch.tensor(rows, dtype=torch.float32), torch.tensor(glob, dtype=torch.float32)

    # ------------------------------------------------------------- observation
    def observation(self):
        taken = {s.id for s in self.world.values()}
        rows = []
        for aid in self.pending:
            pose = self.world[aid].pose
            rows.append([pose.x / 300., pose.y / 80., len(self.support_map[aid]) / 16.,
                         1.0 if self.selfsup and aid in self.selfsup else 0.0])
        return dict(pending_count=len(self.pending), fleet=len(self.fleet_ids),
                    tows=self.tows, asides=self.asides,
                    occupancy=len(taken) / max(1, len(self.scene.slots)),
                    complete_legal_action_count=self.complete_legal_action_count,
                    candidate_catalog_truncated=self.candidate_catalog_truncated)
