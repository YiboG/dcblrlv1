"""Layout-level repair (PARK neighbourhood) for the static-deck search.

The forward rollout fixes a recovery parking assignment.  When it fails because
a parked aircraft cannot reach any service stand, the cheapest meaningful move
is to swap that aircraft's parking slot with an aircraft that is currently
self-supporting.  This module builds and screens those swaps before spending a
full rollout on each one.

The check is deliberately a *necessary condition under full occupancy*: it does
not prove the dynamic schedule, but it removes the obvious dead layouts that
caused the 12-aircraft ``P11 @ G02`` failure.  A candidate that passes is still
sent through the complete solver and audit chain.
"""

from __future__ import annotations

from collections import Counter

from .batch_solver import _networks
from .geometry import aircraft_polygon, island_polygon
from .paper_ppo_rrt import CurveRRT
from .static_deck import _service_sites


def layout_reachability(scene, layout, *, seed: int = 7, iterations: int = 420):
    """Return per-aircraft self-support/reachable-stand status under one layout."""
    taxi, tow = _networks(scene)
    island = island_polygon(scene).buffer(scene.clearance_m + .15)
    poses = {aid: scene.slot_by_id[sid].pose for aid, sid in layout.items()
             if aid in scene.aircraft_by_id and sid in scene.slot_by_id}
    stats = Counter()
    occupied = set(layout.values())
    details = {}
    for plane in scene.fleet:
        aid = plane.id
        if aid not in poses:
            details[aid] = dict(self_support=False, reachable=[])
            continue
        sites = _service_sites(scene, plane)
        if layout[aid] in {site.id for site in sites}:
            details[aid] = dict(self_support=True, reachable=[layout[aid]])
            continue

        def obstacles_for(other_id):
            return tuple(
                [aircraft_polygon(scene.aircraft_type(other), pose, form='unfolded')
                 .buffer(scene.clearance_m + .15)
                 for other, pose in poses.items() if other != other_id] + [island])

        reached = []
        for site in sites:
            if site.id in occupied:
                continue
            network = tow[plane.type_name]
            # F layer: the path-network A* is much cheaper than a fresh RRT and
            # is already built for every declared slot/keypoint.  Fall back to the
            # sampled planner only when the graph has no route.
            route = network.plan_between(poses[aid], site.pose,
                                         obstacles=obstacles_for(aid))
            if route is None:
                rrt = CurveRRT(network, seed, stats, iterations=iterations)
                route = rrt.plan_between(poses[aid], site.pose,
                                         obstacles=obstacles_for(aid))
            if route is not None:
                reached.append(site.id)
        details[aid] = dict(self_support=False, reachable=reached)
    return details, dict(stats)


def dead_aircraft(details) -> list[str]:
    return [aid for aid, item in details.items()
            if not item.get('self_support') and not item.get('reachable')]


def _compatible(scene, aid: str, slot_id: str) -> bool:
    return any(slot.id == slot_id for slot in scene.compatible_slots(aid))


def candidate_swaps(scene, layout, details):
    """Swap each dead aircraft with a self-supporting holder, where types allow."""
    dead = dead_aircraft(details)
    holders = [aid for aid, item in details.items() if item.get('self_support')]
    candidates = []
    for victim in dead:
        victim_slot = layout.get(victim)
        for holder in holders:
            holder_slot = layout.get(holder)
            if not victim_slot or not holder_slot or victim_slot == holder_slot:
                continue
            if not _compatible(scene, victim, holder_slot):
                continue
            if not _compatible(scene, holder, victim_slot):
                continue
            new_layout = dict(layout)
            new_layout[victim], new_layout[holder] = holder_slot, victim_slot
            candidates.append(dict(victim=victim, holder=holder,
                                   victim_slot=holder_slot, holder_slot=victim_slot,
                                   layout=new_layout))
    # Deduplicate by canonical layout tuple.
    unique = {}
    for item in candidates:
        key = tuple(sorted(item['layout'].items()))
        unique.setdefault(key, item)
    return list(unique.values())
