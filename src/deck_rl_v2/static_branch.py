"""Cheap, versioned candidates shared by all optional-wing search orderings."""
from dataclasses import dataclass
from itertools import zip_longest
import hashlib
import json
import math
import random
import weakref

from .recovery_parking import is_free_recovery_site
from .ground_actions import declared_warm_sites

CANDIDATE_CONTRACT = 'static-optional-candidates/8'
SEARCH_CONTRACT = 'static-construction-search/13'
CHECKPOINT_VERSION = 5
KINDS = ('recover', 'fold', 'unfold', 'serve', 'transfer', 'aside', 'depart', 'wait')
PHASES = ('event', 'construct_recover', 'construct_claim', 'construct_yield', 'construct_depart')
CANDIDATE_FEATURES = (*KINDS, 'source_x', 'source_y', 'target_x', 'target_y',
    'delta_x', 'delta_y', 'distance', 'from_folded', 'to_folded', 'support_target',
    'recovery_target', 'launch_target', 'remaining_work', 'busy_delay', 'nearby',
    'nearest_distance', 'owner_candidates', 'duration_estimate', 'duration_verified',
    'requires_folded', 'requires_unfolded', 'resources_needed',
    'claim_followup_serve', 'owner_pending', 'ready_target',
    'launch_required', 'launch_rank', 'source_nlevel_known', 'source_nlevel', 'target_nlevel_known',
    'target_nlevel', 'target_level_inversions', 'warmup_target', 'warmup_to_runway_distance_estimate',
    'target_level_capacity_deviation', 'final_placement_progress', 'final_unfold_ready',
    'source_heading_sin', 'source_heading_cos', 'target_heading_sin', 'target_heading_cos',
    'heading_change_sin', 'heading_change_cos', 'runway_idle', 'runway_departing_occupied',
    'runway_retained_occupied', 'same_site_departure_eligible')
GLOBAL_FEATURES = ('recovered', 'served', 'unfolded', 'ready', 'after_t1', 'clock',
    'budget_remaining', 'has_incumbent', 'incumbent_cmax', 'incumbent_wings',
    'incumbent_transfers', 'current_wings', 'current_transfers', 'ground_time',
    'active_jobs', 'fleet_fraction', *(f'phase_{phase}' for phase in PHASES), 'pending_fraction',
    'ranked_position_fraction', 'level_inversions', 'retained_warm_stands')
FEATURE_IDENTITY = hashlib.sha256(json.dumps([CANDIDATE_CONTRACT, SEARCH_CONTRACT,
    CANDIDATE_FEATURES, GLOBAL_FEATURES], separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    kind: str
    aircraft: str = ''
    target: str = ''
    to_form: str = ''
    estimated_min: float = 0.
    validation: str = 'cheap_checks_only'
    heading_deg: float | None = None

    @property
    def identity(self):
        return json.dumps((self.kind,self.aircraft,self.target,self.to_form,self.heading_deg),separators=(',',':'))


def heading_coverage_order(ordered):
    """Cover ranked owners and stands before their next heading layer."""
    owners = {}
    for candidate in ordered:
        owner = ('aircraft', candidate.aircraft) if candidate.aircraft else ('action', candidate.identity)
        key = (candidate.kind, candidate.target, candidate.to_form)
        owners.setdefault(owner, {}).setdefault(key, []).append(candidate)
    layers = max((len(group) for groups in owners.values() for group in groups.values()), default=0)
    result = []
    for layer in range(layers):
        ranked_sites = ([group[layer] for group in groups.values() if layer < len(group)]
                        for groups in owners.values())
        for row in zip_longest(*ranked_sites):
            result.extend(candidate for candidate in row if candidate is not None)
    return result


_LEVEL_INPUTS = {}


def _ready_levels(scene):
    """``(ready, values)``: ready stand ids of one scene and their sorted launch levels.

    They depend only on scene data fixed before the search; one scene object
    builds them once.
    """
    meta = scene.metadata
    key = (id(meta), id(scene.slots), id(scene.deck_aircraft), id(meta.get('layout_input')),
           id(meta['static_nlevels']), id(meta['static_ready_slot_ids']))
    entry = _LEVEL_INPUTS.get(id(scene))
    if entry is not None and entry[0]() is scene and entry[1] == key:
        return entry[2]
    from .static_deck import _unavailable_site_ids
    levels = meta['static_nlevels']
    blocked = _unavailable_site_ids(scene) | {a.slot_id for a in scene.deck_aircraft}
    ready = {sid for sid in meta['static_ready_slot_ids']
             if sid in levels and sid in scene.slot_by_id and sid not in blocked}
    value = ready, sorted(levels[sid] for sid in ready)
    if len(_LEVEL_INPUTS) >= 32:
        _LEVEL_INPUTS.clear()
    _LEVEL_INPUTS[id(scene)] = (weakref.ref(scene), key, value)
    return value


def level_capacity_penalty(scene, aid, target):
    """Rank a relaxed final stand assignment; never certify or prune a path."""
    order = scene.metadata['static_launch_order']
    levels = scene.metadata['static_nlevels']
    ready, values = _ready_levels(scene)
    if aid not in order or target not in ready or len(ready) < len(order):
        return 0
    r = order.index(aid)
    return max(values[r]-levels[target], 0, levels[target]-values[len(ready)-len(order)+r])


def final_stand_key(scene, positions, aid, target):
    """Cheap final-layout progress only; route and transition checks remain separate."""
    order = {other:i for i,other in enumerate(scene.metadata['static_launch_order'])}
    levels = scene.metadata['static_nlevels']
    if aid not in order or target not in scene.metadata['static_ready_slot_ids'] or target not in levels:
        return 1,len(order),len(order)
    inversions = sum((order[aid]-order[other])*(levels[target]-levels[sid])<0
                     for other,sid in positions.items() if other!=aid and other in order and sid in levels)
    return 0,inversions,level_capacity_penalty(scene,aid,target)


def final_action_priority(scene, state, candidate):
    if len(state.served) != len(scene.fleet):
        return None
    source = final_stand_key(scene,state.positions,candidate.aircraft,state.positions.get(candidate.aircraft))
    if candidate.kind == 'aside' and final_stand_key(scene,state.positions,candidate.aircraft,candidate.target) < source:
        return 2
    if candidate.kind == 'unfold' and source == (0,0,0):
        return 0
    return None


def features(scene, state, candidates, incumbent, remaining, budget, entry, *, phase='event', pending=()):
    """Only decision-time information; distances and durations are estimates."""
    from .batch_audit import _same_pose
    from .path_network import _same_pose as connector_pose_matches

    if phase not in PHASES:
        raise ValueError('Unknown static decision phase: '+str(phase))
    pending = frozenset(pending)
    n = max(1,len(scene.fleet))
    xs,ys = zip(*scene.deck_polygon)
    width,height = max(xs)-min(xs),max(ys)-min(ys)
    levels = scene.metadata['static_nlevels']
    order = {aid:i for i,aid in enumerate(scene.metadata['static_launch_order'])}
    level_scale = max(1, max(levels.values(), default=0))
    ranked = {aid:levels[sid] for aid,sid in state.positions.items() if aid in order and sid in levels}
    warm_ids = declared_warm_sites(scene) & scene.slot_by_id.keys()
    warm_sites = [scene.slot_by_id[sid] for sid in warm_ids]
    parked = {aircraft.id: aircraft.slot_id for aircraft in scene.deck_aircraft}
    parked.update((aid, sid) for aid, sid in state.positions.items() if aid in state.world)
    retained_warm_stands = len({sid for aid, sid in parked.items() if aid not in order and sid in warm_ids})
    allow_same_site = scene.metadata.get('static_schedule_v1', {}).get('allow_same_site_departure', False)
    runways = {runway.id:runway for runway in scene.runways}
    def inversions(aid, level):
        return sum((order[aid]-order[other])*(level-other_level)<0
                   for other,other_level in ranked.items() if other!=aid) if aid in order and level is not None else 0
    owned = {}
    for c in candidates:
        owned[c.aircraft] = owned.get(c.aircraft,0)+1
    rows=[]
    for c in candidates:
        pose,form = state.world.get(c.aircraft,(entry,'unfolded'))
        site = scene.slot_by_id.get(c.target)
        target = site.pose if site else pose
        target_heading = c.heading_deg if c.heading_deg is not None else (
            target.heading_deg if c.kind in {'recover', 'transfer', 'aside', 'depart'} else pose.heading_deg)
        source_angle = math.radians(pose.heading_deg)
        target_angle = math.radians(target_heading)
        heading_change = target_angle-source_angle
        others=[p for aid,(p,f) in state.world.items() if aid!=c.aircraft]
        distances=[math.hypot(target.x-p.x,target.y-p.y) for p in others]
        plane=scene.aircraft_by_id.get(c.aircraft)
        work=sum(scene.task_rules.duration(j,plane) for j in plane.tasks) if plane and c.aircraft not in state.served else 0.
        roles=set(site.roles) if site else set()
        tasks=plane.tasks if plane and c.aircraft not in state.served else ()
        requirements=scene.metadata['static_task_wing_requirements']
        source_level = levels.get(state.positions.get(c.aircraft))
        target_level = levels.get(c.target)
        runway = runways.get(c.target)
        # Geometry is only an estimate; the execution layer certifies tow and forward taxi separately.
        warm_distance = min((math.hypot(s.pose.x-runway.entry_pose.x,s.pose.y-runway.entry_pose.y)
                             for s in warm_sites), default=0.)/width if runway else 0.
        runway_features = [0.] * 4
        if c.kind == 'depart' and runway is not None:
            entry_pose = runway.entry_pose
            occupants = {aid for aid, sid in parked.items() if sid == runway.id}
            occupants.update(aid for aid, (p, _) in state.world.items()
                             if math.hypot(p.x - entry_pose.x, p.y - entry_pose.y) <= 1e-5)
            departing = occupants.intersection(order)
            same_site = (allow_same_site and site is not None and site.id in warm_ids
                         and connector_pose_matches(site.pose, entry_pose)
                         and any(parked.get(aid) == site.id and aid in state.world
                                 and _same_pose(state.world[aid][0], entry_pose) for aid in departing))
            runway_features = [float(not occupants), float(bool(departing)),
                               float(bool(occupants - departing)), float(same_site)]
        final_priority = final_action_priority(scene,state,c)
        launch_required = c.aircraft in order
        launch_rank = order[c.aircraft] / max(1, len(order) - 1) if launch_required else -1.
        rows.append([float(c.kind==k) for k in KINDS]+[
            (pose.x-min(xs))/width,(pose.y-min(ys))/height,
            (target.x-min(xs))/width,(target.y-min(ys))/height,
            (target.x-pose.x)/width,(target.y-pose.y)/height,
            math.hypot(target.x-pose.x,target.y-pose.y)/width,
            float(form=='folded'),float(c.to_form=='folded'),
            float('support_slot' in roles),
            float('recovery_slot' in roles or (site is not None and is_free_recovery_site(site))),
            float('launch_staging' in roles),
            work/600.,max(0.,state.busy.get(c.aircraft,0.)-state.clock)/600.,
            sum(d<30. for d in distances)/n,min(distances,default=width)/width,
            owned[c.aircraft]/max(1,len(candidates)),c.estimated_min/60.,
            float(c.validation=='necessary_path_checks_passed'),
            sum(requirements.get(j)=='folded' for j in tasks)/max(1,len(tasks)),
            sum(requirements.get(j)=='unfolded' for j in tasks)/max(1,len(tasks)),
            sum(len(scene.task_rules.required_resource_types.get(j,())) for j in tasks)/30.,
            float(phase=='construct_claim' and c.kind=='transfer'),
            float(c.aircraft in pending),float(c.target in scene.metadata['static_ready_slot_ids']),
            float(launch_required),launch_rank,float(source_level is not None),
            (source_level or 0)/level_scale,float(target_level is not None),(target_level or 0)/level_scale,
            inversions(c.aircraft,target_level)/max(1,len(order)-1),
            float(c.target in warm_ids),warm_distance,
            level_capacity_penalty(scene,c.aircraft,c.target)/level_scale,
            float(final_priority==2),float(final_priority==0),
            math.sin(source_angle),math.cos(source_angle),math.sin(target_angle),math.cos(target_angle),
            math.sin(heading_change),math.cos(heading_change),*runway_features])
    unfolded=sum(form=='unfolded' for aid,(p,form) in state.world.items() if aid in state.positions)
    def ready_aircraft(aid, form):
        if (aid not in state.served or form != 'unfolded'
                or state.busy.get(aid, 0.) > state.clock + 1e-7
                or state.positions[aid] not in scene.metadata['static_ready_slot_ids']):
            return False
        for movement in state.moves.values():
            if movement.aircraft_id != aid or movement.start_min > state.clock + 1e-7:
                continue
            if movement.end_min > state.clock + 1e-7:
                return False
            if movement.kind in {'recovery', 'relocate', 'relocate_step'} and movement.end_min + 1. > state.clock + 1e-7:
                return False
        return not any(wing.aircraft_id == aid and wing.end_min > state.clock + 1e-7
                       for wing in state.wings)
    ready=sum(ready_aircraft(aid, form) for aid,(p,form) in state.world.items()
              if aid in order and aid in state.positions)
    value=incumbent.history[-1]['metrics'] if incumbent.history else {}
    glob=[state.recovered/n,len(state.served)/n,unfolded/n,ready/max(1,len(order)),float(state.t1 is not None),
        state.clock/600.,max(0.,remaining)/max(1e-6,budget),float(incumbent.report is not None),
        value.get('cmax_min',0.)/600.,value.get('wing_transitions',0)/n,
        value.get('total_transfers',0)/n,len(state.wings)/n,
        sum(m.kind not in {'landing','recovery','launch'} for m in state.moves.values())/n,
        sum(m.duration_min for m in state.moves.values() if m.kind not in {'landing','launch'})/600.,
        sum(t>state.clock for t in state.busy.values())/n,n/15.,
        *[float(phase==item) for item in PHASES],len(pending)/n,len(ranked)/n,
        sum(inversions(aid,level) for aid,level in ranked.items())/max(1,len(order)*(len(order)-1)),
        retained_warm_stands]
    return rows,glob


class RandomOrdering:
    static_branch_policy_schema_version=CHECKPOINT_VERSION
    checkpoint_metadata={'ordering':'random','schema':CANDIDATE_CONTRACT}

    def __init__(self, seed):
        self.seed=seed

    def order(self, rows, glob, state_identity):
        indices=list(range(len(rows)))
        random.Random(f'{self.seed}:{state_identity}').shuffle(indices)
        return indices


def validate_order(indices, count):
    if len(indices)!=count or set(indices)!=set(range(count)):
        raise ValueError('Static branch ordering must be a complete candidate permutation')
    return indices
