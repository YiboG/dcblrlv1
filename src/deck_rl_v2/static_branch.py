"""Cheap, versioned candidates shared by all optional-wing search orderings."""
from dataclasses import dataclass
import hashlib
import json
import math
import random

CANDIDATE_CONTRACT = 'static-optional-candidates/3'
KINDS = ('recover', 'fold', 'unfold', 'serve', 'transfer', 'aside', 'depart', 'wait')
CANDIDATE_FEATURES = (*KINDS, 'source_x', 'source_y', 'target_x', 'target_y',
    'delta_x', 'delta_y', 'distance', 'from_folded', 'to_folded', 'support_target',
    'recovery_target', 'launch_target', 'remaining_work', 'busy_delay', 'nearby',
    'nearest_distance', 'owner_candidates', 'duration_estimate', 'duration_verified',
    'requires_folded', 'requires_unfolded', 'resources_needed')
GLOBAL_FEATURES = ('recovered', 'served', 'unfolded', 'ready', 'after_t1', 'clock',
    'budget_remaining', 'has_incumbent', 'incumbent_cmax', 'incumbent_wings',
    'incumbent_transfers', 'current_wings', 'current_transfers', 'ground_time',
    'active_jobs', 'fleet_fraction')
FEATURE_IDENTITY = hashlib.sha256(json.dumps([CANDIDATE_CONTRACT,
    CANDIDATE_FEATURES, GLOBAL_FEATURES], separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    kind: str
    aircraft: str = ''
    target: str = ''
    to_form: str = ''
    estimated_min: float = 0.
    validation: str = 'cheap_checks_only'

    @property
    def identity(self):
        return json.dumps((self.kind,self.aircraft,self.target,self.to_form),separators=(',',':'))


def features(scene, state, candidates, incumbent, remaining, budget, entry):
    """Only decision-time information; distances and durations are estimates."""
    n = max(1,len(scene.fleet))
    xs,ys = zip(*scene.deck_polygon)
    width,height = max(xs)-min(xs),max(ys)-min(ys)
    owned = {}
    for c in candidates:
        owned[c.aircraft] = owned.get(c.aircraft,0)+1
    rows=[]
    for c in candidates:
        pose,form = state.world.get(c.aircraft,(entry,'unfolded'))
        site = scene.slot_by_id.get(c.target)
        target = site.pose if site else pose
        others=[p for aid,(p,f) in state.world.items() if aid!=c.aircraft]
        distances=[math.hypot(target.x-p.x,target.y-p.y) for p in others]
        plane=scene.aircraft_by_id.get(c.aircraft)
        work=sum(scene.task_rules.duration(j,plane) for j in plane.tasks) if plane and c.aircraft not in state.served else 0.
        roles=set(site.roles) if site else set()
        tasks=plane.tasks if plane and c.aircraft not in state.served else ()
        requirements=scene.metadata['static_task_wing_requirements']
        rows.append([float(c.kind==k) for k in KINDS]+[
            (pose.x-min(xs))/width,(pose.y-min(ys))/height,
            (target.x-min(xs))/width,(target.y-min(ys))/height,
            (target.x-pose.x)/width,(target.y-pose.y)/height,
            math.hypot(target.x-pose.x,target.y-pose.y)/width,
            float(form=='folded'),float(c.to_form=='folded'),
            float('support_slot' in roles),float('recovery_slot' in roles),float('launch_staging' in roles),
            work/600.,max(0.,state.busy.get(c.aircraft,0.)-state.clock)/600.,
            sum(d<30. for d in distances)/n,min(distances,default=width)/width,
            owned[c.aircraft]/max(1,len(candidates)),c.estimated_min/60.,0.,
            sum(requirements.get(j)=='folded' for j in tasks)/max(1,len(tasks)),
            sum(requirements.get(j)=='unfolded' for j in tasks)/max(1,len(tasks)),
            sum(len(scene.task_rules.required_resource_types.get(j,())) for j in tasks)/30.])
    unfolded=sum(form=='unfolded' for aid,(p,form) in state.world.items() if aid in state.positions)
    ready=sum(aid in state.served and form=='unfolded' and state.busy.get(aid,0.)<=state.clock
              and state.positions[aid] in scene.metadata['static_ready_slot_ids']
              for aid,(p,form) in state.world.items() if aid in state.positions)
    value=incumbent.history[-1]['metrics'] if incumbent.history else {}
    glob=[state.recovered/n,len(state.served)/n,unfolded/n,ready/n,float(state.t1 is not None),
        state.clock/600.,max(0.,remaining)/max(1e-6,budget),float(incumbent.report is not None),
        value.get('cmax_min',0.)/600.,value.get('wing_transitions',0)/n,
        value.get('total_transfers',0)/n,len(state.wings)/n,
        sum(m.kind not in {'landing','recovery','launch'} for m in state.moves.values())/n,
        sum(m.duration_min for m in state.moves.values() if m.kind not in {'landing','launch'})/600.,
        sum(t>state.clock for t in state.busy.values())/n,n/15.]
    return rows,glob


class RandomOrdering:
    static_branch_policy_schema_version=2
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
