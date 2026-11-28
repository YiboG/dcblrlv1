"""Opt-in main-process evidence; never used to decide or cache search results."""
import hashlib
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path


class _SearchDiagnostics:
    def __init__(self, path, started, scene, ids, sequence, levels):
        self.path, self.started = Path(path), started
        self.scene, self.ids, self.sequence, self.levels = scene, ids, sequence, levels
        self.context = dict(session=0, slice=0, checkpoint=None, candidate=None)
        self.high_water, self.sources, self.attempts = {}, {}, {}
        self.handle = None
        self.events = self.checkpoints = self.tasks = self.requests = 0
        self.seconds = 0.

    def write(self, kind, *, context=None, **data):
        began = time.perf_counter()
        if self.handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = self.path.open('x', encoding='utf-8')
        self.events += 1
        row = dict(event=self.events, kind=kind, seconds=began-self.started,
                   **(self.context if context is None else context), **data)
        self.handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n')
        self.handle.flush()
        self.seconds += time.perf_counter()-began
        return self.events

    def activate(self, session, slice_number, previous=None):
        old = self.context
        self.context = dict(previous or {}, session=session, slice=slice_number)
        self.context.setdefault('checkpoint', None)
        self.context.setdefault('candidate', None)
        return old

    def checkpoint(self, stage, state, *, progress=None, candidate=None):
        began = time.perf_counter()
        self.checkpoints += 1
        candidate_data = (candidate if isinstance(candidate, dict) else asdict(candidate)) if candidate is not None else None
        candidate_id = (candidate['id'] if isinstance(candidate, dict) else candidate.identity) if candidate is not None else None
        self.context = dict(self.context, checkpoint=self.checkpoints, candidate=candidate_id)
        recovered = set(self.ids[:state.recovered])
        ready_sites = set(self.scene.metadata['static_ready_slot_ids'])
        inversions = set()
        for i, aid in enumerate(self.sequence):
            for other in self.sequence[i+1:]:
                left, right = state.positions.get(aid), state.positions.get(other)
                if left in self.levels and right in self.levels and self.levels[left] > self.levels[right]:
                    inversions.update((aid, other))
        layout, unready = {}, {}
        for aid in self.ids:
            reasons = []
            if aid not in state.world:
                layout[aid] = dict(status='departed' if aid in recovered else 'not_recovered')
                if aid not in recovered:
                    unready[aid] = ['not_recovered']
                continue
            pose, wings = state.world[aid]
            site = state.positions.get(aid)
            layout[aid] = dict(site=site, pose=[pose.x, pose.y, pose.heading_deg], wings=wings,
                support_scheduled=aid in state.served, busy_until=state.busy.get(aid), nLevel=self.levels.get(site))
            if aid not in state.served: reasons.append('support_not_scheduled')
            if state.busy.get(aid, 0.) > state.clock+1e-7: reasons.append('busy_at_state_clock')
            if site not in ready_sites: reasons.append('not_final_stand')
            if wings != 'unfolded': reasons.append('not_unfolded')
            if aid in inversions: reasons.append('nlevel_inversion')
            if reasons: unready[aid] = reasons
        high = self.high_water.setdefault(self.context['session'], {})
        if progress is not None:
            served, rank, ready, launched = progress
            for name, value in (('served', served), ('ready', ready), ('launched', launched), ('rank', rank)):
                if value is not None and (name not in high or
                    (value < high[name]['value'] if name == 'rank' else value > high[name]['value'])):
                    high[name] = dict(value=value, source=dict(self.context))
        self.seconds += time.perf_counter()-began
        self.write('checkpoint', phase=stage, state_clock=state.clock, recovered=state.recovered,
            served=sorted(state.served), layout=layout, unready=unready,
            readiness_scope='final-layout necessary conditions; not a path/warmup certificate',
            progress=progress, high_water=high,
            candidate_data=candidate_data)

    def query(self, key, aid, start, end, world, form, guide, forward):
        self.requests += 1
        request = dict(id=self.requests, context=dict(self.context), key=key)
        self.write('query_request', request=request['id'], aircraft=aid,
            start=[start.x,start.y,start.heading_deg], end=[end.x,end.y,end.heading_deg],
            wings=form, forward=forward, guide=[[p.x,p.y,p.heading_deg] for p in guide],
            world={a: [p.x,p.y,p.heading_deg,f] for a,(p,f) in world.items()},
            geometry_key=hashlib.sha256(pickle.dumps(key)).hexdigest())
        return request

    def task(self, key, *, identity, allowance, candidate=None):
        self.tasks += 1
        origin = dict(self.context)
        if candidate is not None: origin['candidate'] = candidate.identity
        task = dict(id=self.tasks, origin=origin, key=key)
        self.attempts[identity] = task['id']
        self.write('query_dispatch', task=task['id'], origin=task['origin'],
            geometry_key=hashlib.sha256(pickle.dumps(key)).hexdigest(),
            seed=identity[1], iterations=identity[2], configured_seconds=identity[3],
            allowance_seconds=allowance, candidate_data=asdict(candidate) if candidate is not None else None)
        return task

    def result(self, task, answer, reason, *, evidence):
        if task is None: return
        if answer is not None: self.sources[task['key']] = task['id']
        self.write('query_task_result', task=task['id'], origin=task['origin'],
            outcome='PATH_FOUND' if answer is not None else 'UNKNOWN', stop_reason=reason,
            evidence=evidence)

    def consumed(self, request, answer, source, *, task=None, reason=None):
        if request is None: return
        self.write('query_result', context=request['context'], request=request['id'],
            task=task, source=source, outcome='PATH_FOUND' if answer is not None else 'UNKNOWN', stop_reason=reason)

    def close(self):
        if self.handle is not None: self.handle.close()

    def summary(self):
        global_high = {}
        for high in self.high_water.values():
            for name, record in high.items():
                if name not in global_high or (record['value'] < global_high[name]['value'] if name == 'rank'
                                               else record['value'] > global_high[name]['value']):
                    global_high[name] = record
        return dict(path=str(self.path), events=self.events, checkpoints=self.checkpoints,
                    requests=self.requests, tasks=self.tasks, measured_seconds=self.seconds,
                    global_high_water=global_high, schema='static-search-evidence/1',
                    timing_scope='checkpoint payload plus JSONL write/flush; excludes query hashing/payload and close')
