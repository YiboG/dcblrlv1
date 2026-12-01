"""Versioned certified branch data; collection never selects the search algorithm."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..static_branch import CANDIDATE_CONTRACT, CANDIDATE_FEATURES, GLOBAL_FEATURES, FEATURE_IDENTITY, SEARCH_CONTRACT
from ..static_contract import CONTRACT, OBJECTIVE

MANIFEST_SCHEMA = 'static-branch-training-manifest/1'
DATASET_SCHEMA = 'static-branch-dataset/1'
ALLOWED_SIZES = (2, 4, 6, 8, 10)
DATA_FILES = ('samples.json', 'probes.json', 'certificates.json', 'observations.jsonl')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def contracts():
    from .static_branch_policy import implementation_identity
    return dict(candidate_contract=CANDIDATE_CONTRACT, search_contract=SEARCH_CONTRACT, feature_identity=FEATURE_IDENTITY,
                execution_contract=CONTRACT, objective=OBJECTIVE,
                implementation_identity=implementation_identity(), collector_sha256=sha(__file__),
                candidate_dim=len(CANDIDATE_FEATURES), global_dim=len(GLOBAL_FEATURES))


def preference(outcomes, phase, initial_key=None, latency_tolerance=.05):
    """Compare equal-budget observations; unknown is never physical infeasibility."""
    if phase not in {'before', 'after'} or len(outcomes) != 2:
        raise ValueError('Preference requires two outcomes and before/after phase')
    if phase == 'after' and initial_key is None:
        raise ValueError('Optimization preferences require the initial incumbent')
    found = [item.get('first_new_certified_seconds') is not None and item.get('best_key') is not None
             and (initial_key is None or tuple(item['best_key']) < tuple(initial_key)) for item in outcomes]
    if found[0] != found[1]:
        return 0 if found[0] else 1
    if not all(found):
        return None
    a, b = outcomes
    ta, tb = a['first_new_certified_seconds'], b['first_new_certified_seconds']
    if phase == 'before' and abs(ta-tb) > latency_tolerance:
        return 0 if ta < tb else 1
    ka, kb = tuple(a['best_key']), tuple(b['best_key'])
    if ka != kb:
        return 0 if ka < kb else 1
    return (0 if ta < tb else 1) if abs(ta-tb) > latency_tolerance else None


def load_manifest(path):
    from ..layout_input import compile_layout_input
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    if manifest.get('schema') != MANIFEST_SCHEMA:
        raise ValueError('A versioned registered training manifest is required')
    cases = manifest.get('cases', [])
    ids = [case.get('id') for case in cases]
    if not cases or len(ids) != len(set(ids)) or any(not value for value in ids):
        raise ValueError('Manifest cases must have distinct identities')
    for case in cases:
        if (case.get('size') not in ALLOWED_SIZES or case.get('split') not in {'train', 'validation', 'test'}
                or not case.get('source_family') or len(case.get('source_sha256', '')) != 64):
            raise ValueError('Invalid manifest size, split, family or source identity')
        if sha(case['input']) != case['source_sha256']:
            raise ValueError('Registered input bytes changed: '+case['id'])
        if len(compile_layout_input(case['input']).fleet) != case['size']:
            raise ValueError('Registered fleet size does not match actual input: '+case['id'])
    families = {split:{c['source_family'] for c in cases if c['split'] == split}
                for split in ('train', 'validation', 'test')}
    if any(families[a] & families[b] for a,b in (('train','validation'),('train','test'),('validation','test'))):
        raise ValueError('Training/validation/test layout families overlap')
    return manifest


def registered_case(manifest_path, input_path, size):
    manifest = load_manifest(manifest_path)
    digest = sha(input_path)
    matches = [c for c in manifest['cases'] if c['source_sha256'] == digest and c['size'] == size]
    if len(matches) != 1 or matches[0]['split'] != 'train':
        raise ValueError('Collection accepts one registered training case of size 2/4/6/8/10 only')
    return matches[0]


def make_manifest(source, output):
    """Register existing pilot inputs, without collecting, solving or changing them."""
    from ..layout_input import compile_layout_input
    old = json.loads(Path(source).read_text(encoding='utf-8'))
    cases = []
    for case in old['cases']:
        scene = compile_layout_input(case['input'])
        if len(scene.fleet) != case['size'] or sha(case['input']) != case['source_sha256']:
            raise ValueError('Pilot source identity/size mismatch: '+case['id'])
        cases.append({name:case[name] for name in ('id','input','size','split','source_family','source_sha256')})
    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    write(target, dict(schema=MANIFEST_SCHEMA, cases=cases,
        source_manifest_sha256=sha(source), target_family_overlap_with_train=old.get('target_family_overlap_with_train'),
        scope='registered small-scale pilot; known deck, no blind target-layout claim'))
    load_manifest(target)
    return target


class Recorder:
    """Keep full observations on disk; diagnostic sampling cannot lose a certificate."""
    def __init__(self, out, size, phase, seconds, max_groups=1, *, case, manifest_path):
        verified = registered_case(manifest_path, case['input'], size)
        if case != verified or phase not in {'before','after','both'}:
            raise ValueError('Recorder case or phase does not match the registered contract')
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.case, self.manifest_path = verified, Path(manifest_path)
        self.phase, self.seconds, self.groups = phase, seconds, max_groups
        self.events, self.offsets = {}, {}
        self.samples, self.probes, self.executions, self.certificates = [], [], [], []
        self.observations = self.out/'observations.jsonl'
        self.observations.touch(exist_ok=False)
        self._seen_bc = set()

    def observation(self, state_id):
        if state_id not in self.offsets:
            return None
        with self.observations.open('rb') as handle:
            handle.seek(self.offsets[state_id])
            return json.loads(handle.readline())

    def decision(self, event, probe):
        if len(event['candidate_ids']) < 2:
            return
        encoded = (json.dumps(event, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
        with self.observations.open('ab') as handle:
            offset = handle.tell()
            handle.write(encoded)
        self.offsets[event['state_id']] = offset
        after = bool(event['has_incumbent'])
        if sum(bool(e['has_incumbent']) == after for e in self.events.values()) < 120:
            self.events[event['state_id']] = event
        if not self.groups or (self.phase != 'both' and after != (self.phase == 'after')):
            return
        if getattr(self, 'unfinished_only', False) and event['global_features'][1] >= 1:
            return
        if not after and event['recovered'] < 1:
            return
        indices = [event['order'][0]]
        first = event['candidates'][indices[0]]
        alternatives = [i for i in event['order'][1:] if event['candidates'][i]['kind'] != first['kind']]
        indices.append(alternatives[0] if alternatives else event['order'][1])
        results = probe(indices, self.seconds)
        if len(results) != 2:
            return
        group = dict(state_id=event['state_id'], initial_incumbent_key=event['incumbent_key'],
                     phase='after' if after else 'before', indices=indices, results=results)
        # Probe identity proofs come from the solver, never a hard-coded True flag.
        validate_probe(event, group)
        self.probes.append(group)
        self.groups -= 1
        sample = preference_sample(event, group, len(self.probes)-1)
        if sample is not None:
            self.samples.append(sample)

    def certified(self, event):
        certificate_index = len(self.certificates)
        self.certificates.append(event)
        for state, action in event['trace']:
            decision = self.observation(state)
            if decision is None:
                continue  # Single-candidate decisions have no ranking supervision.
            if action not in decision['candidate_ids']:
                raise ValueError('Certified action is missing from its decision observation')
            if (state, action) in self._seen_bc:
                continue
            self._seen_bc.add((state, action))
            self.samples.append(dict(kind='bc', rows=decision['rows'], glob=decision['global_features'],
                winner=decision['candidate_ids'].index(action), weight=.2, state_id=state,
                phase='after' if decision['has_incumbent'] else 'before', certificate_index=certificate_index,
                label='fully-certified successful trace; weak demonstration'))

    def executed(self, event):
        self.executions.append(event)

    def finished(self, event):
        if event['state_id'] in self.events:
            self.events[event['state_id']]['retention'] = event

    def save(self):
        for name, value in (('decisions', list(self.events.values())), ('samples', self.samples),
                            ('probes', self.probes), ('executions', self.executions), ('certificates', self.certificates)):
            write(self.out/(name+'.json'), value)
        write(self.out/'dataset.json', dict(schema=DATASET_SCHEMA, case=self.case,
            manifest_sha256=sha(self.manifest_path), contract=contracts(),
            files={name:sha(self.out/name) for name in DATA_FILES}))


def preference_sample(event, group, probe_index):
    validate_probe(event, group)
    winner = preference(group['results'], group['phase'], group['initial_incumbent_key'])
    if winner is None:
        return None
    return dict(kind='preference', rows=event['rows'], glob=event['global_features'],
        winner=group['indices'][winner], loser=group['indices'][1-winner], weight=1.,
        state_id=event['state_id'], phase=group['phase'], probe_index=probe_index,
        label='equal-budget certified-outcome preference; unknown remains unknown')


def validate_probe(event, group):
    results, indices = group['results'], group['indices']
    if len(results) != 2 or len(indices) != 2 or indices[0] == indices[1]:
        raise ValueError('Two distinct probe candidates are required')
    for name in ('initial_state_sha256', 'initial_cache_sha256'):
        values = [item.get(name) for item in results]
        if values[0] != values[1] or not isinstance(values[0], str) or len(values[0]) != 64:
            raise ValueError('Exact probe did not prove identical initial conditions: '+name)
    if any(item.get('initial_incumbent_key') != group['initial_incumbent_key'] for item in results):
        raise ValueError('Probe incumbent mismatch')
    budgets = [item.get('budget_seconds', 0) for item in results]
    if budgets[0] <= 0 or budgets[0] != budgets[1]:
        raise ValueError('Exact probe used unequal budgets')
    for index,item in zip(indices,results):
        if (not isinstance(index,int) or not 0 <= index < len(event['candidate_ids'])
                or item.get('candidate_id') != event['candidate_ids'][index]):
            raise ValueError('Probe result candidate does not match its decision')


def _dataset(folder, manifest_path):
    folder = Path(folder)
    manifest = load_manifest(manifest_path)
    packet = json.loads((folder/'dataset.json').read_text(encoding='utf-8'))
    if (packet.get('schema') != DATASET_SCHEMA or packet.get('contract') != contracts()
            or packet.get('manifest_sha256') != sha(manifest_path)):
        raise ValueError('Dataset contract/manifest incompatible; legacy data is not guessed or migrated')
    cases = {c['id']:c for c in manifest['cases']}
    case = packet.get('case', {})
    if case != cases.get(case.get('id')) or case.get('split') != 'train':
        raise ValueError('Dataset must belong to a registered training case')
    if set(packet.get('files', {})) != set(DATA_FILES):
        raise ValueError('Dataset files do not match the registered data envelope')
    if any(sha(folder/name) != digest for name,digest in packet['files'].items()):
        raise ValueError('Dataset evidence bytes changed')
    return folder, packet


def load_training_data(directories, manifest_path):
    """Validate every data boundary before the caller initializes any model."""
    all_samples, files = [], []
    for directory in directories:
        folder, packet = _dataset(directory, manifest_path)
        samples = json.loads((folder/'samples.json').read_text(encoding='utf-8'))
        observations = {}
        with (folder/'observations.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                event = json.loads(line)
                observations[event['state_id']] = event
        certificates = json.loads((folder/'certificates.json').read_text(encoding='utf-8'))
        probes = json.loads((folder/'probes.json').read_text(encoding='utf-8'))
        for item in samples:
            rows, glob = item.get('rows', []), item.get('glob', [])
            if (len(rows) < 2 or any(len(row) != len(CANDIDATE_FEATURES) for row in rows)
                    or len(glob) != len(GLOBAL_FEATURES)
                    or any(not math.isfinite(value) for row in rows+[glob] for value in row)
                    or type(item.get('winner')) is not int or not 0 <= item['winner'] < len(rows)
                    or item.get('phase') not in {'before','after'}
                    or not math.isfinite(item.get('weight', math.nan)) or item['weight'] <= 0):
                raise ValueError('Invalid versioned sample dimensions, values or indices')
            event = observations.get(item.get('state_id'))
            if event is None or rows != event['rows'] or glob != event['global_features']:
                raise ValueError('Sample has no matching decision-time observation')
            if item['phase'] != ('after' if event['has_incumbent'] else 'before'):
                raise ValueError('Sample phase differs from its actual decision phase')
            if item['kind'] == 'bc':
                index = item.get('certificate_index', -1)
                pair = [item['state_id'], event['candidate_ids'][item['winner']]]
                if not 0 <= index < len(certificates) or pair not in certificates[index]['trace']:
                    raise ValueError('BC sample is not on a certified trace')
            elif item['kind'] == 'preference':
                index = item.get('probe_index', -1)
                if not 0 <= index < len(probes) or preference_sample(event, probes[index], index) != item:
                    raise ValueError('Preference does not match isolated certified probe evidence')
            else:
                raise ValueError('Unknown supervision kind')
            all_samples.append(dict(item, case_id=packet['case']['id']))
        files.append(dict(path=str(folder/'dataset.json'), sha256=sha(folder/'dataset.json'), samples=len(samples)))
    if not all_samples:
        raise ValueError('No certified or preference supervision collected')
    return all_samples, files


def relabel_dataset(folder, manifest_path):
    folder, _ = _dataset(folder, manifest_path)
    samples = [s for s in json.loads((folder/'samples.json').read_text(encoding='utf-8')) if s['kind'] == 'bc']
    observations = {}
    with (folder/'observations.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            event = json.loads(line)
            observations[event['state_id']] = event
    for index, group in enumerate(json.loads((folder/'probes.json').read_text(encoding='utf-8'))):
        sample = preference_sample(observations[group['state_id']], group, index)
        if sample is not None:
            samples.append(sample)
    write(folder/'samples.json', samples)
    packet = json.loads((folder/'dataset.json').read_text(encoding='utf-8'))
    packet['files']['samples.json'] = sha(folder/'samples.json')
    write(folder/'dataset.json', packet)
    return len(samples)
