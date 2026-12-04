"""Strict optional-wing candidate scorer; old static-chain weights are rejected."""
from pathlib import Path
import hashlib
import json
import torch
from torch import nn
from ..static_branch import (CANDIDATE_CONTRACT, SEARCH_CONTRACT, CANDIDATE_FEATURES, GLOBAL_FEATURES,
                             CHECKPOINT_VERSION, FEATURE_IDENTITY)
from ..static_contract import CONTRACT, OBJECTIVE

ARCHITECTURE = 'shared-candidate-mean-nonlinear/1'


def implementation_identity():
    root=Path(__file__).resolve().parents[1]
    files=('static_optional.py','static_branch.py','static_contract.py','basedata_audit.py','batch_audit.py',
           'paper_ppo_rrt.py','static_deck.py','batch_solver.py','path_network.py',
           'forward_reachability.py','static_layout.py','rl/static_branch_policy.py',
           'static_search.py','simulator.py','pipeline.py','ground_actions.py',
           'clearance.py','geometry.py')
    hashes={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


class BranchScorer(nn.Module):
    static_branch_policy_schema_version=CHECKPOINT_VERSION

    def __init__(self, hidden=48):
        super().__init__()
        self.hidden=hidden
        self.encoder=nn.Sequential(nn.Linear(len(CANDIDATE_FEATURES)+len(GLOBAL_FEATURES),hidden),
            nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        self.score=nn.Sequential(nn.Linear(hidden*2,hidden), nn.Tanh(), nn.Linear(hidden,1))
        self.checkpoint_metadata={}

    def forward(self, rows, glob):
        encoded=self.encoder(torch.cat((rows,glob.expand(rows.shape[0],-1)),dim=-1))
        return self.score(torch.cat((encoded,encoded.mean(dim=0).expand_as(encoded)),dim=-1)).squeeze(-1)

    def order(self, rows, glob, state_identity):
        with torch.inference_mode():
            scores=self(torch.tensor(rows,dtype=torch.float32),torch.tensor(glob,dtype=torch.float32))
        if scores.shape!=(len(rows),) or not torch.isfinite(scores).all():
            raise ValueError('Static branch scorer returned invalid scores')
        return sorted(range(len(rows)),key=lambda i:(-float(scores[i]),i))


def save_policy(policy, path, *, dataset_identity, training_config):
    meta=dict(version=CHECKPOINT_VERSION,architecture=ARCHITECTURE,
        candidate_contract=CANDIDATE_CONTRACT,search_contract=SEARCH_CONTRACT,execution_contract=CONTRACT,
        objective=OBJECTIVE,feature_identity=FEATURE_IDENTITY,implementation_identity=implementation_identity(),
        candidate_dim=len(CANDIDATE_FEATURES),global_dim=len(GLOBAL_FEATURES),hidden=policy.hidden,
        dataset_identity=dataset_identity,training_config=training_config)
    torch.save(dict(metadata=meta,state_dict=policy.state_dict()),path)
    policy.checkpoint_metadata=meta


def load_policy(path):
    packet=torch.load(path,map_location='cpu',weights_only=True)
    meta=packet.get('metadata',{})
    expected=dict(version=CHECKPOINT_VERSION,architecture=ARCHITECTURE,
        candidate_contract=CANDIDATE_CONTRACT,search_contract=SEARCH_CONTRACT,execution_contract=CONTRACT,
        objective=OBJECTIVE,feature_identity=FEATURE_IDENTITY,implementation_identity=implementation_identity(),
        candidate_dim=len(CANDIDATE_FEATURES),global_dim=len(GLOBAL_FEATURES))
    if any(meta.get(k)!=v for k,v in expected.items()) or not meta.get('dataset_identity'):
        raise ValueError('Checkpoint incompatible with current optional-wing candidate/feature/execution/code contract')
    policy=BranchScorer(meta['hidden'])
    policy.load_state_dict(packet['state_dict'],strict=True)
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError('Non-finite static branch checkpoint parameters')
    policy.checkpoint_metadata={**meta, 'checkpoint_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                'checkpoint_path':str(Path(path).resolve())}
    return policy.eval()
