"""Policy-value network for the a+b chain (v2 design, review-revised).

Permutation-invariant candidate scoring: each masked candidate action is
scored jointly with a global state context; a value head estimates the
probability of completing the chain from the current state.  The same
feature builder serves training and the solver's branch ordering hook.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

CAND_DIM = 10
GLOBAL_DIM = 6
MAX_N = 15.


def global_features(pending_count: int, occupied: int, total_slots: int,
                    tows: int, asides: int, steps: int, max_steps: int) -> list[float]:
    return [min(1., pending_count / MAX_N), min(1., occupied / max(1, total_slots)),
            min(1., tows / MAX_N), min(1., asides / MAX_N),
            min(1., steps / max(1, max_steps)), occupied / 30.]


def candidate_features(kind: str, cur_x: float, cur_y: float, tgt_x: float, tgt_y: float,
                       pending_count: int, tows: int, asides: int) -> list[float]:
    return [1. if kind == 'to-stand' else 0., 0. if kind == 'to-stand' else 1.,
            cur_x / 300., cur_y / 80., tgt_x / 300., tgt_y / 80.,
            min(1., math.hypot(tgt_x - cur_x, tgt_y - cur_y) / 300.),
            min(1., pending_count / MAX_N), min(1., tows / MAX_N), min(1., asides / MAX_N)]


class ChainPolicyValue(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.cand = nn.Sequential(nn.Linear(CAND_DIM + GLOBAL_DIM, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.score = nn.Linear(hidden, 1)
        self.global_enc = nn.Sequential(nn.Linear(GLOBAL_DIM, hidden), nn.Tanh())
        self.value = nn.Sequential(nn.Linear(hidden + hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, cand_batch: torch.Tensor, glob: torch.Tensor):
        """cand_batch (B,C), glob (G,) -> scores (B,), value scalar."""
        g = glob.unsqueeze(0).expand(cand_batch.shape[0], -1)
        emb = self.cand(torch.cat([cand_batch, g], dim=-1))
        scores = self.score(emb).squeeze(-1)
        pooled = emb.mean(dim=0)
        value = self.value(torch.cat([pooled, self.global_enc(glob)]))
        return scores, value.squeeze()


def save_policy(model: ChainPolicyValue, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state': model.state_dict()}, path)


def load_policy(path: str | Path) -> ChainPolicyValue:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model = ChainPolicyValue()
    model.load_state_dict(payload['state'])
    model.eval()
    return model
