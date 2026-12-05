"""Frozen masked PPO policy of the curve-RRT reconstruction; the only torch user of that solver."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .paper_ppo_rrt import STAGES


class MaskedPPO(nn.Module):
    """A variable-length action distribution over the current legal menu."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = nn.ModuleDict({s: nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 1)) for s in STAGES})
        self.critic = nn.ModuleDict({s: nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 1)) for s in STAGES})
        self.register_buffer('prior', torch.tensor([[2., -.1, .7, 2.4, .4], [-1., -.25, .2, 0., 0.],
                                                   [-1., .1, .5, 0., 0.], [-1., 0., 0., 0., 0.]]))
        for actor in self.actor.values():
            nn.init.zeros_(actor[-1].weight)
            nn.init.zeros_(actor[-1].bias)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.002)
        self.last_menu = None
        self.bootstrap_service = False

    def logits(self, stage, matrix):
        temperature = .18 if stage == 'recovery' else .6
        return (matrix @ self.prior[STAGES.index(stage)] + self.actor[stage](matrix).squeeze(-1)) / temperature

    @torch.no_grad()
    def ranked(self, stage, features, explore):
        explore = explore and (not self.bootstrap_service or stage == 'service')
        matrix = torch.tensor(features, dtype=torch.float32)
        logits = self.logits(stage, matrix)
        ranks = np.argsort(-(logits.numpy() + (self.rng.gumbel(size=len(matrix)) if explore else 0)), kind='stable')
        # Only the first stochastic choice is on-policy. Backtracking alternatives
        # can produce a plan but do not get counted as policy samples.
        self.last_menu = (features, matrix, ranks[0], logits.log_softmax(0)[ranks[0]].item()) if explore else None
        return ranks

    @torch.no_grad()
    def gradient(self, stage, features, choice):
        last = self.last_menu
        if not last or last[0] is not features or len(features) < 2 or choice != last[2]:
            return None
        matrix = last[1]
        value = self.critic[stage](matrix.mean(0)).item()
        return stage, matrix, int(choice), last[3], value

    def update(self, samples, reward):
        if not samples:
            return 0
        stages = {stage: [s for s in samples if s[0] == stage] for stage in STAGES}
        for _ in range(3):
            losses = []
            for stage, records in stages.items():
                if not records:
                    continue
                for _, menu, action, old_log, old_value in records:
                    distribution = Categorical(logits=self.logits(stage, menu))
                    ratio = (distribution.log_prob(torch.tensor(action)) - old_log).exp()
                    advantage = reward - old_value
                    clipped = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
                    value = self.critic[stage](menu.mean(0)).squeeze()
                    losses.append(-clipped + .5*(value - reward).square() - .005*distribution.entropy())
            self.optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), .5)
            self.optimizer.step()
        return len(samples)
