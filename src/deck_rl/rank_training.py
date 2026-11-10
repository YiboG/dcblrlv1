from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .lns import ImprovementPreference
from .observation import build_observation
from .policy import MaskedPPOPolicy


@dataclass(frozen=True)
class RankTrainingStats:
    examples: int
    epochs: int
    initial_pair_accuracy: float
    final_pair_accuracy: float
    initial_mean_margin: float
    final_mean_margin: float
    mean_loss: float


class RelationRankTrainer:
    """Train the relation head on LNS-accepted action preferences.

    The learner is not asked to reproduce an entire schedule. It only learns
    that, at an audited LNS decision state, the accepted repair action should
    outrank the original rule action. Deployment safety remains the incumbent
    selector's responsibility.
    """

    def __init__(
        self,
        policy: MaskedPPOPolicy,
        *,
        learning_rate: float = 1e-4,
        margin: float = 0.5,
        preferred_bc_coef: float = 0.1,
        max_grad_norm: float = 0.5,
        seed: int = 0,
    ):
        if not policy.relation_aware:
            raise ValueError("RelationRankTrainer requires a relation-aware policy")
        if learning_rate <= 0.0 or margin < 0.0 or preferred_bc_coef < 0.0:
            raise ValueError("invalid relation-rank training hyperparameters")
        self.policy = policy
        self.margin = float(margin)
        self.preferred_bc_coef = float(preferred_bc_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    def fit(
        self,
        preferences: Sequence[ImprovementPreference],
        *,
        epochs: int = 8,
    ) -> RankTrainingStats:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        examples = tuple(preferences)
        if not examples:
            raise ValueError("at least one accepted LNS preference is required")
        initial_accuracy = self._accuracy(examples)
        initial_margin = self._mean_margin(examples)
        indices = np.arange(len(examples))
        losses: list[float] = []
        self.policy.train()
        for _ in range(epochs):
            self.rng.shuffle(indices)
            for raw_index in indices:
                example = examples[int(raw_index)]
                observation = build_observation(example.state, example.actions)
                logits, _ = self.policy(observation)
                preferred = logits[example.preferred_action_index]
                baseline = logits[example.baseline_action_index]
                pair_loss = F.softplus(self.margin - (preferred - baseline))
                bc_loss = -torch.log_softmax(logits, dim=0)[example.preferred_action_index]
                gain = example.makespan_gain_min or 0.0
                weight = 4.0 if example.rescued_failure else 1.0 + min(2.0, gain / 2.0)
                loss = weight * pair_loss + self.preferred_bc_coef * bc_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                losses.append(float(loss.detach().item()))
        self.policy.eval()
        return RankTrainingStats(
            examples=len(examples),
            epochs=epochs,
            initial_pair_accuracy=initial_accuracy,
            final_pair_accuracy=self._accuracy(examples),
            initial_mean_margin=initial_margin,
            final_mean_margin=self._mean_margin(examples),
            mean_loss=float(np.mean(losses)),
        )

    @torch.no_grad()
    def _accuracy(self, examples: Sequence[ImprovementPreference]) -> float:
        self.policy.eval()
        correct = 0
        for example in examples:
            logits, _ = self.policy(build_observation(example.state, example.actions))
            correct += bool(
                logits[example.preferred_action_index]
                > logits[example.baseline_action_index]
            )
        return correct / len(examples)

    @torch.no_grad()
    def _mean_margin(self, examples: Sequence[ImprovementPreference]) -> float:
        self.policy.eval()
        margins = []
        for example in examples:
            logits, _ = self.policy(build_observation(example.state, example.actions))
            margins.append(float(
                logits[example.preferred_action_index]
                - logits[example.baseline_action_index]
            ))
        return float(np.mean(margins))
