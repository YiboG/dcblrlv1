"""Candidate reinforcement learning for V2 recovery-slot allocation.

The package is deliberately outside the deterministic solver core: a learned
policy proposes a recovery-slot assignment, while the existing two-phase
scheduler, path planner and audit decide whether the candidate is executable.
"""

from .env import SlotAllocationEnv
from .observation import SlotObservation, build_observation
from .policy import SlotActorCritic, load_policy

__all__ = [
    "SlotAllocationEnv",
    "SlotObservation",
    "build_observation",
    "SlotActorCritic",
    "load_policy",
]
