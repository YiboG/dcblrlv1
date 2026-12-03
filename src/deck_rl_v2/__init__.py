"""Finite-slot deck layout, keypoint routing and fixed-step simulation (V2).

The V1 package in :mod:`deck_rl` is intentionally left untouched.  V2 starts
from a new scenario contract (explicit slots, keypoints, folded aircraft
silhouettes) and reuses only the verified geometry and curve routines.
"""

from .scenario import (
    AircraftSpecV2,
    AircraftTypeV2,
    KeypointV2,
    RunwayV2,
    ScenarioV2,
    SlotRowV2,
    SlotV2,
    TaskRulesV2,
    load_scenario_v2,
)

__all__ = [
    "AircraftSpecV2",
    "AircraftTypeV2",
    "KeypointV2",
    "RunwayV2",
    "ScenarioV2",
    "SlotRowV2",
    "SlotV2",
    "TaskRulesV2",
    "load_scenario_v2",
]

from .program import DeckProgram, ProgramOptions, ProgramRequest, ProgramResult

__all__ += ["DeckProgram", "ProgramOptions", "ProgramRequest", "ProgramResult"]

from .dynamic_reschedule import DynamicRescheduleResult, solve_dynamic_reschedule

__all__ += ["DynamicRescheduleResult", "solve_dynamic_reschedule"]
