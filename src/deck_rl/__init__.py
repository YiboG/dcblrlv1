"""Integrated carrier-deck recovery, one-stop support, and launch prototype."""

from importlib import import_module

from .config import (
    ActionCatalogConfig,
    EnvironmentTuningConfig,
    MotionPlannerConfig,
    ScenarioConfig,
    ScenarioGenerationConfig,
    load_scenario,
)
from .contracts import (
    CONFIG_SCHEMA_VERSION,
    ENVIRONMENT_SCHEMA_VERSION,
    SCENARIO_MANIFEST_SCHEMA_VERSION,
    SCHEDULE_SCHEMA_VERSION,
    VISUALIZATION_SCHEMA_VERSION,
    payload_fingerprint,
    scenario_fingerprint,
    serialize_action,
    serialize_environment_frame,
    serialize_env_state,
    serialize_step_result,
)
from .env import DeckOperationEnv
from .interface import DeckEnvironment, EnvironmentFrame, EnvState, StepResult
from .scenario_generator import generate_scenario
from .solver import Solver, SolverOutcome, get_solver_registry, register_solver

# The learning-based solvers load PyTorch. They are imported on first use so a
# process that only replays geometry, such as a solver worker, starts without it.
_LEARNING_SOLVERS = {
    "lns": ("RLNSSearchResult", "RelationGuidedLNSSolver"),
    "rank_training": ("RankTrainingStats", "RelationRankTrainer"),
    "search": ("BaselinePreservingBeamSolver", "BeamSearchResult"),
}


def __getattr__(name):
    for module_name, names in _LEARNING_SOLVERS.items():
        if name in names or name == module_name:
            module = import_module(f".{module_name}", __name__)
            return module if name == module_name else getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LEARNING_SOLVERS) | {name for names in _LEARNING_SOLVERS.values() for name in names})


__all__ = [
    "DeckEnvironment",
    "DeckOperationEnv",
    "CONFIG_SCHEMA_VERSION",
    "ENVIRONMENT_SCHEMA_VERSION",
    "SCENARIO_MANIFEST_SCHEMA_VERSION",
    "SCHEDULE_SCHEMA_VERSION",
    "VISUALIZATION_SCHEMA_VERSION",
    "ActionCatalogConfig",
    "BaselinePreservingBeamSolver",
    "BeamSearchResult",
    "EnvironmentFrame",
    "EnvironmentTuningConfig",
    "EnvState",
    "RelationGuidedLNSSolver",
    "RelationRankTrainer",
    "RLNSSearchResult",
    "RankTrainingStats",
    "MotionPlannerConfig",
    "ScenarioConfig",
    "ScenarioGenerationConfig",
    "StepResult",
    "Solver",
    "SolverOutcome",
    "generate_scenario",
    "get_solver_registry",
    "load_scenario",
    "payload_fingerprint",
    "scenario_fingerprint",
    "serialize_action",
    "serialize_environment_frame",
    "serialize_env_state",
    "serialize_step_result",
    "register_solver",
]
