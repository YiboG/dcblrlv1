from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Protocol, Sequence

from .domain import Action, AircraftState, ParkingSite, Pose, Runway, TaskState


@dataclass(frozen=True)
class AircraftView:
    """Read-only aircraft state exposed to agents and observation encoders."""

    id: str
    type_name: str
    state: AircraftState
    pose: Pose | None
    site_id: str | None
    recovery_order: int | None
    launch_required: bool
    movable: bool
    fixed: bool
    recovered_at: float | None
    launched_at: float | None
    active_tasks: tuple[str, ...]
    support_complete: bool


@dataclass(frozen=True)
class TaskView:
    """Read-only support-task state, including readiness from hard constraints."""

    aircraft_id: str
    task_type: str
    duration_min: float
    resource: str
    predecessors: tuple[str, ...]
    state: TaskState
    started_at: float | None
    finished_at: float | None
    ready: bool


@dataclass(frozen=True)
class ResourceView:
    """Capacity and current utilization of one support resource."""

    name: str
    capacity: int
    in_use: int
    pending_tasks: int


@dataclass(frozen=True)
class EnvState:
    """Immutable, policy-neutral snapshot of the deck-operation environment.

    Runtime containers owned by :class:`DeckOperationEnv` are copied into tuples
    and frozen views. Consumers can therefore encode observations or implement
    rule policies without depending on, or mutating, environment internals.
    """

    scenario_name: str
    time_min: float
    makespan_min: float | None
    max_time_min: float
    deck_nominal_dimensions_m: tuple[float, float]
    deck_bounds_m: tuple[float, float, float, float]
    aircraft_type_names: tuple[str, ...]
    aircraft: tuple[AircraftView, ...]
    tasks: tuple[TaskView, ...]
    resources: tuple[ResourceView, ...]
    sites: tuple[ParkingSite, ...]
    runways: tuple[Runway, ...]
    pending_arrivals: tuple[str, ...]
    occupied_site_ids: frozenset[str]
    reserved_site_ids: frozenset[str]
    runway_available_at: tuple[tuple[str, float], ...]
    recovery_aircraft_ids: tuple[str, ...]
    launch_aircraft_ids: tuple[str, ...]
    active_movement_count: int
    pending_event_count: int
    all_recovery_parked: bool
    launch_barrier_open: bool
    done: bool
    deadlocked: bool
    deadlock_reason: str | None

    def aircraft_by_id(self, aircraft_id: str) -> AircraftView:
        """Return an aircraft view or raise ``KeyError`` for an unknown id."""

        for item in self.aircraft:
            if item.id == aircraft_id:
                return item
        raise KeyError(aircraft_id)

    def site_by_id(self, site_id: str) -> ParkingSite:
        """Return a parking-site definition or raise ``KeyError``."""

        for item in self.sites:
            if item.id == site_id:
                return item
        raise KeyError(site_id)

    def runway_by_id(self, runway_id: str) -> Runway:
        """Return a runway definition or raise ``KeyError``."""

        for item in self.runways:
            if item.id == runway_id:
                return item
        raise KeyError(runway_id)

    def runway_available_time(self, runway_id: str) -> float:
        """Return the absolute simulation time when a runway becomes available."""

        for name, value in self.runway_available_at:
            if name == runway_id:
                return value
        raise KeyError(runway_id)


@dataclass(frozen=True)
class EnvironmentFrame:
    """State and bounded action catalog returned after environment reset."""

    state: EnvState
    candidate_actions: tuple[Action, ...]


@dataclass(frozen=True)
class StepResult:
    """Complete result of one agent-environment transition."""

    state: EnvState
    candidate_actions: tuple[Action, ...]
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]

    @property
    def done(self) -> bool:
        """Whether this transition ended or truncated the episode."""

        return self.terminated or self.truncated

    def __iter__(self):
        """Retain legacy ``reward, done, info = env.step(...)`` unpacking."""

        yield self.reward
        yield self.done
        yield self.info


class DeckEnvironment(Protocol):
    """Minimal contract consumed by agents, trainers, and visualizers."""

    def reset(self, *, seed: int | None = None) -> EnvironmentFrame:
        """Start a new episode and expose its initial interaction frame."""

        ...

    def observe(self) -> EnvState:
        """Return the immutable current state without changing the episode."""

        ...

    def fork(self) -> "DeckEnvironment":
        """Return an independent copy at the exact current decision state.

        Search algorithms use this operation to explore alternative legal
        continuations. Mutating the returned environment must never change the
        source environment.
        """

        ...

    def state_key(self) -> Hashable:
        """Return a deterministic key for search-state deduplication."""

        ...

    def legal_actions(self) -> tuple[Action, ...]:
        """Return the exhaustive hard-constraint action catalog."""

        ...

    def candidate_actions(self) -> tuple[Action, ...]:
        """Return the bounded catalog selected for agent search."""

        ...

    def step(self, action: Action) -> StepResult:
        """Apply one legal action and return the next interaction result."""

        ...

    def summary(self) -> dict[str, Any]:
        """Return the versioned schedule artifact for the current episode."""

        ...


class ActionSelector(Protocol):
    """Policy-independent action-selection contract."""

    def choose(self, state: EnvState, actions: Sequence[Action]) -> int:
        """Return the selected index in the supplied action sequence."""

        ...
