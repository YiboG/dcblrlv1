from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from typing import Any, Callable, Mapping, Protocol

from .interface import DeckEnvironment


SOLVER_ENTRY_POINT_GROUP = "deck_rl.solvers"
SOLVER_RESULT_CONTRACT = "deck-ops/solver-result"
SOLVER_RESULT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SolverOutcome:
    """Algorithm-neutral schedule result consumed by the CLI and visualizer."""

    schedule: Mapping[str, Any]
    algorithm: str
    label: str
    metrics: Mapping[str, Any]

    def summary(self) -> dict[str, Any]:
        payload = dict(self.schedule)
        payload["solver"] = {
            "contract": SOLVER_RESULT_CONTRACT,
            "schema_version": SOLVER_RESULT_SCHEMA_VERSION,
            "name": self.algorithm,
            "label": self.label,
            "metrics": dict(self.metrics),
        }
        return payload


class Solver(Protocol):
    """Stable extension point implemented by built-in and external algorithms."""

    def solve(self, environment: DeckEnvironment) -> SolverOutcome:
        ...


SolverFactory = Callable[[Mapping[str, Any]], Solver]


@dataclass(frozen=True)
class SolverSpec:
    name: str
    label: str
    factory: SolverFactory


class SolverRegistry:
    """Runtime registry with optional Python entry-point discovery."""

    def __init__(self) -> None:
        self._specs: dict[str, SolverSpec] = {}

    def register(
        self,
        name: str,
        factory: SolverFactory,
        *,
        label: str | None = None,
        replace: bool = False,
    ) -> None:
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("solver name cannot be empty")
        if normalized in self._specs and not replace:
            raise ValueError(f"solver already registered: {normalized}")
        self._specs[normalized] = SolverSpec(
            name=normalized,
            label=label or normalized,
            factory=factory,
        )

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def create(self, name: str, options: Mapping[str, Any] | None = None) -> Solver:
        normalized = name.strip().lower()
        if normalized not in self._specs:
            raise KeyError(
                f"unknown solver {name!r}; available: {', '.join(self.names())}"
            )
        return self._specs[normalized].factory(dict(options or {}))

    def discover(self) -> None:
        """Load third-party factories from the ``deck_rl.solvers`` group."""

        entry_points = metadata.entry_points()
        selected = (
            entry_points.select(group=SOLVER_ENTRY_POINT_GROUP)
            if hasattr(entry_points, "select")
            else entry_points.get(SOLVER_ENTRY_POINT_GROUP, ())
        )
        for entry_point in selected:
            if entry_point.name.strip().lower() in self._specs:
                continue
            factory = entry_point.load()
            self.register(entry_point.name, factory, label=entry_point.name)


_DEFAULT_REGISTRY: SolverRegistry | None = None


def get_solver_registry(*, discover_plugins: bool = True) -> SolverRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        from .solver_builtin import register_builtin_solvers

        _DEFAULT_REGISTRY = SolverRegistry()
        register_builtin_solvers(_DEFAULT_REGISTRY)
    if discover_plugins:
        _DEFAULT_REGISTRY.discover()
    return _DEFAULT_REGISTRY


def register_solver(
    name: str,
    factory: SolverFactory,
    *,
    label: str | None = None,
    replace: bool = False,
) -> None:
    """Register an in-process solver without modifying CLI or visualization code."""

    get_solver_registry(discover_plugins=False).register(
        name,
        factory,
        label=label,
        replace=replace,
    )
