from __future__ import annotations

from math import isfinite
from typing import Callable, Protocol, TypeVar


MAKESPAN_TOLERANCE_MIN = 1e-9


class ComparableSolution(Protocol):
    """Minimum solution surface required by the shared objective ordering."""

    @property
    def success(self) -> bool:
        ...

    @property
    def makespan_min(self) -> float | None:
        ...


SolutionT = TypeVar("SolutionT", bound=ComparableSolution)


def compare_solution_quality(
    candidate: ComparableSolution,
    incumbent: ComparableSolution,
    *,
    makespan_tolerance_min: float = MAKESPAN_TOLERANCE_MIN,
) -> int:
    """Compare business quality lexicographically.

    Returns ``-1`` when ``candidate`` is better, ``1`` when ``incumbent`` is
    better, and ``0`` when their objective quality is tied. Completion is the
    primary objective. Makespan is considered only when both solutions
    complete successfully; failed and deadlocked solutions remain tied rather
    than being ranked by an invented penalty.
    """

    if not isfinite(makespan_tolerance_min) or makespan_tolerance_min < 0.0:
        raise ValueError("makespan_tolerance_min must be finite and non-negative")

    candidate_success = bool(candidate.success)
    incumbent_success = bool(incumbent.success)
    if candidate_success != incumbent_success:
        return -1 if candidate_success else 1
    if not candidate_success:
        return 0

    candidate_makespan = _successful_makespan(candidate)
    incumbent_makespan = _successful_makespan(incumbent)
    if candidate_makespan < incumbent_makespan - makespan_tolerance_min:
        return -1
    if candidate_makespan > incumbent_makespan + makespan_tolerance_min:
        return 1
    return 0


def select_preferred_solution(
    current: SolutionT | None,
    candidate: SolutionT,
    *,
    stable_key: Callable[[SolutionT], tuple[str, ...]] | None = None,
    makespan_tolerance_min: float = MAKESPAN_TOLERANCE_MIN,
) -> SolutionT:
    """Select the better solution, using existing identifiers only for ties.

    ``stable_key`` never changes business quality. It merely makes selection
    deterministic when completion and makespan are equal; callers can use an
    existing action-label sequence without introducing a new objective.
    """

    if current is None:
        return candidate
    comparison = compare_solution_quality(
        candidate,
        current,
        makespan_tolerance_min=makespan_tolerance_min,
    )
    if comparison < 0:
        return candidate
    if comparison > 0 or stable_key is None:
        return current
    return candidate if stable_key(candidate) < stable_key(current) else current


def _successful_makespan(solution: ComparableSolution) -> float:
    value = solution.makespan_min
    if value is None or not isfinite(value):
        raise ValueError("a successful solution must have a finite makespan_min")
    return float(value)
