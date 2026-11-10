from __future__ import annotations

from dataclasses import dataclass

import pytest

from deck_rl.lns import RelationGuidedLNSSolver
from deck_rl.search import BaselinePreservingBeamSolver
from deck_rl.solution_order import compare_solution_quality, select_preferred_solution


@dataclass(frozen=True)
class StubSolution:
    success: bool
    makespan_min: float | None
    action_labels: tuple[str, ...]


def test_completion_precedes_makespan_and_failures_remain_tied() -> None:
    successful = StubSolution(True, 120.0, ("success",))
    failed = StubSolution(False, None, ("failed",))
    another_failure = StubSolution(False, None, ("deadlocked",))

    assert compare_solution_quality(successful, failed) < 0
    assert compare_solution_quality(failed, successful) > 0
    assert compare_solution_quality(failed, another_failure) == 0


def test_successful_solutions_use_makespan_with_tolerance() -> None:
    faster = StubSolution(True, 99.0, ("faster",))
    slower = StubSolution(True, 100.0, ("slower",))
    within_tolerance = StubSolution(True, 100.0 + 5e-10, ("near",))

    assert compare_solution_quality(faster, slower) < 0
    assert compare_solution_quality(slower, faster) > 0
    assert compare_solution_quality(within_tolerance, slower) == 0


def test_action_labels_only_make_equal_quality_selection_stable() -> None:
    lexical_first = StubSolution(True, 100.0, ("a",))
    lexical_second = StubSolution(True, 100.0, ("b",))
    faster_but_lexical_second = StubSolution(True, 99.0, ("b",))

    assert (
        select_preferred_solution(
            lexical_second,
            lexical_first,
            stable_key=lambda solution: solution.action_labels,
        )
        is lexical_first
    )
    assert compare_solution_quality(lexical_first, lexical_second) == 0
    assert (
        select_preferred_solution(
            lexical_first,
            faster_but_lexical_second,
            stable_key=lambda solution: solution.action_labels,
        )
        is faster_but_lexical_second
    )


def test_beam_and_lns_use_shared_order_with_distinct_tie_semantics() -> None:
    lexical_first = StubSolution(True, 100.0, ("a",))
    lexical_second = StubSolution(True, 100.0, ("b",))
    rescued = StubSolution(True, 130.0, ("rescued",))
    failed = StubSolution(False, None, ("failed",))

    assert (
        BaselinePreservingBeamSolver._better_trajectory(lexical_second, lexical_first)
        is lexical_first
    )
    assert not RelationGuidedLNSSolver._strictly_better(lexical_first, lexical_second)
    assert RelationGuidedLNSSolver._strictly_better(rescued, failed)


@pytest.mark.parametrize("makespan", [None, float("inf"), float("nan")])
def test_successful_solution_requires_finite_makespan(makespan: float | None) -> None:
    invalid = StubSolution(True, makespan, ("invalid",))
    valid = StubSolution(True, 100.0, ("valid",))

    with pytest.raises(ValueError, match="finite makespan_min"):
        compare_solution_quality(invalid, valid)
