from __future__ import annotations

import pytest

from deck_rl import load_scenario
from deck_rl.experiment_suites import (
    DECK_SCALE_10_TO_30,
    deck_scale_evaluation_cases,
    template_for_deck_scale_cases,
)
from deck_rl.scenario_generator import _resolve_exact_launch_counts


def test_deck_scale_suite_preserves_every_requested_cardinality() -> None:
    cases = deck_scale_evaluation_cases(880000)

    assert [case.recovery_count for case in cases] == [10, 15, 20, 25, 30]
    assert [case.initial_count for case in cases] == [5] * 5
    assert [case.launch_count for case in cases] == [12, 17, 22, 27, 32]
    assert [spec.final_retained_count for spec in DECK_SCALE_10_TO_30] == [3] * 5


def test_exact_launch_control_keeps_the_three_required_retained_aircraft() -> None:
    recovered, initial = _resolve_exact_launch_counts(
        12,
        recovery_count=10,
        initial_count=5,
        initial_category_minimums={
            "launch_required": 1,
            "movable_nonlaunch": 1,
            "fixed": 1,
        },
    )

    assert (recovered, initial) == (10, 2)


def test_scale_template_is_derived_without_widening_the_training_profile() -> None:
    source = load_scenario("configs/ford_one_stop.yaml")
    expanded = template_for_deck_scale_cases(
        source,
        deck_scale_evaluation_cases(880000),
    )

    assert source.generation is not None
    assert expanded.generation is not None
    assert source.generation.recovery_count_range == (3, 5)
    assert source.generation.initial_deck_count_range == (3, 4)
    assert expanded.generation.recovery_count_range == (10, 30)
    assert expanded.generation.initial_deck_count_range == (5, 5)
    assert expanded.environment.enforce_full_aircraft_envelope is True


def test_deck_scale_suite_supports_multiple_independent_replicates() -> None:
    cases = deck_scale_evaluation_cases(
        880000,
        repeats_per_scale=2,
        split="test",
        scenario_family="deck_scale_test",
    )

    assert len(cases) == 10
    assert [case.seed for case in cases] == list(range(880000, 880010))
    assert [case.replicate_index for case in cases] == [0, 1] * 5
    assert all(case.split == "test" for case in cases)
    assert all(case.scenario_family == "deck_scale_test" for case in cases)
    assert len({case.case_uid for case in cases}) == 10

    with pytest.raises(ValueError, match="repeats_per_scale must be positive"):
        deck_scale_evaluation_cases(880000, repeats_per_scale=0)
