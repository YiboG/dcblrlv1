"""Named, reproducible scenario suites used by algorithm evaluations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .config import ScenarioConfig
from .ppo import EvaluationCase


@dataclass(frozen=True)
class ScaleExperimentSpec:
    """One requested deck-load experiment with exact aircraft cardinalities."""

    recovery_count: int
    initial_count: int
    launch_count: int
    final_retained_count: int

    def __post_init__(self) -> None:
        total = self.recovery_count + self.initial_count
        if min(
            self.recovery_count,
            self.initial_count,
            self.launch_count,
            self.final_retained_count,
        ) < 0:
            raise ValueError("scale experiment counts cannot be negative")
        if self.launch_count + self.final_retained_count != total:
            raise ValueError(
                "launch_count + final_retained_count must equal total aircraft"
            )

    @property
    def total_aircraft_count(self) -> int:
        return self.recovery_count + self.initial_count


DECK_SCALE_10_TO_30: tuple[ScaleExperimentSpec, ...] = (
    ScaleExperimentSpec(10, 5, 12, 3),
    ScaleExperimentSpec(15, 5, 17, 3),
    ScaleExperimentSpec(20, 5, 22, 3),
    ScaleExperimentSpec(25, 5, 27, 3),
    ScaleExperimentSpec(30, 5, 32, 3),
)


def deck_scale_evaluation_cases(
    seed_base: int,
    *,
    seed_offset: int = 0,
    repeats_per_scale: int = 1,
    split: str = "unspecified",
    scenario_family: str = "deck_scale_10_to_30",
) -> tuple[EvaluationCase, ...]:
    """Return exact load cases with deterministic replicates per scale."""

    if repeats_per_scale <= 0:
        raise ValueError("repeats_per_scale must be positive")
    return tuple(
        EvaluationCase(
            seed=int(seed_offset + seed_base + index),
            recovery_count=spec.recovery_count,
            initial_count=spec.initial_count,
            launch_count=spec.launch_count,
            split=split,
            scenario_family=scenario_family,
            replicate_index=replicate_index,
        )
        for index, (spec, replicate_index) in enumerate(
            (spec, replicate_index)
            for spec in DECK_SCALE_10_TO_30
            for replicate_index in range(repeats_per_scale)
        )
    )


def template_for_deck_scale_cases(
    template: ScenarioConfig,
    cases: Sequence[EvaluationCase] = (),
) -> ScenarioConfig:
    """Widen only a derived template so exact scale cases remain config-valid.

    The source YAML keeps its ordinary training distribution.  This derived
    template is used only by the named benchmark profile and retains all deck,
    aircraft-envelope, path-planning, resource, and support constraints.
    """

    generation = template.generation
    if generation is None or not generation.enabled:
        raise ValueError("deck scale evaluation requires enabled scenario generation")
    selected_cases = tuple(cases) or deck_scale_evaluation_cases(0)
    recovery_counts = [case.recovery_count for case in selected_cases]
    initial_counts = [case.initial_count for case in selected_cases]
    if any(value is None for value in recovery_counts + initial_counts):
        raise ValueError("deck scale cases require recovery_count and initial_count")
    return replace(
        template,
        generation=replace(
            generation,
            recovery_count_range=(min(recovery_counts), max(recovery_counts)),
            initial_deck_count_range=(min(initial_counts), max(initial_counts)),
        ),
        environment=replace(
            template.environment,
            # Scale experiments must not inherit the legacy centre-line-only
            # catalogue: every exposed movement is checked as a full aircraft
            # envelope before an algorithm can select it.
            enforce_full_aircraft_envelope=True,
        ),
    )
