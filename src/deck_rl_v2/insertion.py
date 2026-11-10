"""Minimal-disruption insertion of an urgent task into an in-progress plan.

A contingency ("a new task appeared, finish it before its deadline") is not a
fresh solve: the movements already under way cannot be rewound, and the cost of
an insertion is measured by how much of the existing plan has to move.  This
module answers that question deterministically:

1. the reference plan is the one without the new task;
2. every reachable recovery slot for the new aircraft is tried, swapping with
   whichever aircraft currently holds that slot;
3. each candidate runs the full replay, frame audit and clearance report;
4. candidates that move a movement already started before ``freeze_min`` are
   rejected outright, and the rest are ranked lexicographically by
   priority-weighted deadline attainment, then disruption, then makespan.

The result always includes the no-insertion reference, so the caller can see
what the insertion costs.  Nothing here relaxes the 1 m clearance or the
movement cap; a candidate that fails the audit is simply not eligible.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .allocator import AircraftSchedule
from .deadlines import DeadlineReport, assess_deadlines
from .scenario import ScenarioV2, apply_mission_input


#: Times closer than this are treated as unchanged when counting disruption.
CHANGE_TOLERANCE_MIN = 0.01

_TIMING_FIELDS = (
    "recovery_start_min",
    "relocation_start_min",
    "launch_move_start_min",
    "launch_start_min",
)


@dataclass(frozen=True)
class Disruption:
    frozen_violations: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    moved_min: float = 0.0
    max_shift_min: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.frozen_violations

    def as_dict(self) -> dict:
        return {
            "changed_aircraft": list(self.changed),
            "changed_count": len(self.changed),
            "moved_min": round(self.moved_min, 4),
            "max_shift_min": round(self.max_shift_min, 4),
            "frozen_violations": list(self.frozen_violations),
        }


@dataclass
class InsertionCandidate:
    slot_id: str
    feasible: bool
    makespan_min: float | None
    deadlines: DeadlineReport | None
    disruption: Disruption
    reason: str = ""
    plan: Any = None
    report: Any = None
    audit: Any = None
    clearance: Any = None


@dataclass
class InsertionResult:
    scenario: ScenarioV2
    reference: Any
    best: InsertionCandidate | None
    candidates: tuple[InsertionCandidate, ...]
    tried: int
    wall_seconds: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def deadline_met(self) -> bool:
        if self.best is None or self.best.deadlines is None:
            return False
        return self.best.deadlines.total > 0 and self.best.deadlines.met == self.best.deadlines.total

    @property
    def feasible(self) -> bool:
        return self.best is not None and self.best.feasible

    def as_dict(self) -> dict:
        best = self.best
        return {
            "feasible": self.feasible,
            "deadline_met": self.deadline_met,
            "tried": self.tried,
            "wall_seconds": round(self.wall_seconds, 3),
            "selected": (
                None
                if best is None
                else {
                    "slot_id": best.slot_id,
                    "makespan_min": (
                        None
                        if best.makespan_min is None
                        else round(best.makespan_min, 4)
                    ),
                    "deadlines": (
                        None if best.deadlines is None else best.deadlines.as_dict()
                    ),
                    "disruption": best.disruption.as_dict(),
                    "reason": best.reason,
                }
            ),
            "reference": _reference_summary(self.reference),
            "candidates": [
                {
                    "slot_id": item.slot_id,
                    "feasible": item.feasible,
                    "makespan_min": (
                        None
                        if item.makespan_min is None
                        else round(item.makespan_min, 4)
                    ),
                    "met": None if item.deadlines is None else item.deadlines.met,
                    "tardiness_min": (
                        None
                        if item.deadlines is None
                        else round(item.deadlines.tardiness_min, 4)
                    ),
                    "disruption": item.disruption.as_dict(),
                    "reason": item.reason,
                }
                for item in self.candidates
            ],
            "notes": list(self.notes),
        }


def _reference_summary(reference: Any) -> dict | None:
    if reference is None:
        return None
    plan = getattr(reference, "plan", reference)
    if plan is None:
        return None
    deadlines = getattr(plan, "deadlines", None)
    return {
        "makespan_min": round(plan.makespan_min, 4),
        "deadlines": None if deadlines is None else deadlines.as_dict(),
    }


def _schedule_rows(report: Any) -> dict[str, AircraftSchedule]:
    plan = getattr(report, "plan", report)
    schedule = getattr(plan, "schedule", None)
    if schedule is None:
        return {}
    return getattr(schedule, "schedules", {}) or {}


def measure_disruption(
    reference: dict[str, AircraftSchedule],
    candidate: dict[str, AircraftSchedule],
    *,
    freeze_min: float,
    tolerance_min: float = CHANGE_TOLERANCE_MIN,
) -> Disruption:
    """How far the existing plan had to move to accept the new task."""

    violations: list[str] = []
    changed: set[str] = set()
    moved = 0.0
    max_shift = 0.0
    for aircraft_id, before in reference.items():
        after = candidate.get(aircraft_id)
        if after is None:
            violations.append(f"{aircraft_id}: missing from the new plan")
            continue
        for field_name in _TIMING_FIELDS:
            old_value = getattr(before, field_name, None)
            new_value = getattr(after, field_name, None)
            if old_value is None or new_value is None:
                continue
            delta = abs(new_value - old_value)
            moved += delta
            max_shift = max(max_shift, delta)
            if old_value < freeze_min - 1e-9 and delta > 1e-6:
                violations.append(
                    f"{aircraft_id}.{field_name} moved {delta:.3f} min although "
                    f"it started at {old_value:.3f} min, before the freeze "
                    f"boundary {freeze_min:.3f}"
                )
            elif delta > tolerance_min:
                changed.add(aircraft_id)
    return Disruption(
        frozen_violations=tuple(violations),
        changed=tuple(sorted(changed)),
        moved_min=moved,
        max_shift_min=max_shift,
    )


def _deadline_rank(report: DeadlineReport | None) -> tuple:
    """Lexicographic deadline key: high priority classes first."""

    if report is None or report.total == 0:
        return (1,)
    classes = sorted((report.priority_met or {}), reverse=True)
    rank: list[float] = [0]
    for priority in classes:
        met = (report.priority_met or {}).get(priority, 0)
        rank.append(-met)
    rank.append(-report.met)
    rank.append(report.weighted_tardiness_min)
    return tuple(rank)


def _score(candidate: InsertionCandidate) -> tuple:
    return (
        0 if candidate.feasible else 1,
        *_deadline_rank(candidate.deadlines),
        len(candidate.disruption.changed),
        candidate.disruption.moved_min,
        candidate.makespan_min if candidate.makespan_min is not None else math.inf,
        candidate.slot_id,
    )


def _slot_choices(
    scenario: ScenarioV2, aircraft_id: str, limit: int
) -> list[str]:
    from .two_phase import recovery_slot_ids

    aircraft = scenario.aircraft_by_id[aircraft_id]
    choices = [
        slot_id
        for slot_id in recovery_slot_ids(scenario)
        if slot_id in scenario.slot_by_id
        and aircraft.type_name in scenario.slot_by_id[slot_id].supported_types
        and slot_id not in scenario.deck_slot_ids
    ]
    return choices[:limit] if limit > 0 else choices


def _swap_assignment(
    assignment: dict[str, str],
    new_id: str,
    target_slot: str,
) -> dict[str, str]:
    swapped = dict(assignment)
    original = swapped.get(new_id)
    if original is None:
        swapped[new_id] = target_slot
        return swapped
    if original == target_slot:
        return swapped
    holder = next(
        (
            aircraft_id
            for aircraft_id, slot_id in swapped.items()
            if slot_id == target_slot and aircraft_id != new_id
        ),
        None,
    )
    swapped[new_id] = target_slot
    if holder is not None:
        swapped[holder] = original
    return swapped


def plan_insertion(
    scenario: ScenarioV2,
    *,
    flights: Iterable[dict[str, Any]],
    baseline: Any = None,
    freeze_min: float = 0.0,
    slot_candidates: Iterable[str] | None = None,
    max_candidates: int = 12,
    time_budget_seconds: float = 180.0,
    scenario_path: str = "<insertion>",
    notes: tuple[str, ...] = (),
) -> InsertionResult:
    """Insert ``flights`` into ``scenario`` with the least disruption.

    ``baseline`` is the pre-insertion report (``ScenarioReport`` or
    ``MissionPlan``); when omitted the scenario without the new flights is
    solved first.  ``freeze_min`` is the instant the new task arrives: every
    movement that had already started by then must keep its time.
    """

    from .pipeline import audit_plan
    from .clearance import build_clearance_report
    from .mission import PlanBuildFailure
    from .two_phase import (
        assign_two_phase_slots,
        build_two_phase_mission,
        greedy_two_phase,
        solve_two_phase_scenario,
    )

    started = time.perf_counter()
    inserted = apply_mission_input(scenario, flights=flights)
    known = {aircraft.id for aircraft in scenario.fleet}
    new_ids = [
        aircraft.id for aircraft in inserted.fleet if aircraft.id not in known
    ]
    if not new_ids:
        raise ValueError("insertion requires at least one new aircraft")
    new_id = new_ids[0]

    reference = baseline
    if reference is None:
        reference = solve_two_phase_scenario(
            scenario,
            scenario_path=scenario_path,
            time_limit_seconds=60.0,
            seed=7,
        )
    reference_rows = _schedule_rows(reference)

    base_assignment = assign_two_phase_slots(inserted)
    if base_assignment is None:
        return InsertionResult(
            scenario=inserted,
            reference=reference,
            best=None,
            candidates=(),
            tried=0,
            wall_seconds=time.perf_counter() - started,
            notes=notes + ("no feasible recovery-slot assignment",),
        )
    if slot_candidates is None:
        slots = _slot_choices(inserted, new_id, max_candidates)
    else:
        slots = list(slot_candidates)

    candidates: list[InsertionCandidate] = []
    for slot_id in slots:
        if time.perf_counter() - started > time_budget_seconds:
            notes = notes + (
                f"time budget {time_budget_seconds:g}s reached after "
                f"{len(candidates)} candidates",
            )
            break
        assignment = _swap_assignment(base_assignment, new_id, slot_id)
        allocation = greedy_two_phase(inserted, fixed_recovery=assignment)
        if not allocation.feasible:
            candidates.append(
                InsertionCandidate(
                    slot_id=slot_id,
                    feasible=False,
                    makespan_min=None,
                    deadlines=None,
                    disruption=Disruption(),
                    reason=f"allocation {allocation.status}",
                )
            )
            continue
        plan = build_two_phase_mission(inserted, allocation)
        if isinstance(plan, PlanBuildFailure):
            candidates.append(
                InsertionCandidate(
                    slot_id=slot_id,
                    feasible=False,
                    makespan_min=None,
                    deadlines=None,
                    disruption=Disruption(),
                    reason=f"path replay failed: {plan.reason}",
                )
            )
            continue
        audit = audit_plan(inserted, plan, dt_min=inserted.dt_min)
        clearance = build_clearance_report(inserted, plan)
        disruption = measure_disruption(
            reference_rows, plan.schedule.schedules, freeze_min=freeze_min
        )
        feasible = (
            plan.valid
            and audit.ok
            and clearance.ok
            and disruption.ok
        )
        reason = ""
        if not feasible:
            if not audit.ok:
                reason = f"frame audit: {audit.issues[0]}"
            elif not clearance.ok:
                reason = f"clearance: {clearance.violations[0]}"
            elif not disruption.ok:
                reason = disruption.frozen_violations[0]
            elif not plan.valid:
                reason = f"plan issues: {plan.issues[0] if plan.issues else 'invalid'}"
        candidates.append(
            InsertionCandidate(
                slot_id=slot_id,
                feasible=feasible,
                makespan_min=plan.makespan_min,
                deadlines=plan.deadlines
                or assess_deadlines(inserted, plan.schedule),
                disruption=disruption,
                reason=reason,
                plan=plan,
                audit=audit,
                clearance=clearance,
            )
        )

    best = min(candidates, key=_score) if candidates else None
    if best is not None and not best.feasible:
        notes = notes + (f"no feasible insertion; best candidate {best.slot_id} rejected",)
    return InsertionResult(
        scenario=inserted,
        reference=reference,
        best=best,
        candidates=tuple(candidates),
        tried=len(candidates),
        wall_seconds=time.perf_counter() - started,
        notes=notes,
    )


def insertion_report(result: InsertionResult, *, scenario_path: str = "<insertion>"):
    """Wrap the selected insertion candidate as a ScenarioReport.

    Downstream code (export, viewer, GUI) reads one report type, so a solved
    insertion is presented exactly like a normal solve, with the audit and
    clearance that admitted it.
    """

    from .pipeline import ScenarioReport

    best = result.best
    if best is None or best.plan is None:
        return None
    plan = best.plan
    return ScenarioReport(
        scenario_path=scenario_path,
        scenario=result.scenario,
        allocation=plan.allocation,
        plan=plan,
        failure=None,
        audit=best.audit,
        clearance=best.clearance,
        forbidden=(),
        attempts=1,
        wall_seconds=result.wall_seconds,
        notes=tuple(result.notes),
        deadlines=plan.deadlines,
    )
