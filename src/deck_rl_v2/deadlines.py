"""Launch deadlines and priority classes.

A deadline here is the latest acceptable *launch completion* time, i.e. the
aircraft is airborne by then.  It is deliberately soft: a miss is reported as
tardiness and never turns a feasible, audited plan into an infeasible one, so a
contingency answer always keeps an audit trail.  ``priority`` orders contested
resources; a deadline in a higher class is never traded for a lower one.
"""

from __future__ import annotations

from dataclasses import dataclass

from .allocator import AircraftSchedule
from .scenario import ScenarioV2


@dataclass(frozen=True)
class DeadlineEntry:
    aircraft_id: str
    priority: int
    deadline_min: float
    finish_min: float | None
    met: bool
    tardiness_min: float


@dataclass(frozen=True)
class DeadlineReport:
    entries: tuple[DeadlineEntry, ...] = ()
    priority_met: dict[int, int] | None = None
    priority_total: dict[int, int] | None = None

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def met(self) -> int:
        return sum(1 for entry in self.entries if entry.met)

    @property
    def missed(self) -> tuple[str, ...]:
        return tuple(entry.aircraft_id for entry in self.entries if not entry.met)

    @property
    def tardiness_min(self) -> float:
        return sum(entry.tardiness_min for entry in self.entries)

    @property
    def weighted_tardiness_min(self) -> float:
        return sum(
            entry.tardiness_min * (1 + entry.priority) for entry in self.entries
        )

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "met": self.met,
            "missed": list(self.missed),
            "tardiness_min": round(self.tardiness_min, 4),
            "weighted_tardiness_min": round(self.weighted_tardiness_min, 4),
            "priority_met": dict(self.priority_met or {}),
            "priority_total": dict(self.priority_total or {}),
            "entries": [
                {
                    "aircraft": entry.aircraft_id,
                    "priority": entry.priority,
                    "deadline_min": entry.deadline_min,
                    "finish_min": (
                        None
                        if entry.finish_min is None
                        else round(entry.finish_min, 4)
                    ),
                    "met": entry.met,
                    "tardiness_min": round(entry.tardiness_min, 4),
                }
                for entry in self.entries
            ],
        }


def assess_deadlines(
    scenario: ScenarioV2,
    schedules: dict[str, AircraftSchedule] | object,
) -> DeadlineReport:
    """Score every aircraft that carries a launch deadline.

    ``schedules`` is either a ``dict`` of aircraft id to ``AircraftSchedule`` or
    an object with a ``schedules`` attribute (``AllocationResult``).
    """

    rows = getattr(schedules, "schedules", schedules)
    if not isinstance(rows, dict):
        return DeadlineReport()
    entries: list[DeadlineEntry] = []
    priority_met: dict[int, int] = {}
    priority_total: dict[int, int] = {}
    for aircraft in scenario.fleet:
        deadline = aircraft.launch_deadline_min
        if deadline is None:
            continue
        row = rows.get(aircraft.id)
        finish = None
        if row is not None:
            finish = row.launch_end_min
            if finish is None and not aircraft.launch_required:
                finish = row.finish_min
        met = finish is not None and finish <= deadline + 1e-9
        tardiness = 0.0 if met or finish is None else finish - deadline
        entries.append(
            DeadlineEntry(
                aircraft_id=aircraft.id,
                priority=aircraft.priority,
                deadline_min=float(deadline),
                finish_min=None if finish is None else float(finish),
                met=bool(met),
                tardiness_min=float(tardiness),
            )
        )
        priority_total[aircraft.priority] = priority_total.get(
            aircraft.priority, 0
        ) + 1
        if met:
            priority_met[aircraft.priority] = priority_met.get(
                aircraft.priority, 0
            ) + 1
    return DeadlineReport(
        entries=tuple(entries),
        priority_met=priority_met,
        priority_total=priority_total,
    )


def deadline_lookup(scenario: ScenarioV2) -> dict[str, float]:
    """Deadline per aircraft, for scheduler tie-breaking."""

    return {
        aircraft.id: aircraft.launch_deadline_min
        for aircraft in scenario.fleet
        if aircraft.launch_deadline_min is not None
    }


def priority_lookup(scenario: ScenarioV2) -> dict[str, int]:
    return {aircraft.id: aircraft.priority for aircraft in scenario.fleet}
