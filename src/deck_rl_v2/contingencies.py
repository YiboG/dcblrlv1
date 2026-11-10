"""Contingency input: one block in the request JSON.

Operators think in events, not in schema fields: a catapult is lost, a spot is
blocked, an urgent task appears.  This module turns those three statements into
the scenario mutations the planner already understands, so a contingency does
not require editing the scenario file.

    "contingencies": [
      {"kind": "runway_failure", "runway": "CAT3"},
      {"kind": "blocked_slot", "slot": "R104", "id": "D01", "type": "F35C"},
      {"kind": "urgent_task", "freeze_min": 18,
       "aircraft": {"id": "P05", "type": "J15",
                    "landing_time_min": 18, "launch_deadline_min": 26,
                    "priority": 2, "tasks": ["fuel"]}}
    ]

``runway_failure`` removes the catapult from the runway set, so the scheduler
redistributes to the remaining ones and the take-off corridor check follows.
``blocked_slot`` parks a static aircraft on the spot, which excludes it from the
assignment and turns it into an obstacle for every path.
``urgent_task`` appends a flight; ``freeze_min`` is used as the landing time when
the entry does not give one.  A mid-execution insertion, where movements already
under way must not change, goes through the ``insert`` subcommand instead, which
keeps a reference plan and enforces the freeze boundary.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

from .scenario import ScenarioV2, apply_mission_input

KINDS = ("runway_failure", "blocked_slot", "urgent_task")


class ContingencyError(ValueError):
    """Raised when a contingency entry cannot be applied."""


def _text(raw: dict[str, Any], key: str, label: str) -> str:
    value = raw.get(key)
    if value is None or str(value).strip() == "":
        raise ContingencyError(f"{label}: {key} is required")
    return str(value).strip()


def apply_contingencies(
    scenario: ScenarioV2,
    entries: Iterable[dict[str, Any]] = (),
) -> tuple[ScenarioV2, tuple[str, ...]]:
    """Apply the contingency block and return the mutated scenario and notes."""

    notes: list[str] = []
    runways = list(scenario.runways)
    flights: list[dict[str, Any]] = []
    deck: list[dict[str, Any]] = []
    blocked: set[str] = set()

    for index, raw in enumerate(entries or ()):
        if not isinstance(raw, dict):
            raise ContingencyError(f"contingencies[{index}]: expected an object")
        kind = str(raw.get("kind", "")).strip()
        label = f"contingencies[{index}]"

        if kind == "runway_failure":
            runway_id = _text(raw, "runway", label)
            if not any(item.id == runway_id for item in runways):
                known = "、".join(item.id for item in scenario.runways)
                raise ContingencyError(
                    f"{label}: unknown runway {runway_id}（可用：{known}）"
                )
            if len(runways) <= 1:
                raise ContingencyError(f"{label}: 至少保留一部弹射器")
            runways = [item for item in runways if item.id != runway_id]
            notes.append(f"弹射器失效：{runway_id}")
            continue

        if kind == "blocked_slot":
            slot_id = _text(raw, "slot", label)
            if slot_id not in scenario.slot_by_id:
                raise ContingencyError(f"{label}: unknown slot {slot_id}")
            if slot_id in blocked:
                raise ContingencyError(f"{label}: slot {slot_id} listed twice")
            slot = scenario.slot_by_id[slot_id]
            type_name = str(raw.get("type", "")).strip() or next(
                iter(slot.supported_types)
            )
            if type_name not in slot.supported_types:
                raise ContingencyError(
                    f"{label}: {type_name} cannot use slot {slot_id}"
                )
            aircraft_id = str(raw.get("id", "")).strip() or f"D{index + 1:02d}"
            wings = str(raw.get("wings", "folded")).strip() or "folded"
            if wings not in {"folded", "unfolded"}:
                raise ContingencyError(f"{label}: wings must be folded or unfolded")
            deck.append(
                {
                    "id": aircraft_id,
                    "type": type_name,
                    "slot": slot_id,
                    "wings": wings,
                    "movable": False,
                }
            )
            blocked.add(slot_id)
            notes.append(f"机位被占：{slot_id}（{aircraft_id}）")
            continue

        if kind == "urgent_task":
            payload = raw.get("aircraft") or raw.get("flight")
            if not isinstance(payload, dict):
                raise ContingencyError(
                    f"{label}: aircraft object with the task fields is required"
                )
            flight = dict(payload)
            if not str(flight.get("aircraft", flight.get("id", ""))).strip():
                raise ContingencyError(f"{label}: aircraft id is required")
            freeze = raw.get("freeze_min")
            if freeze is not None:
                flight.setdefault("landing_time_min", float(freeze))
            if flight.get("landing_time_min") is None and flight.get(
                "arrival_time_min"
            ) is None:
                raise ContingencyError(
                    f"{label}: urgent_task needs freeze_min or landing_time_min"
                )
            if flight.get("launch_deadline_min") is None:
                raise ContingencyError(
                    f"{label}: urgent_task needs launch_deadline_min"
                )
            flights.append(flight)
            notes.append(
                "临时任务：%s（截止 %.2f 分钟）"
                % (
                    flight.get("aircraft", flight.get("id")),
                    float(flight["launch_deadline_min"]),
                )
            )
            continue

        raise ContingencyError(
            f"{label}: unknown kind {kind!r}（可用：{'、'.join(KINDS)}）"
        )

    if len(runways) != len(scenario.runways):
        scenario = replace(scenario, runways=tuple(runways))
    if flights or deck:
        scenario = apply_mission_input(
            scenario, flights=flights, deck_aircraft=deck
        )
    return scenario, tuple(notes)


def split_contingencies(
    entries: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate scenario edits from tasks that need the insertion planner."""

    mutations: list[dict[str, Any]] = []
    urgent: list[dict[str, Any]] = []
    for raw in entries or ():
        if isinstance(raw, dict) and str(raw.get("kind", "")).strip() == "urgent_task":
            urgent.append(dict(raw))
        else:
            mutations.append(raw)
    return mutations, urgent


def solve_with_contingencies(
    scenario: ScenarioV2,
    entries: Iterable[dict[str, Any]],
    *,
    scenario_path: str = "<contingency>",
    time_limit_seconds: float = 60.0,
    seed: int = 7,
    progress=None,
    max_candidates: int = 8,
):
    """Solve a scenario with contingencies applied.

    Catapult failures and blocked spots are scenario edits.  An urgent task is
    handled by the insertion planner, which enumerates recovery slots, replays
    and audits each candidate, and keeps the movements already under way; a
    plain re-solve would place the late arrival behind occupied rows and fail.
    """

    from .insertion import insertion_report, plan_insertion
    from .two_phase import solve_two_phase_scenario

    mutations, urgent = split_contingencies(entries)
    scenario, notes = apply_contingencies(scenario, mutations)
    report = solve_two_phase_scenario(
        scenario,
        scenario_path=scenario_path,
        time_limit_seconds=time_limit_seconds,
        seed=seed,
        progress=progress,
    )
    for task in urgent:
        payload = task.get("aircraft") or task.get("flight") or {}
        # A request is a plan-ahead statement: nothing has been executed yet, so
        # movements may be re-timed.  Churn against the reference plan is still
        # scored, and the mid-execution rule is enforced by the ``insert``
        # subcommand, which is given the reference plan explicitly.
        result = plan_insertion(
            report.scenario,
            flights=[dict(payload)],
            baseline=report,
            freeze_min=0.0,
            max_candidates=max_candidates,
            time_budget_seconds=max(45.0, time_limit_seconds * 2.0),
            scenario_path=scenario_path,
        )
        if not result.feasible:
            reason = result.best.reason if result.best is not None else "无可行候选"
            notes = notes + (f"临时任务 {payload.get('aircraft', payload.get('id', '?'))} 未能插入：{reason}",)
            continue
        report = insertion_report(result, scenario_path=scenario_path)
        notes = notes + tuple(result.notes) + (
            f"临时任务 {result.best.slot_id} 插入，完成 {result.best.makespan_min:.2f} 分钟",
        )
    if notes:
        report.notes = tuple(report.notes) + notes
    return report, tuple(notes)
