"""Pairwise clearance audit for final placement and every planned path.

``pipeline.audit_plan`` samples the replay at the scenario ``dt``; this module
works in path space instead.  Final placement is checked between every pair of
assigned slots, and each movement is checked at every 1 m path sample against
the aircraft that are actually parked at that movement time.  The report is
additive: it never changes an allocation or a path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon

from .geometry import (
    aircraft_polygon,
    collision_form_for_movement,
    deck_polygon,
    island_polygon,
    layout_warnings,
    tow_footprint,
)
from .mission import MissionPlan
from .scenario import ScenarioV2


@dataclass(frozen=True)
class PairClearance:
    aircraft_a: str
    aircraft_b: str
    distance_m: float
    context: str


@dataclass(frozen=True)
class ClearanceReport:
    required_m: float
    final_min_m: float | None
    final_pairs: tuple[PairClearance, ...]
    path_min_m: float | None
    path_pairs: tuple[PairClearance, ...]
    checked_slots: int
    checked_path_poses: int
    violations: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.violations


def build_clearance_report(
    scenario: ScenarioV2,
    plan: MissionPlan,
    *,
    clearance_m: float | None = None,
    _sweep_audit=None,
) -> ClearanceReport:
    required = scenario.clearance_m if clearance_m is None else clearance_m
    if scenario.metadata.get('motion_backend') == 'document_custom_v1':
        from .custom_audit import custom_clearance_report
        return custom_clearance_report(plan, required)
    if plan.batch_context:
        return _batch_clearance_report(scenario,plan,required,_sweep_audit=_sweep_audit)
    violations: list[str] = []
    final_pairs = _final_pairs(scenario, plan, required, violations)
    path_pairs, checked_path_poses = _path_pairs(
        scenario, plan, required, violations
    )
    final_min = min((item.distance_m for item in final_pairs), default=None)
    path_min = min((item.distance_m for item in path_pairs), default=None)
    warnings = tuple(layout_warnings(scenario))

    return ClearanceReport(
        required_m=required,
        final_min_m=final_min,
        final_pairs=tuple(final_pairs),
        path_min_m=path_min,
        path_pairs=tuple(path_pairs),
        checked_slots=len(plan.schedule.schedules),
        checked_path_poses=checked_path_poses,
        violations=tuple(violations),
        warnings=warnings,
    )


def _batch_clearance_report(scenario,plan,required,*,_sweep_audit=None):
    """Use actual replay wing states and simultaneous aircraft occupancy."""
    from deck_rl.domain import Pose
    from .batch_audit import audit_batch_aircraft_sweeps
    from .simulator import DeckSimulatorV2

    certificate=(_sweep_audit.audit(plan,clearance_m=required) if _sweep_audit is not None
                 else audit_batch_aircraft_sweeps(plan,clearance_m=required))
    violations=list(certificate['issues'])
    if plan.diagnostic_only:
        violations.append('Partial diagnostic replay cannot certify complete-batch clearance')
    path_pairs=tuple(PairClearance(item['aircraft_a'],item['aircraft_b'],item['distance_m'],item['context'])
                     for item in certificate['pair_minima'])
    simulator=DeckSimulatorV2(plan);frame=simulator.frame_at(plan.makespan_min)
    shapes={aid:aircraft_polygon(scenario.aircraft_type(aid),Pose(item.x,item.y,item.heading_deg or 0.),form=item.wings)
            for aid,item in frame.aircraft.items() if item.x is not None}
    names=sorted(shapes);final_pairs=[]
    for i,left in enumerate(names):
        for right in names[i+1:]:
            final_pairs.append(PairClearance(left,right,shapes[left].distance(shapes[right]),'batch final actual state'))
    final_pairs.sort(key=lambda item:item.distance_m)
    return ClearanceReport(required,min((item.distance_m for item in final_pairs),default=None),tuple(final_pairs),
        certificate['sampled_min_separation_m'],path_pairs,len(plan.schedule.schedules),
        certificate['continuous_intervals_checked']+certificate['exact_event_states_checked'],
        tuple(dict.fromkeys(violations)),tuple(layout_warnings(scenario)))
def _final_pairs(
    scenario: ScenarioV2,
    plan: MissionPlan,
    required: float,
    violations: list[str],
) -> list[PairClearance]:
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    items: list[tuple[str, str, Polygon]] = []
    for aircraft in scenario.fleet:
        schedule_row = plan.schedule.schedules[aircraft.id]
        if aircraft.launch_required and schedule_row.launch_end_min is not None:
            continue
        slot = scenario.slot_by_id[schedule_row.launch_slot_id or schedule_row.slot_id]
        footprint = aircraft_polygon(
            scenario.aircraft_types[aircraft.type_name],
            slot.pose,
        )
        items.append((aircraft.id, aircraft.type_name, footprint))
        if not deck.covers(footprint):
            violations.append(f"final {aircraft.id}/{slot.id}: footprint leaves the deck")
        if island.distance(footprint) < required - 1e-6:
            violations.append(
                f"final {aircraft.id}/{slot.id}: island clearance "
                f"{island.distance(footprint):.3f} m < {required:g} m"
            )

    for occupant in scenario.deck_aircraft:
        slot = scenario.slot_by_id[occupant.slot_id]
        footprint = aircraft_polygon(
            scenario.aircraft_types[occupant.type_name],
            slot.pose,
            form=occupant.wings,
        )
        items.append((occupant.id, occupant.type_name, footprint))
        if not deck.covers(footprint):
            violations.append(
                f"final {occupant.id}/{slot.id}: footprint leaves the deck"
            )
        if island.distance(footprint) < required - 1e-6:
            violations.append(
                f"final {occupant.id}/{slot.id}: island clearance "
                f"{island.distance(footprint):.3f} m < {required:g} m"
            )

    pairs: list[PairClearance] = []
    for index, (left_id, left_type, left) in enumerate(items):
        for right_id, right_type, right in items[index + 1 :]:
            distance = left.distance(right)
            pairs.append(
                PairClearance(
                    aircraft_a=left_id,
                    aircraft_b=right_id,
                    distance_m=distance,
                    context="final",
                )
            )
            if distance < required - 1e-6:
                violations.append(
                    f"final {left_id}({left_type})/{right_id}({right_type}): "
                    f"{distance:.3f} m < {required:g} m"
                )
    pairs.sort(key=lambda item: item.distance_m)
    return pairs


def _path_pairs(
    scenario: ScenarioV2,
    plan: MissionPlan,
    required: float,
    violations: list[str],
) -> tuple[list[PairClearance], int]:
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    records: list[PairClearance] = []
    checked = 0

    for movement in plan.movements.values():
        movement_min: PairClearance | None = None
        for pose in movement.poses:
            aircraft_type = scenario.aircraft_types[
                scenario.aircraft_by_id[movement.aircraft_id].type_name
            ]
            if movement.kind == "relocate":
                footprint = tow_footprint(
                    aircraft_type,
                    pose,
                    scenario.tow_collision_radius_m,
                    scenario.tow_collision_shape,
                )
            else:
                footprint = aircraft_polygon(
                    aircraft_type,
                    pose,
                    form=collision_form_for_movement(
                        movement.kind, scenario.collision_wings
                    ),
                )
            checked += 1
            if not deck.covers(footprint):
                violations.append(
                    f"path {movement.kind}:{movement.aircraft_id}: "
                    f"footprint leaves the deck at {pose.x:.2f},{pose.y:.2f}"
                )
            if island.distance(footprint) < required - 1e-6:
                violations.append(
                    f"path {movement.kind}:{movement.aircraft_id}: island clearance "
                    f"{island.distance(footprint):.3f} m at {pose.x:.2f},{pose.y:.2f}"
                )
            for other_id, other_footprint in _parked_at(
                scenario, plan, movement.start_min, exclude=movement.aircraft_id
            ):
                distance = footprint.distance(other_footprint)
                if (
                    movement_min is None
                    or distance < movement_min.distance_m
                ):
                    movement_min = PairClearance(
                        aircraft_a=movement.aircraft_id,
                        aircraft_b=other_id,
                        distance_m=distance,
                        context=f"path:{movement.kind}",
                    )
                if distance < required - 1e-6:
                    violations.append(
                        f"path {movement.kind}:{movement.aircraft_id} vs "
                        f"{other_id} at {pose.x:.2f},{pose.y:.2f}: "
                        f"{distance:.3f} m < {required:g} m"
                    )
        if movement_min is not None:
            records.append(movement_min)

    records.sort(key=lambda item: item.distance_m)
    return records, checked


def _parked_at(
    scenario: ScenarioV2,
    plan: MissionPlan,
    time_min: float,
    *,
    exclude: str,
) -> list[tuple[str, Polygon]]:
    """Aircraft physically parked at ``time_min``, at their frozen slot poses."""

    result: list[tuple[str, Polygon]] = []
    for occupant in scenario.deck_aircraft:
        if occupant.id == exclude:
            continue
        slot = scenario.slot_by_id[occupant.slot_id]
        result.append(
            (
                occupant.id,
                aircraft_polygon(
                    scenario.aircraft_types[occupant.type_name],
                    slot.pose,
                    form=occupant.wings,
                ),
            )
        )
    for aircraft in scenario.fleet:
        if aircraft.id == exclude:
            continue
        schedule_row = plan.schedule.schedules[aircraft.id]
        if time_min + 1e-6 < schedule_row.recovery_end_min:
            continue
        slot_id = schedule_row.slot_id
        if aircraft.launch_required:
            if (
                schedule_row.relocation_start_min is not None
                and schedule_row.relocation_end_min is not None
            ):
                if time_min < schedule_row.relocation_start_min - 1e-6:
                    slot_id = schedule_row.slot_id
                elif time_min < schedule_row.relocation_end_min - 1e-6:
                    continue
                elif (
                    schedule_row.launch_move_start_min is not None
                    and time_min >= schedule_row.launch_move_start_min - 1e-6
                ):
                    continue
                else:
                    slot_id = schedule_row.launch_slot_id or schedule_row.slot_id
            elif (
                schedule_row.launch_move_start_min is not None
                and time_min >= schedule_row.launch_move_start_min - 1e-6
            ):
                continue
        slot = scenario.slot_by_id[slot_id]
        result.append(
            (
                aircraft.id,
                aircraft_polygon(
                    scenario.aircraft_types[aircraft.type_name],
                    slot.pose,
                ),
            )
        )
    return result


def clearance_payload(report: ClearanceReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "required_m": report.required_m,
        "final_min_m": report.final_min_m,
        "path_min_m": report.path_min_m,
        "checked_slots": report.checked_slots,
        "checked_path_poses": report.checked_path_poses,
        "violations": list(report.violations),
        "warnings": list(report.warnings),
        "final_pairs": [
            {
                "aircraft_a": item.aircraft_a,
                "aircraft_b": item.aircraft_b,
                "distance_m": round(item.distance_m, 6),
                "context": item.context,
            }
            for item in report.final_pairs
        ],
        "path_pairs": [
            {
                "aircraft_a": item.aircraft_a,
                "aircraft_b": item.aircraft_b,
                "distance_m": round(item.distance_m, 6),
                "context": item.context,
            }
            for item in report.path_pairs
        ],
    }


def write_clearance_report(report: ClearanceReport, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = clearance_payload(report)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target
