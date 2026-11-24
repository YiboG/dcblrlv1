"""Independent P1 business audit for exported four-stage plans.

The auditor consumes immutable scenario contracts plus exported interval/event
evidence.  It does not read environment runtime objects, policy decisions or
stage-gate labels.  This keeps a successful label from hiding missing work,
resource over-capacity, state errors or an incomplete towing chain.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Mapping

from .four_stage_contracts import (
    ActionType,
    EngineState,
    EventType,
    FourStageScenario,
    MotionMode,
    ResourceKind,
    StateChangeType,
    TaskInputState,
    TowSubphase,
    WingState,
)


EPS = 1e-9


@dataclass(frozen=True)
class BusinessAuditIssue:
    category: str
    subject_id: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "subject_id": self.subject_id,
            "detail": self.detail,
        }


def _overlap(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        float(left["start_min"]) < float(right["end_min"]) - EPS
        and float(right["start_min"]) < float(left["end_min"]) - EPS
    )


def _attributes(event: Mapping[str, Any]) -> dict[str, Any]:
    raw = event.get("attributes", ())
    if isinstance(raw, Mapping):
        return dict(raw)
    return {str(key): value for key, value in raw}


def _capacity_ok(rows: Iterable[Mapping[str, Any]], capacity: int) -> bool:
    points: list[tuple[float, int]] = []
    for row in rows:
        points.append((float(row["start_min"]), 1))
        points.append((float(row["end_min"]), -1))
    active = 0
    for _time, delta in sorted(points, key=lambda item: (item[0], item[1])):
        active += delta
        if active > capacity:
            return False
    return True


def audit_four_stage_business(
    scenario: FourStageScenario,
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild P1 business validity from exported interval/event evidence."""

    issues: list[BusinessAuditIssue] = []

    def fail(category: str, subject_id: str, detail: str) -> None:
        issues.append(BusinessAuditIssue(category, subject_id, detail))

    activities = [dict(row) for row in plan.get("activity_intervals", ())]
    events = [dict(row) for row in plan.get("events", ())]
    completed: list[dict[str, Any]] = []
    for row in activities:
        status = row.get("status")
        actual_end = row.get("actual_end_min")
        if status != "COMPLETED":
            if actual_end is not None:
                fail(
                    "ACTIVITY_STATUS",
                    str(row.get("activity_id")),
                    "non-completed activity carries an actual completion time",
                )
            continue
        try:
            start = float(row["start_min"])
            end = float(row["end_min"])
            actual = float(actual_end)
        except (KeyError, TypeError, ValueError):
            fail(
                "ACTIVITY_INTERVAL",
                str(row.get("activity_id")),
                "completed activity has missing or invalid times",
            )
            continue
        if (
            not all(isfinite(value) for value in (start, end, actual))
            or start > end + EPS
            or abs(actual - end) > EPS
        ):
            fail(
                "ACTIVITY_INTERVAL",
                str(row.get("activity_id")),
                "completed activity interval is not finite and self-consistent",
            )
            continue
        completion_events = [
            event
            for event in events
            if event.get("event_type") == EventType.ACTIVITY_COMPLETED.value
            and event.get("activity_id") == row.get("activity_id")
        ]
        start_events = [
            event
            for event in events
            if event.get("event_type") == EventType.ACTIVITY_STARTED.value
            and event.get("activity_id") == row.get("activity_id")
        ]
        if (
            len(start_events) != 1
            or abs(float(start_events[0]["time_min"]) - start) > EPS
            or start_events[0].get("aircraft_id") != row.get("aircraft_id")
            or start_events[0].get("action_id") != row.get("action_id")
        ):
            fail(
                "ACTIVITY_EVENT",
                str(row.get("activity_id")),
                "completed activity lacks one matching start event",
            )
            continue
        if (
            len(completion_events) != 1
            or abs(float(completion_events[0]["time_min"]) - end) > EPS
            or completion_events[0].get("aircraft_id") != row.get("aircraft_id")
            or completion_events[0].get("action_id") != row.get("action_id")
        ):
            fail(
                "ACTIVITY_EVENT",
                str(row.get("activity_id")),
                "completed activity lacks one matching completion event",
            )
            continue
        specific_type = {
            ActionType.RECOVER.value: EventType.RECOVERY_COMPLETED.value,
            ActionType.MOVE.value: EventType.MOVEMENT_COMPLETED.value,
            ActionType.START_TASK.value: EventType.OPERATION_COMPLETED.value,
            ActionType.CHANGE_STATE.value: EventType.OPERATION_COMPLETED.value,
            ActionType.LAUNCH.value: EventType.LAUNCH_COMPLETED.value,
        }.get(str(row.get("action_type")))
        specific_events = [
            event
            for event in events
            if event.get("event_type") == specific_type
            and event.get("activity_id") == row.get("activity_id")
        ]
        if len(specific_events) != 1:
            fail(
                "ACTIVITY_EVENT",
                str(row.get("activity_id")),
                "completed activity lacks one type-specific completion event",
            )
            continue
        specific_event = specific_events[0]
        specific_attributes = _attributes(specific_event)
        if (
            abs(float(specific_event["time_min"]) - end) > EPS
            or specific_event.get("aircraft_id") != row.get("aircraft_id")
            or specific_event.get("action_id") != row.get("action_id")
            or specific_attributes.get("task_id") != row.get("task_id")
            or specific_attributes.get("route_id") != row.get("route_id")
            or specific_attributes.get("destination_id")
            != row.get("destination_id")
            or specific_attributes.get("business_stage")
            != row.get("business_stage")
            or specific_attributes.get("state_change")
            != row.get("state_change")
            or specific_attributes.get("state_before") != row.get("state_before")
            or specific_attributes.get("state_after") != row.get("state_after")
        ):
            fail(
                "ACTIVITY_EVENT",
                str(row.get("activity_id")),
                "type-specific completion event does not match activity evidence",
            )
            continue
        if row.get("action_type") == ActionType.LAUNCH.value:
            launched = [
                event
                for event in events
                if event.get("event_type") == EventType.AIRCRAFT_LAUNCHED.value
                and event.get("activity_id") == row.get("activity_id")
                and event.get("aircraft_id") == row.get("aircraft_id")
            ]
            if len(launched) != 1 or abs(float(launched[0]["time_min"]) - end) > EPS:
                fail(
                    "ACTIVITY_EVENT",
                    str(row.get("activity_id")),
                    "launch lacks one matching aircraft-launched event",
                )
                continue
        completed.append(row)
    tasks = [row for row in completed if row.get("task_id") is not None]
    task_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tasks:
        task_rows[str(row["task_id"])].append(row)
    operation_by_id = {item.operation_id: item for item in scenario.operations}
    execution_counts = Counter(
        str(row["task_id"]) for row in tasks if row.get("task_id") is not None
    )

    # Required work, input-state semantics and predecessor ordering.
    completion_time: dict[str, float] = {
        item.operation_id: 0.0
        for item in scenario.operations
        if item.input_state is TaskInputState.COMPLETED
    }
    for operation in scenario.operations:
        count = execution_counts[operation.operation_id]
        if operation.input_state is TaskInputState.PENDING:
            if operation.required and count != 1:
                fail(
                    "REQUIRED_OPERATION",
                    operation.operation_id,
                    f"required pending operation executed {count} times",
                )
            elif not operation.required and count > 1:
                fail("OPERATION_COUNT", operation.operation_id, "optional operation executed more than once")
        elif count:
            fail(
                "INPUT_STATE",
                operation.operation_id,
                f"{operation.input_state.value} input operation was executed in episode",
            )
        if count == 1:
            completion_time[operation.operation_id] = float(
                task_rows[operation.operation_id][0]["end_min"]
            )
    for operation in scenario.operations:
        if execution_counts[operation.operation_id] != 1:
            continue
        row = task_rows[operation.operation_id][0]
        start = float(row["start_min"])
        for predecessor in operation.predecessor_ids:
            if predecessor not in completion_time:
                fail("PREDECESSOR", operation.operation_id, f"predecessor {predecessor} has no completion evidence")
            elif completion_time[predecessor] > start + EPS:
                fail("PREDECESSOR", operation.operation_id, f"started before predecessor {predecessor} completed")

    # Explicit same-aircraft and cross-aircraft mutex relations.
    seen_pairs: set[tuple[str, str]] = set()
    for operation in scenario.operations:
        for other_id in operation.mutex_operation_ids:
            pair = tuple(sorted((operation.operation_id, other_id)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            for left in task_rows.get(pair[0], ()):
                for right in task_rows.get(pair[1], ()):
                    if _overlap(left, right):
                        fail("MUTEX", f"{pair[0]}|{pair[1]}", "mutually exclusive operations overlap")
    by_aircraft_activity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in completed:
        by_aircraft_activity[str(row.get("aircraft_id"))].append(row)
    for aircraft_id, rows in by_aircraft_activity.items():
        ordered = sorted(
            rows,
            key=lambda item: (float(item["start_min"]), float(item["end_min"])),
        )
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                if not _overlap(left, right):
                    continue
                if (
                    left.get("action_type") == ActionType.START_TASK.value
                    and right.get("action_type") == ActionType.START_TASK.value
                ):
                    continue
                fail(
                    "AIRCRAFT_CAPACITY",
                    aircraft_id,
                    "an exclusive state or movement activity overlaps another activity",
                )

    # Site residency and site capacity are reconstructed from closed intervals.
    raw_site_rows = [dict(row) for row in plan.get("site_intervals", ())]
    free_locations = {
        str(item) for item in plan.get("physical_free_locations", {})
    }
    known_site_ids = {item.site_id for item in scenario.sites} | free_locations
    known_aircraft_ids = {item.aircraft_id for item in scenario.aircraft}
    site_rows: list[dict[str, Any]] = []
    for row in raw_site_rows:
        subject = f"{row.get('site_id')}:{row.get('aircraft_id')}"
        try:
            start = float(row["start_min"])
            end = float(row["end_min"])
        except (KeyError, TypeError, ValueError):
            fail("SITE_INTERVAL", subject, "site interval has invalid times")
            continue
        if (
            row.get("site_id") not in known_site_ids
            or row.get("aircraft_id") not in known_aircraft_ids
            or not isfinite(start)
            or not isfinite(end)
            or start > end + EPS
        ):
            fail("SITE_INTERVAL", subject, "site interval is not a valid scenario occupancy")
            continue
        site_rows.append(row)
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in site_rows:
        by_site[str(row["site_id"])].append(row)
    for site_id, rows in by_site.items():
        ordered = sorted(rows, key=lambda row: (float(row["start_min"]), float(row["end_min"])))
        if any(_overlap(left, right) for index, left in enumerate(ordered) for right in ordered[index + 1 :]):
            fail("SITE_CAPACITY", site_id, "aircraft site-occupancy intervals overlap")
    for row in tasks:
        task_id = str(row["task_id"])
        operation = operation_by_id.get(task_id)
        if operation is None:
            fail("UNKNOWN_OPERATION", task_id, "task interval has no scenario operation")
            continue
        expected_state_change = (
            operation.state_change.value
            if operation.state_change is not None
            else None
        )
        if (
            row.get("aircraft_id") != operation.aircraft_id
            or row.get("action_type") != operation.action_type.value
            or row.get("state_change") != expected_state_change
            or abs(
                float(row["end_min"])
                - float(row["start_min"])
                - operation.duration_min
            )
            > EPS
            or row.get("operation_stage") != operation.stage.value
            or row.get("operation_required") is not operation.required
            or row.get("operation_input_state") != operation.input_state.value
            or tuple(row.get("predecessor_ids", ())) != operation.predecessor_ids
            or tuple(row.get("mutex_operation_ids", ()))
            != operation.mutex_operation_ids
            or tuple(row.get("resource_ids", ())) != operation.resource_ids
        ):
            fail(
                "OPERATION_CONTRACT",
                task_id,
                "task activity does not match its operation contract",
            )
        site_id = row.get("origin_id") or row.get("destination_id")
        if site_id not in operation.eligible_site_ids and operation.eligible_site_ids:
            fail("SITE", task_id, f"operation ran at ineligible site {site_id!r}")
        covered = any(
            item.get("aircraft_id") == operation.aircraft_id
            and item.get("site_id") == site_id
            and float(item["start_min"]) <= float(row["start_min"]) + EPS
            and float(item["end_min"]) >= float(row["end_min"]) - EPS
            for item in site_rows
        )
        if not covered:
            fail("SITE_RESIDENCY", task_id, "task is not covered by continuous aircraft site occupancy")

    # Actual resource bindings, fixed-site coverage and shared capacity.
    resource_by_id = {item.resource_id: item for item in scenario.resources}
    resource_rows = [dict(row) for row in plan.get("resource_intervals", ())]
    valid_resource_rows: list[dict[str, Any]] = []
    completed_task_activity_ids = {str(row["activity_id"]) for row in tasks}
    for row in resource_rows:
        resource_id = str(row.get("resource_id"))
        activity_id = str(row.get("activity_id"))
        if resource_id not in resource_by_id:
            fail("RESOURCE", activity_id, f"unknown resource {resource_id}")
            continue
        if activity_id not in completed_task_activity_ids:
            fail("RESOURCE_INTERVAL", activity_id, "resource interval has no completed task activity")
            continue
        try:
            start = float(row["start_min"])
            end = float(row["end_min"])
        except (KeyError, TypeError, ValueError):
            fail("RESOURCE_INTERVAL", activity_id, "resource interval has invalid times")
            continue
        if not isfinite(start) or not isfinite(end) or start > end + EPS:
            fail("RESOURCE_INTERVAL", activity_id, "resource interval is not finite and ordered")
            continue
        valid_resource_rows.append(row)
    for row in tasks:
        task_id = str(row["task_id"])
        operation = operation_by_id.get(task_id)
        if operation is None:
            continue
        bound = [
            item
            for item in valid_resource_rows
            if item.get("activity_id") == row.get("activity_id")
        ]
        counts = Counter(str(item["resource_id"]) for item in bound)
        actual = set(counts)
        if actual != set(operation.resource_ids) or any(count != 1 for count in counts.values()):
            fail("RESOURCE_BINDING", task_id, f"bound resources {sorted(actual)!r} do not match contract exactly once")
        for item in bound:
            if (
                abs(float(item["start_min"]) - float(row["start_min"])) > EPS
                or abs(float(item["end_min"]) - float(row["end_min"])) > EPS
                or item.get("aircraft_id") != row.get("aircraft_id")
                or item.get("task_id") != row.get("task_id")
            ):
                fail("RESOURCE_INTERVAL", task_id, "resource reservation does not equal its task interval")
        site_id = row.get("origin_id") or row.get("destination_id")
        for resource_id in actual:
            resource = resource_by_id.get(resource_id)
            if resource is None:
                fail("RESOURCE", task_id, f"unknown resource {resource_id}")
            elif resource.kind is ResourceKind.FIXED and site_id not in resource.site_ids:
                fail("RESOURCE_SITE", task_id, f"fixed resource {resource_id} does not belong to {site_id}")
    for resource_id, resource in resource_by_id.items():
        rows = [row for row in valid_resource_rows if row.get("resource_id") == resource_id]
        if not _capacity_ok(rows, resource.capacity):
            fail("RESOURCE_CAPACITY", resource_id, f"capacity {resource.capacity} exceeded")

    # Every movement is bound to one immutable route contract.
    route_by_id = {item.route_id: item for item in scenario.routes}
    vehicle_by_id = {item.vehicle_id: item for item in scenario.vehicles}
    movement_activities = [
        row
        for row in completed
        if row.get("action_type")
        in {
            ActionType.RECOVER.value,
            ActionType.MOVE.value,
            ActionType.LAUNCH.value,
        }
    ]
    scenario_site_ids = {item.site_id for item in scenario.sites}
    for row in movement_activities:
        route = route_by_id.get(str(row.get("route_id")))
        physical_candidate = row.get("physical_candidate_id") is not None
        if route is None and not physical_candidate:
            fail("MOVEMENT_CONTRACT", str(row.get("activity_id")), "unknown route")
            continue
        action_type = row.get("action_type")
        expected_business_stages = {
            ActionType.RECOVER.value: {"RECOVERY"},
            ActionType.MOVE.value: {"SUPPORT", "PRELAUNCH"},
            ActionType.LAUNCH.value: {"LAUNCH"},
        }[str(action_type)]
        if route is not None and (
            row.get("origin_id") != route.origin_id
            or row.get("destination_id") != route.destination_id
            or row.get("movement_mode") != route.motion_mode.value
            or row.get("vehicle_id") != route.vehicle_id
            or (
                not physical_candidate
                and tuple(row.get("conflict_zone_ids", ()))
                != route.conflict_zone_ids
            )
            or (
                not physical_candidate
                and abs(
                float(row["end_min"])
                - float(row["start_min"])
                - route.duration_min
            )
                > EPS
            )
            or (
                route.compatible_aircraft_ids
                and row.get("aircraft_id") not in route.compatible_aircraft_ids
            )
            or row.get("business_stage") not in expected_business_stages
        ):
            fail(
                "MOVEMENT_CONTRACT",
                str(row.get("activity_id")),
                "movement activity does not match its route contract",
            )
        if route is not None and route.motion_mode is MotionMode.TAXI_FORWARD:
            if route.origin_id in scenario_site_ids:
                origins = [
                    item
                    for item in site_rows
                    if item.get("site_id") == route.origin_id
                    and item.get("aircraft_id") == row.get("aircraft_id")
                    and abs(float(item["end_min"]) - float(row["start_min"]))
                    <= EPS
                ]
                if len(origins) != 1:
                    fail(
                        "SITE_RESIDENCY",
                        str(row.get("activity_id")),
                        "taxi origin occupancy must end when movement starts",
                    )
            if route.destination_id in scenario_site_ids:
                destinations = [
                    item
                    for item in site_rows
                    if item.get("site_id") == route.destination_id
                    and item.get("aircraft_id") == row.get("aircraft_id")
                    and abs(float(item["start_min"]) - float(row["end_min"]))
                    <= EPS
                ]
                if len(destinations) != 1:
                    fail(
                        "SITE_RESIDENCY",
                        str(row.get("activity_id")),
                        "taxi destination occupancy must start when movement completes",
                    )

    # Tow-chain identity, phase continuity, vehicle exclusivity and final location.
    tow_rows = [dict(row) for row in plan.get("tow_subphase_intervals", ())]
    vehicle_rows = [dict(row) for row in plan.get("vehicle_intervals", ())]
    by_activity_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tow_rows:
        by_activity_phase[str(row["activity_id"])].append(row)
    tow_activities = [
        row
        for row in completed
        if row.get("movement_mode") in {MotionMode.TOW_TYPE_1.value, MotionMode.TOW_TYPE_2.value}
    ]
    expected_phases = [item.value for item in TowSubphase]
    phase_order = {value: index for index, value in enumerate(expected_phases)}
    for row in tow_activities:
        activity_id = str(row["activity_id"])
        route = route_by_id.get(str(row.get("route_id")))
        phases = sorted(
            by_activity_phase.get(activity_id, ()),
            key=lambda item: (
                float(item["start_min"]),
                phase_order.get(str(item.get("subphase")), len(phase_order)),
            ),
        )
        if [item.get("subphase") for item in phases] != expected_phases:
            fail("VEHICLE_CHAIN", activity_id, "tow activity does not contain the four required subphases")
            continue
        if route is None:
            fail("VEHICLE", activity_id, "tow activity references an unknown route")
            continue
        vehicle = vehicle_by_id.get(str(row.get("vehicle_id")))
        if (
            route.vehicle_id != row.get("vehicle_id")
            or vehicle is None
            or vehicle.motion_mode.value != row.get("movement_mode")
            or (
                route.compatible_aircraft_ids
                and row.get("aircraft_id") not in route.compatible_aircraft_ids
            )
            or (
                vehicle is not None
                and vehicle.compatible_aircraft_ids
                and row.get("aircraft_id") not in vehicle.compatible_aircraft_ids
            )
        ):
            fail(
                "VEHICLE_COMPATIBILITY",
                activity_id,
                "vehicle instance/type does not match the route contract",
            )
        matching_vehicle_rows = [
            item for item in vehicle_rows if item.get("activity_id") == activity_id
        ]
        if len(matching_vehicle_rows) != 1:
            fail("VEHICLE_INTERVAL", activity_id, "tow activity requires exactly one vehicle interval")
        else:
            vehicle_row = matching_vehicle_rows[0]
            if (
                vehicle_row.get("vehicle_id") != row.get("vehicle_id")
                or vehicle_row.get("aircraft_id") != row.get("aircraft_id")
                or vehicle_row.get("motion_mode") != row.get("movement_mode")
                or abs(float(vehicle_row["start_min"]) - float(row["start_min"])) > EPS
                or abs(float(vehicle_row["end_min"]) - float(row["end_min"])) > EPS
            ):
                fail("VEHICLE_INTERVAL", activity_id, "vehicle interval does not match its tow activity")
        expected_specs = route.resolved_tow_subphases()
        for actual, expected in zip(phases, expected_specs):
            if (
                actual.get("activity_id") != row.get("activity_id")
                or actual.get("route_id") != row.get("route_id")
                or actual.get("vehicle_id") != row.get("vehicle_id")
                or actual.get("aircraft_id") != row.get("aircraft_id")
                or actual.get("movement_mode") != row.get("movement_mode")
                or actual.get("subphase") != expected.subphase.value
                or actual.get("origin_id") != expected.origin_id
                or actual.get("destination_id") != expected.destination_id
                or (
                    not row.get("physical_candidate_id")
                    and abs(
                    (float(actual["end_min"]) - float(actual["start_min"]))
                    - expected.duration_min
                )
                    > EPS
                )
            ):
                fail("VEHICLE_CHAIN", activity_id, "tow subphase differs from route contract")
        for left, right in zip(phases, phases[1:]):
            if abs(float(left["end_min"]) - float(right["start_min"])) > EPS or left.get("destination_id") != right.get("origin_id"):
                fail("VEHICLE_CONTINUITY", activity_id, "tow subphases are not time/location continuous")
        phase_start_mismatch = (
            abs(float(phases[0]["start_min"]) - float(row["start_min"])) > EPS
        )
        phase_end_mismatch = (
            float(phases[-1]["end_min"]) > float(row["end_min"]) + EPS
            if row.get("physical_candidate_id")
            else abs(float(phases[-1]["end_min"]) - float(row["end_min"])) > EPS
        )
        if phase_start_mismatch or phase_end_mismatch:
            fail("VEHICLE_CHAIN", activity_id, "tow subphases do not cover the parent movement")
        for phase in phases:
            for event_type, time_key in (
                (EventType.TOW_SUBPHASE_STARTED.value, "start_min"),
                (EventType.TOW_SUBPHASE_COMPLETED.value, "end_min"),
            ):
                matches = []
                for event in events:
                    if event.get("activity_id") != activity_id or event.get("event_type") != event_type:
                        continue
                    attrs = _attributes(event)
                    if attrs.get("subphase") == phase.get("subphase"):
                        matches.append((event, attrs))
                if len(matches) != 1:
                    fail("VEHICLE_EVENT", activity_id, f"missing or duplicate {event_type}/{phase.get('subphase')}")
                    continue
                event, attrs = matches[0]
                if (
                    abs(float(event["time_min"]) - float(phase[time_key])) > EPS
                    or attrs.get("vehicle_id") != row.get("vehicle_id")
                    or attrs.get("origin_id") != phase.get("origin_id")
                    or attrs.get("destination_id") != phase.get("destination_id")
                ):
                    fail("VEHICLE_EVENT", activity_id, f"{event_type}/{phase.get('subphase')} evidence mismatch")
        tow_phase = next(
            item for item in phases if item.get("subphase") == TowSubphase.TOW.value
        )
        origin_occupancy = [
            item
            for item in site_rows
            if item.get("aircraft_id") == row.get("aircraft_id")
            and item.get("site_id") == route.origin_id
            and float(item["start_min"]) <= float(row["start_min"]) + EPS
            and abs(float(item["end_min"]) - float(tow_phase["start_min"])) <= EPS
        ]
        if len(origin_occupancy) != 1:
            fail("SITE_RESIDENCY", activity_id, "tow origin must remain occupied through approach and attach")
        destination_occupancy = [
            item
            for item in site_rows
            if item.get("aircraft_id") == row.get("aircraft_id")
            and item.get("site_id") == route.destination_id
            and abs(float(item["start_min"]) - float(tow_phase["end_min"])) <= EPS
            and float(item["end_min"]) >= float(row["end_min"]) - EPS
        ]
        if len(destination_occupancy) != 1:
            fail("SITE_RESIDENCY", activity_id, "tow destination must be occupied from tow completion through detach")
    tow_activity_ids = {str(row["activity_id"]) for row in tow_activities}
    for row in vehicle_rows:
        if str(row.get("activity_id")) not in tow_activity_ids:
            fail("VEHICLE_INTERVAL", str(row.get("activity_id")), "vehicle interval has no completed tow activity")
    for vehicle_id in vehicle_by_id:
        rows = sorted(
            (row for row in vehicle_rows if row.get("vehicle_id") == vehicle_id),
            key=lambda row: (float(row["start_min"]), float(row["end_min"])),
        )
        if any(_overlap(left, right) for left, right in zip(rows, rows[1:])):
            fail("VEHICLE_CAPACITY", vehicle_id, "vehicle serves overlapping activities")
        location = vehicle_by_id[vehicle_id].initial_location_id
        for row in rows:
            phases = sorted(
                by_activity_phase.get(str(row["activity_id"]), ()),
                key=lambda item: (
                    float(item["start_min"]),
                    phase_order.get(
                        str(item.get("subphase")), len(phase_order)
                    ),
                ),
            )
            if phases and phases[0].get("origin_id") != location:
                fail("VEHICLE_CONTINUITY", vehicle_id, "vehicle teleports between towing activities")
            if phases:
                location = (
                    str(row.get("destination_id"))
                    if row.get("physical_candidate_id")
                    else str(phases[-1]["destination_id"])
                )

    # Replay wing, engine and warm-up facts, then validate every actual launch.
    transition_rows = [dict(row) for row in plan.get("state_transition_intervals", ())]
    change_activities = {
        str(row["activity_id"]): row
        for row in tasks
        if row.get("action_type") == ActionType.CHANGE_STATE.value
    }
    valid_transition_rows: list[dict[str, Any]] = []
    for activity_id, activity in change_activities.items():
        matches = [
            row for row in transition_rows if str(row.get("activity_id")) == activity_id
        ]
        if len(matches) != 1:
            fail("STATE_TRANSITION", activity_id, "state-change activity requires exactly one transition interval")
            continue
        row = matches[0]
        if (
            row.get("task_id") != activity.get("task_id")
            or row.get("aircraft_id") != activity.get("aircraft_id")
            or row.get("state_change") != activity.get("state_change")
            or abs(float(row["start_min"]) - float(activity["start_min"])) > EPS
            or abs(float(row["end_min"]) - float(activity["end_min"])) > EPS
        ):
            fail("STATE_TRANSITION", activity_id, "transition interval does not match its activity")
            continue
        valid_transition_rows.append(row)
    for row in transition_rows:
        if str(row.get("activity_id")) not in change_activities:
            fail("STATE_TRANSITION", str(row.get("activity_id")), "transition interval has no completed state-change activity")
    launch_rows = sorted(
        (row for row in completed if row.get("action_type") == ActionType.LAUNCH.value),
        key=lambda row: (float(row["end_min"]), str(row["activity_id"])),
    )
    state_by_aircraft = {
        item.aircraft_id: {
            "wing": item.initial_wing_state,
            "engine": item.initial_engine_state,
            "warmed": item.initial_engine_warmed,
        }
        for item in scenario.aircraft
    }
    timeline: dict[str, list[tuple[float, int, dict[str, Any]]]] = defaultdict(list)
    for row in valid_transition_rows:
        timeline[str(row["aircraft_id"])].append((float(row["end_min"]), 0, row))
    for row in tasks:
        if row.get("action_type") == ActionType.START_TASK.value:
            timeline[str(row["aircraft_id"])].append(
                (float(row["start_min"]), 1, row)
            )
    for row in launch_rows:
        timeline[str(row["aircraft_id"])].append((float(row["start_min"]), 2, row))
    for aircraft_id, rows in timeline.items():
        state = state_by_aircraft[aircraft_id]
        spec = next(item for item in scenario.aircraft if item.aircraft_id == aircraft_id)
        for _time, kind, row in sorted(rows, key=lambda item: (item[0], item[1])):
            if kind == 2:
                if state["wing"] is not WingState.UNFOLDED:
                    fail("STATE_CONDITION", aircraft_id, "launch started with folded wings")
                if state["engine"] is not EngineState.RUNNING:
                    fail("STATE_CONDITION", aircraft_id, "launch started without a running engine")
                if spec.require_warm_up_for_launch and not state["warmed"]:
                    fail("STATE_CONDITION", aircraft_id, "launch started without completed warm-up")
                continue
            operation = operation_by_id.get(str(row.get("task_id")))
            if operation is None:
                fail("STATE_TRANSITION", aircraft_id, "activity has no matching operation")
                continue
            if kind == 1:
                if operation.required_wing_states and state["wing"] not in operation.required_wing_states:
                    fail("STATE_CONDITION", operation.operation_id, "task wing-state precondition failed")
                if operation.required_engine_states and state["engine"] not in operation.required_engine_states:
                    fail("STATE_CONDITION", operation.operation_id, "task engine-state precondition failed")
                if operation.required_warm_up_completed is not None and state["warmed"] is not operation.required_warm_up_completed:
                    fail("STATE_CONDITION", operation.operation_id, "task warm-up precondition failed")
                continue
            if operation.state_change is None:
                fail("STATE_TRANSITION", aircraft_id, "state interval has no matching operation")
                continue
            reported_before = row.get("state_before") or {}
            expected_before = {
                "wing_state": state["wing"].value,
                "engine_state": state["engine"].value,
                "engine_warmed": state["warmed"],
            }
            if reported_before != expected_before:
                fail("STATE_TRANSITION", operation.operation_id, "reported pre-state differs from replayed state")
            if operation.required_wing_states and state["wing"] not in operation.required_wing_states:
                fail("STATE_CONDITION", operation.operation_id, "wing-state precondition failed")
            if operation.required_engine_states and state["engine"] not in operation.required_engine_states:
                fail("STATE_CONDITION", operation.operation_id, "engine-state precondition failed")
            if operation.required_warm_up_completed is not None and state["warmed"] is not operation.required_warm_up_completed:
                fail("STATE_CONDITION", operation.operation_id, "warm-up precondition failed")
            change = operation.state_change
            if change is StateChangeType.FOLD:
                state["wing"] = WingState.FOLDED
            elif change is StateChangeType.UNFOLD:
                state["wing"] = WingState.UNFOLDED
            elif change is StateChangeType.SHUTDOWN:
                state["engine"] = EngineState.OFF
                state["warmed"] = False
            elif change is StateChangeType.START_ENGINE:
                state["engine"] = EngineState.RUNNING
                state["warmed"] = False
            elif change is StateChangeType.WARM_UP:
                state["engine"] = EngineState.RUNNING
                state["warmed"] = True
            reported_after = row.get("state_after") or {}
            expected_after = {
                "wing_state": state["wing"].value,
                "engine_state": state["engine"].value,
                "engine_warmed": state["warmed"],
            }
            if reported_after != expected_after:
                fail("STATE_TRANSITION", operation.operation_id, "reported post-state differs from replayed state")

    # Recovery/launch order and gates are derived from intervals, never gate labels.
    recovery_rows = sorted(
        (row for row in completed if row.get("action_type") == ActionType.RECOVER.value),
        key=lambda row: (float(row["start_min"]), str(row["activity_id"])),
    )
    if tuple(str(row["aircraft_id"]) for row in recovery_rows) != scenario.config.recovery_order:
        fail("RECOVERY_ORDER", "recovery", "actual recovery start order differs from input")
    if scenario.config.arrival.mode.value == "FIXED":
        fixed = dict(scenario.config.arrival.fixed_times_min)
        for row in recovery_rows:
            aircraft_id = str(row["aircraft_id"])
            if abs(float(row["start_min"]) - float(fixed[aircraft_id])) > EPS:
                fail("ARRIVAL_TIME", aircraft_id, "recovery did not start at its fixed arrival time")
    else:
        for index, (left, right) in enumerate(zip(recovery_rows, recovery_rows[1:])):
            gap = scenario.config.arrival.minimum_intervals_min[index]
            if float(right["start_min"]) - float(left["start_min"]) < gap - EPS:
                fail("ARRIVAL_INTERVAL", str(right["aircraft_id"]), "minimum recovery interval was violated")
    if tuple(str(row["aircraft_id"]) for row in launch_rows) != scenario.config.launch_order:
        fail("LAUNCH_ORDER", "launch", "actual launch completion order differs from input")
    all_recovered_at = 0.0
    if recovery_rows:
        all_recovered_at = max(float(row["end_min"]) for row in recovery_rows)
        for operation in scenario.operations:
            if operation.stage.value != "SUPPORT":
                continue
            for row in task_rows.get(operation.operation_id, ()):
                if float(row["start_min"]) < all_recovered_at - EPS:
                    fail("ALL_RECOVERED_GATE", operation.operation_id, "support began before all recoveries completed")
    def stage_satisfied_time(operation) -> float | None:
        if operation.input_state in {
            TaskInputState.COMPLETED,
            TaskInputState.SKIPPED,
        }:
            return 0.0
        return completion_time.get(operation.operation_id)

    required_support = [
        item
        for item in scenario.operations
        if item.required and item.stage.value == "SUPPORT"
    ]
    support_completions = [
        stage_satisfied_time(item) for item in required_support
    ]
    second_stage_at: float | None = None
    if all(value is not None for value in support_completions):
        second_stage_at = max(
            [
                all_recovered_at,
                *(float(value) for value in support_completions if value is not None),
            ],
            default=all_recovered_at,
        )
        for operation in scenario.operations:
            if operation.stage.value != "PRELAUNCH":
                continue
            for row in task_rows.get(operation.operation_id, ()):
                if float(row["start_min"]) < second_stage_at - EPS:
                    fail("SECOND_STAGE_GATE", operation.operation_id, "prelaunch work began before all support work completed")
        prelaunch_sites = {
            site.site_id
            for site in scenario.sites
            if any(stage.value == "PRELAUNCH" for stage in site.supported_stages)
        }
        support_sites = {
            site.site_id
            for site in scenario.sites
            if any(stage.value == "SUPPORT" for stage in site.supported_stages)
        }
        for row in completed:
            if row.get("action_type") != ActionType.MOVE.value:
                continue
            start = float(row["start_min"])
            destination = row.get("destination_id")
            if row.get("business_stage") == "SUPPORT":
                if start < all_recovered_at - EPS:
                    fail(
                        "ALL_RECOVERED_GATE",
                        str(row["activity_id"]),
                        "support-stage movement began before all recoveries completed",
                    )
                if destination not in support_sites:
                    fail(
                        "MOVEMENT_CONTRACT",
                        str(row["activity_id"]),
                        "pre-second-stage movement does not end at a support site",
                    )
            elif row.get("business_stage") == "PRELAUNCH":
                if start < second_stage_at - EPS:
                    fail(
                        "SECOND_STAGE_GATE",
                        str(row["activity_id"]),
                        "prelaunch movement began before all support work completed",
                    )
                if destination not in prelaunch_sites:
                    fail(
                        "MOVEMENT_CONTRACT",
                        str(row["activity_id"]),
                        "prelaunch movement does not end at a prelaunch site",
                    )
        if scenario.config.stage_relation_mode.value == "BATCH_BARRIER":
            required_prelaunch_operations = [
                item
                for item in scenario.operations
                if item.required and item.stage.value == "PRELAUNCH"
            ]
            required_prelaunch = [
                stage_satisfied_time(item) for item in required_prelaunch_operations
            ]
            if all(value is not None for value in required_prelaunch):
                barrier = max(required_prelaunch, default=second_stage_at)
                if any(float(row["start_min"]) < barrier - EPS for row in launch_rows):
                    fail("BATCH_LAUNCH_BARRIER", "launch", "launch began before all required prelaunch work completed")
    if second_stage_at is not None:
        prelaunch_site_ids = {
            site.site_id
            for site in scenario.sites
            if any(stage.value == "PRELAUNCH" for stage in site.supported_stages)
        }
        launch_by_aircraft = {
            str(row["aircraft_id"]): row for row in launch_rows
        }
        prepared_at: dict[str, float] = {}
        for aircraft in scenario.aircraft:
            launch = launch_by_aircraft.get(aircraft.aircraft_id)
            if launch is None:
                continue
            launch_start = float(launch["start_min"])
            prelaunch_occupancies = [
                row
                for row in site_rows
                if row.get("aircraft_id") == aircraft.aircraft_id
                and row.get("site_id") in prelaunch_site_ids
                and abs(float(row["end_min"]) - launch_start) <= EPS
            ]
            if len(prelaunch_occupancies) != 1:
                fail(
                    "PRELAUNCH_COMPLETION",
                    aircraft.aircraft_id,
                    "launch is not preceded by one continuous qualified prelaunch occupancy",
                )
                continue
            required_operation_times = [
                stage_satisfied_time(operation)
                for operation in scenario.operations
                if operation.aircraft_id == aircraft.aircraft_id
                and operation.required
            ]
            if any(value is None for value in required_operation_times):
                fail(
                    "PRELAUNCH_COMPLETION",
                    aircraft.aircraft_id,
                    "required prelaunch work has no completion evidence",
                )
                continue
            prepared_at[aircraft.aircraft_id] = max(
                second_stage_at,
                float(prelaunch_occupancies[0]["start_min"]),
                *(float(value) for value in required_operation_times if value is not None),
            )
            if launch_start < prepared_at[aircraft.aircraft_id] - EPS:
                fail(
                    "PRELAUNCH_COMPLETION",
                    aircraft.aircraft_id,
                    "launch began before this aircraft was actually prepared",
                )
        if (
            scenario.config.stage_relation_mode.value == "BATCH_BARRIER"
            and len(prepared_at) == len(scenario.aircraft)
            and launch_rows
            and float(launch_rows[0]["start_min"])
            < max(prepared_at.values()) - EPS
        ):
            fail(
                "BATCH_LAUNCH_BARRIER",
                "launch",
                "first launch began before every aircraft actually reached prepared state",
            )
    required_by_aircraft: dict[str, list[str]] = defaultdict(list)
    for operation in scenario.operations:
        if operation.required and operation.input_state is not TaskInputState.SKIPPED:
            required_by_aircraft[operation.aircraft_id].append(operation.operation_id)
    for row in launch_rows:
        launch_start = float(row["start_min"])
        aircraft_id = str(row["aircraft_id"])
        for operation_id in required_by_aircraft[aircraft_id]:
            if operation_id not in completion_time:
                continue
            if completion_time[operation_id] > launch_start + EPS:
                fail(
                    "PRELAUNCH_COMPLETION",
                    aircraft_id,
                    f"launch began before required operation {operation_id} completed",
                )

    checks = {
        "activity_completion_evidence": not any(item.category.startswith("ACTIVITY") for item in issues),
        "required_operations_exactly_once": not any(item.category in {"REQUIRED_OPERATION", "OPERATION_COUNT", "INPUT_STATE"} for item in issues),
        "operation_contracts": not any(
            item.category == "OPERATION_CONTRACT" for item in issues
        ),
        "predecessors": not any(item.category == "PREDECESSOR" for item in issues),
        "mutex": not any(
            item.category in {"MUTEX", "AIRCRAFT_CAPACITY"}
            for item in issues
        ),
        "site_residency_and_capacity": not any(item.category.startswith("SITE") for item in issues),
        "resource_instances_and_capacity": not any(item.category.startswith("RESOURCE") for item in issues),
        "vehicle_chain_and_capacity": not any(item.category.startswith("VEHICLE") for item in issues),
        "movement_route_contracts": not any(
            item.category == "MOVEMENT_CONTRACT" for item in issues
        ),
        "state_transitions_and_launch_conditions": not any(item.category.startswith("STATE") for item in issues),
        "stage_gates_and_orders": not any(
            item.category.endswith("GATE")
            or item.category.endswith("ORDER")
            or item.category
            in {
                "BATCH_LAUNCH_BARRIER",
                "PRELAUNCH_COMPLETION",
                "ARRIVAL_TIME",
                "ARRIVAL_INTERVAL",
            }
            for item in issues
        ),
    }
    return {
        "status": "PASS" if not issues else "FAIL",
        "checks": checks,
        "issues": [item.as_dict() for item in issues],
        "evidence": {
            "completed_activity_count": len(completed),
            "task_interval_count": len(tasks),
            "resource_interval_count": len(resource_rows),
            "tow_subphase_count": len(tow_rows),
            "state_transition_count": len(transition_rows),
        },
    }


__all__ = ["BusinessAuditIssue", "audit_four_stage_business"]
