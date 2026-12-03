"""Export one independently certified static plan in the original JSON schema."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence


_TASK_FIELDS = {
    "taskID", "taskType", "trigger", "statue", "TODotime", "resourceID",
    "auxResourceID", "startTime", "endTime", "jPeriod", "parameter",
}
_TRANSFER_KINDS = {"relocate", "relocate_step"}
_REQUIRED_AUDITS = (
    "static_schedule_audit",
    "physical_constraints_audit",
    "static_job_audit",
    "ground_engine_audit",
    "rear_clearance_audit",
)


@dataclass(frozen=True)
class LayoutProjection:
    layout_id: str
    name: str
    layout_type: int
    time_min: float
    advance_movements: tuple[str, ...] = ()
    preparation_aircraft: tuple[str, ...] = ()


def _stamp(origin: datetime, minutes: float) -> str:
    value = origin + timedelta(minutes=float(minutes))
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _slot_id(node_id: str) -> str:
    if not isinstance(node_id, str) or not node_id.startswith("slot:"):
        raise ValueError(f"movement endpoint is not a slot: {node_id!r}")
    return node_id.removeprefix("slot:")


def _pose_value(pose: Any) -> dict[str, float]:
    return {
        "x": float(pose.x),
        "y": float(pose.y),
        "angle": float(pose.heading_deg) % 360.0,
    }


def _heading_difference(left: float, right: float) -> float:
    return abs((float(left) - float(right) + 180.0) % 360.0 - 180.0)


def _certified_plan(report: Any) -> Any:
    plan = getattr(report, "plan", None)
    if (
        plan is None
        or not plan.valid
        or plan.diagnostic_only
        or getattr(report, "failure", None) is not None
    ):
        raise ValueError("original-interface export requires a valid, non-diagnostic plan")
    audit = getattr(report, "audit", None)
    if audit is None or not audit.ok:
        raise ValueError("original-interface export requires a passing frame audit")
    clearance = getattr(report, "clearance", None)
    if clearance is None or tuple(clearance.violations):
        raise ValueError("original-interface export requires clearance without violations")
    execution = getattr(report, "execution", None)
    if not isinstance(execution, Mapping) or execution.get("status") != "passed":
        raise ValueError("original-interface export requires execution status 'passed'")
    if plan.wing_tasks:
        raise ValueError("wing-task layout projection is not supported by this exporter")
    for key in _REQUIRED_AUDITS:
        value = plan.batch_context.get(key)
        if not isinstance(value, Mapping) or value.get("status") != "PASS":
            raise ValueError(f"original-interface export requires {key}=PASS")
    return plan


def _template_parts(template: Mapping[str, Any]) -> tuple[dict[str, dict], set[str]]:
    batches = template.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("template must contain a batch with layouts")
    layouts = batches[0].get("layouts")
    if not isinstance(layouts, list) or not layouts:
        raise ValueError("template must contain layouts")
    aircraft_templates: dict[str, dict] = {}
    task_fields: set[str] | None = None
    for layout in layouts:
        for aircraft in layout.get("aircrafts", ()):
            aircraft_templates[str(aircraft["sid"])] = copy.deepcopy(aircraft)
            tasks = aircraft.get("tasks")
            if isinstance(tasks, list) and tasks and task_fields is None:
                task_fields = set(tasks[0])
    if task_fields != _TASK_FIELDS:
        raise ValueError("template task fields do not match the supported original interface")
    return aircraft_templates, task_fields


def _add_special_jobs(document: dict) -> None:
    jobs = document["baseData"]["job"]
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("template baseData.job is empty")
    expected_fields = set(jobs[0])
    type_names = sorted({str(item["stype"]) for item in document["baseData"]["aircraft"]})
    definitions = (
        {
            "id": "W_FOLD", "sname": "折叠机翼", "mtime": 0.5,
            "vneedResTypes": [], "vpreJobs": [], "vmutexJobs": [],
            "vjzjTypes": type_names, "bifOccupy": False, "jPeriod": 1,
            "engineOn": False, "engineOff": False, "needelec": False,
        },
        {
            "id": "W_UNFOLD", "sname": "展开机翼", "mtime": 0.5,
            "vneedResTypes": [], "vpreJobs": [], "vmutexJobs": [],
            "vjzjTypes": type_names, "bifOccupy": False, "jPeriod": 1,
            "engineOn": False, "engineOff": False, "needelec": False,
        },
        {
            "id": "TAXI_TO_TAKEOFF", "sname": "滑出至起飞位", "mtime": 1.0,
            "vneedResTypes": ["R_TO"], "vpreJobs": [], "vmutexJobs": [],
            "vjzjTypes": type_names, "bifOccupy": False, "jPeriod": 2,
            "engineOn": True, "engineOff": False, "needelec": False,
        },
    )
    if any(set(item) != expected_fields for item in definitions):
        raise ValueError("template job fields do not match the supported original interface")
    replacements = {item["id"]: item for item in definitions}
    result = [replacements.pop(item["id"], copy.deepcopy(item)) for item in jobs]
    result.extend(replacements.values())
    document["baseData"]["job"] = result


def _task(row: Mapping[str, Any], origin: datetime, emitted: set[str]) -> dict:
    if "resourceIDs" not in row:
        raise ValueError(f"{row.get('taskID')}: certified resource evidence is missing")
    resources = list(row.get("resourceIDs", ()))
    if len(resources) > 2:
        raise ValueError(f"{row.get('taskID')}: more than two resource instances cannot be exported")
    task_id = str(row["taskID"])
    return {
        "taskID": task_id,
        "taskType": str(row["taskType"]),
        "trigger": [str(item) for item in row.get("trigger", ()) if str(item) in emitted],
        "statue": "0",
        "TODotime": "",
        "resourceID": "" if not resources else str(resources[0]),
        "auxResourceID": "" if len(resources) < 2 else str(resources[1]),
        "startTime": _stamp(origin, row["startMin"]),
        "endTime": _stamp(origin, row["endMin"]),
        "jPeriod": "飞行前准备阶段",
        "parameter": str(row.get("parameter", "")),
    }


def _takeoff_tasks(
    scheme_id: str,
    aircraft_id: str,
    launch_row: Mapping[str, Any],
    movement: Any,
    schedule: Any,
    origin: datetime,
    emitted: set[str],
    previous_launch_id: str | None,
) -> tuple[list[dict], str]:
    if "resourceIDs" not in launch_row:
        raise ValueError(f"{launch_row.get('taskID')}: certified resource evidence is missing")
    resources = list(launch_row.get("resourceIDs", ()))
    if len(resources) > 2:
        raise ValueError(f"{launch_row.get('taskID')}: more than two resource instances cannot be exported")
    if schedule.launch_start_min is None or schedule.launch_end_min is None:
        raise ValueError(f"{aircraft_id}: launch schedule is incomplete")
    taxi_id = f"{scheme_id}:{aircraft_id}:TAXI_TO_TAKEOFF"
    launch_id = f"{scheme_id}:{aircraft_id}:LAUNCH"
    triggers = [str(item) for item in launch_row.get("trigger", ()) if str(item) in emitted]
    if previous_launch_id is not None:
        triggers.append(previous_launch_id)
    taxi = {
        "taskID": taxi_id,
        "taskType": "滑出至起飞位",
        "trigger": triggers,
        "statue": "0",
        "TODotime": "",
        "resourceID": "" if not resources else str(resources[0]),
        "auxResourceID": "" if len(resources) < 2 else str(resources[1]),
        "startTime": _stamp(origin, movement.start_min),
        "endTime": _stamp(origin, movement.end_min),
        "jPeriod": "起飞阶段",
        "parameter": "",
    }
    launch = {
        "taskID": launch_id,
        "taskType": str(launch_row["taskType"]),
        "trigger": [
            *(str(item) for item in launch_row.get("trigger", ()) if str(item) in emitted),
            taxi_id,
        ],
        "statue": "0",
        "TODotime": "",
        "resourceID": "" if not resources else str(resources[0]),
        "auxResourceID": "" if len(resources) < 2 else str(resources[1]),
        "startTime": _stamp(origin, schedule.launch_start_min),
        "endTime": _stamp(origin, schedule.launch_end_min),
        "jPeriod": "起飞阶段",
        "parameter": str(launch_row.get("parameter", "")),
    }
    return [taxi, launch], launch_id


def _projection_sequence(projection: Sequence[LayoutProjection]) -> tuple[LayoutProjection, ...]:
    values = tuple(projection)
    if len(values) < 3 or [item.layout_type for item in values] != [2, *([0] * (len(values) - 2)), 1]:
        raise ValueError("projection must be one recovery layout, support layout(s), then one prelaunch layout")
    if values[0].advance_movements:
        raise ValueError("the recovery layout cannot advance relocation movements")
    if len({item.layout_id for item in values}) != len(values):
        raise ValueError("layout projection IDs must be unique")
    previous = -math.inf
    for item in values:
        if not item.layout_id or not item.name or len(item.layout_id.encode("utf-8")) > 32:
            raise ValueError("layout projection requires a nonempty ID/name and a 32-byte ID")
        if not math.isfinite(item.time_min) or item.time_min < previous:
            raise ValueError("layout projection times must be finite and nondecreasing")
        previous = item.time_min
    return values


def build_original_interface_plan(
    report: Any,
    template: Mapping[str, Any],
    projection: Sequence[LayoutProjection],
    *,
    scheme_id: str,
    calendar_origin: datetime,
) -> dict:
    """Build an original-interface document from a fully certified report."""

    plan = _certified_plan(report)
    projections = _projection_sequence(projection)
    if not isinstance(scheme_id, str) or not scheme_id or len(scheme_id.encode("utf-8")) > 32:
        raise ValueError("scheme_id must be nonempty and at most 32 UTF-8 bytes")
    if not isinstance(calendar_origin, datetime):
        raise ValueError("calendar_origin must be a datetime")
    aircraft_templates, _ = _template_parts(template)
    schedules = plan.schedule.schedules
    aircraft_ids = tuple(sorted(schedules))
    if set(aircraft_ids) != {aircraft.id for aircraft in report.scenario.fleet}:
        raise ValueError("certified schedule and scenario aircraft differ")
    missing_templates = set(aircraft_ids) - set(aircraft_templates)
    if missing_templates:
        raise ValueError(f"template is missing aircraft {sorted(missing_templates)}")

    context = plan.batch_context
    initial_slots = dict(context.get("initial_slots", {}))
    positions = dict(initial_slots)
    poses = {
        aircraft_id: report.scenario.slot_by_id[site_id].pose
        for aircraft_id, site_id in initial_slots.items()
    }
    recovery = sorted(
        (movement for movement in plan.movements.values() if movement.kind == "recovery"),
        key=lambda movement: (movement.start_min, movement.aircraft_id),
    )
    recovery_order: dict[str, int] = {}
    for index, movement in enumerate(recovery, start=1):
        aircraft_id = movement.aircraft_id
        if aircraft_id in positions or not movement.poses:
            raise ValueError(f"{aircraft_id}: invalid recovery movement")
        positions[aircraft_id] = _slot_id(movement.node_ids[-1])
        poses[aircraft_id] = movement.poses[-1]
        recovery_order[aircraft_id] = index
    if set(positions) != set(aircraft_ids):
        raise ValueError("initial slots plus recovery movements do not place every aircraft")

    all_transfer_keys = {
        key for key, movement in plan.movements.items() if movement.kind in _TRANSFER_KINDS
    }
    supplied_transfer_keys = [
        key for item in projections for key in item.advance_movements
    ]
    if len(supplied_transfer_keys) != len(set(supplied_transfer_keys)):
        raise ValueError("a relocation movement appears in more than one layout projection")
    if set(supplied_transfer_keys) != all_transfer_keys:
        missing = sorted(all_transfer_keys - set(supplied_transfer_keys))
        extra = sorted(set(supplied_transfer_keys) - all_transfer_keys)
        raise ValueError(f"layout projection relocation coverage differs: missing={missing}, extra={extra}")

    task_audit = context["static_job_audit"]
    task_instances = list(task_audit.get("task_instances", ()))
    task_ids = [str(item.get("taskID")) for item in task_instances]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("static job audit contains duplicate task identities")
    preparation_rows = [item for item in task_instances if not item.get("isLaunch")]
    launch_rows = [item for item in task_instances if item.get("isLaunch")]
    emitted_preparation_ids = {str(item["taskID"]) for item in preparation_rows}
    preparation_by_aircraft: dict[str, list[Mapping[str, Any]]] = {}
    for row in preparation_rows:
        preparation_by_aircraft.setdefault(str(row["aircraftID"]), []).append(row)

    launch_order = tuple(context.get("launch_order", ()))
    launch_by_aircraft = {str(item["aircraftID"]): item for item in launch_rows}
    if len(launch_by_aircraft) != len(launch_rows) or set(launch_order) != set(launch_by_aircraft):
        raise ValueError("launch order and audited launch instances differ")
    launch_movements: dict[str, Any] = {}
    for movement in plan.movements.values():
        if movement.kind == "launch":
            if movement.aircraft_id in launch_movements:
                raise ValueError(f"{movement.aircraft_id}: multiple launch movements")
            launch_movements[movement.aircraft_id] = movement
    if set(launch_movements) != set(launch_order):
        raise ValueError("launch order and launch movements differ")

    snapshots: list[tuple[dict[str, str], dict[str, Any]]] = []
    movement_groups: list[list[Any]] = []
    used_preparation_ids: set[str] = set()
    preparation_tasks: list[dict[str, list[dict]]] = []
    for item in projections:
        group = sorted(
            (plan.movements[key] for key in item.advance_movements),
            key=lambda movement: (movement.start_min, movement.aircraft_id),
        )
        moved_aircraft: set[str] = set()
        for movement in group:
            if movement.end_min > item.time_min + 1e-9 or not movement.poses:
                raise ValueError(f"{movement.aircraft_id}: movement ends after projected layout time")
            aircraft_id = movement.aircraft_id
            start_slot = _slot_id(movement.node_ids[0])
            end_slot = _slot_id(movement.node_ids[-1])
            if positions.get(aircraft_id) != start_slot:
                raise ValueError(f"{aircraft_id}: projected relocation does not start at its current site")
            positions[aircraft_id] = end_slot
            poses[aircraft_id] = movement.poses[-1]
            if start_slot != end_slot:
                if aircraft_id in moved_aircraft:
                    raise ValueError(f"{aircraft_id}: one layout transition moves the aircraft more than once")
                moved_aircraft.add(aircraft_id)
        snapshots.append((dict(positions), dict(poses)))
        movement_groups.append(group)
        tasks_for_layout: dict[str, list[dict]] = {}
        if item.layout_type == 1 and item.preparation_aircraft:
            raise ValueError("the prelaunch layout cannot contain preparation tasks")
        for aircraft_id in item.preparation_aircraft:
            rows = preparation_by_aircraft.get(aircraft_id, ())
            if not rows:
                raise ValueError(f"{aircraft_id}: no audited preparation tasks for projected layout")
            converted = []
            for row in sorted(rows, key=lambda value: (value["startMin"], value["taskID"])):
                task_id = str(row["taskID"])
                if task_id in used_preparation_ids:
                    raise ValueError(f"{task_id}: preparation task projected more than once")
                if str(row.get("siteID")) != positions[aircraft_id]:
                    raise ValueError(f"{task_id}: task site differs from the projected aircraft site")
                converted.append(_task(row, calendar_origin, emitted_preparation_ids))
                used_preparation_ids.add(task_id)
            tasks_for_layout[aircraft_id] = converted
        preparation_tasks.append(tasks_for_layout)
    if used_preparation_ids != emitted_preparation_ids:
        missing = sorted(emitted_preparation_ids - used_preparation_ids)
        raise ValueError(f"preparation task projection is incomplete: {missing}")

    final_takeoff_tasks: dict[str, list[dict]] = {}
    previous_launch_id = None
    for aircraft_id in launch_order:
        final_takeoff_tasks[aircraft_id], previous_launch_id = _takeoff_tasks(
            scheme_id,
            aircraft_id,
            launch_by_aircraft[aircraft_id],
            launch_movements[aircraft_id],
            schedules[aircraft_id],
            calendar_origin,
            emitted_preparation_ids,
            previous_launch_id,
        )

    initial_wings = context.get("initial_wings", {})
    if not isinstance(initial_wings, Mapping) or set(initial_wings) != set(aircraft_ids):
        raise ValueError("certified initial wing states must cover every aircraft")
    wing_names = {"folded": "折叠", "unfolded": "展开"}
    layouts = []
    for index, item in enumerate(projections):
        snapshot_positions, snapshot_poses = snapshots[index]
        next_moves = movement_groups[index + 1] if index + 1 < len(projections) else []
        post_order = {
            movement.aircraft_id: order
            for order, movement in enumerate(
                (movement for movement in next_moves
                 if _slot_id(movement.node_ids[0]) != _slot_id(movement.node_ids[-1])),
                start=1,
            )
        }
        if item.layout_type == 1:
            post_order = {aircraft_id: order for order, aircraft_id in enumerate(launch_order, start=1)}
        aircraft_order = (
            (*launch_order, *(aircraft_id for aircraft_id in aircraft_ids if aircraft_id not in launch_order))
            if item.layout_type == 1 else aircraft_ids
        )
        aircrafts = []
        for aircraft_id in aircraft_order:
            aircraft = copy.deepcopy(aircraft_templates[aircraft_id])
            site_id = snapshot_positions[aircraft_id]
            pose = snapshot_poses[aircraft_id]
            reference_pose = report.scenario.slot_by_id[site_id].pose
            free_point = (
                abs(pose.x - reference_pose.x) > 1e-5
                or abs(pose.y - reference_pose.y) > 1e-5
                or _heading_difference(pose.heading_deg, reference_pose.heading_deg) > 1e-5
            )
            wing = initial_wings[aircraft_id]
            if wing in wing_names:
                aircraft["ewingStatus"] = wing_names[wing]
            elif wing not in {"折叠", "展开"}:
                raise ValueError(f"{aircraft_id}: unsupported wing state {wing!r}")
            row = schedules[aircraft_id]
            aircraft.update(
                scurSite=site_id,
                pointType=2 if free_point else 1,
                location=_pose_value(pose) if free_point else None,
                tasks=(
                    final_takeoff_tasks.get(aircraft_id, [])
                    if item.layout_type == 1
                    else preparation_tasks[index].get(aircraft_id, [])
                ),
                preOrder=recovery_order.get(aircraft_id, 0) if item.layout_type == 2 else 0,
                postOrder=post_order.get(aircraft_id, 0),
                flightSite=(row.runway_id or "") if item.layout_type == 1 and aircraft_id in launch_order else "",
                takeoffTime=(
                    _stamp(calendar_origin, row.launch_start_min)
                    if item.layout_type == 1 and aircraft_id in launch_order else ""
                ),
                landingTime=(
                    _stamp(calendar_origin, row.recovery_start_min)
                    if item.layout_type == 2 and aircraft_id in recovery_order else ""
                ),
            )
            aircrafts.append(aircraft)
        layout = copy.deepcopy(template["batches"][0]["layouts"][0])
        layout.update(
            layoutID=item.layout_id,
            name=item.name,
            init=index == 0,
            type=item.layout_type,
            time=_stamp(calendar_origin, item.time_min),
            order=index + 1,
            aircrafts=aircrafts,
        )
        layouts.append(layout)

    terminal_slots = (
        context.get("static_schedule_v1", {}).get("terminal_slots")
        or context.get("static_schedule_v1", {}).get("final_slots")
    )
    if not isinstance(terminal_slots, Mapping) or dict(terminal_slots) != snapshots[-1][0]:
        raise ValueError("final projected layout differs from the certified terminal slots")
    terminal_headings = context.get("static_schedule_v1", {}).get("terminal_headings", {})
    if not isinstance(terminal_headings, Mapping) or set(terminal_headings) - set(aircraft_ids):
        raise ValueError("certified terminal headings reference unknown aircraft")
    for aircraft_id, heading in terminal_headings.items():
        if _heading_difference(snapshots[-1][1][aircraft_id].heading_deg, heading) > 1e-5:
            raise ValueError(f"{aircraft_id}: final projected heading differs from certification")

    document = copy.deepcopy(dict(template))
    document["schemeID"] = scheme_id
    document["sceStartTime"] = _stamp(calendar_origin, 0.0)
    document["sceEndTime"] = _stamp(calendar_origin, plan.makespan_min)
    document["curTime"] = _stamp(calendar_origin, projections[0].time_min)
    batch = copy.deepcopy(template["batches"][0])
    batch["layouts"] = layouts
    document["batches"] = [batch]
    _add_special_jobs(document)
    validate_original_interface_plan(template, document)
    return document


def validate_original_interface_plan(template: Mapping[str, Any], document: Mapping[str, Any]) -> None:
    """Validate exact original-interface fields and cross-layout semantics."""

    if set(document) != set(template) or set(document["baseData"]) != set(template["baseData"]):
        raise ValueError("top-level or baseData fields differ from the template")
    if len(str(document["schemeID"]).encode("utf-8")) > 32:
        raise ValueError("schemeID exceeds the 32-byte interface limit")
    scene_start = datetime.fromisoformat(document["sceStartTime"])
    scene_end = datetime.fromisoformat(document["sceEndTime"])
    current_time = datetime.fromisoformat(document["curTime"])
    if not scene_start <= current_time <= scene_end:
        raise ValueError("curTime is outside the scenario interval")
    if len(document["batches"]) != 1 or set(document["batches"][0]) != set(template["batches"][0]):
        raise ValueError("batch fields differ from the template")
    template_layouts = template["batches"][0]["layouts"]
    expected_layout = set(template_layouts[0])
    sample_aircraft = template_layouts[0]["aircrafts"][0]
    expected_aircraft = set(sample_aircraft)
    sample_task = next(
        task for layout in template_layouts for aircraft in layout["aircrafts"]
        for task in aircraft["tasks"] if isinstance(aircraft["tasks"], list)
    )
    expected_task = set(sample_task)
    layouts = document["batches"][0]["layouts"]
    types = [layout["type"] for layout in layouts]
    if len(layouts) < 3 or types != [2, *([0] * (len(layouts) - 2)), 1]:
        raise ValueError("layouts must be recovery, support layout(s), then prelaunch")
    if [layout["order"] for layout in layouts] != list(range(1, len(layouts) + 1)):
        raise ValueError("layout order must be a continuous natural sequence")
    if not layouts[0]["init"] or any(layout["init"] for layout in layouts[1:]):
        raise ValueError("only the first layout may have init=true")
    valid_sites = {item["ssitesID"] for item in document["baseData"]["cursite"]}
    valid_task_types = {item["sname"] for item in document["baseData"]["job"]}
    expected_ids: set[str] | None = None
    all_task_ids: set[str] = set()
    previous_layout_time = scene_start
    for index, layout in enumerate(layouts):
        if set(layout) != expected_layout or len(str(layout["layoutID"]).encode("utf-8")) > 32:
            raise ValueError(f"{layout.get('layoutID')}: layout fields or ID are invalid")
        layout_time = datetime.fromisoformat(layout["time"])
        if not previous_layout_time <= layout_time <= scene_end:
            raise ValueError(f"{layout['layoutID']}: layout time is outside the scenario sequence")
        previous_layout_time = layout_time
        aircrafts = layout["aircrafts"]
        ids = [aircraft["sid"] for aircraft in aircrafts]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{layout['layoutID']}: duplicate aircraft")
        if expected_ids is None:
            expected_ids = set(ids)
        elif set(ids) != expected_ids:
            raise ValueError(f"{layout['layoutID']}: aircraft set differs across layouts")
        sites = [aircraft["scurSite"] for aircraft in aircrafts]
        if len(sites) != len(set(sites)) or set(sites) - valid_sites:
            raise ValueError(f"{layout['layoutID']}: occupied sites are invalid or duplicated")
        for aircraft in aircrafts:
            if set(aircraft) != expected_aircraft:
                raise ValueError(f"{aircraft.get('sid')}: aircraft fields differ from the template")
            location = aircraft["location"]
            if aircraft["pointType"] == 1:
                if location is not None:
                    raise ValueError(f"{aircraft['sid']}: pointType=1 requires location=null")
            elif aircraft["pointType"] == 2:
                if (not isinstance(location, Mapping) or set(location) != {"x", "y", "angle"}
                        or any(not isinstance(location[key], (int, float)) for key in location)):
                    raise ValueError(f"{aircraft['sid']}: pointType=2 requires x/y/angle")
            else:
                raise ValueError(f"{aircraft['sid']}: unsupported pointType")
            if layout["type"] == 2:
                if bool(aircraft["preOrder"]) != bool(aircraft["landingTime"]):
                    raise ValueError(f"{aircraft['sid']}: preOrder and landingTime differ")
                if aircraft["landingTime"]:
                    landing = datetime.fromisoformat(aircraft["landingTime"])
                    if not scene_start <= landing <= scene_end:
                        raise ValueError(f"{aircraft['sid']}: landingTime is outside the scenario interval")
            elif aircraft["preOrder"] or aircraft["landingTime"]:
                raise ValueError(f"{aircraft['sid']}: recovery fields appear outside the recovery layout")
            if layout["type"] == 1:
                if bool(aircraft["flightSite"]) != bool(aircraft["takeoffTime"]):
                    raise ValueError(f"{aircraft['sid']}: flightSite and takeoffTime differ")
                if aircraft["takeoffTime"]:
                    takeoff = datetime.fromisoformat(aircraft["takeoffTime"])
                    if not scene_start <= takeoff <= scene_end:
                        raise ValueError(f"{aircraft['sid']}: takeoffTime is outside the scenario interval")
            elif aircraft["flightSite"] or aircraft["takeoffTime"]:
                raise ValueError(f"{aircraft['sid']}: takeoff fields appear outside the prelaunch layout")
            if not isinstance(aircraft["tasks"], list):
                raise ValueError(f"{aircraft['sid']}: tasks must be an array")
            for task in aircraft["tasks"]:
                if set(task) != expected_task or task["taskID"] in all_task_ids:
                    raise ValueError(f"{task.get('taskID')}: task fields or identity are invalid")
                if task["taskType"] not in valid_task_types or task["statue"] not in {"0", "1"}:
                    raise ValueError(f"{task['taskID']}: task type or status is invalid")
                if task["statue"] == "1" and not task["TODotime"]:
                    raise ValueError(f"{task['taskID']}: active task has no TODotime")
                if task["TODotime"]:
                    datetime.fromisoformat(task["TODotime"])
                start = datetime.fromisoformat(task["startTime"])
                end = datetime.fromisoformat(task["endTime"])
                if not scene_start <= start <= end <= scene_end:
                    raise ValueError(f"{task['taskID']}: task interval is outside the scenario")
                expected_period = "起飞阶段" if layout["type"] == 1 else "飞行前准备阶段"
                if task["jPeriod"] != expected_period:
                    raise ValueError(f"{task['taskID']}: task appears in the wrong layout type")
                all_task_ids.add(task["taskID"])
        pre = sorted(aircraft["preOrder"] for aircraft in aircrafts if aircraft["preOrder"])
        post = sorted(aircraft["postOrder"] for aircraft in aircrafts if aircraft["postOrder"])
        if pre and pre != list(range(1, len(pre) + 1)):
            raise ValueError(f"{layout['layoutID']}: preOrder is not continuous")
        if post and post != list(range(1, len(post) + 1)):
            raise ValueError(f"{layout['layoutID']}: postOrder is not continuous")
        if index + 1 < len(layouts):
            next_sites = {aircraft["sid"]: aircraft["scurSite"] for aircraft in layouts[index + 1]["aircrafts"]}
            for aircraft in aircrafts:
                if bool(aircraft["postOrder"]) != (aircraft["scurSite"] != next_sites[aircraft["sid"]]):
                    raise ValueError(f"{layout['layoutID']}/{aircraft['sid']}: postOrder differs from site change")
        else:
            launchers = [aircraft for aircraft in aircrafts if aircraft["flightSite"]]
            if any(bool(aircraft["postOrder"]) != bool(aircraft["flightSite"]) for aircraft in aircrafts):
                raise ValueError("prelaunch postOrder must enumerate launchers")
            if post != list(range(1, len(launchers) + 1)):
                raise ValueError("prelaunch postOrder is not the continuous launch order")
    for layout in layouts:
        for aircraft in layout["aircrafts"]:
            for task in aircraft["tasks"]:
                unknown = set(task["trigger"]) - all_task_ids
                if unknown:
                    raise ValueError(f"{task['taskID']}: unknown triggers {sorted(unknown)}")


def write_original_interface_plan(
    report: Any,
    template: Mapping[str, Any],
    projection: Sequence[LayoutProjection],
    output: str | Path,
    *,
    scheme_id: str,
    calendar_origin: datetime,
) -> Path:
    document = build_original_interface_plan(
        report,
        template,
        projection,
        scheme_id=scheme_id,
        calendar_origin=calendar_origin,
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
