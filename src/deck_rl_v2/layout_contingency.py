"""Replay-state exchange and conservative, instance-aware layout recommendations.

The recommendation is deliberately separate from a MissionPlan.  It preserves
the replay prefix, checks real aircraft paths, and reserves concrete resources;
an aircraft recommendation is not a certificate for tractor coupling/egress.
All numeric times are minutes from the original simulation origin.
"""
from __future__ import annotations

import copy
import json
import math
import time
from bisect import bisect_left
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from shapely.geometry import Polygon

from deck_rl.domain import Pose
from .geometry import aircraft_polygon, collision_form_for_state
from .allocator import _earliest_instance_start
from .layout_input import LayoutInputError, _absolute_minutes, compile_layout_input
from .mission import PlannedMovement
from .parking_heading import allowed as parking_pose_allowed, policy as parking_heading_policy
from .path_network import PathResult, build_takeoff_track, build_taxi_network, build_tow_network
from .simulator import DeckSimulatorV2, _MovementTrack, _cumulative_distances, _fraction

OBJECTIVES = ("min_changes", "min_makespan", "min_transport")
EPS = 1e-7
PARKED_STATES = {"parked", "support", "folding", "unfolding"}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise LayoutInputError(f"{label}: expected a finite nonnegative number")
    return float(value)


def _ids(values, known, label):
    if not isinstance(values, (list, tuple)):
        raise LayoutInputError(f"{label}: expected an array")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip() or str(value) != str(value).strip():
            raise LayoutInputError(f"{label}: expected concrete nonempty entity IDs")
        result.append(str(value))
    if len(result) != len(set(result)):
        raise LayoutInputError(f"{label}: duplicate IDs")
    unknown = set(result) - set(known)
    if unknown:
        raise LayoutInputError(f"{label}: unknown entity IDs {sorted(unknown)}")
    return result


def _objectives(value):
    values = list(OBJECTIVES) if value is None else ([value] if isinstance(value, str) else value)
    if not isinstance(values, (list, tuple)) or not values or any(not isinstance(v, str) or v not in OBJECTIVES for v in values) or len(set(values)) != len(values):
        raise LayoutInputError(f"optimizationObjectives: expected an ordered subset of {OBJECTIVES}")
    return list(values)


def _pose(value):
    if not isinstance(value, dict):
        raise LayoutInputError("location: expected x/y/angle object")
    numbers = [value.get(k) for k in ("x", "y", "angle")]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in numbers):
        raise LayoutInputError("location: expected finite x/y/angle")
    return Pose(*numbers)


def _location(p):
    return {"x": p.x, "y": p.y, "angle": p.heading_deg}


def _stamp(payload, minutes):
    origin = payload.get("sceStartTime")
    if not origin:
        return ""
    try:
        return (datetime.fromisoformat(str(origin).replace("Z", "+00:00")) + timedelta(minutes=minutes)).isoformat(sep=" ")
    except ValueError as exc:
        raise LayoutInputError("sceStartTime: invalid timestamp") from exc


def _movement(move):
    return {"aircraftID": move.aircraft_id, "kind": move.kind,
            "startMin": move.start_min, "endMin": move.end_min,
            "lengthM": move.length_m, "poses": [[p.x, p.y, p.heading_deg] for p in move.poses],
            "runwayID": move.runway_id}


def _remaining_poses(move, now):
    distances = _cumulative_distances(move.poses)
    fraction = _fraction(now, move.start_min, move.end_min)
    track = _MovementTrack(move, distances, move.length_m)
    current = track.pose_at(fraction)
    next_index = bisect_left(distances, fraction * distances[-1])
    return [[p.x, p.y, p.heading_deg] for p in (current, *move.poses[next_index:])]


def _task_status(start, end, now):
    if end <= now:
        return "2"
    return "1" if start <= now else "0"


def _movement_key(move):
    return move["aircraftID"], move["kind"], move["startMin"], move["endMin"]


def _frozen_movements(snap, baseline, now):
    history = snap.get("frozenHistory")
    if not isinstance(history, dict) or not all(isinstance(history.get(key), list) for key in ("movements", "tasks")):
        raise LayoutInputError("snapshot.frozenHistory: movement and task records are required")
    movements = {}
    for move in history["movements"]:
        if not isinstance(move, dict) or move.get("aircraftID") not in baseline or not isinstance(move.get("kind"), str):
            raise LayoutInputError("snapshot.frozenHistory.movements: invalid movement identity")
        start = _number(move.get("startMin"), "frozenHistory.movements.startMin")
        end = _number(move.get("endMin"), "frozenHistory.movements.endMin")
        if start > end or start >= now or move.get("executedUntilMin") != min(now, end):
            raise LayoutInputError("snapshot.frozenHistory.movements: invalid execution boundary")
        key = _movement_key(move)
        if key in movements:
            raise LayoutInputError("snapshot.frozenHistory.movements: duplicate movement")
        movements[key] = move
    return movements


def _active_movements(current, frozen, now):
    aid = str(current["sid"])
    expected = {key for key in frozen if key[0] == aid and key[2] < now < key[3]}
    active = current.get("activeMovements", [])
    if not isinstance(active, list):
        raise LayoutInputError(f"{aid}.activeMovements: expected a list")
    checked = []
    seen = set()
    for move in active:
        label = f"{aid}.activeMovements"
        if not isinstance(move, dict) or move.get("aircraftID") != aid or not isinstance(move.get("kind"), str):
            raise LayoutInputError(f"{label}: invalid movement identity")
        start = _number(move.get("startMin"), f"{label}.startMin")
        end = _number(move.get("endMin"), f"{label}.endMin")
        key = _movement_key(move)
        if not start <= now < end or key in seen:
            raise LayoutInputError(f"{label}: invalid or duplicate active interval")
        if start < now:
            history = frozen.get(key)
            if history is None or {k: v for k, v in history.items() if k != "executedUntilMin"} != {
                k: v for k, v in move.items() if k != "remainingPoses"
            }:
                raise LayoutInputError(f"{label}: differs from frozen movement history")
        poses = move.get("poses")
        if not isinstance(poses, list) or not poses or any(
            not isinstance(p, list) or len(p) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in p)
            for p in poses
        ):
            raise LayoutInputError(f"{label}: invalid path pose")
        original = PlannedMovement(aid, move["kind"], start, end, tuple(Pose(*p) for p in poses),
                                   _number(move.get("lengthM"), f"{label}.lengthM"), ())
        remaining = _remaining_poses(original, now)
        actual = _pose(current["location"]) if current.get("location") is not None else None
        expected_pose = Pose(*remaining[0])
        if actual is None or math.hypot(actual.x-expected_pose.x, actual.y-expected_pose.y) > 1e-5 or abs(
            (actual.heading_deg-expected_pose.heading_deg+180)%360-180
        ) > 1e-5:
            raise LayoutInputError(f"{label}: path does not pass through current replay pose")
        checked.append({**move, "remainingPoses": remaining})
        seen.add(key)
    if not expected <= seen:
        raise LayoutInputError(f"{aid}.activeMovements: missing an ongoing frozen movement")
    return checked


def _validate_frozen_tasks(snap, all_tasks, now):
    expected = {tid: {**task, "executedUntilMin": min(now, task["endMin"])}
                for tid, task in all_tasks.items() if task["startMin"] < now}
    for record in snap["frozenHistory"]["tasks"]:
        tid = record.get("taskID") if isinstance(record, dict) else None
        if not isinstance(tid, str) or expected.pop(tid, None) != record:
            raise LayoutInputError("snapshot.frozenHistory.tasks: differs from the replay task records")
    if expected:
        raise LayoutInputError("snapshot.frozenHistory.tasks: missing an already started task")


def build_contingency_input(report, time_min, *, unavailable_resources=(), unavailable_sites=(), objectives=None):
    """Capture one authoritative replay frame without mutating the source plan."""
    plan = getattr(report, "plan", report)
    if hasattr(report, "feasible") and not report.feasible:
        raise LayoutInputError("snapshot requires an audited feasible replay report")
    if plan is None or not plan.valid or plan.diagnostic_only:
        raise LayoutInputError("snapshot requires a valid complete replay plan")
    now = _number(time_min, "time_min")
    if now > plan.makespan_min + EPS:
        raise LayoutInputError("time_min: exceeds replay end")
    scene = plan.scenario
    meta = scene.metadata.get("layout_input", {})
    source = meta.get("source_payload")
    if not source:
        raise LayoutInputError("saved replay has no original unified input; rerun a unified-input case first")
    payload = copy.deepcopy(source)
    base = payload["baseData"]
    resources = {str(r["id"]): r for k in ("fixres", "moveres") for r in base[k]}
    sites = {str(s["ssitesID"]): s for s in base["cursite"]}
    unavailable_resources = _ids(unavailable_resources, resources, "unAaliResID")
    unavailable_sites = _ids(unavailable_sites, sites, "unAaliSiteID")
    payload["unAaliResID"] = sorted(set(map(str, payload.get("unAaliResID", []))) | set(unavailable_resources))
    payload["unAaliSiteID"] = sorted(set(map(str, payload.get("unAaliSiteID", []))) | set(unavailable_sites))
    batch = next(b for b in payload["batches"] if str(b["batchID"]) == str(meta["batch_id"]))
    layout = next(l for l in batch["layouts"] if str(l["layoutID"]) == str(meta["layout_id"]))
    original_layout = copy.deepcopy(layout)
    from .basedata_audit import audit_support_jobs
    audited = audit_support_jobs(plan)
    if audited["status"] != "PASS":
        raise LayoutInputError("snapshot task/resource association audit failed: " + "; ".join(audited.get("issues", [])[:3]))
    jobs_by_aircraft = {}
    for item in audited["task_instances"]:
        jobs_by_aircraft.setdefault(item["aircraftID"], []).append(item)
    simulator = DeckSimulatorV2(plan)
    frame = simulator.frame_at(now)
    aircraft_states, history_tasks = [], []
    source_aircraft = {str(a["sid"]): a for a in layout["aircrafts"]}
    for aid, f in frame.aircraft.items():
        row = plan.schedule.schedules.get(aid)
        original = source_aircraft[aid]
        current = copy.deepcopy(original)
        location = None if f.x is None else {"x": f.x, "y": f.y, "angle": f.heading_deg}
        physical_site = next((s for s, p in sites.items() if location is not None and
                              math.hypot(p["location"]["x"]-f.x, p["location"]["y"]-f.y) < EPS and
                              abs((p["location"]["angle"]-f.heading_deg+180)%360-180) < EPS), "")
        frame_wings = collision_form_for_state(f.state, scene.collision_wings, wings=f.wings)
        current.update(pointType=0 if location is None else (1 if physical_site else 2),
                       scurSite=physical_site, location=location, ewingStatus=frame_wings,
                       replayState=f.state, postOrder=0)
        tasks = []
        for item in jobs_by_aircraft.get(aid, []):
            task = copy.deepcopy(item)
            start, end = item["startMin"], item["endMin"]
            status = _task_status(start, end, now)
            task.update(statue=status, TODotime=max(0., end-max(now, start)),
                        resourceID=(item["resourceIDs"][0] if item["resourceIDs"] else ""),
                        auxResourceID=(item["resourceIDs"][1] if len(item["resourceIDs"]) > 1 else ""),
                        ssitesID=item["siteID"], startTime=_stamp(payload, start), endTime=_stamp(payload, end))
            tasks.append(task)
            if start < now:
                history_tasks.append({**copy.deepcopy(task), "executedUntilMin": min(now, end)})
        current["tasks"] = tasks
        if row is not None:
            current.update(takeoffTime=_stamp(payload, row.launch_start_min) if row.launch_start_min is not None else "",
                           landingTime=_stamp(payload, row.recovery_start_min),
                           takeoffTimeMin=row.launch_start_min, landingTimeMin=row.recovery_start_min)
        source_aircraft[aid].update(current)
        active = []
        for move in plan.movements.values():
            if move.aircraft_id == aid and move.start_min <= now < move.end_min:
                active.append({**_movement(move), "remainingPoses": _remaining_poses(move, now)})
        aircraft_states.append({"sid": aid, "stype": original["stype"], "state": f.state,
                               "pointType": current["pointType"], "scurSite": physical_site,
                               "location": location, "ewingStatus": frame_wings,
                               "activeMovements": active, "tasks": copy.deepcopy(tasks)})
    resource_states = []
    from .mobile_dispatch import mobile_resource_states
    vehicles = mobile_resource_states(plan, now, simulator=simulator)
    for key in ("fixres", "moveres"):
        for resource in base[key]:
            rid = str(resource["id"])
            active_jobs = [t for a in aircraft_states for t in a["tasks"] if t["statue"] == "1" and rid in t["resourceIDs"]]
            state = vehicles.get(rid)
            location = (_location(state["pose"]) if state else
                        copy.deepcopy(sites[str(resource["cspos"])]["location"]) if key == "moveres" else resource.get("location"))
            resource_states.append({"id": rid, "type": str(resource["type"]), "kind": key,
                                    "location": location, "coverageSiteIDs": copy.deepcopy(resource.get("zwids", [])),
                                    "state": state["kind"] if state else ("busy" if active_jobs else "idle"),
                                    "aircraftID": state["aircraftID"] if state else (active_jobs[0]["aircraftID"] if active_jobs else None),
                                    "taskIDs": [j["taskID"] for j in active_jobs]})
    rows = plan.schedule.schedules
    launch_order = sorted((a.id for a in scene.fleet if a.launch_required), key=lambda aid: (rows[aid].launch_start_min, aid))
    recovery_order = [a.id for a in sorted(scene.fleet, key=lambda a: (a.recovery_order, a.id))]
    payload.update(curTime=_stamp(payload, now) or now, curTimeMin=now, optimizationObjectives=_objectives(objectives),
                   snapshot={"schema": "layout-replay-snapshot/1", "timeMin": now,
                             "batchID": str(batch["batchID"]), "layoutID": str(layout["layoutID"]),
                             "sourceLayout": original_layout, "aircraft": aircraft_states,
                             "resources": resource_states, "baselineSchedule": [asdict(r) for r in rows.values()],
                             "launchOrder": launch_order, "recoveryOrder": recovery_order,
                             "frozenHistory": {"movements": [{**_movement(m), "executedUntilMin": min(now, m.end_min)} for m in plan.movements.values() if m.start_min < now],
                                               "tasks": history_tasks},
                             "mobileTracks": copy.deepcopy(plan.mobile_tracks)})
    return payload


@dataclass
class ContingencyResult:
    output: dict
    report: object | None = None
    input_payload: dict | None = None

    @property
    def feasible(self):
        return bool(self.output.get("recommendation", {}).get("feasible"))

    def write(self, output_dir):
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {"input": folder / "layout-input.json", "output": folder / "layout-output.json", "planning_input": folder / "planning-input.json"}
        if self.input_payload is None:
            raise LayoutInputError("result has no source replay input to export")
        paths["input"].write_text(json.dumps(self.input_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        paths["output"].write_text(json.dumps(self.output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        paths["planning_input"].write_text(json.dumps(self.output.get("planningInput", {}), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return paths


def _path_clear(scene, craft, poses, obstacles, form, *, takeoff=False):
    """Conservative continuous enclosure of interpolated rigid silhouettes."""
    deck = Polygon(scene.deck_polygon).buffer(-scene.clearance_m*.5)
    island = Polygon(scene.island_polygon)
    reference_shape = aircraft_polygon(craft, Pose(0., 0., 0.), form=form)
    min_x, min_y, max_x, max_y = reference_shape.bounds
    center_x, center_y = (min_x+max_x)*.5, (min_y+max_y)*.5
    # Geometry rotates supplied silhouettes about their bounding-box centre;
    # retain a bound for both that pivot and the external pose reference.
    radius = max(max(math.hypot(x, y), math.hypot(x-center_x, y-center_y))
                 for x, y in reference_shape.exterior.coords)
    def clear(shape):
        return ((takeoff or deck.covers(shape)) and shape.distance(island) >= scene.clearance_m-EPS and
                all(shape.distance(o) >= scene.clearance_m-EPS for o in obstacles))
    if not poses:
        return False
    if not all(clear(aircraft_polygon(craft, p, form=form)) for p in poses):
        return False
    def segment(a, b, depth=0):
        turn = ((b.heading_deg-a.heading_deg+180)%360-180)
        bound = math.hypot(b.x-a.x, b.y-a.y) + radius*abs(math.radians(turn))
        if clear(aircraft_polygon(craft, a, form=form).buffer(bound)):
            return True
        if depth >= 12:
            return False
        m = Pose((a.x+b.x)/2, (a.y+b.y)/2, a.heading_deg+turn/2)
        return clear(aircraft_polygon(craft, m, form=form)) and segment(a, m, depth+1) and segment(m, b, depth+1)
    return all(segment(a, b) for a, b in zip(poses, poses[1:]))


class _NoRecommendation(Exception):
    pass


def recommend_layout(payload, *, time_limit_seconds=60.0, progress=None, baseline_report=None):
    """Recommend serial per-task execution sites, preserving the replay prefix.

    Search is bounded and greedy. Failure means no checked candidate was found,
    never a proof of global physical infeasibility. Targets and concrete task
    resources are hard constraints; objective order only ranks legal choices.
    An event-free snapshot with its audited replay is a control and keeps the
    original plan, including its future movements and resource bookings.
    """
    if isinstance(payload, (str, Path)):
        payload = json.loads(Path(payload).read_text(encoding="utf-8-sig"))
    payload = copy.deepcopy(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("snapshot"), dict):
        raise LayoutInputError("snapshot: an exported replay snapshot is required")
    snap = payload["snapshot"]
    if snap.get("schema") != "layout-replay-snapshot/1":
        raise LayoutInputError("snapshot.schema: unsupported snapshot")
    now = _number(snap.get("timeMin"), "snapshot.timeMin")
    expected_current = _stamp(payload, now) or now
    if payload.get("curTime") != expected_current or payload.get("curTimeMin", now) != now:
        raise LayoutInputError("curTime/curTimeMin must identify snapshot.timeMin using sceStartTime")
    budget = _number(time_limit_seconds, "time_limit_seconds")
    if budget <= 0:
        raise LayoutInputError("time_limit_seconds must be positive")
    objectives = _objectives(payload.get("optimizationObjectives"))
    if baseline_report is not None and payload.get("unAaliResID") == [] and payload.get("unAaliSiteID") == []:
        expected_snapshot = build_contingency_input(baseline_report, now, objectives=objectives)
        if payload != expected_snapshot:
            raise LayoutInputError("No-event control differs from the audited replay snapshot")
        metadata = baseline_report.plan.scenario.metadata
        archive = metadata.get("saved_replay", {})
        certified = bool(archive.get("full_basedata_execution_passed"))
        result = copy.deepcopy(payload)
        result.update(status="BASELINE_UNCHANGED",
                      reason="No contingency was injected. The audited replay remains the active plan.",
                      transportPlan=[], planningInput={}, executionCertified=certified,
                      baselineControl={"archiveDirectory": archive.get("run_dir"),
                                       "sourceSHA256": metadata["layout_input"].get("source_sha256"),
                                       "cutoffMin": now,
                                       "replayEndMin": baseline_report.plan.makespan_min},
                      recommendation={"feasible": True, "executionCertified": certified,
                                      "checks": {"frozenPrefix": "PASS", "baselineSnapshot": "PASS"}})
        return ContingencyResult(result, report=baseline_report, input_payload=payload)
    base = payload["baseData"]
    sites = {str(s["ssitesID"]): s for s in base["cursite"]}
    fixed = {str(r["id"]): r for r in base["fixres"]}
    mobile = {str(r["id"]): r for r in base["moveres"]}
    bad_res = set(_ids(payload.get("unAaliResID", []), set(fixed)|set(mobile), "unAaliResID"))
    bad_sites = set(_ids(payload.get("unAaliSiteID", []), sites, "unAaliSiteID"))
    # Compile the original recipe only. Current positions, progress, resource
    # positions and timing come exclusively from the exported current state.
    source = copy.deepcopy(payload)
    source["curTime"] = ""
    source["unAaliResID"], source["unAaliSiteID"] = [], []
    batch = next((b for b in source["batches"] if str(b["batchID"]) == str(snap["batchID"])), None)
    if batch is None:
        raise LayoutInputError("snapshot.batchID: missing selected batch")
    if batch.get("nextLayouts"):
        raise LayoutInputError("nextLayouts: nonempty subsequent-layout execution constraints are not implemented")
    if not isinstance(snap.get("sourceLayout"), dict):
        raise LayoutInputError("snapshot.sourceLayout: missing original recipe")
    source_layout = copy.deepcopy(snap["sourceLayout"])
    if str(source_layout.get("layoutID")) != str(snap.get("layoutID")):
        raise LayoutInputError("snapshot.sourceLayout.layoutID: differs from the selected layout")
    input_layout = next((l for l in batch["layouts"] if str(l["layoutID"]) == str(snap["layoutID"])), None)
    if input_layout is None:
        raise LayoutInputError("snapshot.layoutID: missing selected layout")
    layout_start = None
    if source_layout.get("time") not in (None, "", 0):
        layout_start = _absolute_minutes(source_layout["time"], payload, "snapshot.sourceLayout.time")
        if layout_start > now:
            raise LayoutInputError("snapshot.sourceLayout.time: future layout start is not supported")
    for field in ("name", "time"):
        if input_layout.get(field) != source_layout.get(field):
            raise LayoutInputError(f"snapshot.sourceLayout.{field}: differs from the selected layout")
    if layout_start is not None:
        # The compiler handles future constraints. A recorded start belongs
        # to the history and stays in the snapshot and the result.
        source_layout["time"] = ""
    batch["layouts"] = [source_layout]
    # Independent unselected batches are preserved in the output, never solved.
    scene = compile_layout_input(source, batch_id=snap["batchID"], layout_id=snap["sourceLayout"]["layoutID"])
    from .execution_input import prepare_execution_scenario
    scene = prepare_execution_scenario(scene)
    simulation = base.get("geometry", {}).get("simulation", {})
    mode = simulation.get("scheduling_mode", "two_phase")
    rolling = mode == "rolling_serial"
    states = {str(a["sid"]): a for a in snap["aircraft"]}
    expected = set(scene.aircraft_by_id) | set(scene.deck_by_id)
    if set(states) != expected or len(states) != len(snap["aircraft"]):
        raise LayoutInputError("snapshot.aircraft: aircraft set differs from original recipe")
    baseline = {r["aircraft_id"]: r for r in snap["baselineSchedule"]}
    if set(baseline) != set(scene.aircraft_by_id):
        raise LayoutInputError("snapshot.baselineSchedule: incomplete original schedule")
    frozen = _frozen_movements(snap, baseline, now)
    for order_key, ids in (("launchOrder", {a.id for a in scene.fleet if a.launch_required}), ("recoveryOrder", set(scene.aircraft_by_id))):
        order = snap.get(order_key)
        if not isinstance(order, list) or len(order) != len(set(order)) or set(order) != ids:
            raise LayoutInputError(f"snapshot.{order_key}: must contain each applicable aircraft exactly once")
    original_tasks = scene.metadata["layout_input"]["task_instances"]
    jobs = {str(j["id"]): j for j in base["job"]}
    all_tasks, active_movements = {}, {}
    moving_states = {"recovering", "landing_approach", "landing_roll", "relocating", "launch_taxi"}
    for aid, current in states.items():
        if current["stype"] != scene.type_name_for(aid):
            raise LayoutInputError(f"snapshot.aircraft[{aid}].stype: differs from original recipe")
        expected_tasks = {str(t["taskID"]): str(t["jobID"]) for t in original_tasks.get(aid, [])}
        source_tasks = {str(t["taskID"]): t for t in original_tasks.get(aid, [])}
        by_job = {str(t["jobID"]): str(t["taskID"]) for t in original_tasks.get(aid, [])}
        state = current.get("state")
        allowed_states = {"off_deck", "recovering", "landing_approach", "landing_roll", "parked",
                          "support", "folding", "unfolding", "relocating", "launch_taxi", "runway",
                          "takeoff_roll", "climb_out", "launching", "launched"}
        if state not in allowed_states:
            raise LayoutInputError(f"{aid}.state: unknown replay state")
        if aid in baseline:
            row = baseline[aid]
            inbound = now < row["recovery_start_min"]
            departed = row.get("launch_end_min") is not None and now >= row["launch_end_min"]
            if (state == "off_deck") != inbound or (state == "launched") != departed:
                raise LayoutInputError(f"{aid}.state: conflicts with recovery/departure time facts")
            if state == "launching" and not (row.get("launch_start_min") is not None and row["launch_start_min"] <= now < row["launch_end_min"]):
                raise LayoutInputError(f"{aid}.state: launching is outside its committed takeoff interval")
        elif state != "parked":
            raise LayoutInputError(f"{aid}.state: a static deck occupant must remain parked")
        unplaced = state in {"off_deck", "launched", "launching"}
        if current.get("location") is None and not unplaced:
            raise LayoutInputError(f"{aid}.location: an aircraft on deck requires its actual replay pose")
        if state in {"off_deck", "launched"} and current.get("location") is not None:
            raise LayoutInputError(f"{aid}.location: aircraft outside the deck must not have a deck position")
        if current.get("pointType") not in (0, 1, 2):
            raise LayoutInputError(f"{aid}.pointType: invalid current position")
        if current.get("location") is not None:
            pose = _pose(current["location"])
            if current["pointType"] == 1:
                sid = str(current.get("scurSite"))
                if sid not in sites:
                    raise LayoutInputError(f"{aid}.scurSite: unknown concrete site")
                declared = _pose(sites[sid]["location"])
                if math.hypot(pose.x-declared.x, pose.y-declared.y)>EPS or abs((pose.heading_deg-declared.heading_deg+180)%360-180)>EPS:
                    raise LayoutInputError(f"{aid}.location: conflicts with current site")
        elif current.get("pointType") != 0:
            raise LayoutInputError(f"{aid}.location: a positioned aircraft needs its current pose")
        active_movements[aid] = _active_movements(current, frozen, now)
        if bool(active_movements[aid]) != (state in moving_states):
            raise LayoutInputError(f"{aid}.activeMovements: conflicts with the current replay state")
        tasks = current.get("tasks", [])
        if len(tasks) != len(expected_tasks) or {str(t["taskID"]) for t in tasks} != set(expected_tasks):
            raise LayoutInputError(f"snapshot.aircraft[{aid}].tasks: missing/duplicate task instances")
        for t in tasks:
            tid = str(t["taskID"])
            if t.get("aircraftID") != aid or str(t["jobID"]) != expected_tasks[tid] or str(t.get("statue")) not in {"0", "1", "2"}:
                raise LayoutInputError(f"{aid}/{tid}: invalid job or progress state")
            _number(t.get("TODotime"), f"{aid}/{tid}.TODotime")
            _number(t.get("startMin"), f"{aid}/{tid}.startMin")
            _number(t.get("endMin"), f"{aid}/{tid}.endMin")
            jid = expected_tasks[tid]
            job = jobs[jid]
            launch = bool(job.get("bifOccupy"))
            row = baseline[aid]
            start = row["launch_start_min"] if launch else row["task_starts"].get(jid)
            end = row["launch_end_min"] if launch else row["task_ends"].get(jid)
            if start is None or end is None or abs(t["startMin"]-start)>EPS or abs(t["endMin"]-end)>EPS or abs(end-start-float(job["mtime"]))>1e-5:
                raise LayoutInputError(f"{aid}/{tid}: task times differ from baseline/original duration")
            expected_status = _task_status(start, end, now)
            remaining = max(0., end-max(now, start))
            if str(t["statue"]) != expected_status or abs(t["TODotime"]-remaining)>1e-5 or bool(t.get("isLaunch")) != launch:
                raise LayoutInputError(f"{aid}/{tid}: inconsistent execution status or remaining duration")
            for field, rules_field in (("trigger", "precedence"), ("mutexTaskIDs", "mutex")):
                mandatory = set(source_tasks[tid].get(field, []))
                mandatory.update(by_job[j] for j in getattr(scene.task_rules, rules_field).get(jid, ()) if j in by_job)
                if set(t.get(field, [])) != mandatory:
                    raise LayoutInputError(f"{aid}/{tid}.{field}: differs from original task constraints")
            resource_ids = t.get("resourceIDs", [])
            requirements = [str(v) for v in job.get("vneedResTypes", []) if v]
            site = str(t.get("ssitesID"))
            if site not in sites or len(resource_ids) != len(requirements) or len(set(resource_ids)) != len(resource_ids):
                raise LayoutInputError(f"{aid}/{tid}: inconsistent concrete resource bindings")
            if sorted(str(fixed.get(str(r), mobile.get(str(r), {})).get("type")) for r in resource_ids) != sorted(requirements):
                raise LayoutInputError(f"{aid}/{tid}: resource entity types do not match job requirements")
            if any(str(r) in fixed and site not in map(str, fixed[str(r)].get("zwids", [])) for r in resource_ids):
                raise LayoutInputError(f"{aid}/{tid}: resource does not cover baseline execution site")
            if tid in all_tasks:
                raise LayoutInputError(f"taskID: duplicate {tid}")
            all_tasks[tid] = copy.deepcopy(t)
    _validate_frozen_tasks(snap, all_tasks, now)
    if layout_start is not None and any(task["startMin"] < layout_start - EPS for task in all_tasks.values()):
        raise LayoutInputError("snapshot.sourceLayout.time: a task precedes the recorded layout start")
    result = copy.deepcopy(payload)
    result.update(status="SEARCH_FAILED", reason="", transportPlan=[], planningInput={}, executionCertified=False)
    recommendation = {"feasible": False, "executionCertified": False, "objectiveValues": {},
                      "checks": {}, "limitations": ["Bounded greedy search; no claim of global optimality.",
                       "Aircraft paths and concrete resource reservations are checked. Tractor empty travel, coupling, egress and continuous multi-vehicle clearance are not certified; this is a recommendation, not an executable MissionPlan."]}
    result["recommendation"] = recommendation
    started = time.monotonic()
    def emit(message):
        if progress:
            progress(message)
    def check_budget():
        if time.monotonic()-started > budget:
            raise _NoRecommendation("Search time budget exhausted; no complete checked recommendation")
    def check_horizon(end):
        if end > scene.max_time_min + EPS:
            raise _NoRecommendation(f"Recommended completion {end:.3f} exceeds explicit horizon {scene.max_time_min:.3f} min")
    positions, current_sites, wings = {}, {}, {}
    free_parking_heading = parking_heading_policy(scene).get("mode") == "free"
    omit_parked_tractors = mode in {"batch", "staged_batch"} and simulation.get("ignore_tractor_collision") is True
    ready = now
    preserved, interrupted = [], []
    interrupted_tasks = set()
    completed, end_times = set(), {}
    tasks_out = {aid: [] for aid in states}
    transport = []
    selected_resources = {}
    execution_poses = {}
    changed_aircraft = set()
    total_length = 0.
    clocks = []
    vehicle_positions = {}
    resource_states = snap.get("resources")
    if not isinstance(resource_states, list) or len(resource_states) != len(fixed)+len(mobile) or {str(r.get("id")) for r in resource_states} != set(fixed)|set(mobile):
        raise LayoutInputError("snapshot.resources: expected every concrete resource exactly once")
    for r in resource_states:
        rid = str(r["id"])
        declared = fixed.get(rid, mobile.get(rid))
        if str(r.get("type")) != str(declared["type"]):
            raise LayoutInputError(f"snapshot.resources[{rid}].type: differs from BaseData")
        if rid in mobile and str(declared["type"]) == "R015":
            vehicle_positions[rid] = _pose(r.get("location"))
    try:
        if now > scene.max_time_min + EPS:
            raise _NoRecommendation(f"Snapshot time {now:.3f} exceeds explicit horizon {scene.max_time_min:.3f} min")
        if mode in {"batch", "staged_batch"} and (bad_sites or bad_res):
            for task in all_tasks.values():
                if task["endMin"] <= now:
                    continue
                if str(task["ssitesID"]) in bad_sites or bad_res.intersection(map(str, task["resourceIDs"])):
                    raise _NoRecommendation(
                        f"{task['taskID']}: the contingency conflicts with a frozen baseline site or resource assignment"
                    )
        active_vehicles = [str(r["id"]) for r in resource_states if str(r["id"]) in vehicle_positions
                           and r.get("state") != "idle" and str(r["id"]) not in bad_res]
        if active_vehicles:
            raise _NoRecommendation(f"Active tractor continuation requires vehicle execution planning: {active_vehicles}")
        for aid, current in states.items():
            if current.get("location") is not None:
                positions[aid] = _pose(current["location"])
            current_sites[aid] = str(current.get("scurSite") or "")
            if free_parking_heading and current["state"] in PARKED_STATES and not current_sites[aid]:
                # A free-position snapshot carries the actual heading even if
                # it omitted scurSite because the reference heading differed.
                row = baseline.get(aid, {})
                for sid in (row.get("slot_id"), row.get("launch_slot_id")):
                    slot = scene.slot_by_id.get(sid)
                    if slot is not None and parking_pose_allowed(scene, positions[aid], slot.pose):
                        current_sites[aid] = sid
                        break
            form = current.get("ewingStatus")
            wings[aid] = {"展开": "unfolded", "unfolded": "unfolded",
                          "transition": "transition"}.get(form, "folded")
            for move in active_movements[aid]:
                if move["kind"] not in {"recovery", "relocate", "launch"}:
                    raise _NoRecommendation(f"{aid}: no certified continuation for active {move['kind']} movement")
                # Existing motions finish at their original endpoint. A failed
                # attached tractor cannot be represented as continuing to tow.
                active_tractor = [r for r in snap["resources"] if r.get("aircraftID") == aid and r.get("state") == "tow"]
                if move["kind"] == "relocate" and any(str(r["id"]) in bad_res for r in active_tractor):
                    interrupted.append({"aircraftID": aid, "kind": "tow", "atMin": now, "reason": "attached resource unavailable; hold current pose"})
                    continue
                endpoint = Pose(*move["poses"][-1])
                positions[aid] = endpoint
                if move["kind"] in ("recovery", "relocate"):
                    wings[aid] = "folded"
                current_sites[aid] = next((sid for sid, s in sites.items() if math.hypot(s["location"]["x"]-endpoint.x, s["location"]["y"]-endpoint.y)<EPS), "")
                ready = max(ready, move["endMin"])
                preserved.append(copy.deepcopy(move))
            for source_task in current["tasks"]:
                task = all_tasks[str(source_task["taskID"])]
                status = str(task["statue"])
                if status == "2":
                    completed.add(task["taskID"]); end_times[task["taskID"]] = task["endMin"]
                    tasks_out[aid].append(copy.deepcopy(task))
                elif status == "1":
                    affected = str(task["ssitesID"]) in bad_sites or bool(set(map(str, task.get("resourceIDs", []))) & bad_res)
                    if affected:
                        if task.get("isLaunch") and current["state"] in ("takeoff_roll", "climb_out", "launching"):
                            raise _NoRecommendation(f"{aid}: failure during committed takeoff needs a dedicated emergency flight model")
                        interrupted_tasks.add(task["taskID"])
                        interrupted.append({"aircraftID": aid, "taskID": task["taskID"], "atMin": now,
                                            "remainingMin": task["TODotime"], "reason": "execution site/resource unavailable"})
                    else:
                        ready = max(ready, task["endMin"])
                        completed.add(task["taskID"]); end_times[task["taskID"]] = task["endMin"]
                        tasks_out[aid].append(copy.deepcopy(task)); preserved.append(copy.deepcopy(task))
            if current["state"] in ("launched", "climb_out", "takeoff_roll", "launching") and all(t["taskID"] in completed for t in current["tasks"]):
                positions.pop(aid, None)
        clock = ready
        if clock > scene.max_time_min + EPS:
            raise _NoRecommendation(f"Committed actions exceed explicit horizon {scene.max_time_min:.3f} min")
        # The continuing prefix is immutable. New moves start only when all
        # committed motions/work finish, while pending original actions wait.
        def obstacles(aid, *, include_vehicles=True):
            from .mobile_dispatch import mobile_resource_footprint
            values = [aircraft_polygon(scene.aircraft_type(other), pose, form=wings[other]) for other, pose in positions.items() if other != aid]
            # Include unavailable and reserved tractors in proposed path
            # checks. Stationary checks can use the source parking policy.
            if include_vehicles:
                values.extend(mobile_resource_footprint(scene, pose) for pose in vehicle_positions.values())
            return values
        for move in [m for m in preserved if "poses" in m]:
            aid = move["aircraftID"]
            # Endpoints of other committed motions are conservative obstacles.
            if not _path_clear(scene, scene.aircraft_type(aid), [Pose(*p) for p in move.get("remainingPoses", move["poses"])], obstacles(aid),
                               "folded" if move["kind"] == "relocate" else scene.collision_wings):
                raise _NoRecommendation(f"{aid}: cannot prove frozen-motion clearance while pending actions are held")
        networks = {}
        def network(aid, form="folded", tow=False):
            key = scene.type_name_for(aid), form, tow
            if key not in networks:
                check_budget()
                networks[key] = build_tow_network(scene, key[0]) if tow else build_taxi_network(scene, key[0], wings=form)
            return networks[key]
        def resource_groups(task, sid):
            return [[rid for rid, r in fixed.items() if rid not in bad_res and str(r["type"]) == str(kind)
                     and sid in map(str, r.get("zwids", []))] for kind in jobs[str(task["jobID"])].get("vneedResTypes", []) if kind]
        def in_place_support(aid, sid):
            slot = scene.slot_by_id[sid]
            return (aid in positions and current_sites.get(aid) == sid
                    and parking_pose_allowed(scene, positions[aid], slot.pose))
        def legal_sites(aid, task=None, launch=False):
            values = []
            for sid, slot in scene.slot_by_id.items():
                if sid in bad_sites or scene.type_name_for(aid) not in slot.supported_types:
                    continue
                if launch and not sites[sid].get("bIsToSite"):
                    continue
                if task is not None and not all(resource_groups(task, sid)):
                    continue
                if launch and not scene.runway_allowed(aid, sid):
                    continue
                in_place = not launch and in_place_support(aid, sid)
                pose = positions[aid] if in_place else slot.pose
                form = wings[aid] if in_place else "folded"
                blocking = obstacles(aid, include_vehicles=not omit_parked_tractors)
                if not _path_clear(scene, scene.aircraft_type(aid), [pose], blocking, form):
                    continue
                values.append(sid)
            return values
        def choose_path(aid, candidates, *, recovery=False, launch=False, trace=None):
            check_budget()
            trace = [] if trace is None else trace
            origin = (next(p.pose for p in scene.keypoints if p.id == "recovery_entry") if recovery else positions[aid])
            raw = tuple(obstacles(aid, include_vehicles=not omit_parked_tractors))
            obs = tuple(shape.buffer(scene.clearance_m+.1) for shape in raw)
            choices = []
            # Try all legal current/baseline/near sites, bounded by the clock.
            ordered = sorted(candidates, key=lambda sid: (sid != current_sites.get(aid), sid != baseline.get(aid, {}).get("slot_id"), math.hypot(origin.x-scene.slot_by_id[sid].pose.x, origin.y-scene.slot_by_id[sid].pose.y), sid))
            for sid in ordered:
                check_budget()
                target = scene.slot_by_id[sid].pose
                in_place = not recovery and not launch and in_place_support(aid, sid)
                if launch and next((r for r in scene.runways if r.id == sid), None) is None:
                    continue
                form = wings[aid] if in_place else (scene.collision_wings if recovery else "folded")
                if recovery:
                    path = (PathResult((f"slot:{sid}",), (origin,), 0., 0., direct=True)
                            if in_place else network(aid, scene.collision_wings).plan_recovery(
                                origin, target, initial_straight_m=scene.recovery_initial_straight_m,
                                obstacles=obs))
                elif in_place or (math.hypot(origin.x-target.x, origin.y-target.y)<EPS
                                  and abs((origin.heading_deg-target.heading_deg+180)%360-180)<EPS):
                    path = PathResult((f"slot:{sid}",), (origin,), 0., 0., direct=True)
                else:
                    path = network(aid, tow=True).plan_between(origin, target, obstacles=obs)
                if path is None:
                    trace.append(f"{sid}:no-path")
                    continue
                if not _path_clear(scene, scene.aircraft_type(aid), path.poses, raw, form):
                    trace.append(f"{sid}:clearance")
                    continue
                values = {"min_changes": int(sid != current_sites.get(aid) and sid != baseline.get(aid, {}).get("slot_id")),
                          "min_makespan": path.duration_min, "min_transport": path.length_m}
                choices.append((tuple(values[key] for key in objectives)+(sid,), sid, path))
                if choices and path.length_m < EPS:
                    break
            return min(choices, key=lambda row: row[0])[1:] if choices else None
        def apply_move(aid, sid, path, kind):
            nonlocal clock, total_length
            if path.length_m <= EPS and len(path.poses) == 1:
                positions[aid] = path.poses[0]
                current_sites[aid] = sid
                return
            if path.length_m > EPS:
                resource_ids = []
                if kind == "relocate":
                    available = [rid for rid, r in mobile.items() if rid not in bad_res and str(r["type"]) == "R015" and float(r.get("speed", 0)) > 0]
                    if not available:
                        raise _NoRecommendation(f"{aid}: no available concrete towing resource (R015)")
                    rid = sorted(available)[0]
                    resource_ids = [rid]
                    duration = max(path.duration_min, path.length_m / (float(mobile[rid]["speed"])*60))
                else:
                    duration = path.duration_min
                check_horizon(clock+duration)
                transport.append({"aircraftID": aid, "kind": kind, "fromSiteID": current_sites.get(aid, ""), "toSiteID": sid,
                                  "resourceIDs": resource_ids, "startMin": clock, "endMin": clock+duration,
                                  "lengthM": path.length_m, "poses": [[p.x,p.y,p.heading_deg] for p in path.poses],
                                  "aircraftPathChecked": True, "vehicleExecutionCertified": False if resource_ids else None})
                clock += duration + float(payload.get("timeIntervalTransport", 0))
                total_length += path.length_m
                reference = baseline.get(aid, {})
                expected_site = reference.get("slot_id") if kind == "recovery" else (reference.get("launch_slot_id") or reference.get("slot_id"))
                expected_start = reference.get("recovery_start_min") if kind == "recovery" else reference.get("relocation_start_min")
                if sid != expected_site or expected_start is None or abs(transport[-1]["startMin"]-expected_start) > .01:
                    changed_aircraft.add(aid)
            positions[aid] = scene.slot_by_id[sid].pose
            current_sites[aid] = sid; wings[aid] = "folded"
        unrecovered = [aid for aid in snap["recoveryOrder"] if states[aid]["state"] == "off_deck"]
        previous_recovery = max((baseline[aid]["recovery_start_min"] for aid in snap["recoveryOrder"]
                                 if states[aid]["state"] != "off_deck"), default=-math.inf)
        def recover_aircraft(aid):
            nonlocal clock, previous_recovery
            if not unrecovered or aid != unrecovered[0]:
                raise _NoRecommendation(f"{aid}: requested rolling departure order conflicts with remaining recovery order")
            emit(f"{aid}: choosing an available recovery/support site")
            pending = [all_tasks[t["taskID"]] for t in states[aid]["tasks"] if t["taskID"] not in completed and not t.get("isLaunch")]
            candidates = [sid for sid in legal_sites(aid) if all(all(resource_groups(t, sid)) for t in pending)]
            if rolling:
                # One-stop rolling reuse must release this actual site through
                # a configured departure. Do not recover onto a support-only
                # site and silently recreate a whole-fleet parking barrier.
                launches = [all_tasks[t["taskID"]] for t in states[aid]["tasks"] if t["taskID"] not in completed and t.get("isLaunch")]
                candidates = [sid for sid in candidates if sites[sid].get("bIsToSite") and scene.runway_allowed(aid, sid)
                              and all(all(resource_groups(t, sid)) for t in launches)]
            choice = choose_path(aid, candidates, recovery=True)
            if choice is None:
                raise _NoRecommendation(f"{aid}: no collision-checked recovery site for remaining work")
            clock = max(clock, baseline[aid]["recovery_start_min"], previous_recovery+scene.recovery_interval_min)
            previous_recovery = clock
            apply_move(aid, *choice, "recovery")
            unrecovered.pop(0)
        if not rolling:
            for aid in list(unrecovered):
                recover_aircraft(aid)
        ordered = snap["launchOrder"] + [aid for aid in snap["recoveryOrder"] if aid not in snap["launchOrder"]]
        launch_times = []
        calendars = {}
        def record_task(aid, task, sid, start, duration, ids):
            check_horizon(start+duration)
            output_task = copy.deepcopy(task)
            output_task.update(statue="0", ssitesID=sid, siteID=sid, resourceIDs=list(ids),
                               resourceID=ids[0] if ids else "", auxResourceID=ids[1] if len(ids)>1 else "",
                               startMin=start, endMin=start+duration, startTime=_stamp(payload, start),
                               endTime=_stamp(payload, start+duration), TODotime=duration)
            if task["taskID"] in interrupted_tasks:
                output_task["interruptedAtMin"] = now
            tasks_out[aid].append(output_task)
            if sid != task.get("ssitesID") or abs(start-task["startMin"]) > .01 or list(ids) != task.get("resourceIDs", []):
                changed_aircraft.add(aid)
            selected_resources[task["taskID"]] = list(ids)
            execution_poses[task["taskID"]] = positions[aid]
            completed.add(task["taskID"]); end_times[task["taskID"]] = start+duration
            return output_task
        def schedule_same_site(aid, tasks, sid):
            nonlocal clock
            group = {t["taskID"]: t for t in tasks}
            group_start = clock
            while group:
                available = [t for t in group.values() if set(t.get("trigger", [])) <= completed]
                if not available:
                    raise _NoRecommendation(f"{aid}: unsatisfied task dependency at {sid}")
                available.sort(key=lambda t: (t["startMin"], t["taskID"]))
                for task in available:
                    earliest = max([group_start] + [end_times[tid] for tid in task.get("trigger", [])])
                    # Declarations can be asymmetric. Scheduling ready jobs in
                    # a deterministic order then serializing only mutex pairs
                    # retains all legal same-site parallelism.
                    for other in tasks_out[aid]:
                        if other["taskID"] in task.get("mutexTaskIDs", []) or task["taskID"] in other.get("mutexTaskIDs", []):
                            earliest = max(earliest, other["endMin"])
                    duration = task["TODotime"]
                    start, ids = _earliest_instance_start(resource_groups(task, sid), calendars, earliest, duration)
                    for rid in ids:
                        calendars.setdefault(rid, []).append((start, start+duration))
                    record_task(aid, task, sid, start, duration, ids)
                    del group[task["taskID"]]
            clock = max([group_start]+[end_times[t["taskID"]] for t in tasks])
        for aid in ordered:
            check_budget()
            if rolling and aid in unrecovered:
                recover_aircraft(aid)
            if aid not in positions:
                continue
            emit(f"{aid}: assigning remaining jobs and concrete resources")
            pending = {t["taskID"]: all_tasks[t["taskID"]] for t in states[aid]["tasks"] if t["taskID"] not in completed}
            while pending:
                supports = [t for t in pending.values() if not t.get("isLaunch")]
                if supports:
                    common_sites = [sid for sid in legal_sites(aid) if all(all(resource_groups(t, sid)) for t in supports)]
                    choice = choose_path(aid, common_sites)
                    if choice is not None:
                        sid, path = choice
                        apply_move(aid, sid, path, "relocate")
                        schedule_same_site(aid, supports, sid)
                        for task in supports:
                            del pending[task["taskID"]]
                        continue
                eligible = [task for task in pending.values() if set(task.get("trigger", [])) <= completed]
                if not eligible:
                    raise _NoRecommendation(f"{aid}: unsatisfied task dependency or cycle")
                # Preserve input order among simultaneously ready work. Serial
                # execution satisfies every mutex and single-instance calendar.
                task = min(eligible, key=lambda t: (bool(t.get("isLaunch")), t["startMin"], t["taskID"]))
                launch = bool(task.get("isLaunch"))
                candidates = legal_sites(aid, task, launch=launch)
                trace: list[str] = []
                choice = choose_path(aid, candidates, launch=launch, trace=trace)
                if choice is None:
                    kinds = jobs[str(task["jobID"])].get("vneedResTypes", [])
                    raise _NoRecommendation(
                        f"{aid}/{task['taskID']}: no available execution site/resource/path ({kinds}; "
                        f"candidates={candidates}, rejected={trace}, origin={positions[aid]}, launch={launch})")
                sid, path = choice
                if launch:
                    # Self-powered taxi is used only for the final launch leg;
                    # inter-site support movements use concrete towing resources.
                    apply_move(aid, sid, path, "relocate")
                else:
                    apply_move(aid, sid, path, "relocate")
                if launch:
                    clock = max(clock, baseline[aid].get("launch_start_min") or 0)
                    if launch_times:
                        clock = max(clock, launch_times[-1][1]+float(payload.get("timeIntervalDeparture", 0)))
                clock = max([clock] + [end_times[tid] for tid in task.get("trigger", [])])
                duration = task["TODotime"]
                groups = resource_groups(task, sid)
                ids = [sorted(group)[0] for group in groups]
                output_task = record_task(aid, task, sid, clock, duration, ids)
                clock += duration
                del pending[task["taskID"]]
                if launch:
                    runway = next(r for r in scene.runways if r.id == sid)
                    track, _ = build_takeoff_track(runway)
                    if not _path_clear(scene, scene.aircraft_type(aid), track, obstacles(aid), scene.collision_wings, takeoff=True):
                        raise _NoRecommendation(f"{aid}: takeoff corridor obstructed")
                    launch_times.append((aid, output_task["startMin"], clock))
                    positions.pop(aid, None)
            clocks.append(clock)
        for occupant in scene.deck_aircraft:
            if occupant.slot_id in bad_sites:
                raise _NoRecommendation(f"{occupant.id}: immovable static occupant on an unavailable site")
        check_horizon(max(clocks+[ready]))
        emitted_tasks = [str(t["taskID"]) for values in tasks_out.values() for t in values]
        if len(emitted_tasks) != len(all_tasks) or set(emitted_tasks) != set(all_tasks):
            raise _NoRecommendation("Recommendation is incomplete: some original task instances were omitted or duplicated")
        for tasks in tasks_out.values():
            for task in tasks:
                tid = task["taskID"]
                original = all_tasks[tid]
                if tid in selected_resources:
                    if task["startMin"] < now or (str(original["statue"]) != "0" and tid not in interrupted_tasks):
                        raise _NoRecommendation(f"{tid}: a proposed task would change frozen execution")
                    if abs(task["endMin"] - task["startMin"] - original["TODotime"]) > EPS:
                        raise _NoRecommendation(f"{tid}: a proposed task changes the remaining duration")
                elif task != original:
                    raise _NoRecommendation(f"{tid}: a frozen task was modified")
        if any(move["startMin"] < now for move in transport):
            raise _NoRecommendation("A proposed movement would change frozen execution")
        # Build the standard batch/layout response and a separate process input.
        out_batch = next(b for b in result["batches"] if str(b["batchID"]) == str(snap["batchID"]))
        out_layout = next(l for l in out_batch["layouts"] if str(l["layoutID"]) == str(snap["layoutID"]))
        planning_aircraft = []
        for aircraft in out_layout["aircrafts"]:
            aid = str(aircraft["sid"])
            tasks = sorted(tasks_out[aid], key=lambda t: (t["startMin"], t["taskID"]))
            aircraft["tasks"] = tasks
            first_future = next((t for t in tasks if t["taskID"] in selected_resources), None)
            if first_future:
                sid = first_future["ssitesID"]
                pose = execution_poses[first_future["taskID"]]
                aircraft.update(pointType=1 if pose == scene.slot_by_id[sid].pose else 2,
                                scurSite=sid, location=_location(pose))
            launch_task = next((t for t in tasks if t.get("isLaunch")), None)
            if launch_task:
                aircraft.update(flightSite=launch_task["ssitesID"], takeoffTimeMin=launch_task["startMin"], takeoffTime=_stamp(payload, launch_task["startMin"]),
                                postOrder=snap["launchOrder"].index(aid)+1)
            # The process planner starts at the actual snapshot pose; task
            # execution locations are individually supplied in jzjJobs.
            current = states[aid]
            planning_aircraft.append({"jzjID": aid, "aircraftType": aircraft["stype"], "pointType": current["pointType"],
                                      "scurSite": current["scurSite"], "location": copy.deepcopy(current["location"]),
                                      "jzjJobs": [{"jPeriod": t.get("jPeriod", ""), "direction": t.get("direction", True), "parameter": t.get("parameter", ""),
                                                   "ssitesID": t["ssitesID"], "resourceID": t.get("resourceID", ""),
                                                   "resourceIDs": t.get("resourceIDs", []), "auxResourceID": t.get("auxResourceID", ""),
                                                   "taskID": t["taskID"], "taskType": t["taskType"], "jobID": t["jobID"],
                                                   "statue": t["statue"], "TODotime": t["TODotime"],
                                                   "startMin": t["startMin"], "endMin": t["endMin"], "trigger": t.get("trigger", [])} for t in tasks if t["taskID"] in selected_resources]})
        result.update(status="RECOMMENDED", reason="Found a checked aircraft-layout recommendation; vehicle execution remains uncertified.", transportPlan=transport,
                      planningInput={"curTime": expected_current, "curTimeMin": now, "unAaliResID": sorted(bad_res), "unAaliSiteID": sorted(bad_sites),
                                     "ibatch": snap["batchID"], "jzjTasks": planning_aircraft,
                                     "completedTaskIDs": sorted(t["taskID"] for t in all_tasks.values() if str(t["statue"]) == "2"),
                                     "committedTasks": [copy.deepcopy(t) for t in preserved if "taskID" in t],
                                     "preservedMovements": [copy.deepcopy(t) for t in preserved if "poses" in t],
                                     "frozenUntilMin": ready})
        recommendation.update(feasible=True, objectiveValues={"min_changes": len(changed_aircraft), "min_makespan": max(clocks+[ready]), "min_transport": total_length},
                              checks={"aircraftPaths": "PASS", "resourceInstances": "PASS", "taskDependenciesAndMutex": "PASS", "launchOrder": "PASS",
                                      "unavailableExecutionSites": "PASS", "vehicleContinuousExecution": "NOT_CERTIFIED",
                                      "idleVehicleObstacles": "IGNORED_BY_INPUT" if omit_parked_tractors else "PASS", "horizon": "PASS"},
                              frozenUntilMin=ready, preservedActions=preserved, interruptedActions=interrupted,
                              launchOrder=list(snap["launchOrder"]), remainingLaunchOrder=[aid for aid, _, _ in launch_times],
                              launchDelayMin={aid: start-baseline[aid]["launch_start_min"] for aid, start, _ in launch_times})
        recommendation["checks"]["frozenPrefix"] = "PASS"
        recommendation["limitations"].append(
            "Proposed paths follow the input's declared tractor-collision policy: "
            "baseData.geometry.simulation.ignore_tractor_collision is true, so idle tractor footprints are not "
            "treated as aircraft-path obstacles (otherwise every aircraft would be blocked by the tractor parked "
            "at its own nose). Aircraft-to-aircraft and deck/island clearance still hold. Moving-tractor "
            "continuation is rejected and proposed tractor travel/coupling/egress remains uncertified."
            if omit_parked_tractors else
            "Proposed paths include idle and unavailable tractor footprints at their snapshot poses. "
            "Moving-tractor continuation is rejected and proposed tractor travel/coupling/egress remains uncertified.")
        emit(f"Recommended layout ready: {len(transport)} movements, finish {clock:.2f} min; vehicle execution not certified")
    except _NoRecommendation as exc:
        result.update(status="SEARCH_FAILED", reason=str(exc), transportPlan=[])
        recommendation.update(feasible=False, checks={"completeRecommendation": "FAILED"}, interruptedActions=interrupted, preservedActions=preserved)
        emit(str(exc))
    recommendation["wallSeconds"] = time.monotonic()-started
    return ContingencyResult(result, input_payload=copy.deepcopy(payload))
