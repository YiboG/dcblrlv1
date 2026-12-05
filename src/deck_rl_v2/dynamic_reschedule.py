"""Event-driven residual scheduling over the certified static solver.

This module does not introduce a second constraint model.  It rebuilds a
residual unified-input case at the event boundary, then executes the existing
``static_deck_v1`` entry so the same task, resource, geometry, motion and audit
chain remains authoritative.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import copy
import hashlib
import json
import math
import multiprocessing
import time
from pathlib import Path
from typing import Any, Callable

from .algorithms import solve_with_algorithm
from .layout_contingency import build_contingency_input
from .layout_input import LayoutInputError, compile_layout_input
from .saved_report import SavedReportError, load_saved_report
from .static_contract import dynamic_launch_metrics
from deck_rl.domain import Pose
from .path_network import _straight_poses


FEASIBLE_WITNESS = "FEASIBLE_WITNESS"
PROVEN_INFEASIBLE = "PROVEN_INFEASIBLE"
SEARCH_NOT_FOUND = "SEARCH_NOT_FOUND"
INVALID_INPUT = "INVALID_INPUT"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
_EPS = 1e-7
# Time kept for checking the result and assembling the report after the search.
_RESULT_RESERVE_SECONDS = 0.5


class DynamicRescheduleError(ValueError):
    """A dynamic request cannot be represented without weakening its evidence."""


class InsufficientDynamicEvidence(DynamicRescheduleError):
    """The supplied boundary state cannot be compiled by the residual adapter."""


class ProvenDynamicInfeasible(DynamicRescheduleError):
    """The event creates a deterministic empty residual capability set."""

    def __init__(self, message: str, evidence: dict[str, Any] | None = None):
        super().__init__(message)
        self.evidence = evidence or {}


@dataclass
class DynamicRescheduleResult:
    status: str
    cutoff_min: float | None
    message: str
    evidence: dict[str, Any]
    report: object | None = None
    residual_input: dict[str, Any] | None = None

    @property
    def feasible(self) -> bool:
        return self.status == FEASIBLE_WITNESS

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schema": "dynamic-reschedule-result/1",
            "status": self.status,
            "cutoffMin": self.cutoff_min,
            "message": self.message,
            "evidence": copy.deepcopy(self.evidence),
        }
        if self.report is not None:
            result["solver"] = {
                "feasible": bool(getattr(self.report, "feasible", False)),
                "wallSeconds": getattr(self.report, "wall_seconds", None),
                "attempts": getattr(self.report, "attempts", None),
                "allocationStatus": getattr(
                    getattr(self.report, "allocation", None), "status", None
                ),
            }
        return result

    def write(self, output_dir: str | Path) -> dict[str, Path]:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {"result": folder / "dynamic-result.json"}
        paths["result"].write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        if self.residual_input is not None:
            paths["residual_input"] = folder / "residual-layout-input.json"
            paths["residual_input"].write_text(
                json.dumps(
                    self.residual_input,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
        return paths


def _load_event(value: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, (str, Path)):
        raw = json.loads(Path(value).read_text(encoding="utf-8-sig"))
    else:
        raw = copy.deepcopy(value)
    if not isinstance(raw, dict):
        raise DynamicRescheduleError("event_payload 必须是 JSON 对象")
    return raw


def _cutoff_minutes(event: dict[str, Any], baseline_payload: dict[str, Any]) -> float:
    raw = event.get("curTimeMin")
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise DynamicRescheduleError("curTimeMin 必须是有限非负数")
        result = float(raw)
    else:
        raw = event.get("curTime")
        if raw in (None, ""):
            raise DynamicRescheduleError("事件必须提供 curTimeMin 或 curTime")
        origin_raw = baseline_payload.get("sceStartTime")
        if origin_raw in (None, ""):
            raise DynamicRescheduleError("使用 curTime 时原输入必须提供 sceStartTime")
        try:
            origin = datetime.fromisoformat(str(origin_raw).replace("Z", "+00:00"))
            moment = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            result = (moment - origin).total_seconds() / 60.0
        except (TypeError, ValueError) as error:
            raise DynamicRescheduleError("curTime 与 sceStartTime 不是兼容时间戳") from error
    if not math.isfinite(result) or result < 0:
        raise DynamicRescheduleError("事件切点必须是有限非负分钟数")
    return result


def _id_list(
    event: dict[str, Any],
    field: str,
    known: set[str],
) -> list[str]:
    values = event.get(field, [])
    if not isinstance(values, list) or any(
        isinstance(value, (dict, list)) or value in (None, "") for value in values
    ):
        raise DynamicRescheduleError(f"{field} 必须是资源或阵位实例 ID 数组")
    result = [str(value) for value in values]
    if len(result) != len(set(result)):
        raise DynamicRescheduleError(f"{field} 不允许重复 ID")
    unknown = set(result) - known
    if unknown:
        raise DynamicRescheduleError(f"{field} 含未知 ID {sorted(unknown)}")
    return result


def _selected_layout(payload: dict[str, Any], report) -> tuple[dict, dict]:
    selected = report.plan.scenario.metadata["layout_input"]
    batch = next(
        (
            item
            for item in payload["batches"]
            if str(item["batchID"]) == str(selected["batch_id"])
        ),
        None,
    )
    if batch is None:
        raise DynamicRescheduleError("原计划选中 batch 在事件快照中不存在")
    layout = next(
        (
            item
            for item in batch["layouts"]
            if str(item["layoutID"]) == str(selected["layout_id"])
        ),
        None,
    )
    if layout is None:
        raise DynamicRescheduleError("原计划选中 layout 在事件快照中不存在")
    return batch, layout


def _source_jobs(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in payload["baseData"]["job"]}


def _launch_identity(report) -> tuple[dict[str, str], dict[str, float]]:
    selected = report.plan.scenario.metadata["layout_input"]
    instances = selected["task_instances"]
    launch_jobs = selected["launch_job_ids"]
    declared = report.plan.batch_context.get("launch_waves")
    if isinstance(declared, list):
        expected_aircraft = []
        for item in declared:
            members = item.get("aircraft_ids") if isinstance(item, dict) else None
            if not isinstance(members, list) or not members:
                raise InsufficientDynamicEvidence("P⁰ 的 launch_waves 记录不完整")
            expected_aircraft.extend(str(value) for value in members)
        if len(expected_aircraft) != len(set(expected_aircraft)):
            raise InsufficientDynamicEvidence("P⁰ 的 launch_waves 含重复放飞实例")
        nonempty_launch_ids = {
            str(aircraft_id)
            for aircraft_id, job_ids in launch_jobs.items()
            if job_ids
        }
        if set(expected_aircraft) != nonempty_launch_ids:
            raise InsufficientDynamicEvidence(
                "P⁰ 的 launch_waves 与非空放飞任务身份不一致"
            )
    else:
        expected_aircraft = [
            str(aircraft_id)
            for aircraft_id, job_ids in launch_jobs.items()
            if job_ids
        ]
    task_ids: dict[str, str] = {}
    starts: dict[str, float] = {}
    for aircraft_id in expected_aircraft:
        job_ids = launch_jobs.get(aircraft_id, ())
        aircraft_tasks = instances.get(aircraft_id)
        if not isinstance(aircraft_tasks, list):
            raise InsufficientDynamicEvidence(
                f"{aircraft_id}: P⁰ 缺少放飞任务实例记录"
            )
        matches = [
            str(task["taskID"])
            for task in aircraft_tasks
            if str(task.get("jobID")) in set(map(str, job_ids))
        ]
        row = report.plan.schedule.schedules.get(aircraft_id)
        if len(matches) != 1 or row is None or row.launch_start_min is None:
            raise InsufficientDynamicEvidence(
                f"{aircraft_id}: P⁰ 缺少唯一放飞任务或放飞开始时刻"
            )
        task_ids[str(aircraft_id)] = matches[0]
        starts[str(aircraft_id)] = float(row.launch_start_min)
    return task_ids, starts


def _baseline_waves(report, launch_tasks: dict[str, str]) -> list[list[str]]:
    declared = report.plan.batch_context.get("launch_waves")
    if not isinstance(declared, list):
        ordered = sorted(
            launch_tasks,
            key=lambda aid: (
                report.plan.schedule.schedules[aid].launch_start_min,
                aid,
            ),
        )
        return [ordered] if ordered else []
    waves = []
    seen: set[str] = set()
    for item in declared:
        members = item.get("aircraft_ids") if isinstance(item, dict) else None
        if not isinstance(members, list):
            raise InsufficientDynamicEvidence("P⁰ 的 launch_waves 记录不完整")
        wave = [str(value) for value in members]
        if not wave or seen.intersection(wave):
            raise InsufficientDynamicEvidence("P⁰ 的 launch_waves 重复或为空")
        seen.update(wave)
        waves.append(wave)
    if seen != set(launch_tasks):
        raise InsufficientDynamicEvidence("P⁰ 的 launch_waves 未覆盖全部放飞实例")
    return waves


def _apply_replacements(
    payload: dict[str, Any],
    layout: dict[str, Any],
    event: dict[str, Any],
    cutoff: float,
    report,
    launch_tasks: dict[str, str],
    launch_starts: dict[str, float],
    waves: list[list[str]],
) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
    groups = event.get("newJZJJbos", [])
    if groups in (None, ""):
        groups = []
    if not isinstance(groups, list):
        raise DynamicRescheduleError("newJZJJbos 必须是替换组数组")
    if not groups:
        return {}, {}, []
    by_aircraft = {str(item["sid"]): item for item in layout["aircrafts"]}
    snapshot = {
        str(item["sid"]): item for item in payload["snapshot"]["aircraft"]
    }
    wave_task_sets = [
        {launch_tasks[aircraft_id] for aircraft_id in wave} for wave in waves
    ]
    replacement_ids: set[str] = set()
    replaced_seen: set[str] = set()
    new_seen: set[str] = set(by_aircraft)
    old_to_new: dict[str, str] = {}
    old_task_to_new: dict[str, str] = {}
    evidence = []
    for group_index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise DynamicRescheduleError(
                f"newJZJJbos[{group_index}] 必须是对象"
            )
        replacement_id = str(group.get("replacementID") or "")
        if not replacement_id or replacement_id in replacement_ids:
            raise DynamicRescheduleError("replacementID 必须非空且唯一")
        replacement_ids.add(replacement_id)
        affected = group.get("affectedWaveLaunchTaskIDs")
        if not isinstance(affected, list) or not affected:
            raise DynamicRescheduleError(
                f"{replacement_id}: affectedWaveLaunchTaskIDs 必须是非空数组"
            )
        affected_set = set(map(str, affected))
        matching_waves = [
            index for index, task_set in enumerate(wave_task_sets)
            if affected_set <= task_set
        ]
        if len(matching_waves) != 1:
            raise DynamicRescheduleError(
                f"{replacement_id}: affectedWaveLaunchTaskIDs 必须属于 P⁰ 的同一个波次"
            )
        old_rows = group.get("replacedAircraft")
        new_rows = group.get("newAircraft")
        links = group.get("taskLinks")
        if (
            not isinstance(old_rows, list)
            or not old_rows
            or not isinstance(new_rows, list)
            or not new_rows
            or len(old_rows) != len(new_rows)
            or not isinstance(links, list)
            or not links
        ):
            raise DynamicRescheduleError(
                f"{replacement_id}: 首版要求等量 replacedAircraft/newAircraft 和完整 taskLinks"
            )
        new_task_owner: dict[str, str] = {}
        new_task_payload: dict[str, dict[str, Any]] = {}
        for new_aircraft in new_rows:
            if not isinstance(new_aircraft, dict):
                raise DynamicRescheduleError(f"{replacement_id}: newAircraft 项必须是对象")
            new_id = str(new_aircraft.get("sid") or "")
            if not new_id or new_id in new_seen:
                raise DynamicRescheduleError(
                    f"{replacement_id}: 新飞机 sid 必须非空且不能与现有飞机重复"
                )
            new_seen.add(new_id)
            tasks = new_aircraft.get("tasks")
            if not isinstance(tasks, list) or not tasks:
                raise DynamicRescheduleError(
                    f"{replacement_id}/{new_id}: tasks 必须是非空数组"
                )
            for task in tasks:
                if not isinstance(task, dict) or task.get("taskID") in (None, ""):
                    raise DynamicRescheduleError(
                        f"{replacement_id}/{new_id}: 每项任务必须提供 taskID"
                    )
                task_id = str(task["taskID"])
                if task_id in new_task_owner:
                    raise DynamicRescheduleError(
                        f"{replacement_id}: 新任务 ID {task_id} 重复"
                    )
                new_task_owner[task_id] = new_id
                new_task_payload[task_id] = task
        link_map: dict[str, str] = {}
        for link in links:
            if not isinstance(link, dict):
                raise DynamicRescheduleError(f"{replacement_id}: taskLinks 项必须是对象")
            old_task = str(link.get("originalTaskID") or "")
            new_task = str(link.get("newTaskID") or "")
            if (
                not old_task
                or old_task in link_map
                or new_task not in new_task_owner
                or new_task in link_map.values()
            ):
                raise DynamicRescheduleError(
                    f"{replacement_id}: taskLinks 必须是有效的一对一映射"
                )
            link_map[old_task] = new_task
        group_launch_tasks: set[str] = set()
        group_mapped_new: set[str] = set()
        for old_row in old_rows:
            if not isinstance(old_row, dict):
                raise DynamicRescheduleError(
                    f"{replacement_id}: replacedAircraft 项必须是对象"
                )
            old_id = str(old_row.get("sid") or "")
            launch_task_id = str(old_row.get("launchTaskID") or "")
            if (
                old_id not in by_aircraft
                or old_id in replaced_seen
                or launch_tasks.get(old_id) != launch_task_id
                or launch_task_id not in affected_set
            ):
                raise DynamicRescheduleError(
                    f"{replacement_id}/{old_id}: 被替换飞机或放飞实例无效、重复"
                )
            if launch_starts[old_id] < cutoff - _EPS:
                raise InsufficientDynamicEvidence(
                    f"{replacement_id}/{old_id}: 已开始放飞的实例不能替换"
                )
            state = snapshot.get(old_id)
            if state is None or state.get("activeMovements"):
                raise InsufficientDynamicEvidence(
                    f"{replacement_id}/{old_id}: 活动移动中的飞机不能替换"
                )
            active_tasks = [
                task for task in state.get("tasks", [])
                if float(task["startMin"]) < cutoff - _EPS
                and float(task["endMin"]) > cutoff + _EPS
            ]
            if active_tasks:
                raise InsufficientDynamicEvidence(
                    f"{replacement_id}/{old_id}: 首版不替换在制任务中的飞机"
                )
            remaining = [
                str(task["taskID"])
                for task in state.get("tasks", [])
                if float(task["startMin"]) >= cutoff - _EPS
            ]
            if set(remaining) != set(link_map).intersection(remaining):
                raise DynamicRescheduleError(
                    f"{replacement_id}/{old_id}: taskLinks 未完整覆盖原机全部剩余任务"
                )
            owners = {new_task_owner[link_map[task_id]] for task_id in remaining}
            if len(owners) != 1:
                raise DynamicRescheduleError(
                    f"{replacement_id}/{old_id}: 一架原机的任务只能映射到一架新机"
                )
            new_id = next(iter(owners))
            if new_id in old_to_new.values():
                raise DynamicRescheduleError(
                    f"{replacement_id}: 首版替换必须是一对一"
                )
            old_to_new[old_id] = new_id
            group_mapped_new.add(new_id)
            replaced_seen.add(old_id)
            group_launch_tasks.add(launch_task_id)
        if group_launch_tasks != affected_set:
            raise DynamicRescheduleError(
                f"{replacement_id}: affectedWaveLaunchTaskIDs 必须等于本组被替换放飞实例"
            )
        if group_mapped_new != set(new_task_owner.values()):
            raise DynamicRescheduleError(
                f"{replacement_id}: 每架新机必须且只能承接一架原机"
            )
        for old_task, new_task in link_map.items():
            if old_task in old_task_to_new:
                raise DynamicRescheduleError(f"原任务 {old_task} 被多个替换组引用")
            old_task_to_new[old_task] = new_task
        evidence.append(
            {
                "replacementID": replacement_id,
                "waveIndex": matching_waves[0] + 1,
                "oldToNew": {
                    old_id: old_to_new[old_id]
                    for old_id in sorted(
                        set(old_to_new).intersection(
                            str(item["sid"]) for item in old_rows
                        )
                    )
                },
            }
        )
    for old_id, new_id in old_to_new.items():
        old_aircraft = by_aircraft[old_id]
        new_definition = next(
            item
            for group in groups
            for item in group["newAircraft"]
            if str(item["sid"]) == new_id
        )
        new_tasks_by_id = {
            str(task["taskID"]): task for task in new_definition["tasks"]
        }
        rebuilt_tasks = []
        pending_old_tasks = [
            old_task for old_task in old_aircraft["tasks"]
            if float(old_task["startMin"]) >= cutoff - _EPS
        ]
        if set(new_tasks_by_id) != {
            old_task_to_new[str(task["taskID"])] for task in pending_old_tasks
        }:
            raise DynamicRescheduleError(
                f"{new_id}: 首版不接收未链接的纯新增任务"
            )
        for old_task in pending_old_tasks:
            old_task_id = str(old_task["taskID"])
            new_task_id = old_task_to_new[old_task_id]
            supplied = new_tasks_by_id[new_task_id]
            task = copy.deepcopy(old_task)
            task.update(copy.deepcopy(supplied))
            task["taskID"] = new_task_id
            task["aircraftID"] = new_id
            requested_job = supplied.get("jobID")
            requested_type = supplied.get("taskType")
            if requested_job not in (None, ""):
                requested_job = str(requested_job)
                definition = _source_jobs(payload).get(requested_job)
                if definition is None:
                    raise DynamicRescheduleError(
                        f"{replacement_id}/{new_id}: 未知新任务 jobID {requested_job}"
                    )
            elif requested_type not in (None, ""):
                candidates = [
                    definition
                    for definition in _source_jobs(payload).values()
                    if str(definition.get("sname")) == str(requested_type)
                    and str(new_definition["stype"])
                    in {str(value) for value in definition.get("vjzjTypes", [])}
                ]
                if len(candidates) != 1:
                    raise DynamicRescheduleError(
                        f"{replacement_id}/{new_id}: taskType {requested_type!r} "
                        "不能唯一匹配兼容的 BaseData 作业"
                    )
                definition = candidates[0]
                requested_job = str(definition["id"])
            else:
                requested_job = str(old_task["jobID"])
                definition = _source_jobs(payload)[requested_job]
            if str(new_definition["stype"]) not in {
                str(value) for value in definition.get("vjzjTypes", [])
            }:
                raise DynamicRescheduleError(
                    f"{replacement_id}/{new_id}: 作业 {requested_job} 不支持新飞机类型"
                )
            task["jobID"] = requested_job
            task["startMin"] = old_task["startMin"]
            task["endMin"] = old_task["endMin"]
            if "trigger" in supplied:
                task["trigger"] = [str(value) for value in supplied["trigger"]]
            else:
                task["trigger"] = [
                    old_task_to_new[str(task_id)]
                    for task_id in old_task.get("trigger", [])
                    if str(task_id) in old_task_to_new
                ]
            if "mutexTaskIDs" in supplied:
                task["mutexTaskIDs"] = [
                    str(value) for value in supplied["mutexTaskIDs"]
                ]
            else:
                task["mutexTaskIDs"] = [
                    old_task_to_new[str(task_id)]
                    for task_id in old_task.get("mutexTaskIDs", [])
                    if str(task_id) in old_task_to_new
                ]
            rebuilt_tasks.append(task)
        rebuilt = copy.deepcopy(old_aircraft)
        rebuilt.update(copy.deepcopy(new_definition))
        rebuilt["sid"] = new_id
        rebuilt["tasks"] = rebuilt_tasks
        for field in (
            "pointType",
            "scurSite",
            "location",
            "ewingStatus",
            "replayState",
        ):
            if field in old_aircraft:
                rebuilt[field] = copy.deepcopy(old_aircraft[field])
            else:
                rebuilt.pop(field, None)
        layout["aircrafts"].append(rebuilt)
        layout["aircrafts"].remove(old_aircraft)
        by_aircraft[new_id] = rebuilt
    return old_to_new, old_task_to_new, evidence


def _rewrite_static_aircraft_keys(
    payload: dict[str, Any], old_to_new: dict[str, str]
) -> None:
    if not old_to_new:
        return
    profile = payload["baseData"]["geometry"].get("static_schedule_v1", {})
    for field in (
        "recovery_slot_assignments",
        "ready_slot_assignments",
        "terminal_slot_assignments",
        "terminal_heading_assignments",
    ):
        values = profile.get(field)
        if isinstance(values, dict):
            profile[field] = {
                old_to_new.get(str(aircraft_id), str(aircraft_id)): value
                for aircraft_id, value in values.items()
            }
    priority = profile.get("terminal_priority_order")
    if isinstance(priority, list):
        profile["terminal_priority_order"] = [
            old_to_new.get(str(aircraft_id), str(aircraft_id))
            for aircraft_id in priority
        ]


def _synthetic_origin_site(
    payload: dict[str, Any],
    aircraft: dict[str, Any],
    *,
    preserve_site_interference: bool = False,
) -> str:
    """Materialize the cut-point pose as a departure-only static slot."""
    aircraft_id = str(aircraft["sid"])
    kind = str(aircraft["stype"])
    location = aircraft.get("location")
    if not isinstance(location, dict):
        raise InsufficientDynamicEvidence(
            f"{aircraft_id}: 活动飞机缺少切点物理位姿"
        )
    digest = hashlib.sha256(
        json.dumps(
            [aircraft_id, location],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    site_id = f"DYN_ORIGIN_{digest}"
    sites = payload["baseData"]["cursite"]
    if not any(str(site["ssitesID"]) == site_id for site in sites):
        template = next(
            (
                site for site in sites
                if str(site["ssitesID"]) == str(aircraft.get("scurSite") or "")
            ),
            sites[0],
        )
        site = copy.deepcopy(template)
        updates = dict(
            id=site_id,
            name=site_id,
            ssitesID=site_id,
            ssitesid=site_id,
            location=copy.deepcopy(location),
            bIsToSite=False,
            bcanWarm=False,
            bcanMoor=True,
            vfixedRes=[],
            vsuppJZJTypes=[kind],
            museTimeInterval=0,
        )
        if not preserve_site_interference:
            updates.update(
                vexpandExpandCftSites=[],
                vfoldFoldCftSites=[],
                foldFoldCftSites=[],
                vtransferChannelInterferenceSites=[],
                vcftToSites=[],
                vcftTosite=[],
                vtoSitesCanSlideInto=[],
                cftLandSites="",
            )
        site.update(updates)
        geometry = site.get("geometry")
        if isinstance(geometry, dict):
            geometry.update(
                supported_types=[kind],
                zone="@dynamic-origin",
                row=f"{site_id}_ROW",
                index=0,
            )
        sites.append(site)
        rows = payload["baseData"]["geometry"]["rows"]
        rows.append(
            {
                "id": f"{site_id}_ROW",
                "zone": "@dynamic-origin",
                "slot_ids": [site_id],
                "entrance_pose": [
                    float(location["x"]),
                    float(location["y"]),
                    float(location["angle"]),
                ],
            }
        )
        # A cut-point pose is a legal parking position only when a fixed
        # resource covers it; otherwise layout compilation reduces it to a bare
        # relocation target and the self-taxi flow cannot park or serve there.
        # The covering resource is synthetic metadata, never an input field.
        fixed = payload["baseData"]["fixres"]
        cover_id = f"DYN_SUPPORT_{digest}"
        if not any(str(resource["id"]) == cover_id for resource in fixed):
            fixed.append(
                {
                    "id": cover_id,
                    "name": f"{site_id}-support",
                    "type": "DYN_ORIGIN_SUPPORT",
                    "zwids": [site_id],
                    "fzresid": "",
                    "time": "",
                }
            )
    aircraft["pointType"] = 1
    aircraft["scurSite"] = site_id
    return site_id


def _restore_mobile_resource_origins(
    payload: dict[str, Any],
    unavailable_resources: list[str],
) -> list[dict[str, Any]]:
    """Keep idle mobile resources at their cut-point site without teleporting."""
    sites = {
        str(site["ssitesID"]): site for site in payload["baseData"]["cursite"]
    }
    states = {
        str(state["id"]): state for state in payload["snapshot"]["resources"]
        if state.get("kind") == "moveres"
    }
    aircraft_types = payload["baseData"]["aircraft"]
    if not aircraft_types:
        raise InsufficientDynamicEvidence("baseData.aircraft 为空")
    fallback_kind = str(aircraft_types[0]["stype"])
    evidence = []
    for resource in payload["baseData"]["moveres"]:
        resource_id = str(resource["id"])
        state = states.get(resource_id)
        if state is None:
            raise InsufficientDynamicEvidence(
                f"{resource_id}: 快照缺少移动资源状态"
            )
        state_name = str(state.get("state") or "")
        location = state.get("location")
        if not isinstance(location, dict):
            raise InsufficientDynamicEvidence(
                f"{resource_id}: 快照缺少移动资源位姿"
            )
        # A mobile resource that is towing at the cut is paused where it stands.
        # Re-dispatching it from that pose covers the same remaining distance,
        # so the residual case does not teleport it back to its home site.
        paused = state_name not in {"idle", "empty"}
        original_site = sites[str(resource["cspos"])]
        original_location = original_site["location"]
        moved = any(
            abs(float(location[key]) - float(original_location[key])) > _EPS
            for key in ("x", "y", "angle")
        )
        if moved or paused:
            holder = {
                "sid": f"@resource:{resource_id}",
                "stype": fallback_kind,
                "location": copy.deepcopy(location),
                "pointType": 2,
                "scurSite": "",
            }
            site_id = _synthetic_origin_site(payload, holder)
            resource["cspos"] = site_id
            evidence.append(
                {
                    "resourceID": resource_id,
                    "originSiteID": site_id,
                    "unavailable": resource_id in set(unavailable_resources),
                    "pausedState": state_name if paused else None,
                }
            )
        elif resource_id in set(unavailable_resources):
            evidence.append(
                {
                    "resourceID": resource_id,
                    "originSiteID": str(resource["cspos"]),
                    "unavailable": True,
                }
            )
    return evidence


def _clone_residual_jobs(
    payload: dict[str, Any],
    layout: dict[str, Any],
    cutoff: float,
) -> dict[str, list[str]]:
    jobs = _source_jobs(payload)
    clones: list[dict[str, Any]] = []
    clones_by_original: dict[str, list[str]] = {}
    clone_mutex_targets: dict[str, list[str]] = {}
    residual_original_job_ids = {
        str(task["jobID"])
        for aircraft in layout["aircrafts"]
        for task in aircraft.get("tasks", [])
    }
    for aircraft in layout["aircrafts"]:
        aircraft_id = str(aircraft["sid"])
        tasks = aircraft.get("tasks", [])
        residual_job_ids = {str(task["jobID"]) for task in tasks}
        per_aircraft: dict[str, str] = {}
        active_wing = False
        for task in tasks:
            job_id = str(task["jobID"])
            start = float(task["startMin"])
            end = float(task["endMin"])
            active = start < cutoff - _EPS and end > cutoff + _EPS
            if job_id in {"W_FOLD", "W_UNFOLD"}:
                if active:
                    active_wing = True
                continue
            per_aircraft[job_id] = _residual_job_id(aircraft_id, task["taskID"], job_id)
        if active_wing:
            raise InsufficientDynamicEvidence(
                f"{aircraft_id}: 切点落在折展翼任务内部，首版缺少连续翼态进度变量"
            )
        for task in tasks:
            job_id = str(task["jobID"])
            if job_id in {"W_FOLD", "W_UNFOLD"}:
                continue
            clone_id = per_aircraft[job_id]
            definition = copy.deepcopy(jobs[job_id])
            definition["id"] = clone_id
            definition["vpreJobs"] = [
                per_aircraft.get(str(value), str(value))
                for value in definition.get("vpreJobs", [])
                if value and str(value) in residual_job_ids
            ]
            clone_mutex_targets[clone_id] = [
                str(value)
                for value in definition.get("vmutexJobs", [])
                if value
            ]
            definition["vmutexJobs"] = []
            start = float(task["startMin"])
            end = float(task["endMin"])
            active = start < cutoff - _EPS and end > cutoff + _EPS
            if active:
                definition["mtime"] = end - cutoff
            clones.append(definition)
            clones_by_original.setdefault(job_id, []).append(clone_id)
            task["jobID"] = clone_id
            task["taskType"] = definition["sname"]
            task["durationMin"] = float(definition["mtime"])
            task["requiredResourceTypes"] = list(
                definition.get("vneedResTypes", [])
            )
            task.pop("definition", None)
    for clone_ids in clones_by_original.values():
        clone_ids.sort()
    clones_by_id = {str(definition["id"]): definition for definition in clones}
    for clone_id, original_targets in clone_mutex_targets.items():
        expanded_targets = []
        for original_target in original_targets:
            target_clones = clones_by_original.get(original_target)
            if target_clones:
                expanded_targets.extend(target_clones)
            elif original_target in residual_original_job_ids:
                expanded_targets.append(original_target)
        clones_by_id[clone_id]["vmutexJobs"] = sorted(set(expanded_targets))
    payload["baseData"]["job"].extend(clones)
    profile = payload["baseData"]["geometry"]["static_schedule_v1"]
    expanded_mutex = copy.deepcopy(profile.get("global_mutex", []))
    seen_mutex = {
        frozenset(map(str, pair))
        for pair in expanded_mutex
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    }
    for pair in profile.get("global_mutex", []):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        left, right = map(str, pair)
        for left_clone in clones_by_original.get(left, [left]):
            for right_clone in clones_by_original.get(right, [right]):
                key = frozenset((left_clone, right_clone))
                if len(key) == 2 and key not in seen_mutex:
                    expanded_mutex.append([left_clone, right_clone])
                    seen_mutex.add(key)
    profile["global_mutex"] = expanded_mutex
    wing_requirements = copy.deepcopy(profile.get("task_wing_requirements", {}))
    for original_job_id, clone_ids in clones_by_original.items():
        requirement = wing_requirements.get(original_job_id)
        if requirement is None:
            continue
        for clone_id in clone_ids:
            wing_requirements[clone_id] = requirement
    profile["task_wing_requirements"] = wing_requirements
    return clones_by_original


def _resumed_movements(report, cutoff: float) -> dict[str, dict[str, Any]]:
    """Describe movements that are still running at the cut point.

    The residual model has no notion of a partially executed movement.  An
    aircraft caught in transit is therefore re-materialised at the destination
    of that movement and gated by its arrival time: the distance already
    travelled is not charged again, and the remaining duration is preserved as
    a ready-not-before bound instead of being silently dropped.
    """
    resumed: dict[str, dict[str, Any]] = {}
    for move in (getattr(report.plan, "movements", None) or {}).values():
        if not (move.start_min < cutoff < move.end_min):
            continue
        destination = None
        for node in reversed(tuple(getattr(move, "node_ids", ()) or ())):
            if str(node).startswith("slot:"):
                destination = str(node).removeprefix("slot:")
                break
        if destination is None or not destination:
            continue
        resumed[str(move.aircraft_id)] = {
            "kind": str(move.kind),
            "destinationSiteID": destination,
            "arrivalMin": float(move.end_min),
            "remainingMin": float(move.end_min) - cutoff,
        }
    return resumed


def _prepare_residual_input(
    report,
    event: dict[str, Any],
    cutoff: float,
    unavailable_resources: list[str],
    unavailable_sites: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = build_contingency_input(
        report,
        cutoff,
        unavailable_resources=unavailable_resources,
        unavailable_sites=unavailable_sites,
    )
    mobile_origins = _restore_mobile_resource_origins(
        payload, unavailable_resources
    )
    _batch, layout = _selected_layout(payload, report)
    launch_tasks, launch_starts = _launch_identity(report)
    waves = _baseline_waves(report, launch_tasks)
    old_to_new, old_task_to_new, replacement_evidence = _apply_replacements(
        payload,
        layout,
        event,
        cutoff,
        report,
        launch_tasks,
        launch_starts,
        waves,
    )
    _rewrite_static_aircraft_keys(payload, old_to_new)
    source_jobs = _source_jobs(payload)
    removed = []
    resumed_moves = _resumed_movements(report, cutoff)
    ready_not_before: dict[str, float] = {}
    for aircraft in list(layout["aircrafts"]):
        aircraft_id = str(aircraft["sid"])
        original_id = next(
            (
                old_id
                for old_id, new_id in old_to_new.items()
                if new_id == aircraft_id
            ),
            aircraft_id,
        )
        state = next(
            (
                item
                for item in payload["snapshot"]["aircraft"]
                if old_to_new.get(str(item["sid"]), str(item["sid"])) == aircraft_id
            ),
            None,
        )
        for task in aircraft.get("tasks", []):
            start = float(task["startMin"])
            end = float(task["endMin"])
            job = source_jobs[str(task["jobID"])]
            launch = bool(job.get("bifOccupy"))
            if end <= cutoff + _EPS or (launch and start < cutoff - _EPS):
                task["statue"] = "1"
            else:
                task["statue"] = "0"
                task["TODotime"] = ""
                task["resourceID"] = ""
                task["auxResourceID"] = ""
                task["startTime"] = ""
                task["endTime"] = ""
                task["parameter"] = ""
        pending = [
            task for task in aircraft.get("tasks", [])
            if str(task.get("statue")) == "0"
        ]
        aircraft["tasks"] = aircraft.get("tasks", [])
        aircraft["takeoffTime"] = ""
        aircraft.pop("takeoffTimeMin", None)
        aircraft["landingTime"] = ""
        aircraft.pop("landingTimeMin", None)
        current_sites = {
            str(site["ssitesID"]): site for site in payload["baseData"]["cursite"]
        }
        resumed = resumed_moves.get(original_id)
        if resumed is not None and resumed["destinationSiteID"] in current_sites:
            aircraft["pointType"] = 1
            aircraft["scurSite"] = resumed["destinationSiteID"]
            aircraft["location"] = copy.deepcopy(
                current_sites[resumed["destinationSiteID"]]["location"]
            )
            ready_not_before[aircraft_id] = resumed["arrivalMin"]
        current_location = aircraft.get("location")
        if aircraft.get("pointType") == 2 and (pending or aircraft.get("launchRequired")):
            # The snapshot only recognises a declared site by its whole pose. An
            # active aircraft parked on a site with another heading keeps that
            # site, and its own heading, so its stands, resources and routes stay
            # the ones of the original plan.
            parked = next(
                (
                    site
                    for site in payload["baseData"]["cursite"]
                    if str(site["ssitesID"]) not in set(unavailable_sites)
                    and isinstance(current_location, dict)
                    and math.hypot(
                        float(site["location"]["x"]) - float(current_location["x"]),
                        float(site["location"]["y"]) - float(current_location["y"]),
                    )
                    <= 1e-6
                ),
                None,
            )
            if parked is not None:
                aircraft["pointType"] = 1
                aircraft["scurSite"] = str(parked["ssitesID"])
                if isinstance(state, dict):
                    state.update(pointType=1, scurSite=str(parked["ssitesID"]))
        current_site_id = str(aircraft.get("scurSite") or "")
        current_site = current_sites.get(current_site_id)
        current_location = aircraft.get("location")
        on_declared_site = (
            aircraft.get("pointType") == 1
            and current_site is not None
            and isinstance(current_location, dict)
        )
        if on_declared_site:
            site_location = current_site["location"]
            position_matches = (
                math.hypot(
                    float(current_location["x"]) - float(site_location["x"]),
                    float(current_location["y"]) - float(site_location["y"]),
                )
                <= 1e-6
            )
            heading_matches = (
                abs(
                    (
                        float(current_location["angle"])
                        - float(site_location["angle"])
                        + 180.0
                    )
                    % 360.0
                    - 180.0
                )
                <= 1e-6
            )
            if position_matches and heading_matches:
                aircraft["location"] = copy.deepcopy(site_location)
            elif position_matches:
                # The heading the aircraft actually has is kept; only the
                # position is normalised to the site's.
                aircraft["location"] = {
                    **copy.deepcopy(site_location),
                    "angle": float(current_location["angle"]),
                }
            else:
                _synthetic_origin_site(
                    payload,
                    aircraft,
                    preserve_site_interference=current_site is not None,
                )
        # An unavailable site must also leave the permitted launch-site list,
        # otherwise the residual keeps offering a site the event removed.
        launch_capable_sites = {
            str(site_id)
            for resource in payload["baseData"]["fixres"]
            if str(resource["id"]) not in set(unavailable_resources)
            and str(resource.get("type")) == "R_TO"
            for site_id in resource.get("zwids", [])
        }
        if isinstance(aircraft.get("eligibleFlightSites"), list):
            remaining = [
                str(site_id)
                for site_id in aircraft["eligibleFlightSites"]
                if str(site_id) not in set(unavailable_sites)
                and (not launch_capable_sites or str(site_id) in launch_capable_sites)
            ]
            if not remaining:
                raise InsufficientDynamicEvidence(
                    f"{aircraft_id}: 事件后没有可用起飞位"
                )
            aircraft["eligibleFlightSites"] = remaining
        if str(aircraft.get("flightSite") or "") in set(unavailable_sites):
            aircraft["flightSite"] = ""
        if (
            aircraft.get("pointType") == 2
            or (
                aircraft.get("pointType") == 1
                and current_site_id in set(unavailable_sites)
            )
        ):
            _synthetic_origin_site(
                payload,
                aircraft,
                preserve_site_interference=current_site is not None,
            )
        if not pending:
            if aircraft.get("pointType") == 0:
                layout["aircrafts"].remove(aircraft)
                removed.append(aircraft_id)
            else:
                aircraft["tasks"] = []
                aircraft["launchRequired"] = False
                for field in (
                    "flightSite",
                    "eligibleFlightSites",
                    "postOrder",
                    "arrivalTimeMin",
                    "preOrder",
                    "recoveryOrder",
                ):
                    aircraft.pop(field, None)
            continue
        if aircraft.get("pointType") == 0:
            original_id = next(
                (
                    old_id for old_id, new_id in old_to_new.items()
                    if new_id == aircraft_id
                ),
                aircraft_id,
            )
            row = report.plan.schedule.schedules.get(original_id)
            if row is None or row.recovery_start_min is None:
                raise InsufficientDynamicEvidence(
                    f"{aircraft_id}: 未上甲板飞机缺少 P⁰ 回收开始时刻"
                )
            aircraft["arrivalTimeMin"] = max(
                cutoff, float(row.recovery_start_min)
            )
        else:
            aircraft.pop("arrivalTimeMin", None)
            aircraft.pop("preOrder", None)
            aircraft.pop("recoveryOrder", None)
    frozen = payload["snapshot"]["frozenHistory"]
    no_remaining_obligations = not any(
        str(task.get("statue")) == "0"
        for aircraft in layout["aircrafts"]
        for task in aircraft.get("tasks", [])
    )
    if not layout["aircrafts"] and not no_remaining_obligations:
        raise InsufficientDynamicEvidence("残余义务没有对应的物理对象")
    residual_job_clones = _clone_residual_jobs(payload, layout, cutoff)
    original_waves = []
    residual_waves = []
    for wave in waves:
        original_pending_wave = [
            aircraft_id
            for aircraft_id in wave
            if launch_starts[aircraft_id] >= cutoff - _EPS
        ]
        if not original_pending_wave:
            continue
        pending_wave = [
            old_to_new.get(aircraft_id, aircraft_id)
            for aircraft_id in original_pending_wave
        ]
        tail = sorted(
            aircraft_id
            for aircraft_id in pending_wave
            if aircraft_id in set(old_to_new.values())
        )
        stable = [
            aircraft_id for aircraft_id in pending_wave if aircraft_id not in tail
        ]
        original_waves.append(original_pending_wave)
        residual_waves.append([*stable, *tail])
    order = [
        aircraft_id for wave in residual_waves for aircraft_id in wave
    ]
    by_aircraft = {str(item["sid"]): item for item in layout["aircrafts"]}
    for index, aircraft_id in enumerate(order, start=1):
        if aircraft_id not in by_aircraft:
            raise InsufficientDynamicEvidence(
                f"{aircraft_id}: 待放飞实例未进入残余场景"
            )
        by_aircraft[aircraft_id]["postOrder"] = index
        by_aircraft[aircraft_id]["launchRequired"] = True
    profile = payload["baseData"]["geometry"]["static_schedule_v1"]
    original_wave_interval = float(profile.get("launch_wave_interval_min", 0.0))
    active_ids = {
        str(aircraft["sid"])
        for aircraft in layout["aircrafts"]
        if aircraft.get("tasks")
    }
    inbound_ids = {
        str(aircraft["sid"])
        for aircraft in layout["aircrafts"]
        if aircraft.get("tasks") and aircraft.get("pointType") == 0
    }
    initial_ids = active_ids - inbound_ids
    if initial_ids and inbound_ids:
        initial_launch = initial_ids <= set(order)
        inbound_nonlaunch = not (inbound_ids & set(order))
        if not (initial_launch and inbound_nonlaunch):
            raise InsufficientDynamicEvidence(
                "切点形成的已上甲板/待回收混合残余状态超出现有静态混合轮转契约"
            )
        profile["launch_initial_after_recovery"] = True
    else:
        profile.pop("launch_initial_after_recovery", None)
    assignment_targets = {
        "recovery_slot_assignments": inbound_ids,
        "ready_slot_assignments": set(order),
        "terminal_slot_assignments": set(order),
        "terminal_heading_assignments": set(order),
    }
    for field, allowed in assignment_targets.items():
        values = profile.get(field)
        if isinstance(values, dict):
            profile[field] = {
                str(aircraft_id): value
                for aircraft_id, value in values.items()
                if str(aircraft_id) in allowed
                and (
                    field == "terminal_heading_assignments"
                    or str(value) not in set(unavailable_sites)
                )
            }
    if isinstance(profile.get("terminal_heading_assignments"), dict):
        terminal_slots = set(profile.get("terminal_slot_assignments", {}))
        profile["terminal_heading_assignments"] = {
            aircraft_id: value
            for aircraft_id, value in profile["terminal_heading_assignments"].items()
            if aircraft_id in terminal_slots
        }
    if isinstance(profile.get("ready_slot_ids"), list):
        profile["ready_slot_ids"] = [
            str(site_id) for site_id in profile["ready_slot_ids"]
            if str(site_id) not in set(unavailable_sites)
        ]
    # An aircraft caught mid-tow is already at (or about to reach) the launch
    # staging site where it warms up; that site is reported as a resumed site and
    # admitted as a pre-launch position when the residual scene is attached.
    resumed_sites = sorted(
        {
            str(info["destinationSiteID"])
            for info in resumed_moves.values()
            if str(info["destinationSiteID"]) not in set(unavailable_sites)
        }
    )
    if isinstance(profile.get("terminal_priority_order"), list):
        # The priority list may only name aircraft that still own a terminal
        # slot; an outage can drop that slot while leaving the aircraft pending.
        terminal_kept = set(profile.get("terminal_slot_assignments") or {})
        kept_priority = [
            str(aircraft_id)
            for aircraft_id in profile["terminal_priority_order"]
            if str(aircraft_id) in terminal_kept
        ]
        if kept_priority:
            profile["terminal_priority_order"] = kept_priority
        else:
            profile.pop("terminal_priority_order", None)
    batch_profile = payload["baseData"]["geometry"].get("batch")
    if isinstance(batch_profile, dict):
        batch_profile["launch_order"] = list(order)
    profile.pop("launch_wave_size", None)
    if residual_waves:
        profile["launch_wave_sizes"] = [len(wave) for wave in residual_waves]
        profile["launch_wave_interval_min"] = original_wave_interval
    else:
        profile.pop("launch_wave_sizes", None)
        profile.pop("launch_wave_interval_min", None)
    simulation = payload["baseData"]["geometry"]["simulation"]
    simulation["recovery_start_min"] = cutoff
    payload["curTime"] = ""
    payload.pop("curTimeMin", None)
    payload.pop("snapshot", None)
    payload.pop("optimizationObjectives", None)
    payload.pop("newJZJJbos", None)
    # Aircraft left on a cut-point synthetic origin are the only ones allowed to
    # take one extra departure-phase tow to another warm-up stand.  The outaged
    # stand itself remains unavailable and is never used for warm-up.  Retained
    # (non-departing) aircraft keep the ordinary relocation flow.
    extra_relocation = {
        str(aircraft["sid"]): str(aircraft["scurSite"])
        for aircraft in layout["aircrafts"]
        if str(aircraft["sid"]) in set(order)
        and str(aircraft.get("scurSite") or "").startswith("DYN_ORIGIN_")
    }
    dynamic_bounds = {
        old_to_new.get(aircraft_id, aircraft_id): launch_starts[aircraft_id]
        for wave in waves
        for aircraft_id in wave
        if launch_starts[aircraft_id] >= cutoff - _EPS
    }
    evidence = {
        "baseline": {
            "runDirectory": report.plan.scenario.metadata.get(
                "saved_replay", {}
            ).get("run_dir"),
            "scenarioPath": getattr(report, "scenario_path", None),
            "sourcePath": report.plan.scenario.metadata["layout_input"].get(
                "source_path"
            ),
            "sourceSHA256": report.plan.scenario.metadata["layout_input"].get(
                "source_sha256"
            ),
            "batchID": str(
                report.plan.scenario.metadata["layout_input"]["batch_id"]
            ),
            "layoutID": str(
                report.plan.scenario.metadata["layout_input"]["layout_id"]
            ),
            "execution": copy.deepcopy(getattr(report, "execution", {})),
        },
        "event": {
            "unavailableResourceIDs": unavailable_resources,
            "unavailableSiteIDs": unavailable_sites,
            "replacements": replacement_evidence,
            "mobileResourceOrigins": mobile_origins,
        },
        "frozenBoundary": {
            "rule": "end<=cut completed; start<cut<end in-progress; start>=cut pending",
            "cutoffMin": cutoff,
            "taskRecords": len(frozen.get("tasks", [])),
            "movementRecords": len(frozen.get("movements", [])),
            "tasks": copy.deepcopy(frozen.get("tasks", [])),
            "movements": copy.deepcopy(frozen.get("movements", [])),
        },
        "removedCompletedAircraft": removed,
        "residualJobClones": residual_job_clones,
        "baselineLaunchTaskIDs": {
            old_to_new.get(aircraft_id, aircraft_id): launch_tasks[aircraft_id]
            for wave in waves
            for aircraft_id in wave
            if launch_starts[aircraft_id] >= cutoff - _EPS
        },
        "launchIdentity": {
            old_to_new.get(aircraft_id, aircraft_id): {
                "candidateAircraftID": old_to_new.get(aircraft_id, aircraft_id),
                "candidateLaunchTaskID": old_task_to_new.get(
                    launch_tasks[aircraft_id], launch_tasks[aircraft_id]
                ),
                "originalAircraftID": aircraft_id,
                "originalLaunchTaskID": launch_tasks[aircraft_id],
                "waveIndex": wave_index,
            }
            for wave_index, wave in enumerate(waves, start=1)
            for aircraft_id in wave
            if launch_starts[aircraft_id] >= cutoff - _EPS
        },
        "baselineLaunchUpperBoundsMin": dynamic_bounds,
        "originalResidualWaves": original_waves,
        "residualLaunchWaves": residual_waves,
        "residualLaunchWaveSizes": [len(wave) for wave in residual_waves],
        "launchWaveIntervalMin": original_wave_interval,
        "noRemainingObligations": no_remaining_obligations,
        "resumedMovements": copy.deepcopy(resumed_moves),
        "resumedSiteIDs": list(resumed_sites),
        "readyNotBeforeMin": dict(ready_not_before),
        "extraRelocation": dict(extra_relocation),
    }
    return payload, evidence


def _residual_job_id(aircraft_id: str, task_id: Any, job_id: str) -> str:
    """The name ``_clone_residual_jobs`` gives one remaining job instance."""
    digest = hashlib.sha256(
        json.dumps(
            ["dynamic-reschedule-v1", aircraft_id, str(task_id), job_id],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:24]
    return f"DYN_{digest}"


def _plan_movements(plan) -> list[Any]:
    """The plan's complete movements, oldest first; anything else is ignored.

    The anchor is only an order to try first, so a plan that does not carry
    real movement records yields none rather than an error.
    """
    values = getattr(getattr(plan, "movements", None), "values", None)
    rows = []
    for move in (values() if callable(values) else ()):
        try:
            start = float(move.start_min)
            poses = tuple(move.poses)
            kind = str(move.kind)
            if kind != "landing" and poses and math.isfinite(start):
                rows.append((start, str(move.aircraft_id), kind, move))
        except (AttributeError, TypeError, ValueError):
            continue
    return [row[3] for row in sorted(rows, key=lambda row: row[:3])]


def _pose_is_at(pose, location: dict[str, Any], tolerance: float) -> bool:
    heading = abs(
        (pose.heading_deg - float(location["angle"]) + 180.0) % 360.0 - 180.0
    )
    return (
        math.hypot(pose.x - float(location["x"]), pose.y - float(location["y"]))
        <= tolerance
        and heading <= tolerance
    )


def _p0_anchor(report, cutoff: float) -> dict[str, Any]:
    """What the original plan still does after the cut.

    Everything is offered to the solver as the first thing to try, so that a
    rescheduling without any disturbance continues the original plan exactly:
    when each aircraft was served and its jobs' minutes and resource instances,
    which moves and wing changes remain and when they happen, the paths it
    already found for them, where each aircraft warms up, and which aircraft
    has work under way.
    """
    plan = report.plan
    scene = plan.scenario
    serve_order: dict[str, float] = {}
    in_progress: list[str] = []
    jobs: dict[str, list[list[Any]]] = {}
    context = getattr(plan, "batch_context", None) or {}
    assignments = context.get("support_resource_assignments") or {}
    residual_names: dict[tuple[str, str], str] = {}
    meta = scene.metadata.get("layout_input") or {}
    for batch in meta.get("source_payload", {}).get("batches", ()):
        if str(batch.get("batchID")) != str(meta.get("batch_id")):
            continue
        for layout in batch.get("layouts", ()):
            if str(layout.get("layoutID")) != str(meta.get("layout_id")):
                continue
            for aircraft in layout.get("aircrafts", ()):
                for task in aircraft.get("tasks", ()):
                    job_id = str(task["jobID"])
                    if job_id not in {"W_FOLD", "W_UNFOLD"}:
                        key = str(aircraft["sid"]), job_id
                        residual_names[key] = _residual_job_id(
                            key[0], task["taskID"], job_id
                        )
    for aircraft_id, row in plan.schedule.schedules.items():
        pending = sorted(
            (job for job, end in row.task_ends.items() if end > cutoff + _EPS),
            key=lambda job: (row.task_starts[job], job),
        )
        if not pending:
            # Nothing left to service; the original plan only had to count it as served.
            serve_order[str(aircraft_id)] = float(cutoff)
            continue
        serve_order[str(aircraft_id)] = max(min(row.task_starts.values()), float(cutoff))
        if row.task_starts[pending[0]] < cutoff - _EPS:
            in_progress.append(str(aircraft_id))
        named = [job for job in pending if (str(aircraft_id), job) in residual_names]
        if named:
            jobs[str(aircraft_id)] = [
                [
                    residual_names[str(aircraft_id), job],
                    float(row.task_starts[job]),
                    float(row.task_ends[job]),
                    sorted(str(value) for value in (assignments.get(aircraft_id) or {}).get(job, ())),
                ]
                for job in named
            ]
    movements = _plan_movements(plan)
    operations: list[list[Any]] = []
    for move in movements:
        if move.kind not in {"relocate", "relocate_step"} or move.start_min < cutoff - _EPS:
            continue
        target = next(
            (str(node).removeprefix("slot:") for node in reversed(tuple(move.node_ids or ()))
             if str(node).startswith("slot:")),
            None,
        )
        if target is not None:
            operations.append([float(move.start_min), "move", str(move.aircraft_id), target])
    for task in getattr(plan, "wing_tasks", ()) or ():
        if task.start_min >= cutoff - _EPS:
            operations.append([float(task.start_min), "wing", str(task.aircraft_id), str(task.to_form)])
    first_tow = min(
        (float(move.start_min) for move in movements
         if move.kind == "launch_tow" and move.start_min >= cutoff - _EPS),
        default=None,
    )
    if first_tow is not None:
        operations.append([first_tow, "depart", None, None])
    # The stand the original plan keeps each aircraft on until it leaves:
    # where its launch tow starts, or where its last remaining move ends.
    final_sites: dict[str, str] = {}
    for move in movements:
        if move.kind not in {"relocate", "relocate_step", "launch_tow"}:
            continue
        stands = [str(node).removeprefix("slot:") for node in move.node_ids if str(node).startswith("slot:")]
        if move.kind == "launch_tow":
            if stands and move.start_min >= cutoff - _EPS:
                final_sites[str(move.aircraft_id)] = stands[0]
        elif stands and move.start_min >= cutoff - _EPS:
            final_sites[str(move.aircraft_id)] = stands[-1]
    operations.sort(key=lambda row: (row[0], row[1], str(row[2])))
    paths: list[list[Any]] = []
    runways = {runway.id: runway for runway in getattr(scene, "runways", ()) or ()}
    straight_min = getattr(scene, "launch_final_straight_m", None)
    for move in movements:
        if move.start_min < cutoff - _EPS or len(move.poses) < 2:
            continue
        start, finish = move.poses[0], move.poses[-1]
        poses, length, duration = move.poses, float(move.length_m), float(move.end_min - move.start_min)
        forward, form = 0, str(move.wing_form or "unfolded")
        if move.kind == "launch":
            # The launch taxi is a planned route plus a straight final approach.
            runway = runways.get(str(move.runway_id))
            if runway is None or straight_min is None:
                continue
            goal = runway.entry_pose
            distance = (0.0 if _pose_is_at(start, {"x": goal.x, "y": goal.y, "angle": goal.heading_deg}, 1e-7)
                        else float(straight_min))
            theta = math.radians(runway.heading_deg)
            approach = Pose(
                goal.x - distance * math.cos(theta),
                goal.y - distance * math.sin(theta),
                runway.heading_deg,
            )
            straight = _straight_poses(approach, distance, runway.heading_deg)
            cut = len(poses) - (len(straight) - 1)
            if cut < 1 or not _pose_is_at(
                poses[cut - 1], {"x": approach.x, "y": approach.y, "angle": approach.heading_deg}, 1e-6
            ):
                continue
            poses, length = poses[:cut], length - distance
            try:
                duration = length / scene.aircraft_type(str(move.aircraft_id)).speed_mps / 60.0
            except (AttributeError, KeyError, TypeError):
                continue
            finish, forward, form = approach, 1, "unfolded"
        elif move.kind not in {"relocate", "relocate_step", "launch_tow"}:
            continue
        paths.append([
            str(move.aircraft_id), form, forward,
            (start.x, start.y, start.heading_deg),
            (finish.x, finish.y, finish.heading_deg),
            tuple((pose.x, pose.y, pose.heading_deg) for pose in poses),
            length, duration,
        ])
    warm: dict[str, str] = {}
    for aircraft_id, items in (context.get("ground_engine_events") or {}).items():
        sites = [item.get("site") for item in items if item.get("kind") == "warmup" and item.get("site")]
        if sites:
            warm[str(aircraft_id)] = str(sites[-1])
    return dict(
        serveOrderMin=serve_order,
        inProgressAircraftIDs=sorted(in_progress),
        anchorOperations=operations,
        launchWarmSites=warm,
        serveJobs=jobs,
        anchorPaths=paths,
        finalSites=final_sites,
    )


def _attach_dynamic_metadata(
    scene,
    cutoff: float,
    bounds: dict[str, float],
    wave_sizes: list[int],
    wave_interval_min: float,
    warmup_remaining: dict[str, float] | None = None,
    ready_not_before: dict[str, float] | None = None,
    resume_sites: list[str] | None = None,
    extra_relocation: dict[str, str] | None = None,
    anchor: dict[str, Any] | None = None,
) :
    metadata = copy.deepcopy(scene.metadata)
    if resume_sites:
        ready = [str(site_id) for site_id in metadata.get("static_ready_slot_ids") or ()]
        known = set(ready) | set(getattr(scene, "slot_by_id", {}))
        for site_id in resume_sites:
            if site_id in known and site_id not in ready:
                ready.append(site_id)
        metadata["static_ready_slot_ids"] = ready
    static_profile = copy.deepcopy(metadata.get("static_schedule_v1", {}))
    static_profile.pop("launch_wave_size", None)
    static_profile["launch_wave_sizes"] = list(wave_sizes)
    static_profile["launch_wave_interval_min"] = float(wave_interval_min)
    metadata["static_schedule_v1"] = static_profile
    profile = {
        "schema": "dynamic_reschedule_v1",
        "origin_offset_min": cutoff,
        "launch_upper_bounds_min": copy.deepcopy(bounds),
        "warmup_remaining_min": dict(warmup_remaining or {}),
        "ready_not_before_min": dict(ready_not_before or {}),
        "allow_extra_relocation": bool(extra_relocation),
        "extra_relocation_aircraft_ids": sorted(extra_relocation or {}),
        "extra_relocation_origin_sites": dict(extra_relocation or {}),
        "objective": ["min_max_advance", "min_total_advance"],
    }
    if anchor:
        # Only what the residual scene still knows is offered to the solver.
        known = set(scene.aircraft_by_id)
        slots = set(scene.slot_by_id)
        profile.update(
            serve_order_min={
                aircraft_id: float(value)
                for aircraft_id, value in anchor["serveOrderMin"].items()
                if aircraft_id in known
            },
            in_progress_aircraft_ids=[
                aircraft_id for aircraft_id in anchor["inProgressAircraftIDs"] if aircraft_id in known
            ],
            anchor_operations=[
                list(operation)
                for operation in anchor["anchorOperations"]
                if operation[1] == "depart"
                or (operation[2] in known and (operation[1] == "wing" or operation[3] in slots))
            ],
            launch_warm_sites={
                aircraft_id: site_id
                for aircraft_id, site_id in anchor["launchWarmSites"].items()
                if aircraft_id in known and site_id in slots
            },
            serve_jobs={
                aircraft_id: [list(job) for job in rows]
                for aircraft_id, rows in anchor.get("serveJobs", {}).items()
                if aircraft_id in known
                and all(job[0] in scene.aircraft_by_id[aircraft_id].tasks for job in rows)
            },
            anchor_paths=[
                list(path) for path in anchor.get("anchorPaths", ())
                if path[0] in known
            ],
            final_sites={
                aircraft_id: site_id
                for aircraft_id, site_id in anchor.get("finalSites", {}).items()
                if aircraft_id in known and site_id in slots
            },
        )
    metadata["dynamic_reschedule_v1"] = profile
    return replace(scene, metadata=metadata)


def _warmup_remaining(
    report,
    cutoff: float,
    upper_bounds: dict[str, float],
) -> dict[str, float]:
    """Carry warm-up already spent before the cut into the residual case.

    A launch whose engine run-up started before the event keeps that progress;
    restarting the full three-minute warm-up would silently delay an otherwise
    reproducible departure past its own upper bound.
    """
    events = report.plan.batch_context.get("ground_engine_events") or {}
    remaining: dict[str, float] = {}
    for aircraft_id in upper_bounds:
        runups = [
            event
            for event in events.get(str(aircraft_id), ())
            if event.get("kind") == "warmup"
        ]
        if not runups:
            continue
        start = min(float(event["start_min"]) for event in runups)
        end = max(float(event["end_min"]) for event in runups)
        if cutoff >= end:
            remaining[str(aircraft_id)] = 0.0
        elif cutoff > start:
            remaining[str(aircraft_id)] = max(0.0, end - cutoff)
        else:
            remaining[str(aircraft_id)] = max(0.0, end - start)
    return remaining


def _prove_outage_capacity(
    payload: dict[str, Any],
    bounds: dict[str, float],
    *,
    batch_id: str,
    layout_id: str,
) -> None:
    """Prove only deterministic empty resource-type or launch capability sets."""
    unavailable_resources = {
        str(value) for value in payload.get("unAaliResID", [])
    }
    unavailable_sites = {
        str(value) for value in payload.get("unAaliSiteID", [])
    }
    jobs = {
        str(definition["id"]): definition
        for definition in payload["baseData"]["job"]
    }
    available_resource_types = {
        str(resource["type"])
        for field in ("fixres", "moveres")
        for resource in payload["baseData"][field]
        if str(resource["id"]) not in unavailable_resources
    }
    batch = next(
        item for item in payload["batches"]
        if str(item["batchID"]) == str(batch_id)
    )
    layout = next(
        item for item in batch["layouts"]
        if str(item["layoutID"]) == str(layout_id)
    )
    for aircraft in layout["aircrafts"]:
        for task in aircraft.get("tasks", []):
            if str(task.get("statue", "0")) != "0":
                continue
            job_id = str(task["jobID"])
            for resource_type in jobs[job_id].get("vneedResTypes", []):
                resource_type = str(resource_type)
                if resource_type and resource_type not in available_resource_types:
                    proof = {
                        "kind": "resource_type_empty",
                        "aircraftID": str(aircraft["sid"]),
                        "taskID": str(task["taskID"]),
                        "jobID": job_id,
                        "resourceType": resource_type,
                    }
                    raise ProvenDynamicInfeasible(
                        f"{proof['taskID']}/{job_id}: 事件后资源类型 "
                        f"{resource_type} 没有任何可用实例",
                        proof,
                    )
    if not bounds:
        return
    launch_sites = {
        str(site["ssitesID"])
        for site in payload["baseData"]["cursite"]
        if site.get("bIsToSite")
        and str(site["ssitesID"]) not in unavailable_sites
    }
    covered_sites = {
        str(site_id)
        for resource in payload["baseData"]["fixres"]
        if str(resource["id"]) not in unavailable_resources
        and str(resource.get("type")) == "R_TO"
        for site_id in resource.get("zwids", [])
        if str(site_id) not in unavailable_sites
    }
    if not launch_sites.intersection(covered_sites):
        proof = {
            "kind": "launch_site_capacity_empty",
            "resourceType": "R_TO",
            "pendingLaunchAircraftIDs": sorted(bounds),
        }
        raise ProvenDynamicInfeasible(
            "事件后不存在由可用 R_TO 资源覆盖的可用起飞位，"
            "待放飞实例无法满足原计划放飞开始上界",
            proof,
        )


def _launch_evidence(
    report,
    cutoff: float,
    identities: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not bool(getattr(report, "feasible", False)) or report.plan is None:
        return {
            "entries": [],
            "issues": [],
            "maxAdvanceMin": None,
            "totalAdvanceMin": None,
            "upperBounds": "NOT_ESTABLISHED",
            "objectiveOrder": ["maxAdvanceMin", "totalAdvanceMin"],
            "objectiveProof": {
                "maxAdvance": "NOT_ESTABLISHED",
                "totalAdvance": "NOT_ESTABLISHED",
            },
        }
    metrics = dynamic_launch_metrics(report.plan)
    entries = []
    for item in metrics["entries"]:
        identity = identities.get(item["aircraft_id"], {})
        entries.append(
            {
                **identity,
                "aircraftID": item["aircraft_id"],
                "baselineStartMin": item["baseline_start_min"],
                "revisedStartMin": item["revised_start_min"],
                "advanceMin": item["advance_min"],
                "upperBoundSatisfied": True,
            }
        )
    passed = metrics["status"] == "PASS"
    zero = (
        passed
        and metrics["max_advance_min"] <= _EPS
        and metrics["total_advance_min"] <= _EPS
    )
    if zero:
        proof = "PROVEN_OPTIMAL"
    elif passed:
        proof = "BEST_CERTIFIED_WITNESS"
    else:
        proof = "NOT_ESTABLISHED"
    return {
        "entries": entries,
        "issues": list(metrics["issues"]),
        "maxAdvanceMin": metrics["max_advance_min"],
        "totalAdvanceMin": metrics["total_advance_min"],
        "upperBounds": metrics["status"],
        "objectiveOrder": ["maxAdvanceMin", "totalAdvanceMin"],
        "objectiveProof": {
            "maxAdvance": proof,
            "totalAdvance": proof,
        },
    }


def _unchanged_evaluation(
    report, cutoff: float
) -> tuple[dict[str, float], dict[str, Any]]:
    """Score P0's own continuation: every pending launch keeps its own bound."""
    launch_tasks, launch_starts = _launch_identity(report)
    bounds = {
        aircraft_id: start
        for aircraft_id, start in launch_starts.items()
        if start >= cutoff - _EPS
    }
    entries = []
    for aircraft_id in sorted(bounds):
        bound = bounds[aircraft_id]
        entries.append(
            {
                "candidateAircraftID": aircraft_id,
                "candidateLaunchTaskID": launch_tasks[aircraft_id],
                "originalAircraftID": aircraft_id,
                "originalLaunchTaskID": launch_tasks[aircraft_id],
                "aircraftID": aircraft_id,
                "baselineStartMin": bound,
                "revisedStartMin": bound,
                "advanceMin": 0.0,
                "upperBoundSatisfied": True,
            }
        )
    return bounds, {
        "entries": entries,
        "issues": [],
        "maxAdvanceMin": 0.0,
        "totalAdvanceMin": 0.0,
        "upperBounds": "PASS",
        "objectiveOrder": ["maxAdvanceMin", "totalAdvanceMin"],
        "objectiveProof": {
            "maxAdvance": "PROVEN_OPTIMAL",
            "totalAdvance": "PROVEN_OPTIMAL",
        },
    }


def _try_unchanged_continuation(
    report,
    cutoff: float,
    event: dict[str, Any],
    unavailable_resources: list[str],
    unavailable_sites: list[str],
) -> DynamicRescheduleResult | None:
    """Accept P0's own continuation when no event can invalidate it.

    Restricted to strictly zero events: a partial "does the event touch the
    tail" test is not sound yet, because it must also cover each pending
    launch's own reserved resource instance and launch site.
    """
    if event.get("newJZJJbos") or unavailable_resources or unavailable_sites:
        return None
    try:
        bounds, evaluation = _unchanged_evaluation(report, cutoff)
    except InsufficientDynamicEvidence:
        return None
    return DynamicRescheduleResult(
        FEASIBLE_WITNESS,
        cutoff,
        "原计划在切点后的执行未被事件触及，按零提前量沿用",
        {
            "continuation": "unchanged_original_plan",
            "cutoffMin": cutoff,
            "event": {
                "unavailableResourceIDs": [],
                "unavailableSiteIDs": [],
                "replacements": [],
            },
            "baselineLaunchUpperBoundsMin": bounds,
            "launchEvaluation": evaluation,
        },
        report=report,
    )


class _AuditWorkers:
    """Worker processes that evaluate one reload audit as one shard each.

    ``None`` is returned, and the audit stays in this process, when the pool
    cannot be used.  The audits themselves are not changed.
    """

    def __init__(self, workers: int):
        self.workers = max(1, int(workers))
        self.pool = None
        if self.workers >= 2:
            try:
                self.pool = multiprocessing.get_context("spawn").Pool(self.workers)
            except (OSError, ValueError):
                self.workers = 1

    def __call__(self, function, args):
        if self.pool is None:
            return None
        try:
            tasks = [
                self.pool.apply_async(function, (*args, shard, self.workers))
                for shard in range(self.workers)
            ]
            return [task.get() for task in tasks]
        except Exception:
            # A worker that could not run its shard says nothing about the plan.
            return None

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def _reload_workers() -> int:
    try:
        from .static_deck import _worker_count

        return _worker_count()
    except (ImportError, ValueError):
        return 1


def solve_dynamic_reschedule(
    baseline_report_or_run_dir,
    event_payload: str | Path | dict[str, Any],
    *,
    time_limit_seconds: float = 60.0,
    seed: int = 7,
    progress: Callable[[str], None] | None = None,
) -> DynamicRescheduleResult:
    """Solve one event-driven residual case through the static public entry.

    ``time_limit_seconds`` bounds the whole request: loading and re-auditing
    P0, building the residual case, searching and certifying it.  The search
    receives whatever is left, and ``evidence["timing"]`` lists the stages.
    """
    request_started = time.perf_counter()
    timing: dict[str, float] = {}
    result = _reschedule(
        baseline_report_or_run_dir,
        event_payload,
        deadline=request_started + max(0.0, float(time_limit_seconds)),
        timing=timing,
        seed=seed,
        progress=progress,
    )
    timing["request_seconds"] = time.perf_counter() - request_started
    result.evidence["timing"] = dict(timing)
    return result


def _reschedule(
    baseline_report_or_run_dir,
    event_payload: str | Path | dict[str, Any],
    *,
    deadline: float,
    timing: dict[str, float],
    seed: int,
    progress: Callable[[str], None] | None,
) -> DynamicRescheduleResult:
    try:
        event = _load_event(event_payload)
        began = time.perf_counter()
        workers = _AuditWorkers(_reload_workers())
        try:
            report = (
                baseline_report_or_run_dir
                if hasattr(baseline_report_or_run_dir, "plan")
                else load_saved_report(baseline_report_or_run_dir, _executor=workers)
            )
        finally:
            workers.close()
        timing["baseline_load_seconds"] = time.perf_counter() - began
        if not report.feasible or report.plan is None:
            raise InsufficientDynamicEvidence("P⁰ 必须是完整通过审计的静态方案")
        source = report.plan.scenario.metadata["layout_input"]["source_payload"]
        cutoff = _cutoff_minutes(event, source)
        resources = {
            str(item["id"])
            for field in ("fixres", "moveres")
            for item in source["baseData"][field]
        }
        sites = {
            str(item["ssitesID"]) for item in source["baseData"]["cursite"]
        }
        unavailable_resources = _id_list(
            event, "unAaliResID", resources
        )
        unavailable_sites = _id_list(event, "unAaliSiteID", sites)
        # Zero-deviation candidate first: when nothing invalidates P0's own
        # continuation, that continuation is already the optimal revision, so
        # re-searching the residual problem can only lose time.
        began = time.perf_counter()
        unchanged = _try_unchanged_continuation(
            report, cutoff, event, unavailable_resources, unavailable_sites
        )
        if unchanged is not None:
            timing["unchanged_continuation_seconds"] = time.perf_counter() - began
            return unchanged
        began = time.perf_counter()
        residual, evidence = _prepare_residual_input(
            report,
            event,
            cutoff,
            unavailable_resources,
            unavailable_sites,
        )
        selected = report.plan.scenario.metadata["layout_input"]
        _prove_outage_capacity(
            residual,
            evidence["baselineLaunchUpperBoundsMin"],
            batch_id=selected["batch_id"],
            layout_id=selected["layout_id"],
        )
        if evidence["noRemainingObligations"]:
            evidence["launchEvaluation"] = {
                "entries": [],
                "issues": [],
                "maxAdvanceMin": 0.0,
                "totalAdvanceMin": 0.0,
                "upperBounds": "PASS",
                "objectiveOrder": ["maxAdvanceMin", "totalAdvanceMin"],
                "objectiveProof": {
                    "maxAdvance": "PROVEN_OPTIMAL",
                    "totalAdvance": "PROVEN_OPTIMAL",
                },
            }
            return DynamicRescheduleResult(
                FEASIBLE_WITNESS,
                cutoff,
                "切点后无剩余义务，冻结历史与事件声明检查通过",
                evidence,
                residual_input=residual,
            )
        scene = compile_layout_input(
            residual,
            batch_id=selected["batch_id"],
            layout_id=selected["layout_id"],
        )
        scene = _attach_dynamic_metadata(
            scene,
            cutoff,
            evidence["baselineLaunchUpperBoundsMin"],
            evidence["residualLaunchWaveSizes"],
            evidence["launchWaveIntervalMin"],
            _warmup_remaining(
                report, cutoff, evidence["baselineLaunchUpperBoundsMin"]
            ),
            evidence.get("readyNotBeforeMin") or {},
            evidence.get("resumedSiteIDs") or [],
            evidence.get("extraRelocation") or {},
            _p0_anchor(report, cutoff),
        )
        timing["residual_build_seconds"] = time.perf_counter() - began
        # The search gets what is left of the request's own budget.
        budget = max(0.0, deadline - time.perf_counter() - _RESULT_RESERVE_SECONDS)
        timing["search_budget_seconds"] = budget
        began = time.perf_counter()
        try:
            solved = solve_with_algorithm(
                scene,
                algorithm="static_deck_v1",
                scenario_path="<dynamic-residual>",
                time_limit_seconds=budget,
                seed=int(seed),
                progress=progress,
            )
        except ValueError as error:
            # The static constructor rejects a residual scene it cannot build.
            # Keep the status machine intact: a deterministic capacity refusal is
            # evidence, anything else means the residual could not be represented.
            message = str(error)
            pending = sorted(evidence["baselineLaunchUpperBoundsMin"])
            capacity = {
                "没有可用的开车暖车位置": "launch_staging_capacity_empty",
                "没有全批允许的实际起飞位": "launch_site_capacity_empty",
            }
            for prefix, kind in capacity.items():
                if message.startswith(prefix):
                    raise ProvenDynamicInfeasible(
                        f"残余场景无法构造：{message}",
                        {"kind": kind, "pendingLaunchAircraftIDs": pending},
                    ) from error
            raise InsufficientDynamicEvidence(
                f"残余场景无法构造：{message}"
            ) from error
        timing["search_and_certification_seconds"] = time.perf_counter() - began
        began = time.perf_counter()
        launch = _launch_evidence(
            solved, cutoff, evidence.get("launchIdentity", {})
        )
        timing["launch_evidence_seconds"] = time.perf_counter() - began
        evidence["launchEvaluation"] = launch
        if solved.feasible and launch["upperBounds"] == "PASS":
            status = FEASIBLE_WITNESS
            message = "找到通过现有静态执行与物理审计、且满足逐次放飞上界的残余方案"
        else:
            allocation_status = str(
                getattr(getattr(solved, "allocation", None), "status", "")
            ).lower()
            if allocation_status == "infeasible":
                status = PROVEN_INFEASIBLE
                message = "底层精确分配阶段返回已证不可行"
            else:
                status = SEARCH_NOT_FOUND
                message = "有界搜索未找到通过完整认证的残余方案，不能据此证明不可行"
        return DynamicRescheduleResult(
            status,
            cutoff,
            message,
            evidence,
            report=solved,
            residual_input=residual,
        )
    except ProvenDynamicInfeasible as error:
        proof_evidence = copy.deepcopy(locals().get("evidence", {}))
        proof_evidence["infeasibilityProof"] = copy.deepcopy(error.evidence)
        return DynamicRescheduleResult(
            PROVEN_INFEASIBLE,
            locals().get("cutoff"),
            str(error),
            proof_evidence,
            residual_input=locals().get("residual"),
        )
    except InsufficientDynamicEvidence as error:
        return DynamicRescheduleResult(
            INSUFFICIENT_EVIDENCE,
            locals().get("cutoff"),
            str(error),
            {},
        )
    except (
        DynamicRescheduleError,
        LayoutInputError,
        SavedReportError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        return DynamicRescheduleResult(
            INVALID_INPUT,
            locals().get("cutoff"),
            str(error),
            {},
        )
