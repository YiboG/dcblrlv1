from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.original_interface_export import (
    LayoutProjection,
    build_original_interface_plan,
    write_original_interface_plan,
)


TOP_FIELDS = {
    "schemeID",
    "sceStartTime",
    "sceEndTime",
    "curTime",
    "timeIntervalArrival",
    "timeIntervalTransport",
    "timeIntervalDeparture",
    "timeIntervalLayout",
    "timeSpanDeparture",
    "unAaliSiteID",
    "unAaliResID",
    "baseData",
    "batches",
}
BASEDATA_FIELDS = {"aircraft", "cursite", "fixres", "moveres", "job", "path", "shipType"}
LAYOUT_FIELDS = {"layoutID", "name", "init", "type", "time", "order", "aircrafts"}
AIRCRAFT_FIELDS = {
    "sid",
    "stype",
    "vusableTimeIntervals",
    "ewingStatus",
    "scurSite",
    "pointType",
    "location",
    "tasks",
    "preOrder",
    "postOrder",
    "flightSite",
    "takeoffTime",
    "landingTime",
}
TASK_FIELDS = {
    "taskID",
    "taskType",
    "trigger",
    "statue",
    "TODotime",
    "resourceID",
    "auxResourceID",
    "startTime",
    "endTime",
    "jPeriod",
    "parameter",
}


def _job(job_id: str, name: str, period: int, resources: list[str]) -> dict:
    return {
        "id": job_id,
        "sname": name,
        "mtime": 1.0,
        "vneedResTypes": resources,
        "vpreJobs": [],
        "vmutexJobs": [],
        "vjzjTypes": ["A"],
        "bifOccupy": False,
        "jPeriod": period,
        "engineOn": period == 2,
        "engineOff": False,
        "needelec": False,
    }


def _task(task_id: str, task_type: str, period: str, trigger: list[str]) -> dict:
    return {
        "taskID": task_id,
        "taskType": task_type,
        "trigger": trigger,
        "statue": "0",
        "TODotime": "",
        "resourceID": "",
        "auxResourceID": "",
        "startTime": "",
        "endTime": "",
        "jPeriod": period,
        "parameter": "",
    }


def _aircraft(aircraft_id: str, tasks: list[dict]) -> dict:
    return {
        "sid": aircraft_id,
        "stype": "A",
        "vusableTimeIntervals": [],
        "ewingStatus": "展开",
        "scurSite": "G01",
        "pointType": 1,
        "location": None,
        "tasks": tasks,
        "preOrder": 0,
        "postOrder": 0,
        "flightSite": "",
        "takeoffTime": "",
        "landingTime": "",
    }


def _template() -> dict:
    prep = _task("template:P01:PREP", "准备", "飞行前准备阶段", [])
    taxi = _task(
        "template:P01:TAXI_TO_TAKEOFF",
        "滑出至起飞位",
        "起飞阶段",
        [prep["taskID"]],
    )
    launch = _task(
        "template:P01:LAUNCH",
        "放飞",
        "起飞阶段",
        [taxi["taskID"]],
    )
    return {
        "schemeID": "template",
        "sceStartTime": "",
        "sceEndTime": "",
        "curTime": "",
        "timeIntervalArrival": 0,
        "timeIntervalTransport": 0,
        "timeIntervalDeparture": 0,
        "timeIntervalLayout": 0,
        "timeSpanDeparture": 0,
        "unAaliSiteID": [],
        "unAaliResID": [],
        "baseData": {
            "aircraft": [{"stype": "A", "islideSpeed": 1, "iwgPullSpeed": 1, "iygPullSpeed": 1}],
            "cursite": [
                {"ssitesID": "G01"},
                {"ssitesID": "G02"},
                {"ssitesID": "G03"},
                {"ssitesID": "R1"},
            ],
            "fixres": [
                {"id": "FX1", "type": "DEV"},
                {"id": "FX2", "type": "DEV"},
                {"id": "FX3", "type": "DEV"},
                {"id": "TO1", "type": "R_TO"},
            ],
            "moveres": [],
            "job": [
                _job("PREP", "准备", 1, ["DEV"]),
                _job("TAXI_TO_TAKEOFF", "滑出至起飞位", 2, ["R_TO"]),
                _job("LAUNCH", "放飞", 2, ["R_TO"]),
            ],
            "path": [],
            "shipType": "TEST_SHIP",
        },
        "batches": [
            {
                "layouts": [
                    {
                        "layoutID": "template-layout",
                        "name": "模板",
                        "init": True,
                        "type": 1,
                        "time": "",
                        "order": 1,
                        "aircrafts": [
                            _aircraft("P01", [prep, taxi, launch]),
                            _aircraft("P02", []),
                        ],
                    }
                ]
            }
        ],
    }


def _movement(
    aircraft_id: str,
    kind: str,
    start: float,
    end: float,
    nodes: tuple[str, ...],
    poses: tuple[Pose, ...],
    *,
    runway_id: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        aircraft_id=aircraft_id,
        kind=kind,
        start_min=start,
        end_min=end,
        node_ids=nodes,
        poses=poses,
        runway_id=runway_id,
    )


def _report() -> SimpleNamespace:
    slots = {
        "G01": SimpleNamespace(id="G01", pose=Pose(0.0, 0.0, 0.0)),
        "G02": SimpleNamespace(id="G02", pose=Pose(10.0, 0.0, 0.0)),
        "G03": SimpleNamespace(id="G03", pose=Pose(20.0, 0.0, 0.0)),
    }
    scenario = SimpleNamespace(
        slots=tuple(slots.values()),
        slot_by_id=slots,
        fleet=(
            SimpleNamespace(id="P01", type_name="A"),
            SimpleNamespace(id="P02", type_name="A"),
        ),
    )
    movements = {
        "recovery:P02": _movement(
            "P02",
            "recovery",
            0.5,
            1.0,
            ("recovery_entry", "slot:G02"),
            (Pose(10.0, -2.0, 90.0), Pose(10.0, 0.0, 0.0)),
        ),
        "relocate:P01": _movement(
            "P01",
            "relocate",
            2.0,
            3.0,
            ("slot:G01", "slot:G03"),
            (Pose(0.0, 0.0, 0.0), Pose(20.0, 0.0, 45.0)),
        ),
        "launch:P01": _movement(
            "P01",
            "launch",
            6.0,
            7.0,
            ("slot:G03", "runway:R1"),
            (Pose(20.0, 0.0, 45.0), Pose(30.0, 0.0, 0.0)),
            runway_id="R1",
        ),
    }
    schedules = {
        "P01": SimpleNamespace(
            aircraft_id="P01",
            slot_id="G03",
            runway_id="R1",
            recovery_start_min=0.0,
            recovery_end_min=0.0,
            task_starts={"PREP": 3.0},
            task_ends={"PREP": 4.0},
            launch_move_start_min=6.0,
            launch_move_end_min=7.0,
            launch_start_min=7.0,
            launch_end_min=8.0,
            finish_min=8.0,
        ),
        "P02": SimpleNamespace(
            aircraft_id="P02",
            slot_id="G02",
            runway_id="",
            recovery_start_min=0.5,
            recovery_end_min=1.0,
            task_starts={},
            task_ends={},
            launch_move_start_min=None,
            launch_move_end_min=None,
            launch_start_min=None,
            launch_end_min=None,
            finish_min=1.0,
        ),
    }
    audits = {
        "static_schedule_audit": {"status": "PASS", "issues": []},
        "physical_constraints_audit": {"status": "PASS", "issues": []},
        "ground_engine_audit": {"status": "PASS", "issues": []},
        "rear_clearance_audit": {"status": "PASS", "conflicts": []},
        "static_job_audit": {
            "status": "PASS",
            "issues": [],
            "task_instances": [
                {
                    "taskID": "source:P01:PREP",
                    "jobID": "PREP",
                    "taskType": "准备",
                    "aircraftID": "P01",
                    "siteID": "G03",
                    "startMin": 3.0,
                    "endMin": 4.0,
                    "resourceIDs": ["FX1"],
                    "isLaunch": False,
                },
                {
                    "taskID": "source:P01:LAUNCH",
                    "jobID": "LAUNCH",
                    "taskType": "放飞",
                    "aircraftID": "P01",
                    "siteID": "R1",
                    "startMin": 7.0,
                    "endMin": 8.0,
                    "resourceIDs": ["TO1"],
                    "isLaunch": True,
                },
            ],
        },
    }
    plan = SimpleNamespace(
        valid=True,
        diagnostic_only=False,
        wing_tasks=(),
        makespan_min=8.0,
        scenario=scenario,
        movements=movements,
        schedule=SimpleNamespace(schedules=schedules),
        batch_context={
            "initial_slots": {"P01": "G01"},
            "initial_wings": {"P01": "unfolded", "P02": "unfolded"},
            "launch_order": ["P01"],
            "recovery_gate_min": 1.0,
            "service_gate_min": 5.0,
            "static_schedule_v1": {
                "terminal_slots": {"P01": "G03", "P02": "G02"},
                "terminal_headings": {"P01": 45.0, "P02": 0.0},
            },
            **audits,
        },
    )
    return SimpleNamespace(
        scenario=scenario,
        plan=plan,
        failure=None,
        audit=SimpleNamespace(ok=True),
        clearance=SimpleNamespace(ok=True, violations=()),
        feasible=True,
        execution={"status": "passed"},
    )


def _projection() -> tuple[LayoutProjection, ...]:
    return (
        LayoutProjection("recovery", "回收后布列", 2, 1.0),
        LayoutProjection(
            "support",
            "保障布列",
            0,
            3.0,
            advance_movements=("relocate:P01",),
            preparation_aircraft=("P01",),
        ),
        LayoutProjection("prelaunch", "起飞前布列", 1, 5.0),
    )


def _build(report: SimpleNamespace | None = None, projection=None) -> dict:
    return build_original_interface_plan(
        report or _report(),
        _template(),
        _projection() if projection is None else projection,
        scheme_id="fixture-plan",
        calendar_origin=datetime(2026, 12, 2),
    )


def _by_aircraft(layout: dict) -> dict[str, dict]:
    return {aircraft["sid"]: aircraft for aircraft in layout["aircrafts"]}


def test_builds_complete_original_interface_plan() -> None:
    result = _build()

    assert set(result) == TOP_FIELDS
    assert set(result["baseData"]) == BASEDATA_FIELDS
    assert result["sceStartTime"] == "2026-12-02 00:00:00.000"
    assert result["sceEndTime"] == "2026-12-02 00:08:00.000"
    assert result["curTime"] == "2026-12-02 00:01:00.000"

    layouts = result["batches"][0]["layouts"]
    assert [layout["type"] for layout in layouts] == [2, 0, 1]
    assert [layout["order"] for layout in layouts] == [1, 2, 3]
    assert [layout["init"] for layout in layouts] == [True, False, False]
    assert [layout["time"] for layout in layouts] == [
        "2026-12-02 00:01:00.000",
        "2026-12-02 00:03:00.000",
        "2026-12-02 00:05:00.000",
    ]
    assert all(set(layout) == LAYOUT_FIELDS for layout in layouts)
    assert all(
        set(aircraft) == AIRCRAFT_FIELDS
        for layout in layouts
        for aircraft in layout["aircrafts"]
    )

    recovery = _by_aircraft(layouts[0])
    assert recovery["P02"]["preOrder"] == 1
    assert recovery["P02"]["landingTime"] == "2026-12-02 00:00:30.000"
    assert recovery["P01"]["preOrder"] == 0
    assert recovery["P01"]["postOrder"] == 1
    assert recovery["P02"]["postOrder"] == 0

    support = _by_aircraft(layouts[1])
    assert support["P01"]["scurSite"] == "G03"
    assert support["P01"]["pointType"] == 2
    assert support["P01"]["location"] == {"x": 20.0, "y": 0.0, "angle": 45.0}
    assert support["P02"]["pointType"] == 1
    assert support["P02"]["location"] is None
    assert len(support["P01"]["tasks"]) == 1
    prep = support["P01"]["tasks"][0]
    assert set(prep) == TASK_FIELDS
    assert prep["taskType"] == "准备"
    assert prep["startTime"] == "2026-12-02 00:03:00.000"
    assert prep["endTime"] == "2026-12-02 00:04:00.000"
    assert prep["resourceID"] == "FX1"
    assert prep["auxResourceID"] == ""

    prelaunch = _by_aircraft(layouts[2])
    assert prelaunch["P01"]["postOrder"] == 1
    assert prelaunch["P01"]["flightSite"] == "R1"
    assert prelaunch["P01"]["takeoffTime"] == "2026-12-02 00:07:00.000"
    assert prelaunch["P02"]["postOrder"] == 0
    assert prelaunch["P02"]["flightSite"] == ""
    assert prelaunch["P02"]["takeoffTime"] == ""
    takeoff = prelaunch["P01"]["tasks"]
    assert [task["taskType"] for task in takeoff] == ["滑出至起飞位", "放飞"]
    assert [task["startTime"] for task in takeoff] == [
        "2026-12-02 00:06:00.000",
        "2026-12-02 00:07:00.000",
    ]
    assert [task["endTime"] for task in takeoff] == [
        "2026-12-02 00:07:00.000",
        "2026-12-02 00:08:00.000",
    ]
    assert [task["resourceID"] for task in takeoff] == ["TO1", "TO1"]
    assert all(set(task) == TASK_FIELDS for task in takeoff)


def test_write_is_deterministic(tmp_path) -> None:
    first = write_original_interface_plan(
        _report(),
        _template(),
        _projection(),
        scheme_id="fixture-plan",
        calendar_origin=datetime(2026, 12, 2),
        output=tmp_path / "first.json",
    )
    second = write_original_interface_plan(
        _report(),
        _template(),
        _projection(),
        scheme_id="fixture-plan",
        calendar_origin=datetime(2026, 12, 2),
        output=tmp_path / "second.json",
    )

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes().endswith(b"\n")


@pytest.mark.parametrize("mutation", ["diagnostic", "failed_audit"])
def test_rejects_non_certified_report(mutation: str) -> None:
    report = _report()
    if mutation == "diagnostic":
        report.plan.diagnostic_only = True
    else:
        report.plan.batch_context["physical_constraints_audit"] = {
            "status": "FAIL",
            "issues": ["fixture failure"],
        }

    with pytest.raises(ValueError):
        _build(report)


def test_rejects_projection_without_required_support_layout() -> None:
    projection = (_projection()[0], _projection()[2])

    with pytest.raises(ValueError):
        _build(projection=projection)


def test_rejects_omitted_preparation_task() -> None:
    projection = (
        _projection()[0],
        LayoutProjection("support", "保障布列", 0, 3.0, advance_movements=("relocate:P01",)),
        _projection()[2],
    )

    with pytest.raises(ValueError):
        _build(projection=projection)


def test_rejects_task_with_more_than_two_resources() -> None:
    report = _report()
    prep = report.plan.batch_context["static_job_audit"]["task_instances"][0]
    prep["resourceIDs"] = ["FX1", "FX2", "FX3"]

    with pytest.raises(ValueError):
        _build(report)
