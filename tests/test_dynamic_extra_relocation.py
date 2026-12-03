"""额外调运（失效暖机位→另一暖机位）的端到端动态残余用例。

单架 P05 在切点 5.0 分钟时停在 G14（已被事件声明失效），所有保障工序在
切点前完成、只剩放飞。自行滑行流程不允许在失效阵位暖机，因此残余必须：
1. 以切点位姿生成合成起点（并有合成固定资源使其成为合法保障位）；
2. 在离场阶段追加一次 `launch_tow` 到另一个可用暖机位；
3. 在该暖机位暖机，再以发动机开启的前进滑行到真实起飞位；
4. 通过现有的静态契约、移动链、净空和引擎审计。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from deck_rl_v2.allocator import AircraftSchedule, AllocationResult
from deck_rl_v2 import dynamic_reschedule as module
from deck_rl_v2.dynamic_reschedule import (
    FEASIBLE_WITNESS,
    _prepare_residual_input,
    solve_dynamic_reschedule,
)
from deck_rl_v2.layout_input import compile_layout_input

SOURCE = (
    Path(__file__).resolve().parents[1]
    / ".bawooha-docs"
    / "系统院输入输出"
    / "算例"
    / "13ac_自由回收_无着舰必经点_BaseData资源.json"
)
AIRCRAFT_ID = "P05"
INITIAL_SITE = "G14"
WARM_SITES = ["G01", "G03", "G04", "G05", "G10", "G14"]
CUTOFF = 5.0
LAUNCH_START = 20.0


def _case() -> tuple[object, dict]:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    layout = payload["batches"][0]["layouts"][0]
    source_aircraft = next(item for item in layout["aircrafts"] if item["sid"] == AIRCRAFT_ID)
    jobs = {str(item["id"]): item for item in payload["baseData"]["job"]}
    aircraft = deepcopy(source_aircraft)
    aircraft["tasks"] = [
        deepcopy(task)
        for task in aircraft["tasks"]
        if str(task["jobID"]) not in {"W_FOLD", "W_UNFOLD"}
    ]
    launch_job = next(
        str(task["jobID"]) for task in aircraft["tasks"]
        if jobs[str(task["jobID"])].get("bifOccupy")
    )
    aircraft.update(pointType=1, scurSite=INITIAL_SITE, location=None,
                    ewingStatus="展开", postOrder=1, launchRequired=True)
    for field in ("arrivalTimeMin", "landingTime", "preOrder", "recoveryOrder"):
        aircraft.pop(field, None)
    layout["aircrafts"] = [aircraft]
    layout["layoutID"] = "dynamic-extra-relocation-test"
    layout["type"] = 1
    geometry = payload["baseData"]["geometry"]
    geometry["batch"]["launch_order"] = [AIRCRAFT_ID]
    mutex = {
        tuple(sorted((job["id"], other)))
        for job in payload["baseData"]["job"]
        for other in job.get("vmutexJobs") or ()
        if other
    }
    for site in payload["baseData"]["cursite"]:
        site["bcanWarm"] = site["ssitesID"] in WARM_SITES
    geometry["static_schedule_v1"] = {
        "schema": "static_schedule_v1",
        "restricted_slot_ids": ["G08", "G09", "G10", "G11", "G12", "A09"],
        "global_mutex": [list(pair) for pair in sorted(mutex)],
        "recovery_rollout_exempt": True,
        "launch_wave_size": 1,
        "ground_movement_policy": "self_taxi_outside_support",
        "ready_slot_ids": list(WARM_SITES),
    }
    payload["unAaliResID"] = []
    payload["unAaliSiteID"] = []
    scene = compile_layout_input(payload)

    source = deepcopy(scene.metadata["layout_input"]["source_payload"])
    selected_layout = source["batches"][0]["layouts"][0]
    timeline: dict[str, tuple[float, float]] = {}
    clock = 0.0
    for task in selected_layout["aircrafts"][0]["tasks"]:
        if str(task["jobID"]) == launch_job:
            start, end = LAUNCH_START, LAUNCH_START + float(jobs[str(task["jobID"])]["mtime"])
        else:
            start, end = clock, clock + 1.0
            clock = end
        timeline[str(task["jobID"])] = (start, end)
        task.update(startMin=start, endMin=end, resourceIDs=[])
    launch_start, launch_end = timeline[launch_job]
    row = AircraftSchedule(
        aircraft_id=AIRCRAFT_ID, slot_id=INITIAL_SITE, runway_id="G18",
        recovery_start_min=0.0, recovery_end_min=0.0,
        task_starts={job_id: start for job_id, (start, _) in timeline.items()},
        task_ends={job_id: end for job_id, (_, end) in timeline.items()},
        support_end_min=launch_start, launch_move_start_min=launch_start,
        launch_move_end_min=launch_start, launch_start_min=launch_start,
        launch_end_min=launch_end, finish_min=launch_end, launch_slot_id="G18",
    )
    allocation = AllocationResult(
        status="optimal", assignments={AIRCRAFT_ID: INITIAL_SITE},
        schedules={AIRCRAFT_ID: row}, makespan_min=launch_end, objective=launch_end,
        best_bound=launch_end, solver="test", wall_seconds=0.0, travel={},
        launch_assignments={AIRCRAFT_ID: "G18"},
    )
    plan = SimpleNamespace(
        scenario=scene,
        schedule=allocation,
        batch_context={"launch_waves": [{"aircraft_ids": [AIRCRAFT_ID]}]},
    )
    report = SimpleNamespace(
        feasible=True, plan=plan, scenario_path="fixture-execution-scenario.yaml",
        execution={"schema": "deck.algorithm-execution.v1",
                   "selected_algorithm": "static_deck_v1",
                   "executed_algorithm": "static_deck_v1"},
    )
    location = next(site["location"] for site in source["baseData"]["cursite"]
                    if str(site["ssitesID"]) == INITIAL_SITE)
    selected_layout["aircrafts"][0].update(
        location=deepcopy(location), scurSite=INITIAL_SITE,
        pointType=1, ewingStatus="unfolded")
    state = {
        "sid": AIRCRAFT_ID,
        "stype": source_aircraft["stype"],
        "state": "parked",
        "pointType": 1,
        "scurSite": INITIAL_SITE,
        "location": deepcopy(location),
        "ewingStatus": "unfolded",
        "activeMovements": [],
        "tasks": deepcopy(selected_layout["aircrafts"][0]["tasks"]),
    }
    sites = {str(site["ssitesID"]): site for site in source["baseData"]["cursite"]}
    source["snapshot"] = {
        "schema": "layout-replay-snapshot/1",
        "timeMin": 0.0,
        "aircraft": [state],
        "resources": [
            {
                "id": str(resource["id"]),
                "type": str(resource["type"]),
                "kind": "moveres",
                "location": deepcopy(sites[str(resource["cspos"])]["location"]),
                "coverageSiteIDs": [],
                "state": "idle",
                "aircraftID": None,
                "taskIDs": [],
            }
            for resource in source["baseData"]["moveres"]
        ],
        "frozenHistory": {"movements": [], "tasks": []},
    }
    return report, source


def _install_snapshot(monkeypatch, snapshot: dict) -> None:
    def build(_report, time_min, *, unavailable_resources=(), unavailable_sites=(), **_):
        result = deepcopy(snapshot)
        result["curTimeMin"] = time_min
        result["unAaliResID"] = list(unavailable_resources)
        result["unAaliSiteID"] = list(unavailable_sites)
        return result

    monkeypatch.setattr(module, "build_contingency_input", build)


def test_synthetic_origin_gets_a_support_resource(monkeypatch) -> None:
    report, snapshot = _case()
    _install_snapshot(monkeypatch, snapshot)
    residual, evidence = _prepare_residual_input(report, {}, CUTOFF, [], [INITIAL_SITE])
    origin = evidence["extraRelocation"][AIRCRAFT_ID]
    assert origin.startswith("DYN_ORIGIN_")
    covering = [
        resource for resource in residual["baseData"]["fixres"]
        if resource["type"] != "R_TO" and origin in resource["zwids"]
    ]
    assert len(covering) == 1
    scene = compile_layout_input(
        residual,
        batch_id=report.plan.scenario.metadata["layout_input"]["batch_id"],
        layout_id=report.plan.scenario.metadata["layout_input"]["layout_id"],
    )
    assert "support_slot" in scene.slot_by_id[origin].roles
    assert set(scene.slot_by_id[INITIAL_SITE].roles) == {"unavailable"}


def test_sweep_sampling_stride_is_bounded_by_speed_and_clearance() -> None:
    from deck_rl_v2.batch_audit import _sweep_sample_stride

    # 1 m clearance, 2*0.75 m/s relative displacement: 5-frame sampling is safe
    # for a 1.2 s path frame spacing.
    assert _sweep_sample_stride(1.0, 0.75, 0.02, requested=5) == 5
    # A fast relative motion over a coarse frame exceeds the bound: per-frame.
    assert _sweep_sample_stride(1.0, 50.0, 0.02, requested=5) == 1
    # Ten-frame sampling is allowed only when every gap stays inside the bound.
    assert _sweep_sample_stride(1.0, 0.75, 0.002, requested=10) == 10
    assert _sweep_sample_stride(0.01, 0.75, 0.02, requested=5) == 1


def test_extra_tow_departs_from_failed_warm_site(monkeypatch) -> None:
    report, snapshot = _case()
    _install_snapshot(monkeypatch, snapshot)
    result = solve_dynamic_reschedule(
        report,
        {"curTimeMin": CUTOFF, "unAaliSiteID": [INITIAL_SITE]},
        time_limit_seconds=20.0,
        seed=7,
    )
    assert result.status == FEASIBLE_WITNESS, result.message
    plan = result.report.plan
    arrangements = plan.batch_context["ground_engine_arrangements"]
    extra = arrangements[AIRCRAFT_ID]["extraTow"]
    origin = result.evidence["extraRelocation"][AIRCRAFT_ID]
    assert extra["fromSite"] == origin
    assert extra["toSite"] == arrangements[AIRCRAFT_ID]["warmup_site"]
    assert extra["toSite"] in WARM_SITES and extra["toSite"] != INITIAL_SITE
    tows = [m for m in plan.movements.values()
            if m.aircraft_id == AIRCRAFT_ID and m.kind == "launch_tow"]
    assert len(tows) == 1
    tow = tows[0]
    assert tow.engine_on is False and tow.motion_model == "tow_reversible"
    warm = [event for event in plan.batch_context["ground_engine_events"][AIRCRAFT_ID]
            if event["kind"] == "warmup"]
    assert len(warm) == 1 and warm[0]["site"] == extra["toSite"]
    assert warm[0]["start_min"] >= tow.end_min - 1e-7
    taxi = next(m for m in plan.movements.values()
                if m.aircraft_id == AIRCRAFT_ID and m.kind == "launch")
    assert taxi.engine_on is True and taxi.motion_model == "taxi_forward"
    evaluation = result.evidence["launchEvaluation"]
    assert evaluation["upperBounds"] == "PASS"
    assert evaluation["entries"][0]["advanceMin"] == 0.0
