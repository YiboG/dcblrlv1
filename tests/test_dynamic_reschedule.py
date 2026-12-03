from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deck_rl_v2.allocator import AircraftSchedule, AllocationResult
from deck_rl_v2.dynamic_reschedule import (
    FEASIBLE_WITNESS,
    INVALID_INPUT,
    PROVEN_INFEASIBLE,
    SEARCH_NOT_FOUND,
    _attach_dynamic_metadata,
    _clone_residual_jobs,
    _launch_evidence,
    _launch_identity,
    _prepare_residual_input,
    solve_dynamic_reschedule,
)
from deck_rl_v2.layout_input import compile_layout_input
from deck_rl_v2.static_contract import dynamic_launch_metrics
from deck_rl_v2.static_contract import prepare as prepare_static_contract


SOURCE = (
    Path(__file__).resolve().parents[1]
    / ".bawooha-docs"
    / "系统院输入输出"
    / "算例"
    / "13ac_自由回收_无着舰必经点_BaseData资源.json"
)
AIRCRAFT_ID = "P09"
INITIAL_SITE = "G16"


def _case() -> tuple[object, dict, dict[str, tuple[float, float]]]:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    layout = payload["batches"][0]["layouts"][0]
    source_aircraft = next(
        item for item in layout["aircrafts"] if item["sid"] == AIRCRAFT_ID
    )
    jobs = {str(item["id"]): item for item in payload["baseData"]["job"]}
    launch_job = next(
        job_id
        for job_id, definition in jobs.items()
        if definition.get("bifOccupy")
        and AIRCRAFT_ID.startswith("P")
        and source_aircraft["stype"] in definition["vjzjTypes"]
    )
    required_jobs = {"A01", "A02", "A03", "A04", launch_job}
    aircraft = deepcopy(source_aircraft)
    aircraft["tasks"] = [
        deepcopy(task)
        for task in aircraft["tasks"]
        if str(task["jobID"]) in required_jobs
    ]
    aircraft.update(
        pointType=1,
        scurSite=INITIAL_SITE,
        location=None,
        ewingStatus="展开",
        postOrder=1,
        launchRequired=True,
    )
    for field in ("arrivalTimeMin", "landingTime", "preOrder", "recoveryOrder"):
        aircraft.pop(field, None)
    layout["aircrafts"] = [aircraft]
    layout["layoutID"] = "dynamic-reschedule-test"
    layout["type"] = 1

    geometry = payload["baseData"]["geometry"]
    geometry["batch"]["launch_order"] = [AIRCRAFT_ID]
    mutex = {
        tuple(sorted((job["id"], other)))
        for job in payload["baseData"]["job"]
        for other in job.get("vmutexJobs") or ()
        if other
    }
    geometry["static_schedule_v1"] = {
        "schema": "static_schedule_v1",
        "restricted_slot_ids": ["G08", "G09", "G10", "G11", "G12", "A09"],
        "global_mutex": [list(pair) for pair in sorted(mutex)],
        "recovery_rollout_exempt": True,
        "launch_wave_size": 1,
    }
    payload["unAaliResID"] = []
    payload["unAaliSiteID"] = []
    scene = compile_layout_input(payload)

    source = deepcopy(scene.metadata["layout_input"]["source_payload"])
    selected_layout = source["batches"][0]["layouts"][0]
    timeline: dict[str, tuple[float, float]] = {}
    clock = 0.0
    for task in selected_layout["aircrafts"][0]["tasks"]:
        duration = float(jobs[str(task["jobID"])]["mtime"])
        start = clock
        end = start + duration
        timeline[str(task["jobID"])] = (start, end)
        task.update(startMin=start, endMin=end, resourceIDs=[])
        clock = end
    launch_start, launch_end = timeline[launch_job]
    row = AircraftSchedule(
        aircraft_id=AIRCRAFT_ID,
        slot_id=INITIAL_SITE,
        runway_id="TO_INTERSECTION",
        recovery_start_min=0.0,
        recovery_end_min=0.0,
        task_starts={job_id: start for job_id, (start, _) in timeline.items()},
        task_ends={job_id: end for job_id, (_, end) in timeline.items()},
        support_end_min=launch_start,
        launch_move_start_min=launch_start,
        launch_move_end_min=launch_start,
        launch_start_min=launch_start,
        launch_end_min=launch_end,
        finish_min=launch_end,
        launch_slot_id=INITIAL_SITE,
    )
    allocation = AllocationResult(
        status="optimal",
        assignments={AIRCRAFT_ID: INITIAL_SITE},
        schedules={AIRCRAFT_ID: row},
        makespan_min=launch_end,
        objective=launch_end,
        best_bound=launch_end,
        solver="test",
        wall_seconds=0.0,
        travel={},
        launch_assignments={AIRCRAFT_ID: "TO_INTERSECTION"},
    )
    plan = SimpleNamespace(
        scenario=scene,
        schedule=allocation,
        batch_context={"launch_waves": [{"aircraft_ids": [AIRCRAFT_ID]}]},
    )
    report = SimpleNamespace(
        feasible=True,
        plan=plan,
        scenario_path="fixture-execution-scenario.yaml",
        execution={
            "schema": "deck.algorithm-execution.v1",
            "selected_algorithm": "static_deck_v1",
            "executed_algorithm": "static_deck_v1",
        },
    )

    snapshot_aircraft = deepcopy(selected_layout["aircrafts"][0])
    location = next(
        site["location"]
        for site in source["baseData"]["cursite"]
        if str(site["ssitesID"]) == INITIAL_SITE
    )
    snapshot_aircraft["location"] = deepcopy(location)
    snapshot_aircraft["scurSite"] = INITIAL_SITE
    snapshot_aircraft["pointType"] = 1
    snapshot_aircraft["ewingStatus"] = "unfolded"
    selected_layout["aircrafts"][0].update(
        location=deepcopy(location),
        scurSite=INITIAL_SITE,
        pointType=1,
        ewingStatus="unfolded",
    )
    state = {
        "sid": AIRCRAFT_ID,
        "stype": snapshot_aircraft["stype"],
        "state": "parked",
        "pointType": 1,
        "scurSite": INITIAL_SITE,
        "location": deepcopy(location),
        "ewingStatus": "unfolded",
        "activeMovements": [],
        "tasks": deepcopy(snapshot_aircraft["tasks"]),
    }
    sites = {
        str(site["ssitesID"]): site for site in source["baseData"]["cursite"]
    }
    resource_states = [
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
    ]
    source["snapshot"] = {
        "schema": "layout-replay-snapshot/1",
        "timeMin": 0.0,
        "aircraft": [state],
        "resources": resource_states,
        "frozenHistory": {"movements": [], "tasks": []},
    }
    return report, source, timeline


def _install_snapshot(monkeypatch, snapshot: dict) -> None:
    from deck_rl_v2 import dynamic_reschedule as module

    def build(_report, cutoff, *, unavailable_resources=(), unavailable_sites=(), **_):
        result = deepcopy(snapshot)
        result["curTimeMin"] = cutoff
        result["unAaliResID"] = list(unavailable_resources)
        result["unAaliSiteID"] = list(unavailable_sites)
        return result

    monkeypatch.setattr(module, "build_contingency_input", build)


def _residual(monkeypatch, cutoff: float, *, resources=(), sites=(), event=None):
    report, snapshot, timeline = _case()
    _install_snapshot(monkeypatch, snapshot)
    payload, evidence = _prepare_residual_input(
        report,
        event or {},
        cutoff,
        list(resources),
        list(sites),
    )
    return report, payload, evidence, timeline


def _replacement_event(snapshot: dict) -> dict:
    aircraft = snapshot["batches"][0]["layouts"][0]["aircrafts"][0]
    jobs = {str(item["id"]): item for item in snapshot["baseData"]["job"]}
    launch_task = next(
        task
        for task in aircraft["tasks"]
        if jobs[str(task["jobID"])].get("bifOccupy")
    )
    links = [
        {"originalTaskID": task["taskID"], "newTaskID": f"NEW:{index}"}
        for index, task in enumerate(aircraft["tasks"], 1)
    ]
    return {
        "newJZJJbos": [
            {
                "replacementID": "replace-p09",
                "affectedWaveLaunchTaskIDs": [launch_task["taskID"]],
                "replacedAircraft": [
                    {"sid": AIRCRAFT_ID, "launchTaskID": launch_task["taskID"]}
                ],
                "newAircraft": [
                    {
                        "sid": "N09",
                        "stype": aircraft["stype"],
                        "tasks": [
                            {"taskID": link["newTaskID"]} for link in links
                        ],
                    }
                ],
                "taskLinks": links,
            }
        ]
    }


def test_cutoff_settles_completion_before_same_time_start(monkeypatch) -> None:
    _, payload, _, timeline = _residual(monkeypatch, _case()[2]["A02"][0])
    tasks = payload["batches"][0]["layouts"][0]["aircrafts"][0]["tasks"]
    by_original = {task["taskID"].rsplit(":", 1)[-1]: task for task in tasks}
    assert by_original["A01"]["statue"] == "1"
    assert by_original["A02"]["statue"] == "0"
    definitions = {str(item["id"]): item for item in payload["baseData"]["job"]}
    assert definitions[by_original["A02"]["jobID"]]["mtime"] == pytest.approx(
        timeline["A02"][1] - timeline["A02"][0]
    )


def test_launch_identity_ignores_nonlaunch_stay_aircraft() -> None:
    report, _, _ = _case()
    selected = report.plan.scenario.metadata["layout_input"]
    selected["launch_job_ids"]["P_STAY"] = []
    selected["task_instances"]["P_STAY"] = []
    task_ids, starts = _launch_identity(report)
    assert set(task_ids) == {AIRCRAFT_ID}
    assert set(starts) == {AIRCRAFT_ID}


def test_in_progress_task_keeps_only_remaining_work(monkeypatch) -> None:
    report, snapshot, timeline = _case()
    cutoff = timeline["A02"][0] + 5.0
    _install_snapshot(monkeypatch, snapshot)
    payload, _, = _prepare_residual_input(report, {}, cutoff, [], [])
    tasks = payload["batches"][0]["layouts"][0]["aircrafts"][0]["tasks"]
    task = next(item for item in tasks if item["taskID"].endswith(":A02"))
    definitions = {str(item["id"]): item for item in payload["baseData"]["job"]}
    assert task["statue"] == "0"
    assert definitions[task["jobID"]]["mtime"] == pytest.approx(
        timeline["A02"][1] - cutoff
    )


def test_residual_clones_keep_global_mutex_and_wing_requirements(
    monkeypatch,
) -> None:
    report, snapshot, _ = _case()
    profile = snapshot["baseData"]["geometry"]["static_schedule_v1"]
    profile["task_wing_requirements"] = {"A01": "folded"}
    _install_snapshot(monkeypatch, snapshot)
    payload, evidence = _prepare_residual_input(report, {}, 0.0, [], [])
    clones = evidence["residualJobClones"]
    a01 = clones["A01"]
    a04 = clones["A04"]
    assert profile["global_mutex"]
    residual_profile = payload["baseData"]["geometry"]["static_schedule_v1"]
    assert {
        frozenset(pair) for pair in residual_profile["global_mutex"]
    } >= {
        frozenset((left, right))
        for left in a01
        for right in a04
    }
    prepared = prepare_static_contract(compile_layout_input(payload))
    requirements = prepared.metadata["static_task_wing_requirements"]
    assert all(requirements[clone_id] == "folded" for clone_id in a01)


def test_clone_mutex_expands_across_aircraft_and_wing_pairs() -> None:
    _, payload, _ = _case()
    layout = payload["batches"][0]["layouts"][0]
    second = deepcopy(layout["aircrafts"][0])
    second["sid"] = "P10"
    for task in second["tasks"]:
        task["taskID"] = "P10:" + str(task["taskID"])
        task["aircraftID"] = "P10"
    layout["aircrafts"].append(second)
    profile = payload["baseData"]["geometry"]["static_schedule_v1"]
    profile["global_mutex"].append(["W_FOLD", "A01"])
    clones = _clone_residual_jobs(payload, layout, 0.0)
    jobs = {
        str(definition["id"]): definition
        for definition in payload["baseData"]["job"]
    }
    a01_clones = clones["A01"]
    a04_clones = clones["A04"]
    assert len(a01_clones) == len(a04_clones) == 2
    for clone_id in a01_clones:
        assert set(jobs[clone_id]["vmutexJobs"]) >= set(a04_clones)
    mutex_pairs = {
        frozenset(pair) for pair in profile["global_mutex"]
    }
    assert frozenset(("W_FOLD", "A01")) in mutex_pairs
    assert all(
        frozenset(("W_FOLD", clone_id)) in mutex_pairs
        for clone_id in a01_clones
    )


def test_resource_and_current_site_outages_survive_residual_compile(monkeypatch) -> None:
    report, snapshot, timeline = _case()
    resource_id = str(snapshot["baseData"]["fixres"][0]["id"])
    original_site = next(
        deepcopy(item) for item in snapshot["baseData"]["cursite"]
        if item["ssitesID"] == INITIAL_SITE
    )
    cutoff = timeline["A02"][0]
    _install_snapshot(monkeypatch, snapshot)
    payload, evidence = _prepare_residual_input(
        report, {}, cutoff, [resource_id], [INITIAL_SITE]
    )
    scene = compile_layout_input(payload)
    assert scene.metadata["layout_input"]["unavailable_resource_ids"] == [resource_id]
    assert scene.metadata["layout_input"]["unavailable_site_ids"] == [INITIAL_SITE]
    assert scene.fleet[0].initial_slot.startswith("DYN_ORIGIN_")
    assert scene.fleet[0].initial_slot != INITIAL_SITE
    origin_site = next(
        item for item in payload["baseData"]["cursite"]
        if item["ssitesID"] == scene.fleet[0].initial_slot
    )
    for field in (
        "vexpandExpandCftSites",
        "vfoldFoldCftSites",
        "foldFoldCftSites",
        "vcftToSites",
        "vcftTosite",
        "cftLandSites",
    ):
        if field in original_site:
            assert origin_site[field] == original_site[field]
    assert evidence["event"]["unavailableResourceIDs"] == [resource_id]
    assert evidence["event"]["unavailableSiteIDs"] == [INITIAL_SITE]


def test_result_evidence_binds_baseline_and_complete_frozen_history(
    monkeypatch,
) -> None:
    report, snapshot, _ = _case()
    frozen_tasks = [{"taskID": "P09:A01", "executedUntilMin": 1.0}]
    frozen_movements = [
        {
            "aircraftID": AIRCRAFT_ID,
            "kind": "support_move",
            "startMin": 0.0,
            "endMin": 2.0,
            "executedUntilMin": 1.0,
        }
    ]
    snapshot["snapshot"]["frozenHistory"] = {
        "tasks": deepcopy(frozen_tasks),
        "movements": deepcopy(frozen_movements),
    }
    _install_snapshot(monkeypatch, snapshot)
    _, evidence = _prepare_residual_input(report, {}, 1.0, [], [])

    selected = report.plan.scenario.metadata["layout_input"]
    assert evidence["baseline"] == {
        "runDirectory": None,
        "scenarioPath": "fixture-execution-scenario.yaml",
        "sourcePath": selected["source_path"],
        "sourceSHA256": selected["source_sha256"],
        "batchID": selected["batch_id"],
        "layoutID": selected["layout_id"],
        "execution": report.execution,
    }
    assert evidence["frozenBoundary"]["taskRecords"] == 1
    assert evidence["frozenBoundary"]["movementRecords"] == 1
    assert evidence["frozenBoundary"]["tasks"] == frozen_tasks
    assert evidence["frozenBoundary"]["movements"] == frozen_movements


def test_cutoff_site_pose_roundoff_is_normalized(monkeypatch) -> None:
    report, snapshot, _ = _case()
    layout_aircraft = snapshot["batches"][0]["layouts"][0]["aircrafts"][0]
    layout_aircraft["location"]["x"] += 1e-12
    layout_aircraft["location"]["angle"] += 1e-12
    snapshot["snapshot"]["aircraft"][0]["location"] = deepcopy(
        layout_aircraft["location"]
    )
    _install_snapshot(monkeypatch, snapshot)
    payload, _ = _prepare_residual_input(report, {}, 0.0, [], [])
    aircraft = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    site = next(
        item for item in payload["baseData"]["cursite"]
        if item["ssitesID"] == INITIAL_SITE
    )
    assert aircraft["location"] == site["location"]
    assert aircraft["scurSite"] == INITIAL_SITE
    compile_layout_input(payload)


def test_completed_stay_aircraft_becomes_clean_static_occupant(
    monkeypatch,
) -> None:
    report, snapshot, _ = _case()
    layout = snapshot["batches"][0]["layouts"][0]
    stay = deepcopy(layout["aircrafts"][0])
    stay_site = next(
        item for item in snapshot["baseData"]["cursite"]
        if item["ssitesID"] != INITIAL_SITE and not item.get("bIsToSite")
    )
    stay.update(
        sid="P_STAY",
        scurSite=stay_site["ssitesID"],
        location=deepcopy(stay_site["location"]),
        pointType=1,
        launchRequired=False,
        arrivalTimeMin=0.0,
        preOrder=2,
        recoveryOrder=2,
    )
    for field in ("flightSite", "eligibleFlightSites", "postOrder"):
        stay.pop(field, None)
    stay["tasks"] = [deepcopy(stay["tasks"][0])]
    stay["tasks"][0].update(
        taskID="P_STAY:A01",
        aircraftID="P_STAY",
        startMin=0.0,
        endMin=0.5,
    )
    layout["aircrafts"].append(stay)
    snapshot["snapshot"]["aircraft"].append(
        {
            "sid": "P_STAY",
            "stype": stay["stype"],
            "state": "parked",
            "pointType": 1,
            "scurSite": stay["scurSite"],
            "location": deepcopy(stay["location"]),
            "ewingStatus": stay["ewingStatus"],
            "activeMovements": [],
            "tasks": deepcopy(stay["tasks"]),
        }
    )
    _install_snapshot(monkeypatch, snapshot)
    payload, _ = _prepare_residual_input(report, {}, 1.0, [], [])
    residual_stay = next(
        item for item in payload["batches"][0]["layouts"][0]["aircrafts"]
        if item["sid"] == "P_STAY"
    )
    assert residual_stay["tasks"] == []
    assert residual_stay["launchRequired"] is False
    for field in ("arrivalTimeMin", "preOrder", "recoveryOrder"):
        assert field not in residual_stay
    compile_layout_input(payload)


def test_replacement_inherits_cutoff_pose_and_moves_to_wave_tail(monkeypatch) -> None:
    report, snapshot, _ = _case()
    _install_snapshot(monkeypatch, snapshot)
    event = _replacement_event(snapshot)
    event["newJZJJbos"][0]["newAircraft"][0].update(
        pointType=2,
        scurSite="",
        location={"x": -1.0, "y": -2.0, "angle": 33.0},
        ewingStatus="folded",
        replayState="forged",
    )
    payload, evidence = _prepare_residual_input(report, event, 0.0, [], [])
    remaining = payload["batches"][0]["layouts"][0]["aircrafts"]
    new_aircraft = next(item for item in remaining if item["sid"] == "N09")
    assert new_aircraft["sid"] == "N09"
    assert new_aircraft["pointType"] == 1
    assert new_aircraft["scurSite"] == INITIAL_SITE
    assert new_aircraft["location"] == snapshot["batches"][0]["layouts"][0]["aircrafts"][0]["location"]
    assert new_aircraft["ewingStatus"] in {"展开", "unfolded"}
    assert new_aircraft.get("replayState") != "forged"
    original_launch_task_id = next(
        task["taskID"]
        for task in snapshot["batches"][0]["layouts"][0]["aircrafts"][0]["tasks"]
        if task["jobID"]
        == next(iter(report.plan.scenario.metadata["layout_input"]["launch_job_ids"][AIRCRAFT_ID]))
    )
    assert evidence["originalResidualWaves"] == [[AIRCRAFT_ID]]
    assert evidence["residualLaunchWaves"] == [["N09"]]
    assert evidence["baselineLaunchTaskIDs"] == {
        "N09": original_launch_task_id
    }
    assert evidence["launchIdentity"]["N09"]["originalLaunchTaskID"] == (
        original_launch_task_id
    )
    assert (
        evidence["launchIdentity"]["N09"]["candidateLaunchTaskID"]
        != original_launch_task_id
    )
    assert evidence["baselineLaunchUpperBoundsMin"] == {
        "N09": pytest.approx(next(iter(report.plan.schedule.schedules.values())).launch_start_min)
    }


def test_replacement_drops_already_settled_predecessors(monkeypatch) -> None:
    report, snapshot, timeline = _case()
    _install_snapshot(monkeypatch, snapshot)
    cutoff = timeline["A02"][0]
    event = _replacement_event(snapshot)
    group = event["newJZJJbos"][0]
    old_tasks = snapshot["batches"][0]["layouts"][0]["aircrafts"][0]["tasks"]
    settled_ids = {
        str(task["taskID"])
        for task in old_tasks
        if float(task["endMin"]) <= cutoff
    }
    retained_links = [
        link for link in group["taskLinks"]
        if link["originalTaskID"] not in settled_ids
    ]
    retained_new_ids = {link["newTaskID"] for link in retained_links}
    group["taskLinks"] = retained_links
    group["newAircraft"][0]["tasks"] = [
        task for task in group["newAircraft"][0]["tasks"]
        if task["taskID"] in retained_new_ids
    ]
    payload, evidence = _prepare_residual_input(
        report, event, cutoff, [], []
    )
    scene = compile_layout_input(payload)
    a02_clone = evidence["residualJobClones"]["A02"][0]
    assert scene.task_rules.precedence[a02_clone] == ()


def test_replacement_rejects_duplicate_old_launch_instance(monkeypatch) -> None:
    report, snapshot, _ = _case()
    _install_snapshot(monkeypatch, snapshot)
    event = _replacement_event(snapshot)
    duplicate = deepcopy(event["newJZJJbos"][0])
    duplicate["replacementID"] = "replace-p09-again"
    duplicate["newAircraft"][0]["sid"] = "N10"
    for link in duplicate["taskLinks"]:
        link["newTaskID"] = "DUP:" + link["newTaskID"]
    for task in duplicate["newAircraft"][0]["tasks"]:
        task["taskID"] = "DUP:" + task["taskID"]
    event["newJZJJbos"].append(duplicate)
    with pytest.raises(ValueError, match="重复"):
        _prepare_residual_input(report, event, 0.0, [], [])


def test_replacement_after_launch_start_has_insufficient_evidence(monkeypatch) -> None:
    report, snapshot, timeline = _case()
    _install_snapshot(monkeypatch, snapshot)
    launch_start = max(start for start, _ in timeline.values())
    with pytest.raises(ValueError, match="已开始放飞"):
        _prepare_residual_input(
            report,
            _replacement_event(snapshot),
            launch_start + 0.1,
            [],
            [],
        )


def test_dynamic_launch_metrics_use_start_upper_bound_and_empty_set() -> None:
    report, _, _ = _case()
    scene = _attach_dynamic_metadata(
        report.plan.scenario, 0.0, {AIRCRAFT_ID: 10.0}, [1], 0.0
    )
    row = next(iter(report.plan.schedule.schedules.values()))
    revised = row.__class__(**{**row.__dict__, "launch_start_min": 9.0})
    plan = SimpleNamespace(
        scenario=scene,
        schedule=SimpleNamespace(schedules={AIRCRAFT_ID: revised}),
    )
    metrics = dynamic_launch_metrics(plan)
    assert metrics["status"] == "PASS"
    assert metrics["max_advance_min"] == pytest.approx(1.0)
    assert metrics["total_advance_min"] == pytest.approx(1.0)

    empty_scene = _attach_dynamic_metadata(
        report.plan.scenario, 0.0, {}, [], 0.0
    )
    empty = dynamic_launch_metrics(
        SimpleNamespace(scenario=empty_scene, schedule=SimpleNamespace(schedules={}))
    )
    assert empty["status"] == "PASS"
    assert empty["max_advance_min"] == 0.0
    assert empty["total_advance_min"] == 0.0


def test_launch_evidence_proof_requires_a_certified_candidate() -> None:
    report, _, _ = _case()
    row = report.plan.schedule.schedules[AIRCRAFT_ID]
    scene = _attach_dynamic_metadata(
        report.plan.scenario,
        0.0,
        {AIRCRAFT_ID: row.launch_start_min},
        [1],
        0.0,
    )
    plan = SimpleNamespace(scenario=scene, schedule=report.plan.schedule)
    zero = _launch_evidence(
        SimpleNamespace(feasible=True, plan=plan),
        0.0,
        {},
    )
    assert zero["objectiveProof"] == {
        "maxAdvance": "PROVEN_OPTIMAL",
        "totalAdvance": "PROVEN_OPTIMAL",
    }

    earlier = row.__class__(
        **{**row.__dict__, "launch_start_min": row.launch_start_min - 1.0}
    )
    positive = _launch_evidence(
        SimpleNamespace(
            feasible=True,
            plan=SimpleNamespace(
                scenario=scene,
                schedule=SimpleNamespace(schedules={AIRCRAFT_ID: earlier}),
            ),
        ),
        0.0,
        {},
    )
    assert positive["objectiveProof"] == {
        "maxAdvance": "BEST_CERTIFIED_WITNESS",
        "totalAdvance": "BEST_CERTIFIED_WITNESS",
    }


def test_unknown_outage_is_invalid_input() -> None:
    report, _, _ = _case()
    result = solve_dynamic_reschedule(
        report,
        {"curTimeMin": 0.0, "unAaliResID": ["missing-resource"]},
        time_limit_seconds=0.01,
    )
    assert result.status == INVALID_INPUT
    assert "未知" in result.message


def test_event_read_errors_are_invalid_input(tmp_path: Path) -> None:
    report, _, _ = _case()
    missing = solve_dynamic_reschedule(report, tmp_path / "missing.json")
    assert missing.status == INVALID_INPUT
    non_object = tmp_path / "array.json"
    non_object.write_text("[]", encoding="utf-8")
    invalid = solve_dynamic_reschedule(report, non_object)
    assert invalid.status == INVALID_INPUT


def test_complete_ordinary_resource_type_outage_is_proven(
    monkeypatch,
) -> None:
    report, snapshot, _ = _case()
    _install_snapshot(monkeypatch, snapshot)
    unavailable = [
        str(resource["id"])
        for field in ("fixres", "moveres")
        for resource in snapshot["baseData"][field]
        if str(resource["type"]) == "DEV4"
    ]
    assert unavailable
    result = solve_dynamic_reschedule(
        report,
        {"curTimeMin": 0.0, "unAaliResID": unavailable},
        time_limit_seconds=0.01,
    )
    assert result.status == PROVEN_INFEASIBLE
    assert result.evidence["infeasibilityProof"]["resourceType"] == "DEV4"
    assert result.evidence["infeasibilityProof"]["taskID"].endswith(":A01")


@pytest.mark.parametrize(
    ("allocation_status", "expected"),
    [("infeasible", PROVEN_INFEASIBLE), ("timeout", SEARCH_NOT_FOUND)],
)
def test_solver_status_preserves_proof_boundary(
    monkeypatch, allocation_status: str, expected: str
) -> None:
    from deck_rl_v2 import dynamic_reschedule as module

    report, snapshot, _ = _case()
    event = {"curTimeMin": 0.0}
    bounds = {AIRCRAFT_ID: report.plan.schedule.schedules[AIRCRAFT_ID].launch_start_min}
    # This test pins the solver-status mapping, so the zero-event fast path must
    # not short-circuit it.
    monkeypatch.setattr(
        module, "_try_unchanged_continuation", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        module,
        "_prepare_residual_input",
        lambda *_args, **_kwargs: (
            deepcopy(snapshot),
            {
                "baselineLaunchUpperBoundsMin": bounds,
                "residualLaunchWaveSizes": [1],
                "launchWaveIntervalMin": 0.0,
                "noRemainingObligations": False,
                "launchIdentity": {
                    AIRCRAFT_ID: {
                        "candidateAircraftID": AIRCRAFT_ID,
                        "candidateLaunchTaskID": "launch",
                        "originalAircraftID": AIRCRAFT_ID,
                        "originalLaunchTaskID": "launch",
                        "waveIndex": 1,
                    }
                },
            },
        ),
    )
    failed = SimpleNamespace(
        feasible=False,
        plan=None,
        allocation=SimpleNamespace(status=allocation_status),
        wall_seconds=0.0,
        attempts=1,
    )
    selected = {}

    def solve(*_args, **kwargs):
        selected["algorithm"] = kwargs["algorithm"]
        return failed

    monkeypatch.setattr(module, "solve_with_algorithm", solve)
    result = solve_dynamic_reschedule(report, event, time_limit_seconds=0.01)
    assert result.status == expected, result.message
    assert selected["algorithm"] == "static_deck_v1"
    assert result.evidence["launchEvaluation"] == {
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

def test_zero_event_reuses_original_plan_without_search(monkeypatch) -> None:
    from deck_rl_v2 import dynamic_reschedule as module

    report, _snapshot, _ = _case()

    def boom(*_args, **_kwargs):
        raise AssertionError("zero events must not re-run the residual search")

    monkeypatch.setattr(module, "solve_with_algorithm", boom)
    result = solve_dynamic_reschedule(report, {"curTimeMin": 0.0}, time_limit_seconds=0.01)

    assert result.status == FEASIBLE_WITNESS
    assert result.evidence["continuation"] == "unchanged_original_plan"
    assert result.report is report
    evaluation = result.evidence["launchEvaluation"]
    assert evaluation["upperBounds"] == "PASS"
    assert evaluation["maxAdvanceMin"] == 0.0
    assert evaluation["totalAdvanceMin"] == 0.0
    assert [entry["advanceMin"] for entry in evaluation["entries"]] == [0.0]
