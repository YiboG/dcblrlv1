"""The residual search continues the original plan when nothing disturbed it."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.allocator import AircraftSchedule
from deck_rl_v2.dynamic_reschedule import (
    FEASIBLE_WITNESS,
    _p0_anchor,
    _prepare_residual_input,
    _residual_job_id,
    solve_dynamic_reschedule,
)
from deck_rl_v2.layout_input import compile_layout_input
from deck_rl_v2.mission import PlannedMovement
from deck_rl_v2.saved_report import load_saved_report
from deck_rl_v2.static_contract import dynamic_launch_metrics
from tests.test_dynamic_reschedule import INITIAL_SITE, _case


ROOT = Path(__file__).resolve().parents[1]
BASELINE = (
    ROOT / ".bawooha-docs/experiments/static-solver-speedup-20261205/artifacts/runs/final4-15-1"
)


def _row(aircraft_id: str, starts: dict, ends: dict) -> AircraftSchedule:
    return AircraftSchedule(
        aircraft_id=aircraft_id,
        slot_id="G01",
        runway_id="R",
        recovery_start_min=0.0,
        recovery_end_min=0.0,
        task_starts=dict(starts),
        task_ends=dict(ends),
        support_end_min=max(ends.values(), default=0.0),
        launch_move_start_min=30.0,
        launch_move_end_min=32.0,
        launch_start_min=32.0,
        launch_end_min=34.0,
        finish_min=34.0,
        launch_slot_id="W",
    )


def _report(movements=()) -> SimpleNamespace:
    plan = SimpleNamespace(
        schedule=SimpleNamespace(
            schedules={
                "P01": _row("P01", {"A01": 10.0, "A02": 20.0}, {"A01": 15.0, "A02": 25.0}),
                "P02": _row("P02", {}, {}),
            }
        ),
        batch_context={"support_resource_assignments": {"P01": {"A01": ["r2", "r1"], "A02": []}}},
        movements={f"m{index}": move for index, move in enumerate(movements)},
        wing_tasks=(),
        scenario=SimpleNamespace(
            metadata={},
            runways=(SimpleNamespace(id="R", entry_pose=Pose(55.0, 0.0, 0.0), heading_deg=0.0),),
            launch_final_straight_m=5.0,
            aircraft_type=lambda aircraft_id: SimpleNamespace(speed_mps=1.0),
        ),
    )
    return SimpleNamespace(feasible=True, plan=plan)


def test_anchor_lists_work_under_way_and_counts_idle_aircraft_as_served() -> None:
    anchor = _p0_anchor(_report(), 12.0)

    assert anchor["serveOrderMin"] == {"P01": 12.0, "P02": 12.0}
    assert anchor["inProgressAircraftIDs"] == ["P01"]
    assert anchor["anchorOperations"] == []
    assert anchor["anchorPaths"] == []
    # Without the source layout the residual job names are unknown, so no
    # job schedule is offered and the solver schedules the aircraft afresh.
    assert anchor["serveJobs"] == {}


def test_anchor_offers_remaining_moves_wings_and_warm_sites() -> None:
    tow = PlannedMovement(
        aircraft_id="P01", kind="relocate_step", start_min=26.0, end_min=27.0,
        poses=(Pose(0.0, 0.0, 0.0), Pose(5.0, 0.0, 0.0), Pose(10.0, 0.0, 30.0)), length_m=10.5,
        node_ids=("slot:G01", "slot:G02"), runway_id=None, wing_form="unfolded",
    )
    launch_tow = PlannedMovement(
        aircraft_id="P01", kind="launch_tow", start_min=30.0, end_min=31.0,
        poses=(Pose(10.0, 0.0, 30.0), Pose(50.0, 0.0, 0.0)), length_m=41.0,
        node_ids=("slot:G02", "slot:W"), runway_id=None, wing_form="unfolded",
    )
    launch = PlannedMovement(
        aircraft_id="P01", kind="launch", start_min=33.0, end_min=34.0,
        poses=tuple(Pose(50.0 + step, 0.0, 0.0) for step in range(6)), length_m=5.0,
        node_ids=("slot:W", "runway:R"), runway_id="R", wing_form="unfolded",
    )
    earlier = PlannedMovement(
        aircraft_id="P01", kind="relocate", start_min=5.0, end_min=6.0,
        poses=(Pose(0.0, 5.0, 0.0), Pose(0.0, 0.0, 0.0)), length_m=5.0,
        node_ids=("slot:G03", "slot:G01"), runway_id=None, wing_form="unfolded",
    )
    plan = _report((earlier, tow, launch_tow, launch)).plan
    plan.wing_tasks = (SimpleNamespace(start_min=28.0, aircraft_id="P01", to_form="folded"),)
    plan.batch_context["ground_engine_events"] = {
        "P01": [{"kind": "warmup", "start_min": 31.0, "end_min": 33.0, "site": "W"}],
    }

    anchor = _p0_anchor(SimpleNamespace(feasible=True, plan=plan), 12.0)

    assert anchor["anchorOperations"] == [
        [26.0, "move", "P01", "G02"], [28.0, "wing", "P01", "folded"], [30.0, "depart", None, None],
    ]
    assert anchor["launchWarmSites"] == {"P01": "W"}
    assert [(path[0], path[1], path[2]) for path in anchor["anchorPaths"]] == [
        ("P01", "unfolded", 0), ("P01", "unfolded", 0), ("P01", "unfolded", 1),
    ]
    first_tow, launch_tow_path, taxi = anchor["anchorPaths"]
    assert first_tow[3] == (0.0, 0.0, 0.0) and first_tow[4] == (10.0, 0.0, 30.0)
    assert first_tow[5] == ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (10.0, 0.0, 30.0))
    assert tuple(first_tow[6:]) == (10.5, 1.0)
    assert launch_tow_path[3] == (10.0, 0.0, 30.0)
    # The launch taxi is stored without its straight final approach.
    assert taxi[3] == (50.0, 0.0, 0.0) and taxi[4] == (50.0, 0.0, 0.0)
    assert tuple(taxi[5]) == ((50.0, 0.0, 0.0),) and tuple(taxi[6:]) == (0.0, 0.0)


def _clone_name(aircraft_id: str, task_id, job_id: str) -> str:
    digest = hashlib.sha256(
        json.dumps(["dynamic-reschedule-v1", aircraft_id, str(task_id), job_id], separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()[:24]
    return f"DYN_{digest}"


def test_anchor_job_schedule_uses_residual_job_names() -> None:
    report, _snapshot, timeline = _case()
    task_ids = {
        str(task["jobID"]): task["taskID"]
        for task in report.plan.scenario.metadata["layout_input"]["source_payload"]["batches"][0]
        ["layouts"][0]["aircrafts"][0]["tasks"]
    }
    cutoff = timeline["A02"][0] + 1.0
    assignments = report.plan.batch_context.setdefault("support_resource_assignments", {})
    assignments["P09"] = {"A01": ["r2", "r1"], "A02": [], "A03": ["r3"], "A04": ["r3"]}

    anchor = _p0_anchor(report, cutoff)

    pending = sorted(job for job, (_start, end) in timeline.items() if end > cutoff)
    assert [row[0] for row in anchor["serveJobs"]["P09"]] == [
        _clone_name("P09", task_ids[job], job) for job in pending
    ]
    assert [row[1:] for row in anchor["serveJobs"]["P09"]] == [
        [timeline[job][0], timeline[job][1], sorted(assignments["P09"].get(job, []))] for job in pending
    ]
    assert anchor["inProgressAircraftIDs"] == ["P09"]


def test_residual_job_name_is_the_clone_name() -> None:
    from deck_rl_v2.dynamic_reschedule import _clone_residual_jobs

    report, _snapshot, _timeline = _case()
    payload = report.plan.scenario.metadata["layout_input"]["source_payload"]
    layout = payload["batches"][0]["layouts"][0]
    for index, item in enumerate(layout["aircrafts"][0]["tasks"]):
        item.update(startMin=float(index), endMin=float(index) + 1.0)
    task = next(item for item in layout["aircrafts"][0]["tasks"] if str(item["jobID"]) == "A01")

    clones = _clone_residual_jobs(payload, layout, 0.0)

    assert clones[str("A01")] == [_clone_name("P09", task["taskID"], "A01")]
    assert clones[str("A01")] == [_residual_job_id("P09", task["taskID"], "A01")]


def test_aircraft_on_its_site_with_another_heading_keeps_site_and_heading() -> None:
    report, _snapshot, _timeline = _case()
    payload = report.plan.scenario.metadata["layout_input"]["source_payload"]
    site = next(
        item for item in payload["baseData"]["cursite"] if str(item["ssitesID"]) == INITIAL_SITE
    )
    turned = {**site["location"], "angle": float(site["location"]["angle"]) + 30.0}
    aircraft = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    aircraft.update(scurSite=INITIAL_SITE, pointType=1, location=dict(turned))

    scene = compile_layout_input(payload)

    assert scene.metadata["initial_heading_deg"] == {aircraft["sid"]: turned["angle"]}
    pose = scene.initial_pose(scene.aircraft_by_id[aircraft["sid"]])
    assert (pose.x, pose.y) == (scene.slot_by_id[INITIAL_SITE].pose.x, scene.slot_by_id[INITIAL_SITE].pose.y)
    assert math.isclose(pose.heading_deg, turned["angle"])


def test_declared_heading_leaves_no_override() -> None:
    report, _snapshot, _timeline = _case()
    payload = report.plan.scenario.metadata["layout_input"]["source_payload"]
    site = next(
        item for item in payload["baseData"]["cursite"] if str(item["ssitesID"]) == INITIAL_SITE
    )
    aircraft = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    aircraft.update(scurSite=INITIAL_SITE, pointType=1, location=dict(site["location"]))

    scene = compile_layout_input(payload)

    assert "initial_heading_deg" not in scene.metadata
    assert scene.initial_pose(scene.aircraft_by_id[aircraft["sid"]]) == scene.slot_by_id[INITIAL_SITE].pose


def test_request_budget_and_stage_timing_are_reported(monkeypatch) -> None:
    from deck_rl_v2 import dynamic_reschedule as dynamic
    from deck_rl_v2.dynamic_reschedule import INSUFFICIENT_EVIDENCE, InsufficientDynamicEvidence

    report = _report()
    report.plan.scenario.metadata["layout_input"] = {
        "source_payload": {"baseData": {"fixres": [], "moveres": [], "cursite": []}}
    }

    def refuse(*args, **kwargs):
        raise InsufficientDynamicEvidence("残余场景无法构造")

    monkeypatch.setattr(dynamic, "_prepare_residual_input", refuse)
    monkeypatch.setattr(dynamic, "_try_unchanged_continuation", lambda *args, **kwargs: None)
    result = solve_dynamic_reschedule(
        report, {"curTimeMin": 12.0, "unAaliResID": [], "unAaliSiteID": []}, time_limit_seconds=5.0
    )

    assert result.status == INSUFFICIENT_EVIDENCE
    timing = result.evidence["timing"]
    assert set(timing) >= {"baseline_load_seconds", "request_seconds"}
    assert 0.0 <= timing["baseline_load_seconds"] <= timing["request_seconds"] <= 5.0


@pytest.mark.skipif(not BASELINE.exists(), reason="十五机基线方案只在本机")
def test_fifteen_aircraft_original_plan_continuation_certifies_with_zero_advance() -> None:
    from deck_rl_v2.dynamic_reschedule import _attach_dynamic_metadata, _p0_anchor, _warmup_remaining
    from deck_rl_v2.algorithms import solve_with_algorithm

    report = load_saved_report(BASELINE)
    cutoff = 147.0
    event = {"curTimeMin": cutoff, "unAaliResID": [], "unAaliSiteID": []}
    residual, evidence = _prepare_residual_input(report, event, cutoff, [], [])
    selected = report.plan.scenario.metadata["layout_input"]
    scene = compile_layout_input(residual, batch_id=selected["batch_id"], layout_id=selected["layout_id"])
    bounds = evidence["baselineLaunchUpperBoundsMin"]
    scene = _attach_dynamic_metadata(
        scene, cutoff, bounds, evidence["residualLaunchWaveSizes"], evidence["launchWaveIntervalMin"],
        _warmup_remaining(report, cutoff, bounds), evidence.get("readyNotBeforeMin") or {},
        evidence.get("resumedSiteIDs") or [], evidence.get("extraRelocation") or {},
        _p0_anchor(report, cutoff),
    )

    solved = solve_with_algorithm(
        scene, algorithm="static_deck_v1", scenario_path="<test>", time_limit_seconds=90.0, seed=7
    )

    assert solved.feasible, getattr(solved.plan, "issues", None)
    optimisation = solved.plan.batch_context["optimization"]
    assert optimisation["termination_reason"] == "original_launch_times_kept"
    assert optimisation["statistics"].get("original_job_released", 0) == 0
    assert optimisation["cache"]["original_plan_path_reused"] > 0
    metrics = dynamic_launch_metrics(solved.plan)
    assert metrics["status"] == "PASS"
    assert metrics["max_advance_min"] == 0.0 and metrics["total_advance_min"] == 0.0
    # What the original plan still had to do keeps its minutes.
    original = {
        (move.aircraft_id, move.kind): move
        for move in report.plan.movements.values()
        if move.start_min >= cutoff and move.kind in {"relocate", "relocate_step"}
    }
    revised = {
        (move.aircraft_id, move.kind): move
        for move in solved.plan.movements.values()
        if move.kind in {"relocate", "relocate_step"}
    }
    assert set(revised) == set(original)
    for key, move in original.items():
        assert math.isclose(revised[key].start_min, move.start_min, abs_tol=1e-9), key
        assert math.isclose(revised[key].end_min, move.end_min, abs_tol=1e-9), key
        assert revised[key].poses == move.poses, key


@pytest.mark.skipif(not BASELINE.exists(), reason="十五机基线方案只在本机")
def test_public_entry_keeps_an_untouched_original_plan_within_the_request_budget() -> None:
    result = solve_dynamic_reschedule(
        BASELINE, {"curTimeMin": 147.0, "unAaliResID": [], "unAaliSiteID": []}, time_limit_seconds=30.0
    )

    assert result.status == FEASIBLE_WITNESS, result.message
    evaluation = result.evidence["launchEvaluation"]
    assert evaluation["maxAdvanceMin"] == 0.0 and evaluation["totalAdvanceMin"] == 0.0
    assert result.evidence["timing"]["request_seconds"] <= 30.0
