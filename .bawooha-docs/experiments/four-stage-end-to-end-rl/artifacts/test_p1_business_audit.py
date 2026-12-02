from __future__ import annotations

from copy import deepcopy

from deck_rl_v2.rl.four_stage_audit import audit_four_stage_business
from deck_rl_v2.rl.four_stage_contracts import ActionBlockReason, ActionType
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode

from scenario_fixtures import p1_lifecycle_scenario


def _take(env: FourStageEventEnv, prefix: str):
    action = next(item for item in env.candidate_actions() if item.action_id.startswith(prefix))
    return env.step(action)


def _advance(env: FourStageEventEnv):
    return _take(env, "advance:")


def test_second_and_third_stage_completion_use_actual_required_work_and_final_state() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _take(env, "recover:A1")
    _advance(env)
    assert env.observe().gates.all_recovered
    assert not env.observe().gates.second_stage_complete

    _take(env, "change_state:A1:A1:fold")
    _advance(env)
    _take(env, "change_state:A1:A1:shutdown")
    _advance(env)
    assert not env.observe().gates.second_stage_complete
    _take(env, "start_task:A1:A1:service")
    _advance(env)
    assert env.observe().gates.second_stage_complete
    assert not env.observe().gates.prepared_aircraft_ids

    _take(env, "move:A1")
    while env.observe().aircraft[0].active_activity_ids:
        _advance(env)
    assert any(
        item.subject_id == "A1:final" and item.reason is not ActionBlockReason.SITE
        for item in env.rejection_diagnostics()
    ) is False
    _take(env, "start_task:A1:A1:final")
    _advance(env)
    _take(env, "change_state:A1:A1:unfold")
    _advance(env)
    _take(env, "change_state:A1:A1:start_engine")
    _advance(env)
    assert not env.observe().gates.prepared_aircraft_ids
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    _take(env, "change_state:A1:A1:warmup")
    _advance(env)
    assert env.observe().gates.prepared_aircraft_ids == ("A1",)
    assert env.observe().gates.batch_launch_barrier_open


def test_export_contains_p1_evidence_and_independent_business_audit_agrees() -> None:
    scenario = p1_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    artifact = run_deterministic_episode(env)
    assert artifact.success
    plan = env.export_plan()

    assert plan["task_intervals"]
    assert {row["resource_id"] for row in plan["resource_intervals"]} == {
        "FIXED_R1",
        "SHARED_PREP",
    }
    assert {row["state_change"] for row in plan["state_transition_intervals"]} == {
        "FOLD",
        "SHUTDOWN",
        "UNFOLD",
        "START_ENGINE",
        "WARM_UP",
    }
    assert [row["subphase"] for row in plan["tow_subphase_intervals"]] == [
        "EMPTY_APPROACH",
        "ATTACH",
        "TOW",
        "DETACH",
    ]
    independent = audit_four_stage_business(scenario, plan)
    assert independent["status"] == "PASS", independent["issues"]
    assert plan["business_audit_results"] == independent
    assert plan["audit_results"]["business_audit"]["status"] == "PASS"
    assert plan["audit_results"]["status"] == "PASS"


def test_independent_business_audit_rejects_tampered_evidence_not_fake_labels() -> None:
    scenario = p1_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    run_deterministic_episode(env)
    original = env.export_plan()

    missing_resource = deepcopy(original)
    missing_resource["business_audit_results"] = {"status": "PASS"}
    missing_resource["gate_times"] = {"all_recovered": 0.0, "second_stage_complete": 0.0}
    missing_resource["resource_intervals"] = [
        row
        for row in missing_resource["resource_intervals"]
        if row["resource_id"] != "FIXED_R1"
    ]
    resource_audit = audit_four_stage_business(scenario, missing_resource)
    assert resource_audit["status"] == "FAIL"
    assert any(item["category"] == "RESOURCE_BINDING" for item in resource_audit["issues"])

    shortened_resource = deepcopy(original)
    shortened_resource["resource_intervals"][0]["end_min"] = shortened_resource[
        "resource_intervals"
    ][0]["start_min"]
    shortened_audit = audit_four_stage_business(scenario, shortened_resource)
    assert any(
        item["category"] == "RESOURCE_INTERVAL"
        for item in shortened_audit["issues"]
    )

    missing_warmup = deepcopy(original)
    missing_warmup["state_transition_intervals"] = [
        row
        for row in missing_warmup["state_transition_intervals"]
        if row["state_change"] != "WARM_UP"
    ]
    state_audit = audit_four_stage_business(scenario, missing_warmup)
    assert state_audit["status"] == "FAIL"
    assert any(item["category"] == "STATE_CONDITION" for item in state_audit["issues"])

    missing_fold_evidence = deepcopy(original)
    missing_fold_evidence["state_transition_intervals"] = [
        row
        for row in missing_fold_evidence["state_transition_intervals"]
        if row["state_change"] != "FOLD"
    ]
    missing_fold_audit = audit_four_stage_business(scenario, missing_fold_evidence)
    assert any(
        item["category"] == "STATE_TRANSITION"
        for item in missing_fold_audit["issues"]
    )

    broken_tow = deepcopy(original)
    broken_tow["tow_subphase_intervals"] = [
        row
        for row in broken_tow["tow_subphase_intervals"]
        if row["subphase"] != "ATTACH"
    ]
    vehicle_audit = audit_four_stage_business(scenario, broken_tow)
    assert vehicle_audit["status"] == "FAIL"
    assert any(item["category"] == "VEHICLE_CHAIN" for item in vehicle_audit["issues"])

    missing_vehicle_interval = deepcopy(original)
    missing_vehicle_interval["vehicle_intervals"] = []
    missing_vehicle_audit = audit_four_stage_business(
        scenario, missing_vehicle_interval
    )
    assert any(
        item["category"] == "VEHICLE_INTERVAL"
        for item in missing_vehicle_audit["issues"]
    )

    early_vacate = deepcopy(original)
    tow_activity = next(
        row
        for row in early_vacate["activity_intervals"]
        if row["movement_mode"] == "TOW_TYPE_1"
    )
    origin_site = next(
        row
        for row in early_vacate["site_intervals"]
        if row["site_id"] == "R1" and row["aircraft_id"] == "A1"
    )
    origin_site["end_min"] = tow_activity["start_min"]
    early_vacate_audit = audit_four_stage_business(scenario, early_vacate)
    assert any(
        item["category"] == "SITE_RESIDENCY"
        for item in early_vacate_audit["issues"]
    )

    late_launch_vacate = deepcopy(original)
    launch_activity = next(
        row
        for row in late_launch_vacate["activity_intervals"]
        if row["action_type"] == "LAUNCH"
    )
    launch_site = next(
        row
        for row in late_launch_vacate["site_intervals"]
        if row["site_id"] == "P1" and row["aircraft_id"] == "A1"
    )
    launch_site["end_min"] = launch_activity["end_min"]
    late_launch_audit = audit_four_stage_business(scenario, late_launch_vacate)
    assert any(
        item["category"] == "SITE_RESIDENCY"
        for item in late_launch_audit["issues"]
    )

    duplicate_required = deepcopy(original)
    service = next(
        row
        for row in duplicate_required["activity_intervals"]
        if row["task_id"] == "A1:service"
    )
    duplicate_required["activity_intervals"].append(deepcopy(service))
    duplicate_audit = audit_four_stage_business(scenario, duplicate_required)
    assert any(
        item["category"] == "REQUIRED_OPERATION"
        for item in duplicate_audit["issues"]
    )

    missing_starts = deepcopy(original)
    missing_starts["events"] = [
        event
        for event in missing_starts["events"]
        if event["event_type"] != "ACTIVITY_STARTED"
    ]
    missing_start_audit = audit_four_stage_business(scenario, missing_starts)
    assert any(
        item["category"] == "ACTIVITY_EVENT"
        for item in missing_start_audit["issues"]
    )

    missing_specific = deepcopy(original)
    missing_specific["events"] = [
        event
        for event in missing_specific["events"]
        if event["event_type"]
        not in {
            "RECOVERY_COMPLETED",
            "OPERATION_COMPLETED",
            "MOVEMENT_COMPLETED",
            "LAUNCH_COMPLETED",
        }
    ]
    missing_specific_audit = audit_four_stage_business(
        scenario, missing_specific
    )
    assert any(
        item["category"] == "ACTIVITY_EVENT"
        for item in missing_specific_audit["issues"]
    )

    shortened_task = deepcopy(original)
    service_row = next(
        row
        for row in shortened_task["activity_intervals"]
        if row["task_id"] == "A1:service"
    )
    service_end = service_row["start_min"] + 0.1
    service_row["end_min"] = service_end
    service_row["actual_end_min"] = service_end
    for event in shortened_task["events"]:
        if (
            event["activity_id"] == service_row["activity_id"]
            and event["event_type"] in {"ACTIVITY_COMPLETED", "OPERATION_COMPLETED"}
        ):
            event["time_min"] = service_end
    for reservation in shortened_task["resource_intervals"]:
        if reservation["activity_id"] == service_row["activity_id"]:
            reservation["end_min"] = service_end
    shortened_task_audit = audit_four_stage_business(scenario, shortened_task)
    assert any(
        item["category"] == "OPERATION_CONTRACT"
        for item in shortened_task_audit["issues"]
    )
