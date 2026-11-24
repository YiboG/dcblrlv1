from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionBlockReason,
    ActionType,
    AircraftSpec,
    EngineState,
    MotionMode,
    OperationSpec,
    ResourceKind,
    ResourceSpec,
    RouteSpec,
    SiteSpec,
    Stage,
    TaskInputState,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode

from scenario_fixtures import (
    p1_lifecycle_scenario,
    p1_three_aircraft_resource_scenario,
    single_aircraft_scenario,
    two_aircraft_scenario,
)


def _take(env: FourStageEventEnv, prefix: str):
    action = next(item for item in env.candidate_actions() if item.action_id.startswith(prefix))
    return env.step(action)


def _recover_all(env: FourStageEventEnv, count: int) -> None:
    for index in range(1, count + 1):
        _take(env, f"recover:A{index}")
    _take(env, "advance:")


def _blocked(env: FourStageEventEnv, subject_id: str, reason: ActionBlockReason) -> bool:
    return any(
        item.subject_id == subject_id and item.reason is reason
        for item in env.rejection_diagnostics()
    )


def test_predecessor_masks_operation_until_completion() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _take(env, "recover:A1")
    _take(env, "advance:")

    assert _blocked(env, "A1:shutdown", ActionBlockReason.PREDECESSOR)
    assert not any(item.task_id == "A1:shutdown" for item in env.candidate_actions())
    _take(env, "change_state:A1:A1:fold")
    _take(env, "advance:")
    assert any(item.task_id == "A1:shutdown" for item in env.candidate_actions())


def test_operation_contract_rejects_duplicate_concrete_resource_bindings() -> None:
    with pytest.raises(ValueError, match="resource_ids contains duplicates"):
        OperationSpec(
            "A1:bad",
            "A1",
            Stage.SUPPORT,
            1.0,
            eligible_site_ids=("R1",),
            resource_ids=("RES", "RES"),
        )


def test_regular_task_honors_explicit_aircraft_state_precondition() -> None:
    base = single_aircraft_scenario()
    service = replace(
        next(item for item in base.operations if item.operation_id == "A1:service"),
        required_engine_states=(EngineState.OFF,),
    )
    warmup = next(item for item in base.operations if item.operation_id == "A1:warmup")
    env = FourStageEventEnv(replace(base, operations=(service, warmup)))
    _take(env, "recover:A1")
    _take(env, "advance:")
    assert not any(item.task_id == "A1:service" for item in env.candidate_actions())
    assert _blocked(env, "A1:service", ActionBlockReason.STATE_CONDITION)


def test_completed_and_skipped_input_states_have_distinct_no_reexecution_semantics() -> None:
    base = single_aircraft_scenario()
    aircraft = replace(
        base.aircraft[0],
        support_operation_ids=("A1:done", "A1:skipped", "A1:pending"),
    )
    operations = (
        OperationSpec(
            "A1:done",
            "A1",
            Stage.SUPPORT,
            1.0,
            input_state=TaskInputState.COMPLETED,
            eligible_site_ids=("R1",),
        ),
        OperationSpec(
            "A1:skipped",
            "A1",
            Stage.SUPPORT,
            1.0,
            input_state=TaskInputState.SKIPPED,
            eligible_site_ids=("R1",),
        ),
        OperationSpec(
            "A1:pending",
            "A1",
            Stage.SUPPORT,
            1.0,
            predecessor_ids=("A1:done",),
            eligible_site_ids=("R1",),
        ),
        next(item for item in base.operations if item.operation_id == "A1:warmup"),
    )
    scenario = replace(base, aircraft=(aircraft,), operations=operations)
    env = FourStageEventEnv(scenario)
    initial_tasks = {item.task_id: item for item in env.observe().tasks}
    assert initial_tasks["A1:done"].input_state is TaskInputState.COMPLETED
    assert initial_tasks["A1:done"].state.value == "COMPLETED"
    assert initial_tasks["A1:skipped"].input_state is TaskInputState.SKIPPED
    assert initial_tasks["A1:skipped"].state.value == "SKIPPED"
    bad_pending = replace(
        next(item for item in operations if item.operation_id == "A1:pending"),
        predecessor_ids=("A1:skipped",),
    )
    with pytest.raises(ValueError, match="depends on skipped"):
        replace(
            scenario,
            operations=tuple(
                bad_pending if item.operation_id == "A1:pending" else item
                for item in operations
            ),
        )
    artifact = run_deterministic_episode(env)
    assert artifact.success
    tasks = [row["task_id"] for row in env.export_plan()["task_intervals"]]
    assert tasks.count("A1:pending") == 1
    assert "A1:done" not in tasks
    assert "A1:skipped" not in tasks
    assert env.audit_business()["status"] == "PASS"


def _single_aircraft_parallel_scenario(*, mutex: bool):
    base = single_aircraft_scenario()
    first_mutex = ("A1:job2",) if mutex else ()
    second_mutex = ("A1:job1",) if mutex else ()
    aircraft = replace(
        base.aircraft[0],
        support_operation_ids=("A1:job1", "A1:job2"),
    )
    operations = (
        OperationSpec(
            "A1:job1",
            "A1",
            Stage.SUPPORT,
            2.0,
            mutex_operation_ids=first_mutex,
            eligible_site_ids=("R1",),
            resource_ids=("RES_1",),
        ),
        OperationSpec(
            "A1:job2",
            "A1",
            Stage.SUPPORT,
            3.0,
            mutex_operation_ids=second_mutex,
            eligible_site_ids=("R1",),
            resource_ids=("RES_2",),
        ),
        next(item for item in base.operations if item.operation_id == "A1:warmup"),
    )
    return replace(
        base,
        aircraft=(aircraft,),
        resources=(ResourceSpec("RES_1", "support"), ResourceSpec("RES_2", "support")),
        operations=operations,
    )


def test_same_aircraft_nonmutex_jobs_can_parallel_and_mutex_jobs_cannot() -> None:
    parallel = FourStageEventEnv(_single_aircraft_parallel_scenario(mutex=False))
    _take(parallel, "recover:A1")
    _take(parallel, "advance:")
    _take(parallel, "start_task:A1:A1:job1")
    assert any(item.task_id == "A1:job2" for item in parallel.candidate_actions())
    _take(parallel, "start_task:A1:A1:job2")
    assert len(parallel.observe().aircraft[0].active_activity_ids) == 2

    exclusive = FourStageEventEnv(_single_aircraft_parallel_scenario(mutex=True))
    _take(exclusive, "recover:A1")
    _take(exclusive, "advance:")
    _take(exclusive, "start_task:A1:A1:job1")
    assert not any(item.task_id == "A1:job2" for item in exclusive.candidate_actions())
    assert _blocked(exclusive, "A1:job2", ActionBlockReason.MUTEX)


def test_optional_pending_support_remains_executable_after_required_gate_opens() -> None:
    base = _single_aircraft_parallel_scenario(mutex=False)
    operations = tuple(
        replace(item, required=False)
        if item.operation_id == "A1:job2"
        else item
        for item in base.operations
    )
    env = FourStageEventEnv(replace(base, operations=operations))
    _take(env, "recover:A1")
    _take(env, "advance:")
    _take(env, "start_task:A1:A1:job1")
    _take(env, "advance:")
    assert env.observe().gates.second_stage_complete
    assert any(item.task_id == "A1:job2" for item in env.candidate_actions())


def test_cross_aircraft_mutex_blocks_other_aircraft_despite_distinct_resources() -> None:
    base = two_aircraft_scenario(shared_resource=False)
    operations = []
    for operation in base.operations:
        if operation.operation_id == "A1:support":
            operation = replace(operation, mutex_operation_ids=("A2:support",))
        elif operation.operation_id == "A2:support":
            operation = replace(operation, mutex_operation_ids=("A1:support",))
        operations.append(operation)
    env = FourStageEventEnv(replace(base, operations=tuple(operations)))
    _recover_all(env, 2)
    _take(env, "start_task:A1")
    assert not any(item.task_id == "A2:support" for item in env.candidate_actions())
    assert _blocked(env, "A2:support", ActionBlockReason.MUTEX)


def test_fixed_resource_home_site_masks_task_and_drives_move_to_covered_site() -> None:
    base = single_aircraft_scenario()
    operation = replace(
        next(item for item in base.operations if item.operation_id == "A1:service"),
        eligible_site_ids=("R1", "S1"),
        resource_ids=("FIXED_S1",),
    )
    warmup = next(item for item in base.operations if item.operation_id == "A1:warmup")
    route = RouteSpec(
        "move:A1:R1:S1",
        "R1",
        "S1",
        MotionMode.TOW_TYPE_1,
        1.0,
        vehicle_id="T1",
        vehicle_start_location_id="R1",
        compatible_aircraft_ids=("A1",),
    )
    scenario = replace(
        base,
        sites=base.sites + (SiteSpec("S1", (Stage.SUPPORT,), ("A1",)),),
        resources=(
            ResourceSpec(
                "FIXED_S1",
                "service",
                kind=ResourceKind.FIXED,
                site_ids=("S1",),
            ),
        ),
        operations=(operation, warmup),
        routes=base.routes + (route,),
    )
    env = FourStageEventEnv(scenario)
    _take(env, "recover:A1")
    _take(env, "advance:")
    assert not any(item.task_id == "A1:service" for item in env.candidate_actions())
    assert _blocked(env, "A1:service", ActionBlockReason.RESOURCE)
    assert any(item.target_location_id == "S1" for item in env.candidate_actions())


def test_shared_resource_capacity_allows_two_and_makes_third_wait_on_its_site() -> None:
    env = FourStageEventEnv(p1_three_aircraft_resource_scenario(capacity=2))
    _recover_all(env, 3)
    a1 = next(item for item in env.candidate_actions() if item.task_id == "A1:support")
    a2 = next(item for item in env.candidate_actions() if item.task_id == "A2:support")
    assert a1.resource_ids == ("SHARED_1",)
    assert a2.resource_ids == ("SHARED_2",)
    env.step(a1)
    env.step(a2)
    assert not any(item.task_id == "A3:support" for item in env.candidate_actions())
    assert _blocked(env, "A3:support", ActionBlockReason.RESOURCE)
    a3_site = next(item for item in env.observe().sites if item.site_id == "R3")
    assert a3_site.occupant_aircraft_id == "A3"

    _take(env, "advance:")
    assert any(item.task_id == "A3:support" for item in env.candidate_actions())
    a3_site = next(item for item in env.observe().sites if item.site_id == "R3")
    assert a3_site.occupant_aircraft_id == "A3"
    _take(env, "start_task:A3")
    artifact = run_deterministic_episode(env, reset=False)
    assert artifact.success
    shared = env.export_plan()["resource_intervals"]
    assert max(
        sum(row["start_min"] <= t < row["end_min"] for row in shared)
        for t in {row["start_min"] for row in shared}
    ) == 2
    r3 = next(
        row
        for row in env.export_plan()["site_intervals"]
        if row["site_id"] == "R3" and row["aircraft_id"] == "A3"
    )
    assert r3["start_min"] == 1.0
    assert r3["end_min"] > 4.0
