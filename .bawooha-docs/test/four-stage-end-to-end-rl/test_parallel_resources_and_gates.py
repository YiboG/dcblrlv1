from __future__ import annotations

from dataclasses import replace

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    MotionMode,
    OperationSpec,
    RouteSpec,
    SiteSpec,
    Stage,
    StageRelationMode,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv

from scenario_fixtures import single_aircraft_scenario, two_aircraft_scenario


def _take(env: FourStageEventEnv, action_id_prefix: str):
    action = next(
        item
        for item in env.candidate_actions()
        if item.action_id.startswith(action_id_prefix)
    )
    return env.step(action)


def _recover_both(env: FourStageEventEnv) -> None:
    _take(env, "recover:A1")
    _take(env, "recover:A2")
    _take(env, "advance:")
    assert env.time_min == 2.0


def test_same_time_parallel_start_and_single_elapsed_interval() -> None:
    env = FourStageEventEnv(
        two_aircraft_scenario(
            shared_resource=False,
            support_durations=(4.0, 6.0),
        )
    )
    _recover_both(env)
    first = _take(env, "start_task:A1")
    second = _take(env, "start_task:A2")
    assert first.reward == 0.0
    assert second.reward == 0.0
    assert env.time_min == 2.0

    first_advance = _take(env, "advance:")
    assert env.time_min == 6.0
    assert first_advance.reward == -4.0
    second_advance = _take(env, "advance:")
    assert env.time_min == 8.0
    assert second_advance.reward == -2.0


def test_shared_resource_masks_second_start_until_release() -> None:
    env = FourStageEventEnv(two_aircraft_scenario(shared_resource=True))
    _recover_both(env)
    _take(env, "start_task:A1")
    assert not any(
        item.action_id.startswith("start_task:A2")
        for item in env.candidate_actions()
    )
    _take(env, "advance:")
    assert env.time_min == 5.0
    assert any(
        item.action_id.startswith("start_task:A2")
        for item in env.candidate_actions()
    )
    _take(env, "start_task:A2")
    shared = sorted(
        (row["start_min"], row["end_min"])
        for row in env.export_plan()["resource_intervals"]
        if row["resource_id"] == "SHARED"
    )
    assert shared == [(2.0, 5.0), (5.0, 8.0)]


def test_recovery_and_second_stage_gates_mask_future_actions() -> None:
    env = FourStageEventEnv(
        two_aircraft_scenario(
            fixed_times=(0.0, 1.0),
            support_durations=(3.0, 5.0),
        )
    )
    _take(env, "recover:A1")
    _take(env, "advance:")
    assert env.time_min == 1.0
    _take(env, "recover:A2")
    _take(env, "advance:")
    assert env.time_min == 2.0
    assert not any(
        item.action_type in {ActionType.START_TASK, ActionType.MOVE}
        for item in env.candidate_actions()
    )
    _take(env, "advance:")
    assert env.time_min == 3.0
    _take(env, "start_task:A1")
    _take(env, "start_task:A2")
    _take(env, "advance:")
    assert env.time_min == 6.0
    assert not any(
        item.action_type is ActionType.MOVE for item in env.candidate_actions()
    )


def _reach_split_preparation(env: FourStageEventEnv) -> None:
    _recover_both(env)
    _take(env, "start_task:A1")
    _take(env, "start_task:A2")
    _take(env, "advance:")
    _take(env, "move:A1")
    _take(env, "move:A2")
    _take(env, "advance:")
    _take(env, "change_state:A1")
    _take(env, "change_state:A2")
    _take(env, "advance:")


def test_batch_barrier_and_per_aircraft_overlap_differ() -> None:
    barrier = FourStageEventEnv(
        two_aircraft_scenario(
            relation_mode=StageRelationMode.BATCH_BARRIER,
            prep_durations=(1.0, 4.0),
        )
    )
    _reach_split_preparation(barrier)
    assert not any(
        item.action_type is ActionType.LAUNCH for item in barrier.candidate_actions()
    )

    overlap = FourStageEventEnv(
        two_aircraft_scenario(
            relation_mode=StageRelationMode.PER_AIRCRAFT_OVERLAP,
            prep_durations=(1.0, 4.0),
        )
    )
    _reach_split_preparation(overlap)
    launch_actions = [
        item for item in overlap.candidate_actions() if item.action_type is ActionType.LAUNCH
    ]
    assert [item.aircraft_id for item in launch_actions] == ["A1"]


def test_ready_remote_operation_allows_move_despite_blocked_local_operation() -> None:
    base = single_aircraft_scenario()
    aircraft = replace(
        base.aircraft[0],
        support_operation_ids=("A1:remote", "A1:blocked_local"),
    )
    operations = (
        OperationSpec(
            "A1:remote",
            "A1",
            Stage.SUPPORT,
            1.0,
            eligible_site_ids=("S1",),
            resource_ids=("SERVICE_1",),
        ),
        OperationSpec(
            "A1:blocked_local",
            "A1",
            Stage.SUPPORT,
            1.0,
            predecessor_ids=("A1:remote",),
            eligible_site_ids=("R1",),
        ),
        next(item for item in base.operations if item.operation_id == "A1:warmup"),
    )
    scenario = replace(
        base,
        aircraft=(aircraft,),
        sites=base.sites + (SiteSpec("S1", (Stage.SUPPORT,), ("A1",)),),
        operations=operations,
        routes=base.routes
        + (
            RouteSpec(
                "move:A1:R1:S1",
                "R1",
                "S1",
                MotionMode.TOW_TYPE_1,
                1.0,
                vehicle_id="T1",
                vehicle_start_location_id="R1",
                compatible_aircraft_ids=("A1",),
            ),
        ),
    )
    env = FourStageEventEnv(scenario)
    _take(env, "recover:A1")
    _take(env, "advance:")
    moves = [
        item for item in env.candidate_actions() if item.action_type is ActionType.MOVE
    ]
    assert [item.target_location_id for item in moves] == ["S1"]
