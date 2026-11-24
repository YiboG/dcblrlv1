from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionBlockReason,
    ActionType,
    EngineState,
    EventType,
    FourStageConfig,
    MotionMode,
    OperationSpec,
    RouteSpec,
    SiteSpec,
    Stage,
    StateChangeType,
    WingState,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv

from scenario_fixtures import p1_lifecycle_scenario, single_aircraft_scenario


def _take(env: FourStageEventEnv, prefix: str):
    action = next(item for item in env.candidate_actions() if item.action_id.startswith(prefix))
    return env.step(action)


def _advance(env: FourStageEventEnv):
    return _take(env, "advance:")


def _aircraft(env: FourStageEventEnv):
    return env.observe().aircraft[0]


def _blocked(env: FourStageEventEnv, subject_id: str, reason: ActionBlockReason) -> bool:
    return any(
        item.subject_id == subject_id and item.reason is reason
        for item in env.rejection_diagnostics()
    )


def _reach_prelaunch_site(env: FourStageEventEnv) -> None:
    _take(env, "recover:A1")
    _advance(env)
    _take(env, "change_state:A1:A1:fold")
    _advance(env)
    _take(env, "change_state:A1:A1:shutdown")
    _advance(env)
    _take(env, "start_task:A1:A1:service")
    _advance(env)
    _take(env, "move:A1")
    # approach, attach, tow, detach boundaries
    while _aircraft(env).location_id != "P1" or _aircraft(env).active_activity_ids:
        _advance(env)


def test_fold_and_unfold_have_explicit_intermediate_and_final_states() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _take(env, "recover:A1")
    _advance(env)
    _take(env, "change_state:A1:A1:fold")
    assert _aircraft(env).wing_state is WingState.FOLDING
    _advance(env)
    assert _aircraft(env).wing_state is WingState.FOLDED

    _take(env, "change_state:A1:A1:shutdown")
    _advance(env)
    _take(env, "start_task:A1:A1:service")
    _advance(env)
    _take(env, "move:A1")
    while _aircraft(env).location_id != "P1" or _aircraft(env).active_activity_ids:
        _advance(env)
    _take(env, "start_task:A1:A1:final")
    _advance(env)
    _take(env, "change_state:A1:A1:unfold")
    assert _aircraft(env).wing_state is WingState.UNFOLDING
    _advance(env)
    assert _aircraft(env).wing_state is WingState.UNFOLDED

    transitions = env.export_plan()["state_transition_intervals"]
    fold = next(row for row in transitions if row["state_change"] == "FOLD")
    unfold = next(row for row in transitions if row["state_change"] == "UNFOLD")
    assert fold["state_before"]["wing_state"] == "UNFOLDED"
    assert fold["state_after"]["wing_state"] == "FOLDED"
    assert unfold["state_before"]["wing_state"] == "FOLDED"
    assert unfold["state_after"]["wing_state"] == "UNFOLDED"
    state_events = [
        event
        for event in env.episode_artifact().events
        if event.event_type
        in {EventType.ACTIVITY_STARTED, EventType.OPERATION_COMPLETED}
        and dict(event.attributes).get("state_change") in {"FOLD", "UNFOLD"}
    ]
    assert len(state_events) == 4
    assert all(dict(event.attributes).get("state_before") for event in state_events)
    assert all(dict(event.attributes).get("state_after") for event in state_events)


def test_shutdown_start_engine_and_warmup_are_distinct_state_transitions() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _reach_prelaunch_site(env)
    assert _aircraft(env).engine_state is EngineState.OFF
    assert not _aircraft(env).engine_warmed

    _take(env, "start_task:A1:A1:final")
    _advance(env)
    _take(env, "change_state:A1:A1:unfold")
    _advance(env)
    _take(env, "change_state:A1:A1:start_engine")
    assert _aircraft(env).engine_state is EngineState.STARTING
    _advance(env)
    assert _aircraft(env).engine_state is EngineState.RUNNING
    assert not _aircraft(env).engine_warmed
    _take(env, "change_state:A1:A1:warmup")
    assert _aircraft(env).engine_state is EngineState.WARMING
    _advance(env)
    assert _aircraft(env).engine_state is EngineState.RUNNING
    assert _aircraft(env).engine_warmed

    changes = [
        row["state_change"] for row in env.export_plan()["state_transition_intervals"]
    ]
    assert changes == ["FOLD", "SHUTDOWN", "UNFOLD", "START_ENGINE", "WARM_UP"]


def test_invalid_state_change_is_masked_with_state_condition_reason() -> None:
    base = p1_lifecycle_scenario()
    duplicate = OperationSpec(
        "A1:fold_again",
        "A1",
        Stage.RECOVERY,
        0.5,
        action_type=ActionType.CHANGE_STATE,
        predecessor_ids=("A1:fold",),
        eligible_site_ids=("R1",),
        state_change=StateChangeType.FOLD,
    )
    aircraft = replace(
        base.aircraft[0],
        recovery_operation_ids=("A1:fold", "A1:fold_again", "A1:shutdown"),
    )
    shutdown = replace(
        next(item for item in base.operations if item.operation_id == "A1:shutdown"),
        predecessor_ids=("A1:fold_again",),
    )
    operations = tuple(
        shutdown if item.operation_id == "A1:shutdown" else item
        for item in base.operations
    ) + (duplicate,)
    env = FourStageEventEnv(replace(base, aircraft=(aircraft,), operations=operations))
    _take(env, "recover:A1")
    _advance(env)
    _take(env, "change_state:A1:A1:fold")
    _advance(env)
    assert not any(item.task_id == "A1:fold_again" for item in env.candidate_actions())
    assert _blocked(env, "A1:fold_again", ActionBlockReason.STATE_CONDITION)


def test_recovery_stage_activity_matrix_rejects_unlisted_state_change() -> None:
    base = p1_lifecycle_scenario()
    config = replace(
        base.config,
        recovery_allowed_state_changes=(StateChangeType.SHUTDOWN,),
    )
    with pytest.raises(ValueError, match="stage activity matrix"):
        replace(base, config=config)


def test_launch_is_masked_until_final_task_wings_engine_and_warmup_are_ready() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _reach_prelaunch_site(env)
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    assert _blocked(env, "A1:final", ActionBlockReason.SITE) is False

    _take(env, "start_task:A1:A1:final")
    _advance(env)
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    _take(env, "change_state:A1:A1:unfold")
    _advance(env)
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    _take(env, "change_state:A1:A1:start_engine")
    _advance(env)
    assert not _aircraft(env).engine_warmed
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    _take(env, "change_state:A1:A1:warmup")
    _advance(env)
    assert any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())

    event_types = {item.event_type for item in env.episode_artifact().events}
    assert EventType.OPERATION_COMPLETED in event_types


def _isolated_final_state_scenario(change: StateChangeType | None):
    base = single_aircraft_scenario()
    operation_ids = () if change is None else (f"A1:{change.value.lower()}",)
    operations = ()
    if change is not None:
        operations = (
            OperationSpec(
                operation_ids[0],
                "A1",
                Stage.RECOVERY,
                0.5,
                action_type=ActionType.CHANGE_STATE,
                eligible_site_ids=("R1",),
                state_change=change,
            ),
        )
    aircraft = replace(
        base.aircraft[0],
        recovery_operation_ids=operation_ids,
        support_operation_ids=(),
        prelaunch_operation_ids=(),
        require_warm_up_for_launch=True,
        initial_engine_warmed=False,
    )
    return replace(
        base,
        aircraft=(aircraft,),
        sites=(SiteSpec("R1", (Stage.RECOVERY, Stage.SUPPORT, Stage.PRELAUNCH), ("A1",)),),
        resources=(),
        vehicles=(),
        operations=operations,
        routes=(
            next(route for route in base.routes if route.origin_id == "RECOVERY_ENTRY"),
            RouteSpec(
                "launch:A1:R1",
                "R1",
                "LAUNCH_EXIT",
                MotionMode.TAXI_FORWARD,
                1.0,
                compatible_aircraft_ids=("A1",),
            ),
        ),
    )


@pytest.mark.parametrize(
    ("change", "expected_detail"),
    [
        (StateChangeType.FOLD, "wings"),
        (StateChangeType.SHUTDOWN, "engine"),
        (None, "warm-up"),
    ],
)
def test_final_wing_engine_and_warmup_conditions_each_independently_block_launch(
    change: StateChangeType | None,
    expected_detail: str,
) -> None:
    env = FourStageEventEnv(_isolated_final_state_scenario(change))
    _take(env, "recover:A1")
    _advance(env)
    if change is not None:
        _take(env, "change_state:A1")
        _advance(env)
    assert not any(item.action_type is ActionType.LAUNCH for item in env.candidate_actions())
    launch_state_reasons = [
        item.detail
        for item in env.rejection_diagnostics()
        if item.subject_id == "launch:A1"
        and item.reason is ActionBlockReason.STATE_CONDITION
    ]
    assert any(expected_detail in detail for detail in launch_state_reasons)


def test_wrong_site_has_distinct_site_block_reason() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _take(env, "recover:A1")
    _advance(env)
    _take(env, "change_state:A1:A1:fold")
    _advance(env)
    _take(env, "change_state:A1:A1:shutdown")
    _advance(env)
    _take(env, "start_task:A1:A1:service")
    _advance(env)
    assert _blocked(env, "A1:final", ActionBlockReason.SITE)
