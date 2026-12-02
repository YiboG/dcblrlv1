from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionBlockReason,
    EventType,
    MotionMode,
    RouteSpec,
    TowSubphase,
    VehicleSpec,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode

from scenario_fixtures import p1_lifecycle_scenario, tow_chain, two_aircraft_scenario


def _take(env: FourStageEventEnv, prefix: str):
    action = next(item for item in env.candidate_actions() if item.action_id.startswith(prefix))
    return env.step(action)


def _advance(env: FourStageEventEnv):
    return _take(env, "advance:")


def _reach_tow_ready(env: FourStageEventEnv) -> None:
    _take(env, "recover:A1")
    _advance(env)
    _take(env, "change_state:A1:A1:fold")
    _advance(env)
    _take(env, "change_state:A1:A1:shutdown")
    _advance(env)
    _take(env, "start_task:A1:A1:service")
    _advance(env)


@pytest.mark.parametrize("mode", [MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2])
def test_both_towing_classes_require_matching_vehicle_type(mode: MotionMode) -> None:
    scenario = p1_lifecycle_scenario(motion_mode=mode)
    assert scenario.vehicles[0].motion_mode is mode
    assert next(route for route in scenario.routes if route.vehicle_id).motion_mode is mode

    incompatible = replace(
        scenario.vehicles[0],
        motion_mode=(
            MotionMode.TOW_TYPE_2
            if mode is MotionMode.TOW_TYPE_1
            else MotionMode.TOW_TYPE_1
        ),
    )
    with pytest.raises(ValueError, match="incompatible vehicle type"):
        replace(scenario, vehicles=(incompatible,))


def test_towing_emits_all_four_subphase_start_and_completion_events() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _reach_tow_ready(env)
    _take(env, "move:A1")
    while env.observe().aircraft[0].active_activity_ids:
        _advance(env)

    plan = env.export_plan()
    phases = plan["tow_subphase_intervals"]
    assert [row["subphase"] for row in phases] == [item.value for item in TowSubphase]
    assert [(row["start_min"], row["end_min"]) for row in phases] == [
        (4.0, 5.0),
        (5.0, 5.5),
        (5.5, 7.5),
        (7.5, 8.0),
    ]
    assert all(left["destination_id"] == right["origin_id"] for left, right in zip(phases, phases[1:]))

    tow_events = [
        event
        for event in plan["events"]
        if event["event_type"]
        in {
            EventType.TOW_SUBPHASE_STARTED.value,
            EventType.TOW_SUBPHASE_COMPLETED.value,
        }
    ]
    assert len(tow_events) == 8
    assert all(event["aircraft_id"] == "A1" for event in tow_events)
    for event in tow_events:
        attributes = dict(event["attributes"])
        assert attributes["vehicle_id"] == "TRACTOR_1"
        assert attributes["subphase"] in {item.value for item in TowSubphase}
        assert attributes["origin_id"]
        assert attributes["destination_id"]
    movement = next(row for row in plan["movement_routes"] if row["route_id"] == "tow:A1:R1:P1")
    assert movement["continuous_trajectory_claim"] is False


def test_origin_site_remains_occupied_during_approach_and_attach_then_vacates_on_tow() -> None:
    env = FourStageEventEnv(p1_lifecycle_scenario())
    _reach_tow_ready(env)
    _take(env, "move:A1")
    assert env.time_min == 4.0
    assert next(item for item in env.observe().sites if item.site_id == "R1").occupant_aircraft_id == "A1"
    _advance(env)  # empty approach completes, attach starts
    assert env.time_min == 5.0
    assert next(item for item in env.observe().sites if item.site_id == "R1").occupant_aircraft_id == "A1"
    _advance(env)  # attach completes, tow starts
    assert env.time_min == 5.5
    assert next(item for item in env.observe().sites if item.site_id == "R1").occupant_aircraft_id is None
    origin = next(
        row
        for row in env.export_plan()["site_intervals"]
        if row["site_id"] == "R1" and row["aircraft_id"] == "A1"
    )
    assert origin["end_min"] == 5.5


def _shared_vehicle_scenario():
    base = two_aircraft_scenario(shared_resource=False)
    routes = [
        route
        for route in base.routes
        if route.motion_mode is MotionMode.TAXI_FORWARD
    ]
    phases_a1 = tow_chain(vehicle_start="DEPOT", origin="R1", destination="P1")
    phases_a2_concurrent = tow_chain(
        vehicle_start="DEPOT", origin="R2", destination="P2"
    )
    phases_a2 = tow_chain(vehicle_start="P1", origin="R2", destination="P2")
    routes.extend(
        (
            RouteSpec(
                "move:A1:shared",
                "R1",
                "P1",
                MotionMode.TOW_TYPE_1,
                sum(item.duration_min for item in phases_a1),
                vehicle_id="SHARED_T",
                vehicle_start_location_id="DEPOT",
                compatible_aircraft_ids=("A1",),
                tow_subphases=phases_a1,
            ),
            RouteSpec(
                "move:A2:concurrent",
                "R2",
                "P2",
                MotionMode.TOW_TYPE_1,
                sum(item.duration_min for item in phases_a2_concurrent),
                vehicle_id="SHARED_T",
                vehicle_start_location_id="DEPOT",
                compatible_aircraft_ids=("A2",),
                tow_subphases=phases_a2_concurrent,
            ),
            RouteSpec(
                "move:A2:after_A1",
                "R2",
                "P2",
                MotionMode.TOW_TYPE_1,
                sum(item.duration_min for item in phases_a2),
                vehicle_id="SHARED_T",
                vehicle_start_location_id="P1",
                compatible_aircraft_ids=("A2",),
                tow_subphases=phases_a2,
            ),
        )
    )
    return replace(
        base,
        vehicles=(
            VehicleSpec(
                "SHARED_T",
                MotionMode.TOW_TYPE_1,
                "DEPOT",
                compatible_aircraft_ids=("A1", "A2"),
            ),
        ),
        routes=tuple(routes),
    )


def test_vehicle_is_exclusive_for_full_chain_and_location_updates_after_detach() -> None:
    env = FourStageEventEnv(_shared_vehicle_scenario())
    _take(env, "recover:A1")
    _take(env, "recover:A2")
    _advance(env)
    _take(env, "start_task:A1")
    _take(env, "start_task:A2")
    _advance(env)

    assert any(
        item.trajectory_id == "move:A2:concurrent"
        for item in env.candidate_actions()
    )
    _take(env, "move:A1")
    assert not any(item.aircraft_id == "A2" and item.action_id.startswith("move:") for item in env.candidate_actions())
    assert any(
        item.subject_id == "move:A2:concurrent" and item.reason is ActionBlockReason.VEHICLE
        for item in env.rejection_diagnostics()
    )
    while next(item for item in env.observe().vehicles if item.vehicle_id == "SHARED_T").occupied_by_activity_id:
        _advance(env)
    vehicle = next(item for item in env.observe().vehicles if item.vehicle_id == "SHARED_T")
    assert vehicle.location_id == "P1"
    assert any(item.aircraft_id == "A2" and item.action_id.startswith("move:") for item in env.candidate_actions())

    _take(env, "move:A2")
    artifact = run_deterministic_episode(env, reset=False)
    assert artifact.success
    assert next(item for item in env.observe().vehicles if item.vehicle_id == "SHARED_T").location_id == "P2"
    assert env.audit_business()["checks"]["vehicle_chain_and_capacity"]
