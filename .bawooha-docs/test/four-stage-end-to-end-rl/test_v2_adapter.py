from __future__ import annotations

from deck_rl_v2.rl.four_stage_adapter import (
    V2FourStageProfile,
    adapt_scenario_v2,
)
from deck_rl_v2.rl.four_stage_contracts import (
    ArrivalMode,
    EngineState,
    MotionMode,
    ResourceKind,
    RouteSpec,
    StageRelationMode,
    TaskInputState,
    WingState,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_policy import run_deterministic_episode
from deck_rl_v2.scenario import load_scenario_v2


def test_strict_adapter_maps_existing_v2_business_identity() -> None:
    source = load_scenario_v2("configs/deck_v2_4ac.yaml")
    ordered = tuple(
        sorted(source.fleet, key=lambda item: (item.recovery_order, item.id))
    )
    available_slots = list(source.slots)
    assigned = {}
    for aircraft in ordered:
        slot = next(
            item
            for item in available_slots
            if aircraft.type_name in item.supported_types
            and "recovery_slot" in item.roles
            and "support_slot" in item.roles
        )
        assigned[aircraft.id] = slot.id
        available_slots.remove(slot)

    eligible_sites = {}
    resource_ids = {}
    resource_types = {}
    resource_sites = {}
    prelaunch_tasks = {}
    routes = []
    for aircraft in ordered:
        slot_id = assigned[aircraft.id]
        prelaunch_tasks[aircraft.id] = ("ins",)
        for task_name in aircraft.tasks:
            operation_id = f"{aircraft.id}:{task_name}"
            resource_id = f"resource:{aircraft.id}:{task_name}"
            eligible_sites[operation_id] = (slot_id,)
            resource_ids[operation_id] = (resource_id,)
            resource_types[resource_id] = source.task_rules.resource(task_name)
            resource_sites[resource_id] = (slot_id,)
        routes.extend(
            (
                RouteSpec(
                    f"recover:{aircraft.id}",
                    "RECOVERY_ENTRY",
                    slot_id,
                    MotionMode.TAXI_FORWARD,
                    1.0,
                    compatible_aircraft_ids=(aircraft.id,),
                    conflict_zone_ids=(f"recovery:{aircraft.id}",),
                ),
                RouteSpec(
                    f"launch:{aircraft.id}",
                    slot_id,
                    "LAUNCH_EXIT",
                    MotionMode.TAXI_FORWARD,
                    1.0,
                    compatible_aircraft_ids=(aircraft.id,),
                    conflict_zone_ids=("launch",),
                ),
            )
        )

    profile = V2FourStageProfile(
        arrival_mode=ArrivalMode.FIXED,
        stage_relation_mode=StageRelationMode.BATCH_BARRIER,
        prelaunch_task_names_by_aircraft=prelaunch_tasks,
        prelaunch_site_ids=tuple(assigned.values()),
        eligible_site_ids_by_operation=eligible_sites,
        resource_ids_by_operation=resource_ids,
        resource_types_by_id=resource_types,
        resource_site_ids_by_id=resource_sites,
        input_state_by_operation={
            f"{ordered[0].id}:ins": TaskInputState.COMPLETED,
        },
        vehicles=(),
        routes=tuple(routes),
        launch_order=tuple(item.id for item in ordered),
        initial_wing_state_by_aircraft={
            item.id: WingState.UNFOLDED for item in ordered
        },
        initial_engine_state_by_aircraft={
            item.id: EngineState.RUNNING for item in ordered
        },
        initial_engine_warmed_by_aircraft={item.id: False for item in ordered},
        require_warm_up_for_launch_by_aircraft={
            item.id: False for item in ordered
        },
    )
    scenario = adapt_scenario_v2(source, profile)

    assert scenario.config.recovery_order == tuple(item.id for item in ordered)
    assert scenario.config.arrival.fixed_times_min[0][1] == 0.0
    assert {item.operation_id for item in scenario.operations} == {
        f"{aircraft.id}:{task_name}"
        for aircraft in ordered
        for task_name in aircraft.tasks
    }
    assert all(item.prelaunch_operation_ids == (f"{item.aircraft_id}:ins",) for item in scenario.aircraft)
    assert all(item.kind is ResourceKind.FIXED for item in scenario.resources)

    env = FourStageEventEnv(scenario)
    artifact = run_deterministic_episode(env)
    assert artifact.success, artifact.end.detail
    assert env.audit()["status"] == "PASS"
    assert f"{ordered[0].id}:ins" not in {
        row["task_id"] for row in env.export_plan()["task_intervals"]
    }
