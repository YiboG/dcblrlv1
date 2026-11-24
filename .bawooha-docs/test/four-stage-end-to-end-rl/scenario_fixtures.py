"""Small deterministic scenarios for the four-stage P0 acceptance suite."""

from __future__ import annotations

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    AircraftSpec,
    ArrivalConfig,
    ArrivalMode,
    FourStageConfig,
    FourStageScenario,
    MotionMode,
    OperationSpec,
    ResourceSpec,
    ResourceKind,
    RouteSpec,
    SiteSpec,
    Stage,
    StageRelationMode,
    StateChangeType,
    TaskInputState,
    TowSubphase,
    TowSubphaseSpec,
    VehicleSpec,
)


def tow_chain(
    *,
    vehicle_start: str,
    origin: str,
    destination: str,
    durations: tuple[float, float, float, float] = (1.0, 0.5, 2.0, 0.5),
) -> tuple[TowSubphaseSpec, ...]:
    return (
        TowSubphaseSpec(TowSubphase.EMPTY_APPROACH, durations[0], vehicle_start, origin),
        TowSubphaseSpec(TowSubphase.ATTACH, durations[1], origin, origin),
        TowSubphaseSpec(TowSubphase.TOW, durations[2], origin, destination),
        TowSubphaseSpec(TowSubphase.DETACH, durations[3], destination, destination),
    )


def single_aircraft_scenario(
    *,
    arrival_mode: ArrivalMode = ArrivalMode.FIXED,
    relation_mode: StageRelationMode = StageRelationMode.BATCH_BARRIER,
    include_support_route: bool = True,
) -> FourStageScenario:
    arrival = (
        ArrivalConfig(ArrivalMode.FIXED, fixed_times_min=(("A1", 0.0),))
        if arrival_mode is ArrivalMode.FIXED
        else ArrivalConfig(ArrivalMode.MIN_INTERVAL, minimum_intervals_min=())
    )
    routes = [
        RouteSpec(
            "recover:A1:R1",
            "RECOVERY_ENTRY",
            "R1",
            MotionMode.TAXI_FORWARD,
            2.0,
            compatible_aircraft_ids=("A1",),
            conflict_zone_ids=("RECOVERY_LANE",),
        ),
        RouteSpec(
            "launch:A1:P1",
            "P1",
            "LAUNCH_EXIT",
            MotionMode.TAXI_FORWARD,
            2.0,
            compatible_aircraft_ids=("A1",),
            conflict_zone_ids=("LAUNCH_LANE",),
        ),
    ]
    if include_support_route:
        routes.append(
            RouteSpec(
                "move:A1:R1:P1",
                "R1",
                "P1",
                MotionMode.TOW_TYPE_1,
                1.0,
                vehicle_id="T1",
                vehicle_start_location_id="R1",
                compatible_aircraft_ids=("A1",),
                conflict_zone_ids=("CENTER_LANE",),
            )
        )
    return FourStageScenario(
        config=FourStageConfig(
            scenario_identity="p0-single",
            recovery_order=("A1",),
            launch_order=("A1",),
            arrival=arrival,
            prelaunch_launch_mode=relation_mode,
            max_time_min=50.0,
            failure_penalty=100.0,
        ),
        aircraft=(
            AircraftSpec(
                "A1",
                support_operation_ids=("A1:service",),
                prelaunch_operation_ids=("A1:warmup",),
            ),
        ),
        sites=(
            SiteSpec("R1", (Stage.RECOVERY, Stage.SUPPORT), ("A1",)),
            SiteSpec("P1", (Stage.PRELAUNCH,), ("A1",)),
        ),
        resources=(ResourceSpec("SERVICE_1", "service"),),
        vehicles=(VehicleSpec("T1", MotionMode.TOW_TYPE_1, "R1"),),
        operations=(
            OperationSpec(
                "A1:service",
                "A1",
                Stage.SUPPORT,
                3.0,
                resource_ids=("SERVICE_1",),
                eligible_site_ids=("R1",),
            ),
            OperationSpec(
                "A1:warmup",
                "A1",
                Stage.PRELAUNCH,
                1.0,
                action_type=ActionType.CHANGE_STATE,
                eligible_site_ids=("P1",),
                state_change=StateChangeType.WARM_UP,
            ),
        ),
        routes=tuple(routes),
    )


def two_aircraft_scenario(
    *,
    fixed_times: tuple[float, float] = (0.0, 0.0),
    arrival_mode: ArrivalMode = ArrivalMode.FIXED,
    minimum_gap: float = 5.0,
    relation_mode: StageRelationMode = StageRelationMode.BATCH_BARRIER,
    shared_resource: bool = False,
    support_durations: tuple[float, float] = (3.0, 3.0),
    prep_durations: tuple[float, float] = (1.0, 4.0),
    recovery_order: tuple[str, str] = ("A1", "A2"),
    launch_order: tuple[str, str] = ("A1", "A2"),
) -> FourStageScenario:
    if arrival_mode is ArrivalMode.FIXED:
        arrival = ArrivalConfig(
            ArrivalMode.FIXED,
            fixed_times_min=tuple(zip(recovery_order, fixed_times)),
        )
    else:
        arrival = ArrivalConfig(
            ArrivalMode.MIN_INTERVAL,
            minimum_intervals_min=(minimum_gap,),
        )
    resource_for = {
        "A1": "SHARED" if shared_resource else "RES_A1",
        "A2": "SHARED" if shared_resource else "RES_A2",
    }
    resources = (
        (ResourceSpec("SHARED", "support"),)
        if shared_resource
        else (
            ResourceSpec("RES_A1", "support"),
            ResourceSpec("RES_A2", "support"),
        )
    )
    aircraft = tuple(
        AircraftSpec(
            aircraft_id,
            support_operation_ids=(f"{aircraft_id}:support",),
            prelaunch_operation_ids=(f"{aircraft_id}:prep",),
        )
        for aircraft_id in recovery_order
    )
    operations = []
    routes = []
    for index, aircraft_id in enumerate(("A1", "A2"), start=1):
        operations.extend(
            (
                OperationSpec(
                    f"{aircraft_id}:support",
                    aircraft_id,
                    Stage.SUPPORT,
                    support_durations[index - 1],
                    eligible_site_ids=(f"R{index}",),
                    resource_ids=(resource_for[aircraft_id],),
                ),
                OperationSpec(
                    f"{aircraft_id}:prep",
                    aircraft_id,
                    Stage.PRELAUNCH,
                    prep_durations[index - 1],
                    action_type=ActionType.CHANGE_STATE,
                    eligible_site_ids=(f"P{index}",),
                    state_change=StateChangeType.WARM_UP,
                ),
            )
        )
        routes.extend(
            (
                RouteSpec(
                    f"recover:{aircraft_id}:R{index}",
                    "RECOVERY_ENTRY",
                    f"R{index}",
                    MotionMode.TAXI_FORWARD,
                    2.0,
                    compatible_aircraft_ids=(aircraft_id,),
                    conflict_zone_ids=(f"RECOVERY_{index}",),
                ),
                RouteSpec(
                    f"move:{aircraft_id}:R{index}:P{index}",
                    f"R{index}",
                    f"P{index}",
                    MotionMode.TOW_TYPE_1 if index == 1 else MotionMode.TOW_TYPE_2,
                    1.0,
                    vehicle_id=f"T{index}",
                    vehicle_start_location_id=f"R{index}",
                    compatible_aircraft_ids=(aircraft_id,),
                    conflict_zone_ids=(f"MOVE_{index}",),
                ),
                RouteSpec(
                    f"launch:{aircraft_id}:P{index}",
                    f"P{index}",
                    "LAUNCH_EXIT",
                    MotionMode.TAXI_FORWARD,
                    1.0,
                    compatible_aircraft_ids=(aircraft_id,),
                    conflict_zone_ids=("LAUNCH_LANE",),
                ),
            )
        )
    return FourStageScenario(
        config=FourStageConfig(
            scenario_identity="p0-two",
            recovery_order=recovery_order,
            launch_order=launch_order,
            arrival=arrival,
            prelaunch_launch_mode=relation_mode,
            max_time_min=100.0,
            failure_penalty=200.0,
        ),
        aircraft=aircraft,
        sites=(
            SiteSpec("R1", (Stage.RECOVERY, Stage.SUPPORT), ("A1",)),
            SiteSpec("R2", (Stage.RECOVERY, Stage.SUPPORT), ("A2",)),
            SiteSpec("P1", (Stage.PRELAUNCH,), ("A1",)),
            SiteSpec("P2", (Stage.PRELAUNCH,), ("A2",)),
        ),
        resources=resources,
        vehicles=(
            VehicleSpec("T1", MotionMode.TOW_TYPE_1, "R1"),
            VehicleSpec("T2", MotionMode.TOW_TYPE_2, "R2"),
        ),
        operations=tuple(operations),
        routes=tuple(routes),
    )


def p1_lifecycle_scenario(
    *,
    motion_mode: MotionMode = MotionMode.TOW_TYPE_1,
    relation_mode: StageRelationMode = StageRelationMode.BATCH_BARRIER,
) -> FourStageScenario:
    """One-aircraft P1 scenario exercising every state and towing subphase."""

    operations = (
        OperationSpec(
            "A1:fold",
            "A1",
            Stage.RECOVERY,
            0.5,
            action_type=ActionType.CHANGE_STATE,
            eligible_site_ids=("R1",),
            state_change=StateChangeType.FOLD,
        ),
        OperationSpec(
            "A1:shutdown",
            "A1",
            Stage.RECOVERY,
            0.5,
            action_type=ActionType.CHANGE_STATE,
            predecessor_ids=("A1:fold",),
            eligible_site_ids=("R1",),
            state_change=StateChangeType.SHUTDOWN,
        ),
        OperationSpec(
            "A1:service",
            "A1",
            Stage.SUPPORT,
            2.0,
            predecessor_ids=("A1:shutdown",),
            eligible_site_ids=("R1",),
            resource_ids=("FIXED_R1",),
        ),
        OperationSpec(
            "A1:final",
            "A1",
            Stage.PRELAUNCH,
            1.0,
            predecessor_ids=("A1:service",),
            eligible_site_ids=("P1",),
            resource_ids=("SHARED_PREP",),
        ),
        OperationSpec(
            "A1:unfold",
            "A1",
            Stage.PRELAUNCH,
            0.5,
            action_type=ActionType.CHANGE_STATE,
            predecessor_ids=("A1:final",),
            eligible_site_ids=("P1",),
            state_change=StateChangeType.UNFOLD,
        ),
        OperationSpec(
            "A1:start_engine",
            "A1",
            Stage.PRELAUNCH,
            0.5,
            action_type=ActionType.CHANGE_STATE,
            predecessor_ids=("A1:unfold",),
            eligible_site_ids=("P1",),
            state_change=StateChangeType.START_ENGINE,
        ),
        OperationSpec(
            "A1:warmup",
            "A1",
            Stage.PRELAUNCH,
            0.5,
            action_type=ActionType.CHANGE_STATE,
            predecessor_ids=("A1:start_engine",),
            eligible_site_ids=("P1",),
            state_change=StateChangeType.WARM_UP,
        ),
    )
    phases = tow_chain(vehicle_start="DEPOT", origin="R1", destination="P1")
    return FourStageScenario(
        config=FourStageConfig(
            scenario_identity=f"p1-lifecycle-{motion_mode.value.lower()}",
            recovery_order=("A1",),
            launch_order=("A1",),
            arrival=ArrivalConfig(
                ArrivalMode.FIXED,
                fixed_times_min=(("A1", 0.0),),
            ),
            prelaunch_launch_mode=relation_mode,
            max_time_min=100.0,
            failure_penalty=200.0,
        ),
        aircraft=(
            AircraftSpec(
                "A1",
                initial_engine_warmed=False,
                recovery_operation_ids=("A1:fold", "A1:shutdown"),
                support_operation_ids=("A1:service",),
                prelaunch_operation_ids=(
                    "A1:final",
                    "A1:unfold",
                    "A1:start_engine",
                    "A1:warmup",
                ),
            ),
        ),
        sites=(
            SiteSpec("R1", (Stage.RECOVERY, Stage.SUPPORT), ("A1",)),
            SiteSpec("P1", (Stage.PRELAUNCH,), ("A1",)),
        ),
        resources=(
            ResourceSpec(
                "FIXED_R1",
                "service",
                kind=ResourceKind.FIXED,
                site_ids=("R1",),
            ),
            ResourceSpec("SHARED_PREP", "prep", capacity=1),
        ),
        vehicles=(
            VehicleSpec(
                "TRACTOR_1",
                motion_mode,
                "DEPOT",
                compatible_aircraft_ids=("A1",),
            ),
        ),
        operations=operations,
        routes=(
            RouteSpec(
                "recover:A1:R1",
                "RECOVERY_ENTRY",
                "R1",
                MotionMode.TAXI_FORWARD,
                1.0,
                compatible_aircraft_ids=("A1",),
            ),
            RouteSpec(
                "tow:A1:R1:P1",
                "R1",
                "P1",
                motion_mode,
                sum(item.duration_min for item in phases),
                vehicle_id="TRACTOR_1",
                vehicle_start_location_id="DEPOT",
                compatible_aircraft_ids=("A1",),
                tow_subphases=phases,
            ),
            RouteSpec(
                "launch:A1:P1",
                "P1",
                "LAUNCH_EXIT",
                MotionMode.TAXI_FORWARD,
                1.0,
                compatible_aircraft_ids=("A1",),
            ),
        ),
    )


def p1_three_aircraft_resource_scenario(
    *,
    capacity: int = 2,
) -> FourStageScenario:
    aircraft_ids = ("A1", "A2", "A3")
    if capacity < 1:
        raise ValueError("capacity must be positive")
    shared_instances = tuple(f"SHARED_{index}" for index in range(1, capacity + 1))
    aircraft = tuple(
        AircraftSpec(
            item,
            support_operation_ids=(f"{item}:support",),
            require_warm_up_for_launch=False,
        )
        for item in aircraft_ids
    )
    sites = tuple(
        SiteSpec(f"R{index}", (Stage.RECOVERY, Stage.SUPPORT, Stage.PRELAUNCH), (item,))
        for index, item in enumerate(aircraft_ids, start=1)
    )
    operations = []
    for index, item in enumerate(aircraft_ids, start=1):
        resource_id = (
            shared_instances[index - 1]
            if index <= len(shared_instances)
            else shared_instances[0]
        )
        operations.append(
            OperationSpec(
                f"{item}:support",
                item,
                Stage.SUPPORT,
                3.0,
                eligible_site_ids=(f"R{index}",),
                resource_ids=(resource_id,),
            )
        )
    routes = []
    for index, item in enumerate(aircraft_ids, start=1):
        routes.extend(
            (
                RouteSpec(
                    f"recover:{item}",
                    "RECOVERY_ENTRY",
                    f"R{index}",
                    MotionMode.TAXI_FORWARD,
                    1.0,
                    compatible_aircraft_ids=(item,),
                    conflict_zone_ids=(f"RECOVERY_{index}",),
                ),
                RouteSpec(
                    f"launch:{item}",
                    f"R{index}",
                    "LAUNCH_EXIT",
                    MotionMode.TAXI_FORWARD,
                    1.0,
                    compatible_aircraft_ids=(item,),
                    conflict_zone_ids=("LAUNCH",),
                ),
            )
        )
    return FourStageScenario(
        config=FourStageConfig(
            scenario_identity=f"p1-shared-capacity-{capacity}",
            recovery_order=aircraft_ids,
            launch_order=aircraft_ids,
            arrival=ArrivalConfig(
                ArrivalMode.FIXED,
                fixed_times_min=tuple((item, 0.0) for item in aircraft_ids),
            ),
            prelaunch_launch_mode=StageRelationMode.PER_AIRCRAFT_OVERLAP,
            max_time_min=100.0,
            failure_penalty=200.0,
        ),
        aircraft=aircraft,
        sites=sites,
        resources=tuple(
            ResourceSpec(resource_id, "support", capacity=1)
            for resource_id in shared_instances
        ),
        operations=tuple(operations),
        routes=tuple(routes),
    )
