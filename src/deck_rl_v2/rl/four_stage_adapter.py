"""Strict bridge from the existing :class:`ScenarioV2` model to four stages.

``ScenarioV2`` predates the configurable arrival and stage-three/four
semantics, typed vehicles and state transitions.  The adapter therefore maps
only facts that the V2 model actually owns and requires a profile for every
missing semantic.  It never guesses task stages, concrete resource instances,
prelaunch sites, vehicles or route candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

from ..scenario import ScenarioV2
from .four_stage_contracts import (
    ActionType,
    AircraftSpec,
    ArrivalConfig,
    ArrivalMode,
    FourStageConfig,
    FourStageScenario,
    EngineState,
    MotionKinematicsSpec,
    OperationSpec,
    ResourceSpec,
    ResourceKind,
    RouteSpec,
    SiteSpec,
    Stage,
    StageRelationMode,
    TaskInputState,
    VehicleSpec,
    WingState,
)
from .four_stage_physics import PhysicalPlanningSpec


@dataclass(frozen=True)
class V2FourStageProfile:
    """Explicit semantics absent from the legacy V2 scenario contract."""

    arrival_mode: ArrivalMode
    stage_relation_mode: StageRelationMode
    prelaunch_task_names_by_aircraft: Mapping[str, tuple[str, ...]]
    prelaunch_site_ids: tuple[str, ...]
    eligible_site_ids_by_operation: Mapping[str, tuple[str, ...]]
    resource_ids_by_operation: Mapping[str, tuple[str, ...]]
    resource_types_by_id: Mapping[str, str]
    vehicles: tuple[VehicleSpec, ...]
    routes: tuple[RouteSpec, ...]
    initial_wing_state_by_aircraft: Mapping[str, WingState]
    initial_engine_state_by_aircraft: Mapping[str, EngineState]
    initial_engine_warmed_by_aircraft: Mapping[str, bool]
    require_warm_up_for_launch_by_aircraft: Mapping[str, bool]
    input_state_by_operation: Mapping[str, TaskInputState] = field(
        default_factory=dict
    )
    mutex_operation_ids_by_operation: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    resource_site_ids_by_id: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    resource_capacities_by_id: Mapping[str, int] = field(default_factory=dict)
    state_operations: tuple[OperationSpec, ...] = ()
    launch_order: tuple[str, ...] = ()
    minimum_intervals_min: tuple[float, ...] = ()
    taxi_kinematics: MotionKinematicsSpec = field(
        default_factory=MotionKinematicsSpec
    )
    failure_penalty: float | None = None
    scenario_identity: str | None = None
    physical_model: PhysicalPlanningSpec | None = None


def adapt_scenario_v2(
    scenario: ScenarioV2,
    profile: V2FourStageProfile,
) -> FourStageScenario:
    """Build a validated four-stage scenario without inventing missing facts."""

    ordered = tuple(
        sorted(scenario.fleet, key=lambda item: (item.recovery_order, item.id))
    )
    recovery_order = tuple(item.id for item in ordered)
    if not recovery_order:
        raise ValueError("cannot adapt an empty V2 fleet")

    if profile.launch_order:
        launch_order = profile.launch_order
    elif all(item.launch_order is not None for item in ordered):
        launch_order = tuple(
            item.id
            for item in sorted(
                ordered,
                key=lambda item: (int(item.launch_order or 0), item.id),
            )
        )
    else:
        raise ValueError(
            "V2 launch order is incomplete; profile.launch_order is required"
        )
    if set(launch_order) != set(recovery_order):
        raise ValueError("profile launch order must contain the selected V2 fleet")

    if profile.arrival_mode is ArrivalMode.FIXED:
        anchor = ordered[0].arrival_time_min
        fixed = tuple(
            (item.id, float(item.arrival_time_min - anchor)) for item in ordered
        )
        if any(time_min < 0.0 for _, time_min in fixed):
            raise ValueError("V2 recovery order conflicts with fixed arrival times")
        arrival = ArrivalConfig(ArrivalMode.FIXED, fixed_times_min=fixed)
    else:
        intervals = profile.minimum_intervals_min
        if not intervals:
            intervals = (float(scenario.recovery_interval_min),) * (
                len(ordered) - 1
            )
        arrival = ArrivalConfig(
            ArrivalMode.MIN_INTERVAL,
            minimum_intervals_min=intervals,
        )

    known_aircraft = set(recovery_order)
    layout_metadata = (
        scenario.metadata.get("layout_input", {})
        if isinstance(scenario.metadata, Mapping)
        else {}
    )
    selected_jobs = layout_metadata.get("selected_job_ids", {})
    launch_jobs = layout_metadata.get("launch_job_ids", {})
    source_statuses = layout_metadata.get("task_statuses", {})
    tasks_by_aircraft: dict[str, tuple[str, ...]] = {}
    for aircraft in ordered:
        if aircraft.id in selected_jobs:
            launch_set = {str(item) for item in launch_jobs.get(aircraft.id, ())}
            ledger = tuple(
                str(item)
                for item in selected_jobs[aircraft.id]
                if str(item) not in launch_set
            )
            pending = {
                item
                for item in ledger
                if str(source_statuses.get(aircraft.id, {}).get(item, "0")) == "0"
            }
            if pending != set(aircraft.tasks):
                raise ValueError(
                    f"{aircraft.id}: V2 pending tasks disagree with the complete layout ledger"
                )
            tasks_by_aircraft[aircraft.id] = ledger
        else:
            tasks_by_aircraft[aircraft.id] = tuple(aircraft.tasks)
    unknown_prelaunch = set(profile.prelaunch_task_names_by_aircraft) - known_aircraft
    if unknown_prelaunch:
        raise ValueError(
            f"prelaunch task map contains unknown aircraft {sorted(unknown_prelaunch)!r}"
        )

    known_task_operation_ids = {
        f"{aircraft.id}:{task_name}"
        for aircraft in ordered
        for task_name in tasks_by_aircraft[aircraft.id]
    }
    known_operation_ids = known_task_operation_ids | {
        item.operation_id for item in profile.state_operations
    }
    unknown_input_states = set(profile.input_state_by_operation) - known_operation_ids
    unknown_mutex_sources = (
        set(profile.mutex_operation_ids_by_operation) - known_operation_ids
    )
    if unknown_input_states or unknown_mutex_sources:
        raise ValueError(
            "profile operation maps reference unknown ids: "
            f"input={sorted(unknown_input_states)!r}, "
            f"mutex={sorted(unknown_mutex_sources)!r}"
        )
    mutex_by_operation: dict[str, set[str]] = {
        operation_id: set() for operation_id in known_operation_ids
    }
    for aircraft in ordered:
        present = set(tasks_by_aircraft[aircraft.id])
        for task_name in tasks_by_aircraft[aircraft.id]:
            operation_id = f"{aircraft.id}:{task_name}"
            for other_name in scenario.task_rules.mutex.get(task_name, ()):
                if other_name not in present:
                    continue
                other_id = f"{aircraft.id}:{other_name}"
                mutex_by_operation[operation_id].add(other_id)
                mutex_by_operation[other_id].add(operation_id)
    for operation_id, other_ids in profile.mutex_operation_ids_by_operation.items():
        unknown = set(other_ids) - known_operation_ids
        if unknown:
            raise ValueError(
                f"{operation_id}: mutex map references unknown ids {sorted(unknown)!r}"
            )
        for other_id in other_ids:
            mutex_by_operation[operation_id].add(other_id)
            mutex_by_operation[other_id].add(operation_id)

    status_map = {
        "0": TaskInputState.PENDING,
        "1": TaskInputState.COMPLETED,
        "2": TaskInputState.SKIPPED,
    }
    for name, mapping in (
        ("initial wing state", profile.initial_wing_state_by_aircraft),
        ("initial engine state", profile.initial_engine_state_by_aircraft),
        ("initial engine warmed", profile.initial_engine_warmed_by_aircraft),
        ("launch warm-up requirement", profile.require_warm_up_for_launch_by_aircraft),
    ):
        if set(mapping) != known_aircraft:
            raise ValueError(
                f"{name} map must cover exactly the selected V2 fleet"
            )
    state_operations = tuple(
        replace(
            operation,
            operation_type=(
                operation.operation_type
                if operation.operation_type != "GENERIC"
                else (
                    operation.state_change.value
                    if operation.state_change is not None
                    else "GENERIC"
                )
            ),
            input_state=profile.input_state_by_operation.get(
                operation.operation_id,
                operation.input_state,
            ),
            mutex_operation_ids=tuple(
                sorted(
                    set(operation.mutex_operation_ids)
                    | mutex_by_operation[operation.operation_id]
                )
            ),
        )
        for operation in profile.state_operations
    )

    operations: list[OperationSpec] = []
    aircraft_specs: list[AircraftSpec] = []
    for aircraft in ordered:
        present_tasks = tasks_by_aircraft[aircraft.id]
        prelaunch_names = set(
            profile.prelaunch_task_names_by_aircraft.get(aircraft.id, ())
        )
        if not prelaunch_names <= set(present_tasks):
            raise ValueError(f"{aircraft.id}: prelaunch map references absent tasks")
        recovery_ids: list[str] = []
        support_ids: list[str] = []
        prelaunch_ids: list[str] = []
        for task_name in present_tasks:
            operation_id = f"{aircraft.id}:{task_name}"
            if operation_id not in profile.eligible_site_ids_by_operation:
                raise ValueError(
                    f"{operation_id}: explicit eligible sites are required"
                )
            if operation_id not in profile.resource_ids_by_operation:
                raise ValueError(
                    f"{operation_id}: explicit concrete resource ids are required"
                )
            stage = (
                Stage.PRELAUNCH
                if task_name in prelaunch_names
                else Stage.SUPPORT
            )
            source_state: TaskInputState | None = None
            if aircraft.id in selected_jobs:
                aircraft_statuses = source_statuses.get(aircraft.id, {})
                if task_name not in aircraft_statuses:
                    raise ValueError(
                        f"{operation_id}: complete layout ledger is missing task status"
                    )
                raw_state = str(aircraft_statuses[task_name])
                if raw_state not in status_map:
                    raise ValueError(
                        f"{operation_id}: unknown layout task status {raw_state!r}"
                    )
                source_state = status_map[raw_state]
                supplied_state = profile.input_state_by_operation.get(operation_id)
                if supplied_state is not None and supplied_state is not source_state:
                    raise ValueError(
                        f"{operation_id}: profile task state conflicts with ScenarioV2"
                    )
            input_state = (
                source_state
                if source_state is not None
                else profile.input_state_by_operation.get(
                    operation_id,
                    TaskInputState.PENDING,
                )
            )
            target = prelaunch_ids if stage is Stage.PRELAUNCH else support_ids
            target.append(operation_id)
            operations.append(
                OperationSpec(
                    operation_id=operation_id,
                    aircraft_id=aircraft.id,
                    stage=stage,
                    duration_min=float(scenario.task_rules.duration(task_name, aircraft)),
                    operation_type=task_name,
                    predecessor_ids=tuple(
                        f"{aircraft.id}:{predecessor}"
                        for predecessor in scenario.task_rules.predecessors(
                            task_name, present_tasks
                        )
                    ),
                    mutex_operation_ids=tuple(
                        sorted(mutex_by_operation[operation_id])
                    ),
                    eligible_site_ids=tuple(
                        profile.eligible_site_ids_by_operation[operation_id]
                    ),
                    resource_ids=tuple(
                        profile.resource_ids_by_operation[operation_id]
                    ),
                    input_state=input_state,
                )
            )
        for operation in state_operations:
            if operation.aircraft_id != aircraft.id:
                continue
            target_ids = (
                recovery_ids
                if operation.stage is Stage.RECOVERY
                else prelaunch_ids
                if operation.stage is Stage.PRELAUNCH
                else support_ids
            )
            target_ids.append(operation.operation_id)
        aircraft_specs.append(
            AircraftSpec(
                aircraft_id=aircraft.id,
                aircraft_type=aircraft.type_name,
                initial_wing_state=profile.initial_wing_state_by_aircraft[
                    aircraft.id
                ],
                initial_engine_state=profile.initial_engine_state_by_aircraft[
                    aircraft.id
                ],
                initial_engine_warmed=profile.initial_engine_warmed_by_aircraft[
                    aircraft.id
                ],
                recovery_operation_ids=tuple(recovery_ids),
                support_operation_ids=tuple(support_ids),
                prelaunch_operation_ids=tuple(prelaunch_ids),
                require_warm_up_for_launch=profile.require_warm_up_for_launch_by_aircraft[
                    aircraft.id
                ],
            )
        )
    operations.extend(state_operations)

    site_ids = {item.id for item in scenario.slots}
    if not set(profile.prelaunch_site_ids) <= site_ids:
        raise ValueError("profile prelaunch sites must be V2 slot ids")
    sites: list[SiteSpec] = []
    for slot in scenario.slots:
        stages: list[Stage] = []
        roles = {item.lower() for item in slot.roles}
        if "recovery_slot" in roles:
            stages.append(Stage.RECOVERY)
        if "support_slot" in roles:
            stages.append(Stage.SUPPORT)
        if slot.id in profile.prelaunch_site_ids:
            stages.append(Stage.PRELAUNCH)
        if not stages:
            continue
        compatible = tuple(
            item.id for item in ordered if item.type_name in slot.supported_types
        )
        sites.append(
            SiteSpec(
                site_id=slot.id,
                supported_stages=tuple(dict.fromkeys(stages)),
                compatible_aircraft_ids=compatible,
                pose_xyh=(slot.pose.x, slot.pose.y, slot.pose.heading_deg),
            )
        )

    used_resource_ids = {
        resource_id
        for operation in operations
        for resource_id in operation.resource_ids
    }
    unknown_resource_types = set(profile.resource_types_by_id) - used_resource_ids
    unknown_resource_sites = set(profile.resource_site_ids_by_id) - used_resource_ids
    unknown_resource_capacities = (
        set(profile.resource_capacities_by_id) - used_resource_ids
    )
    if unknown_resource_types or unknown_resource_sites or unknown_resource_capacities:
        raise ValueError(
            "profile resource maps reference unused ids: "
            f"types={sorted(unknown_resource_types)!r}, "
            f"sites={sorted(unknown_resource_sites)!r}, "
            f"capacities={sorted(unknown_resource_capacities)!r}"
        )
    source_fixed = {
        str(item["id"]): item for item in scenario.task_rules.fixed_resources
    }
    resource_specs: list[ResourceSpec] = []
    for resource_id in sorted(used_resource_ids):
        source = source_fixed.get(resource_id)
        source_sites = (
            tuple(str(item) for item in source.get("slot_ids", ()))
            if source is not None
            else ()
        )
        if source is not None:
            source_type = str(source["type"])
            supplied_type = profile.resource_types_by_id.get(resource_id)
            if supplied_type is not None and supplied_type != source_type:
                raise ValueError(
                    f"{resource_id}: profile resource type conflicts with ScenarioV2"
                )
            if (
                resource_id in profile.resource_site_ids_by_id
                and set(profile.resource_site_ids_by_id[resource_id])
                != set(source_sites)
            ):
                raise ValueError(
                    f"{resource_id}: profile resource sites conflict with ScenarioV2"
                )
            if (
                resource_id in profile.resource_capacities_by_id
                and int(profile.resource_capacities_by_id[resource_id]) != 1
            ):
                raise ValueError(
                    f"{resource_id}: fixed ScenarioV2 resource capacity must remain one"
                )
            resource_type = source_type
            site_ids = source_sites
            capacity = 1
        else:
            if resource_id not in profile.resource_types_by_id:
                raise ValueError(
                    f"resource type map is missing concrete id {resource_id!r}"
                )
            resource_type = profile.resource_types_by_id[resource_id]
            site_ids = tuple(profile.resource_site_ids_by_id.get(resource_id, ()))
            capacity = int(
                profile.resource_capacities_by_id.get(
                    resource_id,
                    1
                    if site_ids
                    else scenario.task_rules.capacities.get(resource_type, 1),
                )
            )
        resource_specs.append(
            ResourceSpec(
                resource_id,
                resource_type,
                kind=(ResourceKind.FIXED if site_ids else ResourceKind.SHARED),
                capacity=capacity,
                site_ids=site_ids,
            )
        )
    resources = tuple(resource_specs)
    resource_by_id = {item.resource_id: item for item in resources}
    for operation in operations:
        if operation.action_type is not ActionType.START_TASK:
            continue
        task_name = operation.operation_id[len(operation.aircraft_id) + 1 :]
        required_types = tuple(
            scenario.task_rules.required_resource_types.get(task_name, ())
        )
        if required_types:
            actual_types = tuple(
                resource_by_id[resource_id].resource_type
                for resource_id in operation.resource_ids
            )
            if sorted(actual_types) != sorted(required_types):
                raise ValueError(
                    f"{operation.operation_id}: bound resource instances do not "
                    "match ScenarioV2 required resource types"
                )
        for resource_id in operation.resource_ids:
            resource = resource_by_id[resource_id]
            if resource.site_ids and not set(operation.eligible_site_ids) <= set(
                resource.site_ids
            ):
                raise ValueError(
                    f"{operation.operation_id}: fixed resource {resource_id} does "
                    "not cover every declared eligible site"
                )

    max_time = float(scenario.max_time_min)
    failure_penalty = (
        float(profile.failure_penalty)
        if profile.failure_penalty is not None
        else max_time + max(1.0, max_time)
    )
    config = FourStageConfig(
        scenario_identity=(
            profile.scenario_identity
            or (
                f"scenario-v2:{scenario.name}:four-stage-p2"
                if profile.physical_model is not None
                else f"scenario-v2:{scenario.name}:four-stage-p1"
            )
        ),
        recovery_order=recovery_order,
        launch_order=launch_order,
        arrival=arrival,
        prelaunch_launch_mode=profile.stage_relation_mode,
        max_time_min=max_time,
        failure_penalty=failure_penalty,
    )
    return FourStageScenario(
        config=config,
        aircraft=tuple(aircraft_specs),
        sites=tuple(sites),
        resources=resources,
        vehicles=profile.vehicles,
        operations=tuple(operations),
        routes=profile.routes,
        taxi_kinematics=profile.taxi_kinematics,
        physical_model=profile.physical_model,
    )


__all__ = ["V2FourStageProfile", "adapt_scenario_v2"]
