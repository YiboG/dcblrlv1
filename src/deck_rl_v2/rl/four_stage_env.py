"""Event-driven P0-P2 environment for four-stage end-to-end scheduling.

The environment is intentionally independent from the existing local slot
allocation learner.  It consumes the immutable contracts in
``four_stage_contracts`` and models the complete episode from the first
recovery start through the final launch completion.  P1 routes are already
validated deterministic options; later milestones can replace the route
catalogue is preserved when no physical model is supplied.  An explicit P2
physical model replaces movement durations with current-state trajectory
candidates, dynamic reservations and execution-time revalidation without
changing the business state machine.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field, replace
import heapq
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .four_stage_audit import audit_four_stage_business
from .four_stage_contracts import (
    ActionBlockDiagnostic,
    ActionBlockReason,
    ActionCandidate,
    ActionType,
    ActivitySnapshot,
    ActivityState,
    AircraftSnapshot,
    AircraftSpec,
    AircraftStage,
    ArrivalMode,
    ConflictZoneSnapshot,
    EngineState,
    EnvironmentFrame,
    EpisodeArtifact,
    EpisodeEnd,
    EventType,
    FourStageEvent,
    FourStageScenario,
    FourStageState,
    FourStageStepResult,
    MotionMode,
    OperationSpec,
    ResourceSnapshot,
    ResourceKind,
    RouteSpec,
    SiteSnapshot,
    Stage,
    StageGates,
    StageRelationMode,
    StateChangeType,
    TaskInputState,
    TaskSnapshot,
    TerminalReason,
    TruncationReason,
    TowSubphase,
    VehicleSnapshot,
    WingState,
    canonical_data,
    canonical_json,
    contract_fingerprint,
)


EPS = 1e-9
RECOVERY_ENTRY = "RECOVERY_ENTRY"
LAUNCH_EXIT = "LAUNCH_EXIT"


def _attributes(**values: Any) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((key, value) for key, value in values.items()))


def _attribute_map(values: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    return {key: value for key, value in values}


@dataclass
class _AircraftRuntime:
    spec: AircraftSpec
    stage: AircraftStage = AircraftStage.OUTSIDE
    location_id: str | None = None
    pose_xyh: tuple[float, float, float] | None = None
    wing_state: WingState = WingState.UNFOLDED
    engine_state: EngineState = EngineState.RUNNING
    engine_warmed: bool = False
    active_activity_ids: set[str] = field(default_factory=set)
    available: bool = False
    recovery_eligible: bool = False
    recovery_completed_at_min: float | None = None
    second_stage_completed_at_min: float | None = None
    prelaunch_completed_at_min: float | None = None
    launch_completed_at_min: float | None = None

@dataclass
class _OperationRuntime:
    spec: OperationSpec
    state: ActivityState = ActivityState.PENDING
    started_at_min: float | None = None
    finished_at_min: float | None = None
    site_id: str | None = None
    completion_count: int = 0


@dataclass
class _SiteRuntime:
    occupant_aircraft_id: str | None = None
    occupied_since_min: float | None = None
    reserved_by_activity_id: str | None = None
    reserved_until_min: float | None = None


@dataclass
class _VehicleRuntime:
    location_id: str
    pose_xyh: tuple[float, float, float] | None = None
    occupied_by_activity_id: str | None = None
    assigned_aircraft_id: str | None = None
    available_at_min: float = 0.0
    current_subphase: TowSubphase | None = None
    subphase_started_at_min: float | None = None
    subphase_ends_at_min: float | None = None


@dataclass
class _ActivityRuntime:
    activity_id: str
    action_id: str
    action_type: ActionType
    aircraft_id: str
    start_min: float
    end_min: float
    task_id: str | None = None
    origin_id: str | None = None
    destination_id: str | None = None
    route_id: str | None = None
    movement_mode: MotionMode | None = None
    vehicle_id: str | None = None
    resource_ids: tuple[str, ...] = ()
    conflict_zone_ids: tuple[str, ...] = ()
    trajectory_ids: tuple[str, ...] = ()
    business_stage: Stage | None = None
    state_change: StateChangeType | None = None
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    physical_candidate_id: str | None = None
    planning_result_status: str | None = None
    generation_state_fingerprint: str | None = None
    execution_validation_id: str | None = None
    free_recovery: bool = False
    free_exit_reachability: str | None = None
    free_exit_reason: str | None = None
    free_nearest_support_location_id: str | None = None
    state: ActivityState = ActivityState.RUNNING


@dataclass
class _TowSubphaseRuntime:
    activity_id: str
    vehicle_id: str
    aircraft_id: str
    subphase: TowSubphase
    origin_id: str
    destination_id: str
    start_min: float
    end_min: float


class FourStageEventEnv:
    """A deterministic, forkable, event-driven four-stage environment.

    Static route durations include the complete P1 movement chain.  For a
    towing option this means any configured dead-head, attach, tow and detach
    time is represented by the route duration and the concrete vehicle remains
    occupied for that full interval.  P1 does not fabricate continuous poses;
    exported routes are explicitly identified as prevalidated catalogue items.
    """

    def __init__(self, scenario: FourStageScenario):
        self.scenario = scenario
        self.config = scenario.config
        self._validate_scenario_links()
        self.reset()

    def _validate_scenario_links(self) -> None:
        operations = {item.operation_id: item for item in self.scenario.operations}
        for aircraft in self.scenario.aircraft:
            expected = (
                set(aircraft.recovery_operation_ids)
                | set(aircraft.support_operation_ids)
                | set(aircraft.prelaunch_operation_ids)
            )
            missing = expected - set(operations)
            if missing:
                raise ValueError(
                    f"{aircraft.aircraft_id}: unknown operations {sorted(missing)!r}"
                )
            for operation_id in aircraft.support_operation_ids:
                operation = operations[operation_id]
                if operation.aircraft_id != aircraft.aircraft_id or operation.stage is not Stage.SUPPORT:
                    raise ValueError(
                        f"{operation_id}: support operation identity or stage mismatch"
                    )
            for operation_id in aircraft.recovery_operation_ids:
                operation = operations[operation_id]
                if (
                    operation.aircraft_id != aircraft.aircraft_id
                    or operation.stage is not Stage.RECOVERY
                ):
                    raise ValueError(
                        f"{operation_id}: recovery operation identity or stage mismatch"
                    )
            for operation_id in aircraft.prelaunch_operation_ids:
                operation = operations[operation_id]
                if operation.aircraft_id != aircraft.aircraft_id or operation.stage is not Stage.PRELAUNCH:
                    raise ValueError(
                        f"{operation_id}: prelaunch operation identity or stage mismatch"
                    )
        operation_ids = set(operations)
        for operation in operations.values():
            if not set(operation.predecessor_ids) <= operation_ids:
                raise ValueError(
                    f"{operation.operation_id}: unknown predecessor operation"
                )

    def reset(self) -> EnvironmentFrame:
        self.time_min = 0.0
        self._physical_state_revision = 0
        self._physical_candidate_cache: dict[str, Any] = {}
        self._physical_planning_cache: dict[str, Any] = {}
        self._physical_trajectory_history: list[Any] = []
        self._physical_trajectory_activity: dict[str, str] = {}
        self._physical_reservation_history: list[Any] = []
        self._physical_reservation_activity: dict[str, str] = {}
        self._active_physical_reservations: dict[str, Any] = {}
        self._active_physical_occupancies: dict[str, Any] = {}
        self._physical_occupancy_ids_by_activity: dict[str, set[str]] = {}
        self._candidate_generation_statistics: dict[str, Any] = {}
        self._current_candidate_generation_statistics: dict[str, Any] = {}
        self._current_known_legal_not_submitted = 0
        self._physical_free_locations: dict[
            str, tuple[float, float, float]
        ] = {}
        self._physical_free_metadata: dict[str, dict[str, Any]] = {}
        self._physical_execution_validations: list[dict[str, Any]] = []
        self._physical_result_by_activity: dict[str, Any] = {}
        self._engine_protection_intervals: list[dict[str, Any]] = []
        self._engine_protection_open: dict[str, float] = {}
        self._last_complete_legal_action_count = 0
        self._physical_planner = None
        if self.scenario.physical_model is not None:
            from .four_stage_physics import FourStagePhysicalPlanner

            self._physical_planner = FourStagePhysicalPlanner(
                self.scenario.physical_model
            )
        self.recovery_index = 0
        self.launch_index = 0
        self.cumulative_reward = 0.0
        self.first_recovery_start_min: float | None = None
        self.last_launch_completion_min: float | None = None
        self.decision_count = 0
        self._end = EpisodeEnd()
        self._terminal_detail = ""
        self._final_candidates: tuple[ActionCandidate, ...] = ()

        self._aircraft = {
            item.aircraft_id: _AircraftRuntime(
                spec=item,
                wing_state=item.initial_wing_state,
                engine_state=item.initial_engine_state,
                engine_warmed=item.initial_engine_warmed,
            )
            for item in self.scenario.aircraft
        }
        self._operations = {
            item.operation_id: _OperationRuntime(
                item,
                state=(
                    ActivityState.COMPLETED
                    if item.input_state is TaskInputState.COMPLETED
                    else ActivityState.SKIPPED
                    if item.input_state is TaskInputState.SKIPPED
                    else ActivityState.PENDING
                ),
            )
            for item in self.scenario.operations
        }
        self._sites = {item.site_id: _SiteRuntime() for item in self.scenario.sites}
        self._resources = {
            item.resource_id: set() for item in self.scenario.resources
        }
        self._vehicles = {
            item.vehicle_id: _VehicleRuntime(
                item.initial_location_id,
                pose_xyh=self._initial_physical_pose(item.initial_location_id),
            )
            for item in self.scenario.vehicles
        }
        self._conflict_zones: dict[str, str | None] = {
            zone_id: None
            for route in self.scenario.routes
            for zone_id in route.conflict_zone_ids
        }

        self._queue: list[tuple[float, int, str, dict[str, Any]]] = []
        self._queue_sequence = 0
        self._event_sequence = 0
        self._activity_sequence = 0
        self._events: list[FourStageEvent] = []
        self._decisions: list[ActionCandidate] = []
        self._activities: dict[str, _ActivityRuntime] = {}
        self._activity_intervals: list[dict[str, Any]] = []
        self._site_intervals: list[dict[str, Any]] = []
        self._resource_intervals: list[dict[str, Any]] = []
        self._vehicle_intervals: list[dict[str, Any]] = []
        self._tow_subphase_intervals: list[dict[str, Any]] = []
        self._state_transition_intervals: list[dict[str, Any]] = []
        self._tow_subphases: dict[
            tuple[str, TowSubphase], _TowSubphaseRuntime
        ] = {}
        self._gate_times: dict[str, float] = {}
        self._all_recovered = False
        self._second_stage_complete = False
        self._prepared_aircraft: set[str] = set()
        self._batch_launch_barrier_open = False

        if self.config.arrival.mode is ArrivalMode.FIXED:
            for aircraft_id, time_min in self.config.arrival.fixed_times_min:
                self._schedule(time_min, "arrival", aircraft_id=aircraft_id)
        else:
            first = self.config.recovery_order[0]
            self._schedule(0.0, "eligible", aircraft_id=first)

        self._process_events_at_current_time()
        self._refresh_gates()
        self._settle_terminal(initial=True)
        return self.frame()

    # ------------------------------------------------------------------
    # Public immutable interaction surface

    @property
    def done(self) -> bool:
        return self._end.done

    @property
    def terminated(self) -> bool:
        return self._end.terminated

    @property
    def truncated(self) -> bool:
        return self._end.truncated

    @property
    def terminal_reason(self) -> TerminalReason:
        return self._end.terminal_reason

    def observe(self) -> FourStageState:
        aircraft = tuple(
            AircraftSnapshot(
                aircraft_id=aircraft_id,
                stage=runtime.stage,
                location_id=runtime.location_id,
                position_kind=self._position_kind(runtime),
                pose_xyh=(runtime.pose_xyh or self._site_pose(runtime.location_id)),
                wing_state=runtime.wing_state,
                engine_state=runtime.engine_state,
                engine_warmed=runtime.engine_warmed,
                active_activity_id=(
                    sorted(runtime.active_activity_ids)[0]
                    if runtime.active_activity_ids
                    else None
                ),
                active_activity_ids=tuple(sorted(runtime.active_activity_ids)),
                recovery_completed_at_min=runtime.recovery_completed_at_min,
                second_stage_completed_at_min=runtime.second_stage_completed_at_min,
                prelaunch_completed_at_min=runtime.prelaunch_completed_at_min,
                launch_completed_at_min=runtime.launch_completed_at_min,
            )
            for aircraft_id, runtime in self._aircraft.items()
        )
        tasks = tuple(
            TaskSnapshot(
                task_id=operation_id,
                aircraft_id=runtime.spec.aircraft_id,
                stage=runtime.spec.stage,
                state=self._visible_operation_state(runtime),
                input_state=runtime.spec.input_state,
                required=runtime.spec.required,
                duration_min=runtime.spec.duration_min,
                predecessor_ids=runtime.spec.predecessor_ids,
                mutex_operation_ids=runtime.spec.mutex_operation_ids,
                resource_ids=runtime.spec.resource_ids,
                state_change=runtime.spec.state_change,
                site_id=runtime.site_id,
                started_at_min=runtime.started_at_min,
                finished_at_min=runtime.finished_at_min,
                completion_count=runtime.completion_count,
                operation_type=runtime.spec.operation_type,
            )
            for operation_id, runtime in self._operations.items()
        )
        sites = tuple(
            SiteSnapshot(
                site_id=site.site_id,
                occupant_aircraft_id=self._sites[site.site_id].occupant_aircraft_id,
                occupied_since_min=self._sites[site.site_id].occupied_since_min,
                reserved_until_min=self._sites[site.site_id].reserved_until_min,
                reserved_by_activity_id=self._sites[site.site_id].reserved_by_activity_id,
                supported_stages=site.supported_stages,
                pose_xyh=self._site_pose(site.site_id),
                site_kind="FORMAL",
                successor_reachability="NOT_APPLICABLE",
            )
            for site in self.scenario.sites
        ) + tuple(
            SiteSnapshot(
                site_id=site_id,
                occupant_aircraft_id=self._sites[site_id].occupant_aircraft_id,
                occupied_since_min=self._sites[site_id].occupied_since_min,
                reserved_until_min=self._sites[site_id].reserved_until_min,
                reserved_by_activity_id=self._sites[
                    site_id
                ].reserved_by_activity_id,
                supported_stages=(Stage.RECOVERY,),
                pose_xyh=self._physical_free_locations[site_id],
                site_kind="FREE",
                successor_reachability=str(
                    self._physical_free_metadata.get(site_id, {}).get(
                        "exit_reachability", "UNKNOWN"
                    )
                ),
            )
            for site_id in sorted(self._physical_free_locations)
        )
        resources = tuple(
            ResourceSnapshot(
                resource_id=resource.resource_id,
                resource_type=resource.resource_type,
                occupied_by_activity_id=(
                    sorted(self._resources[resource.resource_id])[0]
                    if self._resources[resource.resource_id]
                    else None
                ),
                occupied_by_activity_ids=tuple(
                    sorted(self._resources[resource.resource_id])
                ),
                capacity=resource.capacity,
                kind=resource.kind,
                site_ids=resource.site_ids,
                available_at_min=self._resource_available_at(resource.resource_id),
            )
            for resource in self.scenario.resources
        )
        vehicle_by_id = {item.vehicle_id: item for item in self.scenario.vehicles}
        vehicles = tuple(
            VehicleSnapshot(
                vehicle_id=vehicle_id,
                vehicle_type=vehicle_by_id[vehicle_id].motion_mode,
                location_id=runtime.location_id,
                occupied_by_activity_id=runtime.occupied_by_activity_id,
                assigned_aircraft_id=runtime.assigned_aircraft_id,
                available_at_min=runtime.available_at_min,
                current_subphase=runtime.current_subphase,
                subphase_started_at_min=runtime.subphase_started_at_min,
                subphase_ends_at_min=runtime.subphase_ends_at_min,
                pose_xyh=self._vehicle_pose_xyh(vehicle_id, runtime),
            )
            for vehicle_id, runtime in self._vehicles.items()
        )
        conflict_zones = tuple(
            ConflictZoneSnapshot(
                conflict_zone_id=zone_id,
                occupied_by_activity_id=activity_id,
                available_at_min=(
                    self._activities[activity_id].end_min
                    if activity_id is not None
                    else self.time_min
                ),
            )
            for zone_id, activity_id in sorted(self._conflict_zones.items())
        )
        running = tuple(
            ActivitySnapshot(
                activity_id=activity.activity_id,
                action_type=activity.action_type,
                state=activity.state,
                aircraft_id=activity.aircraft_id,
                started_at_min=activity.start_min,
                finishes_at_min=activity.end_min,
                location_id=activity.destination_id or activity.origin_id,
                task_id=activity.task_id,
                vehicle_id=activity.vehicle_id,
                resource_ids=activity.resource_ids,
                origin_id=activity.origin_id,
                destination_id=activity.destination_id,
                route_id=activity.route_id,
                trajectory_id=(
                    activity.trajectory_ids[0]
                    if activity.trajectory_ids
                    else activity.route_id
                ),
                trajectory_ids=activity.trajectory_ids,
                movement_mode=activity.movement_mode,
                conflict_zone_ids=activity.conflict_zone_ids,
                business_stage=activity.business_stage,
                state_change=activity.state_change,
                tow_subphase=(
                    self._vehicles[activity.vehicle_id].current_subphase
                    if activity.vehicle_id is not None
                    else None
                ),
                physical_candidate_id=activity.physical_candidate_id,
                planning_result_status=activity.planning_result_status,
                generation_state_fingerprint=activity.generation_state_fingerprint,
                execution_validation_id=activity.execution_validation_id,
            )
            for activity in sorted(self._activities.values(), key=lambda item: item.activity_id)
            if activity.state is ActivityState.RUNNING
        )
        pending = tuple(self._pending_event_contract(item) for item in sorted(self._queue))
        return FourStageState(
            scenario_identity=self.config.scenario_identity,
            time_min=self.time_min,
            phase=self._phase(),
            gates=StageGates(
                all_recovered=self._all_recovered,
                second_stage_complete=self._second_stage_complete,
                prepared_aircraft_ids=tuple(
                    aircraft_id
                    for aircraft_id in self.config.launch_order
                    if aircraft_id in self._prepared_aircraft
                ),
                batch_launch_barrier_open=self._batch_launch_barrier_open,
            ),
            recovery_index=self.recovery_index,
            launch_index=self.launch_index,
            aircraft=aircraft,
            tasks=tasks,
            sites=sites,
            resources=resources,
            vehicles=vehicles,
            conflict_zones=conflict_zones,
            running_activities=running,
            pending_events=pending,
            cumulative_reward=self.cumulative_reward,
            first_recovery_start_min=self.first_recovery_start_min,
            last_launch_completion_min=self.last_launch_completion_min,
            end=self._end,
            decision_count=self.decision_count,
            event_count=len(self._events),
            physical_state_revision=self._physical_state_revision,
            physical_trajectories=tuple(self._physical_trajectory_history),
            physical_reservations=(
                tuple(self._physical_reservation_history)
                + self._current_stationary_engine_reservations()
            ),
            candidate_generation_statistics=_attributes(
                **self._current_candidate_generation_statistics
            ),
        )

    def frame(self) -> EnvironmentFrame:
        actions = self.candidate_actions()
        complete_count = (
            0
            if self._end.terminated
            else max(len(actions), self._last_complete_legal_action_count)
        )
        return EnvironmentFrame(
            state=self.observe(),
            candidate_actions=actions,
            complete_legal_action_count=complete_count,
            candidate_catalog_truncated=(
                not self._end.terminated
                and self._last_complete_legal_action_count > len(actions)
            ),
            rejection_diagnostics=self.rejection_diagnostics(),
        )

    def legal_actions(self) -> tuple[ActionCandidate, ...]:
        return self.candidate_actions()

    def candidate_actions(self) -> tuple[ActionCandidate, ...]:
        if self._end.truncated:
            return self._final_candidates
        if self._end.terminated:
            return ()
        return self._build_actions()

    def rejection_diagnostics(self) -> tuple[ActionBlockDiagnostic, ...]:
        """Explain masked symbolic activities without mutating environment state."""

        rows: list[ActionBlockDiagnostic] = []
        for operation_id, operation in self._operations.items():
            if operation.state is not ActivityState.PENDING:
                continue
            aircraft = self._aircraft[operation.spec.aircraft_id]
            if operation.spec.stage is Stage.RECOVERY:
                gate_open = aircraft.recovery_completed_at_min is not None
            elif operation.spec.stage is Stage.SUPPORT:
                gate_open = self._all_recovered
            else:
                gate_open = self._second_stage_complete
            blockers = list(self._operation_blockers(operation, aircraft))
            if not gate_open:
                blockers.insert(
                    0,
                    (ActionBlockReason.STAGE_GATE, f"{operation.spec.stage.value} gate is closed"),
                )
            for reason, detail in blockers:
                rows.append(
                    ActionBlockDiagnostic(
                        subject_kind="operation",
                        subject_id=operation_id,
                        aircraft_id=operation.spec.aircraft_id,
                        reason=reason,
                        detail=detail,
                    )
                )
        if self.launch_index < len(self.config.launch_order):
            launch_aircraft = self.config.launch_order[self.launch_index]
            for reason, detail in self._launch_readiness_blockers(launch_aircraft):
                rows.append(
                    ActionBlockDiagnostic(
                        subject_kind="launch",
                        subject_id=f"launch:{launch_aircraft}",
                        aircraft_id=launch_aircraft,
                        reason=reason,
                        detail=detail,
                    )
                )
        for aircraft_id, aircraft in self._aircraft.items():
            origins = {aircraft.location_id}
            if (
                self.recovery_index < len(self.config.recovery_order)
                and self.config.recovery_order[self.recovery_index] == aircraft_id
            ):
                origins.add(RECOVERY_ENTRY)
            for route in self.scenario.routes:
                if route.origin_id not in origins:
                    continue
                for reason, detail in self._route_blockers(route, aircraft_id):
                    rows.append(
                        ActionBlockDiagnostic(
                            subject_kind="route",
                            subject_id=route.route_id,
                            aircraft_id=aircraft_id,
                            reason=reason,
                            detail=detail,
                        )
                    )
        unique = {
            (row.subject_kind, row.subject_id, row.aircraft_id, row.reason, row.detail): row
            for row in rows
        }
        return tuple(
            unique[key]
            for key in sorted(
                unique,
                key=lambda item: (
                    item[0],
                    item[1],
                    item[2] or "",
                    item[3].value,
                    item[4],
                ),
            )
        )

    def _launch_readiness_blockers(
        self,
        aircraft_id: str,
    ) -> tuple[tuple[ActionBlockReason, str], ...]:
        aircraft = self._aircraft[aircraft_id]
        blockers: list[tuple[ActionBlockReason, str]] = []
        required_operations = (
            aircraft.spec.recovery_operation_ids
            + aircraft.spec.support_operation_ids
            + aircraft.spec.prelaunch_operation_ids
        )
        incomplete = [
            item
            for item in required_operations
            if not self._required_operation_satisfied(self._operations[item])
        ]
        if incomplete:
            blockers.append(
                (
                    ActionBlockReason.PREDECESSOR,
                    f"required operations incomplete: {','.join(incomplete)}",
                )
            )
        if not self._at_stage_site(aircraft.location_id, Stage.PRELAUNCH):
            blockers.append(
                (ActionBlockReason.SITE, "aircraft is not at a qualified prelaunch site")
            )
        if aircraft.wing_state is not WingState.UNFOLDED:
            blockers.append((ActionBlockReason.STATE_CONDITION, "wings are not unfolded"))
        if aircraft.engine_state is not EngineState.RUNNING:
            blockers.append((ActionBlockReason.STATE_CONDITION, "engine is not running"))
        if aircraft.spec.require_warm_up_for_launch and not aircraft.engine_warmed:
            blockers.append((ActionBlockReason.STATE_CONDITION, "warm-up is incomplete"))
        if aircraft.active_activity_ids:
            blockers.append((ActionBlockReason.MUTEX, "aircraft still has active activities"))
        if not self._second_stage_complete:
            blockers.append(
                (ActionBlockReason.STAGE_GATE, "second-stage completion gate is closed")
            )
        if (
            self.config.stage_relation_mode is StageRelationMode.BATCH_BARRIER
            and not self._batch_launch_barrier_open
        ):
            blockers.append((ActionBlockReason.STAGE_GATE, "batch launch barrier is closed"))
        return tuple(dict.fromkeys(blockers))

    def fork(self) -> "FourStageEventEnv":
        return copy.deepcopy(self)

    def state_key(self) -> str:
        payload = self.observe().as_dict()
        payload.pop("candidate_generation_statistics", None)
        return contract_fingerprint(payload)

    def _physical_state_fingerprint(self) -> str:
        """Stable binding used to reject candidates generated for old state."""

        from .four_stage_physics import physical_fingerprint

        return physical_fingerprint(
            {
                "scenario": self.config.scenario_identity,
                "revision": self._physical_state_revision,
                "time_min": self.time_min,
                "aircraft": {
                    aircraft_id: {
                        "stage": runtime.stage.value,
                        "location_id": runtime.location_id,
                        "pose_xyh": runtime.pose_xyh
                        or self._site_pose(runtime.location_id),
                        "wing_state": runtime.wing_state.value,
                        "engine_state": runtime.engine_state.value,
                        "engine_warmed": runtime.engine_warmed,
                        "active": sorted(runtime.active_activity_ids),
                    }
                    for aircraft_id, runtime in sorted(self._aircraft.items())
                },
                "vehicles": {
                    vehicle_id: {
                        "location_id": runtime.location_id,
                        "pose_xyh": runtime.pose_xyh,
                        "activity_id": runtime.occupied_by_activity_id,
                    }
                    for vehicle_id, runtime in sorted(self._vehicles.items())
                },
                "active_reservations": sorted(
                    self._active_physical_reservations
                ),
            }
        )

    # ------------------------------------------------------------------
    # Candidate generation

    def _build_actions(self) -> tuple[ActionCandidate, ...]:
        actions: list[ActionCandidate] = []
        actions.extend(self._recovery_actions())
        if any(
            not self._operation_satisfied(self._operations[operation_id])
            for aircraft in self.scenario.aircraft
            for operation_id in aircraft.recovery_operation_ids
        ):
            actions.extend(self._stage_actions(Stage.RECOVERY))
        if self._all_recovered:
            pending_support = any(
                self._operations[operation_id].state is ActivityState.PENDING
                for aircraft in self.scenario.aircraft
                for operation_id in aircraft.support_operation_ids
            )
            if not self._second_stage_complete or pending_support:
                actions.extend(self._stage_actions(Stage.SUPPORT))
        if self._second_stage_complete:
            actions.extend(self._stage_actions(Stage.PRELAUNCH))
            actions.extend(self._launch_actions())
        if self._queue:
            next_time = self._queue[0][0]
            if next_time > self.time_min + EPS:
                actions.append(
                    ActionCandidate(
                        action_id=f"advance:{next_time:.9f}",
                        action_type=ActionType.ADVANCE,
                        estimated_duration_min=next_time - self.time_min,
                        earliest_start_min=self.time_min,
                        attributes=_attributes(next_event_time_min=next_time),
                    )
                )
        actions.sort(key=self._action_sort_key)
        truncated = int(
            self._current_known_legal_not_submitted
        )
        self._last_complete_legal_action_count = len(actions) + truncated
        return tuple(actions)

    def _recovery_actions(self) -> list[ActionCandidate]:
        if self.scenario.physical_model is not None:
            return self._physical_recovery_actions()
        if self.recovery_index >= len(self.config.recovery_order):
            return []
        aircraft_id = self.config.recovery_order[self.recovery_index]
        runtime = self._aircraft[aircraft_id]
        if (
            not runtime.available
            or not runtime.recovery_eligible
            or runtime.active_activity_ids
            or runtime.stage is not AircraftStage.OUTSIDE
        ):
            return []
        actions: list[ActionCandidate] = []
        for route in self.scenario.routes:
            if route.origin_id != RECOVERY_ENTRY or route.destination_id == LAUNCH_EXIT:
                continue
            if route.motion_mode is not MotionMode.TAXI_FORWARD:
                continue
            if not self._route_available(route, aircraft_id):
                continue
            site = self._site_spec(route.destination_id)
            if site is None or Stage.RECOVERY not in site.supported_stages:
                continue
            actions.append(
                self._route_action(
                    ActionType.RECOVER,
                    aircraft_id,
                    route,
                    business_stage=Stage.RECOVERY,
                )
            )
        return actions

    def _physical_recovery_actions(self) -> list[ActionCandidate]:
        from .four_stage_physics import PlanningStatus

        if self.recovery_index >= len(self.config.recovery_order):
            return []
        aircraft_id = self.config.recovery_order[self.recovery_index]
        runtime = self._aircraft[aircraft_id]
        if (
            not runtime.available
            or not runtime.recovery_eligible
            or runtime.active_activity_ids
            or runtime.stage is not AircraftStage.OUTSIDE
        ):
            return []
        actions: list[ActionCandidate] = []
        for route in self.scenario.routes:
            if route.origin_id != RECOVERY_ENTRY or route.destination_id == LAUNCH_EXIT:
                continue
            if route.motion_mode is not MotionMode.TAXI_FORWARD:
                continue
            if not self._route_available(route, aircraft_id):
                continue
            site = self._site_spec(route.destination_id)
            if site is None or Stage.RECOVERY not in site.supported_stages:
                continue
            actions.extend(
                self._physical_route_actions(
                    ActionType.RECOVER,
                    aircraft_id,
                    route,
                    business_stage=Stage.RECOVERY,
                )
            )

        model = self.scenario.physical_model
        assert model is not None and self._physical_planner is not None
        support_operations = [
            self._operations[item].spec
            for item in runtime.spec.support_operation_ids
            if self._operations[item].state is ActivityState.PENDING
            and self._operations[item].spec.required
        ]
        support_goals = tuple(
            (site.site_id, model.location_pose(site.site_id))
            for site in self.scenario.sites
            if Stage.SUPPORT in site.supported_stages
            and (
                not site.compatible_aircraft_ids
                or aircraft_id in site.compatible_aircraft_ids
            )
            and (
                not support_operations
                or any(
                    (
                        not operation.eligible_site_ids
                        or site.site_id in operation.eligible_site_ids
                    )
                    and self._operation_resources_cover_site(
                        operation, site.site_id
                    )
                    for operation in support_operations
                )
            )
        )
        free_key = (
            f"free:{aircraft_id}:r{self._physical_state_revision}:"
            f"{self._physical_state_fingerprint()}"
        )
        batch = self._physical_planning_cache.get(free_key)
        if batch is None:
            batch = self._physical_planner.generate_free_recovery_candidates(
                aircraft_count=len(self._aircraft),
                aircraft_id=aircraft_id,
                start_pose=model.recovery_entry_pose,
                wing_state=runtime.wing_state.value,
                engine_state=runtime.engine_state.value,
                state_revision=self._physical_state_revision,
                state_fingerprint=self._physical_state_fingerprint(),
                occupied=self._physical_stationary_occupancies(
                    exclude_aircraft_id=aircraft_id
                ),
                support_goals=support_goals,
                start_time_min=self.time_min,
            )
            self._physical_planning_cache[free_key] = batch
            stats = batch.statistics
            free_stats = {
                "free_sampled": stats.sampled,
                "free_geometrically_valid": stats.geometrically_valid,
                "free_recovery_success": stats.recovery_success,
                "free_full_legal_count": stats.full_legal_count,
                "free_policy_candidate_count": stats.policy_candidate_count,
                "free_truncated_count": stats.truncated_count,
                "free_cache_hits": stats.cache_hits,
                "free_planner_timeouts": stats.planner_timeouts,
                "free_wall_clock_s": stats.wall_clock_s,
                "free_rejection_counts": stats.rejection_counts,
                "free_coverage_bounds_xy_m": stats.coverage_bounds_xy_m,
                "known_legal_not_submitted": stats.truncated_count,
            }
            self._candidate_generation_statistics.update(free_stats)
            self._current_candidate_generation_statistics.update(free_stats)
            self._current_known_legal_not_submitted = stats.truncated_count
        free_actions_key = f"{free_key}:actions"
        cached_free_actions = self._physical_planning_cache.get(
            free_actions_key
        )
        if cached_free_actions is not None:
            actions.extend(cached_free_actions)
            return actions
        generated_free_actions: list[ActionCandidate] = []
        for free in batch.policy_candidates:
            pose_xyh = free.pose.as_xyh_deg()
            request = self._physical_request_for_route(
                ActionType.RECOVER,
                aircraft_id,
                None,
                target_location_id=free.location_id,
                target_pose_xyh=pose_xyh,
            )
            refreshed = self._physical_planner.revalidate(
                free.recovery_result,
                request,
                self._physical_state_revision,
                self._physical_state_fingerprint(),
                self._physical_dynamic_occupancies(),
            )
            self._record_physical_planning_result(refreshed)
            if refreshed.status is not PlanningStatus.SUCCESS:
                continue
            action = self._physical_action_from_result(
                action_type=ActionType.RECOVER,
                aircraft_id=aircraft_id,
                route=None,
                business_stage=Stage.RECOVERY,
                target_location_id=free.location_id,
                target_pose_xyh=pose_xyh,
                request=request,
                result=refreshed,
            )
            attrs = dict(action.attributes)
            attrs.update(
                {
                    "free_recovery": True,
                    "initial_wing_state": free.initial_wing_state,
                    "exit_reachability": free.exit_reachability.value,
                    "exit_reason": free.exit_reason,
                    "nearest_support_location_id": free.nearest_support_location_id,
                }
            )
            generated_free_actions.append(
                replace(action, attributes=tuple(sorted(attrs.items())))
            )
            self._physical_candidate_cache[
                generated_free_actions[-1].action_id
            ] = (
                self._physical_candidate_cache.pop(action.action_id)
            )
        self._physical_planning_cache[free_actions_key] = tuple(
            generated_free_actions
        )
        actions.extend(generated_free_actions)
        return actions

    def _stage_actions(self, stage: Stage) -> list[ActionCandidate]:
        actions: list[ActionCandidate] = []
        for aircraft_id in self.config.recovery_order:
            aircraft = self._aircraft[aircraft_id]
            if aircraft.stage is AircraftStage.LAUNCHED:
                continue
            if stage is Stage.RECOVERY:
                if aircraft.recovery_completed_at_min is None:
                    continue
                operation_ids = aircraft.spec.recovery_operation_ids
            elif stage is Stage.SUPPORT:
                operation_ids = aircraft.spec.support_operation_ids
            else:
                operation_ids = aircraft.spec.prelaunch_operation_ids
            pending = [
                self._operations[operation_id]
                for operation_id in operation_ids
                if not self._operation_satisfied(self._operations[operation_id])
            ]
            for operation in pending:
                if not self._operation_available(operation, aircraft):
                    continue
                actions.append(
                    ActionCandidate(
                        action_id=f"{operation.spec.action_type.value.lower()}:{aircraft_id}:{operation.spec.operation_id}",
                        action_type=operation.spec.action_type,
                        aircraft_id=aircraft_id,
                        task_id=operation.spec.operation_id,
                        target_location_id=aircraft.location_id,
                        resource_ids=operation.spec.resource_ids,
                        estimated_duration_min=operation.spec.duration_min,
                        earliest_start_min=self.time_min,
                        attributes=_attributes(
                            stage=stage.value,
                            state_change=operation.spec.state_change,
                        ),
                    )
                )
            if stage is Stage.RECOVERY:
                continue
            if aircraft.active_activity_ids:
                continue
            movable = [
                item for item in pending if self._operation_ready_except_location(item)
            ]
            if movable and any(
                not (
                    self._operation_can_run_at(item.spec, aircraft.location_id)
                    and self._operation_resources_cover_site(
                        item.spec, aircraft.location_id
                    )
                )
                for item in movable
            ):
                actions.extend(self._movement_actions(aircraft_id, stage, movable))
            elif not pending and stage is Stage.PRELAUNCH and not self._at_stage_site(
                aircraft.location_id, Stage.PRELAUNCH
            ):
                actions.extend(self._movement_actions(aircraft_id, stage, pending))
        return actions

    def _movement_actions(
        self,
        aircraft_id: str,
        stage: Stage,
        pending: list[_OperationRuntime],
    ) -> list[ActionCandidate]:
        aircraft = self._aircraft[aircraft_id]
        if aircraft.location_id is None:
            return []
        actions: list[ActionCandidate] = []
        if self.scenario.physical_model is not None and aircraft.location_id in self._physical_free_locations:
            if aircraft.engine_state is not EngineState.RUNNING:
                return []
            for site in self.scenario.sites:
                if stage not in site.supported_stages:
                    continue
                if site.compatible_aircraft_ids and aircraft_id not in site.compatible_aircraft_ids:
                    continue
                if pending and not any(
                    self._operation_can_run_at(item.spec, site.site_id)
                    and self._operation_resources_cover_site(item.spec, site.site_id)
                    for item in pending
                ):
                    continue
                target = self._sites[site.site_id]
                if target.occupant_aircraft_id is not None or target.reserved_by_activity_id is not None:
                    continue
                actions.extend(
                    self._physical_route_actions(
                        ActionType.MOVE,
                        aircraft_id,
                        None,
                        business_stage=stage,
                        target_location_id=site.site_id,
                    )
                )
            return actions
        for route in self.scenario.routes:
            if route.origin_id != aircraft.location_id:
                continue
            site = self._site_spec(route.destination_id)
            if site is None or stage not in site.supported_stages:
                continue
            if pending and not any(
                self._operation_can_run_at(item.spec, route.destination_id)
                and self._operation_resources_cover_site(
                    item.spec, route.destination_id
                )
                for item in pending
            ):
                continue
            if self._route_available(route, aircraft_id):
                if self.scenario.physical_model is not None:
                    actions.extend(
                        self._physical_route_actions(
                            ActionType.MOVE,
                            aircraft_id,
                            route,
                            business_stage=stage,
                        )
                    )
                else:
                    actions.append(
                        self._route_action(
                            ActionType.MOVE,
                            aircraft_id,
                            route,
                            business_stage=stage,
                        )
                    )
        return actions

    def _launch_actions(self) -> list[ActionCandidate]:
        if self.launch_index >= len(self.config.launch_order):
            return []
        aircraft_id = self.config.launch_order[self.launch_index]
        aircraft = self._aircraft[aircraft_id]
        if aircraft_id not in self._prepared_aircraft or aircraft.active_activity_ids:
            return []
        if (
            self.config.stage_relation_mode is StageRelationMode.BATCH_BARRIER
            and not self._batch_launch_barrier_open
        ):
            return []
        actions: list[ActionCandidate] = []
        for route in self.scenario.routes:
            if route.origin_id != aircraft.location_id or route.destination_id != LAUNCH_EXIT:
                continue
            if route.motion_mode is not MotionMode.TAXI_FORWARD:
                continue
            if self._route_available(route, aircraft_id):
                if self.scenario.physical_model is not None:
                    actions.extend(
                        self._physical_route_actions(
                            ActionType.LAUNCH,
                            aircraft_id,
                            route,
                            business_stage=Stage.LAUNCH,
                        )
                    )
                else:
                    actions.append(
                        self._route_action(
                            ActionType.LAUNCH,
                            aircraft_id,
                            route,
                            business_stage=Stage.LAUNCH,
                        )
                    )
        return actions

    def _route_action(
        self,
        action_type: ActionType,
        aircraft_id: str,
        route: RouteSpec,
        *,
        business_stage: Stage,
    ) -> ActionCandidate:
        return ActionCandidate(
            action_id=f"{action_type.value.lower()}:{aircraft_id}:{route.route_id}",
            action_type=action_type,
            aircraft_id=aircraft_id,
            target_location_id=route.destination_id,
            movement_mode=route.motion_mode,
            vehicle_id=route.vehicle_id,
            trajectory_id=route.route_id,
            estimated_duration_min=route.duration_min,
            earliest_start_min=self.time_min,
            attributes=_attributes(
                origin_id=route.origin_id,
                route_id=route.route_id,
                conflict_zone_ids=route.conflict_zone_ids,
                business_stage=business_stage.value,
                vehicle_start_location_id=route.vehicle_start_location_id,
                tow_subphases=tuple(
                    item.as_dict() for item in route.resolved_tow_subphases()
                ),
                route_evidence="prevalidated_p1_catalogue",
            ),
        )

    # ------------------------------------------------------------------
    # P2 physical candidate generation

    @staticmethod
    def _as_physical_pose(pose_xyh: tuple[float, float, float]):
        from .four_stage_physics import PhysicalPose

        return PhysicalPose.from_xyh_deg(pose_xyh)

    def _physical_stationary_occupancies(
        self,
        *,
        exclude_aircraft_id: str | None = None,
        exclude_vehicle_id: str | None = None,
    ) -> tuple[Any, ...]:
        from .four_stage_physics import (
            ProtectionType,
            StationaryOccupancy,
            rear_protection_body,
        )

        model = self.scenario.physical_model
        if model is None:
            return ()
        rows: list[Any] = []
        for aircraft_id, runtime in sorted(self._aircraft.items()):
            if aircraft_id == exclude_aircraft_id or runtime.location_id is None:
                continue
            active_tow = any(
                activity_id in self._physical_result_by_activity
                and self._physical_result_by_activity[activity_id].tow_phases
                for activity_id in runtime.active_activity_ids
            )
            if active_tow:
                # The exact origin-wait/move/destination-wait timeline is
                # represented by bounded DynamicOccupancy objects below.
                continue
            pose_xyh = runtime.pose_xyh or self._site_pose(runtime.location_id)
            if pose_xyh is None:
                continue
            pose = self._as_physical_pose(pose_xyh)
            body = model.aircraft_body(aircraft_id, runtime.wing_state.value)
            rows.append(
                StationaryOccupancy(
                    f"stationary-aircraft:{aircraft_id}", body, pose
                )
            )
            scheduled_shutdown = any(
                self._activities[item].state_change
                is StateChangeType.SHUTDOWN
                for item in runtime.active_activity_ids
            )
            if runtime.engine_state in {
                EngineState.STARTING,
                EngineState.WARMING,
                EngineState.RUNNING,
                EngineState.STOPPING,
            } and not scheduled_shutdown:
                body_definition = model.aircraft_body(aircraft_id)
                rows.append(
                    StationaryOccupancy(
                        f"engine-rear:{aircraft_id}",
                        rear_protection_body(
                            body_definition,
                            model.rear_clearance_m,
                            wing_state=runtime.wing_state.value,
                        ),
                        pose,
                        ProtectionType.ENGINE_REAR_20M,
                    )
                )
        for vehicle_id, runtime in sorted(self._vehicles.items()):
            if (
                vehicle_id == exclude_vehicle_id
                or runtime.pose_xyh is None
                or runtime.occupied_by_activity_id is not None
            ):
                continue
            rows.append(
                StationaryOccupancy(
                    f"stationary-vehicle:{vehicle_id}",
                    model.vehicle_body(vehicle_id),
                    self._as_physical_pose(runtime.pose_xyh),
                )
            )
        return tuple(rows)

    def _physical_dynamic_occupancies(self) -> tuple[Any, ...]:
        from .four_stage_physics import rear_protection_body

        rows = [
            self._active_physical_occupancies[key]
            for key in sorted(self._active_physical_occupancies)
        ]
        for aircraft_id, runtime in sorted(self._aircraft.items()):
            pose_xyh = runtime.pose_xyh or self._site_pose(runtime.location_id)
            if pose_xyh is None:
                continue
            for activity_id in sorted(runtime.active_activity_ids):
                activity = self._activities[activity_id]
                result = self._physical_result_by_activity.get(activity_id)
                if result is not None and result.tow_phases:
                    tow = next(
                        item for item in result.tow_phases if item.phase == "TOW"
                    )
                    body = self.scenario.physical_model.aircraft_body(
                        aircraft_id, runtime.wing_state.value
                    )
                    if self.time_min < tow.start_min - EPS:
                        rows.append(
                            self._bounded_stationary_occupancy(
                                f"tow-origin-wait:{activity_id}",
                                aircraft_id,
                                body,
                                self._as_physical_pose(pose_xyh),
                                self.time_min,
                                tow.start_min,
                            )
                        )
                    if tow.end_min < self.config.max_time_min - EPS:
                        rows.append(
                            self._bounded_stationary_occupancy(
                                f"tow-destination-wait:{activity_id}",
                                aircraft_id,
                                body,
                                tow.destination_pose,
                                tow.end_min,
                                self.config.max_time_min,
                            )
                        )
                    if runtime.engine_state in {
                        EngineState.STARTING,
                        EngineState.WARMING,
                        EngineState.RUNNING,
                        EngineState.STOPPING,
                    }:
                        base_body = self.scenario.physical_model.aircraft_body(
                            aircraft_id
                        )
                        rear_body = rear_protection_body(
                            base_body,
                            self.scenario.physical_model.rear_clearance_m,
                            wing_state=runtime.wing_state.value,
                        )
                        if self.time_min < tow.start_min - EPS:
                            rows.append(
                                self._bounded_stationary_occupancy(
                                    f"tow-origin-rear:{activity_id}",
                                    aircraft_id,
                                    rear_body,
                                    self._as_physical_pose(pose_xyh),
                                    self.time_min,
                                    tow.start_min,
                                    protection_type="ENGINE_REAR_20M",
                                )
                            )
                        if tow.end_min < self.config.max_time_min - EPS:
                            rows.append(
                                self._bounded_stationary_occupancy(
                                    f"tow-destination-rear:{activity_id}",
                                    aircraft_id,
                                    rear_body,
                                    tow.destination_pose,
                                    tow.end_min,
                                    self.config.max_time_min,
                                    protection_type="ENGINE_REAR_20M",
                                )
                            )
                elif activity.state_change is StateChangeType.SHUTDOWN:
                    base_body = self.scenario.physical_model.aircraft_body(
                        aircraft_id
                    )
                    rear_body = rear_protection_body(
                        base_body,
                        self.scenario.physical_model.rear_clearance_m,
                        wing_state=runtime.wing_state.value,
                    )
                    rows.append(
                        self._bounded_stationary_occupancy(
                            f"shutdown-rear:{activity_id}",
                            aircraft_id,
                            rear_body,
                            self._as_physical_pose(pose_xyh),
                            self.time_min,
                            activity.end_min,
                            protection_type="ENGINE_REAR_20M",
                        )
                    )
        return tuple(rows)

    def _bounded_stationary_occupancy(
        self,
        occupancy_id: str,
        entity_id: str,
        body: Any,
        pose: Any,
        start_min: float,
        end_min: float,
        *,
        protection_type: str = "MOTION",
    ) -> Any:
        from .four_stage_physics import (
            CertificationMethod,
            DynamicOccupancy,
            PhysicalTrajectory,
            ProtectionType,
            TimedPose,
        )

        end_min = max(end_min, start_min + 1e-12)
        points = (
            TimedPose(
                start_min,
                pose.x_m,
                pose.y_m,
                pose.heading_rad,
                0.0,
                0,
                0.0,
            ),
            TimedPose(
                end_min,
                pose.x_m,
                pose.y_m,
                pose.heading_rad,
                0.0,
                0,
                0.0,
            ),
        )
        trajectory = PhysicalTrajectory(
            trajectory_id=f"trajectory:{occupancy_id}",
            entity_id=entity_id,
            entity_kind="AIRCRAFT",
            start_min=start_min,
            end_min=end_min,
            motion_mode="STATIONARY_RESERVATION",
            kinematic_profile_id="stationary-reservation",
            wing_state="N/A",
            engine_state="N/A",
            reference_point=body.reference_point,
            segments=(),
            timed_poses=points,
            path_length_m=0.0,
            minimum_clearance_m=0.0,
            certification_method=CertificationMethod.STATIONARY,
            certification_tolerance_m=1e-9,
            sample_period_s=max(1e-9, (end_min - start_min) * 60.0),
            approximation="bounded stationary reservation",
        )
        return DynamicOccupancy(
            occupancy_id,
            body,
            trajectory,
            ProtectionType(protection_type),
        )

    def _current_stationary_engine_reservations(self) -> tuple[Any, ...]:
        """Expose idle engine rear zones with the next known release horizon."""

        model = self.scenario.physical_model
        if model is None:
            return ()
        import math
        from .four_stage_physics import (
            PhysicalReservation,
            ProtectionType,
            body_polygon,
            rear_protection_body,
        )

        rows: list[Any] = []
        for aircraft_id, opened_at in sorted(
            self._engine_protection_open.items()
        ):
            runtime = self._aircraft[aircraft_id]
            if any(
                activity_id in self._physical_result_by_activity
                and self._physical_result_by_activity[activity_id].tow_phases
                for activity_id in runtime.active_activity_ids
            ):
                continue
            if runtime.location_id is None:
                continue
            pose_xyh = runtime.pose_xyh or self._site_pose(runtime.location_id)
            if pose_xyh is None:
                continue
            body_definition = model.aircraft_body(aircraft_id)
            rear = rear_protection_body(
                body_definition,
                model.rear_clearance_m,
                wing_state=runtime.wing_state.value,
            )
            shape = body_polygon(rear, self._as_physical_pose(pose_xyh))
            size = model.conflict_zone_size_m
            min_x, min_y, max_x, max_y = shape.bounds
            zones = tuple(
                f"grid:{ix}:{iy}"
                for ix in range(math.floor(min_x / size), math.floor(max_x / size) + 1)
                for iy in range(math.floor(min_y / size), math.floor(max_y / size) + 1)
            )
            shutdown_ends = [
                self._activities[item].end_min
                for item in runtime.active_activity_ids
                if self._activities[item].state_change
                is StateChangeType.SHUTDOWN
            ]
            release = min(shutdown_ends, default=self.config.max_time_min)
            release = max(release, self.time_min)
            rows.append(
                PhysicalReservation(
                    reservation_id=f"reservation:idle-engine:{aircraft_id}",
                    entity_ids=(aircraft_id,),
                    protection_type=ProtectionType.ENGINE_REAR_20M,
                    start_min=max(opened_at, self.time_min),
                    end_min=release,
                    conflict_zone_ids=zones,
                    trajectory_ids=(),
                    next_release_min=release,
                )
            )
        return tuple(rows)

    def _physical_request_for_route(
        self,
        action_type: ActionType,
        aircraft_id: str,
        route: RouteSpec | None,
        *,
        target_location_id: str,
        target_pose_xyh: tuple[float, float, float],
    ):
        from .four_stage_physics import PhysicalMoveRequest

        model = self.scenario.physical_model
        assert model is not None
        aircraft = self._aircraft[aircraft_id]
        if action_type is ActionType.RECOVER:
            start_pose = model.recovery_entry_pose
            movement_mode = "RECOVER"
        else:
            pose_xyh = aircraft.pose_xyh or self._site_pose(aircraft.location_id)
            if pose_xyh is None:
                raise ValueError(f"{aircraft_id}: no physical start pose")
            start_pose = self._as_physical_pose(pose_xyh)
            movement_mode = (
                "LAUNCH"
                if action_type is ActionType.LAUNCH
                else (
                    route.motion_mode.value
                    if route is not None
                    else MotionMode.TAXI_FORWARD.value
                )
            )
        vehicle_id = route.vehicle_id if route is not None else None
        vehicle_pose = None
        attach_duration = 0.0
        detach_duration = 0.0
        if vehicle_id is not None:
            vehicle_runtime = self._vehicles[vehicle_id]
            if vehicle_runtime.pose_xyh is None:
                raise ValueError(f"{vehicle_id}: no physical vehicle pose")
            vehicle_pose = self._as_physical_pose(vehicle_runtime.pose_xyh)
            phases = route.resolved_tow_subphases()
            attach_duration = phases[1].duration_min
            detach_duration = phases[3].duration_min
        fingerprint = self._physical_state_fingerprint()
        route_id = route.route_id if route is not None else None
        request_id = (
            f"{action_type.value.lower()}:{aircraft_id}:"
            f"{route_id or target_location_id}:r{self._physical_state_revision}"
        )
        return PhysicalMoveRequest(
            request_id=request_id,
            action_type=action_type.value,
            aircraft_id=aircraft_id,
            movement_mode=movement_mode,
            start_pose=start_pose,
            goal_pose=self._as_physical_pose(target_pose_xyh),
            start_time_min=self.time_min,
            wing_state=aircraft.wing_state.value,
            engine_state=aircraft.engine_state.value,
            state_revision=self._physical_state_revision,
            state_fingerprint=fingerprint,
            target_location_id=target_location_id,
            route_id=route_id,
            vehicle_id=vehicle_id,
            vehicle_start_pose=vehicle_pose,
            attach_duration_min=attach_duration,
            detach_duration_min=detach_duration,
            stationary_occupancies=self._physical_stationary_occupancies(
                exclude_aircraft_id=aircraft_id,
                exclude_vehicle_id=vehicle_id,
            ),
            dynamic_occupancies=self._physical_dynamic_occupancies(),
        )

    def _record_physical_planning_result(self, result: Any) -> None:
        def update(stats: dict[str, Any]) -> None:
            stats["planning_result_count"] = int(
                stats.get("planning_result_count", 0)
            ) + 1
            key = f"planning_status_{result.status.value.lower()}"
            stats[key] = int(stats.get(key, 0)) + 1
            stats["planner_wall_clock_s"] = float(
                stats.get("planner_wall_clock_s", 0.0)
            ) + float(result.statistics.wall_clock_s)
            stats["planner_expanded_nodes"] = int(
                stats.get("planner_expanded_nodes", 0)
            ) + int(result.statistics.expanded_nodes)
            stats["planner_cache_hits"] = int(
                stats.get("planner_cache_hits", 0)
            ) + int(result.statistics.cache_hit)
            stats["planner_timeouts"] = int(
                stats.get("planner_timeouts", 0)
            ) + int(result.statistics.timed_out)
            stats["dynamic_rechecks"] = int(
                stats.get("dynamic_rechecks", 0)
            ) + int(result.statistics.dynamic_rechecks)
            stats["static_candidates_considered"] = int(
                stats.get("static_candidates_considered", 0)
            ) + int(result.statistics.static_candidates_considered)
            stats["static_candidates_valid"] = int(
                stats.get("static_candidates_valid", 0)
            ) + int(result.statistics.static_candidates_valid)
            if self.scenario.physical_model is not None:
                stats["per_goal_candidate_limit"] = (
                    self.scenario.physical_model.paths_per_goal
                )
            if result.status.value != "SUCCESS":
                failures = list(stats.get("planning_failures", ()))
                failures.append(
                    (
                        result.request_id,
                        result.status.value,
                        result.reason,
                    )
                )
                stats["planning_failures"] = tuple(failures)

        update(self._candidate_generation_statistics)
        update(self._current_candidate_generation_statistics)

    def _physical_results_for_request(self, request: Any) -> tuple[Any, ...]:
        key = request.fingerprint()
        cached = self._physical_planning_cache.get(key)
        if cached is not None:
            return cached
        assert self._physical_planner is not None
        results = tuple(self._physical_planner.plan_candidates(request))
        self._physical_planning_cache[key] = results
        for result in results:
            self._record_physical_planning_result(result)
        return results

    def _physical_action_from_result(
        self,
        *,
        action_type: ActionType,
        aircraft_id: str,
        route: RouteSpec | None,
        business_stage: Stage,
        target_location_id: str,
        target_pose_xyh: tuple[float, float, float],
        request: Any,
        result: Any,
    ) -> ActionCandidate:
        from .four_stage_physics import PlanningStatus

        if result.status is not PlanningStatus.SUCCESS:
            raise ValueError("only successful physical results become actions")
        aircraft_tracks = [
            item for item in result.trajectories if item.entity_kind == "AIRCRAFT"
        ]
        primary = aircraft_tracks[-1] if aircraft_tracks else result.trajectories[-1]
        conflict_zones = tuple(
            sorted(
                {
                    zone
                    for reservation in result.reservations
                    for zone in reservation.conflict_zone_ids
                }
            )
        )
        candidate_suffix = str(result.candidate_id).split(":")[-1]
        action_id = (
            f"{action_type.value.lower()}:{aircraft_id}:"
            f"{route.route_id if route is not None else target_location_id}:"
            f"{candidate_suffix}"
        )
        action = ActionCandidate(
            action_id=action_id,
            action_type=action_type,
            aircraft_id=aircraft_id,
            target_location_id=target_location_id,
            target_pose_xyh=target_pose_xyh,
            movement_mode=(
                route.motion_mode
                if route is not None
                else MotionMode.TAXI_FORWARD
            ),
            vehicle_id=route.vehicle_id if route is not None else None,
            trajectory_id=primary.trajectory_id,
            estimated_duration_min=float(result.duration_min),
            earliest_start_min=self.time_min,
            physical_candidate_id=result.candidate_id,
            planning_result_status=result.status.value,
            generation_state_fingerprint=result.state_fingerprint,
            execution_validation_id=result.validation_id,
            physical_trajectories=result.trajectories,
            physical_reservations=result.reservations,
            attributes=_attributes(
                origin_id=(
                    route.origin_id
                    if route is not None
                    else self._aircraft[aircraft_id].location_id
                    or RECOVERY_ENTRY
                ),
                route_id=route.route_id if route is not None else None,
                conflict_zone_ids=conflict_zones,
                business_stage=business_stage.value,
                vehicle_start_location_id=(
                    route.vehicle_start_location_id
                    if route is not None
                    else None
                ),
                tow_subphases=tuple(
                    item.as_dict() for item in result.tow_phases
                ),
                trajectory_ids=tuple(
                    item.trajectory_id for item in result.trajectories
                ),
                kinematic_profile_ids=result.kinematic_profile_ids,
                minimum_clearance_m=result.minimum_clearance_m,
                path_length_m=result.path_length_m,
                planning_reason=result.reason,
                planning_statistics=result.statistics.as_dict(),
                route_evidence="p2_current_state_physical_candidate",
            ),
        )
        self._physical_candidate_cache[action_id] = {
            "request": request,
            "result": result,
            "route": route,
            "business_stage": business_stage,
            "target_location_id": target_location_id,
            "target_pose_xyh": target_pose_xyh,
        }
        return action

    def _physical_route_actions(
        self,
        action_type: ActionType,
        aircraft_id: str,
        route: RouteSpec | None,
        *,
        business_stage: Stage,
        target_location_id: str | None = None,
        target_pose_xyh: tuple[float, float, float] | None = None,
    ) -> list[ActionCandidate]:
        model = self.scenario.physical_model
        if model is None:
            return []
        target_id = target_location_id or (route.destination_id if route else None)
        assert target_id is not None
        if target_pose_xyh is None:
            if target_id == LAUNCH_EXIT:
                target_pose_xyh = model.launch_exit_pose.as_xyh_deg()
            else:
                target_pose_xyh = model.location_pose(target_id).as_xyh_deg()
        request = self._physical_request_for_route(
            action_type,
            aircraft_id,
            route,
            target_location_id=target_id,
            target_pose_xyh=target_pose_xyh,
        )
        actions: list[ActionCandidate] = []
        for result in self._physical_results_for_request(request):
            if result.status.value != "SUCCESS":
                continue
            actions.append(
                self._physical_action_from_result(
                    action_type=action_type,
                    aircraft_id=aircraft_id,
                    route=route,
                    business_stage=business_stage,
                    target_location_id=target_id,
                    target_pose_xyh=target_pose_xyh,
                    request=request,
                    result=result,
                )
            )
        return actions

    def _operation_available(
        self,
        operation: _OperationRuntime,
        aircraft: _AircraftRuntime,
    ) -> bool:
        return not self._operation_blockers(operation, aircraft)

    @staticmethod
    def _operation_satisfied(operation: _OperationRuntime) -> bool:
        return operation.state in {ActivityState.COMPLETED, ActivityState.SKIPPED}

    @classmethod
    def _required_operation_satisfied(cls, operation: _OperationRuntime) -> bool:
        return not operation.spec.required or cls._operation_satisfied(operation)

    def _operation_blockers(
        self,
        operation: _OperationRuntime,
        aircraft: _AircraftRuntime,
        *,
        ignore_site: bool = False,
        ignore_resources: bool = False,
    ) -> tuple[tuple[ActionBlockReason, str], ...]:
        spec = operation.spec
        blockers: list[tuple[ActionBlockReason, str]] = []
        if operation.state is not ActivityState.PENDING:
            return ((ActionBlockReason.STATE_CONDITION, f"operation state is {operation.state.value}"),)
        incomplete = [
            item
            for item in spec.predecessor_ids
            if self._operations[item].state is not ActivityState.COMPLETED
        ]
        if incomplete:
            blockers.append(
                (ActionBlockReason.PREDECESSOR, f"unfinished predecessors: {','.join(incomplete)}")
            )
        running = [
            self._activities[item]
            for item in sorted(aircraft.active_activity_ids)
            if self._activities[item].state is ActivityState.RUNNING
        ]
        running_task_ids = {
            item.task_id
            for item in self._activities.values()
            if item.state is ActivityState.RUNNING and item.task_id is not None
        }
        conflicts = sorted(set(spec.mutex_operation_ids) & running_task_ids)
        if conflicts:
            blockers.append(
                (ActionBlockReason.MUTEX, f"running mutex operations: {','.join(conflicts)}")
            )
        if spec.action_type is ActionType.CHANGE_STATE and running:
            blockers.append(
                (ActionBlockReason.MUTEX, "state changes require exclusive aircraft access")
            )
        elif spec.action_type is ActionType.START_TASK and any(
            item.action_type is not ActionType.START_TASK for item in running
        ):
            blockers.append(
                (ActionBlockReason.MUTEX, "aircraft is executing an exclusive activity")
            )
        if not ignore_site:
            site_ok = self._operation_can_run_at(spec, aircraft.location_id)
            continuously_occupying = (
                aircraft.location_id in self._sites
                and self._sites[aircraft.location_id].occupant_aircraft_id
                == aircraft.spec.aircraft_id
            )
            if not site_ok or not continuously_occupying:
                blockers.append(
                    (
                        ActionBlockReason.SITE,
                        f"operation cannot run while continuously parked at {aircraft.location_id!r}",
                    )
                )
        if not self._state_change_ready(spec, aircraft):
            blockers.append(
                (ActionBlockReason.STATE_CONDITION, "aircraft state prerequisites are not satisfied")
            )
        physical_state_issue = self._physical_state_change_issue(spec, aircraft)
        if physical_state_issue is not None:
            blockers.append(
                (ActionBlockReason.STATE_CONDITION, physical_state_issue)
            )
        if not ignore_resources:
            for resource_id in spec.resource_ids:
                resource = self._resource_spec(resource_id)
                if resource.site_ids and aircraft.location_id not in resource.site_ids:
                    blockers.append(
                        (
                            ActionBlockReason.RESOURCE,
                            f"resource {resource_id} does not cover {aircraft.location_id!r}",
                        )
                    )
                elif len(self._resources[resource_id]) >= resource.capacity:
                    blockers.append(
                        (ActionBlockReason.RESOURCE, f"resource {resource_id} is at capacity")
                    )
        return tuple(dict.fromkeys(blockers))

    def _physical_state_change_issue(
        self,
        operation: OperationSpec,
        aircraft: _AircraftRuntime,
    ) -> str | None:
        model = self.scenario.physical_model
        change = operation.state_change
        if model is None or change is None:
            return None
        pose_xyh = aircraft.pose_xyh or self._site_pose(aircraft.location_id)
        if pose_xyh is None:
            return "state change has no authoritative physical pose"
        from shapely.geometry import Polygon
        from .four_stage_physics import (
            body_polygon,
            rear_protection_body,
        )

        pose = self._as_physical_pose(pose_xyh)
        body = model.aircraft_body(
            aircraft.spec.aircraft_id,
            (
                "TRANSITION"
                if change in {StateChangeType.FOLD, StateChangeType.UNFOLD}
                else aircraft.wing_state.value
            ),
        )
        probe_body = body
        shape = body_polygon(body, pose)
        if change in {StateChangeType.START_ENGINE, StateChangeType.WARM_UP}:
            body_definition = model.aircraft_body(aircraft.spec.aircraft_id)
            probe_body = rear_protection_body(
                    body_definition,
                    model.rear_clearance_m,
                    wing_state=aircraft.wing_state.value,
            )
            shape = body_polygon(probe_body, pose)
        deck = Polygon(model.deck_polygon_xy_m)
        if not deck.covers(shape):
            return "state-change envelope or engine rear zone leaves the deck"
        for obstacle in model.static_obstacles:
            if (
                change in {StateChangeType.START_ENGINE, StateChangeType.WARM_UP}
                and not obstacle.check_engine_rear
            ):
                continue
            if Polygon(obstacle.polygon_xy_m).intersects(shape):
                return f"state-change geometry conflicts with {obstacle.obstacle_id}"
        for occupied in self._physical_stationary_occupancies(
            exclude_aircraft_id=aircraft.spec.aircraft_id
        ):
            if body_polygon(occupied.body, occupied.pose).intersects(shape):
                return f"state-change geometry conflicts with {occupied.occupancy_id}"
        from .four_stage_physics import (
            ProtectionType,
            trajectories_conflict,
        )

        transition = self._bounded_stationary_occupancy(
            f"state-change-probe:{operation.operation_id}",
            aircraft.spec.aircraft_id,
            probe_body,
            pose,
            self.time_min,
            self.time_min + operation.duration_min,
        )
        for occupied in self._physical_dynamic_occupancies():
            if occupied.trajectory.entity_id == aircraft.spec.aircraft_id:
                continue
            occupied_body = occupied.body
            if (
                occupied.protection_type
                is ProtectionType.ENGINE_REAR_20M
                and occupied.body.approximation != "TAIL_EDGE_RECTANGLE"
            ):
                occupied_body = rear_protection_body(
                    occupied.body,
                    model.rear_clearance_m,
                    wing_state=occupied.trajectory.wing_state,
                )
            conflict, detail = trajectories_conflict(
                transition.trajectory,
                probe_body,
                occupied.trajectory,
                occupied_body,
                model.clearance_m,
            )
            if conflict:
                return (
                    "state-change geometry conflicts with dynamic occupancy "
                    f"{occupied.occupancy_id}: {detail}"
                )
        return None

    def _operation_ready_except_location(
        self,
        operation: _OperationRuntime,
    ) -> bool:
        aircraft = self._aircraft[operation.spec.aircraft_id]
        return not self._operation_blockers(
            operation,
            aircraft,
            ignore_site=True,
            ignore_resources=True,
        )

    def _visible_operation_state(
        self,
        operation: _OperationRuntime,
    ) -> ActivityState:
        if operation.state is not ActivityState.PENDING:
            return operation.state
        aircraft = self._aircraft[operation.spec.aircraft_id]
        if operation.spec.stage is Stage.RECOVERY:
            gate_open = aircraft.recovery_completed_at_min is not None
        elif operation.spec.stage is Stage.SUPPORT:
            gate_open = self._all_recovered
        else:
            gate_open = self._second_stage_complete
        if gate_open and self._operation_available(operation, aircraft):
            return ActivityState.READY
        return ActivityState.PENDING

    def _operation_can_run_at(
        self,
        operation: OperationSpec,
        location_id: str | None,
    ) -> bool:
        if location_id is None:
            return False
        free_recovery_state_change = (
            location_id in self._physical_free_locations
            and operation.stage is Stage.RECOVERY
            and operation.action_type is ActionType.CHANGE_STATE
        )
        if (
            operation.eligible_site_ids
            and location_id not in operation.eligible_site_ids
            and not free_recovery_state_change
        ):
            return False
        return self._at_stage_site(location_id, operation.stage)

    def _operation_resources_cover_site(
        self,
        operation: OperationSpec,
        location_id: str | None,
    ) -> bool:
        return all(
            not self._resource_spec(resource_id).site_ids
            or location_id in self._resource_spec(resource_id).site_ids
            for resource_id in operation.resource_ids
        )

    @staticmethod
    def _state_change_ready(
        operation: OperationSpec,
        aircraft: _AircraftRuntime,
    ) -> bool:
        if (
            operation.required_wing_states
            and aircraft.wing_state not in operation.required_wing_states
        ):
            return False
        if (
            operation.required_engine_states
            and aircraft.engine_state not in operation.required_engine_states
        ):
            return False
        if (
            operation.required_warm_up_completed is not None
            and aircraft.engine_warmed
            is not operation.required_warm_up_completed
        ):
            return False
        return True

    def _resource_spec(self, resource_id: str):
        return next(
            item for item in self.scenario.resources if item.resource_id == resource_id
        )

    def _route_available(self, route: RouteSpec, aircraft_id: str) -> bool:
        return not self._route_blockers(route, aircraft_id)

    def _route_blockers(
        self,
        route: RouteSpec,
        aircraft_id: str,
    ) -> tuple[tuple[ActionBlockReason, str], ...]:
        blockers: list[tuple[ActionBlockReason, str]] = []
        aircraft = self._aircraft[aircraft_id]
        if aircraft.active_activity_ids:
            blockers.append((ActionBlockReason.MUTEX, "aircraft already has active activities"))
        if route.compatible_aircraft_ids and aircraft_id not in route.compatible_aircraft_ids:
            blockers.append((ActionBlockReason.VEHICLE, "route is incompatible with aircraft"))
        if route.destination_id != LAUNCH_EXIT:
            site_spec = self._site_spec(route.destination_id)
            if site_spec is None:
                blockers.append((ActionBlockReason.SITE, "route destination is not a site"))
            elif (
                site_spec.compatible_aircraft_ids
                and aircraft_id not in site_spec.compatible_aircraft_ids
            ):
                blockers.append((ActionBlockReason.SITE, "destination site is incompatible"))
            if site_spec is not None:
                target = self._sites[route.destination_id]
                if target.occupant_aircraft_id is not None or target.reserved_by_activity_id is not None:
                    blockers.append((ActionBlockReason.SITE, "destination site is occupied or reserved"))
        if (
            self.scenario.physical_model is None
            and any(
                self._conflict_zones[item] is not None
                for item in route.conflict_zone_ids
            )
        ):
            blockers.append((ActionBlockReason.SITE, "route conflict zone is occupied"))
        if route.motion_mode is MotionMode.TAXI_FORWARD:
            if aircraft.engine_state is not EngineState.RUNNING:
                blockers.append((ActionBlockReason.STATE_CONDITION, "forward taxi requires a running engine"))
            return tuple(dict.fromkeys(blockers))
        if route.vehicle_id is None:  # pragma: no cover - contract guard
            blockers.append((ActionBlockReason.VEHICLE, "towing route has no vehicle"))
            return tuple(dict.fromkeys(blockers))
        vehicle = self._vehicles[route.vehicle_id]
        vehicle_spec = next(
            item for item in self.scenario.vehicles if item.vehicle_id == route.vehicle_id
        )
        if vehicle.occupied_by_activity_id is not None:
            blockers.append((ActionBlockReason.VEHICLE, "vehicle is occupied"))
        if vehicle_spec.motion_mode is not route.motion_mode:
            blockers.append((ActionBlockReason.VEHICLE, "vehicle type is incompatible"))
        if vehicle.location_id != route.vehicle_start_location_id:
            blockers.append((ActionBlockReason.VEHICLE, "vehicle is not at the route start location"))
        if (
            vehicle_spec.compatible_aircraft_ids
            and aircraft_id not in vehicle_spec.compatible_aircraft_ids
        ):
            blockers.append((ActionBlockReason.VEHICLE, "vehicle is incompatible with aircraft"))
        return tuple(dict.fromkeys(blockers))

    @staticmethod
    def _action_sort_key(action: ActionCandidate) -> tuple[int, str]:
        priority = {
            ActionType.RECOVER: 0,
            ActionType.LAUNCH: 1,
            ActionType.CHANGE_STATE: 2,
            ActionType.START_TASK: 3,
            ActionType.MOVE: 4,
            ActionType.ADVANCE: 5,
        }
        return priority[action.action_type], action.action_id

    # ------------------------------------------------------------------
    # Transitions and atomic event processing

    def step(self, action: ActionCandidate | str) -> FourStageStepResult:
        if self.done:
            raise RuntimeError("episode is already complete")
        actions = {item.action_id: item for item in self._build_actions()}
        action_id = action if isinstance(action, str) else action.action_id
        if action_id not in actions:
            raise ValueError(f"invalid or stale four-stage action: {action_id}")
        selected = actions[action_id]
        start_time = self.time_min
        was_active = not self.done
        self.decision_count += 1
        self._decisions.append(selected)

        if selected.action_type is ActionType.ADVANCE:
            self._advance()
        elif selected.action_type in {
            ActionType.RECOVER,
            ActionType.MOVE,
            ActionType.LAUNCH,
        }:
            self._start_route(selected)
        elif selected.action_type in {ActionType.START_TASK, ActionType.CHANGE_STATE}:
            self._start_operation(selected)
        else:  # pragma: no cover - enum exhaustiveness guard
            raise ValueError(f"unsupported action type {selected.action_type.value}")

        # A zero minimum recovery interval can schedule the next eligibility at
        # the current timestamp. Process all such events atomically instead of
        # exposing an active frame with neither a start action nor ADVANCE.
        if self._queue and self._queue[0][0] <= self.time_min + EPS:
            self._process_events_at_current_time()

        self._refresh_gates()
        self._settle_terminal(initial=False)
        self._bump_physical_revision()
        elapsed = self.time_min - start_time
        reward = -elapsed
        if was_active and self._end.terminated and self._end.terminal_reason in {
            TerminalReason.DEADLOCK,
            TerminalReason.TASK_FAILURE,
        }:
            reward -= self.config.failure_penalty
        self.cumulative_reward += reward
        return FourStageStepResult(
            frame=self.frame(),
            reward=reward,
            elapsed_min=elapsed,
            end=self._end,
            attributes=_attributes(
                action_id=selected.action_id,
                bootstrap_mask=0 if self._end.terminated else 1,
                terminal_detail=self._terminal_detail,
            ),
        )

    def _bump_physical_revision(self) -> None:
        self._physical_state_revision += 1
        self._physical_candidate_cache.clear()
        self._physical_planning_cache.clear()
        self._current_candidate_generation_statistics = {}
        self._current_known_legal_not_submitted = 0

    def truncate(
        self,
        reason: TruncationReason = TruncationReason.EXTERNAL_STEP_LIMIT,
        *,
        detail: str = "external episode limit reached",
    ) -> FourStageStepResult:
        """End collection externally while preserving value bootstrap semantics."""

        if self.done:
            raise RuntimeError("episode is already complete")
        self._final_candidates = self._build_actions()
        self._terminal_detail = detail
        self._end = EpisodeEnd(
            terminated=False,
            truncated=True,
            terminal_reason=TerminalReason.EXTERNAL_TRUNCATION,
            truncation_reason=reason,
            detail=detail,
        )
        self._emit(
            EventType.EPISODE_TRUNCATED,
            attributes=_attributes(reason=reason.value, detail=detail),
        )
        return FourStageStepResult(
            frame=self.frame(),
            reward=0.0,
            elapsed_min=0.0,
            end=self._end,
            attributes=_attributes(
                bootstrap_mask=1,
                terminal_detail=detail,
            ),
        )

    def fail_task(self, detail: str) -> FourStageStepResult:
        """Record a true execution failure distinct from deadlock and truncation."""

        if self.done:
            raise RuntimeError("episode is already complete")
        self._terminate(TerminalReason.TASK_FAILURE, detail)
        reward = -self.config.failure_penalty
        self.cumulative_reward += reward
        return FourStageStepResult(
            frame=self.frame(),
            reward=reward,
            elapsed_min=0.0,
            end=self._end,
            attributes=_attributes(bootstrap_mask=0, terminal_detail=detail),
        )

    def _start_route(self, action: ActionCandidate) -> None:
        attributes = _attribute_map(action.attributes)
        aircraft = self._aircraft[action.aircraft_id or ""]
        physical_entry = self._physical_candidate_cache.get(action.action_id)
        physical_result = None
        route: RouteSpec | None
        if self.scenario.physical_model is not None:
            from .four_stage_physics import PlanningStatus

            if physical_entry is None:
                raise ValueError("physical candidate is missing from the current catalogue")
            route = physical_entry["route"]
            if route is not None and not self._route_available(
                route, aircraft.spec.aircraft_id
            ):
                raise ValueError(f"route became unavailable: {route.route_id}")
            assert self._physical_planner is not None
            physical_result = self._physical_planner.revalidate(
                physical_entry["result"],
                physical_entry["request"],
                self._physical_state_revision,
                self._physical_state_fingerprint(),
                self._physical_dynamic_occupancies(),
            )
            self._record_physical_planning_result(physical_result)
            if physical_result.status is not PlanningStatus.SUCCESS:
                raise ValueError(
                    "physical candidate failed execution revalidation: "
                    f"{physical_result.status.value}: {physical_result.reason}"
                )
            original_result = physical_entry["result"]
            if (
                physical_result.candidate_id
                != original_result.candidate_id
                or tuple(
                    item.fingerprint()
                    for item in physical_result.trajectories
                )
                != tuple(
                    item.fingerprint()
                    for item in original_result.trajectories
                )
                or physical_result.kinematic_profile_ids
                != original_result.kinematic_profile_ids
            ):
                raise ValueError(
                    "physical execution revalidation changed the selected candidate"
                )
            if abs(
                float(physical_result.duration_min)
                - action.estimated_duration_min
            ) > EPS:
                raise ValueError("physical candidate duration changed before execution")
            origin_id = str(attributes.get("origin_id") or RECOVERY_ENTRY)
            destination_id = action.target_location_id
            movement_mode = action.movement_mode
            vehicle_id = action.vehicle_id
            conflict_zone_ids = tuple(
                str(item) for item in attributes.get("conflict_zone_ids", ())
            )
            if attributes.get("free_recovery"):
                assert destination_id is not None and action.target_pose_xyh is not None
                self._physical_free_locations[destination_id] = action.target_pose_xyh
                self._physical_free_metadata[destination_id] = {
                    "exit_reachability": attributes.get(
                        "exit_reachability", "UNKNOWN"
                    ),
                    "exit_reason": attributes.get("exit_reason"),
                    "nearest_support_location_id": attributes.get(
                        "nearest_support_location_id"
                    ),
                }
                self._sites.setdefault(destination_id, _SiteRuntime())
        else:
            route_id = str(attributes["route_id"])
            route = next(
                item for item in self.scenario.routes if item.route_id == route_id
            )
            if not self._route_available(route, aircraft.spec.aircraft_id):
                raise ValueError(f"route became unavailable: {route.route_id}")
            origin_id = route.origin_id
            destination_id = route.destination_id
            movement_mode = route.motion_mode
            vehicle_id = route.vehicle_id
            conflict_zone_ids = route.conflict_zone_ids
        activity = self._new_activity(
            action,
            origin_id=origin_id,
            destination_id=destination_id,
            route_id=route.route_id if route is not None else None,
            movement_mode=movement_mode,
            vehicle_id=vehicle_id,
            conflict_zone_ids=conflict_zone_ids,
            trajectory_ids=(
                tuple(
                    item.trajectory_id
                    for item in physical_result.trajectories
                )
                if physical_result is not None
                else ()
            ),
            business_stage=Stage(str(attributes["business_stage"])),
            physical_candidate_id=(
                physical_result.candidate_id
                if physical_result is not None
                else None
            ),
            planning_result_status=(
                physical_result.status.value
                if physical_result is not None
                else None
            ),
            generation_state_fingerprint=(
                physical_result.state_fingerprint
                if physical_result is not None
                else None
            ),
            execution_validation_id=(
                physical_result.validation_id
                if physical_result is not None
                else None
            ),
            free_recovery=bool(attributes.get("free_recovery", False)),
            free_exit_reachability=attributes.get("exit_reachability"),
            free_exit_reason=attributes.get("exit_reason"),
            free_nearest_support_location_id=attributes.get(
                "nearest_support_location_id"
            ),
        )
        aircraft.active_activity_ids.add(activity.activity_id)
        if aircraft.engine_state in {
            EngineState.STARTING,
            EngineState.WARMING,
            EngineState.RUNNING,
            EngineState.STOPPING,
        }:
            self._open_engine_protection(aircraft.spec.aircraft_id)

        if movement_mode is MotionMode.TAXI_FORWARD and origin_id in self._sites:
            self._vacate_site(origin_id, aircraft.spec.aircraft_id)
        if destination_id in self._sites:
            target = self._sites[destination_id]
            target.reserved_by_activity_id = activity.activity_id
            target.reserved_until_min = activity.end_min
        if self.scenario.physical_model is None:
            for zone_id in conflict_zone_ids:
                self._conflict_zones[zone_id] = activity.activity_id
        if vehicle_id is not None:
            vehicle = self._vehicles[vehicle_id]
            vehicle.occupied_by_activity_id = activity.activity_id
            vehicle.assigned_aircraft_id = aircraft.spec.aircraft_id
            vehicle.available_at_min = activity.end_min
            self._vehicle_intervals.append(
                {
                    "vehicle_id": vehicle_id,
                    "aircraft_id": aircraft.spec.aircraft_id,
                    "activity_id": activity.activity_id,
                    "motion_mode": movement_mode.value,
                    "origin_id": vehicle.location_id,
                    "destination_id": destination_id,
                    "physical_candidate_id": activity.physical_candidate_id,
                    "start_min": self.time_min,
                    "end_min": activity.end_min,
                }
            )

        if action.action_type is ActionType.RECOVER:
            aircraft.stage = AircraftStage.RECOVERING
            aircraft.available = False
            aircraft.recovery_eligible = False
            if self.first_recovery_start_min is None:
                self.first_recovery_start_min = self.time_min
            self.recovery_index += 1
            if (
                self.config.arrival.mode is ArrivalMode.MIN_INTERVAL
                and self.recovery_index < len(self.config.recovery_order)
            ):
                gap = self.config.arrival.minimum_intervals_min[
                    self.recovery_index - 1
                ]
                next_aircraft = self.config.recovery_order[self.recovery_index]
                self._schedule(
                    self.time_min + gap,
                    "eligible",
                    aircraft_id=next_aircraft,
                )
        elif action.action_type is ActionType.MOVE:
            aircraft.stage = (
                AircraftStage.PRELAUNCH
                if self._second_stage_complete
                else AircraftStage.SUPPORT
            )
        elif action.action_type is ActionType.LAUNCH:
            aircraft.stage = AircraftStage.LAUNCHING
        if movement_mode is MotionMode.TAXI_FORWARD:
            aircraft.location_id = None
            aircraft.pose_xyh = None
        if physical_result is not None:
            self._register_physical_activity_evidence(activity, physical_result)
        self._register_activity(activity)

    def _register_physical_activity_evidence(
        self, activity: _ActivityRuntime, result: Any
    ) -> None:
        from .four_stage_physics import (
            DynamicOccupancy,
            ProtectionType,
        )

        model = self.scenario.physical_model
        assert model is not None
        self._physical_result_by_activity[activity.activity_id] = result
        occupancy_ids: set[str] = set()
        for trajectory in result.trajectories:
            self._physical_trajectory_history.append(trajectory)
            self._physical_trajectory_activity[
                trajectory.trajectory_id
            ] = activity.activity_id
            if trajectory.entity_kind == "VEHICLE":
                body = model.vehicle_body(trajectory.entity_id)
            else:
                body = model.aircraft_body(
                    trajectory.entity_id, trajectory.wing_state
                )
            occupancy_id = (
                f"occupancy:{activity.activity_id}:{trajectory.trajectory_id}"
            )
            self._active_physical_occupancies[occupancy_id] = DynamicOccupancy(
                occupancy_id, body, trajectory
            )
            occupancy_ids.add(occupancy_id)
            if (
                trajectory.entity_kind == "AIRCRAFT"
                and trajectory.engine_state
                in {"STARTING", "WARMING", "RUNNING", "STOPPING"}
            ):
                rear_id = f"rear:{occupancy_id}"
                self._active_physical_occupancies[rear_id] = DynamicOccupancy(
                    rear_id,
                    model.aircraft_body(trajectory.entity_id),
                    trajectory,
                    ProtectionType.ENGINE_REAR_20M,
                )
                occupancy_ids.add(rear_id)
        self._physical_occupancy_ids_by_activity[activity.activity_id] = occupancy_ids
        for reservation in result.reservations:
            self._physical_reservation_history.append(reservation)
            self._physical_reservation_activity[
                reservation.reservation_id
            ] = activity.activity_id
            self._active_physical_reservations[
                reservation.reservation_id
            ] = reservation
        self._physical_execution_validations.append(
            {
                "activity_id": activity.activity_id,
                "candidate_id": result.candidate_id,
                "validation_id": result.validation_id,
                "state_revision": result.state_revision,
                "state_fingerprint": result.state_fingerprint,
                "status": result.status.value,
                "time_min": self.time_min,
                "reason": result.reason,
            }
        )

    def _start_operation(self, action: ActionCandidate) -> None:
        operation = self._operations[action.task_id or ""]
        aircraft = self._aircraft[action.aircraft_id or ""]
        if not self._operation_available(operation, aircraft):
            raise ValueError(f"operation became unavailable: {operation.spec.operation_id}")
        activity = self._new_activity(
            action,
            task_id=operation.spec.operation_id,
            origin_id=aircraft.location_id,
            destination_id=aircraft.location_id,
            resource_ids=operation.spec.resource_ids,
            state_change=operation.spec.state_change,
            state_before=self._aircraft_state_payload(aircraft),
        )
        aircraft.active_activity_ids.add(activity.activity_id)
        aircraft.stage = (
            AircraftStage.SUPPORT
            if operation.spec.stage is Stage.SUPPORT
            else AircraftStage.PRELAUNCH
        )
        operation.state = ActivityState.RUNNING
        operation.started_at_min = self.time_min
        operation.site_id = aircraft.location_id
        if operation.spec.state_change in {
            StateChangeType.START_ENGINE,
            StateChangeType.WARM_UP,
        }:
            self._open_engine_protection(aircraft.spec.aircraft_id)
        self._apply_state_change_start(aircraft, operation.spec.state_change)
        activity.state_after = self._expected_state_after(
            aircraft,
            operation.spec.state_change,
        )
        for resource_id in operation.spec.resource_ids:
            resource = self._resource_spec(resource_id)
            if len(self._resources[resource_id]) >= resource.capacity:
                raise ValueError(f"resource became unavailable: {resource_id}")
            self._resources[resource_id].add(activity.activity_id)
            self._resource_intervals.append(
                {
                    "resource_id": resource_id,
                    "aircraft_id": aircraft.spec.aircraft_id,
                    "task_id": operation.spec.operation_id,
                    "activity_id": activity.activity_id,
                    "start_min": self.time_min,
                    "end_min": activity.end_min,
                }
            )
        if operation.spec.state_change is not None:
            self._state_transition_intervals.append(
                {
                    "aircraft_id": aircraft.spec.aircraft_id,
                    "task_id": operation.spec.operation_id,
                    "activity_id": activity.activity_id,
                    "state_change": operation.spec.state_change.value,
                    "site_id": aircraft.location_id,
                    "resource_ids": list(operation.spec.resource_ids),
                    "start_min": self.time_min,
                    "end_min": activity.end_min,
                    "state_before": copy.deepcopy(activity.state_before),
                    "state_after": copy.deepcopy(activity.state_after),
                }
            )
        if self.scenario.physical_model is not None:
            self._register_physical_state_reservations(activity, aircraft)
        self._register_activity(activity)

    def _register_physical_state_reservations(
        self,
        activity: _ActivityRuntime,
        aircraft: _AircraftRuntime,
    ) -> None:
        from .four_stage_physics import (
            PhysicalReservation,
            ProtectionType,
            body_polygon,
            rear_protection_body,
        )

        model = self.scenario.physical_model
        assert model is not None
        pose_xyh = aircraft.pose_xyh or self._site_pose(aircraft.location_id)
        if pose_xyh is None:
            return
        pose = self._as_physical_pose(pose_xyh)

        def zones_for(shape) -> tuple[str, ...]:
            size = model.conflict_zone_size_m
            min_x, min_y, max_x, max_y = shape.bounds
            import math

            return tuple(
                f"grid:{ix}:{iy}"
                for ix in range(math.floor(min_x / size), math.floor(max_x / size) + 1)
                for iy in range(math.floor(min_y / size), math.floor(max_y / size) + 1)
            )

        rows: list[tuple[ProtectionType, tuple[str, ...]]] = []
        if activity.state_change in {
            StateChangeType.FOLD,
            StateChangeType.UNFOLD,
        }:
            transition = model.aircraft_body(
                aircraft.spec.aircraft_id, "TRANSITION"
            )
            rows.append(
                (
                    ProtectionType.WING_TRANSITION_ENVELOPE,
                    zones_for(body_polygon(transition, pose)),
                )
            )
        if aircraft.engine_state in {
            EngineState.STARTING,
            EngineState.WARMING,
            EngineState.RUNNING,
            EngineState.STOPPING,
        }:
            body_definition = model.aircraft_body(aircraft.spec.aircraft_id)
            rear = rear_protection_body(
                body_definition,
                model.rear_clearance_m,
                wing_state=aircraft.wing_state.value,
            )
            rows.append(
                (
                    ProtectionType.ENGINE_REAR_20M,
                    zones_for(body_polygon(rear, pose)),
                )
            )
        for index, (protection_type, zone_ids) in enumerate(rows):
            reservation = PhysicalReservation(
                reservation_id=(
                    f"reservation:state:{activity.activity_id}:{index}"
                ),
                entity_ids=(aircraft.spec.aircraft_id,),
                protection_type=protection_type,
                start_min=activity.start_min,
                end_min=activity.end_min,
                conflict_zone_ids=zone_ids,
                trajectory_ids=(),
                next_release_min=activity.end_min,
            )
            self._physical_reservation_history.append(reservation)
            self._physical_reservation_activity[
                reservation.reservation_id
            ] = activity.activity_id
            self._active_physical_reservations[
                reservation.reservation_id
            ] = reservation

    def _new_activity(
        self,
        action: ActionCandidate,
        **values: Any,
    ) -> _ActivityRuntime:
        self._activity_sequence += 1
        return _ActivityRuntime(
            activity_id=f"activity:{self._activity_sequence:06d}",
            action_id=action.action_id,
            action_type=action.action_type,
            aircraft_id=action.aircraft_id or "",
            start_min=self.time_min,
            end_min=self.time_min + action.estimated_duration_min,
            **values,
        )

    def _register_activity(self, activity: _ActivityRuntime) -> None:
        self._activities[activity.activity_id] = activity
        self._activity_intervals.append(self._activity_row(activity))
        self._emit(
            EventType.ACTIVITY_STARTED,
            aircraft_id=activity.aircraft_id,
            activity_id=activity.activity_id,
            action_id=activity.action_id,
            attributes=_attributes(
                action_type=activity.action_type.value,
                end_min=activity.end_min,
                origin_id=activity.origin_id,
                destination_id=activity.destination_id,
                task_id=activity.task_id,
                route_id=activity.route_id,
                movement_mode=(
                    activity.movement_mode.value
                    if activity.movement_mode is not None
                    else None
                ),
                vehicle_id=activity.vehicle_id,
                resource_ids=activity.resource_ids,
                conflict_zone_ids=activity.conflict_zone_ids,
                business_stage=(
                    activity.business_stage.value
                    if activity.business_stage is not None
                    else None
                ),
                state_change=(
                    activity.state_change.value
                    if activity.state_change is not None
                    else None
                ),
                state_before=activity.state_before,
                state_after=activity.state_after,
                physical_candidate_id=activity.physical_candidate_id,
                planning_result_status=activity.planning_result_status,
                generation_state_fingerprint=activity.generation_state_fingerprint,
                execution_validation_id=activity.execution_validation_id,
            ),
        )
        if (
            activity.movement_mode is not None
            and activity.movement_mode is not MotionMode.TAXI_FORWARD
        ):
            self._register_tow_subphases(activity)
        self._schedule(
            activity.end_min,
            "complete",
            activity_id=activity.activity_id,
        )

    def _register_tow_subphases(self, activity: _ActivityRuntime) -> None:
        route = next(
            item for item in self.scenario.routes if item.route_id == activity.route_id
        )
        assert activity.vehicle_id is not None
        physical_result = self._physical_result_by_activity.get(activity.activity_id)
        if physical_result is not None and physical_result.tow_phases:
            locations = {
                TowSubphase.EMPTY_APPROACH: (
                    self._vehicles[activity.vehicle_id].location_id,
                    activity.origin_id,
                ),
                TowSubphase.ATTACH: (activity.origin_id, activity.origin_id),
                TowSubphase.TOW: (activity.origin_id, activity.destination_id),
                TowSubphase.DETACH: (
                    activity.destination_id,
                    activity.destination_id,
                ),
            }
            phases = tuple(
                (
                    TowSubphase(item.phase),
                    float(item.start_min),
                    float(item.end_min),
                    locations[TowSubphase(item.phase)][0],
                    locations[TowSubphase(item.phase)][1],
                    tuple(item.trajectory_ids),
                )
                for item in physical_result.tow_phases
            )
        else:
            cursor = activity.start_min
            rebuilt = []
            for phase in route.resolved_tow_subphases():
                rebuilt.append(
                    (
                        phase.subphase,
                        cursor,
                        cursor + phase.duration_min,
                        phase.origin_id,
                        phase.destination_id,
                        (),
                    )
                )
                cursor += phase.duration_min
            phases = tuple(rebuilt)
        for subphase, start_min, end_min, origin_id, destination_id, trajectory_ids in phases:
            runtime = _TowSubphaseRuntime(
                activity_id=activity.activity_id,
                vehicle_id=activity.vehicle_id,
                aircraft_id=activity.aircraft_id,
                subphase=subphase,
                origin_id=str(origin_id),
                destination_id=str(destination_id),
                start_min=start_min,
                end_min=end_min,
            )
            self._tow_subphases[(activity.activity_id, subphase)] = runtime
            row = {
                "activity_id": activity.activity_id,
                "route_id": activity.route_id,
                "vehicle_id": activity.vehicle_id,
                "aircraft_id": activity.aircraft_id,
                "movement_mode": activity.movement_mode.value,
                "subphase": subphase.value,
                "origin_id": origin_id,
                "destination_id": destination_id,
                "start_min": runtime.start_min,
                "end_min": runtime.end_min,
                "trajectory_ids": list(trajectory_ids),
                "physical_candidate_id": activity.physical_candidate_id,
            }
            self._tow_subphase_intervals.append(row)
            self._schedule(
                runtime.start_min,
                "tow_subphase_start",
                activity_id=activity.activity_id,
                subphase=subphase.value,
            )
            self._schedule(
                runtime.end_min,
                "tow_subphase_complete",
                activity_id=activity.activity_id,
                subphase=subphase.value,
            )
        if phases:
            if physical_result is None and abs(phases[-1][2] - activity.end_min) > EPS:
                raise RuntimeError("tow subphases do not cover their parent activity")
            if physical_result is not None and phases[-1][2] > activity.end_min + EPS:
                raise RuntimeError("tow subphases exceed their parent activity")

    def _advance(self) -> None:
        if not self._queue:
            self._terminate(TerminalReason.DEADLOCK, "no future event")
            return
        if self._fixed_recovery_due_now():
            self._terminate(
                TerminalReason.TASK_FAILURE,
                "fixed recovery time passed without starting the required recovery",
            )
            return
        next_time = self._queue[0][0]
        if next_time <= self.time_min + EPS:
            raise RuntimeError("ADVANCE target must be strictly in the future")
        if next_time > self.config.max_time_min + EPS:
            self.time_min = self.config.max_time_min
            self._terminate(
                TerminalReason.TASK_FAILURE,
                "maximum simulation time exceeded",
            )
            return
        self.time_min = next_time
        self._process_events_at_current_time()

    def _process_events_at_current_time(self) -> None:
        due: list[tuple[float, int, str, dict[str, Any]]] = []
        while self._queue and self._queue[0][0] <= self.time_min + EPS:
            due.append(heapq.heappop(self._queue))
        for _time, _sequence, kind, payload in due:
            if kind == "arrival":
                self._make_recovery_available(payload["aircraft_id"], fixed=True)
            elif kind == "eligible":
                self._make_recovery_available(payload["aircraft_id"], fixed=False)
            elif kind == "complete":
                self._complete_activity(payload["activity_id"])
            elif kind == "tow_subphase_start":
                self._start_tow_subphase(
                    payload["activity_id"], TowSubphase(payload["subphase"])
                )
            elif kind == "tow_subphase_complete":
                self._complete_tow_subphase(
                    payload["activity_id"], TowSubphase(payload["subphase"])
                )
            else:  # pragma: no cover - private event exhaustiveness guard
                raise RuntimeError(f"unknown queued event {kind!r}")
            if (
                self._end.terminated
                and self._end.terminal_reason is TerminalReason.TASK_FAILURE
            ):
                break
        self._refresh_gates()

    def _start_tow_subphase(
        self,
        activity_id: str,
        subphase: TowSubphase,
    ) -> None:
        phase = self._tow_subphases[(activity_id, subphase)]
        vehicle = self._vehicles[phase.vehicle_id]
        if vehicle.location_id != phase.origin_id:
            self._terminate(
                TerminalReason.TASK_FAILURE,
                f"vehicle {phase.vehicle_id} location discontinuity before {subphase.value}",
            )
            return
        aircraft = self._aircraft[phase.aircraft_id]
        if subphase is TowSubphase.TOW:
            if aircraft.location_id != phase.origin_id:
                self._terminate(
                    TerminalReason.TASK_FAILURE,
                    f"aircraft {phase.aircraft_id} is not at towing origin",
                )
                return
            self._vacate_site(phase.origin_id, phase.aircraft_id)
            aircraft.location_id = None
        vehicle.current_subphase = subphase
        vehicle.subphase_started_at_min = phase.start_min
        vehicle.subphase_ends_at_min = phase.end_min
        self._emit(
            EventType.TOW_SUBPHASE_STARTED,
            aircraft_id=phase.aircraft_id,
            activity_id=activity_id,
            attributes=_attributes(
                vehicle_id=phase.vehicle_id,
                subphase=subphase.value,
                origin_id=phase.origin_id,
                destination_id=phase.destination_id,
                end_min=phase.end_min,
            ),
        )

    def _complete_tow_subphase(
        self,
        activity_id: str,
        subphase: TowSubphase,
    ) -> None:
        phase = self._tow_subphases[(activity_id, subphase)]
        vehicle = self._vehicles[phase.vehicle_id]
        aircraft = self._aircraft[phase.aircraft_id]
        vehicle.location_id = phase.destination_id
        physical_result = self._physical_result_by_activity.get(activity_id)
        if physical_result is not None:
            evidence = next(
                (
                    item
                    for item in physical_result.tow_phases
                    if item.phase == subphase.value
                ),
                None,
            )
            if evidence is not None:
                if subphase is TowSubphase.TOW:
                    aircraft.pose_xyh = evidence.destination_pose.as_xyh_deg()
                    matching_vehicle = [
                        item
                        for item in physical_result.trajectories
                        if item.entity_kind == "VEHICLE"
                        and abs(item.end_min - evidence.end_min) <= EPS
                    ]
                    if matching_vehicle:
                        vehicle.pose_xyh = matching_vehicle[-1].end_pose.as_xyh_deg()
                else:
                    vehicle.pose_xyh = evidence.destination_pose.as_xyh_deg()
        if subphase is TowSubphase.TOW:
            self._occupy_site(phase.destination_id, phase.aircraft_id)
            aircraft.location_id = phase.destination_id
        vehicle.current_subphase = None
        vehicle.subphase_started_at_min = None
        vehicle.subphase_ends_at_min = None
        self._emit(
            EventType.TOW_SUBPHASE_COMPLETED,
            aircraft_id=phase.aircraft_id,
            activity_id=activity_id,
            attributes=_attributes(
                vehicle_id=phase.vehicle_id,
                subphase=subphase.value,
                origin_id=phase.origin_id,
                destination_id=phase.destination_id,
            ),
        )

    def _make_recovery_available(self, aircraft_id: str, *, fixed: bool) -> None:
        aircraft = self._aircraft[aircraft_id]
        aircraft.available = True
        aircraft.recovery_eligible = True
        self._emit(
            EventType.AIRCRAFT_AVAILABLE,
            aircraft_id=aircraft_id,
            attributes=_attributes(arrival_mode=self.config.arrival.mode.value),
        )
        self._emit(
            EventType.RECOVERY_ELIGIBLE,
            aircraft_id=aircraft_id,
            attributes=_attributes(fixed=fixed),
        )

    def _complete_activity(self, activity_id: str) -> None:
        activity = self._activities[activity_id]
        if activity.state is not ActivityState.RUNNING:
            raise RuntimeError(f"activity is not running: {activity_id}")
        activity.state = ActivityState.COMPLETED
        aircraft = self._aircraft[activity.aircraft_id]
        aircraft.active_activity_ids.discard(activity.activity_id)
        physical_result = self._physical_result_by_activity.get(activity.activity_id)
        for occupancy_id in self._physical_occupancy_ids_by_activity.pop(
            activity.activity_id, set()
        ):
            self._active_physical_occupancies.pop(occupancy_id, None)
        for reservation_id, owner in tuple(
            self._physical_reservation_activity.items()
        ):
            if owner == activity.activity_id:
                self._active_physical_reservations.pop(reservation_id, None)
        for resource_id in activity.resource_ids:
            self._resources[resource_id].discard(activity.activity_id)
            self._emit(
                EventType.RESOURCE_RELEASED,
                aircraft_id=activity.aircraft_id,
                activity_id=activity_id,
                attributes=_attributes(resource_id=resource_id),
            )
        for zone_id in activity.conflict_zone_ids:
            self._conflict_zones[zone_id] = None
        if activity.vehicle_id is not None:
            vehicle = self._vehicles[activity.vehicle_id]
            vehicle.occupied_by_activity_id = None
            vehicle.assigned_aircraft_id = None
            vehicle.available_at_min = self.time_min
            vehicle.current_subphase = None
            vehicle.subphase_started_at_min = None
            vehicle.subphase_ends_at_min = None

        if activity.action_type is ActionType.RECOVER or (
            activity.action_type is ActionType.MOVE
            and activity.movement_mode is MotionMode.TAXI_FORWARD
        ):
            assert activity.destination_id in self._sites
            self._occupy_site(activity.destination_id, activity.aircraft_id)
            aircraft.location_id = activity.destination_id
            if physical_result is not None:
                tracks = [
                    item
                    for item in physical_result.trajectories
                    if item.entity_kind == "AIRCRAFT"
                ]
                if tracks:
                    aircraft.pose_xyh = tracks[-1].end_pose.as_xyh_deg()
        if activity.action_type is ActionType.RECOVER:
            aircraft.stage = AircraftStage.RECOVERED
            aircraft.recovery_completed_at_min = self.time_min
            specific_event = EventType.RECOVERY_COMPLETED
        elif activity.action_type is ActionType.MOVE:
            aircraft.stage = (
                AircraftStage.PRELAUNCH
                if self._second_stage_complete
                else AircraftStage.SUPPORT
            )
            specific_event = EventType.MOVEMENT_COMPLETED
        elif activity.action_type in {ActionType.START_TASK, ActionType.CHANGE_STATE}:
            operation = self._operations[activity.task_id or ""]
            operation.state = ActivityState.COMPLETED
            operation.finished_at_min = self.time_min
            operation.completion_count += 1
            self._apply_state_change_complete(aircraft, operation.spec.state_change)
            if operation.spec.state_change is StateChangeType.SHUTDOWN:
                self._close_engine_protection(aircraft.spec.aircraft_id)
            activity.state_after = self._aircraft_state_payload(aircraft)
            for row in self._state_transition_intervals:
                if row["activity_id"] == activity.activity_id:
                    row["state_after"] = copy.deepcopy(activity.state_after)
            aircraft.stage = (
                AircraftStage.SUPPORT
                if operation.spec.stage is Stage.SUPPORT
                else AircraftStage.PRELAUNCH
            )
            specific_event = EventType.OPERATION_COMPLETED
        elif activity.action_type is ActionType.LAUNCH:
            expected = self.config.launch_order[self.launch_index]
            if expected != activity.aircraft_id:
                self._terminate(
                    TerminalReason.TASK_FAILURE,
                    f"launch completion order mismatch: expected {expected}",
                )
                return
            aircraft.stage = AircraftStage.LAUNCHED
            aircraft.location_id = None
            aircraft.pose_xyh = None
            aircraft.launch_completed_at_min = self.time_min
            self._close_engine_protection(aircraft.spec.aircraft_id)
            self.last_launch_completion_min = self.time_min
            self.launch_index += 1
            specific_event = EventType.LAUNCH_COMPLETED
            self._emit(
                EventType.AIRCRAFT_LAUNCHED,
                aircraft_id=activity.aircraft_id,
                activity_id=activity_id,
            )
        else:  # pragma: no cover
            raise RuntimeError(f"unknown completed action {activity.action_type.value}")

        if (
            physical_result is not None
            and activity.action_type is not ActionType.LAUNCH
        ):
            aircraft_tracks = [
                item
                for item in physical_result.trajectories
                if item.entity_kind == "AIRCRAFT"
            ]
            if aircraft_tracks:
                aircraft.pose_xyh = aircraft_tracks[-1].end_pose.as_xyh_deg()
        if activity.vehicle_id is not None and physical_result is not None:
            vehicle_tracks = [
                item
                for item in physical_result.trajectories
                if item.entity_kind == "VEHICLE"
            ]
            if vehicle_tracks:
                self._vehicles[activity.vehicle_id].pose_xyh = (
                    vehicle_tracks[-1].end_pose.as_xyh_deg()
                )
                if self.scenario.physical_model is not None:
                    clear_location = (
                        self.scenario.physical_model.clear_location_for_vehicle(
                            activity.vehicle_id
                        )
                    )
                    self._vehicles[activity.vehicle_id].location_id = (
                        clear_location.location_id
                    )
                    for row in self._vehicle_intervals:
                        if row["activity_id"] == activity.activity_id:
                            row["destination_id"] = clear_location.location_id

        self._emit(
            EventType.ACTIVITY_COMPLETED,
            aircraft_id=activity.aircraft_id,
            activity_id=activity_id,
            action_id=activity.action_id,
            attributes=_attributes(action_type=activity.action_type.value),
        )
        self._emit(
            specific_event,
            aircraft_id=activity.aircraft_id,
            activity_id=activity_id,
            action_id=activity.action_id,
            attributes=_attributes(
                task_id=activity.task_id,
                route_id=activity.route_id,
                destination_id=activity.destination_id,
                business_stage=(
                    activity.business_stage.value
                    if activity.business_stage is not None
                    else None
                ),
                state_change=(
                    activity.state_change.value
                    if activity.state_change is not None
                    else None
                ),
                state_before=activity.state_before,
                state_after=activity.state_after,
            ),
        )
        for row in self._activity_intervals:
            if row["activity_id"] == activity.activity_id:
                row["status"] = ActivityState.COMPLETED.value
                row["actual_end_min"] = self.time_min
                row["state_after"] = copy.deepcopy(activity.state_after)
                break

    def _schedule(self, time_min: float, kind: str, **payload: Any) -> None:
        if time_min < self.time_min - EPS:
            raise ValueError("cannot schedule an event in the past")
        self._queue_sequence += 1
        heapq.heappush(
            self._queue,
            (float(time_min), self._queue_sequence, kind, dict(payload)),
        )

    def _emit(
        self,
        event_type: EventType,
        *,
        aircraft_id: str | None = None,
        activity_id: str | None = None,
        action_id: str | None = None,
        attributes: tuple[tuple[str, Any], ...] = (),
    ) -> None:
        self._event_sequence += 1
        self._events.append(
            FourStageEvent(
                event_id=f"event:{self._event_sequence:06d}",
                event_type=event_type,
                time_min=self.time_min,
                sequence=self._event_sequence,
                aircraft_id=aircraft_id,
                activity_id=activity_id,
                action_id=action_id,
                attributes=attributes,
            )
        )

    # ------------------------------------------------------------------
    # Gates, termination and state helpers

    def _refresh_gates(self) -> None:
        if not self._all_recovered and all(
            item.recovery_completed_at_min is not None
            for item in self._aircraft.values()
        ):
            self._all_recovered = True
            self._open_gate("all_recovered")

        if self._all_recovered:
            for aircraft_id, aircraft in self._aircraft.items():
                if (
                    aircraft.second_stage_completed_at_min is None
                    and self._support_complete(aircraft_id)
                ):
                    aircraft.second_stage_completed_at_min = self.time_min
            if not self._second_stage_complete and all(
                item.second_stage_completed_at_min is not None
                for item in self._aircraft.values()
            ):
                self._second_stage_complete = True
                self._open_gate("second_stage_complete")

        if self._second_stage_complete:
            for aircraft_id in self.config.launch_order:
                if aircraft_id in self._prepared_aircraft:
                    continue
                if self._prelaunch_complete(aircraft_id):
                    aircraft = self._aircraft[aircraft_id]
                    aircraft.prelaunch_completed_at_min = self.time_min
                    self._prepared_aircraft.add(aircraft_id)
                    self._open_gate(f"aircraft_prepared:{aircraft_id}")
            if (
                not self._batch_launch_barrier_open
                and len(self._prepared_aircraft) == len(self._aircraft)
            ):
                self._batch_launch_barrier_open = True
                self._open_gate("batch_launch_barrier")

    def _open_gate(self, gate: str) -> None:
        self._gate_times[gate] = self.time_min
        self._emit(
            EventType.STAGE_GATE_OPENED,
            attributes=_attributes(gate=gate),
        )

    def _support_complete(self, aircraft_id: str) -> bool:
        aircraft = self._aircraft[aircraft_id]
        return all(
            self._required_operation_satisfied(self._operations[item])
            for item in aircraft.spec.support_operation_ids
        )

    def _prelaunch_complete(self, aircraft_id: str) -> bool:
        aircraft = self._aircraft[aircraft_id]
        return (
            all(
                self._required_operation_satisfied(self._operations[item])
                for item in (
                    aircraft.spec.recovery_operation_ids
                    + aircraft.spec.support_operation_ids
                    + aircraft.spec.prelaunch_operation_ids
                )
            )
            and self._at_stage_site(aircraft.location_id, Stage.PRELAUNCH)
            and aircraft.wing_state is WingState.UNFOLDED
            and aircraft.engine_state is EngineState.RUNNING
            and (
                not aircraft.spec.require_warm_up_for_launch
                or aircraft.engine_warmed
            )
            and not aircraft.active_activity_ids
        )

    def _settle_terminal(self, *, initial: bool) -> None:
        if self.done:
            return
        if self.launch_index == len(self.config.launch_order) and all(
            item.stage is AircraftStage.LAUNCHED for item in self._aircraft.values()
        ):
            self._terminate(TerminalReason.SUCCESS, "all aircraft launched")
            return
        actions = self._build_actions()
        if self._fixed_recovery_due_now() and not any(
            item.action_type is ActionType.RECOVER for item in actions
        ):
            self._terminate(
                TerminalReason.TASK_FAILURE,
                "fixed arrival has no executable recovery action",
            )
        elif not actions and not self._queue:
            reasons = sorted(
                {item.reason.value for item in self.rejection_diagnostics()}
            )
            suffix = f"; blockers={','.join(reasons)}" if reasons else ""
            self._terminate(
                TerminalReason.DEADLOCK,
                "unfinished episode has no legal action or future event" + suffix,
            )
        if initial and self._end.terminated and self._end.terminal_reason in {
            TerminalReason.DEADLOCK,
            TerminalReason.TASK_FAILURE,
        }:
            self.cumulative_reward = -self.config.failure_penalty

    def _terminate(self, reason: TerminalReason, detail: str) -> None:
        if self.done:
            return
        if reason not in {
            TerminalReason.SUCCESS,
            TerminalReason.DEADLOCK,
            TerminalReason.TASK_FAILURE,
        }:
            raise ValueError(f"not a true terminal reason: {reason.value}")
        self._terminal_detail = detail
        self._end = EpisodeEnd(
            terminated=True,
            truncated=False,
            terminal_reason=reason,
            detail=detail,
        )
        if reason is TerminalReason.SUCCESS:
            self.last_launch_completion_min = self.time_min
        self._emit(
            EventType.EPISODE_TERMINATED,
            attributes=_attributes(reason=reason.value, detail=detail),
        )

    def _fixed_recovery_due_now(self) -> bool:
        if self.config.arrival.mode is not ArrivalMode.FIXED:
            return False
        if self.recovery_index >= len(self.config.recovery_order):
            return False
        aircraft_id, fixed_time = self.config.arrival.fixed_times_min[
            self.recovery_index
        ]
        runtime = self._aircraft[aircraft_id]
        return (
            fixed_time <= self.time_min + EPS
            and runtime.available
            and runtime.stage is AircraftStage.OUTSIDE
        )

    def _phase(self) -> Stage:
        if self._end.terminal_reason is TerminalReason.SUCCESS:
            return Stage.COMPLETE
        if not self._all_recovered:
            return Stage.RECOVERY
        if not self._second_stage_complete:
            return Stage.SUPPORT
        if len(self._prepared_aircraft) < len(self._aircraft):
            return Stage.PRELAUNCH
        return Stage.LAUNCH

    def _position_kind(self, aircraft: _AircraftRuntime) -> str:
        if aircraft.stage is AircraftStage.OUTSIDE:
            return "OUTSIDE"
        if aircraft.stage in {
            AircraftStage.RECOVERING,
            AircraftStage.LAUNCHING,
        } or aircraft.active_activity_ids and aircraft.location_id is None:
            return "MOVING"
        if aircraft.stage is AircraftStage.LAUNCHED:
            return "LAUNCHED"
        if aircraft.location_id is not None:
            return "SITE"
        return "UNKNOWN"

    def _site_pose(self, site_id: str | None) -> tuple[float, float, float] | None:
        if site_id is not None and site_id in self._physical_free_locations:
            return self._physical_free_locations[site_id]
        site = self._site_spec(site_id)
        if site is not None and site.pose_xyh is not None:
            return site.pose_xyh
        model = self.scenario.physical_model
        if model is not None and site_id is not None:
            try:
                return model.location_pose(site_id).as_xyh_deg()
            except StopIteration:
                return None
        return None

    def _initial_physical_pose(
        self, location_id: str | None
    ) -> tuple[float, float, float] | None:
        """Resolve a site or P2 auxiliary location without changing state."""

        pose = self._site_pose(location_id)
        if pose is not None or location_id is None:
            return pose
        model = self.scenario.physical_model
        if model is None:
            return None
        for item in getattr(model, "location_poses", ()):  # P2 immutable contract
            if getattr(item, "location_id", None) != location_id:
                continue
            physical_pose = getattr(item, "pose", None)
            if physical_pose is None:
                return None
            return (
                float(physical_pose.x_m),
                float(physical_pose.y_m),
                float(physical_pose.as_xyh_deg()[2]),
            )
        return None

    def _vehicle_pose_xyh(
        self, vehicle_id: str, runtime: _VehicleRuntime
    ) -> tuple[float, float, float] | None:
        activity_id = runtime.occupied_by_activity_id
        result = (
            self._physical_result_by_activity.get(activity_id)
            if activity_id is not None
            else None
        )
        if result is not None:
            from .four_stage_physics import trajectory_pose_at

            tracks = [
                item
                for item in result.trajectories
                if item.entity_id == vehicle_id
                and item.start_min - EPS <= self.time_min <= item.end_min + EPS
            ]
            if tracks:
                track = sorted(
                    tracks, key=lambda item: (item.start_min, item.end_min)
                )[-1]
                return trajectory_pose_at(track, self.time_min).as_xyh_deg()
        return runtime.pose_xyh

    def _site_spec(self, site_id: str | None):
        if site_id is None:
            return None
        return next(
            (item for item in self.scenario.sites if item.site_id == site_id),
            None,
        )

    def _at_stage_site(self, site_id: str | None, stage: Stage) -> bool:
        if site_id in self._physical_free_locations:
            return stage is Stage.RECOVERY
        site = self._site_spec(site_id)
        return site is not None and stage in site.supported_stages

    def _occupy_site(self, site_id: str, aircraft_id: str) -> None:
        if site_id not in self._sites and site_id in self._physical_free_locations:
            self._sites[site_id] = _SiteRuntime()
        site = self._sites[site_id]
        if site.occupant_aircraft_id not in {None, aircraft_id}:
            raise RuntimeError(f"site {site_id} is already occupied")
        site.occupant_aircraft_id = aircraft_id
        site.occupied_since_min = self.time_min
        site.reserved_by_activity_id = None
        site.reserved_until_min = None

    def _vacate_site(self, site_id: str, aircraft_id: str) -> None:
        site = self._sites[site_id]
        if site.occupant_aircraft_id != aircraft_id:
            raise RuntimeError(f"{aircraft_id} does not occupy {site_id}")
        self._site_intervals.append(
            {
                "site_id": site_id,
                "aircraft_id": aircraft_id,
                "start_min": site.occupied_since_min,
                "end_min": self.time_min,
            }
        )
        site.occupant_aircraft_id = None
        site.occupied_since_min = None

    def _resource_available_at(self, resource_id: str) -> float:
        activity_ids = self._resources[resource_id]
        resource = self._resource_spec(resource_id)
        if len(activity_ids) < resource.capacity:
            return self.time_min
        return min(self._activities[item].end_min for item in activity_ids)

    @staticmethod
    def _aircraft_state_payload(aircraft: _AircraftRuntime) -> dict[str, Any]:
        return {
            "wing_state": aircraft.wing_state.value,
            "engine_state": aircraft.engine_state.value,
            "engine_warmed": aircraft.engine_warmed,
        }

    def _open_engine_protection(self, aircraft_id: str) -> None:
        self._engine_protection_open.setdefault(aircraft_id, self.time_min)

    def _close_engine_protection(self, aircraft_id: str) -> None:
        start = self._engine_protection_open.pop(aircraft_id, None)
        if start is None:
            return
        self._engine_protection_intervals.append(
            {
                "aircraft_id": aircraft_id,
                "start_min": start,
                "end_min": self.time_min,
                "closed": True,
            }
        )

    @staticmethod
    def _expected_state_after(
        aircraft: _AircraftRuntime,
        state_change: StateChangeType | None,
    ) -> dict[str, Any]:
        payload = FourStageEventEnv._aircraft_state_payload(aircraft)
        if state_change is StateChangeType.FOLD:
            payload["wing_state"] = WingState.FOLDED.value
        elif state_change is StateChangeType.UNFOLD:
            payload["wing_state"] = WingState.UNFOLDED.value
        elif state_change is StateChangeType.SHUTDOWN:
            payload["engine_state"] = EngineState.OFF.value
            payload["engine_warmed"] = False
        elif state_change is StateChangeType.START_ENGINE:
            payload["engine_state"] = EngineState.RUNNING.value
            payload["engine_warmed"] = False
        elif state_change is StateChangeType.WARM_UP:
            payload["engine_state"] = EngineState.RUNNING.value
            payload["engine_warmed"] = True
        return payload

    def _apply_state_change_start(
        self,
        aircraft: _AircraftRuntime,
        state_change: StateChangeType | None,
    ) -> None:
        if state_change is StateChangeType.FOLD:
            aircraft.wing_state = WingState.FOLDING
        elif state_change is StateChangeType.UNFOLD:
            aircraft.wing_state = WingState.UNFOLDING
        elif state_change is StateChangeType.SHUTDOWN:
            aircraft.engine_state = EngineState.STOPPING
            aircraft.engine_warmed = False
        elif state_change is StateChangeType.START_ENGINE:
            aircraft.engine_state = EngineState.STARTING
            aircraft.engine_warmed = False
        elif state_change is StateChangeType.WARM_UP:
            aircraft.engine_state = EngineState.WARMING

    def _apply_state_change_complete(
        self,
        aircraft: _AircraftRuntime,
        state_change: StateChangeType | None,
    ) -> None:
        if state_change is StateChangeType.FOLD:
            aircraft.wing_state = WingState.FOLDED
        elif state_change is StateChangeType.UNFOLD:
            aircraft.wing_state = WingState.UNFOLDED
        elif state_change is StateChangeType.SHUTDOWN:
            aircraft.engine_state = EngineState.OFF
            aircraft.engine_warmed = False
        elif state_change is StateChangeType.START_ENGINE:
            aircraft.engine_state = EngineState.RUNNING
            aircraft.engine_warmed = False
        elif state_change is StateChangeType.WARM_UP:
            aircraft.engine_state = EngineState.RUNNING
            aircraft.engine_warmed = True

    def _pending_event_contract(
        self,
        item: tuple[float, int, str, dict[str, Any]],
    ) -> FourStageEvent:
        time_min, sequence, kind, payload = item
        event_type = {
            "arrival": EventType.AIRCRAFT_AVAILABLE,
            "eligible": EventType.RECOVERY_ELIGIBLE,
            "complete": EventType.ACTIVITY_COMPLETED,
            "tow_subphase_start": EventType.TOW_SUBPHASE_STARTED,
            "tow_subphase_complete": EventType.TOW_SUBPHASE_COMPLETED,
        }[kind]
        return FourStageEvent(
            event_id=f"pending:{sequence:06d}",
            event_type=event_type,
            time_min=time_min,
            sequence=sequence,
            aircraft_id=payload.get("aircraft_id"),
            activity_id=payload.get("activity_id"),
            attributes=_attributes(pending=True),
        )

    def _activity_row(self, activity: _ActivityRuntime) -> dict[str, Any]:
        operation = (
            self._operations[activity.task_id].spec
            if activity.task_id is not None
            else None
        )
        return {
            "activity_id": activity.activity_id,
            "action_id": activity.action_id,
            "action_type": activity.action_type.value,
            "aircraft_id": activity.aircraft_id,
            "task_id": activity.task_id,
            "route_id": activity.route_id,
            "origin_id": activity.origin_id,
            "destination_id": activity.destination_id,
            "movement_mode": (
                activity.movement_mode.value
                if activity.movement_mode is not None
                else None
            ),
            "vehicle_id": activity.vehicle_id,
            "resource_ids": list(activity.resource_ids),
            "conflict_zone_ids": list(activity.conflict_zone_ids),
            "trajectory_ids": list(activity.trajectory_ids),
            "business_stage": (
                activity.business_stage.value
                if activity.business_stage is not None
                else None
            ),
            "operation_stage": operation.stage.value if operation is not None else None,
            "operation_required": operation.required if operation is not None else None,
            "operation_input_state": (
                operation.input_state.value if operation is not None else None
            ),
            "predecessor_ids": (
                list(operation.predecessor_ids) if operation is not None else []
            ),
            "mutex_operation_ids": (
                list(operation.mutex_operation_ids) if operation is not None else []
            ),
            "state_change": (
                activity.state_change.value
                if activity.state_change is not None
                else None
            ),
            "state_before": copy.deepcopy(activity.state_before),
            "state_after": copy.deepcopy(activity.state_after),
            "physical_candidate_id": activity.physical_candidate_id,
            "planning_result_status": activity.planning_result_status,
            "planning_status": activity.planning_result_status,
            "generation_state_fingerprint": activity.generation_state_fingerprint,
            "execution_validation_id": activity.execution_validation_id,
            "free_recovery": activity.free_recovery,
            "free_exit_reachability": activity.free_exit_reachability,
            "free_exit_reason": activity.free_exit_reason,
            "free_nearest_support_location_id": (
                activity.free_nearest_support_location_id
            ),
            "start_min": activity.start_min,
            "end_min": activity.end_min,
            "actual_end_min": None,
            "status": activity.state.value,
        }

    # ------------------------------------------------------------------
    # Audit and stable artifact export

    @property
    def makespan_min(self) -> float | None:
        if (
            self.first_recovery_start_min is None
            or self.last_launch_completion_min is None
        ):
            return None
        return self.last_launch_completion_min - self.first_recovery_start_min

    def audit(self) -> dict[str, Any]:
        recovery_order = tuple(
            item["aircraft_id"]
            for item in sorted(
                (
                    row
                    for row in self._activity_intervals
                    if row["action_type"] == ActionType.RECOVER.value
                ),
                key=lambda row: (row["start_min"], row["activity_id"]),
            )
        )
        launch_order = tuple(
            activity.aircraft_id
            for activity in sorted(
                (
                    item
                    for item in self._activities.values()
                    if item.action_type is ActionType.LAUNCH
                    and item.state is ActivityState.COMPLETED
                ),
                key=lambda item: (item.end_min, item.activity_id),
            )
        )
        business = self.audit_business()
        physical = self.audit_physics()
        checks = {
            "episode_success": self._end.terminal_reason is TerminalReason.SUCCESS,
            "event_order": all(
                (left.time_min, left.sequence) <= (right.time_min, right.sequence)
                for left, right in zip(self._events, self._events[1:])
            ),
            "recovery_order": recovery_order == self.config.recovery_order,
            "launch_order": launch_order == self.config.launch_order,
            "all_recovered_gate": "all_recovered" in self._gate_times,
            "second_stage_gate": "second_stage_complete" in self._gate_times,
            "prelaunch_gate": all(
                f"aircraft_prepared:{aircraft_id}" in self._gate_times
                for aircraft_id in self._prepared_aircraft
            ),
            "resource_capacity": self._resource_capacity_respected(),
            "vehicle_capacity": self._intervals_do_not_overlap(
                self._vehicle_intervals, "vehicle_id"
            ),
            "site_capacity": self._intervals_do_not_overlap(
                self._closed_site_intervals(), "site_id"
            ),
            "reward_identity": (
                self._end.terminal_reason is not TerminalReason.SUCCESS
                or (
                    self.makespan_min is not None
                    and abs(self.cumulative_reward + self.makespan_min) <= 1e-9
                )
            ),
            "true_terminal_bootstrap_zero": (
                not self._end.terminated or not self._end.bootstrap_allowed
            ),
            "external_truncation_bootstrap": (
                not self._end.truncated or self._end.bootstrap_allowed
            ),
            "business_audit": business["status"] == "PASS",
            "physical_audit": physical["status"] in {"PASS", "NOT_APPLICABLE"},
        }
        return {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks,
            "business_audit": business,
            "physical_audit": physical,
            "terminal_detail": self._terminal_detail,
        }

    def _resource_capacity_respected(self) -> bool:
        by_id = {item.resource_id: item for item in self.scenario.resources}
        for resource_id, resource in by_id.items():
            points: list[tuple[float, int]] = []
            for row in self._resource_intervals:
                if row["resource_id"] != resource_id:
                    continue
                points.append((float(row["start_min"]), 1))
                points.append((float(row["end_min"]), -1))
            active = 0
            for _time, delta in sorted(points, key=lambda item: (item[0], item[1])):
                active += delta
                if active > resource.capacity:
                    return False
        return True

    @staticmethod
    def _intervals_do_not_overlap(
        rows: Iterable[Mapping[str, Any]],
        identity_key: str,
    ) -> bool:
        by_identity: dict[str, list[tuple[float, float]]] = {}
        for row in rows:
            by_identity.setdefault(str(row[identity_key]), []).append(
                (float(row["start_min"]), float(row["end_min"]))
            )
        for intervals in by_identity.values():
            intervals.sort()
            if any(
                current[0] < previous[1] - EPS
                for previous, current in zip(intervals, intervals[1:])
            ):
                return False
        return True

    def _closed_site_intervals(self) -> list[dict[str, Any]]:
        rows = copy.deepcopy(self._site_intervals)
        for site_id, site in self._sites.items():
            if site.occupant_aircraft_id is not None:
                rows.append(
                    {
                        "site_id": site_id,
                        "aircraft_id": site.occupant_aircraft_id,
                        "start_min": site.occupied_since_min,
                        "end_min": self.time_min,
                    }
                )
        return rows

    def episode_artifact(self) -> EpisodeArtifact:
        audit = self.audit()
        return EpisodeArtifact(
            scenario_identity=self.config.scenario_identity,
            success=self._end.terminal_reason is TerminalReason.SUCCESS,
            end=self._end,
            first_recovery_start_min=self.first_recovery_start_min,
            last_launch_completion_min=self.last_launch_completion_min,
            makespan_min=self.makespan_min,
            cumulative_reward=self.cumulative_reward,
            decision_count=self.decision_count,
            events=tuple(self._events),
            actions=tuple(self._decisions),
            final_state=self.observe(),
            audit=tuple(sorted(audit["checks"].items())),
        )

    def export_event_table(self) -> list[dict[str, Any]]:
        return [item.as_dict() for item in self._events]

    def _business_evidence(self) -> dict[str, Any]:
        return {
            "events": self.export_event_table(),
            "activity_intervals": canonical_data(self._activity_intervals),
            "site_intervals": canonical_data(self._closed_site_intervals()),
            "resource_intervals": canonical_data(self._resource_intervals),
            "vehicle_intervals": canonical_data(self._vehicle_intervals),
            "tow_subphase_intervals": canonical_data(self._tow_subphase_intervals),
            "state_transition_intervals": canonical_data(
                self._state_transition_intervals
            ),
            "physical_free_locations": canonical_data(
                self._physical_free_locations
            ),
        }

    def audit_business(self) -> dict[str, Any]:
        return audit_four_stage_business(self.scenario, self._business_evidence())

    def _physical_evidence(self) -> dict[str, Any]:
        evidence = self._business_evidence()
        evidence.update(
            {
                "movement_trajectories": self._physical_trajectory_rows(),
                "physical_reservations": self._physical_reservation_rows(),
                "dynamic_locations": canonical_data(
                    self._physical_free_locations
                ),
                "engine_protection_intervals": canonical_data(
                    self._closed_engine_protection_intervals()
                ),
                "candidate_generation_statistics": canonical_data(
                    self._candidate_generation_statistics
                ),
                "execution_revalidations": canonical_data(
                    self._physical_execution_validations
                ),
            }
        )
        return evidence

    def _physical_trajectory_rows(self) -> list[dict[str, Any]]:
        if not self._physical_trajectory_history:
            return []
        from .four_stage_physics import physical_fingerprint

        rows: list[dict[str, Any]] = []
        for trajectory in self._physical_trajectory_history:
            payload = trajectory.as_dict()
            payload.update(
                {
                    "activity_id": self._physical_trajectory_activity.get(
                        trajectory.trajectory_id
                    ),
                    "trajectory_sha256": physical_fingerprint(
                        trajectory.as_dict()
                    ),
                }
            )
            rows.append(payload)
        return rows

    def _activity_continuous_trajectory_claim(
        self, row: Mapping[str, Any]
    ) -> bool:
        """Return whether every persisted track for an activity is continuous.

        P2 towing deliberately records the attached vehicle follow-track as
        ``SAMPLED_ONLY``.  The activity-level export must not broaden the
        stronger per-trajectory evidence into a continuous certification.
        """

        if self.scenario.physical_model is None or not row.get(
            "physical_candidate_id"
        ):
            return False
        activity_id = row.get("activity_id")
        trajectories = [
            trajectory
            for trajectory in self._physical_trajectory_history
            if self._physical_trajectory_activity.get(trajectory.trajectory_id)
            == activity_id
        ]
        return bool(trajectories) and all(
            trajectory.certification_method.value != "SAMPLED_ONLY"
            for trajectory in trajectories
        )

    def _physical_reservation_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        reservations = (
            tuple(self._physical_reservation_history)
            + self._current_stationary_engine_reservations()
        )
        for reservation in reservations:
            payload = reservation.as_dict()
            payload["activity_id"] = self._physical_reservation_activity.get(
                reservation.reservation_id
            )
            rows.append(payload)
        return rows

    def _closed_engine_protection_intervals(self) -> list[dict[str, Any]]:
        rows = copy.deepcopy(self._engine_protection_intervals)
        for aircraft_id, start_min in sorted(
            self._engine_protection_open.items()
        ):
            rows.append(
                {
                    "aircraft_id": aircraft_id,
                    "start_min": start_min,
                    "end_min": self.time_min,
                    "closed": False,
                }
            )
        return rows

    def audit_physics(self) -> dict[str, Any]:
        if self.scenario.physical_model is None:
            return {
                "status": "NOT_APPLICABLE",
                "checks": {},
                "issues": [],
                "certification_boundary": "prevalidated P1 route catalogue",
            }
        from .four_stage_physics_audit import audit_four_stage_physics

        return audit_four_stage_physics(self.scenario, self._physical_evidence())

    def export_plan(self) -> dict[str, Any]:
        artifact = self.episode_artifact()
        envelope = artifact.as_envelope("episode")
        envelope.update(
            {
                "scenario_contract": self.scenario.as_envelope("scenario"),
                "gate_times": canonical_data(self._gate_times),
                "events": self.export_event_table(),
                "decisions": [item.as_dict() for item in self._decisions],
                "activity_intervals": canonical_data(self._activity_intervals),
                "task_intervals": canonical_data(
                    [
                        row
                        for row in self._activity_intervals
                        if row["task_id"] is not None
                    ]
                ),
                "site_intervals": canonical_data(self._closed_site_intervals()),
                "resource_intervals": canonical_data(self._resource_intervals),
                "vehicle_intervals": canonical_data(self._vehicle_intervals),
                "tow_subphase_intervals": canonical_data(
                    self._tow_subphase_intervals
                ),
                "state_transition_intervals": canonical_data(
                    self._state_transition_intervals
                ),
                "physical_model": canonical_data(self.scenario.physical_model),
                "physical_free_locations": canonical_data(
                    self._physical_free_locations
                ),
                "dynamic_locations": canonical_data(
                    self._physical_free_locations
                ),
                "movement_trajectories": self._physical_trajectory_rows(),
                "physical_reservations": self._physical_reservation_rows(),
                "engine_protection_intervals": canonical_data(
                    self._closed_engine_protection_intervals()
                ),
                "candidate_generation_statistics": canonical_data(
                    self._candidate_generation_statistics
                ),
                "execution_revalidations": canonical_data(
                    self._physical_execution_validations
                ),
                "movement_routes": canonical_data(
                    [
                        {
                            **row,
                            "continuous_trajectory_claim": (
                                self._activity_continuous_trajectory_claim(row)
                            ),
                            "evidence": (
                                "p2_conservative_physical_revalidation"
                                if self._activity_continuous_trajectory_claim(row)
                                else "p2_mixed_continuous_and_sampled_revalidation"
                                if self.scenario.physical_model is not None
                                and row.get("physical_candidate_id")
                                else "prevalidated_p1_catalogue"
                            ),
                        }
                        for row in self._activity_intervals
                        if row["route_id"] is not None
                    ]
                ),
                "aircraft_timelines": canonical_data(
                    {
                        aircraft_id: [
                            event.as_dict()
                            for event in self._events
                            if event.aircraft_id == aircraft_id
                        ]
                        for aircraft_id in self.config.recovery_order
                    }
                ),
                "candidate_rejections": canonical_data(
                    self.rejection_diagnostics()
                ),
                "business_audit_results": self.audit_business(),
                "physical_audit_results": self.audit_physics(),
                "audit_results": self.audit(),
            }
        )
        envelope["complete_plan_sha256"] = contract_fingerprint(envelope)
        return envelope

    def write_plan_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.export_plan(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    def write_events_csv(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "sequence",
            "time_min",
            "event_type",
            "aircraft_id",
            "activity_id",
            "action_id",
            "attributes_json",
        ]
        with target.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for event in self._events:
                writer.writerow(
                    {
                        "sequence": event.sequence,
                        "time_min": event.time_min,
                        "event_type": event.event_type.value,
                        "aircraft_id": event.aircraft_id or "",
                        "activity_id": event.activity_id or "",
                        "action_id": event.action_id or "",
                        "attributes_json": canonical_json(
                            _attribute_map(event.attributes)
                        ),
                    }
                )
        return target


def four_stage_td_target(
    result: FourStageStepResult,
    next_state_value: float,
    *,
    gamma: float = 1.0,
) -> float:
    """Return a TD target with true termination and truncation kept separate."""

    continuation = 0.0 if result.terminated else float(next_state_value)
    return float(result.reward) + float(gamma) * continuation


__all__ = [
    "RECOVERY_ENTRY",
    "LAUNCH_EXIT",
    "FourStageEventEnv",
    "four_stage_td_target",
]


