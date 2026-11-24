"""Versioned contracts for the four-stage end-to-end RL environment.

The existing V2 learning environments optimize local choices.  This module is
the separate public boundary for an episode that starts with the first
recovery and ends with the last launch.  It deliberately contains data models
only: the environment owns transitions, while policies and trainers consume
immutable snapshots and action catalogues from here.

Schema changes that alter meanings or remove fields require a version bump.
Additive diagnostic fields may be carried in ``attributes`` without changing
the core schema.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

if TYPE_CHECKING:
    from .four_stage_physics import (
        PhysicalPlanningSpec,
        PhysicalReservation,
        PhysicalTrajectory,
    )


FOUR_STAGE_CONFIG_CONTRACT = "deck-rl-v2/four-stage-config"
FOUR_STAGE_SCENARIO_CONTRACT = "deck-rl-v2/four-stage-scenario"
FOUR_STAGE_STATE_CONTRACT = "deck-rl-v2/four-stage-state"
FOUR_STAGE_ACTION_CONTRACT = "deck-rl-v2/four-stage-action"
FOUR_STAGE_EVENT_CONTRACT = "deck-rl-v2/four-stage-event"
FOUR_STAGE_FRAME_CONTRACT = "deck-rl-v2/four-stage-frame"
FOUR_STAGE_STEP_CONTRACT = "deck-rl-v2/four-stage-step"
FOUR_STAGE_EPISODE_CONTRACT = "deck-rl-v2/four-stage-episode"

FOUR_STAGE_SCHEMA_VERSION = 4


class ArrivalMode(str, Enum):
    """How the next aircraft becomes eligible for recovery."""

    FIXED = "FIXED"
    MIN_INTERVAL = "MIN_INTERVAL"
    # Source compatibility for the longer spelling used in the design notes.
    MINIMUM_INTERVAL = "MIN_INTERVAL"


class StageRelationMode(str, Enum):
    """Relationship between stages three and four."""

    BATCH_BARRIER = "BATCH_BARRIER"
    PER_AIRCRAFT_OVERLAP = "PER_AIRCRAFT_OVERLAP"


class Stage(str, Enum):
    RECOVERY = "RECOVERY"
    SUPPORT = "SUPPORT"
    PRELAUNCH = "PRELAUNCH"
    LAUNCH = "LAUNCH"
    COMPLETE = "COMPLETE"


class ActionType(str, Enum):
    RECOVER = "RECOVER"
    MOVE = "MOVE"
    START_TASK = "START_TASK"
    CHANGE_STATE = "CHANGE_STATE"
    LAUNCH = "LAUNCH"
    ADVANCE = "ADVANCE"


class EventType(str, Enum):
    AIRCRAFT_AVAILABLE = "AIRCRAFT_AVAILABLE"
    RECOVERY_ELIGIBLE = "RECOVERY_ELIGIBLE"
    ACTIVITY_STARTED = "ACTIVITY_STARTED"
    ACTIVITY_COMPLETED = "ACTIVITY_COMPLETED"
    RECOVERY_COMPLETED = "RECOVERY_COMPLETED"
    OPERATION_COMPLETED = "OPERATION_COMPLETED"
    MOVEMENT_COMPLETED = "MOVEMENT_COMPLETED"
    TOW_SUBPHASE_STARTED = "TOW_SUBPHASE_STARTED"
    TOW_SUBPHASE_COMPLETED = "TOW_SUBPHASE_COMPLETED"
    LAUNCH_COMPLETED = "LAUNCH_COMPLETED"
    RESOURCE_RELEASED = "RESOURCE_RELEASED"
    STAGE_GATE_OPENED = "STAGE_GATE_OPENED"
    AIRCRAFT_LAUNCHED = "AIRCRAFT_LAUNCHED"
    EPISODE_TERMINATED = "EPISODE_TERMINATED"
    EPISODE_TRUNCATED = "EPISODE_TRUNCATED"


class TerminalReason(str, Enum):
    """Episode outcome labels; only true MDP terminal outcomes stop bootstrap."""

    NONE = "NONE"
    SUCCESS = "SUCCESS"
    DEADLOCK = "DEADLOCK"
    TASK_FAILURE = "TASK_FAILURE"
    EXTERNAL_TRUNCATION = "EXTERNAL_TRUNCATION"


class TruncationReason(str, Enum):
    """External cut-offs that retain a value-bearing continuation state."""

    NONE = "NONE"
    EXTERNAL_STEP_LIMIT = "EXTERNAL_STEP_LIMIT"
    EXTERNAL_WALL_CLOCK = "EXTERNAL_WALL_CLOCK"
    EXTERNAL_SAMPLE_BUDGET = "EXTERNAL_SAMPLE_BUDGET"


class AircraftStage(str, Enum):
    OUTSIDE = "OUTSIDE"
    RECOVERING = "RECOVERING"
    RECOVERED = "RECOVERED"
    SUPPORT = "SUPPORT"
    PRELAUNCH = "PRELAUNCH"
    LAUNCHING = "LAUNCHING"
    LAUNCHED = "LAUNCHED"


class ActivityState(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"


class TaskInputState(str, Enum):
    """Source state of one operation before the episode starts.

    ``COMPLETED`` satisfies successors without creating an in-episode activity.
    ``SKIPPED`` is an explicit waiver and never satisfies a pending successor.
    """

    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    SKIPPED = "SKIPPED"


class WingState(str, Enum):
    FOLDED = "FOLDED"
    FOLDING = "FOLDING"
    UNFOLDED = "UNFOLDED"
    UNFOLDING = "UNFOLDING"


class EngineState(str, Enum):
    OFF = "OFF"
    STARTING = "STARTING"
    WARMING = "WARMING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"


class StateChangeType(str, Enum):
    """Versioned state transitions available to ``CHANGE_STATE`` actions."""

    FOLD = "FOLD"
    UNFOLD = "UNFOLD"
    SHUTDOWN = "SHUTDOWN"
    START_ENGINE = "START_ENGINE"
    WARM_UP = "WARM_UP"


class MotionMode(str, Enum):
    TAXI_FORWARD = "TAXI_FORWARD"
    TAXI = "TAXI_FORWARD"
    TOW_TYPE_1 = "TOW_TYPE_1"
    TOW_TYPE_2 = "TOW_TYPE_2"


class ResourceKind(str, Enum):
    SHARED = "SHARED"
    FIXED = "FIXED"


class TowSubphase(str, Enum):
    EMPTY_APPROACH = "EMPTY_APPROACH"
    ATTACH = "ATTACH"
    TOW = "TOW"
    DETACH = "DETACH"


class ActionBlockReason(str, Enum):
    """Stable, user-facing reason families for masked P1 activities."""

    PREDECESSOR = "PREDECESSOR"
    MUTEX = "MUTEX"
    SITE = "SITE"
    RESOURCE = "RESOURCE"
    VEHICLE = "VEHICLE"
    STATE_CONDITION = "STATE_CONDITION"
    STAGE_GATE = "STAGE_GATE"


# Long descriptive names remain valid for callers following the design report.
PrelaunchLaunchMode = StageRelationMode
FourStagePhase = Stage
MovementMode = MotionMode


def _require_finite_nonnegative(name: str, value: float) -> None:
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


def _require_identifier(name: str, value: str) -> None:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty, trimmed identifier")


def canonical_data(value: Any) -> Any:
    """Convert contract values into deterministic JSON-compatible data."""

    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: canonical_data(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): canonical_data(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (set, frozenset)):
        normalized = [canonical_data(item) for item in value]
        return sorted(normalized, key=canonical_json)
    if isinstance(value, (tuple, list)):
        return [canonical_data(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported four-stage contract value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return stable UTF-8 JSON for fingerprints and audit artifacts."""

    return json.dumps(
        canonical_data(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def contract_fingerprint(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def contract_envelope(
    contract: str,
    payload_name: str,
    value: Any,
) -> dict[str, Any]:
    """Wrap one payload with its schema identity and stable digest."""

    payload = canonical_data(value)
    return {
        "contract": contract,
        "schema_version": FOUR_STAGE_SCHEMA_VERSION,
        "payload_sha256": contract_fingerprint(payload),
        payload_name: payload,
    }


@dataclass(frozen=True)
class ContractRecord:
    """Convenience methods shared by immutable public records."""

    CONTRACT: ClassVar[str] = "deck-rl-v2/four-stage-record"

    def as_dict(self) -> dict[str, Any]:
        payload = canonical_data(self)
        assert isinstance(payload, dict)
        return payload

    def as_envelope(self, payload_name: str = "payload") -> dict[str, Any]:
        return contract_envelope(self.CONTRACT, payload_name, self)

    def to_json(self) -> str:
        return canonical_json(self.as_envelope())

    def fingerprint(self) -> str:
        return contract_fingerprint(self)

    def clone(self):
        """Return a structurally independent copy suitable for search forks."""

        return deepcopy(self)


@dataclass(frozen=True)
class MotionKinematicsSpec(ContractRecord):
    """Legacy typed envelope retained for P1 and strict V2 adaptation.

    P2 certification uses the versioned ``KinematicProfile`` in
    :mod:`four_stage_physics`, whose identity is persisted with every track.
    """

    minimum_speed_mps: float = 0.0
    maximum_speed_mps: float = 1.0
    maximum_acceleration_mps2: float = 1.0
    minimum_turn_radius_m: float = 1.0
    allow_reverse: bool = False

    def __post_init__(self) -> None:
        _require_finite_nonnegative("minimum_speed_mps", self.minimum_speed_mps)
        _require_finite_nonnegative("maximum_speed_mps", self.maximum_speed_mps)
        _require_finite_nonnegative(
            "maximum_acceleration_mps2", self.maximum_acceleration_mps2
        )
        _require_finite_nonnegative(
            "minimum_turn_radius_m", self.minimum_turn_radius_m
        )
        if self.maximum_speed_mps <= 0.0:
            raise ValueError("maximum_speed_mps must be positive")
        if self.minimum_speed_mps > self.maximum_speed_mps:
            raise ValueError("minimum speed cannot exceed maximum speed")
        if self.maximum_acceleration_mps2 <= 0.0:
            raise ValueError("maximum acceleration must be positive")
        if self.minimum_turn_radius_m <= 0.0:
            raise ValueError("minimum turn radius must be positive")


@dataclass(frozen=True)
class ArrivalConfig(ContractRecord):
    """Versioned fixed-arrival or policy-controlled minimum-gap settings."""

    mode: ArrivalMode
    fixed_times_min: tuple[tuple[str, float], ...] = ()
    minimum_intervals_min: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        fixed_ids: set[str] = set()
        previous = -1.0
        for aircraft_id, time_min in self.fixed_times_min:
            _require_identifier("fixed arrival aircraft id", aircraft_id)
            if aircraft_id in fixed_ids:
                raise ValueError(f"duplicate fixed arrival for {aircraft_id!r}")
            fixed_ids.add(aircraft_id)
            _require_finite_nonnegative("fixed arrival time", time_min)
            if time_min < previous:
                raise ValueError("fixed arrival times must be non-decreasing")
            previous = time_min
        for interval in self.minimum_intervals_min:
            _require_finite_nonnegative("minimum recovery interval", interval)
        if self.mode is ArrivalMode.FIXED:
            if not self.fixed_times_min:
                raise ValueError("fixed arrival mode requires fixed_times_min")
            if self.minimum_intervals_min:
                raise ValueError("fixed arrival mode cannot carry minimum intervals")
        elif self.mode is ArrivalMode.MINIMUM_INTERVAL:
            if self.fixed_times_min:
                raise ValueError("minimum-interval mode cannot carry fixed times")


@dataclass(frozen=True)
class AircraftSpec(ContractRecord):
    """Aircraft input for the deterministic P1 business environment."""

    aircraft_id: str
    initial_wing_state: WingState = WingState.UNFOLDED
    initial_engine_state: EngineState = EngineState.RUNNING
    initial_engine_warmed: bool = False
    recovery_operation_ids: tuple[str, ...] = ()
    support_operation_ids: tuple[str, ...] = ()
    prelaunch_operation_ids: tuple[str, ...] = ()
    require_warm_up_for_launch: bool = True
    aircraft_type: str = "UNKNOWN"

    def __post_init__(self) -> None:
        _require_identifier("aircraft_id", self.aircraft_id)
        _require_identifier("aircraft_type", self.aircraft_type)
        operation_ids = (
            self.recovery_operation_ids
            + self.support_operation_ids
            + self.prelaunch_operation_ids
        )
        if len(operation_ids) != len(set(operation_ids)):
            raise ValueError(f"{self.aircraft_id}: operation lists contain duplicates")
        if self.initial_engine_state is not EngineState.RUNNING and self.initial_engine_warmed:
            raise ValueError("only an initially running engine can be marked warmed")


@dataclass(frozen=True)
class SiteSpec(ContractRecord):
    """A finite P1 location and the stages it is qualified to serve."""

    site_id: str
    supported_stages: tuple[Stage, ...]
    compatible_aircraft_ids: tuple[str, ...] = ()
    pose_xyh: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        _require_identifier("site_id", self.site_id)
        if not self.supported_stages:
            raise ValueError("a site must support at least one stage")
        if len(self.supported_stages) != len(set(self.supported_stages)):
            raise ValueError("site supported_stages contains duplicates")
        if len(self.compatible_aircraft_ids) != len(
            set(self.compatible_aircraft_ids)
        ):
            raise ValueError("site compatible_aircraft_ids contains duplicates")


@dataclass(frozen=True)
class ResourceSpec(ContractRecord):
    resource_id: str
    resource_type: str
    kind: ResourceKind = ResourceKind.SHARED
    capacity: int = 1
    site_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier("resource_id", self.resource_id)
        _require_identifier("resource_type", self.resource_type)
        if self.capacity < 1:
            raise ValueError("resource capacity must be at least one")
        if len(self.site_ids) != len(set(self.site_ids)):
            raise ValueError("resource site_ids contain duplicates")
        if self.kind is ResourceKind.FIXED and not self.site_ids:
            raise ValueError("a fixed resource must declare its owning site_ids")


@dataclass(frozen=True)
class VehicleSpec(ContractRecord):
    vehicle_id: str
    motion_mode: MotionMode
    initial_location_id: str
    kinematics: MotionKinematicsSpec = field(
        default_factory=lambda: MotionKinematicsSpec(allow_reverse=True)
    )
    compatible_aircraft_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier("vehicle_id", self.vehicle_id)
        _require_identifier("initial_location_id", self.initial_location_id)
        if self.motion_mode is MotionMode.TAXI_FORWARD:
            raise ValueError("a vehicle must use one of the two towing modes")
        if not self.kinematics.allow_reverse:
            raise ValueError("towing vehicle kinematics must allow reverse motion")
        if len(self.compatible_aircraft_ids) != len(
            set(self.compatible_aircraft_ids)
        ):
            raise ValueError("vehicle compatible_aircraft_ids contains duplicates")


@dataclass(frozen=True)
class OperationSpec(ContractRecord):
    """One deterministic support or state-change operation."""

    operation_id: str
    aircraft_id: str
    stage: Stage
    duration_min: float
    action_type: ActionType = ActionType.START_TASK
    input_state: TaskInputState = TaskInputState.PENDING
    required: bool = True
    predecessor_ids: tuple[str, ...] = ()
    mutex_operation_ids: tuple[str, ...] = ()
    eligible_site_ids: tuple[str, ...] = ()
    resource_ids: tuple[str, ...] = ()
    state_change: StateChangeType | None = None
    required_wing_states: tuple[WingState, ...] = ()
    required_engine_states: tuple[EngineState, ...] = ()
    required_warm_up_completed: bool | None = None
    operation_type: str = "GENERIC"

    def __post_init__(self) -> None:
        _require_identifier("operation_id", self.operation_id)
        _require_identifier("operation aircraft_id", self.aircraft_id)
        _require_identifier("operation_type", self.operation_type)
        _require_finite_nonnegative("operation duration", self.duration_min)
        if self.duration_min <= 0.0:
            raise ValueError("operation duration must be positive")
        if self.stage not in {Stage.RECOVERY, Stage.SUPPORT, Stage.PRELAUNCH}:
            raise ValueError("operations belong to RECOVERY, SUPPORT or PRELAUNCH")
        if self.action_type not in {
            ActionType.START_TASK,
            ActionType.CHANGE_STATE,
        }:
            raise ValueError("an operation must start a task or change state")
        if self.action_type is ActionType.CHANGE_STATE and self.state_change is None:
            raise ValueError("CHANGE_STATE operations require a state_change")
        if self.action_type is ActionType.START_TASK and self.state_change is not None:
            raise ValueError("START_TASK operations cannot carry a state_change")
        if self.stage is Stage.RECOVERY and self.action_type is not ActionType.CHANGE_STATE:
            raise ValueError("recovery-stage operations must be state changes")
        if self.state_change is not None and not isinstance(
            self.state_change, StateChangeType
        ):
            raise ValueError("state_change must use the versioned StateChangeType")
        if self.operation_id in self.predecessor_ids:
            raise ValueError("an operation cannot depend on itself")
        if self.operation_id in self.mutex_operation_ids:
            raise ValueError("an operation cannot be mutually exclusive with itself")
        if len(self.predecessor_ids) != len(set(self.predecessor_ids)):
            raise ValueError("operation predecessor_ids contain duplicates")
        if len(self.mutex_operation_ids) != len(set(self.mutex_operation_ids)):
            raise ValueError("operation mutex_operation_ids contain duplicates")
        for name, values in (
            ("eligible_site_ids", self.eligible_site_ids),
            ("resource_ids", self.resource_ids),
            ("required_wing_states", self.required_wing_states),
            ("required_engine_states", self.required_engine_states),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"operation {name} contains duplicates")
        if self.input_state is TaskInputState.SKIPPED and not self.required:
            # Explicitly retained for audit even though it is outside the required set.
            pass

        default_wings: tuple[WingState, ...] = ()
        default_engines: tuple[EngineState, ...] = ()
        default_warm = self.required_warm_up_completed
        if self.state_change is StateChangeType.FOLD:
            default_wings = (WingState.UNFOLDED,)
        elif self.state_change is StateChangeType.UNFOLD:
            default_wings = (WingState.FOLDED,)
        elif self.state_change is StateChangeType.SHUTDOWN:
            default_engines = (EngineState.RUNNING,)
        elif self.state_change is StateChangeType.START_ENGINE:
            default_engines = (EngineState.OFF,)
        elif self.state_change is StateChangeType.WARM_UP:
            default_engines = (EngineState.RUNNING,)
            if default_warm is None:
                default_warm = False
        if default_wings and not self.required_wing_states:
            object.__setattr__(self, "required_wing_states", default_wings)
        if default_engines and not self.required_engine_states:
            object.__setattr__(self, "required_engine_states", default_engines)
        if default_warm is not self.required_warm_up_completed:
            object.__setattr__(self, "required_warm_up_completed", default_warm)


@dataclass(frozen=True)
class TowSubphaseSpec(ContractRecord):
    subphase: TowSubphase
    duration_min: float
    origin_id: str
    destination_id: str

    def __post_init__(self) -> None:
        _require_finite_nonnegative("tow subphase duration", self.duration_min)
        _require_identifier("tow subphase origin", self.origin_id)
        _require_identifier("tow subphase destination", self.destination_id)


@dataclass(frozen=True)
class RouteSpec(ContractRecord):
    """A prevalidated deterministic movement option for the P1 slice."""

    route_id: str
    origin_id: str
    destination_id: str
    motion_mode: MotionMode
    duration_min: float
    vehicle_id: str | None = None
    vehicle_start_location_id: str | None = None
    compatible_aircraft_ids: tuple[str, ...] = ()
    conflict_zone_ids: tuple[str, ...] = ()
    tow_subphases: tuple[TowSubphaseSpec, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier("route_id", self.route_id)
        _require_identifier("route origin", self.origin_id)
        _require_identifier("route destination", self.destination_id)
        _require_finite_nonnegative("route duration", self.duration_min)
        if self.duration_min <= 0.0:
            raise ValueError("route duration must be positive")
        if len(self.compatible_aircraft_ids) != len(
            set(self.compatible_aircraft_ids)
        ):
            raise ValueError("route compatible_aircraft_ids contains duplicates")
        if len(self.conflict_zone_ids) != len(set(self.conflict_zone_ids)):
            raise ValueError("route conflict_zone_ids contains duplicates")
        if self.motion_mode is MotionMode.TAXI_FORWARD:
            if self.vehicle_id is not None or self.vehicle_start_location_id is not None:
                raise ValueError("forward taxi routes cannot bind a towing vehicle")
            if self.tow_subphases:
                raise ValueError("forward taxi routes cannot carry towing subphases")
        else:
            if self.vehicle_id is None or self.vehicle_start_location_id is None:
                raise ValueError(
                    "towing routes require a vehicle and its expected start location"
                )
            _require_identifier(
                "vehicle_start_location_id", self.vehicle_start_location_id
            )
            if self.tow_subphases:
                expected = tuple(TowSubphase)
                actual = tuple(item.subphase for item in self.tow_subphases)
                if actual != expected:
                    raise ValueError(
                        "tow_subphases must be EMPTY_APPROACH, ATTACH, TOW, DETACH"
                    )
                first, attach, tow, detach = self.tow_subphases
                if (
                    first.origin_id != self.vehicle_start_location_id
                    or first.destination_id != self.origin_id
                    or attach.origin_id != self.origin_id
                    or attach.destination_id != self.origin_id
                    or tow.origin_id != self.origin_id
                    or tow.destination_id != self.destination_id
                    or detach.origin_id != self.destination_id
                    or detach.destination_id != self.destination_id
                ):
                    raise ValueError("tow subphase locations do not match the route chain")
                total = sum(item.duration_min for item in self.tow_subphases)
                if abs(total - self.duration_min) > 1e-9:
                    raise ValueError("tow subphase durations must sum to route duration")

    def resolved_tow_subphases(self) -> tuple[TowSubphaseSpec, ...]:
        """Return the explicit chain, preserving aggregate P0 routes compatibly."""

        if self.motion_mode is MotionMode.TAXI_FORWARD:
            return ()
        if self.tow_subphases:
            return self.tow_subphases
        assert self.vehicle_start_location_id is not None
        return (
            TowSubphaseSpec(
                TowSubphase.EMPTY_APPROACH,
                0.0,
                self.vehicle_start_location_id,
                self.origin_id,
            ),
            TowSubphaseSpec(
                TowSubphase.ATTACH,
                0.0,
                self.origin_id,
                self.origin_id,
            ),
            TowSubphaseSpec(
                TowSubphase.TOW,
                self.duration_min,
                self.origin_id,
                self.destination_id,
            ),
            TowSubphaseSpec(
                TowSubphase.DETACH,
                0.0,
                self.destination_id,
                self.destination_id,
            ),
        )


@dataclass(frozen=True)
class FourStageConfig(ContractRecord):
    """Episode-level semantics shared by environment, trainer and audit."""

    CONTRACT: ClassVar[str] = FOUR_STAGE_CONFIG_CONTRACT

    scenario_identity: str
    recovery_order: tuple[str, ...]
    launch_order: tuple[str, ...]
    arrival: ArrivalConfig
    prelaunch_launch_mode: PrelaunchLaunchMode
    max_time_min: float
    failure_penalty: float
    allow_recovery_state_changes: bool = True
    recovery_allowed_state_changes: tuple[StateChangeType, ...] = (
        StateChangeType.FOLD,
        StateChangeType.SHUTDOWN,
    )
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier("scenario_identity", self.scenario_identity)
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported four-stage schema version {self.schema_version}"
            )
        if not self.recovery_order:
            raise ValueError("recovery_order cannot be empty")
        if len(set(self.recovery_order)) != len(self.recovery_order):
            raise ValueError("recovery_order contains duplicates")
        if len(set(self.launch_order)) != len(self.launch_order):
            raise ValueError("launch_order contains duplicates")
        if set(self.recovery_order) != set(self.launch_order):
            raise ValueError("recovery and launch orders must contain the same aircraft")
        for aircraft_id in self.recovery_order:
            _require_identifier("aircraft id", aircraft_id)
        _require_finite_nonnegative("max_time_min", self.max_time_min)
        _require_finite_nonnegative("failure_penalty", self.failure_penalty)
        if self.max_time_min <= 0.0:
            raise ValueError("max_time_min must be positive")
        if self.failure_penalty <= self.max_time_min:
            raise ValueError("failure_penalty must be greater than max_time_min")
        aircraft_count = len(self.recovery_order)
        if self.arrival.mode is ArrivalMode.FIXED:
            fixed_ids = tuple(item[0] for item in self.arrival.fixed_times_min)
            if fixed_ids != self.recovery_order:
                raise ValueError(
                    "fixed arrivals must follow and cover the recovery order"
                )
            if self.arrival.fixed_times_min[0][1] != 0.0:
                raise ValueError("the first fixed recovery must start at time zero")
        elif len(self.arrival.minimum_intervals_min) != aircraft_count - 1:
            raise ValueError(
                "minimum_intervals_min must contain one gap between adjacent aircraft"
            )
        if len(self.recovery_allowed_state_changes) != len(
            set(self.recovery_allowed_state_changes)
        ):
            raise ValueError("recovery_allowed_state_changes contains duplicates")

    @property
    def stage_relation_mode(self) -> StageRelationMode:
        return self.prelaunch_launch_mode


@dataclass(frozen=True)
class FourStageScenario(ContractRecord):
    """Self-contained input for the four-stage event environment.

    ``physical_model`` is opt-in.  Its absence preserves the P0/P1
    prevalidated-route semantics; when present, every movement duration and
    trajectory must come from the P2 physical candidate layer.
    """

    CONTRACT: ClassVar[str] = FOUR_STAGE_SCENARIO_CONTRACT

    config: FourStageConfig
    aircraft: tuple[AircraftSpec, ...]
    sites: tuple[SiteSpec, ...]
    resources: tuple[ResourceSpec, ...] = ()
    vehicles: tuple[VehicleSpec, ...] = ()
    operations: tuple[OperationSpec, ...] = ()
    routes: tuple[RouteSpec, ...] = ()
    taxi_kinematics: MotionKinematicsSpec = field(
        default_factory=MotionKinematicsSpec
    )
    physical_model: "PhysicalPlanningSpec | None" = None
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported four-stage scenario schema version")
        if self.taxi_kinematics.allow_reverse:
            raise ValueError("autonomous taxi kinematics must be forward-only")
        if self.physical_model is not None:
            from .four_stage_physics import validate_physical_scenario

            validate_physical_scenario(self)
        def require_unique(name: str, values: tuple[str, ...]) -> None:
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contains duplicate identifiers")

        aircraft_ids = tuple(item.aircraft_id for item in self.aircraft)
        site_ids = tuple(item.site_id for item in self.sites)
        resource_ids = tuple(item.resource_id for item in self.resources)
        vehicle_ids = tuple(item.vehicle_id for item in self.vehicles)
        operation_ids = tuple(item.operation_id for item in self.operations)
        route_ids = tuple(item.route_id for item in self.routes)
        require_unique("aircraft", aircraft_ids)
        require_unique("sites", site_ids)
        require_unique("resources", resource_ids)
        require_unique("vehicles", vehicle_ids)
        require_unique("operations", operation_ids)
        require_unique("routes", route_ids)
        if aircraft_ids != self.config.recovery_order:
            raise ValueError("aircraft specs must follow the configured recovery order")
        known_aircraft = set(aircraft_ids)
        known_sites = set(site_ids)
        known_resources = set(resource_ids)
        known_vehicles = set(vehicle_ids)
        operation_by_id = {item.operation_id: item for item in self.operations}
        operation_owners: dict[str, tuple[str, Stage]] = {}
        for aircraft in self.aircraft:
            for stage, identifiers in (
                (Stage.RECOVERY, aircraft.recovery_operation_ids),
                (Stage.SUPPORT, aircraft.support_operation_ids),
                (Stage.PRELAUNCH, aircraft.prelaunch_operation_ids),
            ):
                for operation_id in identifiers:
                    if operation_id in operation_owners:
                        raise ValueError(
                            f"operation {operation_id!r} belongs to multiple aircraft lists"
                        )
                    operation_owners[operation_id] = (aircraft.aircraft_id, stage)
        if set(operation_owners) != set(operation_ids):
            missing = set(operation_ids) - set(operation_owners)
            extra = set(operation_owners) - set(operation_ids)
            raise ValueError(
                "aircraft operation lists must cover scenario operations exactly; "
                f"missing={sorted(missing)!r}, unknown={sorted(extra)!r}"
            )
        for operation in self.operations:
            if operation.aircraft_id not in known_aircraft:
                raise ValueError(f"unknown operation aircraft {operation.aircraft_id!r}")
            owner = operation_owners[operation.operation_id]
            if owner != (operation.aircraft_id, operation.stage):
                raise ValueError(
                    f"operation {operation.operation_id!r} owner or stage list mismatch"
                )
            if not set(operation.eligible_site_ids) <= known_sites:
                raise ValueError(f"operation {operation.operation_id!r} has unknown sites")
            if not set(operation.resource_ids) <= known_resources:
                raise ValueError(
                    f"operation {operation.operation_id!r} has unknown resources"
                )
            references = set(operation.predecessor_ids) | set(
                operation.mutex_operation_ids
            )
            if not references <= set(operation_ids):
                raise ValueError(
                    f"operation {operation.operation_id!r} references unknown operations"
                )
            skipped_predecessors = {
                predecessor
                for predecessor in operation.predecessor_ids
                if operation_by_id[predecessor].input_state is TaskInputState.SKIPPED
            }
            if (
                operation.input_state is TaskInputState.PENDING
                and skipped_predecessors
            ):
                raise ValueError(
                    f"pending operation {operation.operation_id!r} depends on skipped "
                    f"operations {sorted(skipped_predecessors)!r}"
                )
            for other_id in operation.mutex_operation_ids:
                if operation.operation_id not in operation_by_id[
                    other_id
                ].mutex_operation_ids:
                    raise ValueError(
                        f"mutex relation {operation.operation_id!r}/{other_id!r} "
                        "must be symmetric"
                    )
            if (
                operation.stage is Stage.RECOVERY
                and (
                    not self.config.allow_recovery_state_changes
                    or operation.state_change
                    not in self.config.recovery_allowed_state_changes
                )
            ):
                raise ValueError(
                    f"recovery state change {operation.operation_id!r} is not allowed "
                    "by the stage activity matrix"
                )
        remaining = set(operation_ids)
        completed: set[str] = set()
        while remaining:
            ready = {
                operation_id
                for operation_id in remaining
                if set(operation_by_id[operation_id].predecessor_ids) <= completed
            }
            if not ready:
                raise ValueError("operation predecessor graph contains a cycle")
            completed.update(ready)
            remaining.difference_update(ready)
        resource_by_id = {item.resource_id: item for item in self.resources}
        for resource in self.resources:
            if not set(resource.site_ids) <= known_sites:
                raise ValueError(
                    f"resource {resource.resource_id!r} references unknown sites"
                )
        for operation in self.operations:
            for resource_id in operation.resource_ids:
                resource = resource_by_id[resource_id]
                if (
                    resource.kind is ResourceKind.FIXED
                    and operation.eligible_site_ids
                    and not set(operation.eligible_site_ids) & set(resource.site_ids)
                ):
                    raise ValueError(
                        f"operation {operation.operation_id!r} has no eligible site "
                        f"covered by fixed resource {resource_id!r}"
                    )
        for route in self.routes:
            allowed_endpoints = known_sites | {"RECOVERY_ENTRY", "LAUNCH_EXIT"}
            if route.origin_id not in allowed_endpoints:
                raise ValueError(f"route {route.route_id!r} has an unknown origin")
            if route.destination_id not in allowed_endpoints:
                raise ValueError(
                    f"route {route.route_id!r} has an unknown destination"
                )
            if route.vehicle_id is not None and route.vehicle_id not in known_vehicles:
                raise ValueError(f"route {route.route_id!r} has an unknown vehicle")
            if not set(route.compatible_aircraft_ids) <= known_aircraft:
                raise ValueError(
                    f"route {route.route_id!r} has unknown compatible aircraft"
                )
        for vehicle in self.vehicles:
            if not set(vehicle.compatible_aircraft_ids) <= known_aircraft:
                raise ValueError(
                    f"vehicle {vehicle.vehicle_id!r} has unknown compatible aircraft"
                )
        vehicle_by_id = {item.vehicle_id: item for item in self.vehicles}
        for route in self.routes:
            if route.vehicle_id is not None:
                vehicle = vehicle_by_id[route.vehicle_id]
                if vehicle.motion_mode is not route.motion_mode:
                    raise ValueError(
                        f"route {route.route_id!r} uses an incompatible vehicle type"
                    )


@dataclass(frozen=True)
class EpisodeEnd(ContractRecord):
    """Orthogonal true-terminal and external-truncation classification."""

    terminated: bool = False
    truncated: bool = False
    terminal_reason: TerminalReason = TerminalReason.NONE
    truncation_reason: TruncationReason = TruncationReason.NONE
    detail: str = ""

    def __post_init__(self) -> None:
        if self.terminated and self.truncated:
            raise ValueError("a transition cannot be terminated and truncated")
        if self.terminated:
            if self.terminal_reason in {
                TerminalReason.NONE,
                TerminalReason.EXTERNAL_TRUNCATION,
            }:
                raise ValueError("true termination requires a terminal reason")
            if self.truncation_reason is not TruncationReason.NONE:
                raise ValueError("true termination cannot carry a truncation reason")
        elif self.truncated:
            if self.truncation_reason is TruncationReason.NONE:
                raise ValueError("external truncation requires a truncation reason")
            if self.terminal_reason not in {
                TerminalReason.NONE,
                TerminalReason.EXTERNAL_TRUNCATION,
            }:
                raise ValueError("external truncation cannot carry a true terminal reason")
        elif (
            self.terminal_reason is not TerminalReason.NONE
            or self.truncation_reason is not TruncationReason.NONE
        ):
            raise ValueError("active episodes cannot carry an end reason")

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def bootstrap_allowed(self) -> bool:
        """Only an externally truncated continuation state bootstraps value."""

        return self.truncated and not self.terminated


@dataclass(frozen=True)
class StageGates(ContractRecord):
    all_recovered: bool
    second_stage_complete: bool
    prepared_aircraft_ids: tuple[str, ...]
    batch_launch_barrier_open: bool


@dataclass(frozen=True)
class AircraftSnapshot(ContractRecord):
    aircraft_id: str
    stage: AircraftStage
    location_id: str | None
    position_kind: str
    pose_xyh: tuple[float, float, float] | None
    wing_state: WingState
    engine_state: EngineState
    engine_warmed: bool
    active_activity_id: str | None
    active_activity_ids: tuple[str, ...] = ()
    recovery_completed_at_min: float | None = None
    second_stage_completed_at_min: float | None = None
    prelaunch_completed_at_min: float | None = None
    launch_completed_at_min: float | None = None


@dataclass(frozen=True)
class ActivitySnapshot(ContractRecord):
    activity_id: str
    action_type: ActionType
    state: ActivityState
    aircraft_id: str
    started_at_min: float | None
    finishes_at_min: float | None
    location_id: str | None = None
    task_id: str | None = None
    vehicle_id: str | None = None
    resource_ids: tuple[str, ...] = ()
    origin_id: str | None = None
    destination_id: str | None = None
    route_id: str | None = None
    trajectory_id: str | None = None
    trajectory_ids: tuple[str, ...] = ()
    movement_mode: MovementMode | None = None
    conflict_zone_ids: tuple[str, ...] = ()
    business_stage: Stage | None = None
    state_change: StateChangeType | None = None
    tow_subphase: TowSubphase | None = None
    physical_candidate_id: str | None = None
    planning_result_status: str | None = None
    generation_state_fingerprint: str | None = None
    execution_validation_id: str | None = None


@dataclass(frozen=True)
class TaskSnapshot(ContractRecord):
    task_id: str
    aircraft_id: str
    stage: FourStagePhase
    state: ActivityState
    input_state: TaskInputState
    required: bool
    duration_min: float
    predecessor_ids: tuple[str, ...] = ()
    mutex_operation_ids: tuple[str, ...] = ()
    resource_ids: tuple[str, ...] = ()
    state_change: StateChangeType | None = None
    site_id: str | None = None
    started_at_min: float | None = None
    finished_at_min: float | None = None
    completion_count: int = 0
    operation_type: str = "GENERIC"


@dataclass(frozen=True)
class SiteSnapshot(ContractRecord):
    site_id: str
    occupant_aircraft_id: str | None
    occupied_since_min: float | None
    reserved_until_min: float | None
    reserved_by_activity_id: str | None = None
    supported_stages: tuple[FourStagePhase, ...] = ()
    pose_xyh: tuple[float, float, float] | None = None
    site_kind: str = "FORMAL"
    successor_reachability: str = "NOT_APPLICABLE"


@dataclass(frozen=True)
class ResourceSnapshot(ContractRecord):
    resource_id: str
    resource_type: str
    occupied_by_activity_id: str | None
    occupied_by_activity_ids: tuple[str, ...]
    capacity: int
    kind: ResourceKind
    site_ids: tuple[str, ...]
    available_at_min: float


@dataclass(frozen=True)
class VehicleSnapshot(ContractRecord):
    vehicle_id: str
    vehicle_type: MovementMode
    location_id: str | None
    occupied_by_activity_id: str | None
    assigned_aircraft_id: str | None
    available_at_min: float
    current_subphase: TowSubphase | None = None
    subphase_started_at_min: float | None = None
    subphase_ends_at_min: float | None = None
    pose_xyh: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ActionBlockDiagnostic(ContractRecord):
    subject_kind: str
    subject_id: str
    aircraft_id: str | None
    reason: ActionBlockReason
    detail: str


@dataclass(frozen=True)
class ConflictZoneSnapshot(ContractRecord):
    conflict_zone_id: str
    occupied_by_activity_id: str | None
    available_at_min: float


@dataclass(frozen=True)
class FourStageEvent(ContractRecord):
    CONTRACT: ClassVar[str] = FOUR_STAGE_EVENT_CONTRACT

    event_id: str
    event_type: EventType
    time_min: float
    sequence: int
    aircraft_id: str | None = None
    activity_id: str | None = None
    action_id: str | None = None
    attributes: tuple[tuple[str, Any], ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier("event_id", self.event_id)
        _require_finite_nonnegative("event time", self.time_min)
        if self.sequence < 0:
            raise ValueError("event sequence must be non-negative")
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported event schema version")
        canonical_data(self.attributes)


@dataclass(frozen=True)
class ActionCandidate(ContractRecord):
    CONTRACT: ClassVar[str] = FOUR_STAGE_ACTION_CONTRACT

    action_id: str
    action_type: ActionType
    aircraft_id: str | None = None
    task_id: str | None = None
    target_location_id: str | None = None
    target_pose_xyh: tuple[float, float, float] | None = None
    movement_mode: MovementMode | None = None
    vehicle_id: str | None = None
    resource_ids: tuple[str, ...] = ()
    trajectory_id: str | None = None
    estimated_duration_min: float = 0.0
    earliest_start_min: float = 0.0
    physical_candidate_id: str | None = None
    planning_result_status: str | None = None
    generation_state_fingerprint: str | None = None
    execution_validation_id: str | None = None
    physical_trajectories: tuple["PhysicalTrajectory", ...] = ()
    physical_reservations: tuple["PhysicalReservation", ...] = ()
    attributes: tuple[tuple[str, Any], ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier("action_id", self.action_id)
        _require_finite_nonnegative(
            "estimated_duration_min", self.estimated_duration_min
        )
        _require_finite_nonnegative("earliest_start_min", self.earliest_start_min)
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported action schema version")
        if self.physical_candidate_id is not None:
            if self.planning_result_status != "SUCCESS":
                raise ValueError(
                    "physical action candidates require SUCCESS planning status"
                )
            if not self.physical_trajectories:
                raise ValueError(
                    "physical action candidates require authoritative trajectories"
                )
        if self.action_type is ActionType.ADVANCE:
            if any(
                value is not None
                for value in (
                    self.aircraft_id,
                    self.task_id,
                    self.target_location_id,
                    self.movement_mode,
                    self.vehicle_id,
                    self.trajectory_id,
                    self.target_pose_xyh,
                )
            ) or self.resource_ids or self.physical_trajectories or self.physical_reservations:
                raise ValueError("ADVANCE cannot bind aircraft, task or resources")
        else:
            if self.aircraft_id is None:
                raise ValueError(f"{self.action_type.value} requires an aircraft id")
            if self.action_type in {
                ActionType.RECOVER,
                ActionType.MOVE,
                ActionType.LAUNCH,
            }:
                if (
                    self.target_location_id is None
                    or self.movement_mode is None
                    or self.trajectory_id is None
                ):
                    raise ValueError(
                        f"{self.action_type.value} requires target, movement and trajectory"
                    )
                if self.task_id is not None:
                    raise ValueError(
                        f"{self.action_type.value} cannot carry a task id"
                    )
            elif self.action_type in {
                ActionType.START_TASK,
                ActionType.CHANGE_STATE,
            }:
                if self.task_id is None or self.target_location_id is None:
                    raise ValueError(
                        f"{self.action_type.value} requires task and execution location"
                    )
                if any(
                    value is not None
                    for value in (
                        self.movement_mode,
                        self.vehicle_id,
                        self.trajectory_id,
                        self.target_pose_xyh,
                    )
                ):
                    raise ValueError(
                        f"{self.action_type.value} cannot carry movement fields"
                    )
        canonical_data(self.attributes)


@dataclass(frozen=True)
class FourStageState(ContractRecord):
    CONTRACT: ClassVar[str] = FOUR_STAGE_STATE_CONTRACT

    scenario_identity: str
    time_min: float
    phase: FourStagePhase
    gates: StageGates
    recovery_index: int
    launch_index: int
    aircraft: tuple[AircraftSnapshot, ...]
    tasks: tuple[TaskSnapshot, ...]
    sites: tuple[SiteSnapshot, ...]
    resources: tuple[ResourceSnapshot, ...]
    vehicles: tuple[VehicleSnapshot, ...]
    conflict_zones: tuple[ConflictZoneSnapshot, ...]
    running_activities: tuple[ActivitySnapshot, ...]
    pending_events: tuple[FourStageEvent, ...]
    cumulative_reward: float
    first_recovery_start_min: float | None
    last_launch_completion_min: float | None
    end: EpisodeEnd
    decision_count: int = 0
    event_count: int = 0
    physical_state_revision: int = 0
    physical_trajectories: tuple["PhysicalTrajectory", ...] = ()
    physical_reservations: tuple["PhysicalReservation", ...] = ()
    candidate_generation_statistics: tuple[tuple[str, Any], ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_identifier("scenario_identity", self.scenario_identity)
        _require_finite_nonnegative("state time", self.time_min)
        if self.recovery_index < 0 or self.launch_index < 0:
            raise ValueError("sequence indices must be non-negative")
        if self.decision_count < 0 or self.event_count < 0:
            raise ValueError("decision and event counts must be non-negative")
        if self.physical_state_revision < 0:
            raise ValueError("physical_state_revision must be non-negative")
        if not isfinite(self.cumulative_reward):
            raise ValueError("cumulative_reward must be finite")
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported state schema version")


@dataclass(frozen=True)
class EnvironmentFrame(ContractRecord):
    CONTRACT: ClassVar[str] = FOUR_STAGE_FRAME_CONTRACT

    state: FourStageState
    candidate_actions: tuple[ActionCandidate, ...]
    complete_legal_action_count: int
    candidate_catalog_truncated: bool = False
    rejection_diagnostics: tuple[ActionBlockDiagnostic, ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.complete_legal_action_count < len(self.candidate_actions):
            raise ValueError("candidate catalogue cannot exceed the legal action count")
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported frame schema version")


@dataclass(frozen=True)
class FourStageStepResult(ContractRecord):
    CONTRACT: ClassVar[str] = FOUR_STAGE_STEP_CONTRACT

    frame: EnvironmentFrame
    reward: float
    elapsed_min: float
    end: EpisodeEnd
    attributes: tuple[tuple[str, Any], ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isfinite(self.reward):
            raise ValueError("reward must be finite")
        _require_finite_nonnegative("elapsed_min", self.elapsed_min)
        if self.end != self.frame.state.end:
            raise ValueError("step end state must match the frame state")
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported step schema version")
        canonical_data(self.attributes)

    @property
    def terminated(self) -> bool:
        return self.end.terminated

    @property
    def truncated(self) -> bool:
        return self.end.truncated

    @property
    def done(self) -> bool:
        return self.end.done

    @property
    def bootstrap_allowed(self) -> bool:
        return self.end.bootstrap_allowed

    @property
    def bootstrap_required(self) -> bool:
        return self.end.bootstrap_allowed

    def __iter__(self):
        """Gym-style compatibility: frame, reward, terminated, truncated, info."""

        yield self.frame
        yield self.reward
        yield self.terminated
        yield self.truncated
        yield dict(self.attributes)


@dataclass(frozen=True)
class EpisodeArtifact(ContractRecord):
    """Auditable output shared by deterministic and learned policies."""

    CONTRACT: ClassVar[str] = FOUR_STAGE_EPISODE_CONTRACT

    scenario_identity: str
    success: bool
    end: EpisodeEnd
    first_recovery_start_min: float | None
    last_launch_completion_min: float | None
    makespan_min: float | None
    cumulative_reward: float
    decision_count: int
    events: tuple[FourStageEvent, ...]
    actions: tuple[ActionCandidate, ...]
    final_state: FourStageState
    audit: tuple[tuple[str, Any], ...] = ()
    schema_version: int = FOUR_STAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.success != (self.end.terminal_reason is TerminalReason.SUCCESS):
            raise ValueError("success must agree with the terminal reason")
        if self.end != self.final_state.end:
            raise ValueError("episode and final-state end classifications differ")
        if self.decision_count < 0:
            raise ValueError("decision_count must be non-negative")
        if not isfinite(self.cumulative_reward):
            raise ValueError("cumulative_reward must be finite")
        if self.cumulative_reward != self.final_state.cumulative_reward:
            raise ValueError("episode reward must match the final state")
        if self.makespan_min is not None:
            _require_finite_nonnegative("makespan_min", self.makespan_min)
        if self.success:
            if (
                self.makespan_min is None
                or self.first_recovery_start_min is None
                or self.last_launch_completion_min is None
            ):
                raise ValueError("successful episodes require complete objective times")
            expected_makespan = (
                self.last_launch_completion_min - self.first_recovery_start_min
            )
            if abs(self.makespan_min - expected_makespan) > 1e-9:
                raise ValueError("makespan must equal last launch minus first recovery")
            if abs(self.cumulative_reward + self.makespan_min) > 1e-9:
                raise ValueError(
                    "successful cumulative reward must equal negative makespan"
                )
        if self.schema_version != FOUR_STAGE_SCHEMA_VERSION:
            raise ValueError("unsupported episode schema version")
        canonical_data(self.audit)


EventRecord = FourStageEvent
AircraftState = AircraftSnapshot
EnvironmentState = FourStageState
StepResult = FourStageStepResult
EpisodePlan = EpisodeArtifact


__all__ = [
    "FOUR_STAGE_SCHEMA_VERSION",
    "FOUR_STAGE_CONFIG_CONTRACT",
    "FOUR_STAGE_SCENARIO_CONTRACT",
    "FOUR_STAGE_STATE_CONTRACT",
    "FOUR_STAGE_ACTION_CONTRACT",
    "FOUR_STAGE_EVENT_CONTRACT",
    "FOUR_STAGE_FRAME_CONTRACT",
    "FOUR_STAGE_STEP_CONTRACT",
    "FOUR_STAGE_EPISODE_CONTRACT",
    "ArrivalMode",
    "StageRelationMode",
    "PrelaunchLaunchMode",
    "Stage",
    "FourStagePhase",
    "ActionType",
    "EventType",
    "TerminalReason",
    "TruncationReason",
    "AircraftStage",
    "ActivityState",
    "TaskInputState",
    "WingState",
    "EngineState",
    "StateChangeType",
    "MotionMode",
    "MovementMode",
    "ResourceKind",
    "TowSubphase",
    "ActionBlockReason",
    "MotionKinematicsSpec",
    "ArrivalConfig",
    "AircraftSpec",
    "SiteSpec",
    "ResourceSpec",
    "VehicleSpec",
    "OperationSpec",
    "TowSubphaseSpec",
    "RouteSpec",
    "FourStageConfig",
    "FourStageScenario",
    "EpisodeEnd",
    "StageGates",
    "AircraftSnapshot",
    "ActivitySnapshot",
    "TaskSnapshot",
    "SiteSnapshot",
    "ResourceSnapshot",
    "VehicleSnapshot",
    "ActionBlockDiagnostic",
    "ConflictZoneSnapshot",
    "FourStageEvent",
    "EventRecord",
    "ActionCandidate",
    "FourStageState",
    "AircraftState",
    "EnvironmentState",
    "EnvironmentFrame",
    "FourStageStepResult",
    "StepResult",
    "EpisodeArtifact",
    "EpisodePlan",
    "canonical_data",
    "canonical_json",
    "contract_fingerprint",
    "contract_envelope",
]
