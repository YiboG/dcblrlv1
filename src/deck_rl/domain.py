from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AircraftState(str, Enum):
    OFF_DECK = "off_deck"
    WAITING_TO_PARK = "waiting_to_park"
    PARKED = "parked"
    MOVING = "moving"
    LAUNCHED = "launched"


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"


class ActionKind(str, Enum):
    PARK = "park"
    START_TASK = "start_task"
    RELOCATE = "relocate"
    LAUNCH = "launch"
    ADVANCE = "advance"


class SiteRole(str, Enum):
    """Explicit role of a parking site, zone, corridor or entry point.

    Roles describe what an entity may be used for; they are configuration
    inputs rather than properties inferred from position.  A site that can be
    reached does not thereby become a legal recovery slot.
    """

    RECOVERY_SLOT = "recovery_slot"
    SUPPORT_SLOT = "support_slot"
    RELOCATION_TARGET = "relocation_target"
    LAUNCH_STAGING = "launch_staging"
    TOW_STAGING = "tow_staging"
    CORRIDOR = "corridor"
    RECOVERY_ENTRY = "recovery_entry"
    RUNWAY_ENTRY = "runway_entry"


class EventKind(str, Enum):
    RECOVERY_ARRIVAL = "recovery_arrival"
    MOVEMENT_DONE = "movement_done"
    TASK_DONE = "task_done"
    LAUNCH_DONE = "launch_done"


TASK_ORDER = ("fuel", "disarm", "arm", "ins")


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    heading_deg: float = 0.0


@dataclass(frozen=True)
class TimedPose:
    """One continuous kinematic trajectory sample in simulation minutes."""

    x: float
    y: float
    heading_deg: float
    time_min: float


@dataclass(frozen=True)
class AircraftType:
    name: str
    length_m: float
    width_m: float
    # Optional source-authored silhouette relative to the source pose origin.
    # Empty preserves the legacy rectangle-only aircraft contract.
    outline_points_m: tuple[tuple[float, float], ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )
    wheelbase_m: float = field(
        default=0.0,
        metadata={"contract_omit_if_empty": True},
    )

    @property
    def clearance_radius_m(self) -> float:
        return 0.5 * (self.length_m**2 + self.width_m**2) ** 0.5


@dataclass(frozen=True)
class ParkingSite:
    id: str
    zone: str
    pose: Pose
    source: str = "anchor"


@dataclass(frozen=True)
class Runway:
    id: str
    # Reference launch point from the source document; treated as runway exit.
    pose: Pose
    entry_pose: Pose
    kind: str
    launch_duration_min: float
    width_m: float
    area_polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class AircraftDefinition:
    id: str
    type_name: str
    recovery_order: int | None
    launch_required: bool
    movable: bool
    fixed: bool
    initial_site: str | None
    initial_pose: Pose | None
    tasks: tuple[str, ...]
    # Aircraft-specific support attributes.  They are explicit scenario inputs,
    # rather than hidden type defaults, because the legacy model varies fuel
    # load and weapon package independently of airframe type.
    fuel_tons: float = 0.0
    weapon_type: str = "A"
    # Recovered aircraft normally require one transport task after fuel and
    # weapon work.  Initial-deck aircraft can opt out when already staged.
    relocation_required: bool = False


@dataclass
class AircraftRuntime:
    definition: AircraftDefinition
    state: AircraftState
    pose: Pose | None = None
    site_id: str | None = None
    recovered_at: float | None = None
    relocated_at: float | None = None
    launched_at: float | None = None
    active_tasks: set[str] = field(default_factory=set)
    movement_target: str | None = None


@dataclass
class TaskRuntime:
    aircraft_id: str
    task_type: str
    duration_min: float
    resource: str
    predecessors: tuple[str, ...]
    state: TaskState = TaskState.PENDING
    started_at: float | None = None
    finished_at: float | None = None


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    aircraft_id: str | None = None
    target_id: str | None = None
    # A sampled site identifies a physical coordinate.  Imported environments
    # may expose several admissible body headings at that same coordinate, so
    # the selected destination pose belongs to the action rather than to the
    # site.  Kept optional to preserve all V1 action labels/contracts.
    target_pose: Pose | None = field(
        default=None,
        metadata={"contract_omit_if_empty": True},
    )
    task_type: str | None = None
    path: tuple[Pose, ...] = ()
    duration_min: float = 0.0
    trajectory: tuple[TimedPose, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )

    @property
    def label(self) -> str:
        parts = [self.kind.value]
        if self.aircraft_id:
            parts.append(self.aircraft_id)
        if self.task_type:
            parts.append(self.task_type)
        if self.target_id:
            parts.append(self.target_id)
        if self.target_pose is not None:
            heading = self.target_pose.heading_deg % 360.0
            parts.append(f"heading={heading:g}")
        return ":".join(parts)


@dataclass(order=True)
class Event:
    time: float
    sequence: int
    kind: EventKind = field(compare=False)
    aircraft_id: str = field(compare=False)
    payload: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class MovementReservation:
    aircraft_id: str
    start_time: float
    end_time: float
    path: tuple[Pose, ...]
    clearance_m: float
    purpose: str
    trajectory: tuple[TimedPose, ...] = field(
        default_factory=tuple,
        metadata={"contract_omit_if_empty": True},
    )


@dataclass
class ScheduleRecord:
    aircraft_id: str
    operation: str
    start_min: float
    end_min: float
    origin: tuple[float, float] | None = None
    destination: tuple[float, float] | None = None
    resource: str | None = None
    target: str | None = None
    path: tuple[Pose, ...] = ()
    trajectory: tuple[TimedPose, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        result = {
            "aircraft_id": self.aircraft_id,
            "operation": self.operation,
            "start_min": round(self.start_min, 4),
            "end_min": round(self.end_min, 4),
            "origin": self.origin,
            "destination": self.destination,
            "resource": self.resource,
            "target": self.target,
            "path": [
                [round(pose.x, 4), round(pose.y, 4), round(pose.heading_deg, 4)]
                for pose in self.path
            ],
        }
        if self.trajectory:
            result["trajectory"] = [
                [
                    round(pose.x, 4),
                    round(pose.y, 4),
                    round(pose.heading_deg, 4),
                    round(pose.time_min, 4),
                ]
                for pose in self.trajectory
            ]
        return result
