"""Continuous physical candidates for the four-stage environment.

P1 route identifiers and fixed durations remain compatibility inputs.  A P2
candidate is executable only when this module returns a structured result with
replayable absolute-time trajectories.  Routing internals use metres, seconds
and radians; the four-stage clock uses minutes, so conversions are explicit.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
from hashlib import sha256
import json
import math
import time
from typing import Any, Iterable, Mapping, Sequence

from shapely.geometry import Point, Polygon

from ..route.motion import MotionPath, RoutePose, Segment, curve_candidates
from ..route.planner import SearchOptions, search_path
from ..route.scene import CollisionChecker, SceneObstacle
from ..route.trajectory import TrajectoryLimitError, sample_trajectory


EPS = 1e-9


class PlanningStatus(str, Enum):
    SUCCESS = "SUCCESS"
    NO_PATH = "NO_PATH"
    PROVEN_INFEASIBLE = "PROVEN_INFEASIBLE"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


class ReachabilityStatus(str, Enum):
    SUCCESS = "SUCCESS"
    UNKNOWN = "UNKNOWN"
    PROVEN_INFEASIBLE = "PROVEN_INFEASIBLE"


class CertificationMethod(str, Enum):
    CONSERVATIVE_SWEEP = "CONSERVATIVE_SWEEP"
    SAMPLED_ONLY = "SAMPLED_ONLY"
    STATIONARY = "STATIONARY"


class ProtectionType(str, Enum):
    MOTION = "MOTION"
    ENGINE_REAR_20M = "ENGINE_REAR_20M"
    WING_TRANSITION_ENVELOPE = "WING_TRANSITION_ENVELOPE"
    CONFLICT_ZONE = "CONFLICT_ZONE"


def _canonical(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _canonical(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=_canonical_json)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(_canonical(value), ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))


def physical_fingerprint(value: Any) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


class _Record:
    def as_dict(self) -> dict[str, Any]:
        result = _canonical(self)
        assert isinstance(result, dict)
        return result

    def fingerprint(self) -> str:
        return physical_fingerprint(self)


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: float) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(name: str, value: float) -> float:
    result = _finite(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _identifier(name: str, value: str) -> str:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed identifier")
    return value


def _polygon(name: str, points: Sequence[tuple[float, float]]) -> Polygon:
    if len(points) < 3 or not all(
        math.isfinite(float(axis)) for point in points for axis in point
    ):
        raise ValueError(f"{name} must have at least three finite points")
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0.0:
        raise ValueError(f"{name} must be a valid non-empty polygon")
    return polygon


@dataclass(frozen=True)
class PhysicalPose(_Record):
    """Metre/radian pose about the declared local reference point."""

    x_m: float
    y_m: float
    heading_rad: float

    def __post_init__(self) -> None:
        _finite("pose x", self.x_m)
        _finite("pose y", self.y_m)
        _finite("pose heading", self.heading_rad)
        object.__setattr__(self, "heading_rad", math.atan2(
            math.sin(self.heading_rad), math.cos(self.heading_rad)
        ))

    @classmethod
    def from_xyh_deg(cls, pose: tuple[float, float, float]) -> "PhysicalPose":
        return cls(float(pose[0]), float(pose[1]), math.radians(float(pose[2])))

    def as_xyh_deg(self) -> tuple[float, float, float]:
        return self.x_m, self.y_m, math.degrees(self.heading_rad) % 360.0

    def route_pose(self) -> RoutePose:
        return RoutePose(self.x_m, self.y_m, self.heading_rad)


@dataclass(frozen=True)
class RigidBodySpec(_Record):
    entity_id: str
    outline_xy_m: tuple[tuple[float, float], ...]
    reference_point: str = "DECLARED_LOCAL_ORIGIN"
    approximation: str = "DECLARED_RIGID_BODY"
    folded_outline_xy_m: tuple[tuple[float, float], ...] | None = None
    unfolded_outline_xy_m: tuple[tuple[float, float], ...] | None = None
    transition_outline_xy_m: tuple[tuple[float, float], ...] | None = None
    require_reference_inside: bool = True

    def __post_init__(self) -> None:
        _identifier("body entity_id", self.entity_id)
        _identifier("body reference_point", self.reference_point)
        _identifier("body approximation", self.approximation)
        polygon = _polygon("body outline", self.outline_xy_m)
        if self.require_reference_inside and not polygon.covers(Point(0.0, 0.0)):
            raise ValueError("body outline must cover its reference point")
        for name, outline in (("folded", self.folded_outline_xy_m),
                              ("unfolded", self.unfolded_outline_xy_m),
                              ("transition", self.transition_outline_xy_m)):
            if (self.require_reference_inside and outline is not None
                    and not _polygon(f"{name} body outline", outline).covers(Point(0, 0))):
                raise ValueError(f"{name} outline must cover the reference point")

    def outline_for(self, wing_state: str) -> tuple[tuple[float, float], ...]:
        key = wing_state.upper()
        if key == "FOLDED" and self.folded_outline_xy_m is not None:
            return self.folded_outline_xy_m
        if key == "UNFOLDED" and self.unfolded_outline_xy_m is not None:
            return self.unfolded_outline_xy_m
        if key in {"FOLDING", "UNFOLDING", "TRANSITION"}:
            if self.transition_outline_xy_m is not None:
                return self.transition_outline_xy_m
            folded = self.folded_outline_xy_m or self.outline_xy_m
            unfolded = self.unfolded_outline_xy_m or self.outline_xy_m
            hull = Polygon(folded).union(Polygon(unfolded)).convex_hull
            return tuple((float(x), float(y)) for x, y in list(hull.exterior.coords)[:-1])
        return self.outline_xy_m

    def for_wing(self, wing_state: str) -> "RigidBodySpec":
        return RigidBodySpec(self.entity_id, self.outline_for(wing_state),
                             self.reference_point, self.approximation,
                             self.folded_outline_xy_m,
                             self.unfolded_outline_xy_m,
                             self.transition_outline_xy_m,
                             require_reference_inside=self.require_reference_inside)

    @property
    def radius_m(self) -> float:
        outlines = [self.outline_xy_m]
        outlines.extend(item for item in (self.folded_outline_xy_m,
                                           self.unfolded_outline_xy_m,
                                           self.transition_outline_xy_m) if item is not None)
        return max(math.hypot(x, y) for outline in outlines for x, y in outline)


@dataclass(frozen=True)
class StaticObstacleSpec(_Record):
    obstacle_id: str
    polygon_xy_m: tuple[tuple[float, float], ...]
    check_engine_rear: bool = True

    def __post_init__(self) -> None:
        _identifier("obstacle_id", self.obstacle_id)
        _polygon("static obstacle", self.polygon_xy_m)


@dataclass(frozen=True)
class LocationPose(_Record):
    location_id: str
    pose: PhysicalPose

    def __post_init__(self) -> None:
        _identifier("location_id", self.location_id)


@dataclass(frozen=True)
class KinematicProfile(_Record):
    profile_id: str
    minimum_speed_mps: float
    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    minimum_turn_radius_m: float
    allow_reverse: bool
    sample_period_s: float = 0.25
    max_frames: int = 200_000

    def __post_init__(self) -> None:
        _identifier("profile_id", self.profile_id)
        _nonnegative("minimum_speed_mps", self.minimum_speed_mps)
        _positive("maximum_speed_mps", self.maximum_speed_mps)
        _positive("maximum_acceleration_mps2", self.maximum_acceleration_mps2)
        _positive("minimum_turn_radius_m", self.minimum_turn_radius_m)
        _positive("sample_period_s", self.sample_period_s)
        if self.minimum_speed_mps > self.maximum_speed_mps:
            raise ValueError("minimum speed cannot exceed maximum speed")
        if (
            isinstance(self.max_frames, bool)
            or not isinstance(self.max_frames, int)
            or self.max_frames < 2
        ):
            raise ValueError("max_frames must be an integer of at least two")


@dataclass(frozen=True)
class PhysicalPlanningSpec(_Record):
    """Immutable model attached as ``FourStageScenario.physical_model``."""

    model_id: str
    deck_polygon_xy_m: tuple[tuple[float, float], ...]
    aircraft_bodies: tuple[RigidBodySpec, ...]
    location_poses: tuple[LocationPose, ...]
    kinematic_profiles: tuple[KinematicProfile, ...]
    mode_profile_ids: tuple[tuple[str, str], ...]
    recovery_entry_pose: PhysicalPose
    launch_exit_pose: PhysicalPose
    vehicle_clear_location_ids: tuple[tuple[str, str], ...] = ()
    static_obstacles: tuple[StaticObstacleSpec, ...] = ()
    vehicle_bodies: tuple[RigidBodySpec, ...] = ()
    free_recovery_regions: tuple[tuple[tuple[float, float], ...], ...] = ()
    reserved_regions: tuple[tuple[tuple[float, float], ...], ...] = ()
    clearance_m: float = 0.0
    rear_clearance_m: float = 20.0
    conflict_zone_size_m: float = 5.0
    fixed_site_only_threshold: int = 12
    free_sample_count: int = 96
    free_heading_count: int = 12
    free_policy_candidate_limit: int = 16
    paths_per_goal: int = 3
    planner_time_limit_s: float = 2.0
    planner_max_expansions: int = 20_000
    planner_resolution_m: float = 1.0
    planner_heading_resolution_rad: float = math.pi / 18.0
    planner_primitive_length_m: float = 2.0
    certification_tolerance_m: float = 1e-4
    schema_version: int = 1

    def __post_init__(self) -> None:
        _identifier("physical model_id", self.model_id)
        _polygon("deck polygon", self.deck_polygon_xy_m)
        for name, values in (
            ("aircraft bodies", tuple(item.entity_id for item in self.aircraft_bodies)),
            ("vehicle bodies", tuple(item.entity_id for item in self.vehicle_bodies)),
            ("locations", tuple(item.location_id for item in self.location_poses)),
            ("profiles", tuple(item.profile_id for item in self.kinematic_profiles)),
            ("motion modes", tuple(item[0] for item in self.mode_profile_ids)),
            (
                "vehicle clear mappings",
                tuple(item[0] for item in self.vehicle_clear_location_ids),
            ),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contain duplicate identifiers")
        profiles = {item.profile_id for item in self.kinematic_profiles}
        if not profiles or any(pid not in profiles for _mode, pid in self.mode_profile_ids):
            raise ValueError("mode_profile_ids must reference known profiles")
        location_ids = {item.location_id for item in self.location_poses}
        if any(
            location_id not in location_ids
            for _vehicle_id, location_id in self.vehicle_clear_location_ids
        ):
            raise ValueError(
                "vehicle clear mappings must reference known locations"
            )
        for index, region in enumerate(self.free_recovery_regions):
            _polygon(f"free recovery region {index}", region)
        for index, region in enumerate(self.reserved_regions):
            _polygon(f"reserved region {index}", region)
        _nonnegative("clearance_m", self.clearance_m)
        _positive("rear_clearance_m", self.rear_clearance_m)
        _positive("conflict_zone_size_m", self.conflict_zone_size_m)
        _nonnegative("planner_time_limit_s", self.planner_time_limit_s)
        for name in ("planner_resolution_m", "planner_heading_resolution_rad",
                     "planner_primitive_length_m", "certification_tolerance_m"):
            _positive(name, getattr(self, name))
        for name in ("fixed_site_only_threshold", "free_sample_count",
                     "free_heading_count", "free_policy_candidate_limit",
                     "paths_per_goal", "planner_max_expansions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.fixed_site_only_threshold != 12:
            raise ValueError(
                "fixed_site_only_threshold is the contractual hard threshold 12"
            )
        if self.schema_version != 1:
            raise ValueError("unsupported physical planning schema version")

    def aircraft_body(self, aircraft_id: str, wing_state: str | None = None) -> RigidBodySpec:
        body = next(item for item in self.aircraft_bodies if item.entity_id == aircraft_id)
        return body if wing_state is None else body.for_wing(wing_state)

    def vehicle_body(self, vehicle_id: str) -> RigidBodySpec:
        return next(item for item in self.vehicle_bodies if item.entity_id == vehicle_id)

    def location_pose(self, location_id: str) -> PhysicalPose:
        return next(item.pose for item in self.location_poses if item.location_id == location_id)

    def profile(self, profile_id: str) -> KinematicProfile:
        return next(item for item in self.kinematic_profiles if item.profile_id == profile_id)

    def profile_for_mode(self, mode: str) -> KinematicProfile:
        mapping = dict(self.mode_profile_ids)
        profile_id = mapping.get(mode)
        if profile_id is None and mode in {"RECOVER", "LAUNCH"}:
            profile_id = mapping.get("TAXI_FORWARD")
        if profile_id is None:
            raise KeyError(mode)
        return self.profile(profile_id)

    def clear_location_for_vehicle(self, vehicle_id: str) -> LocationPose:
        location_id = dict(self.vehicle_clear_location_ids)[vehicle_id]
        return next(
            item for item in self.location_poses if item.location_id == location_id
        )


@dataclass(frozen=True)
class TrajectorySegment(_Record):
    signed_length_m: float
    curvature_per_m: float

    def __post_init__(self) -> None:
        _finite("segment length", self.signed_length_m)
        _finite("segment curvature", self.curvature_per_m)


@dataclass(frozen=True)
class TimedPose(_Record):
    time_min: float
    x_m: float
    y_m: float
    heading_rad: float
    speed_mps: float
    direction: int
    distance_m: float

    def __post_init__(self) -> None:
        for name in ("time_min", "x_m", "y_m", "heading_rad", "speed_mps", "distance_m"):
            _finite(name, getattr(self, name))
        if self.speed_mps < 0.0 or self.distance_m < 0.0:
            raise ValueError("trajectory speed and distance must be non-negative")
        if self.direction not in {0, 1}:
            raise ValueError("direction must be 0 (forward) or 1 (reverse)")

    @property
    def pose(self) -> PhysicalPose:
        return PhysicalPose(self.x_m, self.y_m, self.heading_rad)


@dataclass(frozen=True)
class PhysicalTrajectory(_Record):
    trajectory_id: str
    entity_id: str
    entity_kind: str
    start_min: float
    end_min: float
    motion_mode: str
    kinematic_profile_id: str
    wing_state: str
    engine_state: str
    reference_point: str
    segments: tuple[TrajectorySegment, ...]
    timed_poses: tuple[TimedPose, ...]
    path_length_m: float
    minimum_clearance_m: float
    certification_method: CertificationMethod
    certification_tolerance_m: float
    sample_period_s: float
    approximation: str = "NONE"

    def __post_init__(self) -> None:
        for name, value in (("trajectory_id", self.trajectory_id),
                            ("entity_id", self.entity_id),
                            ("entity_kind", self.entity_kind),
                            ("motion_mode", self.motion_mode),
                            ("kinematic_profile_id", self.kinematic_profile_id),
                            ("reference_point", self.reference_point),
                            ("approximation", self.approximation)):
            _identifier(name, value)
        _nonnegative("path_length_m", self.path_length_m)
        _nonnegative("minimum_clearance_m", self.minimum_clearance_m)
        _positive("certification_tolerance_m", self.certification_tolerance_m)
        _positive("sample_period_s", self.sample_period_s)
        if self.end_min < self.start_min - EPS or not self.timed_poses:
            raise ValueError("trajectory interval/evidence is invalid")
        if abs(self.timed_poses[0].time_min-self.start_min) > EPS or abs(
            self.timed_poses[-1].time_min-self.end_min
        ) > EPS:
            raise ValueError("trajectory endpoint times disagree with timed poses")
        if any(a.time_min >= b.time_min-EPS for a, b in zip(self.timed_poses, self.timed_poses[1:])):
            raise ValueError("trajectory times must strictly increase")
        if abs(self.timed_poses[-1].distance_m-self.path_length_m) > 1e-6:
            raise ValueError("final distance disagrees with path length")

    @property
    def start_pose(self) -> PhysicalPose:
        return self.timed_poses[0].pose

    @property
    def end_pose(self) -> PhysicalPose:
        return self.timed_poses[-1].pose

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PhysicalTrajectory":
        return cls(
            trajectory_id=str(raw["trajectory_id"]), entity_id=str(raw["entity_id"]),
            entity_kind=str(raw["entity_kind"]), start_min=float(raw["start_min"]),
            end_min=float(raw["end_min"]), motion_mode=str(raw["motion_mode"]),
            kinematic_profile_id=str(raw["kinematic_profile_id"]),
            wing_state=str(raw["wing_state"]), engine_state=str(raw["engine_state"]),
            reference_point=str(raw["reference_point"]),
            segments=tuple(TrajectorySegment(float(item["signed_length_m"]),
                                               float(item["curvature_per_m"]))
                           for item in raw.get("segments", ())),
            timed_poses=tuple(TimedPose(float(item["time_min"]), float(item["x_m"]),
                                       float(item["y_m"]), float(item["heading_rad"]),
                                       float(item["speed_mps"]), int(item["direction"]),
                                       float(item["distance_m"]))
                              for item in raw["timed_poses"]),
            path_length_m=float(raw["path_length_m"]),
            minimum_clearance_m=float(raw["minimum_clearance_m"]),
            certification_method=CertificationMethod(raw["certification_method"]),
            certification_tolerance_m=float(raw["certification_tolerance_m"]),
            sample_period_s=float(raw["sample_period_s"]),
            approximation=str(raw.get("approximation", "NONE")),
        )


@dataclass(frozen=True)
class PhysicalReservation(_Record):
    reservation_id: str
    entity_ids: tuple[str, ...]
    protection_type: ProtectionType
    start_min: float
    end_min: float
    conflict_zone_ids: tuple[str, ...]
    trajectory_ids: tuple[str, ...]
    next_release_min: float

    def __post_init__(self) -> None:
        _identifier("reservation_id", self.reservation_id)
        if not self.entity_ids:
            raise ValueError("reservation must bind an entity")
        if self.end_min < self.start_min-EPS or abs(self.next_release_min-self.end_min) > EPS:
            raise ValueError("reservation interval/release is inconsistent")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PhysicalReservation":
        return cls(
            str(raw["reservation_id"]), tuple(str(item) for item in raw["entity_ids"]),
            ProtectionType(raw["protection_type"]), float(raw["start_min"]),
            float(raw["end_min"]), tuple(str(item) for item in raw["conflict_zone_ids"]),
            tuple(str(item) for item in raw["trajectory_ids"]),
            float(raw["next_release_min"]),
        )


@dataclass(frozen=True)
class DynamicOccupancy(_Record):
    occupancy_id: str
    body: RigidBodySpec
    trajectory: PhysicalTrajectory
    protection_type: ProtectionType = ProtectionType.MOTION
    clearance_m: float = 0.0

    def __post_init__(self) -> None:
        _identifier("occupancy_id", self.occupancy_id)
        _nonnegative("occupancy clearance", self.clearance_m)


@dataclass(frozen=True)
class StationaryOccupancy(_Record):
    occupancy_id: str
    body: RigidBodySpec
    pose: PhysicalPose
    protection_type: ProtectionType = ProtectionType.MOTION

    def __post_init__(self) -> None:
        _identifier("occupancy_id", self.occupancy_id)


@dataclass(frozen=True)
class PlannerStatistics(_Record):
    wall_clock_s: float = 0.0
    expanded_nodes: int = 0
    cache_hit: bool = False
    timed_out: bool = False
    static_candidates_considered: int = 0
    static_candidates_valid: int = 0
    dynamic_rechecks: int = 0
    certification_method: CertificationMethod = CertificationMethod.CONSERVATIVE_SWEEP


@dataclass(frozen=True)
class TowPhaseEvidence(_Record):
    phase: str
    start_min: float
    end_min: float
    origin_pose: PhysicalPose
    destination_pose: PhysicalPose
    trajectory_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanningResult(_Record):
    status: PlanningStatus
    request_id: str
    reason: str
    candidate_id: str | None
    state_revision: int
    state_fingerprint: str
    validation_id: str | None = None
    trajectories: tuple[PhysicalTrajectory, ...] = ()
    reservations: tuple[PhysicalReservation, ...] = ()
    tow_phases: tuple[TowPhaseEvidence, ...] = ()
    duration_min: float | None = None
    path_length_m: float | None = None
    minimum_clearance_m: float | None = None
    kinematic_profile_ids: tuple[str, ...] = ()
    statistics: PlannerStatistics = field(default_factory=PlannerStatistics)

    def __post_init__(self) -> None:
        _identifier("request_id", self.request_id)
        if self.status is PlanningStatus.SUCCESS:
            if not self.candidate_id or not self.trajectories or self.duration_min is None:
                raise ValueError("successful result requires candidate, trajectory and duration")
        elif self.trajectories or self.reservations or self.tow_phases:
            raise ValueError("failed result cannot carry executable evidence")


@dataclass(frozen=True)
class PhysicalMoveRequest(_Record):
    request_id: str
    action_type: str
    aircraft_id: str
    movement_mode: str
    start_pose: PhysicalPose
    goal_pose: PhysicalPose
    start_time_min: float
    wing_state: str
    engine_state: str
    state_revision: int
    state_fingerprint: str
    kinematic_profile_id: str | None = None
    target_location_id: str | None = None
    route_id: str | None = None
    vehicle_id: str | None = None
    vehicle_start_pose: PhysicalPose | None = None
    vehicle_profile_id: str | None = None
    attach_duration_min: float = 0.0
    detach_duration_min: float = 0.0
    stationary_occupancies: tuple[StationaryOccupancy, ...] = ()
    dynamic_occupancies: tuple[DynamicOccupancy, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (("request_id", self.request_id), ("action_type", self.action_type),
                            ("aircraft_id", self.aircraft_id), ("movement_mode", self.movement_mode),
                            ("state_fingerprint", self.state_fingerprint)):
            _identifier(name, value)
        _nonnegative("start_time_min", self.start_time_min)
        _nonnegative("attach_duration_min", self.attach_duration_min)
        _nonnegative("detach_duration_min", self.detach_duration_min)
        if self.state_revision < 0:
            raise ValueError("state revision must be non-negative")
        towing = self.movement_mode.startswith("TOW_") and self.action_type != "VEHICLE_EMPTY"
        vehicle_motion = self.action_type == "VEHICLE_EMPTY"
        if (towing or vehicle_motion) and (
            self.vehicle_id is None or self.vehicle_start_pose is None
        ):
            raise ValueError("towing request requires vehicle identity and pose")
        if towing and (self.attach_duration_min <= EPS or self.detach_duration_min <= EPS):
            raise ValueError("physical towing requires positive attach and detach durations")
        if not towing and not vehicle_motion and self.vehicle_id is not None:
            raise ValueError("non-towing request cannot bind a vehicle")


@dataclass(frozen=True)
class FreePointCandidate(_Record):
    location_id: str
    pose: PhysicalPose
    initial_wing_state: str
    recovery_result: PlanningResult
    exit_reachability: ReachabilityStatus
    exit_reason: str
    nearest_support_location_id: str | None = None


@dataclass(frozen=True)
class CandidateGenerationStatistics(_Record):
    sampled: int
    geometrically_valid: int
    recovery_success: int
    full_legal_count: int
    policy_candidate_count: int
    truncated_count: int
    cache_hits: int
    planner_timeouts: int
    wall_clock_s: float
    rejection_counts: tuple[tuple[str, int], ...]
    coverage_bounds_xy_m: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class PhysicalCandidateBatch(_Record):
    full_legal_candidates: tuple[FreePointCandidate, ...]
    policy_candidates: tuple[FreePointCandidate, ...]
    statistics: CandidateGenerationStatistics


def planning_status_to_reachability(status: PlanningStatus) -> ReachabilityStatus:
    if status is PlanningStatus.SUCCESS:
        return ReachabilityStatus.SUCCESS
    if status is PlanningStatus.PROVEN_INFEASIBLE:
        return ReachabilityStatus.PROVEN_INFEASIBLE
    return ReachabilityStatus.UNKNOWN


def _path_from_trajectory(trajectory: PhysicalTrajectory) -> MotionPath:
    return MotionPath(
        trajectory.start_pose.route_pose(),
        tuple(Segment(item.signed_length_m, item.curvature_per_m)
              for item in trajectory.segments),
    )


def trajectory_pose_at(trajectory: PhysicalTrajectory, time_min: float) -> PhysicalPose:
    """Replay the analytic path using persisted absolute time/distance evidence."""

    if time_min <= trajectory.start_min + EPS:
        return trajectory.start_pose
    if time_min >= trajectory.end_min - EPS:
        return trajectory.end_pose
    times = [item.time_min for item in trajectory.timed_poses]
    right = min(len(times)-1, bisect_right(times, time_min))
    left = right-1
    a, b = trajectory.timed_poses[left], trajectory.timed_poses[right]
    ratio = (time_min-a.time_min)/(b.time_min-a.time_min)
    distance = a.distance_m + ratio*(b.distance_m-a.distance_m)
    if trajectory.segments:
        pose = _path_from_trajectory(trajectory).pose_at(distance)
        return PhysicalPose(pose.x, pose.y, pose.theta)
    angle = math.atan2(math.sin(b.heading_rad-a.heading_rad),
                       math.cos(b.heading_rad-a.heading_rad))
    return PhysicalPose(a.x_m+ratio*(b.x_m-a.x_m), a.y_m+ratio*(b.y_m-a.y_m),
                        a.heading_rad+ratio*angle)


def _transform_outline(outline: Sequence[tuple[float, float]], pose: PhysicalPose):
    cosine, sine = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
    return tuple((pose.x_m+x*cosine-y*sine, pose.y_m+x*sine+y*cosine)
                 for x, y in outline)


def body_polygon(body: RigidBodySpec, pose: PhysicalPose) -> Polygon:
    return Polygon(_transform_outline(body.outline_xy_m, pose))


def trajectory_body_polygon(trajectory: PhysicalTrajectory, body: RigidBodySpec,
                            time_min: float) -> Polygon:
    return body_polygon(body, trajectory_pose_at(trajectory, time_min))


def rear_protection_polygon(
    body: RigidBodySpec,
    pose: PhysicalPose,
    distance_m: float = 20.0,
    *,
    wing_state: str = "UNFOLDED",
) -> Polygon:
    """Tail-edge anchored, rotating rear zone using the declared body width."""

    _positive("rear protection distance", distance_m)
    min_x = Polygon(body.outline_for(wing_state)).bounds[0]
    _folded_min_x, min_y, _folded_max_x, max_y = Polygon(
        body.outline_for("FOLDED")
    ).bounds
    outline = ((min_x-distance_m, min_y), (min_x, min_y),
               (min_x, max_y), (min_x-distance_m, max_y))
    return Polygon(_transform_outline(outline, pose))


def rear_protection_body(
    body: RigidBodySpec,
    distance_m: float = 20.0,
    *,
    wing_state: str = "UNFOLDED",
) -> RigidBodySpec:
    _positive("rear protection distance", distance_m)
    min_x = Polygon(body.outline_for(wing_state)).bounds[0]
    _folded_min_x, min_y, _folded_max_x, max_y = Polygon(
        body.outline_for("FOLDED")
    ).bounds
    return RigidBodySpec(
        f"rear:{body.entity_id}",
        ((min_x-distance_m, min_y), (min_x, min_y),
         (min_x, max_y), (min_x-distance_m, max_y)),
        body.reference_point, "TAIL_EDGE_RECTANGLE",
        require_reference_inside=False,
    )


def _distance_at(trajectory: PhysicalTrajectory, value: float) -> float:
    points = trajectory.timed_poses
    if value <= points[0].time_min:
        return points[0].distance_m
    if value >= points[-1].time_min:
        return points[-1].distance_m
    times = [item.time_min for item in points]
    right = min(len(times)-1, bisect_right(times, value))
    left = right-1
    ratio = (value-points[left].time_min)/(points[right].time_min-points[left].time_min)
    return points[left].distance_m+ratio*(points[right].distance_m-points[left].distance_m)


def _movement_bound(trajectory: PhysicalTrajectory, body: RigidBodySpec,
                    start_min: float, end_min: float) -> float:
    distance = max(0.0, _distance_at(trajectory, end_min)-_distance_at(trajectory, start_min))
    curvature = max((abs(item.curvature_per_m) for item in trajectory.segments), default=0.0)
    return distance*(1.0+body.radius_m*curvature)


def trajectories_conflict(left: PhysicalTrajectory, left_body: RigidBodySpec,
                          right: PhysicalTrajectory, right_body: RigidBodySpec,
                          clearance_m: float = 0.0, *, tolerance_min: float = 1e-7,
                          max_depth: int = 28) -> tuple[bool, str]:
    """Conservatively prove separation over the common absolute-time interval."""

    _nonnegative("dynamic clearance", clearance_m)
    begin, finish = max(left.start_min, right.start_min), min(left.end_min, right.end_min)
    if finish <= begin+EPS:
        return False, "time intervals do not overlap"
    breakpoints = {begin, finish}
    breakpoints.update(item.time_min for item in left.timed_poses if begin < item.time_min < finish)
    breakpoints.update(item.time_min for item in right.timed_poses if begin < item.time_min < finish)
    ordered = sorted(breakpoints)
    pending = [(a, b, 0) for a, b in zip(ordered, ordered[1:])]
    while pending:
        start, end, depth = pending.pop()
        midpoint = 0.5*(start+end)
        separation = trajectory_body_polygon(left, left_body, midpoint).distance(
            trajectory_body_polygon(right, right_body, midpoint)
        )
        if separation <= clearance_m+1e-10:
            return True, f"body overlap/clearance violation near {midpoint:.12g} min"
        bound = 0.5*(_movement_bound(left, left_body, start, end)
                     + _movement_bound(right, right_body, start, end))
        if separation > clearance_m+bound+1e-9:
            continue
        if depth >= max_depth or end-start <= tolerance_min:
            return True, f"continuous separation unresolved near {midpoint:.12g} min"
        pending.append((midpoint, end, depth+1))
        pending.append((start, midpoint, depth+1))
    return False, "conservative continuous separation proved"


def reservation_zones(trajectory: PhysicalTrajectory, body: RigidBodySpec,
                      spec: PhysicalPlanningSpec) -> tuple[str, ...]:
    zones: set[str] = set()
    size = spec.conflict_zone_size_m
    envelopes: list[Polygon] = [
        body_polygon(body, item.pose) for item in trajectory.timed_poses
    ]
    for left, right in zip(
        trajectory.timed_poses, trajectory.timed_poses[1:]
    ):
        left_shape = body_polygon(body, left.pose)
        right_shape = body_polygon(body, right.pose)
        travel = max(0.0, right.distance_m - left.distance_m)
        angle = abs(
            math.atan2(
                math.sin(right.heading_rad - left.heading_rad),
                math.cos(right.heading_rad - left.heading_rad),
            )
        )
        # A deliberately conservative envelope covers every footprint point
        # between persisted frames; grid reservations must never be weaker
        # than the continuous collision certificate.
        envelopes.append(
            left_shape.union(right_shape)
            .convex_hull.buffer(travel + body.radius_m * angle + 1e-9)
        )
    for envelope in envelopes:
        min_x, min_y, max_x, max_y = envelope.bounds
        for ix in range(math.floor(min_x/size), math.floor(max_x/size)+1):
            for iy in range(math.floor(min_y/size), math.floor(max_y/size)+1):
                zones.add(f"grid:{ix}:{iy}")
    return tuple(sorted(zones))


class FourStagePhysicalPlanner:
    """Deterministic physical planner with static-only path caching."""

    def __init__(self, spec: PhysicalPlanningSpec):
        self.spec = spec
        self._deck = Polygon(spec.deck_polygon_xy_m)
        self._static_obstacles = tuple(
            SceneObstacle(item.obstacle_id, Polygon(item.polygon_xy_m), False)
            for item in spec.static_obstacles
        )
        self._static_digest = physical_fingerprint(
            (spec.deck_polygon_xy_m, spec.static_obstacles, spec.clearance_m)
        )
        self._path_cache: dict[str, MotionPath] = {}

    def _profile(self, request: PhysicalMoveRequest) -> KinematicProfile:
        return (self.spec.profile(request.kinematic_profile_id)
                if request.kinematic_profile_id else
                self.spec.profile_for_mode(request.movement_mode))

    def _checker(self, body: RigidBodySpec,
                 stationary: Iterable[StationaryOccupancy]) -> CollisionChecker:
        obstacles = list(self._static_obstacles)
        for item in stationary:
            is_prebuilt_rear = item.body.approximation == "TAIL_EDGE_RECTANGLE"
            shape = (
                body_polygon(item.body, item.pose)
                if is_prebuilt_rear
                else rear_protection_polygon(item.body, item.pose, self.spec.rear_clearance_m)
                if item.protection_type is ProtectionType.ENGINE_REAR_20M
                else body_polygon(item.body, item.pose)
            )
            obstacles.append(SceneObstacle(item.occupancy_id, shape, False))
        return CollisionChecker(self._deck, body.outline_xy_m, tuple(obstacles),
                                self.spec.clearance_m)

    def _cache_key(self, request: PhysicalMoveRequest, body: RigidBodySpec,
                   profile: KinematicProfile) -> str:
        return physical_fingerprint({"static": self._static_digest, "body": body,
                                     "wing": request.wing_state,
                                     "mode": request.movement_mode,
                                     "start": request.start_pose, "goal": request.goal_pose,
                                     "profile": profile})

    def _search_static(self, request: PhysicalMoveRequest, body: RigidBodySpec,
                       profile: KinematicProfile, deadline: float | None):
        checker = self._checker(body, request.stationary_occupancies)
        permanent_checker = self._checker(body, ())
        key = self._cache_key(request, body, profile)
        cached = self._path_cache.get(key)
        if cached is not None and checker.path_valid(cached):
            return (PlanningStatus.SUCCESS, "validated static cache hit", cached,
                    0, True, 1, 1)
        if deadline is not None and time.monotonic() >= deadline:
            return (PlanningStatus.TIMEOUT, "planning wall-clock budget exhausted",
                    None, 0, False, 0, 0)
        direct = curve_candidates(request.start_pose.route_pose(), request.goal_pose.route_pose(),
                                  profile.minimum_turn_radius_m, profile.allow_reverse)
        valid: list[MotionPath] = []
        try:
            checker.deadline = deadline
            for path in direct:
                if checker.path_valid(path):
                    valid.append(path)
                    if len(valid) >= self.spec.paths_per_goal:
                        break
        except TimeoutError:
            return (PlanningStatus.TIMEOUT, "static sweep budget exhausted", None,
                    0, False, len(direct), len(valid))
        if valid:
            self._path_cache[key] = valid[0]
            return (PlanningStatus.SUCCESS, "validated analytic connector", valid[0],
                    0, False, len(direct), len(valid))
        try:
            # Permanent infeasibility may only be proved against the immutable
            # deck and static obstacles.  Aircraft, vehicles and engine zones
            # in ``stationary_occupancies`` are current-state constraints.
            if not permanent_checker.pose_valid(request.start_pose.route_pose()):
                proof = "start footprint violates immutable scene constraints"
            elif not permanent_checker.pose_valid(request.goal_pose.route_pose()):
                proof = "goal footprint violates immutable scene constraints"
            else:
                permanent_checker.deadline = deadline
                proof = permanent_checker.relaxed_disconnection_reason(
                request.start_pose.route_pose(), request.goal_pose.route_pose())
        except TimeoutError:
            return (PlanningStatus.TIMEOUT, "infeasibility relaxation budget exhausted",
                    None, 0, False, len(direct), 0)
        if proof is not None:
            return (PlanningStatus.PROVEN_INFEASIBLE, proof, None, 0, False,
                    len(direct), 0)
        remaining = None if deadline is None else max(0.0, deadline-time.monotonic())
        options = SearchOptions(
            resolution_m=self.spec.planner_resolution_m,
            heading_resolution_rad=self.spec.planner_heading_resolution_rad,
            primitive_length_m=self.spec.planner_primitive_length_m,
            max_expansions=self.spec.planner_max_expansions,
            time_limit_seconds=remaining if remaining and remaining > 0 else 1e-12,
        )
        result = search_path(request.start_pose.route_pose(), request.goal_pose.route_pose(),
                             profile.minimum_turn_radius_m, profile.allow_reverse,
                             checker, options)
        status = {"FOUND": PlanningStatus.SUCCESS,
                  "NOT_FOUND": PlanningStatus.NO_PATH,
                  "PROVEN_UNREACHABLE": PlanningStatus.PROVEN_INFEASIBLE,
                  "SEARCH_LIMIT": PlanningStatus.TIMEOUT,
                  "INVALID_INPUT": PlanningStatus.ERROR,
                  "NUMERICAL_LIMIT": PlanningStatus.ERROR}.get(
                      result.status, PlanningStatus.ERROR)
        if (
            status is PlanningStatus.PROVEN_INFEASIBLE
            and request.stationary_occupancies
        ):
            status = PlanningStatus.NO_PATH
            result = replace(
                result,
                status="NOT_FOUND",
                reason=(
                    "current stationary occupancy blocks an endpoint or search; "
                    "permanent infeasibility is not proved"
                ),
            )
        if status is PlanningStatus.SUCCESS and result.path is not None:
            self._path_cache[key] = result.path
        return (status, result.reason, result.path, result.expanded, False,
                len(direct), int(result.path is not None))

    def _trajectory(self, *, path: MotionPath, entity_id: str, entity_kind: str,
                    mode: str, profile: KinematicProfile, start_min: float,
                    wing_state: str, engine_state: str, body: RigidBodySpec,
                    checker: CollisionChecker, deadline: float | None,
                    suffix: str) -> PhysicalTrajectory:
        sampled = sample_trajectory(path, profile.maximum_speed_mps,
                                    profile.maximum_acceleration_mps2,
                                    dt=profile.sample_period_s,
                                    max_frames=profile.max_frames, deadline=deadline)
        points = tuple(TimedPose(start_min+seconds/60.0, point[0], point[1], point[2],
                                speed, int(point[3]), distance)
                       for point, seconds, speed, distance in zip(
                           sampled.points, sampled.frame_times_s,
                           sampled.speeds_mps, sampled.distances_m))
        slacks = [checker.clearance_slack(RoutePose(item.x_m, item.y_m, item.heading_rad))
                  for item in points]
        max_step = 0.0
        for left, right in zip(points, points[1:]):
            travel = right.distance_m-left.distance_m
            angle = abs(math.atan2(math.sin(right.heading_rad-left.heading_rad),
                                   math.cos(right.heading_rad-left.heading_rad)))
            max_step = max(max_step, travel+body.radius_m*angle)
        clearance = max(0.0, min(slacks)-0.5*max_step)
        identity = physical_fingerprint((entity_id, mode, start_min,
                                         tuple((x.length, x.curvature) for x in path.segments),
                                         profile.profile_id, suffix))[:24]
        return PhysicalTrajectory(
            f"trajectory:{identity}", entity_id, entity_kind, start_min,
            start_min+sampled.duration_s/60.0, mode, profile.profile_id,
            wing_state, engine_state, body.reference_point,
            tuple(TrajectorySegment(item.length, item.curvature) for item in path.segments),
            points, path.length_m, clearance, CertificationMethod.CONSERVATIVE_SWEEP,
            self.spec.certification_tolerance_m, profile.sample_period_s,
            body.approximation)

    @staticmethod
    def _stationary_trajectory(*, entity_id: str, entity_kind: str, mode: str,
                               profile_id: str, pose: PhysicalPose, start_min: float,
                               end_min: float, wing_state: str, engine_state: str,
                               body: RigidBodySpec, suffix: str) -> PhysicalTrajectory:
        if end_min <= start_min:
            end_min = start_min+1e-12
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
        identity = physical_fingerprint((entity_id, mode, start_min, end_min, suffix))[:24]
        return PhysicalTrajectory(
            f"trajectory:{identity}", entity_id, entity_kind, start_min, end_min,
            mode, profile_id, wing_state, engine_state, body.reference_point, (), points,
            0.0, 0.0, CertificationMethod.STATIONARY, 1e-9,
            max(1e-9, (end_min-start_min)*60), body.approximation)

    @staticmethod
    def _relative_pose(base: PhysicalPose, relative: PhysicalPose) -> PhysicalPose:
        cosine, sine = math.cos(base.heading_rad), math.sin(base.heading_rad)
        return PhysicalPose(base.x_m+relative.x_m*cosine-relative.y_m*sine,
                            base.y_m+relative.x_m*sine+relative.y_m*cosine,
                            base.heading_rad+relative.heading_rad)

    def _attach_pose(self, aircraft: RigidBodySpec, vehicle: RigidBodySpec,
                     aircraft_pose: PhysicalPose) -> PhysicalPose:
        offset = (Polygon(aircraft.outline_xy_m).bounds[2]
                  - Polygon(vehicle.outline_xy_m).bounds[0]
                  + self.spec.clearance_m + self.spec.certification_tolerance_m)
        return self._relative_pose(aircraft_pose, PhysicalPose(offset, 0, 0))

    def _joint_tow_body(
        self,
        aircraft_body: RigidBodySpec,
        vehicle_body: RigidBodySpec,
        aircraft_id: str,
        vehicle_id: str,
    ) -> RigidBodySpec:
        offset = (
            Polygon(aircraft_body.outline_xy_m).bounds[2]
            - Polygon(vehicle_body.outline_xy_m).bounds[0]
            + self.spec.clearance_m
            + self.spec.certification_tolerance_m
        )
        vehicle_local = tuple(
            (x + offset, y) for x, y in vehicle_body.outline_xy_m
        )
        joint_shape = Polygon(aircraft_body.outline_xy_m).union(
            Polygon(vehicle_local)
        ).convex_hull
        return RigidBodySpec(
            f"joint:{aircraft_id}:{vehicle_id}",
            tuple(
                (float(x), float(y))
                for x, y in list(joint_shape.exterior.coords)[:-1]
            ),
            aircraft_body.reference_point,
            "CONSERVATIVE_AIRCRAFT_VEHICLE_CONVEX_HULL",
        )

    def _vehicle_follow(self, aircraft_track: PhysicalTrajectory,
                        aircraft_body: RigidBodySpec, vehicle_body: RigidBodySpec,
                        vehicle_id: str, profile: KinematicProfile) -> PhysicalTrajectory:
        offset = (Polygon(aircraft_body.outline_xy_m).bounds[2]
                  - Polygon(vehicle_body.outline_xy_m).bounds[0]
                  + self.spec.clearance_m + self.spec.certification_tolerance_m)
        poses: list[tuple[float, PhysicalPose, int]] = []
        for item in aircraft_track.timed_poses:
            pose = self._relative_pose(item.pose, PhysicalPose(offset, 0, 0))
            poses.append((item.time_min, pose, item.direction))
        segments = aircraft_track.segments

        def factor_at(distance_m: float) -> float:
            cursor = 0.0
            for segment in segments:
                length = abs(segment.signed_length_m)
                if distance_m <= cursor + length + 1e-9:
                    return math.sqrt(
                        1.0 + (offset * segment.curvature_per_m) ** 2
                    )
                cursor += length
            return 1.0

        def vehicle_distance(distance_m: float) -> float:
            remaining = max(0.0, distance_m)
            total = 0.0
            for segment in segments:
                length = min(remaining, abs(segment.signed_length_m))
                total += length * math.sqrt(
                    1.0 + (offset * segment.curvature_per_m) ** 2
                )
                remaining -= length
                if remaining <= 1e-12:
                    break
            return total

        distances = [
            vehicle_distance(item.distance_m)
            for item in aircraft_track.timed_poses
        ]
        speeds = [
            item.speed_mps * factor_at(item.distance_m)
            for item in aircraft_track.timed_poses
        ]
        points = tuple(
            TimedPose(
                time_min,
                pose.x_m,
                pose.y_m,
                pose.heading_rad,
                speeds[index],
                direction,
                distances[index],
            )
            for index, (time_min, pose, direction) in enumerate(poses)
        )
        identity = physical_fingerprint((aircraft_track.trajectory_id, vehicle_id, "follow"))[:24]
        return PhysicalTrajectory(
            f"trajectory:{identity}", vehicle_id, "VEHICLE", aircraft_track.start_min,
            aircraft_track.end_min, f"VEHICLE:{aircraft_track.motion_mode}", profile.profile_id,
            "N/A", "N/A", vehicle_body.reference_point, (),
            points, distances[-1],
            aircraft_track.minimum_clearance_m, CertificationMethod.SAMPLED_ONLY,
            aircraft_track.certification_tolerance_m, aircraft_track.sample_period_s,
            "TIMED_VEHICLE_POSES_WITHIN_CERTIFIED_JOINT_CONVEX_HULL")

    @staticmethod
    def _vehicle_kinematic_issue(
        track: PhysicalTrajectory,
        profile: KinematicProfile,
    ) -> str | None:
        points = track.timed_poses
        if any(item.speed_mps > profile.maximum_speed_mps + 1e-6 for item in points):
            return "attached vehicle exceeds its maximum speed"
        distance_to_reach_minimum = (
            profile.minimum_speed_mps
            * profile.minimum_speed_mps
            / profile.maximum_acceleration_mps2
        )
        if (
            profile.minimum_speed_mps > 0.0
            and track.path_length_m >= distance_to_reach_minimum - 1e-6
            and max(item.speed_mps for item in points)
            < profile.minimum_speed_mps - 1e-6
        ):
            return "attached vehicle never reaches its minimum cruise speed"
        for left, right in zip(points, points[1:]):
            elapsed_s = (right.time_min - left.time_min) * 60.0
            if elapsed_s <= 0.0:
                return "attached vehicle timestamps are not increasing"
            acceleration = abs(right.speed_mps - left.speed_mps) / elapsed_s
            if acceleration > profile.maximum_acceleration_mps2 + 1e-5:
                return "attached vehicle exceeds its maximum acceleration"
            distance = right.distance_m - left.distance_m
            angle = abs(
                math.atan2(
                    math.sin(right.heading_rad - left.heading_rad),
                    math.cos(right.heading_rad - left.heading_rad),
                )
            )
            if angle > 1e-8 and distance / angle < profile.minimum_turn_radius_m - 1e-4:
                return "attached vehicle violates its minimum turn radius"
        return None

    def _dynamic_ok(self, trajectories: Sequence[PhysicalTrajectory],
                    bodies: Mapping[str, RigidBodySpec],
                    occupancies: Iterable[DynamicOccupancy]) -> tuple[bool, str, int]:
        checks = 0
        for track in trajectories:
            body = bodies[track.trajectory_id]
            for occupied in occupancies:
                if occupied.trajectory.entity_id == track.entity_id:
                    continue
                checks += 1
                occupied_body = occupied.body
                if (occupied.protection_type is ProtectionType.ENGINE_REAR_20M
                        and occupied.body.approximation != "TAIL_EDGE_RECTANGLE"):
                    occupied_body = rear_protection_body(
                        occupied.body,
                        self.spec.rear_clearance_m,
                        wing_state=occupied.trajectory.wing_state,
                    )
                conflict, detail = trajectories_conflict(
                    track, body, occupied.trajectory, occupied_body,
                    max(self.spec.clearance_m, occupied.clearance_m))
                if conflict:
                    return False, f"dynamic occupancy {occupied.occupancy_id}: {detail}", checks
        for index, left in enumerate(trajectories):
            for right in trajectories[index+1:]:
                if left.entity_id == right.entity_id:
                    continue
                if ({left.entity_kind, right.entity_kind} == {"AIRCRAFT", "VEHICLE"}
                        and left.motion_mode.startswith("TOW_")):
                    continue
                checks += 1
                conflict, detail = trajectories_conflict(
                    left, bodies[left.trajectory_id], right, bodies[right.trajectory_id],
                    self.spec.clearance_m)
                if conflict:
                    return False, f"new trajectory conflict: {detail}", checks
        return True, "dynamic reservations revalidated", checks

    def _rear_track(self, track: PhysicalTrajectory,
                    body: RigidBodySpec) -> tuple[PhysicalTrajectory, RigidBodySpec]:
        rear_body = rear_protection_body(
            body,
            self.spec.rear_clearance_m,
            wing_state=track.wing_state,
        )
        rear_track = replace(
            track,
            trajectory_id=f"rear:{track.trajectory_id}",
            entity_kind="PROTECTION_ZONE",
            reference_point=rear_body.reference_point,
            minimum_clearance_m=0.0,
            approximation=rear_body.approximation,
        )
        return rear_track, rear_body

    def _reservations(self, trajectories: Sequence[PhysicalTrajectory],
                      bodies: Mapping[str, RigidBodySpec]) -> tuple[PhysicalReservation, ...]:
        rows = []
        for track in trajectories:
            zones = reservation_zones(track, bodies[track.trajectory_id], self.spec)
            rows.append(PhysicalReservation(
                f"reservation:{track.trajectory_id}", (track.entity_id,),
                ProtectionType.MOTION, track.start_min, track.end_min, zones,
                (track.trajectory_id,), track.end_min))
            if track.entity_kind == "AIRCRAFT" and track.engine_state in {
                "STARTING", "WARMING", "RUNNING", "STOPPING"
            }:
                rear_body = rear_protection_body(
                    self.spec.aircraft_body(track.entity_id),
                    self.spec.rear_clearance_m,
                    wing_state=track.wing_state,
                )
                rear_zones = reservation_zones(track, rear_body, self.spec)
                rows.append(PhysicalReservation(
                    f"reservation:rear:{track.trajectory_id}", (track.entity_id,),
                    ProtectionType.ENGINE_REAR_20M, track.start_min, track.end_min,
                    rear_zones, (track.trajectory_id,), track.end_min))
        return tuple(rows)

    def plan(self, request: PhysicalMoveRequest) -> PlanningResult:
        began = time.monotonic()
        if self.spec.planner_time_limit_s <= 0:
            return PlanningResult(PlanningStatus.TIMEOUT, request.request_id,
                                  "zero planning budget", None,
                                  request.state_revision, request.state_fingerprint,
                                  statistics=PlannerStatistics(timed_out=True))
        deadline = began+self.spec.planner_time_limit_s
        try:
            return (self._plan_tow(request, began, deadline)
                    if request.movement_mode.startswith("TOW_")
                    else self._plan_aircraft(request, began, deadline))
        except (TimeoutError, TrajectoryLimitError) as exc:
            return PlanningResult(
                PlanningStatus.TIMEOUT, request.request_id, str(exc), None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(time.monotonic()-began, timed_out=True))
        except Exception as exc:
            return PlanningResult(
                PlanningStatus.ERROR, request.request_id,
                f"{type(exc).__name__}: {exc}", None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(wall_clock_s=time.monotonic()-began))

    def plan_candidates(self, request: PhysicalMoveRequest,
                        limit: int | None = None) -> tuple[PlanningResult, ...]:
        """Return distinct certified paths to one goal as distinct candidates."""

        if (
            request.movement_mode in {"RECOVER", "LAUNCH", "TAXI_FORWARD"}
            or request.action_type in {"RECOVER", "LAUNCH"}
        ) and request.engine_state != "RUNNING":
            # Delegate to the single-result boundary so diagnostics stay
            # identical, while preventing analytic alternatives from bypassing
            # the operational state gate before any cache lookup.
            return (self.plan(request),)
        if request.movement_mode.startswith("TOW_"):
            return (self.plan(request),)
        maximum = limit or self.spec.paths_per_goal
        if maximum < 1:
            raise ValueError("candidate limit must be positive")
        began = time.monotonic()
        deadline = began+self.spec.planner_time_limit_s
        body = self.spec.aircraft_body(request.aircraft_id, request.wing_state)
        profile = self._profile(request)
        checker = self._checker(body, request.stationary_occupancies)
        results: list[PlanningResult] = []
        try:
            paths = curve_candidates(request.start_pose.route_pose(),
                                     request.goal_pose.route_pose(),
                                     profile.minimum_turn_radius_m,
                                     profile.allow_reverse)
            for index, path in enumerate(paths):
                if len(results) >= maximum:
                    break
                checker.deadline = deadline
                if not checker.path_valid(path):
                    continue
                track = self._trajectory(
                    path=path, entity_id=request.aircraft_id, entity_kind="AIRCRAFT",
                    mode=request.movement_mode, profile=profile,
                    start_min=request.start_time_min, wing_state=request.wing_state,
                    engine_state=request.engine_state, body=body, checker=checker,
                    deadline=deadline, suffix=f"{request.request_id}:alt:{index}")
                bodies = {track.trajectory_id: body}
                check_tracks: tuple[PhysicalTrajectory, ...] = (track,)
                check_bodies = dict(bodies)
                if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
                    rear_track, rear_body = self._rear_track(
                        track, self.spec.aircraft_body(request.aircraft_id)
                    )
                    if not self._checker(rear_body, request.stationary_occupancies).path_valid(path):
                        continue
                    check_tracks = (track, rear_track)
                    check_bodies[rear_track.trajectory_id] = rear_body
                ok, reason, checks = self._dynamic_ok(
                    check_tracks, check_bodies, request.dynamic_occupancies)
                if not ok:
                    continue
                candidate = f"physical:{physical_fingerprint((request, track))[:24]}"
                validation = f"validation:{physical_fingerprint((candidate, request.state_fingerprint, reason))[:24]}"
                results.append(PlanningResult(
                    PlanningStatus.SUCCESS, request.request_id,
                    "validated analytic connector", candidate,
                    request.state_revision, request.state_fingerprint, validation,
                    (track,), self._reservations((track,), bodies), (),
                    track.end_min-track.start_min, track.path_length_m,
                    track.minimum_clearance_m, (profile.profile_id,),
                    PlannerStatistics(time.monotonic()-began, 0, False, False,
                                      len(paths), len(results)+1, checks)))
        except (TimeoutError, TrajectoryLimitError):
            pass
        if results:
            return tuple(results)
        return (self.plan(request),)

    def _plan_aircraft(self, request: PhysicalMoveRequest, began: float,
                       deadline: float) -> PlanningResult:
        body = self.spec.aircraft_body(request.aircraft_id, request.wing_state)
        profile = self._profile(request)
        # Operational state is checked before the static cache so an OFF
        # request can never inherit a path produced by a RUNNING request.
        if (
            request.movement_mode in {"RECOVER", "LAUNCH", "TAXI_FORWARD"}
            or request.action_type in {"RECOVER", "LAUNCH"}
        ) and request.engine_state != "RUNNING":
            return PlanningResult(
                PlanningStatus.ERROR,
                request.request_id,
                "autonomous forward motion requires a running engine",
                None,
                request.state_revision,
                request.state_fingerprint,
                statistics=PlannerStatistics(
                    wall_clock_s=time.monotonic() - began
                ),
            )
        if (
            request.movement_mode in {"RECOVER", "LAUNCH", "TAXI_FORWARD"}
            and profile.allow_reverse
        ):
            return PlanningResult(
                PlanningStatus.ERROR, request.request_id,
                f"{request.movement_mode} requires forward-only kinematics", None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(wall_clock_s=time.monotonic()-began))
        status, reason, path, expanded, hit, considered, valid = self._search_static(
            request, body, profile, deadline)
        stats = PlannerStatistics(time.monotonic()-began, expanded, hit,
                                  status is PlanningStatus.TIMEOUT, considered, valid)
        if status is not PlanningStatus.SUCCESS or path is None:
            return PlanningResult(status, request.request_id, reason, None,
                                  request.state_revision, request.state_fingerprint,
                                  statistics=stats)
        track = self._trajectory(path=path, entity_id=request.aircraft_id,
                                 entity_kind="AIRCRAFT", mode=request.movement_mode,
                                 profile=profile, start_min=request.start_time_min,
                                 wing_state=request.wing_state,
                                 engine_state=request.engine_state, body=body,
                                 checker=self._checker(body, request.stationary_occupancies),
                                 deadline=deadline, suffix=request.request_id)
        bodies = {track.trajectory_id: body}
        check_tracks: tuple[PhysicalTrajectory, ...] = (track,)
        check_bodies = dict(bodies)
        if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
            rear_track, rear_body = self._rear_track(
                track, self.spec.aircraft_body(request.aircraft_id)
            )
            rear_checker = self._checker(rear_body, request.stationary_occupancies)
            if not rear_checker.path_valid(path):
                return PlanningResult(
                    PlanningStatus.NO_PATH, request.request_id,
                    "moving engine rear protection zone violates static geometry", None,
                    request.state_revision, request.state_fingerprint, statistics=stats)
            check_tracks = (track, rear_track)
            check_bodies[rear_track.trajectory_id] = rear_body
        ok, dynamic_reason, checks = self._dynamic_ok(
            check_tracks, check_bodies, request.dynamic_occupancies)
        stats = PlannerStatistics(time.monotonic()-began, expanded, hit, False,
                                  considered, valid, checks)
        if not ok:
            return PlanningResult(PlanningStatus.NO_PATH, request.request_id,
                                  dynamic_reason, None, request.state_revision,
                                  request.state_fingerprint, statistics=stats)
        candidate = f"physical:{physical_fingerprint((request, track))[:24]}"
        validation = f"validation:{physical_fingerprint((candidate, request.state_fingerprint, dynamic_reason))[:24]}"
        return PlanningResult(
            PlanningStatus.SUCCESS, request.request_id, reason, candidate,
            request.state_revision, request.state_fingerprint, validation,
            (track,), self._reservations((track,), bodies), (),
            track.end_min-track.start_min, track.path_length_m,
            track.minimum_clearance_m, (profile.profile_id,), stats)

    def _plan_tow(self, request: PhysicalMoveRequest, began: float,
                  deadline: float) -> PlanningResult:
        assert request.vehicle_id is not None and request.vehicle_start_pose is not None
        aircraft_body = self.spec.aircraft_body(request.aircraft_id, request.wing_state)
        vehicle_body = self.spec.vehicle_body(request.vehicle_id)
        aircraft_profile = self._profile(request)
        if not aircraft_profile.allow_reverse:
            return PlanningResult(
                PlanningStatus.ERROR, request.request_id,
                "towing profile must permit reverse motion", None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(wall_clock_s=time.monotonic()-began))
        vehicle_profile = self.spec.profile(
            request.vehicle_profile_id or dict(self.spec.mode_profile_ids).get(
                f"VEHICLE:{request.movement_mode}", aircraft_profile.profile_id))
        attach_pose = self._attach_pose(aircraft_body, vehicle_body, request.start_pose)
        # The empty approach is planned as a real vehicle body, not a point.
        empty_stationary = request.stationary_occupancies + (
            StationaryOccupancy(f"tow-target:{request.aircraft_id}",
                                aircraft_body, request.start_pose),
        )
        if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
            empty_stationary += (
                StationaryOccupancy(
                    f"tow-target-rear:{request.aircraft_id}",
                    rear_protection_body(
                        self.spec.aircraft_body(request.aircraft_id),
                        self.spec.rear_clearance_m,
                        wing_state=request.wing_state,
                    ),
                    request.start_pose,
                    ProtectionType.ENGINE_REAR_20M,
                ),
            )
        empty_request = PhysicalMoveRequest(
            f"{request.request_id}:empty", "VEHICLE_EMPTY", request.aircraft_id,
            request.movement_mode, request.vehicle_start_pose, attach_pose,
            request.start_time_min, "N/A", "N/A", request.state_revision,
            request.state_fingerprint, vehicle_profile.profile_id,
            stationary_occupancies=empty_stationary,
            dynamic_occupancies=request.dynamic_occupancies,
            vehicle_id=request.vehicle_id, vehicle_start_pose=request.vehicle_start_pose)
        status, reason1, empty_path, expanded1, hit1, considered1, valid1 = self._search_static(
            empty_request, vehicle_body, vehicle_profile, deadline)
        if status is not PlanningStatus.SUCCESS or empty_path is None:
            return PlanningResult(
                status, request.request_id, f"vehicle empty approach: {reason1}", None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(
                    time.monotonic()-began, expanded1, hit1,
                    status is PlanningStatus.TIMEOUT, considered1, valid1))
        empty = self._trajectory(
            path=empty_path, entity_id=request.vehicle_id, entity_kind="VEHICLE",
            mode=f"{request.movement_mode}:EMPTY_APPROACH", profile=vehicle_profile,
            start_min=request.start_time_min, wing_state="N/A", engine_state="N/A",
            body=vehicle_body,
            checker=self._checker(vehicle_body, request.stationary_occupancies),
            deadline=deadline, suffix=f"{request.request_id}:empty")
        attach = self._stationary_trajectory(
            entity_id=request.vehicle_id, entity_kind="VEHICLE",
            mode=f"{request.movement_mode}:ATTACH", profile_id=vehicle_profile.profile_id,
            pose=attach_pose, start_min=empty.end_min,
            end_min=empty.end_min+request.attach_duration_min,
            wing_state="N/A", engine_state="N/A", body=vehicle_body,
            suffix=request.request_id)

        joint_body = self._joint_tow_body(
            aircraft_body,
            vehicle_body,
            request.aircraft_id,
            request.vehicle_id,
        )
        status, reason2, tow_path, expanded2, hit2, considered2, valid2 = self._search_static(
            request, joint_body, aircraft_profile, deadline)
        if status is not PlanningStatus.SUCCESS or tow_path is None:
            return PlanningResult(
                status, request.request_id, f"attached tow: {reason2}", None,
                request.state_revision, request.state_fingerprint,
                statistics=PlannerStatistics(
                    time.monotonic()-began, expanded1+expanded2, hit1 or hit2,
                    status is PlanningStatus.TIMEOUT, considered1+considered2,
                    valid1+valid2))
        aircraft_tow = self._trajectory(
            path=tow_path, entity_id=request.aircraft_id, entity_kind="AIRCRAFT",
            mode=request.movement_mode, profile=aircraft_profile,
            start_min=attach.end_min, wing_state=request.wing_state,
            engine_state=request.engine_state, body=joint_body,
            checker=self._checker(joint_body, request.stationary_occupancies),
            deadline=deadline, suffix=f"{request.request_id}:tow")
        vehicle_tow = self._vehicle_follow(aircraft_tow, aircraft_body, vehicle_body,
                                           request.vehicle_id, vehicle_profile)
        vehicle_issue = self._vehicle_kinematic_issue(
            vehicle_tow, vehicle_profile
        )
        if vehicle_issue is not None:
            return PlanningResult(
                PlanningStatus.NO_PATH,
                request.request_id,
                vehicle_issue,
                None,
                request.state_revision,
                request.state_fingerprint,
                statistics=PlannerStatistics(
                    time.monotonic() - began,
                    expanded1 + expanded2,
                    hit1 or hit2,
                    False,
                    considered1 + considered2,
                    valid1 + valid2,
                ),
            )
        detach = self._stationary_trajectory(
            entity_id=request.vehicle_id, entity_kind="VEHICLE",
            mode=f"{request.movement_mode}:DETACH", profile_id=vehicle_profile.profile_id,
            pose=vehicle_tow.end_pose, start_min=aircraft_tow.end_min,
            end_min=aircraft_tow.end_min+request.detach_duration_min,
            wing_state="N/A", engine_state="N/A", body=vehicle_body,
            suffix=request.request_id)
        clear_location = self.spec.clear_location_for_vehicle(
            request.vehicle_id
        )
        clear_stationary = request.stationary_occupancies + (
            StationaryOccupancy(
                f"post-tow-aircraft:{request.aircraft_id}",
                aircraft_body,
                request.goal_pose,
            ),
        )
        if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
            clear_stationary += (
                StationaryOccupancy(
                    f"post-tow-rear:{request.aircraft_id}",
                    rear_protection_body(
                        self.spec.aircraft_body(request.aircraft_id),
                        self.spec.rear_clearance_m,
                        wing_state=request.wing_state,
                    ),
                    request.goal_pose,
                    ProtectionType.ENGINE_REAR_20M,
                ),
            )
        clear_request = PhysicalMoveRequest(
            request_id=f"{request.request_id}:post-detach-clear",
            action_type="VEHICLE_CLEAR",
            aircraft_id=request.aircraft_id,
            movement_mode=request.movement_mode,
            start_pose=detach.end_pose,
            goal_pose=clear_location.pose,
            start_time_min=detach.end_min,
            wing_state="N/A",
            engine_state="N/A",
            state_revision=request.state_revision,
            state_fingerprint=request.state_fingerprint,
            kinematic_profile_id=vehicle_profile.profile_id,
            target_location_id=clear_location.location_id,
            vehicle_id=request.vehicle_id,
            vehicle_start_pose=detach.end_pose,
            stationary_occupancies=clear_stationary,
            dynamic_occupancies=request.dynamic_occupancies,
            attach_duration_min=request.attach_duration_min,
            detach_duration_min=request.detach_duration_min,
        )
        (
            clear_status,
            clear_reason,
            clear_path,
            expanded3,
            hit3,
            considered3,
            valid3,
        ) = self._search_static(
            clear_request, vehicle_body, vehicle_profile, deadline
        )
        if clear_status is not PlanningStatus.SUCCESS or clear_path is None:
            return PlanningResult(
                clear_status,
                request.request_id,
                f"post-detach vehicle clear: {clear_reason}",
                None,
                request.state_revision,
                request.state_fingerprint,
                statistics=PlannerStatistics(
                    time.monotonic() - began,
                    expanded1 + expanded2 + expanded3,
                    hit1 or hit2 or hit3,
                    clear_status is PlanningStatus.TIMEOUT,
                    considered1 + considered2 + considered3,
                    valid1 + valid2 + valid3,
                ),
            )
        clear = self._trajectory(
            path=clear_path,
            entity_id=request.vehicle_id,
            entity_kind="VEHICLE",
            mode=f"{request.movement_mode}:POST_DETACH_CLEAR",
            profile=vehicle_profile,
            start_min=detach.end_min,
            wing_state="N/A",
            engine_state="N/A",
            body=vehicle_body,
            checker=self._checker(
                vehicle_body, clear_request.stationary_occupancies
            ),
            deadline=deadline,
            suffix=f"{request.request_id}:post-detach-clear",
        )
        tracks = (empty, attach, aircraft_tow, vehicle_tow, detach, clear)
        bodies = {empty.trajectory_id: vehicle_body, attach.trajectory_id: vehicle_body,
                  aircraft_tow.trajectory_id: joint_body,
                  vehicle_tow.trajectory_id: vehicle_body,
                  detach.trajectory_id: vehicle_body,
                  clear.trajectory_id: vehicle_body}
        check_tracks = tracks
        check_bodies = dict(bodies)
        if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
            rear_track, rear_body = self._rear_track(
                aircraft_tow, self.spec.aircraft_body(request.aircraft_id)
            )
            if not self._checker(rear_body, request.stationary_occupancies).path_valid(tow_path):
                return PlanningResult(
                    PlanningStatus.NO_PATH, request.request_id,
                    "moving engine rear protection zone violates static geometry", None,
                    request.state_revision, request.state_fingerprint,
                    statistics=PlannerStatistics(wall_clock_s=time.monotonic()-began))
            check_tracks = tracks+(rear_track,)
            check_bodies[rear_track.trajectory_id] = rear_body
        ok, dynamic_reason, checks = self._dynamic_ok(
            check_tracks, check_bodies, request.dynamic_occupancies)
        stats = PlannerStatistics(
            time.monotonic() - began,
            expanded1 + expanded2 + expanded3,
            hit1 or hit2 or hit3,
            False,
            considered1 + considered2 + considered3,
            valid1 + valid2 + valid3,
            checks,
        )
        if not ok:
            return PlanningResult(PlanningStatus.NO_PATH, request.request_id,
                                  dynamic_reason, None, request.state_revision,
                                  request.state_fingerprint, statistics=stats)
        phases = (
            TowPhaseEvidence("EMPTY_APPROACH", empty.start_min, empty.end_min,
                             empty.start_pose, empty.end_pose, (empty.trajectory_id,)),
            TowPhaseEvidence("ATTACH", attach.start_min, attach.end_min,
                             attach.start_pose, attach.end_pose, (attach.trajectory_id,)),
            TowPhaseEvidence("TOW", aircraft_tow.start_min, aircraft_tow.end_min,
                             aircraft_tow.start_pose, aircraft_tow.end_pose,
                             (aircraft_tow.trajectory_id, vehicle_tow.trajectory_id)),
            TowPhaseEvidence("DETACH", detach.start_min, detach.end_min,
                             detach.start_pose, detach.end_pose, (detach.trajectory_id,)),
        )
        candidate = f"physical:{physical_fingerprint((request, tracks))[:24]}"
        validation = f"validation:{physical_fingerprint((candidate, request.state_fingerprint, dynamic_reason))[:24]}"
        return PlanningResult(
            PlanningStatus.SUCCESS, request.request_id, f"{reason1}; {reason2}",
            candidate, request.state_revision, request.state_fingerprint, validation,
            tracks, self._reservations(tracks, bodies), phases,
            clear.end_min-request.start_time_min,
            empty.path_length_m+aircraft_tow.path_length_m+clear.path_length_m,
            min(
                empty.minimum_clearance_m,
                aircraft_tow.minimum_clearance_m,
                clear.minimum_clearance_m,
            ),
            (aircraft_profile.profile_id, vehicle_profile.profile_id), stats)

    def revalidate(self, result: PlanningResult, request: PhysicalMoveRequest,
                   current_state_revision: int, current_state_fingerprint: str,
                   dynamic_occupancies: tuple[DynamicOccupancy, ...] = ()) -> PlanningResult:
        """Recheck the exact selected trajectories without replanning them."""

        if result.status is not PlanningStatus.SUCCESS:
            return result
        if (result.state_revision != current_state_revision
                or result.state_fingerprint != current_state_fingerprint
                or request.state_revision != current_state_revision
                or request.state_fingerprint != current_state_fingerprint):
            return PlanningResult(
                PlanningStatus.ERROR, request.request_id,
                "stale physical candidate: state revision/fingerprint changed", None,
                current_state_revision, current_state_fingerprint,
                statistics=result.statistics)
        current_dynamic = tuple(
            dynamic_occupancies or request.dynamic_occupancies
        )
        aircraft_body = self.spec.aircraft_body(
            request.aircraft_id, request.wing_state
        )
        joint_body: RigidBodySpec | None = None
        if request.movement_mode.startswith("TOW_"):
            assert request.vehicle_id is not None
            joint_body = self._joint_tow_body(
                aircraft_body,
                self.spec.vehicle_body(request.vehicle_id),
                request.aircraft_id,
                request.vehicle_id,
            )

        bodies: dict[str, RigidBodySpec] = {}
        for track in result.trajectories:
            if track.entity_kind == "VEHICLE":
                body = self.spec.vehicle_body(track.entity_id)
            elif joint_body is not None and track.entity_kind == "AIRCRAFT":
                body = joint_body
            else:
                body = self.spec.aircraft_body(
                    track.entity_id, track.wing_state
                )
            bodies[track.trajectory_id] = body
            stationary = request.stationary_occupancies
            if track.entity_kind == "VEHICLE" and request.vehicle_id is not None:
                if "EMPTY_APPROACH" in track.motion_mode or "ATTACH" in track.motion_mode:
                    stationary = stationary + (
                        StationaryOccupancy(
                            f"revalidate-tow-origin:{request.aircraft_id}",
                            aircraft_body,
                            request.start_pose,
                        ),
                    )
                    if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
                        stationary = stationary + (
                            StationaryOccupancy(
                                f"revalidate-tow-origin-rear:{request.aircraft_id}",
                                rear_protection_body(
                                    self.spec.aircraft_body(request.aircraft_id),
                                    self.spec.rear_clearance_m,
                                    wing_state=request.wing_state,
                                ),
                                request.start_pose,
                                ProtectionType.ENGINE_REAR_20M,
                            ),
                        )
                elif "POST_DETACH_CLEAR" in track.motion_mode or "DETACH" in track.motion_mode:
                    stationary = stationary + (
                        StationaryOccupancy(
                            f"revalidate-tow-destination:{request.aircraft_id}",
                            aircraft_body,
                            request.goal_pose,
                        ),
                    )
                    if request.engine_state in {"STARTING", "WARMING", "RUNNING", "STOPPING"}:
                        stationary = stationary + (
                            StationaryOccupancy(
                                f"revalidate-tow-destination-rear:{request.aircraft_id}",
                                rear_protection_body(
                                    self.spec.aircraft_body(request.aircraft_id),
                                    self.spec.rear_clearance_m,
                                    wing_state=request.wing_state,
                                ),
                                request.goal_pose,
                                ProtectionType.ENGINE_REAR_20M,
                            ),
                        )
            checker = self._checker(body, stationary)
            if track.segments:
                if not checker.path_valid(_path_from_trajectory(track)):
                    return PlanningResult(
                        PlanningStatus.NO_PATH,
                        request.request_id,
                        f"selected trajectory {track.trajectory_id} failed static revalidation",
                        None,
                        current_state_revision,
                        current_state_fingerprint,
                        statistics=result.statistics,
                    )
            elif any(
                not checker.pose_valid(item.pose.route_pose())
                for item in track.timed_poses
            ):
                return PlanningResult(
                    PlanningStatus.NO_PATH,
                    request.request_id,
                    f"selected sampled trajectory {track.trajectory_id} failed static revalidation",
                    None,
                    current_state_revision,
                    current_state_fingerprint,
                    statistics=result.statistics,
                )

        check_tracks = list(result.trajectories)
        check_bodies = dict(bodies)
        for track in result.trajectories:
            if (
                track.entity_kind == "AIRCRAFT"
                and track.engine_state
                in {"STARTING", "WARMING", "RUNNING", "STOPPING"}
            ):
                base_body = self.spec.aircraft_body(track.entity_id)
                rear_track, rear_body = self._rear_track(track, base_body)
                rear_checker = self._checker(
                    rear_body, request.stationary_occupancies
                )
                if track.segments and not rear_checker.path_valid(
                    _path_from_trajectory(track)
                ):
                    return PlanningResult(
                        PlanningStatus.NO_PATH,
                        request.request_id,
                        "selected engine rear zone failed static revalidation",
                        None,
                        current_state_revision,
                        current_state_fingerprint,
                        statistics=result.statistics,
                    )
                check_tracks.append(rear_track)
                check_bodies[rear_track.trajectory_id] = rear_body

        ok, reason, checks = self._dynamic_ok(
            tuple(check_tracks), check_bodies, current_dynamic
        )
        if not ok:
            return PlanningResult(
                PlanningStatus.NO_PATH,
                request.request_id,
                reason,
                None,
                current_state_revision,
                current_state_fingerprint,
                statistics=replace(
                    result.statistics,
                    dynamic_rechecks=(
                        result.statistics.dynamic_rechecks + checks
                    ),
                ),
            )
        validation_id = (
            "validation:"
            + physical_fingerprint(
                (
                    result.candidate_id,
                    tuple(item.fingerprint() for item in result.trajectories),
                    current_state_fingerprint,
                    tuple(item.fingerprint() for item in current_dynamic),
                )
            )[:24]
        )
        return replace(
            result,
            reason=f"{result.reason}; exact selected candidate revalidated",
            validation_id=validation_id,
            statistics=replace(
                result.statistics,
                dynamic_rechecks=result.statistics.dynamic_rechecks + checks,
            ),
        )

    @staticmethod
    def _halton(index: int, base: int) -> float:
        value, factor = 0.0, 1.0
        while index:
            factor /= base
            index, remainder = divmod(index, base)
            value += remainder*factor
        return value

    def generate_free_recovery_candidates(
        self, *, aircraft_count: int, aircraft_id: str,
        start_pose: PhysicalPose, wing_state: str, engine_state: str,
        state_revision: int, state_fingerprint: str,
        occupied: tuple[StationaryOccupancy, ...] = (),
        support_goals: tuple[tuple[str, PhysicalPose], ...] = (),
        policy_limit: int | None = None,
        start_time_min: float = 0.0,
    ) -> PhysicalCandidateBatch:
        """Generate deterministic low-discrepancy x/y/heading free poses.

        ``NO_PATH`` and ``TIMEOUT`` exit checks remain ``UNKNOWN``.  Only when
        every exact support goal returns ``PROVEN_INFEASIBLE`` is a pose
        permanently pruned.
        """

        began = time.monotonic()
        if aircraft_count <= self.spec.fixed_site_only_threshold:
            stats = CandidateGenerationStatistics(0, 0, 0, 0, 0, 0, 0, 0,
                                                  time.monotonic()-began, (), None)
            return PhysicalCandidateBatch((), (), stats)
        body = self.spec.aircraft_body(aircraft_id, wing_state)
        regions = [Polygon(item) for item in self.spec.free_recovery_regions]
        if not regions:
            stats = CandidateGenerationStatistics(
                0, 0, 0, 0, 0, 0, 0, 0, time.monotonic()-began,
                (("NO_FREE_REGION", 1),), None)
            return PhysicalCandidateBatch((), (), stats)
        reserved = [Polygon(item) for item in self.spec.reserved_regions]
        bounds = (min(item.bounds[0] for item in regions),
                  min(item.bounds[1] for item in regions),
                  max(item.bounds[2] for item in regions),
                  max(item.bounds[3] for item in regions))
        rejects: Counter[str] = Counter()
        sampled = geometric = successful = cache_hits = timeouts = 0
        candidates: list[FreePointCandidate] = []
        for index in range(1, self.spec.free_sample_count+1):
            region = regions[(index-1) % len(regions)]
            min_x, min_y, max_x, max_y = region.bounds
            x = min_x+self._halton(index, 2)*(max_x-min_x)
            y = min_y+self._halton(index, 3)*(max_y-min_y)
            slot = (index-1) % self.spec.free_heading_count
            heading = 2*math.pi*slot/self.spec.free_heading_count
            heading += (self._halton(index, 5)-0.5)*math.pi/self.spec.free_heading_count
            pose = PhysicalPose(x, y, heading)
            sampled += 1
            footprint = body_polygon(body, pose)
            if not region.covers(footprint):
                rejects["OUTSIDE_FREE_REGION"] += 1
                continue
            if any(item.intersects(footprint) for item in reserved):
                rejects["RESERVED_REGION"] += 1
                continue
            if not self._checker(body, occupied).pose_valid(pose.route_pose()):
                rejects["STATIC_OR_OCCUPIED_COLLISION"] += 1
                continue
            geometric += 1
            location_id = f"FREE:{aircraft_id}:{index:04d}"
            recovery = self.plan(PhysicalMoveRequest(
                f"free-recovery:{aircraft_id}:{index}", "RECOVER", aircraft_id,
                "RECOVER", start_pose, pose, start_time_min, wing_state,
                engine_state, state_revision, state_fingerprint,
                target_location_id=location_id, stationary_occupancies=occupied))
            cache_hits += int(recovery.statistics.cache_hit)
            timeouts += int(recovery.status is PlanningStatus.TIMEOUT)
            if recovery.status is not PlanningStatus.SUCCESS:
                rejects[f"RECOVERY_{recovery.status.value}"] += 1
                continue
            successful += 1
            exit_results: list[tuple[str, PlanningResult]] = []
            for location, goal in support_goals:
                exit_results.append((location, self.plan(PhysicalMoveRequest(
                    f"free-exit:{aircraft_id}:{index}:{location}", "MOVE",
                    aircraft_id, "TAXI_FORWARD", pose, goal,
                    recovery.trajectories[-1].end_min, wing_state, engine_state,
                    state_revision, state_fingerprint, target_location_id=location,
                    stationary_occupancies=occupied))))
            exits = [(location, result) for location, result in exit_results
                     if result.status is PlanningStatus.SUCCESS]
            if exits:
                exits.sort(key=lambda item: (item[1].duration_min or math.inf, item[0]))
                reach, nearest = ReachabilityStatus.SUCCESS, exits[0][0]
                reason = "validated route to a qualified support location"
            elif exit_results and all(result.status is PlanningStatus.PROVEN_INFEASIBLE
                                      for _, result in exit_results):
                reach, nearest = ReachabilityStatus.PROVEN_INFEASIBLE, None
                reason = "all exact support goals are proven infeasible"
            else:
                reach, nearest = ReachabilityStatus.UNKNOWN, None
                statuses = sorted({result.status.value for _, result in exit_results})
                reason = "no bounded proof; statuses="+",".join(statuses or ["NOT_CHECKED"])
            if reach is ReachabilityStatus.PROVEN_INFEASIBLE:
                rejects["EXIT_PROVEN_INFEASIBLE"] += 1
                continue
            candidates.append(FreePointCandidate(location_id, pose, wing_state,
                                                  recovery, reach, reason, nearest))
        # Round-robin by heading bucket preserves orientation diversity under K.
        buckets: dict[int, list[FreePointCandidate]] = {}
        for item in candidates:
            bucket = int(round((item.pose.heading_rad % (2*math.pi))/(2*math.pi)
                               * self.spec.free_heading_count)) % self.spec.free_heading_count
            buckets.setdefault(bucket, []).append(item)
        diversified: list[FreePointCandidate] = []
        while any(buckets.values()):
            for bucket in sorted(buckets):
                if buckets[bucket]:
                    diversified.append(buckets[bucket].pop(0))
        limit = policy_limit or self.spec.free_policy_candidate_limit
        policy = tuple(diversified[:limit])
        stats = CandidateGenerationStatistics(
            sampled, geometric, successful, len(candidates), len(policy),
            max(0, len(candidates)-len(policy)), cache_hits, timeouts,
            time.monotonic()-began, tuple(sorted(rejects.items())), bounds)
        return PhysicalCandidateBatch(tuple(candidates), policy, stats)


def validate_physical_scenario(scenario: Any) -> None:
    """Cross-check a duck-typed FourStageScenario against its physical model."""

    spec: PhysicalPlanningSpec | None = getattr(scenario, "physical_model", None)
    if spec is None:
        return
    aircraft_ids = {item.aircraft_id for item in scenario.aircraft}
    body_ids = {item.entity_id for item in spec.aircraft_bodies}
    if body_ids != aircraft_ids:
        raise ValueError("physical aircraft bodies must cover the scenario fleet exactly")
    for aircraft in scenario.aircraft:
        if getattr(aircraft.initial_wing_state, "value", aircraft.initial_wing_state) != "UNFOLDED":
            raise ValueError(
                "P2 recovery aircraft must initially have unfolded wings"
            )
        if getattr(aircraft.initial_engine_state, "value", aircraft.initial_engine_state) != "RUNNING":
            raise ValueError(
                "P2 recovery aircraft must initially have a running engine"
            )
    vehicle_ids = {item.vehicle_id for item in scenario.vehicles}
    vehicle_body_ids = {item.entity_id for item in spec.vehicle_bodies}
    if vehicle_body_ids != vehicle_ids:
        raise ValueError("physical vehicle bodies must cover scenario vehicles exactly")
    if set(dict(spec.vehicle_clear_location_ids)) != vehicle_ids:
        raise ValueError(
            "physical vehicle clear mappings must cover scenario vehicles exactly"
        )
    location_ids = {item.location_id for item in spec.location_poses}
    site_ids = {item.site_id for item in scenario.sites}
    missing = site_ids-location_ids
    if missing:
        raise ValueError(f"physical model lacks site poses: {sorted(missing)!r}")
    profile_modes = dict(spec.mode_profile_ids)
    required_modes = {"TAXI_FORWARD"}
    required_modes.update(item.motion_mode.value for item in scenario.vehicles)
    missing_modes = required_modes-set(profile_modes)
    if missing_modes:
        raise ValueError(f"physical model lacks motion profiles: {sorted(missing_modes)!r}")
    for site in scenario.sites:
        if site.pose_xyh is None:
            continue
        physical = spec.location_pose(site.site_id).as_xyh_deg()
        heading_error = abs((physical[2]-site.pose_xyh[2]+180.0) % 360.0-180.0)
        if (math.hypot(physical[0]-site.pose_xyh[0], physical[1]-site.pose_xyh[1]) > 1e-7
                or heading_error > 1e-7):
            raise ValueError(f"physical pose for {site.site_id!r} conflicts with SiteSpec")


__all__ = [
    "PlanningStatus", "ReachabilityStatus", "CertificationMethod", "ProtectionType",
    "PhysicalPose", "RigidBodySpec", "StaticObstacleSpec", "LocationPose",
    "KinematicProfile", "PhysicalPlanningSpec", "TrajectorySegment", "TimedPose",
    "PhysicalTrajectory", "PhysicalReservation", "DynamicOccupancy",
    "StationaryOccupancy", "PlannerStatistics", "TowPhaseEvidence", "PlanningResult",
    "PhysicalMoveRequest", "FreePointCandidate", "CandidateGenerationStatistics",
    "PhysicalCandidateBatch", "FourStagePhysicalPlanner",
    "planning_status_to_reachability", "trajectory_pose_at", "body_polygon",
    "trajectory_body_polygon", "rear_protection_polygon", "trajectories_conflict",
    "reservation_zones", "physical_fingerprint", "rear_protection_body",
    "validate_physical_scenario",
]
