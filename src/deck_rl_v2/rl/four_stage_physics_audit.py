"""Independent P2 physical audit for exported four-stage plans.

This module consumes the persisted physical model, trajectories, reservations
and event intervals.  It never treats a planner ``SUCCESS`` label as evidence:
geometry, kinematics, temporal continuity and reservation coverage are rebuilt
from the serialized trajectory itself.

P2 uses metres/radians internally and absolute episode minutes for timestamps.
Analytic line/arc segments are certified with conservative swept geometry.
Evidence explicitly marked ``SAMPLED_ONLY`` remains a sampled check and is
reported as such; it is never described as strict continuous certification.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping

from shapely.affinity import rotate, translate
from shapely.geometry import Polygon

from deck_rl_v2.route.motion import MotionPath, RoutePose, Segment
from deck_rl_v2.route.scene import CollisionChecker, SceneObstacle

from .four_stage_contracts import (
    ActionType,
    FourStageScenario,
    MotionMode,
    Stage,
    StateChangeType,
    WingState,
)
from .four_stage_physics import (
    CertificationMethod,
    FourStagePhysicalPlanner,
    PhysicalMoveRequest,
    PhysicalPlanningSpec,
    PhysicalPose,
    PhysicalReservation,
    PhysicalTrajectory,
    RigidBodySpec,
    physical_fingerprint,
    rear_protection_polygon,
    rear_protection_body,
    trajectories_conflict,
    trajectory_body_polygon,
    trajectory_pose_at,
)


EPS = 1e-8


@dataclass(frozen=True)
class PhysicalAuditIssue:
    category: str
    subject_id: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "subject_id": self.subject_id,
            "detail": self.detail,
        }


def _physics(scenario: FourStageScenario) -> PhysicalPlanningSpec | None:
    for name in ("physical_model", "physical_planning", "physics"):
        value = getattr(scenario, name, None)
        if value is not None:
            return value
    return None


def _rows(plan: Mapping[str, Any], *keys: str) -> list[dict[str, Any]]:
    for key in keys:
        if key in plan:
            return [dict(item) for item in plan.get(key, ())]
    return []


def _pose(value: Any) -> PhysicalPose:
    if isinstance(value, PhysicalPose):
        return value
    if isinstance(value, Mapping):
        heading = value.get("heading_rad")
        if heading is None and value.get("heading_deg") is not None:
            heading = math.radians(float(value["heading_deg"]))
        return PhysicalPose(float(value["x_m"]), float(value["y_m"]), float(heading))
    x, y, heading = value
    return PhysicalPose(float(x), float(y), math.radians(float(heading)))


def _trajectory(row: Mapping[str, Any]) -> PhysicalTrajectory:
    return PhysicalTrajectory.from_dict(row)


def _reservation(row: Mapping[str, Any]) -> PhysicalReservation:
    return PhysicalReservation.from_dict(row)


def _body(
    spec: PhysicalPlanningSpec,
    trajectory: PhysicalTrajectory,
) -> RigidBodySpec:
    bodies = (
        spec.vehicle_bodies
        if trajectory.entity_kind.upper() in {"VEHICLE", "TRACTOR"}
        else spec.aircraft_bodies
    )
    by_id = {item.entity_id: item for item in bodies}
    if trajectory.entity_id not in by_id:
        raise ValueError(
            f"no {trajectory.entity_kind} body for {trajectory.entity_id!r}"
        )
    return by_id[trajectory.entity_id].for_wing(trajectory.wing_state)


def _profile(spec: PhysicalPlanningSpec, trajectory: PhysicalTrajectory):
    by_id = {item.profile_id: item for item in spec.kinematic_profiles}
    if trajectory.kinematic_profile_id not in by_id:
        raise ValueError(
            f"unknown kinematic profile {trajectory.kinematic_profile_id!r}"
        )
    profile = by_id[trajectory.kinematic_profile_id]
    expected = dict(spec.mode_profile_ids).get(trajectory.motion_mode)
    if expected is not None and expected != profile.profile_id:
        raise ValueError(
            f"mode {trajectory.motion_mode!r} must use profile {expected!r}"
        )
    return profile


def _pose_close(left: PhysicalPose, right: PhysicalPose) -> bool:
    angle = abs((left.heading_rad - right.heading_rad + math.pi) % math.tau - math.pi)
    return math.hypot(left.x_m - right.x_m, left.y_m - right.y_m) <= 1e-6 and angle <= 1e-7


def _static_path(trajectory: PhysicalTrajectory) -> MotionPath:
    return MotionPath(
        RoutePose(
            trajectory.start_pose.x_m,
            trajectory.start_pose.y_m,
            trajectory.start_pose.heading_rad,
        ),
        tuple(
            Segment(item.signed_length_m, item.curvature_per_m)
            for item in trajectory.segments
        ),
    )


def _static_checker(
    spec: PhysicalPlanningSpec,
    body: RigidBodySpec,
    trajectory: PhysicalTrajectory,
) -> CollisionChecker:
    outline = body.outline_for(trajectory.wing_state)
    obstacles = tuple(
        SceneObstacle(item.obstacle_id, Polygon(item.polygon_xy_m), False)
        for item in spec.static_obstacles
    )
    return CollisionChecker(
        Polygon(spec.deck_polygon_xy_m),
        outline,
        obstacles,
        clearance=spec.clearance_m,
    )


def _site_poses(
    scenario: FourStageScenario,
    spec: PhysicalPlanningSpec,
    plan: Mapping[str, Any],
) -> dict[str, PhysicalPose]:
    result = {item.location_id: item.pose for item in spec.location_poses}
    result.update(
        {
            item.site_id: PhysicalPose(
                float(item.pose_xyh[0]),
                float(item.pose_xyh[1]),
                math.radians(float(item.pose_xyh[2])),
            )
            for item in scenario.sites
            if item.pose_xyh is not None
        }
    )
    dynamic = plan.get("dynamic_locations", plan.get("free_recovery_locations", ()))
    if isinstance(dynamic, Mapping):
        result.update({str(key): _pose(value) for key, value in dynamic.items()})
    else:
        for row in dynamic:
            result[str(row.get("location_id", row.get("id")))] = _pose(
                row.get("pose", row.get("pose_xyh"))
            )
    return result


def _stationary_trajectory(
    *,
    entity_id: str,
    entity_kind: str = "AIRCRAFT",
    start_min: float,
    end_min: float,
    pose: PhysicalPose,
    wing_state: str,
) -> PhysicalTrajectory:
    from .four_stage_physics import TimedPose

    return PhysicalTrajectory(
        trajectory_id=f"stationary:{entity_id}:{start_min:.9f}:{end_min:.9f}",
        entity_id=entity_id,
        entity_kind=entity_kind,
        start_min=start_min,
        end_min=end_min,
        motion_mode="STATIONARY",
        kinematic_profile_id="stationary",
        wing_state=wing_state,
        engine_state="UNKNOWN",
        reference_point="LOCAL_ORIGIN",
        segments=(),
        timed_poses=(
            TimedPose(start_min, pose.x_m, pose.y_m, pose.heading_rad, 0.0, 0, 0.0),
            TimedPose(end_min, pose.x_m, pose.y_m, pose.heading_rad, 0.0, 0, 0.0),
        ),
        path_length_m=0.0,
        minimum_clearance_m=0.0,
        certification_method=CertificationMethod.STATIONARY,
        certification_tolerance_m=1e-9,
        sample_period_s=max(1e-9, (end_min - start_min) * 60.0),
        approximation="stationary interval reconstructed by independent audit",
    )


def _interval_overlap(left_start: float, left_end: float, right_start: float, right_end: float) -> bool:
    return min(left_end, right_end) > max(left_start, right_start) + EPS


def _issue_checks(issues: Iterable[PhysicalAuditIssue]) -> dict[str, bool]:
    categories = [item.category for item in issues]
    return {
        "trajectory_integrity": not any(item.startswith("TRAJECTORY") for item in categories),
        "kinematics": not any(item.startswith("KINEMATICS") for item in categories),
        "static_geometry": not any(item.startswith("STATIC") for item in categories),
        "dynamic_geometry": not any(item.startswith("DYNAMIC") or item.startswith("STATIONARY") for item in categories),
        "engine_rear_clearance": not any(item.startswith("ENGINE") for item in categories),
        "vehicle_continuity": not any(
            item.startswith("VEHICLE")
            or item.startswith("TOW_")
            for item in categories
        ),
        "reservations": not any(item.startswith("RESERVATION") for item in categories),
        "location_qualification": not any(
            item.endswith("POSITION")
            or item.startswith("FREE_")
            for item in categories
        ),
        "state_transition_envelope": not any(item.startswith("STATE_TRANSITION") for item in categories),
    }


def _distance_at(trajectory: PhysicalTrajectory, time_min: float) -> float:
    points = trajectory.timed_poses
    if time_min <= points[0].time_min + EPS:
        return points[0].distance_m
    if time_min >= points[-1].time_min - EPS:
        return points[-1].distance_m
    for left, right in zip(points, points[1:]):
        if left.time_min - EPS <= time_min <= right.time_min + EPS:
            ratio = (time_min - left.time_min) / (right.time_min - left.time_min)
            return left.distance_m + ratio * (right.distance_m - left.distance_m)
    raise ValueError("time lies outside trajectory")


def _reservation_zones_independent(
    trajectory: PhysicalTrajectory,
    body: RigidBodySpec,
    spec: PhysicalPlanningSpec,
) -> set[str]:
    """Rebuild conservative grid coverage without trusting generator output."""

    envelopes = [
        trajectory_body_polygon(trajectory, body, item.time_min)
        for item in trajectory.timed_poses
    ]
    for left, right in zip(
        trajectory.timed_poses, trajectory.timed_poses[1:]
    ):
        left_shape = trajectory_body_polygon(
            trajectory, body, left.time_min
        )
        right_shape = trajectory_body_polygon(
            trajectory, body, right.time_min
        )
        travel = max(0.0, right.distance_m - left.distance_m)
        angle = abs(
            math.atan2(
                math.sin(right.heading_rad - left.heading_rad),
                math.cos(right.heading_rad - left.heading_rad),
            )
        )
        envelopes.append(
            left_shape.union(right_shape)
            .convex_hull.buffer(travel + _body_radius(body, trajectory.wing_state) * angle + 1e-9)
        )
    zones: set[str] = set()
    size = spec.conflict_zone_size_m
    for envelope in envelopes:
        min_x, min_y, max_x, max_y = envelope.bounds
        for ix in range(math.floor(min_x / size), math.floor(max_x / size) + 1):
            for iy in range(math.floor(min_y / size), math.floor(max_y / size) + 1):
                zones.add(f"grid:{ix}:{iy}")
    return zones


def _body_radius(body: RigidBodySpec, wing_state: str) -> float:
    return max(math.hypot(x, y) for x, y in body.outline_for(wing_state))


def _motion_bound(
    trajectory: PhysicalTrajectory,
    body: RigidBodySpec,
    start_min: float,
    end_min: float,
    *,
    extra_radius_m: float = 0.0,
) -> float:
    left = trajectory_pose_at(trajectory, start_min)
    right = trajectory_pose_at(trajectory, end_min)
    translation = max(
        math.hypot(right.x_m - left.x_m, right.y_m - left.y_m),
        abs(_distance_at(trajectory, end_min) - _distance_at(trajectory, start_min)),
    )
    angle = abs((right.heading_rad - left.heading_rad + math.pi) % math.tau - math.pi)
    return translation + (
        _body_radius(body, trajectory.wing_state) + extra_radius_m
    ) * angle


def _rear_interval_conflict(
    source: PhysicalTrajectory,
    source_body: RigidBodySpec,
    other: PhysicalTrajectory,
    other_body: RigidBodySpec,
    start_min: float,
    end_min: float,
    *,
    distance_m: float,
    tolerance_s: float,
    max_depth: int,
) -> tuple[bool, str]:
    """Fail-closed continuous check of a moving rear zone against one body."""

    pending = [(start_min, end_min, 0)]
    tolerance_min = max(EPS, tolerance_s / 60.0)
    while pending:
        left, right, depth = pending.pop()
        midpoint = 0.5 * (left + right)
        source_pose = trajectory_pose_at(source, midpoint)
        plume = rear_protection_polygon(
            source_body,
            source_pose,
            distance_m,
            wing_state=source.wing_state,
        )
        other_shape = trajectory_body_polygon(other, other_body, midpoint)
        if plume.intersects(other_shape):
            return True, f"rear protection intersects {other.entity_id} near {midpoint:.9f} min"
        slack = plume.distance(other_shape)
        bound = 0.5 * (
            _motion_bound(
                source,
                source_body,
                left,
                right,
                extra_radius_m=distance_m,
            )
            + _motion_bound(other, other_body, left, right)
        )
        if slack > bound + 1e-9:
            continue
        if depth >= max_depth or right - left <= tolerance_min:
            return True, "rear-protection interval could not be certified clear"
        middle = 0.5 * (left + right)
        pending.append((middle, right, depth + 1))
        pending.append((left, middle, depth + 1))
    return False, "clear"


def _rear_static_conflict(
    source: PhysicalTrajectory,
    source_body: RigidBodySpec,
    obstacle: Polygon,
    start_min: float,
    end_min: float,
    *,
    distance_m: float,
    tolerance_s: float,
    max_depth: int,
) -> tuple[bool, str]:
    pending = [(start_min, end_min, 0)]
    tolerance_min = max(EPS, tolerance_s / 60.0)
    while pending:
        left, right, depth = pending.pop()
        midpoint = 0.5 * (left + right)
        plume = rear_protection_polygon(
            source_body,
            trajectory_pose_at(source, midpoint),
            distance_m,
            wing_state=source.wing_state,
        )
        if plume.intersects(obstacle):
            return True, f"rear protection intersects static obstacle near {midpoint:.9f} min"
        slack = plume.distance(obstacle)
        bound = 0.5 * _motion_bound(
            source,
            source_body,
            left,
            right,
            extra_radius_m=distance_m,
        )
        if slack > bound + 1e-9:
            continue
        if depth >= max_depth or right - left <= tolerance_min:
            return True, "rear/static interval could not be certified clear"
        middle = 0.5 * (left + right)
        pending.append((middle, right, depth + 1))
        pending.append((left, middle, depth + 1))
    return False, "clear"


def audit_four_stage_physics(
    scenario: FourStageScenario,
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently rebuild the physical validity of one exported plan."""

    spec = _physics(scenario)
    if spec is None:
        return {
            "status": "NOT_APPLICABLE",
            "checks": {},
            "issues": [],
            "evidence": {"reason": "scenario has no P2 physical model"},
            "certification_boundary": {
                "continuous_certified": False,
                "sampled_only": False,
            },
        }

    issues: list[PhysicalAuditIssue] = []

    def fail(category: str, subject: str, detail: str) -> None:
        issues.append(PhysicalAuditIssue(category, subject, detail))

    raw_trajectories = _rows(
        plan,
        "movement_trajectories",
        "physical_trajectories",
    )
    trajectories: list[PhysicalTrajectory] = []
    bodies: dict[str, RigidBodySpec] = {}
    profiles: dict[str, Any] = {}
    seen_ids: set[str] = set()
    for row in raw_trajectories:
        subject = str(row.get("trajectory_id", "<missing>"))
        try:
            trajectory = _trajectory(row)
            body = _body(spec, trajectory)
            profile = _profile(spec, trajectory)
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            fail("TRAJECTORY_CONTRACT", subject, str(error))
            continue
        if trajectory.trajectory_id in seen_ids:
            fail("TRAJECTORY_ID", subject, "duplicate trajectory id")
            continue
        seen_ids.add(trajectory.trajectory_id)
        trajectories.append(trajectory)
        bodies[trajectory.trajectory_id] = body
        profiles[trajectory.trajectory_id] = profile

        persisted_digest = row.get(
            "trajectory_sha256",
            row.get("payload_sha256"),
        )
        if persisted_digest is None:
            fail(
                "TRAJECTORY_DIGEST",
                subject,
                "trajectory has no persisted payload digest",
            )
        else:
            if str(persisted_digest) != physical_fingerprint(
                trajectory.as_dict()
            ):
                fail(
                    "TRAJECTORY_DIGEST",
                    subject,
                    "persisted trajectory digest does not match its payload",
                )

        points = trajectory.timed_poses
        if len(points) < 2:
            fail("TRAJECTORY_TIME", subject, "trajectory needs at least two timed poses")
            continue
        if any(
            right.time_min <= left.time_min + EPS
            for left, right in zip(points, points[1:])
        ):
            fail("TRAJECTORY_TIME", subject, "timestamps are not strictly increasing")
        if abs(points[0].time_min - trajectory.start_min) > EPS or abs(
            points[-1].time_min - trajectory.end_min
        ) > EPS:
            fail(
                "TRAJECTORY_TIME",
                subject,
                "sample endpoints differ from declared trajectory interval",
            )
        if not _pose_close(
            PhysicalPose(points[0].x_m, points[0].y_m, points[0].heading_rad),
            trajectory.start_pose,
        ) or not _pose_close(
            PhysicalPose(points[-1].x_m, points[-1].y_m, points[-1].heading_rad),
            trajectory.end_pose,
        ):
            fail(
                "TRAJECTORY_ENDPOINT",
                subject,
                "timed poses do not match declared exact endpoints",
            )
        if any(
            right.distance_m < left.distance_m - EPS
            for left, right in zip(points, points[1:])
        ):
            fail("TRAJECTORY_DISTANCE", subject, "cumulative distance decreases")
        if abs(points[-1].distance_m - trajectory.path_length_m) > 1e-6:
            fail(
                "TRAJECTORY_DISTANCE",
                subject,
                "last cumulative distance differs from path length",
            )

        if any(point.speed_mps > profile.maximum_speed_mps + 1e-6 for point in points):
            fail("KINEMATICS_SPEED", subject, "maximum speed is exceeded")
        if any(point.speed_mps < -EPS for point in points):
            fail("KINEMATICS_SPEED", subject, "speed magnitude is negative")
        distance_to_reach_minimum = (
            profile.minimum_speed_mps * profile.minimum_speed_mps
            / profile.maximum_acceleration_mps2
        )
        if (
            profile.minimum_speed_mps > 0.0
            and trajectory.path_length_m >= distance_to_reach_minimum - 1e-6
            and max(point.speed_mps for point in points)
            < profile.minimum_speed_mps - 1e-6
        ):
            fail(
                "KINEMATICS_MINIMUM_SPEED",
                subject,
                "trajectory is long enough to reach the declared minimum cruise speed but never does",
            )
        for left, right in zip(points, points[1:]):
            elapsed_s = (right.time_min - left.time_min) * 60.0
            if elapsed_s <= 0.0:
                continue
            distance_delta = right.distance_m - left.distance_m
            if distance_delta < -EPS:
                continue
            average_from_speed = 0.5 * (
                left.speed_mps + right.speed_mps
            ) * elapsed_s
            integration_tolerance = (
                0.5
                * profile.maximum_acceleration_mps2
                * elapsed_s
                * elapsed_s
                + 1e-5
            )
            if (
                trajectory.certification_method
                is CertificationMethod.SAMPLED_ONLY
            ):
                if distance_delta / elapsed_s > profile.maximum_speed_mps + 1e-6:
                    fail(
                        "KINEMATICS_DISTANCE_SPEED",
                        subject,
                        "sampled displacement implies speed above the profile limit",
                    )
                    break
                center_distance = 0.5 * (
                    left.speed_mps + right.speed_mps
                ) * elapsed_s
                acceleration_area = (
                    0.25
                    * profile.maximum_acceleration_mps2
                    * elapsed_s
                    * elapsed_s
                )
                minimum_possible = max(
                    0.0, center_distance - acceleration_area
                )
                maximum_possible = center_distance + acceleration_area
                if (
                    distance_delta < minimum_possible - 1e-5
                    or distance_delta > maximum_possible + 1e-5
                ):
                    fail(
                        "KINEMATICS_DISTANCE_SPEED",
                        subject,
                        "sampled displacement is inconsistent with endpoint speeds and acceleration",
                    )
                    break
            elif abs(distance_delta - average_from_speed) > integration_tolerance:
                fail(
                    "KINEMATICS_DISTANCE_SPEED",
                    subject,
                    "distance increments are inconsistent with persisted speeds",
                )
                break
            acceleration = abs(right.speed_mps - left.speed_mps) / elapsed_s
            if acceleration > profile.maximum_acceleration_mps2 + 1e-5:
                fail(
                    "KINEMATICS_ACCELERATION",
                    subject,
                    "maximum acceleration is exceeded",
                )
                break
        if any(
            abs(segment.curvature_per_m)
            > 1.0 / profile.minimum_turn_radius_m + 1e-8
            for segment in trajectory.segments
        ):
            fail(
                "KINEMATICS_TURN_RADIUS",
                subject,
                "minimum turn radius is violated",
            )
        forward_only = trajectory.motion_mode in {
            MotionMode.TAXI_FORWARD.value,
            "RECOVER",
            "RECOVERY",
            "TAXI",
            "LAUNCH",
        }
        if (forward_only or not profile.allow_reverse) and (
            any(point.direction != 0 for point in points)
            or any(segment.signed_length_m < -EPS for segment in trajectory.segments)
        ):
            fail(
                "KINEMATICS_REVERSE",
                subject,
                "forward-only trajectory contains reverse motion",
            )

        method = (
            trajectory.certification_method.value
            if hasattr(trajectory.certification_method, "value")
            else str(trajectory.certification_method)
        )
        if trajectory.segments:
            path = _static_path(trajectory)
            if not _pose_close(
                PhysicalPose(path.end.x, path.end.y, path.end.theta),
                trajectory.end_pose,
            ):
                fail(
                    "TRAJECTORY_ENDPOINT",
                    subject,
                    "analytic segment endpoint differs from declared endpoint",
                )
            checker = _static_checker(spec, body, trajectory)
            if not checker.path_valid(path):
                fail(
                    "STATIC_COLLISION",
                    subject,
                    "conservative analytic sweep violates deck or static obstacle",
                )
            slacks = [
                checker.clearance_slack(
                    RoutePose(point.x_m, point.y_m, point.heading_rad)
                )
                for point in points
            ]
            step_bounds = [
                (right.distance_m - left.distance_m)
                + body.radius_m
                * abs(
                    (right.heading_rad - left.heading_rad + math.pi)
                    % math.tau
                    - math.pi
                )
                for left, right in zip(points, points[1:])
            ]
            independent_lower_bound = max(
                0.0,
                min(slacks) - 0.5 * max(step_bounds, default=0.0),
            )
            if (
                trajectory.minimum_clearance_m
                > independent_lower_bound + trajectory.certification_tolerance_m
            ):
                fail(
                    "TRAJECTORY_CLEARANCE",
                    subject,
                    "reported minimum clearance exceeds independent conservative lower bound",
                )
        elif method.upper() == "STATIONARY":
            checker = _static_checker(spec, body, trajectory)
            if not checker.pose_valid(trajectory.start_pose.route_pose()):
                fail(
                    "STATIC_COLLISION",
                    subject,
                    "stationary physical activity violates deck or obstacle",
                )
        elif method.upper() not in {
            "SAMPLED_ONLY",
            "DISCRETE_SAMPLING",
        }:
            fail(
                "TRAJECTORY_CERTIFICATION",
                subject,
                "continuous certification has no analytic segment evidence",
            )
        else:
            checker = _static_checker(spec, body, trajectory)
            for point in points:
                pose = RoutePose(point.x_m, point.y_m, point.heading_rad)
                if not checker.pose_valid(pose):
                    fail(
                        "STATIC_COLLISION",
                        subject,
                        "a sampled pose violates deck or static obstacle",
                    )
                    break

    activity_rows = {
        str(row["activity_id"]): row
        for row in _rows(plan, "activity_intervals")
        if row.get("status") == "COMPLETED"
    }
    by_activity: dict[str, list[PhysicalTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        activity_id = str(
            next(
                (
                    row.get("activity_id")
                    for row in raw_trajectories
                    if row.get("trajectory_id") == trajectory.trajectory_id
                ),
                "",
            )
        )
        by_activity[activity_id].append(trajectory)
        activity = activity_rows.get(activity_id)
        if activity is None:
            fail(
                "TRAJECTORY_ACTIVITY",
                trajectory.trajectory_id,
                "trajectory has no matching completed activity",
            )
        elif trajectory.start_min < float(activity["start_min"]) - EPS or trajectory.end_min > float(activity["end_min"]) + EPS:
            fail(
                "TRAJECTORY_ACTIVITY",
                trajectory.trajectory_id,
                "trajectory lies outside its activity interval",
            )

    movement_rows = [
        row
        for row in activity_rows.values()
        if row.get("action_type")
        in {
            ActionType.RECOVER.value,
            ActionType.MOVE.value,
            ActionType.LAUNCH.value,
        }
    ]
    for row in movement_rows:
        activity_id = str(row["activity_id"])
        aircraft_id = str(row["aircraft_id"])
        if row.get("planning_status") != "SUCCESS":
            fail(
                "TRAJECTORY_ACTIVITY",
                activity_id,
                "executed movement lacks structured SUCCESS planning evidence",
            )
        if not row.get("physical_candidate_id") or not row.get(
            "execution_validation_id"
        ):
            fail(
                "TRAJECTORY_REVALIDATION",
                activity_id,
                "movement lacks candidate and execution revalidation identities",
            )
        attached = by_activity.get(activity_id, ())
        aircraft_tracks = [item for item in attached if item.entity_id == aircraft_id]
        if len(aircraft_tracks) != 1:
            fail(
                "TRAJECTORY_ACTIVITY",
                activity_id,
                "movement needs exactly one aircraft trajectory",
            )
        if row.get("movement_mode") in {
            MotionMode.TOW_TYPE_1.value,
            MotionMode.TOW_TYPE_2.value,
        }:
            vehicle_id = str(row.get("vehicle_id"))
            if not any(item.entity_id == vehicle_id for item in attached):
                fail(
                    "VEHICLE_TRAJECTORY",
                    activity_id,
                    "tow movement has no persisted vehicle trajectory",
                )

    # Bind every physical towing trajectory to the four business subphases,
    # then independently recheck the attached aircraft/vehicle joint envelope.
    tow_phase_rows = _rows(plan, "tow_subphase_intervals")
    trajectory_by_id = {item.trajectory_id: item for item in trajectories}
    phase_order = {
        name: index
        for index, name in enumerate(
            ("EMPTY_APPROACH", "ATTACH", "TOW", "DETACH")
        )
    }
    for row in movement_rows:
        if row.get("movement_mode") not in {
            MotionMode.TOW_TYPE_1.value,
            MotionMode.TOW_TYPE_2.value,
        }:
            continue
        activity_id = str(row["activity_id"])
        aircraft_id = str(row["aircraft_id"])
        vehicle_id = str(row.get("vehicle_id"))
        phases = sorted(
            (
                item
                for item in tow_phase_rows
                if str(item.get("activity_id")) == activity_id
            ),
            key=lambda item: phase_order.get(str(item.get("subphase")), 99),
        )
        if [str(item.get("subphase")) for item in phases] != list(
            phase_order
        ):
            fail(
                "TOW_PHASE_TRAJECTORY",
                activity_id,
                "physical tow evidence does not contain the four ordered subphases",
            )
            continue
        for phase in phases:
            phase_name = str(phase["subphase"])
            identifiers = tuple(
                str(item) for item in phase.get("trajectory_ids", ())
            )
            expected_count = 2 if phase_name == "TOW" else 1
            if len(identifiers) != expected_count or any(
                item not in trajectory_by_id for item in identifiers
            ):
                fail(
                    "TOW_PHASE_TRAJECTORY",
                    f"{activity_id}:{phase_name}",
                    "subphase trajectory identities are missing or incomplete",
                )
                continue
            bound = [trajectory_by_id[item] for item in identifiers]
            if any(
                item not in by_activity.get(activity_id, ())
                or abs(item.start_min - float(phase["start_min"])) > EPS
                or abs(item.end_min - float(phase["end_min"])) > EPS
                for item in bound
            ):
                fail(
                    "TOW_PHASE_TRAJECTORY",
                    f"{activity_id}:{phase_name}",
                    "subphase interval does not match its persisted trajectories",
                )
            expected_entities = (
                {aircraft_id, vehicle_id}
                if phase_name == "TOW"
                else {vehicle_id}
            )
            if {item.entity_id for item in bound} != expected_entities:
                fail(
                    "TOW_PHASE_TRAJECTORY",
                    f"{activity_id}:{phase_name}",
                    "subphase trajectories bind the wrong entities",
                )

        tow_phase = next(item for item in phases if item["subphase"] == "TOW")
        aircraft_track = next(
            (
                trajectory_by_id[str(item)]
                for item in tow_phase.get("trajectory_ids", ())
                if str(item) in trajectory_by_id
                and trajectory_by_id[str(item)].entity_id == aircraft_id
            ),
            None,
        )
        if aircraft_track is not None:
            aircraft_body = spec.aircraft_body(
                aircraft_id, aircraft_track.wing_state
            )
            vehicle_body = spec.vehicle_body(vehicle_id)
            offset = (
                Polygon(aircraft_body.outline_xy_m).bounds[2]
                - Polygon(vehicle_body.outline_xy_m).bounds[0]
                + spec.clearance_m
                + spec.certification_tolerance_m
            )
            vehicle_local = tuple(
                (x + offset, y) for x, y in vehicle_body.outline_xy_m
            )
            joint = Polygon(aircraft_body.outline_xy_m).union(
                Polygon(vehicle_local)
            ).convex_hull
            joint_outline = tuple(
                (float(x), float(y))
                for x, y in list(joint.exterior.coords)[:-1]
            )
            joint_checker = CollisionChecker(
                Polygon(spec.deck_polygon_xy_m),
                joint_outline,
                tuple(
                    SceneObstacle(
                        item.obstacle_id,
                        Polygon(item.polygon_xy_m),
                        False,
                    )
                    for item in spec.static_obstacles
                ),
                spec.clearance_m,
            )
            if not joint_checker.path_valid(_static_path(aircraft_track)):
                fail(
                    "TOW_JOINT_ENVELOPE",
                    activity_id,
                    "attached aircraft/vehicle joint envelope is not statically valid",
                )
            vehicle_track = next(
                (
                    trajectory_by_id[str(item)]
                    for item in tow_phase.get("trajectory_ids", ())
                    if str(item) in trajectory_by_id
                    and trajectory_by_id[str(item)].entity_id == vehicle_id
                ),
                None,
            )
            if vehicle_track is None:
                fail(
                    "TOW_HITCH_TRANSFORM",
                    activity_id,
                    "tow phase lacks the attached vehicle trajectory",
                )
            else:
                for timed in vehicle_track.timed_poses:
                    aircraft_pose = trajectory_pose_at(
                        aircraft_track, timed.time_min
                    )
                    expected = PhysicalPose(
                        aircraft_pose.x_m
                        + offset * math.cos(aircraft_pose.heading_rad),
                        aircraft_pose.y_m
                        + offset * math.sin(aircraft_pose.heading_rad),
                        aircraft_pose.heading_rad,
                    )
                    if not _pose_close(timed.pose, expected):
                        fail(
                            "TOW_HITCH_TRANSFORM",
                            activity_id,
                            "vehicle pose violates the declared rigid hitch transform",
                        )
                        break

        detach_end = float(phases[-1]["end_min"])
        clear_tracks = [
            item
            for item in by_activity.get(activity_id, ())
            if item.entity_id == vehicle_id
            and item.start_min >= detach_end - EPS
            and "POST_DETACH_CLEAR" in item.motion_mode
        ]
        try:
            clear_location = spec.clear_location_for_vehicle(vehicle_id)
        except (KeyError, StopIteration):
            clear_location = None
        if (
            len(clear_tracks) != 1
            or abs(clear_tracks[0].start_min - detach_end) > EPS
            or abs(clear_tracks[0].end_min - float(row["end_min"])) > EPS
            or clear_location is None
            or not _pose_close(clear_tracks[0].end_pose, clear_location.pose)
        ):
            fail(
                "VEHICLE_CLEARANCE",
                activity_id,
                "post-detach vehicle clear trajectory is missing or discontinuous",
            )

    # Simultaneous moving entities are independently checked with the shared
    # fail-closed conservative relative-motion implementation.
    dynamic_checks = 0
    trajectory_activity = {
        trajectory.trajectory_id: activity_id
        for activity_id, activity_trajectories in by_activity.items()
        for trajectory in activity_trajectories
    }
    for index, left in enumerate(trajectories):
        for right in trajectories[index + 1 :]:
            if left.entity_id == right.entity_id or not _interval_overlap(
                left.start_min,
                left.end_min,
                right.start_min,
                right.end_min,
            ):
                continue
            same_tow_activity = (
                trajectory_activity.get(left.trajectory_id)
                == trajectory_activity.get(right.trajectory_id)
                and {left.entity_kind, right.entity_kind}
                == {"AIRCRAFT", "VEHICLE"}
                and "TOW_" in left.motion_mode
                and "TOW_" in right.motion_mode
            )
            if same_tow_activity:
                # The declared attached pair is checked as a conservative
                # joint body against every external entity and obstacle.
                continue
            dynamic_checks += 1
            conflict, detail = trajectories_conflict(
                left,
                bodies[left.trajectory_id],
                right,
                bodies[right.trajectory_id],
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "DYNAMIC_COLLISION",
                    f"{left.trajectory_id}|{right.trajectory_id}",
                    detail,
                )

    locations = _site_poses(scenario, spec, plan)
    site_rows = _rows(plan, "site_intervals")
    aircraft_body_by_id = {item.entity_id: item for item in spec.aircraft_bodies}

    # A moving aircraft/vehicle must also remain clear of every aircraft that
    # is continuously stationary in an overlapping site interval.
    stationary_checks = 0
    for moving in trajectories:
        for interval in site_rows:
            other_id = str(interval.get("aircraft_id"))
            if other_id == moving.entity_id or other_id not in aircraft_body_by_id:
                continue
            site_id = str(interval.get("site_id"))
            if site_id not in locations:
                fail(
                    "STATIONARY_POSITION",
                    site_id,
                    "site occupancy has no physical pose",
                )
                continue
            start = max(moving.start_min, float(interval["start_min"]))
            end = min(moving.end_min, float(interval["end_min"]))
            if end <= start + EPS:
                continue
            stationary_checks += 1
            wing_state = str(
                interval.get(
                    "wing_state",
                    next(
                        item.initial_wing_state.value
                        for item in scenario.aircraft
                        if item.aircraft_id == other_id
                    ),
                )
            )
            stationary = _stationary_trajectory(
                entity_id=other_id,
                start_min=start,
                end_min=end,
                pose=locations[site_id],
                wing_state=wing_state,
            )
            conflict, detail = trajectories_conflict(
                moving,
                bodies[moving.trajectory_id],
                stationary,
                aircraft_body_by_id[other_id],
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATIONARY_COLLISION",
                    f"{moving.trajectory_id}|{other_id}@{site_id}",
                    detail,
                )

    # Actual entity poses must be continuous across adjacent trajectories and
    # a physical entity cannot execute two trajectories simultaneously.
    by_entity: dict[str, list[PhysicalTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        by_entity[trajectory.entity_id].append(trajectory)
    for entity_id, values in by_entity.items():
        ordered = sorted(
            values,
            key=lambda item: (item.start_min, item.end_min, item.trajectory_id),
        )
        for left, right in zip(ordered, ordered[1:]):
            if right.start_min < left.end_min - EPS:
                fail(
                    "VEHICLE_CAPACITY"
                    if right.entity_kind.upper() in {"VEHICLE", "TRACTOR"}
                    else "DYNAMIC_ENTITY_CAPACITY",
                    entity_id,
                    "entity has overlapping physical trajectories",
                )
            if abs(right.start_min - left.end_min) <= EPS and not _pose_close(
                left.end_pose,
                right.start_pose,
            ):
                fail(
                    "VEHICLE_CONTINUITY"
                    if right.entity_kind.upper() in {"VEHICLE", "TRACTOR"}
                    else "DYNAMIC_AIRCRAFT_CONTINUITY",
                    entity_id,
                    "adjacent trajectory endpoint poses are discontinuous",
                )

    # Reconstruct every idle-vehicle interval from its initial declared pose
    # and the actual endpoints of its trajectories.  Vehicles therefore keep
    # volume while waiting; they are never silently reduced to points.
    plan_horizon = max(
        [
            *(float(row["end_min"]) for row in activity_rows.values()),
            *(item.end_min for item in trajectories),
            0.0,
        ]
    )
    idle_vehicle_parts: list[tuple[PhysicalTrajectory, RigidBodySpec]] = []
    vehicle_bodies = {item.entity_id: item for item in spec.vehicle_bodies}
    for vehicle in scenario.vehicles:
        body = vehicle_bodies.get(vehicle.vehicle_id)
        if body is None:
            fail(
                "VEHICLE_BODY",
                vehicle.vehicle_id,
                "declared vehicle has no non-zero physical body",
            )
            continue
        if vehicle.initial_location_id not in locations:
            fail(
                "VEHICLE_POSITION",
                vehicle.vehicle_id,
                "vehicle initial location has no physical pose",
            )
            continue
        cursor = 0.0
        current_pose = locations[vehicle.initial_location_id]
        vehicle_tracks = sorted(
            by_entity.get(vehicle.vehicle_id, ()),
            key=lambda item: (item.start_min, item.end_min),
        )
        for track in vehicle_tracks:
            if not _pose_close(current_pose, track.start_pose):
                fail(
                    "VEHICLE_CONTINUITY",
                    vehicle.vehicle_id,
                    "vehicle trajectory does not begin at its actual prior pose",
                )
            if track.start_min > cursor + EPS:
                idle_vehicle_parts.append(
                    (
                        _stationary_trajectory(
                            entity_id=vehicle.vehicle_id,
                            entity_kind="VEHICLE",
                            start_min=cursor,
                            end_min=track.start_min,
                            pose=current_pose,
                            wing_state="NOT_APPLICABLE",
                        ),
                        body,
                    )
                )
            cursor = max(cursor, track.end_min)
            current_pose = track.end_pose
        if plan_horizon > cursor + EPS:
            idle_vehicle_parts.append(
                (
                    _stationary_trajectory(
                        entity_id=vehicle.vehicle_id,
                        entity_kind="VEHICLE",
                        start_min=cursor,
                        end_min=plan_horizon,
                        pose=current_pose,
                        wing_state="NOT_APPLICABLE",
                    ),
                    body,
                )
            )

    for idle, idle_body in idle_vehicle_parts:
        idle_shape = trajectory_body_polygon(idle, idle_body, idle.start_min)
        if not Polygon(spec.deck_polygon_xy_m).covers(idle_shape) or any(
            Polygon(item.polygon_xy_m).intersects(idle_shape)
            for item in spec.static_obstacles
        ):
            fail(
                "STATIC_VEHICLE_COLLISION",
                idle.entity_id,
                "idle vehicle violates deck or static obstacle geometry",
            )
        for moving in trajectories:
            if moving.entity_id == idle.entity_id or not _interval_overlap(
                idle.start_min,
                idle.end_min,
                moving.start_min,
                moving.end_min,
            ):
                continue
            stationary_checks += 1
            conflict, detail = trajectories_conflict(
                moving,
                bodies[moving.trajectory_id],
                idle,
                idle_body,
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATIONARY_VEHICLE_COLLISION",
                    f"{moving.trajectory_id}|{idle.entity_id}",
                    detail,
                )
    for index, (left, left_body) in enumerate(idle_vehicle_parts):
        for right, right_body in idle_vehicle_parts[index + 1 :]:
            if left.entity_id == right.entity_id or not _interval_overlap(
                left.start_min,
                left.end_min,
                right.start_min,
                right.end_min,
            ):
                continue
            stationary_checks += 1
            conflict, detail = trajectories_conflict(
                left,
                left_body,
                right,
                right_body,
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATIONARY_VEHICLE_COLLISION",
                    f"{left.entity_id}|{right.entity_id}",
                    detail,
                )

    # Match movement start/end poses to the actual origin/destination and
    # independently check recovery/free-point and launch-site qualification.
    free_locations = {
        identity
        for identity in locations
        if identity.startswith("FREE:")
        or identity.startswith("FREE_RECOVERY:")
    }
    for row in movement_rows:
        activity_id = str(row["activity_id"])
        aircraft_id = str(row["aircraft_id"])
        aircraft_track = next(
            (
                item
                for item in by_activity.get(activity_id, ())
                if item.entity_id == aircraft_id
            ),
            None,
        )
        if aircraft_track is None:
            continue
        origin_id = str(row.get("origin_id"))
        destination_id = str(row.get("destination_id"))
        if origin_id in locations and not _pose_close(
            aircraft_track.start_pose,
            locations[origin_id],
        ):
            fail(
                "TRAJECTORY_ENDPOINT",
                activity_id,
                "trajectory does not start at its actual origin pose",
            )
        if destination_id in locations and not _pose_close(
            aircraft_track.end_pose,
            locations[destination_id],
        ):
            fail(
                "TRAJECTORY_ENDPOINT",
                activity_id,
                "trajectory does not end at its actual destination pose",
            )
        if row.get("action_type") == ActionType.RECOVER.value:
            if not _pose_close(
                aircraft_track.start_pose, spec.recovery_entry_pose
            ):
                fail(
                    "RECOVERY_POSITION",
                    aircraft_id,
                    "recovery trajectory does not start at the configured ideal point",
                )
            if destination_id in free_locations and len(scenario.aircraft) <= 12:
                fail(
                    "RECOVERY_POSITION",
                    aircraft_id,
                    "free recovery is forbidden for fleet size <= 12",
                )
            elif destination_id not in free_locations:
                site = next(
                    (
                        item
                        for item in scenario.sites
                        if item.site_id == destination_id
                    ),
                    None,
                )
                if site is None or Stage.RECOVERY not in site.supported_stages:
                    fail(
                        "RECOVERY_POSITION",
                        aircraft_id,
                        "recovery destination is not a qualified formal site",
                    )
            if destination_id in free_locations:
                body = aircraft_body_by_id[aircraft_id].for_wing(
                    aircraft_track.wing_state
                )
                footprint = trajectory_body_polygon(
                    aircraft_track,
                    body,
                    aircraft_track.end_min,
                )
                regions = [Polygon(item) for item in spec.free_recovery_regions]
                if not any(region.covers(footprint) for region in regions):
                    fail(
                        "FREE_RECOVERY_POSITION",
                        aircraft_id,
                        "free recovery footprint is outside every allowed region",
                    )
                if any(
                    Polygon(item).intersects(footprint)
                    for item in spec.reserved_regions
                ):
                    fail(
                        "FREE_RECOVERY_RESERVED_REGION",
                        aircraft_id,
                        "free recovery footprint intrudes into a reserved region",
                    )
                reachability = str(row.get("free_exit_reachability"))
                if reachability not in {"SUCCESS", "UNKNOWN"}:
                    fail(
                        "FREE_EXIT_REACHABILITY",
                        aircraft_id,
                        "executed free point lacks SUCCESS/UNKNOWN exit semantics",
                    )
                if reachability == "SUCCESS":
                    support_id = row.get(
                        "free_nearest_support_location_id"
                    )
                    if support_id not in locations:
                        fail(
                            "FREE_EXIT_REACHABILITY",
                            aircraft_id,
                            "SUCCESS exit evidence has no physical support target",
                        )
                    else:
                        support_site = next(
                            (
                                item
                                for item in scenario.sites
                                if item.site_id == support_id
                                and Stage.SUPPORT in item.supported_stages
                                and (
                                    not item.compatible_aircraft_ids
                                    or aircraft_id
                                    in item.compatible_aircraft_ids
                                )
                            ),
                            None,
                        )
                        support_operations = [
                            item
                            for item in scenario.operations
                            if item.aircraft_id == aircraft_id
                            and item.stage is Stage.SUPPORT
                            and item.required
                        ]
                        resource_by_id = {
                            item.resource_id: item
                            for item in scenario.resources
                        }
                        if support_site is not None and support_operations:
                            qualified = any(
                                (
                                    not operation.eligible_site_ids
                                    or support_id
                                    in operation.eligible_site_ids
                                )
                                and all(
                                    not resource_by_id[resource_id].site_ids
                                    or support_id
                                    in resource_by_id[resource_id].site_ids
                                    for resource_id in operation.resource_ids
                                )
                                for operation in support_operations
                            )
                            if not qualified:
                                support_site = None
                        if support_site is None:
                            fail(
                                "FREE_EXIT_REACHABILITY",
                                aircraft_id,
                                "SUCCESS exit target is not a qualified support site",
                            )
                        else:
                            replay = FourStagePhysicalPlanner(spec).plan(
                                PhysicalMoveRequest(
                                    request_id=(
                                        f"audit-free-exit:{aircraft_id}:"
                                        f"{support_id}"
                                    ),
                                    action_type="MOVE",
                                    aircraft_id=aircraft_id,
                                    movement_mode="TAXI_FORWARD",
                                    start_pose=aircraft_track.end_pose,
                                    goal_pose=locations[str(support_id)],
                                    start_time_min=aircraft_track.end_min,
                                    wing_state=aircraft_track.wing_state,
                                    engine_state=aircraft_track.engine_state,
                                    state_revision=0,
                                    state_fingerprint="independent-audit",
                                    target_location_id=str(support_id),
                                )
                            )
                            if replay.status.value != "SUCCESS":
                                fail(
                                    "FREE_EXIT_REACHABILITY",
                                    aircraft_id,
                                    "SUCCESS exit route cannot be independently reproduced",
                                )
        if row.get("action_type") == ActionType.LAUNCH.value:
            site = next(
                (item for item in scenario.sites if item.site_id == origin_id),
                None,
            )
            if site is None or Stage.PRELAUNCH not in site.supported_stages:
                fail(
                    "LAUNCH_POSITION",
                    aircraft_id,
                    "launch did not start from a qualified prelaunch site",
                )
            if not _pose_close(aircraft_track.end_pose, spec.launch_exit_pose):
                fail(
                    "LAUNCH_POSITION",
                    aircraft_id,
                    "launch trajectory does not finish at the configured exit pose",
                )

    # Conflict reservations are recomputed from the body sweep and compared
    # with the persisted interval graph.  A static cache hit is irrelevant.
    raw_reservations = _rows(
        plan,
        "physical_reservations",
        "conflict_reservations",
    )
    reservations: list[PhysicalReservation] = []
    for row in raw_reservations:
        try:
            reservations.append(_reservation(row))
        except (TypeError, ValueError, KeyError) as error:
            fail(
                "RESERVATION_CONTRACT",
                str(row.get("reservation_id", "<missing>")),
                str(error),
            )
    for trajectory in trajectories:
        expected_zones = set(
            _reservation_zones_independent(
                trajectory,
                bodies[trajectory.trajectory_id],
                spec,
            )
        )
        matching = [
            item
            for item in reservations
            if trajectory.trajectory_id in item.trajectory_ids
            and (
                item.protection_type.value
                if hasattr(item.protection_type, "value")
                else str(item.protection_type)
            ).upper() in {
                "MOVEMENT",
                "MOTION",
                "CONFLICT_ZONE",
                "TRAJECTORY",
            }
        ]
        if not matching:
            fail(
                "RESERVATION_MISSING",
                trajectory.trajectory_id,
                "trajectory has no persisted conflict reservation",
            )
            continue
        if not any(
            abs(item.start_min - trajectory.start_min) <= EPS
            and abs(item.end_min - trajectory.end_min) <= EPS
            and trajectory.entity_id in item.entity_ids
            for item in matching
        ):
            fail(
                "RESERVATION_INTERVAL",
                trajectory.trajectory_id,
                "reservation does not cover exact trajectory time/entity",
            )
        actual_zones = {
            zone_id
            for item in matching
            for zone_id in item.conflict_zone_ids
        }
        if not expected_zones <= actual_zones:
            fail(
                "RESERVATION_ZONE",
                trajectory.trajectory_id,
                "reservation omits independently reconstructed conflict zones",
            )
        if any(abs(item.next_release_min - item.end_min) > EPS for item in matching):
            fail(
                "RESERVATION_RELEASE",
                trajectory.trajectory_id,
                "next release time disagrees with reservation intervals",
            )
        if (
            trajectory.entity_kind == "AIRCRAFT"
            and trajectory.engine_state
            in {"STARTING", "WARMING", "RUNNING", "STOPPING"}
        ):
            rear_body = rear_protection_body(
                spec.aircraft_body(trajectory.entity_id),
                spec.rear_clearance_m,
                wing_state=trajectory.wing_state,
            )
            expected_rear_zones = set(
                _reservation_zones_independent(trajectory, rear_body, spec)
            )
            rear_rows = [
                item
                for item in reservations
                if trajectory.trajectory_id in item.trajectory_ids
                and item.protection_type.value == "ENGINE_REAR_20M"
            ]
            if not rear_rows:
                fail(
                    "ENGINE_REAR_RESERVATION",
                    trajectory.trajectory_id,
                    "engine-on trajectory has no rear-protection reservation",
                )
            elif not any(
                abs(item.start_min - trajectory.start_min) <= EPS
                and abs(item.end_min - trajectory.end_min) <= EPS
                and trajectory.entity_id in item.entity_ids
                and expected_rear_zones <= set(item.conflict_zone_ids)
                for item in rear_rows
            ):
                fail(
                    "ENGINE_REAR_RESERVATION",
                    trajectory.trajectory_id,
                    "rear-protection reservation omits time/entity/zones",
                )

    # Rebuild engine-on windows from initial state plus actual state-change and
    # launch intervals.  Protection starts with recovery for an initially
    # running engine, at START_ENGINE/WARM_UP start otherwise, and ends only at
    # SHUTDOWN completion or system departure.
    transition_rows = _rows(plan, "state_transition_intervals")
    actual_engine_rows = sorted(
        _rows(plan, "engine_protection_intervals"),
        key=lambda row: (
            str(row.get("aircraft_id")),
            float(row.get("start_min", 0.0)),
        ),
    )
    expected_engine_rows: list[dict[str, Any]] = []
    movement_by_aircraft: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in movement_rows:
        movement_by_aircraft[str(row["aircraft_id"])].append(row)
    for aircraft in scenario.aircraft:
        aircraft_id = aircraft.aircraft_id
        movements = sorted(
            movement_by_aircraft.get(aircraft_id, ()),
            key=lambda row: float(row["start_min"]),
        )
        recovery = next(
            (
                row
                for row in movements
                if row.get("action_type") == ActionType.RECOVER.value
            ),
            None,
        )
        active = aircraft.initial_engine_state.value == "RUNNING"
        opened = float(recovery["start_min"]) if active and recovery else None
        changes = sorted(
            (
                row
                for row in transition_rows
                if str(row.get("aircraft_id")) == aircraft_id
            ),
            key=lambda row: (float(row["start_min"]), float(row["end_min"])),
        )
        for change in changes:
            kind = str(change.get("state_change"))
            start = float(change["start_min"])
            end = float(change["end_min"])
            if kind in {StateChangeType.START_ENGINE.value, StateChangeType.WARM_UP.value}:
                if not active:
                    active = True
                    opened = start
            elif kind == StateChangeType.SHUTDOWN.value and active:
                assert opened is not None
                expected_engine_rows.append(
                    {
                        "aircraft_id": aircraft_id,
                        "start_min": opened,
                        "end_min": end,
                    }
                )
                active = False
                opened = None
        launch = next(
            (
                row
                for row in movements
                if row.get("action_type") == ActionType.LAUNCH.value
            ),
            None,
        )
        if active and opened is not None and launch is not None:
            expected_engine_rows.append(
                {
                    "aircraft_id": aircraft_id,
                    "start_min": opened,
                    "end_min": float(launch["end_min"]),
                }
            )

    def engine_key(row: Mapping[str, Any]) -> tuple[str, float, float]:
        return (
            str(row.get("aircraft_id")),
            round(float(row["start_min"]), 9),
            round(float(row["end_min"]), 9),
        )

    if {engine_key(row) for row in actual_engine_rows} != {
        engine_key(row) for row in expected_engine_rows
    }:
        fail(
            "ENGINE_PROTECTION_INTERVAL",
            "engine",
            "persisted protection windows differ from replayed engine state",
        )

    # Build pose evidence for the rear-zone source and every protected object.
    rear_checks = 0
    maximum_speed = max(
        (item.maximum_speed_mps for item in spec.kinematic_profiles),
        default=1.0,
    )
    tolerance_s = max(
        1e-6,
        float(spec.certification_tolerance_m) / maximum_speed,
    )
    max_depth = 30
    for window in expected_engine_rows:
        aircraft_id = str(window["aircraft_id"])
        start = float(window["start_min"])
        end = float(window["end_min"])
        source_body = aircraft_body_by_id.get(aircraft_id)
        if source_body is None:
            fail(
                "ENGINE_PROTECTION_BODY",
                aircraft_id,
                "source aircraft has no physical body",
            )
            continue
        source_parts: list[PhysicalTrajectory] = [
            item
            for item in by_entity.get(aircraft_id, ())
            if _interval_overlap(start, end, item.start_min, item.end_min)
        ]
        for interval in site_rows:
            if str(interval.get("aircraft_id")) != aircraft_id:
                continue
            part_start = max(start, float(interval["start_min"]))
            part_end = min(end, float(interval["end_min"]))
            site_id = str(interval.get("site_id"))
            if part_end <= part_start + EPS or site_id not in locations:
                continue
            source_parts.append(
                _stationary_trajectory(
                    entity_id=aircraft_id,
                    start_min=part_start,
                    end_min=part_end,
                    pose=locations[site_id],
                    wing_state=str(
                        interval.get("wing_state", WingState.UNFOLDED.value)
                    ),
                )
            )
        if not source_parts:
            fail(
                "ENGINE_PROTECTION_POSE",
                aircraft_id,
                "engine-on window has no trajectory or site-pose evidence",
            )
            continue

        other_parts: list[tuple[PhysicalTrajectory, RigidBodySpec]] = []
        for item in trajectories:
            if item.entity_id != aircraft_id and _interval_overlap(
                start,
                end,
                item.start_min,
                item.end_min,
            ):
                other_parts.append((item, bodies[item.trajectory_id]))
        for interval in site_rows:
            other_id = str(interval.get("aircraft_id"))
            if other_id == aircraft_id or other_id not in aircraft_body_by_id:
                continue
            part_start = max(start, float(interval["start_min"]))
            part_end = min(end, float(interval["end_min"]))
            site_id = str(interval.get("site_id"))
            if part_end <= part_start + EPS or site_id not in locations:
                continue
            other_parts.append(
                (
                    _stationary_trajectory(
                        entity_id=other_id,
                        start_min=part_start,
                        end_min=part_end,
                        pose=locations[site_id],
                        wing_state=str(
                            interval.get("wing_state", WingState.UNFOLDED.value)
                        ),
                    ),
                    aircraft_body_by_id[other_id],
                )
            )
        other_parts.extend(
            (idle, idle_body)
            for idle, idle_body in idle_vehicle_parts
            if _interval_overlap(
                start,
                end,
                idle.start_min,
                idle.end_min,
            )
        )

        for source in source_parts:
            rear_body = rear_protection_body(
                source_body,
                spec.rear_clearance_m,
                wing_state=source.wing_state,
            )
            rear_deck_checker = CollisionChecker(
                Polygon(spec.deck_polygon_xy_m),
                rear_body.outline_xy_m,
                (),
                0.0,
            )
            rear_path_valid = (
                rear_deck_checker.path_valid(_static_path(source))
                if source.segments
                else all(
                    rear_deck_checker.pose_valid(item.pose.route_pose())
                    for item in source.timed_poses
                )
            )
            if not rear_path_valid:
                fail(
                    "ENGINE_REAR_DECK_CLEARANCE",
                    aircraft_id,
                    "engine rear protection zone leaves the deck boundary",
                )
            for obstacle_spec in spec.static_obstacles:
                if not obstacle_spec.check_engine_rear:
                    continue
                rear_checks += 1
                conflict, detail = _rear_static_conflict(
                    source,
                    source_body,
                    Polygon(obstacle_spec.polygon_xy_m),
                    max(source.start_min, start),
                    min(source.end_min, end),
                    distance_m=spec.rear_clearance_m,
                    tolerance_s=tolerance_s,
                    max_depth=max_depth,
                )
                if conflict:
                    fail(
                        "ENGINE_REAR_STATIC_CLEARANCE",
                        f"{aircraft_id}|{obstacle_spec.obstacle_id}",
                        detail,
                    )
            for other, other_body in other_parts:
                overlap_start = max(source.start_min, other.start_min, start)
                overlap_end = min(source.end_min, other.end_min, end)
                if overlap_end <= overlap_start + EPS:
                    continue
                rear_checks += 1
                conflict, detail = _rear_interval_conflict(
                    source,
                    source_body,
                    other,
                    other_body,
                    overlap_start,
                    overlap_end,
                    distance_m=spec.rear_clearance_m,
                    tolerance_s=tolerance_s,
                    max_depth=max_depth,
                )
                if conflict:
                    fail(
                        "ENGINE_REAR_CLEARANCE",
                        f"{aircraft_id}|{other.entity_id}",
                        detail,
                    )

    # Folding/unfolding is checked with the physical contract's conservative
    # transition outline, not merely the final wing-state label.
    deck = Polygon(spec.deck_polygon_xy_m)
    obstacles = [Polygon(item.polygon_xy_m) for item in spec.static_obstacles]
    for row in transition_rows:
        kind = str(row.get("state_change"))
        if kind not in {StateChangeType.FOLD.value, StateChangeType.UNFOLD.value}:
            continue
        aircraft_id = str(row.get("aircraft_id"))
        site_id = str(row.get("site_id"))
        body = aircraft_body_by_id.get(aircraft_id)
        if body is None or site_id not in locations:
            fail(
                "STATE_TRANSITION_POSITION",
                aircraft_id,
                "wing transition lacks body or physical site pose",
            )
            continue
        folded = Polygon(body.outline_for(WingState.FOLDED.value))
        unfolded = Polygon(body.outline_for(WingState.UNFOLDED.value))
        local_envelope = folded.union(unfolded).convex_hull
        pose = locations[site_id]
        envelope = translate(
            rotate(
                local_envelope,
                math.degrees(pose.heading_rad),
                origin=(0.0, 0.0),
            ),
            pose.x_m,
            pose.y_m,
        )
        if not deck.covers(envelope) or any(
            obstacle.intersects(envelope) for obstacle in obstacles
        ):
            fail(
                "STATE_TRANSITION_COLLISION",
                aircraft_id,
                "fold/unfold conservative envelope violates static geometry",
            )
        transition_start = float(row["start_min"])
        transition_end = float(row["end_min"])
        transition_body = body.for_wing("TRANSITION")
        transition_track = _stationary_trajectory(
            entity_id=aircraft_id,
            start_min=transition_start,
            end_min=transition_end,
            pose=pose,
            wing_state="TRANSITION",
        )
        for other in trajectories:
            if other.entity_id == aircraft_id or not _interval_overlap(
                transition_start,
                transition_end,
                other.start_min,
                other.end_min,
            ):
                continue
            conflict, detail = trajectories_conflict(
                transition_track,
                transition_body,
                other,
                bodies[other.trajectory_id],
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATE_TRANSITION_DYNAMIC_COLLISION",
                    f"{aircraft_id}|{other.entity_id}",
                    detail,
                )
        for other_interval in site_rows:
            other_id = str(other_interval.get("aircraft_id"))
            other_site = str(other_interval.get("site_id"))
            if (
                other_id == aircraft_id
                or other_id not in aircraft_body_by_id
                or other_site not in locations
            ):
                continue
            overlap_start = max(
                transition_start,
                float(other_interval["start_min"]),
            )
            overlap_end = min(
                transition_end,
                float(other_interval["end_min"]),
            )
            if overlap_end <= overlap_start + EPS:
                continue
            other_track = _stationary_trajectory(
                entity_id=other_id,
                start_min=overlap_start,
                end_min=overlap_end,
                pose=locations[other_site],
                wing_state=str(
                    other_interval.get("wing_state", WingState.UNFOLDED.value)
                ),
            )
            conflict, detail = trajectories_conflict(
                transition_track,
                transition_body,
                other_track,
                aircraft_body_by_id[other_id].for_wing(
                    str(
                        other_interval.get(
                            "wing_state",
                            WingState.UNFOLDED.value,
                        )
                    )
                ),
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATE_TRANSITION_DYNAMIC_COLLISION",
                    f"{aircraft_id}|{other_id}",
                    detail,
                )
        for idle_vehicle, idle_body in idle_vehicle_parts:
            if not _interval_overlap(
                transition_start,
                transition_end,
                idle_vehicle.start_min,
                idle_vehicle.end_min,
            ):
                continue
            conflict, detail = trajectories_conflict(
                transition_track,
                transition_body,
                idle_vehicle,
                idle_body,
                clearance_m=spec.clearance_m,
            )
            if conflict:
                fail(
                    "STATE_TRANSITION_VEHICLE_COLLISION",
                    f"{aircraft_id}|{idle_vehicle.entity_id}",
                    detail,
                )

    sampled = [
        item
        for item in trajectories
        if (
            item.certification_method.value
            if hasattr(item.certification_method, "value")
            else str(item.certification_method)
        ).upper()
        in {"SAMPLED_ONLY", "DISCRETE_SAMPLING"}
    ]
    checks = _issue_checks(issues)
    return {
        "status": "PASS" if not issues else "FAIL",
        "checks": checks,
        "issues": [item.as_dict() for item in issues],
        "evidence": {
            "trajectory_count": len(trajectories),
            "continuous_trajectory_count": len(trajectories) - len(sampled),
            "sampled_only_trajectory_count": len(sampled),
            "dynamic_pair_checks": dynamic_checks,
            "stationary_pair_checks": stationary_checks,
            "reservation_count": len(reservations),
            "engine_protection_interval_count": len(actual_engine_rows),
            "rear_clearance_checks": rear_checks,
            "continuous_time_tolerance_s": tolerance_s,
            "continuous_max_depth": max_depth,
        },
        "certification_boundary": {
            "continuous_certified": bool(trajectories)
            and not sampled
            and not issues,
            "sampled_only": bool(sampled),
            "sampled_periods_s": sorted(
                {float(item.sample_period_s) for item in sampled}
            ),
            "static_method": (
                "analytic line/arc segments with conservative swept-footprint "
                "subdivision"
            ),
            "dynamic_method": (
                "absolute-time conservative relative-motion subdivision"
            ),
            "numeric_boundary": (
                "double-precision Shapely/GEOS; unresolved intervals fail closed"
            ),
        },
    }


__all__ = ["PhysicalAuditIssue", "audit_four_stage_physics"]

