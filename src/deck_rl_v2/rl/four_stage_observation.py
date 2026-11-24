"""Versioned heterogeneous graph observation for the four-stage environment.

The builder is deliberately source-bound to the immutable public contracts:
``FourStageScenario`` and ``EnvironmentFrame``.  It never accepts an
environment instance and therefore cannot inspect the mutable event heap or
other private runtime containers.  Entity identifiers are retained only in
audit mappings; no string hash or identifier-derived numeric feature enters
the model.

Every committed physical reservation and every candidate reservation becomes
one lossless interval node.  The reservation subgraph is therefore lossless,
but the public future-event schedule is intentionally represented by counts
and the next event delta.  Schema v1 consequently does not claim that the
whole tensor graph is a sufficient Markov state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .four_stage_contracts import (
    ActionCandidate,
    ActionType,
    ActivityState,
    AircraftStage,
    ArrivalMode,
    EngineState,
    EnvironmentFrame,
    FourStageScenario,
    MotionMode,
    Stage,
    StageRelationMode,
    StateChangeType,
    TaskInputState,
    TowSubphase,
    WingState,
)


FOUR_STAGE_GRAPH_SCHEMA_VERSION = 1
FOUR_STAGE_ACTION_SCHEMA_VERSION = 1
# Short aliases are retained for the policy/checkpoint boundary.
GRAPH_SCHEMA_VERSION = FOUR_STAGE_GRAPH_SCHEMA_VERSION
ACTION_SCHEMA_VERSION = FOUR_STAGE_ACTION_SCHEMA_VERSION

NODE_TYPE_NAMES = (
    "global",
    "aircraft",
    "task",
    "site",
    "resource",
    "vehicle",
    "conflict_zone",
    "reservation",
    "launch_site",
)


def _global_relation_names() -> tuple[str, ...]:
    rows: list[str] = []
    for node_type in NODE_TYPE_NAMES[1:]:
        rows.append(f"global:has_{node_type}:{node_type}")
        rows.append(f"{node_type}:to_global:global")
    return tuple(rows)


EDGE_TYPE_NAMES = _global_relation_names() + (
    "aircraft:owns:task",
    "task:owned_by:aircraft",
    "task:precedes:task",
    "task:succeeds:task",
    "task:excludes:task",
    "task:requires:resource",
    "resource:required_by:task",
    "task:compatible_with:site",
    "site:supports:task",
    "aircraft:occupies:site",
    "site:occupied_by:aircraft",
    "aircraft:compatible_with:vehicle",
    "vehicle:compatible_with:aircraft",
    "site:connects_to:site",
    "site:conflicts_with:site",
    "reservation:reserves:conflict_zone",
    "conflict_zone:reserved_by:reservation",
    "aircraft:participates_in:reservation",
    "reservation:belongs_to_aircraft:aircraft",
    "vehicle:participates_in:reservation",
    "reservation:belongs_to_vehicle:vehicle",
    "resource:located_at:site",
    "site:hosts_resource:resource",
    "vehicle:located_at:site",
    "site:hosts_vehicle:vehicle",
    "aircraft:allowed_at:launch_site",
    "launch_site:allows:aircraft",
    "site:connects_to:launch_site",
    "launch_site:reachable_from:site",
)


NODE_FEATURE_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "global": (
            "phase_recovery",
            "phase_support",
            "phase_prelaunch",
            "phase_launch",
            "phase_complete",
            "time_norm",
            "fleet_size_norm",
            "arrival_fixed",
            "arrival_min_interval",
            "relation_batch_barrier",
            "relation_per_aircraft_overlap",
            "recovery_index_norm",
            "launch_index_norm",
            "gate_all_recovered",
            "gate_second_stage_complete",
            "gate_batch_launch_barrier",
            "prepared_ratio",
            "launched_ratio",
            "required_task_completion_ratio",
            "active_activity_count_norm",
            "future_event_count_norm",
            "next_event_delta_norm",
            "candidate_count_norm",
            "candidate_catalog_truncated",
        ),
        "aircraft": (
            "pose_x_norm",
            "pose_y_norm",
            "pose_sin_heading",
            "pose_cos_heading",
            "pose_available",
            "body_length_norm",
            "body_width_norm",
            "body_area_norm",
            "aircraft_type_index_norm",
            "aircraft_type_known",
            "position_outside",
            "position_formal_site",
            "position_free_point",
            "position_moving",
            "position_launched",
            "position_unknown",
            "stage_outside",
            "stage_recovering",
            "stage_recovered",
            "stage_support",
            "stage_prelaunch",
            "stage_launching",
            "stage_launched",
            "wing_folded",
            "wing_folding",
            "wing_unfolded",
            "wing_unfolding",
            "engine_off",
            "engine_starting",
            "engine_warming",
            "engine_running",
            "engine_stopping",
            "engine_warmed",
            "activity_idle",
            "activity_task",
            "activity_state_change",
            "activity_motion",
            "activity_tow",
            "recovery_order_distance_norm",
            "launch_order_distance_norm",
            "task_completion_ratio",
            "activity_remaining_time_norm",
            "has_current_site",
        ),
        "task": (
            "duration_norm",
            "operation_type_index_norm",
            "operation_type_known",
            "stage_recovery",
            "stage_support",
            "stage_prelaunch",
            "action_start_task",
            "action_change_state",
            "state_pending",
            "state_ready",
            "state_running",
            "state_completed",
            "state_skipped",
            "state_failed",
            "input_pending",
            "input_completed",
            "input_skipped",
            "required",
            "ready",
            "predecessor_completion_ratio",
            "mutex_occupied",
            "resource_count_norm",
            "eligible_site_count_norm",
            "change_none",
            "change_fold",
            "change_unfold",
            "change_shutdown",
            "change_start_engine",
            "change_warm_up",
            "requires_wing_folded",
            "requires_wing_unfolded",
            "requires_engine_off",
            "requires_engine_starting",
            "requires_engine_warming",
            "requires_engine_running",
            "requires_engine_stopping",
            "warm_requirement_none",
            "warm_requirement_false",
            "warm_requirement_true",
        ),
        "site": (
            "pose_x_norm",
            "pose_y_norm",
            "pose_sin_heading",
            "pose_cos_heading",
            "pose_available",
            "kind_formal",
            "kind_free",
            "role_recovery",
            "role_support",
            "role_prelaunch",
            "role_launch",
            "compatible_aircraft_ratio",
            "occupied",
            "reserved",
            "occupied_duration_norm",
            "next_release_delta_norm",
            "fixed_resource_count_norm",
            "reachability_not_applicable",
            "reachability_success",
            "reachability_unknown",
            "reachability_proven_infeasible",
            "blocking_reservation_ratio",
        ),
        "resource": (
            "kind_shared",
            "kind_fixed",
            "resource_type_index_norm",
            "resource_type_known",
            "capacity_norm",
            "occupancy_fraction",
            "busy",
            "has_fixed_site",
            "pose_x_norm",
            "pose_y_norm",
            "pose_sin_heading",
            "pose_cos_heading",
            "pose_available",
            "next_release_delta_norm",
            "compatible_task_ratio",
        ),
        "vehicle": (
            "mode_tow_type_1",
            "mode_tow_type_2",
            "pose_x_norm",
            "pose_y_norm",
            "pose_sin_heading",
            "pose_cos_heading",
            "pose_available",
            "busy",
            "subphase_none",
            "subphase_empty_approach",
            "subphase_attach",
            "subphase_tow",
            "subphase_detach",
            "next_release_delta_norm",
            "serving_aircraft",
            "compatible_aircraft_ratio",
            "minimum_speed_norm",
            "maximum_speed_norm",
            "maximum_acceleration_norm",
            "minimum_turn_radius_norm",
            "allow_reverse",
        ),
        "conflict_zone": (
            "occupied",
            "committed_reservation_count_norm",
            "candidate_reservation_count_norm",
            "active_reservation_count_norm",
            "future_reservation_count_norm",
            "next_release_delta_norm",
            "protection_type_count_norm",
        ),
        "reservation": (
            "start_delta_norm",
            "end_delta_norm",
            "duration_norm",
            "next_release_delta_norm",
            "active",
            "future",
            "source_committed",
            "source_candidate",
            "protection_motion",
            "protection_engine_rear_20m",
            "protection_wing_transition_envelope",
            "protection_conflict_zone",
            "entity_count_norm",
            "trajectory_count_norm",
            "conflict_zone_count_norm",
            "mode_none",
            "mode_recover",
            "mode_taxi_forward",
            "mode_tow_type_1",
            "mode_tow_type_2",
            "mode_launch",
            "mode_state_change",
            "mode_stationary",
        ),
        "launch_site": (
            "pose_x_norm",
            "pose_y_norm",
            "pose_sin_heading",
            "pose_cos_heading",
            "pose_available",
            "occupied",
            "allowed_aircraft_ratio",
            "next_aircraft_eligible",
            "next_aircraft_warmed",
            "next_available_delta_norm",
            "blocking_reservation_ratio",
        ),
    }
)

NODE_FEATURE_DIMS = MappingProxyType(
    {name: len(NODE_FEATURE_NAMES[name]) for name in NODE_TYPE_NAMES}
)
MAX_NODE_FEATURE_DIM = max(NODE_FEATURE_DIMS.values())

ACTION_FEATURE_NAMES = (
    "type_recover",
    "type_move",
    "type_start_task",
    "type_change_state",
    "type_launch",
    "type_advance",
    "mode_none",
    "mode_taxi_forward",
    "mode_tow_type_1",
    "mode_tow_type_2",
    "planning_none",
    "planning_success",
    "planning_no_path",
    "planning_proven_infeasible",
    "planning_timeout",
    "planning_error",
    "exit_not_applicable",
    "exit_success",
    "exit_unknown",
    "exit_proven_infeasible",
    "evidence_p1_prevalidated",
    "evidence_p2_continuous",
    "evidence_p2_mixed_sampled",
    "evidence_other",
    "source_advance",
    "source_p1_route",
    "source_p2_formal",
    "source_p2_free",
    "estimated_duration_norm",
    "path_length_norm",
    "minimum_clearance_norm",
    "start_x_norm",
    "start_y_norm",
    "start_sin_heading",
    "start_cos_heading",
    "start_pose_available",
    "end_x_norm",
    "end_y_norm",
    "end_sin_heading",
    "end_cos_heading",
    "end_pose_available",
    "resource_count_norm",
    "resource_load_fraction",
    "conflict_zone_count_norm",
    "target_next_release_delta_norm",
    "recovery_order_distance_norm",
    "launch_order_distance_norm",
    "state_revision_norm",
    "is_advance",
    "advance_next_event_delta_norm",
    "kinematic_profile_index_norm",
    "kinematic_profile_known",
    "maximum_speed_norm",
    "maximum_acceleration_norm",
    "minimum_turn_radius_norm",
    "requires_unfolded",
    "requires_running_engine",
    "requires_warm_up",
)
ACTION_FEATURE_DIM = len(ACTION_FEATURE_NAMES)
assert ACTION_FEATURE_DIM == 58


def _json_fingerprint(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _attribute_map(action: ActionCandidate) -> dict[str, Any]:
    return {str(key): value for key, value in action.attributes}


def _readonly_float_array(value: Any, *, ndim: int = 2) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).copy()
    if result.ndim != ndim:
        raise ValueError(f"expected a {ndim}-D float array")
    if not np.isfinite(result).all():
        raise ValueError("graph observation contains NaN or Inf")
    result.setflags(write=False)
    return result


def _readonly_index_array(value: Any) -> np.ndarray:
    result = np.asarray(value, dtype=np.int64).copy()
    if result.size == 0:
        result = np.empty((2, 0), dtype=np.int64)
    if result.ndim != 2 or result.shape[0] != 2:
        raise ValueError("edge index must have shape (2, E)")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FourStageNormalizationSpec:
    """Deployment-stable feature scales and explicit categorical vocabularies."""

    time_scale_min: float
    bounds_xy_m: tuple[float, float, float, float]
    length_scale_m: float
    speed_scale_mps: float
    acceleration_scale_mps2: float
    turn_radius_scale_m: float
    revision_scale: float
    fleet_count_scale: float
    task_count_scale: float
    site_count_scale: float
    resource_count_scale: float
    vehicle_count_scale: float
    reservation_count_scale: float
    aircraft_type_vocabulary: tuple[str, ...]
    operation_type_vocabulary: tuple[str, ...]
    resource_type_vocabulary: tuple[str, ...]
    kinematic_profile_vocabulary: tuple[str, ...]
    coordinate_scale_mode: str = "SCENARIO_DECK_BOUNDS"
    length_scale_mode: str = "SCENARIO_DECK_DIAGONAL"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported four-stage normalization schema")
        if self.coordinate_scale_mode != "SCENARIO_DECK_BOUNDS":
            raise ValueError("coordinates must use the current scenario deck bounds")
        if self.length_scale_mode != "SCENARIO_DECK_DIAGONAL":
            raise ValueError("lengths must use the current scenario deck diagonal")
        numeric = (
            self.time_scale_min,
            self.length_scale_m,
            self.speed_scale_mps,
            self.acceleration_scale_mps2,
            self.turn_radius_scale_m,
            self.revision_scale,
            self.fleet_count_scale,
            self.task_count_scale,
            self.site_count_scale,
            self.resource_count_scale,
            self.vehicle_count_scale,
            self.reservation_count_scale,
        )
        if any(not math.isfinite(float(value)) or float(value) <= 0 for value in numeric):
            raise ValueError("normalization scales must be finite and positive")
        if len(self.bounds_xy_m) != 4 or not all(
            math.isfinite(float(value)) for value in self.bounds_xy_m
        ):
            raise ValueError("normalization bounds must contain four finite values")
        if self.bounds_xy_m[2] <= self.bounds_xy_m[0] or self.bounds_xy_m[3] <= self.bounds_xy_m[1]:
            raise ValueError("normalization bounds must have positive width and height")
        for vocabulary in (
            self.aircraft_type_vocabulary,
            self.operation_type_vocabulary,
            self.resource_type_vocabulary,
            self.kinematic_profile_vocabulary,
        ):
            if not vocabulary or len(vocabulary) != len(set(vocabulary)):
                raise ValueError("normalization vocabularies must be non-empty and unique")

    @classmethod
    def from_scenarios(
        cls, scenarios: Iterable[FourStageScenario]
    ) -> "FourStageNormalizationSpec":
        rows = tuple(scenarios)
        if not rows:
            raise ValueError("at least one scenario is required for normalization")
        xs: list[float] = []
        ys: list[float] = []
        speeds = [1.0]
        accelerations = [1.0]
        radii = [1.0]
        aircraft_types = {"UNKNOWN"}
        operation_types = {"GENERIC"}
        resource_types = {"UNKNOWN_RESOURCE"}
        kinematic_profiles = {
            "NONE",
            "P1:TAXI_FORWARD",
            "P1:TOW_TYPE_1",
            "P1:TOW_TYPE_2",
        }
        for scenario in rows:
            model = scenario.physical_model
            if model is not None:
                xs.extend(float(item[0]) for item in model.deck_polygon_xy_m)
                ys.extend(float(item[1]) for item in model.deck_polygon_xy_m)
                for profile in model.kinematic_profiles:
                    kinematic_profiles.add(profile.profile_id)
                    speeds.append(float(profile.maximum_speed_mps))
                    accelerations.append(float(profile.maximum_acceleration_mps2))
                    radii.append(float(profile.minimum_turn_radius_m))
            for site in scenario.sites:
                if site.pose_xyh is not None:
                    xs.append(float(site.pose_xyh[0]))
                    ys.append(float(site.pose_xyh[1]))
            speeds.append(float(scenario.taxi_kinematics.maximum_speed_mps))
            accelerations.append(float(scenario.taxi_kinematics.maximum_acceleration_mps2))
            radii.append(float(scenario.taxi_kinematics.minimum_turn_radius_m))
            for aircraft in scenario.aircraft:
                aircraft_types.add(getattr(aircraft, "aircraft_type", "UNKNOWN"))
            for operation in scenario.operations:
                operation_types.add(
                    getattr(
                        operation,
                        "operation_type",
                        operation.state_change.value
                        if operation.state_change is not None
                        else operation.action_type.value,
                    )
                )
            for resource in scenario.resources:
                resource_types.add(resource.resource_type)
            for vehicle in scenario.vehicles:
                speeds.append(float(vehicle.kinematics.maximum_speed_mps))
                accelerations.append(float(vehicle.kinematics.maximum_acceleration_mps2))
                radii.append(float(vehicle.kinematics.minimum_turn_radius_m))
        if not xs:
            xs = [-1.0, 1.0]
            ys = [-1.0, 1.0]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x - min_x <= 1e-9:
            min_x, max_x = min_x - 0.5, max_x + 0.5
        if max_y - min_y <= 1e-9:
            min_y, max_y = min_y - 0.5, max_y + 0.5
        diagonal = max(1.0, math.hypot(max_x - min_x, max_y - min_y))

        def vocabulary(default: str, values: set[str]) -> tuple[str, ...]:
            return (default,) + tuple(sorted(item for item in values if item != default))

        return cls(
            time_scale_min=max(1.0, max(float(item.config.max_time_min) for item in rows)),
            bounds_xy_m=(min_x, min_y, max_x, max_y),
            length_scale_m=diagonal,
            speed_scale_mps=max(speeds),
            acceleration_scale_mps2=max(accelerations),
            turn_radius_scale_m=max(radii),
            revision_scale=10_000.0,
            fleet_count_scale=float(max(1, max(len(item.aircraft) for item in rows))),
            task_count_scale=float(max(1, max(len(item.operations) for item in rows))),
            site_count_scale=float(max(1, max(len(item.sites) for item in rows))),
            resource_count_scale=float(max(1, max(len(item.resources) for item in rows))),
            vehicle_count_scale=float(max(1, max(len(item.vehicles) for item in rows))),
            reservation_count_scale=float(
                max(
                    1,
                    max(
                        1 + len(item.aircraft) + len(item.vehicles)
                        for item in rows
                    ),
                )
            ),
            aircraft_type_vocabulary=vocabulary("UNKNOWN", aircraft_types),
            operation_type_vocabulary=vocabulary("GENERIC", operation_types),
            resource_type_vocabulary=vocabulary("UNKNOWN_RESOURCE", resource_types),
            kinematic_profile_vocabulary=vocabulary("NONE", kinematic_profiles),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "time_scale_min": self.time_scale_min,
            "bounds_xy_m": list(self.bounds_xy_m),
            "length_scale_m": self.length_scale_m,
            "speed_scale_mps": self.speed_scale_mps,
            "acceleration_scale_mps2": self.acceleration_scale_mps2,
            "turn_radius_scale_m": self.turn_radius_scale_m,
            "revision_scale": self.revision_scale,
            "fleet_count_scale": self.fleet_count_scale,
            "task_count_scale": self.task_count_scale,
            "site_count_scale": self.site_count_scale,
            "resource_count_scale": self.resource_count_scale,
            "vehicle_count_scale": self.vehicle_count_scale,
            "reservation_count_scale": self.reservation_count_scale,
            "aircraft_type_vocabulary": list(self.aircraft_type_vocabulary),
            "operation_type_vocabulary": list(self.operation_type_vocabulary),
            "resource_type_vocabulary": list(self.resource_type_vocabulary),
            "kinematic_profile_vocabulary": list(self.kinematic_profile_vocabulary),
            "coordinate_scale_mode": self.coordinate_scale_mode,
            "length_scale_mode": self.length_scale_mode,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageNormalizationSpec":
        return cls(
            time_scale_min=float(raw["time_scale_min"]),
            bounds_xy_m=tuple(float(item) for item in raw["bounds_xy_m"]),
            length_scale_m=float(raw["length_scale_m"]),
            speed_scale_mps=float(raw["speed_scale_mps"]),
            acceleration_scale_mps2=float(raw["acceleration_scale_mps2"]),
            turn_radius_scale_m=float(raw["turn_radius_scale_m"]),
            revision_scale=float(raw["revision_scale"]),
            fleet_count_scale=float(raw["fleet_count_scale"]),
            task_count_scale=float(raw["task_count_scale"]),
            site_count_scale=float(raw["site_count_scale"]),
            resource_count_scale=float(raw["resource_count_scale"]),
            vehicle_count_scale=float(raw["vehicle_count_scale"]),
            reservation_count_scale=float(raw["reservation_count_scale"]),
            aircraft_type_vocabulary=tuple(str(item) for item in raw["aircraft_type_vocabulary"]),
            operation_type_vocabulary=tuple(str(item) for item in raw["operation_type_vocabulary"]),
            resource_type_vocabulary=tuple(str(item) for item in raw["resource_type_vocabulary"]),
            kinematic_profile_vocabulary=tuple(
                str(item) for item in raw["kinematic_profile_vocabulary"]
            ),
            coordinate_scale_mode=str(
                raw.get("coordinate_scale_mode", "SCENARIO_DECK_BOUNDS")
            ),
            length_scale_mode=str(
                raw.get("length_scale_mode", "SCENARIO_DECK_DIAGONAL")
            ),
            schema_version=int(raw.get("schema_version", 1)),
        )

    def fingerprint(self) -> str:
        return _json_fingerprint(self.as_dict())


@dataclass(frozen=True)
class FourStageActionLinks:
    aircraft_index: int = -1
    task_index: int = -1
    target_site_index: int = -1
    vehicle_index: int = -1
    launch_site_index: int = -1
    resource_indices: tuple[int, ...] = ()
    reservation_indices: tuple[int, ...] = ()
    conflict_zone_indices: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "aircraft_index": self.aircraft_index,
            "task_index": self.task_index,
            "target_site_index": self.target_site_index,
            "vehicle_index": self.vehicle_index,
            "launch_site_index": self.launch_site_index,
            "resource_indices": list(self.resource_indices),
            "reservation_indices": list(self.reservation_indices),
            "conflict_zone_indices": list(self.conflict_zone_indices),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageActionLinks":
        return cls(
            aircraft_index=int(raw.get("aircraft_index", -1)),
            task_index=int(raw.get("task_index", -1)),
            target_site_index=int(raw.get("target_site_index", -1)),
            vehicle_index=int(raw.get("vehicle_index", -1)),
            launch_site_index=int(raw.get("launch_site_index", -1)),
            resource_indices=tuple(int(item) for item in raw.get("resource_indices", ())),
            reservation_indices=tuple(int(item) for item in raw.get("reservation_indices", ())),
            conflict_zone_indices=tuple(int(item) for item in raw.get("conflict_zone_indices", ())),
        )


@dataclass(frozen=True)
class FourStageGraphObservation:
    scenario_identity: str
    layout_family: str
    state_fingerprint: str
    physical_state_revision: int
    normalization: FourStageNormalizationSpec
    node_features: np.ndarray
    node_type_slices: Mapping[str, tuple[int, int]]
    node_ids: Mapping[str, tuple[str, ...]]
    edge_index: np.ndarray
    edge_type_ids: np.ndarray
    action_features: np.ndarray
    action_ids: tuple[str, ...]
    action_fingerprints: tuple[str, ...]
    action_links: tuple[FourStageActionLinks, ...]
    committed_reservation_count: int
    candidate_reservation_count: int
    coordinate_bounds_xy_m: tuple[float, float, float, float] = (-1.0, -1.0, 1.0, 1.0)
    coordinate_length_scale_m: float = 1.0
    reservation_encoding: str = "LOSSLESS_INTERVAL_NODES_V1"
    markov_boundary: str = "LOSSLESS_RESERVATIONS_PENDING_EVENTS_SUMMARIZED"
    is_markov: bool = False
    graph_schema_version: int = FOUR_STAGE_GRAPH_SCHEMA_VERSION
    action_schema_version: int = FOUR_STAGE_ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.graph_schema_version != FOUR_STAGE_GRAPH_SCHEMA_VERSION:
            raise ValueError("unsupported four-stage graph schema")
        if self.action_schema_version != FOUR_STAGE_ACTION_SCHEMA_VERSION:
            raise ValueError("unsupported four-stage action schema")
        node_features = _readonly_float_array(self.node_features)
        action_features = _readonly_float_array(self.action_features)
        if node_features.shape[1] != MAX_NODE_FEATURE_DIM:
            raise ValueError("node feature width does not match graph schema")
        if action_features.shape[1] != ACTION_FEATURE_DIM:
            raise ValueError("action feature width does not match action schema")
        if (
            len(self.action_ids) != action_features.shape[0]
            or len(self.action_links) != len(self.action_ids)
            or len(self.action_fingerprints) != len(self.action_ids)
        ):
            raise ValueError("action rows, identities and links must be one-to-one")
        slices: dict[str, tuple[int, int]] = {}
        ids: dict[str, tuple[str, ...]] = {}
        cursor = 0
        for node_type in NODE_TYPE_NAMES:
            start, end = self.node_type_slices[node_type]
            start, end = int(start), int(end)
            if start != cursor or end < start:
                raise ValueError("node type slices must be ordered and contiguous")
            node_ids = tuple(str(item) for item in self.node_ids[node_type])
            if len(node_ids) != end - start:
                raise ValueError(f"{node_type} node ids do not match its slice")
            slices[node_type] = (start, end)
            ids[node_type] = node_ids
            cursor = end
        if cursor != node_features.shape[0]:
            raise ValueError("node slices do not cover the feature matrix")
        edges = _readonly_index_array(self.edge_index)
        edge_types = np.asarray(self.edge_type_ids, dtype=np.int64).copy()
        if edge_types.ndim != 1 or edge_types.shape[0] != edges.shape[1]:
            raise ValueError("edge_type_ids must have one entry per edge")
        if edge_types.size and (
            edge_types.min() < 0 or edge_types.max() >= len(EDGE_TYPE_NAMES)
        ):
            raise ValueError("edge_type_ids contains an unknown relation")
        if edges.size and (edges.min() < 0 or edges.max() >= node_features.shape[0]):
            raise ValueError("edge_index references an unknown global node")
        edge_types.setflags(write=False)
        reservation_total = self.committed_reservation_count + self.candidate_reservation_count
        if reservation_total != len(ids["reservation"]):
            raise ValueError("lossless reservation counts do not match reservation nodes")
        if (
            len(self.coordinate_bounds_xy_m) != 4
            or not all(math.isfinite(float(item)) for item in self.coordinate_bounds_xy_m)
            or not math.isfinite(float(self.coordinate_length_scale_m))
            or self.coordinate_length_scale_m <= 0.0
        ):
            raise ValueError("applied scenario coordinate scales are invalid")
        if self.markov_boundary != "LOSSLESS_RESERVATIONS_PENDING_EVENTS_SUMMARIZED":
            raise ValueError("unsupported graph Markov-boundary declaration")
        if self.is_markov:
            raise ValueError(
                "graph schema v1 summarizes pending events and cannot claim full Markov sufficiency"
            )
        object.__setattr__(self, "node_features", node_features)
        object.__setattr__(self, "action_features", action_features)
        object.__setattr__(self, "node_type_slices", MappingProxyType(slices))
        object.__setattr__(self, "node_ids", MappingProxyType(ids))
        object.__setattr__(self, "edge_index", edges)
        object.__setattr__(self, "edge_type_ids", edge_types)

    def slice_for(self, node_type: str) -> slice:
        start, end = self.node_type_slices[node_type]
        return slice(start, end)

    def features_for(self, node_type: str) -> np.ndarray:
        result = self.node_features[
            self.slice_for(node_type), : NODE_FEATURE_DIMS[node_type]
        ]
        result.setflags(write=False)
        return result

    def as_dict(self) -> dict[str, Any]:
        return {
            "graph_schema_version": self.graph_schema_version,
            "action_schema_version": self.action_schema_version,
            "scenario_identity": self.scenario_identity,
            "layout_family": self.layout_family,
            "state_fingerprint": self.state_fingerprint,
            "physical_state_revision": self.physical_state_revision,
            "normalization": self.normalization.as_dict(),
            "node_features": self.node_features.tolist(),
            "node_type_slices": {
                key: list(value) for key, value in self.node_type_slices.items()
            },
            "node_ids": {key: list(value) for key, value in self.node_ids.items()},
            "edge_index": self.edge_index.tolist(),
            "edge_type_ids": self.edge_type_ids.tolist(),
            "action_features": self.action_features.tolist(),
            "action_ids": list(self.action_ids),
            "action_fingerprints": list(self.action_fingerprints),
            "action_links": [item.as_dict() for item in self.action_links],
            "committed_reservation_count": self.committed_reservation_count,
            "candidate_reservation_count": self.candidate_reservation_count,
            "coordinate_bounds_xy_m": list(self.coordinate_bounds_xy_m),
            "coordinate_length_scale_m": self.coordinate_length_scale_m,
            "reservation_encoding": self.reservation_encoding,
            "markov_boundary": self.markov_boundary,
            "is_markov": self.is_markov,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageGraphObservation":
        return cls(
            scenario_identity=str(raw["scenario_identity"]),
            layout_family=str(raw["layout_family"]),
            state_fingerprint=str(raw["state_fingerprint"]),
            physical_state_revision=int(raw["physical_state_revision"]),
            normalization=FourStageNormalizationSpec.from_dict(raw["normalization"]),
            node_features=np.asarray(raw["node_features"], dtype=np.float32),
            node_type_slices={
                str(key): (int(value[0]), int(value[1]))
                for key, value in raw["node_type_slices"].items()
            },
            node_ids={
                str(key): tuple(str(item) for item in value)
                for key, value in raw["node_ids"].items()
            },
            edge_index=np.asarray(raw["edge_index"], dtype=np.int64),
            edge_type_ids=np.asarray(raw["edge_type_ids"], dtype=np.int64),
            action_features=np.asarray(raw["action_features"], dtype=np.float32),
            action_ids=tuple(str(item) for item in raw["action_ids"]),
            action_fingerprints=tuple(
                str(item) for item in raw["action_fingerprints"]
            ),
            action_links=tuple(
                FourStageActionLinks.from_dict(item)
                for item in raw["action_links"]
            ),
            committed_reservation_count=int(raw["committed_reservation_count"]),
            candidate_reservation_count=int(raw["candidate_reservation_count"]),
            coordinate_bounds_xy_m=tuple(
                float(item)
                for item in raw.get(
                    "coordinate_bounds_xy_m",
                    raw["normalization"]["bounds_xy_m"],
                )
            ),
            coordinate_length_scale_m=float(
                raw.get(
                    "coordinate_length_scale_m",
                    raw["normalization"]["length_scale_m"],
                )
            ),
            reservation_encoding=str(raw.get("reservation_encoding", "")),
            markov_boundary=str(
                raw.get(
                    "markov_boundary",
                    "LOSSLESS_RESERVATIONS_PENDING_EVENTS_SUMMARIZED",
                )
            ),
            is_markov=bool(raw.get("is_markov", False)),
            graph_schema_version=int(raw.get("graph_schema_version", 0)),
            action_schema_version=int(raw.get("action_schema_version", 0)),
        )

    def fingerprint(self) -> str:
        return _json_fingerprint(self.as_dict())


def _safe_ratio(value: float, scale: float) -> float:
    return float(value) / max(float(scale), 1e-12)


def _time_delta(value: float | None, now: float, scale: float) -> float:
    if value is None:
        return 0.0
    return (float(value) - float(now)) / scale


def _pose_features(
    pose_xyh: Sequence[float] | None,
    normalization: FourStageNormalizationSpec,
    *,
    radians: bool = False,
) -> list[float]:
    if pose_xyh is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    x, y, heading = (float(item) for item in pose_xyh)
    min_x, min_y, max_x, max_y = normalization.bounds_xy_m
    angle = heading if radians else math.radians(heading)
    return [
        2.0 * (x - min_x) / (max_x - min_x) - 1.0,
        2.0 * (y - min_y) / (max_y - min_y) - 1.0,
        math.sin(angle),
        math.cos(angle),
        1.0,
    ]


def _one_hot(value: str, values: Sequence[str]) -> list[float]:
    return [1.0 if value == item else 0.0 for item in values]


def _vocabulary_feature(value: str, vocabulary: Sequence[str]) -> tuple[float, float]:
    try:
        index = vocabulary.index(value)
        known = value != vocabulary[0] or len(vocabulary) == 1
    except ValueError:
        index = 0
        known = False
    denominator = max(1, len(vocabulary) - 1)
    return float(index) / denominator, float(known)


def _physical_pose_xyh(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if hasattr(value, "as_xyh_deg"):
        return tuple(float(item) for item in value.as_xyh_deg())
    return tuple(float(item) for item in value)


def build_four_stage_observation(
    scenario: FourStageScenario,
    frame: EnvironmentFrame,
    normalization: FourStageNormalizationSpec | None = None,
    layout_family: str = "default",
) -> FourStageGraphObservation:
    """Build a lossless reservation graph from public immutable contracts."""

    if frame.state.scenario_identity != scenario.config.scenario_identity:
        raise ValueError("frame and scenario identities differ")
    if not layout_family or layout_family.strip() != layout_family:
        raise ValueError("layout_family must be a non-empty trimmed identifier")
    norm = normalization or FourStageNormalizationSpec.from_scenarios((scenario,))
    if scenario.physical_model is not None:
        coordinate_x = [
            float(item[0]) for item in scenario.physical_model.deck_polygon_xy_m
        ]
        coordinate_y = [
            float(item[1]) for item in scenario.physical_model.deck_polygon_xy_m
        ]
    else:
        coordinate_x = [
            float(item.pose_xyh[0])
            for item in scenario.sites
            if item.pose_xyh is not None
        ]
        coordinate_y = [
            float(item.pose_xyh[1])
            for item in scenario.sites
            if item.pose_xyh is not None
        ]
    if coordinate_x and coordinate_y:
        min_x, max_x = min(coordinate_x), max(coordinate_x)
        min_y, max_y = min(coordinate_y), max(coordinate_y)
        if max_x - min_x <= 1e-9 or max_y - min_y <= 1e-9:
            coordinate_bounds = norm.bounds_xy_m
        else:
            coordinate_bounds = (min_x, min_y, max_x, max_y)
    else:
        coordinate_bounds = norm.bounds_xy_m
    coordinate_diagonal = max(
        1.0,
        math.hypot(
            coordinate_bounds[2] - coordinate_bounds[0],
            coordinate_bounds[3] - coordinate_bounds[1],
        ),
    )
    coordinate_norm = replace(
        norm,
        bounds_xy_m=coordinate_bounds,
        length_scale_m=coordinate_diagonal,
    )
    state = frame.state
    now = float(state.time_min)
    actions = tuple(frame.candidate_actions)
    aircraft_specs = {item.aircraft_id: item for item in scenario.aircraft}
    operation_specs = {item.operation_id: item for item in scenario.operations}
    site_specs = {item.site_id: item for item in scenario.sites}
    resource_specs = {item.resource_id: item for item in scenario.resources}
    vehicle_specs = {item.vehicle_id: item for item in scenario.vehicles}
    aircraft_state = {item.aircraft_id: item for item in state.aircraft}
    task_state = {item.task_id: item for item in state.tasks}
    site_state = {item.site_id: item for item in state.sites}
    resource_state = {item.resource_id: item for item in state.resources}
    vehicle_state = {item.vehicle_id: item for item in state.vehicles}
    running = {item.activity_id: item for item in state.running_activities}
    attrs_by_action = [_attribute_map(item) for item in actions]

    aircraft_ids = tuple(scenario.config.recovery_order)
    aircraft_index = {value: index for index, value in enumerate(aircraft_ids)}

    task_ids: list[str] = []
    for aircraft in scenario.aircraft:
        task_ids.extend(aircraft.recovery_operation_ids)
        task_ids.extend(aircraft.support_operation_ids)
        task_ids.extend(aircraft.prelaunch_operation_ids)
    task_ids_tuple = tuple(task_ids)
    task_index = {value: index for index, value in enumerate(task_ids_tuple)}

    formal_site_ids = tuple(item.site_id for item in scenario.sites)
    dynamic_site_ids: list[str] = [
        item.site_id for item in state.sites if item.site_id not in site_specs
    ]
    for action in actions:
        target = action.target_location_id
        if (
            target is not None
            and target != "LAUNCH_EXIT"
            and target not in site_specs
            and target not in dynamic_site_ids
        ):
            dynamic_site_ids.append(target)
    site_ids = formal_site_ids + tuple(dynamic_site_ids)
    site_index = {value: index for index, value in enumerate(site_ids)}

    resource_ids = tuple(item.resource_id for item in scenario.resources)
    resource_index = {value: index for index, value in enumerate(resource_ids)}
    vehicle_ids = tuple(item.vehicle_id for item in scenario.vehicles)
    vehicle_index = {value: index for index, value in enumerate(vehicle_ids)}

    from .four_stage_physics import PhysicalReservation, ProtectionType

    committed_rows = list(state.physical_reservations)
    if scenario.physical_model is None:
        # P1 has no continuous physical packet, but its public running
        # activities still expose exact conflict-zone intervals.  Materialize
        # those intervals losslessly instead of degrading them to aggregate
        # occupied/available flags.
        for activity in state.running_activities:
            if not activity.conflict_zone_ids:
                continue
            entities = tuple(
                item
                for item in (activity.aircraft_id, activity.vehicle_id)
                if item is not None
            )
            committed_rows.append(
                PhysicalReservation(
                    reservation_id=f"observation:activity:{activity.activity_id}",
                    entity_ids=entities,
                    protection_type=ProtectionType.MOTION,
                    start_min=float(activity.started_at_min or now),
                    end_min=float(activity.finishes_at_min or now),
                    conflict_zone_ids=activity.conflict_zone_ids,
                    trajectory_ids=activity.trajectory_ids,
                    next_release_min=float(activity.finishes_at_min or now),
                )
            )
    committed_reservations = tuple(committed_rows)
    candidate_reservations: list[tuple[int, int, Any]] = []
    action_reservation_indices: list[list[int]] = [[] for _ in actions]
    for action_number, action in enumerate(actions):
        reservations = list(action.physical_reservations)
        if not reservations:
            attributes = attrs_by_action[action_number]
            zones = tuple(
                str(item) for item in attributes.get("conflict_zone_ids", ())
            )
            if zones and action.aircraft_id is not None:
                entities = tuple(
                    item
                    for item in (action.aircraft_id, action.vehicle_id)
                    if item is not None
                )
                reservations.append(
                    PhysicalReservation(
                        reservation_id=f"observation:candidate:{action_number}",
                        entity_ids=entities,
                        protection_type=ProtectionType.MOTION,
                        start_min=now,
                        end_min=now + action.estimated_duration_min,
                        conflict_zone_ids=zones,
                        trajectory_ids=(
                            (action.trajectory_id,)
                            if action.trajectory_id is not None
                            else ()
                        ),
                        next_release_min=now + action.estimated_duration_min,
                    )
                )
        for local_index, reservation in enumerate(reservations):
            candidate_reservations.append((action_number, local_index, reservation))
            action_reservation_indices[action_number].append(
                len(committed_reservations) + len(candidate_reservations) - 1
            )

    zone_ids: list[str] = []

    def remember_zone(value: str) -> None:
        value = str(value)
        if value not in zone_ids:
            zone_ids.append(value)

    for item in state.conflict_zones:
        remember_zone(item.conflict_zone_id)
    for reservation in committed_reservations:
        for zone_id in reservation.conflict_zone_ids:
            remember_zone(zone_id)
    for _action_number, _local_index, reservation in candidate_reservations:
        for zone_id in reservation.conflict_zone_ids:
            remember_zone(zone_id)
    for attributes in attrs_by_action:
        for zone_id in attributes.get("conflict_zone_ids", ()):
            remember_zone(str(zone_id))
    conflict_zone_ids = tuple(zone_ids)
    conflict_zone_index = {
        value: index for index, value in enumerate(conflict_zone_ids)
    }

    site_pose: dict[str, tuple[float, float, float] | None] = {}
    site_kind: dict[str, str] = {}
    site_reachability: dict[str, str] = {}
    for site_id in site_ids:
        snapshot = site_state.get(site_id)
        spec = site_specs.get(site_id)
        pose = snapshot.pose_xyh if snapshot is not None else None
        if pose is None and spec is not None:
            pose = spec.pose_xyh
        if pose is None and scenario.physical_model is not None:
            try:
                pose = scenario.physical_model.location_pose(site_id).as_xyh_deg()
            except StopIteration:
                pose = None
        site_pose[site_id] = _physical_pose_xyh(pose)
        site_kind[site_id] = (
            snapshot.site_kind
            if snapshot is not None
            else "FORMAL"
            if spec is not None
            else "FREE"
        )
        site_reachability[site_id] = (
            snapshot.successor_reachability
            if snapshot is not None
            else "NOT_APPLICABLE"
            if spec is not None
            else "UNKNOWN"
        )
    for action, attributes in zip(actions, attrs_by_action):
        target = action.target_location_id
        if target in site_index:
            if action.target_pose_xyh is not None:
                site_pose[target] = tuple(float(item) for item in action.target_pose_xyh)
            if bool(attributes.get("free_recovery")):
                site_kind[target] = "FREE"
                site_reachability[target] = str(
                    attributes.get("exit_reachability", "UNKNOWN")
                )

    committed_trajectory = {
        item.trajectory_id: item for item in state.physical_trajectories
    }
    candidate_trajectory: dict[tuple[int, str], Any] = {}
    for action_number, action in enumerate(actions):
        for trajectory in action.physical_trajectories:
            candidate_trajectory[(action_number, trajectory.trajectory_id)] = trajectory

    def reservation_motion_mode(
        reservation: Any, *, action_number: int | None
    ) -> str:
        for trajectory_id in reservation.trajectory_ids:
            trajectory = (
                committed_trajectory.get(trajectory_id)
                if action_number is None
                else candidate_trajectory.get((action_number, trajectory_id))
            )
            if trajectory is not None:
                return str(trajectory.motion_mode)
        if action_number is not None:
            movement_mode = actions[action_number].movement_mode
            if movement_mode is not None:
                return movement_mode.value
        return "NONE"

    node_rows: dict[str, list[list[float]]] = {
        name: [] for name in NODE_TYPE_NAMES
    }
    node_ids: dict[str, tuple[str, ...]] = {
        "global": ("GLOBAL",),
        "aircraft": aircraft_ids,
        "task": task_ids_tuple,
        "site": site_ids,
        "resource": resource_ids,
        "vehicle": vehicle_ids,
        "conflict_zone": conflict_zone_ids,
        "reservation": tuple(
            [
                f"committed:{index}:{item.reservation_id}"
                for index, item in enumerate(committed_reservations)
            ]
            + [
                f"candidate:{action_number}:{local_index}:{item.reservation_id}"
                for action_number, local_index, item in candidate_reservations
            ]
        ),
        "launch_site": ("LAUNCH_EXIT",),
    }

    phase_values = tuple(item.value for item in Stage)
    required_tasks = [item for item in state.tasks if item.required]
    satisfied_required = [
        item
        for item in required_tasks
        if item.state in {ActivityState.COMPLETED, ActivityState.SKIPPED}
    ]
    next_event = min(
        (item.time_min for item in state.pending_events if item.time_min > now),
        default=None,
    )
    node_rows["global"].append(
        _one_hot(state.phase.value, phase_values)
        + [
            now / norm.time_scale_min,
            len(state.aircraft) / norm.fleet_count_scale,
            float(scenario.config.arrival.mode is ArrivalMode.FIXED),
            float(scenario.config.arrival.mode is ArrivalMode.MIN_INTERVAL),
            float(scenario.config.stage_relation_mode is StageRelationMode.BATCH_BARRIER),
            float(scenario.config.stage_relation_mode is StageRelationMode.PER_AIRCRAFT_OVERLAP),
            _safe_ratio(state.recovery_index, max(1, len(state.aircraft))),
            _safe_ratio(state.launch_index, max(1, len(state.aircraft))),
            float(state.gates.all_recovered),
            float(state.gates.second_stage_complete),
            float(state.gates.batch_launch_barrier_open),
            _safe_ratio(len(state.gates.prepared_aircraft_ids), max(1, len(state.aircraft))),
            _safe_ratio(
                sum(item.stage is AircraftStage.LAUNCHED for item in state.aircraft),
                max(1, len(state.aircraft)),
            ),
            _safe_ratio(len(satisfied_required), max(1, len(required_tasks))),
            _safe_ratio(len(state.running_activities), norm.fleet_count_scale),
            _safe_ratio(len(state.pending_events), norm.task_count_scale),
            _time_delta(next_event, now, norm.time_scale_min),
            _safe_ratio(len(actions), norm.task_count_scale + norm.site_count_scale),
            float(frame.candidate_catalog_truncated),
        ]
    )

    recovery_rank = {
        value: index for index, value in enumerate(scenario.config.recovery_order)
    }
    launch_rank = {
        value: index for index, value in enumerate(scenario.config.launch_order)
    }
    formal_set = set(formal_site_ids)
    free_set = set(dynamic_site_ids)
    for aircraft_id in aircraft_ids:
        snapshot = aircraft_state[aircraft_id]
        spec = aircraft_specs[aircraft_id]
        pose = snapshot.pose_xyh
        body_length = body_width = body_area = 0.0
        if scenario.physical_model is not None:
            try:
                body = scenario.physical_model.aircraft_body(
                    aircraft_id, snapshot.wing_state.value
                )
                from shapely.geometry import Polygon

                polygon = Polygon(body.outline_xy_m)
                min_x, min_y, max_x, max_y = polygon.bounds
                body_length = max_x - min_x
                body_width = max_y - min_y
                body_area = polygon.area
            except StopIteration:
                pass
        type_index, type_known = _vocabulary_feature(
            getattr(spec, "aircraft_type", "UNKNOWN"),
            norm.aircraft_type_vocabulary,
        )
        position = (
            "OUTSIDE"
            if snapshot.position_kind == "OUTSIDE"
            else "FORMAL_SITE"
            if snapshot.location_id in formal_set
            else "FREE_POINT"
            if snapshot.location_id in free_set
            else "MOVING"
            if snapshot.position_kind == "MOVING"
            else "LAUNCHED"
            if snapshot.position_kind == "LAUNCHED"
            else "UNKNOWN"
        )
        active_rows = [
            running[item]
            for item in snapshot.active_activity_ids
            if item in running
        ]
        activity_kind = "IDLE"
        if any(item.movement_mode in {MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2} for item in active_rows):
            activity_kind = "TOW"
        elif any(item.action_type in {ActionType.RECOVER, ActionType.MOVE, ActionType.LAUNCH} for item in active_rows):
            activity_kind = "MOTION"
        elif any(item.action_type is ActionType.CHANGE_STATE for item in active_rows):
            activity_kind = "STATE_CHANGE"
        elif active_rows:
            activity_kind = "TASK"
        remaining = max(
            (float(item.finishes_at_min or now) - now for item in active_rows),
            default=0.0,
        )
        owned = [item for item in state.tasks if item.aircraft_id == aircraft_id and item.required]
        complete = [
            item
            for item in owned
            if item.state in {ActivityState.COMPLETED, ActivityState.SKIPPED}
        ]
        node_rows["aircraft"].append(
            _pose_features(pose, coordinate_norm)
            + [
                body_length / coordinate_diagonal,
                body_width / coordinate_diagonal,
                body_area / (coordinate_diagonal * coordinate_diagonal),
                type_index,
                type_known,
            ]
            + _one_hot(position, ("OUTSIDE", "FORMAL_SITE", "FREE_POINT", "MOVING", "LAUNCHED", "UNKNOWN"))
            + _one_hot(snapshot.stage.value, tuple(item.value for item in AircraftStage))
            + _one_hot(snapshot.wing_state.value, tuple(item.value for item in WingState))
            + _one_hot(snapshot.engine_state.value, tuple(item.value for item in EngineState))
            + [float(snapshot.engine_warmed)]
            + _one_hot(activity_kind, ("IDLE", "TASK", "STATE_CHANGE", "MOTION", "TOW"))
            + [
                (recovery_rank[aircraft_id] - state.recovery_index) / max(1, len(aircraft_ids)),
                (launch_rank[aircraft_id] - state.launch_index) / max(1, len(aircraft_ids)),
                _safe_ratio(len(complete), max(1, len(owned))),
                remaining / norm.time_scale_min,
                float(snapshot.location_id in site_index),
            ]
        )

    running_task_ids = {
        item.task_id
        for item in state.running_activities
        if item.task_id is not None
    }
    for task_id in task_ids_tuple:
        snapshot = task_state[task_id]
        spec = operation_specs[task_id]
        predecessors = [task_state[item] for item in spec.predecessor_ids]
        completed_predecessors = [
            item for item in predecessors if item.state is ActivityState.COMPLETED
        ]
        mutex_occupied = bool(set(spec.mutex_operation_ids) & running_task_ids)
        warm_requirement = (
            "NONE"
            if spec.required_warm_up_completed is None
            else "TRUE"
            if spec.required_warm_up_completed
            else "FALSE"
        )
        change = spec.state_change.value if spec.state_change is not None else "NONE"
        operation_type_index, operation_type_known = _vocabulary_feature(
            getattr(
                spec,
                "operation_type",
                spec.state_change.value
                if spec.state_change is not None
                else spec.action_type.value,
            ),
            norm.operation_type_vocabulary,
        )
        node_rows["task"].append(
            [
                snapshot.duration_min / norm.time_scale_min,
                operation_type_index,
                operation_type_known,
            ]
            + _one_hot(snapshot.stage.value, ("RECOVERY", "SUPPORT", "PRELAUNCH"))
            + _one_hot(spec.action_type.value, ("START_TASK", "CHANGE_STATE"))
            + _one_hot(snapshot.state.value, tuple(item.value for item in ActivityState))
            + _one_hot(snapshot.input_state.value, tuple(item.value for item in TaskInputState))
            + [
                float(snapshot.required),
                float(snapshot.state is ActivityState.READY),
                _safe_ratio(len(completed_predecessors), max(1, len(predecessors))),
                float(mutex_occupied),
                len(spec.resource_ids) / norm.resource_count_scale,
                len(spec.eligible_site_ids) / norm.site_count_scale,
            ]
            + _one_hot(change, ("NONE", "FOLD", "UNFOLD", "SHUTDOWN", "START_ENGINE", "WARM_UP"))
            + [
                float(WingState.FOLDED in spec.required_wing_states),
                float(WingState.UNFOLDED in spec.required_wing_states),
            ]
            + [float(item in spec.required_engine_states) for item in EngineState]
            + _one_hot(warm_requirement, ("NONE", "FALSE", "TRUE"))
        )

    site_candidate_zones: dict[str, set[str]] = {item: set() for item in site_ids}
    for action, attributes in zip(actions, attrs_by_action):
        if action.target_location_id in site_candidate_zones:
            site_candidate_zones[action.target_location_id].update(
                str(item) for item in attributes.get("conflict_zone_ids", ())
            )
            for reservation in action.physical_reservations:
                site_candidate_zones[action.target_location_id].update(
                    str(item) for item in reservation.conflict_zone_ids
                )
    committed_zone_sets = [set(item.conflict_zone_ids) for item in committed_reservations]
    for site_id in site_ids:
        snapshot = site_state.get(site_id)
        spec = site_specs.get(site_id)
        stages = snapshot.supported_stages if snapshot is not None else spec.supported_stages if spec else (Stage.RECOVERY,)
        compatible = (
            spec.compatible_aircraft_ids
            if spec is not None and spec.compatible_aircraft_ids
            else aircraft_ids
        )
        fixed_resources = [
            item
            for item in scenario.resources
            if item.site_ids and site_id in item.site_ids
        ]
        zones = site_candidate_zones[site_id]
        blocking = sum(bool(zones & item) for item in committed_zone_sets)
        reachability = site_reachability[site_id]
        node_rows["site"].append(
            _pose_features(site_pose[site_id], coordinate_norm)
            + _one_hot(site_kind[site_id].upper(), ("FORMAL", "FREE"))
            + [float(item in stages) for item in (Stage.RECOVERY, Stage.SUPPORT, Stage.PRELAUNCH, Stage.LAUNCH)]
            + [
                _safe_ratio(len(compatible), max(1, len(aircraft_ids))),
                float(snapshot is not None and snapshot.occupant_aircraft_id is not None),
                float(snapshot is not None and snapshot.reserved_by_activity_id is not None),
                (
                    (now - float(snapshot.occupied_since_min)) / norm.time_scale_min
                    if snapshot is not None and snapshot.occupied_since_min is not None
                    else 0.0
                ),
                _time_delta(
                    snapshot.reserved_until_min if snapshot is not None else None,
                    now,
                    norm.time_scale_min,
                ),
                len(fixed_resources) / norm.resource_count_scale,
            ]
            + _one_hot(
                reachability,
                ("NOT_APPLICABLE", "SUCCESS", "UNKNOWN", "PROVEN_INFEASIBLE"),
            )
            + [_safe_ratio(blocking, max(1, len(committed_reservations)))]
        )

    for resource_id in resource_ids:
        spec = resource_specs[resource_id]
        snapshot = resource_state[resource_id]
        pose = site_pose.get(spec.site_ids[0]) if len(spec.site_ids) == 1 else None
        requiring = [item for item in scenario.operations if resource_id in item.resource_ids]
        resource_type_index, resource_type_known = _vocabulary_feature(
            spec.resource_type, norm.resource_type_vocabulary
        )
        node_rows["resource"].append(
            _one_hot(spec.kind.value, ("SHARED", "FIXED"))
            + [
                resource_type_index,
                resource_type_known,
                spec.capacity / max(1.0, max(item.capacity for item in scenario.resources)),
                len(snapshot.occupied_by_activity_ids) / max(1, spec.capacity),
                float(bool(snapshot.occupied_by_activity_ids)),
                float(bool(spec.site_ids)),
            ]
            + _pose_features(pose, coordinate_norm)
            + [
                _time_delta(snapshot.available_at_min, now, norm.time_scale_min),
                _safe_ratio(len(requiring), max(1, len(scenario.operations))),
            ]
        )

    for vehicle_id in vehicle_ids:
        spec = vehicle_specs[vehicle_id]
        snapshot = vehicle_state[vehicle_id]
        profile = spec.kinematics
        if scenario.physical_model is not None:
            try:
                profile = scenario.physical_model.profile_for_mode(
                    f"VEHICLE:{spec.motion_mode.value}"
                )
            except KeyError:
                profile = spec.kinematics
        subphase = snapshot.current_subphase.value if snapshot.current_subphase is not None else "NONE"
        compatible = spec.compatible_aircraft_ids or aircraft_ids
        node_rows["vehicle"].append(
            _one_hot(spec.motion_mode.value, ("TOW_TYPE_1", "TOW_TYPE_2"))
            + _pose_features(snapshot.pose_xyh, coordinate_norm)
            + [float(snapshot.occupied_by_activity_id is not None)]
            + _one_hot(subphase, ("NONE", "EMPTY_APPROACH", "ATTACH", "TOW", "DETACH"))
            + [
                _time_delta(snapshot.available_at_min, now, norm.time_scale_min),
                float(snapshot.assigned_aircraft_id is not None),
                _safe_ratio(len(compatible), max(1, len(aircraft_ids))),
                float(profile.minimum_speed_mps) / norm.speed_scale_mps,
                float(profile.maximum_speed_mps) / norm.speed_scale_mps,
                float(profile.maximum_acceleration_mps2) / norm.acceleration_scale_mps2,
                float(profile.minimum_turn_radius_m) / norm.turn_radius_scale_m,
                float(profile.allow_reverse),
            ]
        )

    zone_snapshot = {item.conflict_zone_id: item for item in state.conflict_zones}
    for zone_id in conflict_zone_ids:
        committed = [item for item in committed_reservations if zone_id in item.conflict_zone_ids]
        candidate = [item for _a, _i, item in candidate_reservations if zone_id in item.conflict_zone_ids]
        active = [item for item in committed if item.start_min <= now < item.end_min]
        future = [item for item in committed if item.start_min > now]
        releases = [item.next_release_min for item in committed if item.next_release_min >= now]
        protection_types = {item.protection_type.value for item in committed + candidate}
        node_rows["conflict_zone"].append(
            [
                float(bool(active) or (zone_id in zone_snapshot and zone_snapshot[zone_id].occupied_by_activity_id is not None)),
                len(committed) / norm.reservation_count_scale,
                len(candidate) / norm.reservation_count_scale,
                len(active) / norm.reservation_count_scale,
                len(future) / norm.reservation_count_scale,
                _time_delta(min(releases) if releases else None, now, norm.time_scale_min),
                len(protection_types) / 4.0,
            ]
        )

    reservation_records: list[tuple[str, int | None, Any]] = [
        ("COMMITTED", None, item) for item in committed_reservations
    ] + [
        ("CANDIDATE", action_number, item)
        for action_number, _local_index, item in candidate_reservations
    ]
    protection_values = ("MOTION", "ENGINE_REAR_20M", "WING_TRANSITION_ENVELOPE", "CONFLICT_ZONE")
    movement_values = ("NONE", "RECOVER", "TAXI_FORWARD", "TOW_TYPE_1", "TOW_TYPE_2", "LAUNCH", "STATE_CHANGE", "STATIONARY")
    for source, action_number, reservation in reservation_records:
        mode = reservation_motion_mode(reservation, action_number=action_number)
        if mode.startswith("VEHICLE:TOW_TYPE_1"):
            mode = "TOW_TYPE_1"
        elif mode.startswith("VEHICLE:TOW_TYPE_2"):
            mode = "TOW_TYPE_2"
        elif mode.startswith("TOW_TYPE_1"):
            mode = "TOW_TYPE_1"
        elif mode.startswith("TOW_TYPE_2"):
            mode = "TOW_TYPE_2"
        elif mode in {"RECOVERY", "RECOVER"}:
            mode = "RECOVER"
        elif mode == "TAXI":
            mode = "TAXI_FORWARD"
        elif mode not in movement_values:
            mode = "NONE"
        node_rows["reservation"].append(
            [
                _time_delta(reservation.start_min, now, norm.time_scale_min),
                _time_delta(reservation.end_min, now, norm.time_scale_min),
                (reservation.end_min - reservation.start_min) / norm.time_scale_min,
                _time_delta(reservation.next_release_min, now, norm.time_scale_min),
                float(reservation.start_min <= now < reservation.end_min),
                float(reservation.start_min > now),
                float(source == "COMMITTED"),
                float(source == "CANDIDATE"),
            ]
            + _one_hot(reservation.protection_type.value, protection_values)
            + [
                len(reservation.entity_ids) / max(1, len(aircraft_ids) + len(vehicle_ids)),
                len(reservation.trajectory_ids) / norm.reservation_count_scale,
                len(reservation.conflict_zone_ids) / norm.site_count_scale,
            ]
            + _one_hot(mode, movement_values)
        )

    launch_pose = (
        scenario.physical_model.launch_exit_pose.as_xyh_deg()
        if scenario.physical_model is not None
        else None
    )
    launch_running = [
        item for item in state.running_activities if item.action_type is ActionType.LAUNCH
    ]
    allowed_aircraft = {
        aircraft_id
        for route in scenario.routes
        if route.destination_id == "LAUNCH_EXIT"
        for aircraft_id in (
            route.compatible_aircraft_ids or aircraft_ids
        )
    }
    if not allowed_aircraft:
        allowed_aircraft = set(aircraft_ids)
    next_aircraft_id = (
        scenario.config.launch_order[state.launch_index]
        if state.launch_index < len(scenario.config.launch_order)
        else None
    )
    next_aircraft = aircraft_state.get(next_aircraft_id or "")
    launch_candidate_zones = {
        zone_id
        for action in actions
        if action.action_type is ActionType.LAUNCH
        for reservation in action.physical_reservations
        for zone_id in reservation.conflict_zone_ids
    }
    blocking_launch = sum(
        bool(launch_candidate_zones & set(item.conflict_zone_ids))
        for item in committed_reservations
    )
    launch_release = max(
        (float(item.finishes_at_min or now) for item in launch_running),
        default=now,
    )
    node_rows["launch_site"].append(
        _pose_features(launch_pose, coordinate_norm)
        + [
            float(bool(launch_running)),
            _safe_ratio(len(allowed_aircraft), max(1, len(aircraft_ids))),
            float(any(item.action_type is ActionType.LAUNCH for item in actions)),
            float(next_aircraft is not None and next_aircraft.engine_warmed),
            _time_delta(launch_release, now, norm.time_scale_min),
            _safe_ratio(blocking_launch, max(1, len(committed_reservations))),
        ]
    )

    for node_type in NODE_TYPE_NAMES:
        expected = NODE_FEATURE_DIMS[node_type]
        if any(len(row) != expected for row in node_rows[node_type]):
            actual = sorted({len(row) for row in node_rows[node_type]})
            raise RuntimeError(
                f"{node_type} feature implementation {actual!r} != schema {expected}"
            )

    edge_rows: dict[str, list[tuple[int, int]]] = {
        name: [] for name in EDGE_TYPE_NAMES
    }

    def edge(relation: str, source: int, target: int) -> None:
        pair = (int(source), int(target))
        if pair not in edge_rows[relation]:
            edge_rows[relation].append(pair)

    for node_type in NODE_TYPE_NAMES[1:]:
        for index in range(len(node_ids[node_type])):
            edge(f"global:has_{node_type}:{node_type}", 0, index)
            edge(f"{node_type}:to_global:global", index, 0)

    for task_id in task_ids_tuple:
        operation = operation_specs[task_id]
        ai, ti = aircraft_index[operation.aircraft_id], task_index[task_id]
        edge("aircraft:owns:task", ai, ti)
        edge("task:owned_by:aircraft", ti, ai)
        for predecessor_id in operation.predecessor_ids:
            if predecessor_id in task_index:
                pi = task_index[predecessor_id]
                edge("task:precedes:task", pi, ti)
                edge("task:succeeds:task", ti, pi)
        for other_id in operation.mutex_operation_ids:
            if other_id in task_index:
                edge("task:excludes:task", ti, task_index[other_id])
        for resource_id in operation.resource_ids:
            if resource_id in resource_index:
                ri = resource_index[resource_id]
                edge("task:requires:resource", ti, ri)
                edge("resource:required_by:task", ri, ti)
        compatible_sites = (
            operation.eligible_site_ids
            if operation.eligible_site_ids
            else tuple(
                item
                for item in site_ids
                if operation.stage
                in (
                    site_state[item].supported_stages
                    if item in site_state
                    else site_specs[item].supported_stages
                    if item in site_specs
                    else (Stage.RECOVERY,)
                )
            )
        )
        for site_id in compatible_sites:
            if site_id in site_index:
                si = site_index[site_id]
                edge("task:compatible_with:site", ti, si)
                edge("site:supports:task", si, ti)

    for aircraft_id in aircraft_ids:
        snapshot = aircraft_state[aircraft_id]
        if snapshot.location_id in site_index:
            ai, si = aircraft_index[aircraft_id], site_index[snapshot.location_id]
            edge("aircraft:occupies:site", ai, si)
            edge("site:occupied_by:aircraft", si, ai)
    for vehicle_id in vehicle_ids:
        vehicle = vehicle_specs[vehicle_id]
        compatible = vehicle.compatible_aircraft_ids or aircraft_ids
        for aircraft_id in compatible:
            if aircraft_id in aircraft_index:
                ai, vi = aircraft_index[aircraft_id], vehicle_index[vehicle_id]
                edge("aircraft:compatible_with:vehicle", ai, vi)
                edge("vehicle:compatible_with:aircraft", vi, ai)
        location_id = vehicle_state[vehicle_id].location_id
        if location_id in site_index:
            vi, si = vehicle_index[vehicle_id], site_index[location_id]
            edge("vehicle:located_at:site", vi, si)
            edge("site:hosts_vehicle:vehicle", si, vi)
    for resource_id in resource_ids:
        for site_id in resource_specs[resource_id].site_ids:
            if site_id in site_index:
                ri, si = resource_index[resource_id], site_index[site_id]
                edge("resource:located_at:site", ri, si)
                edge("site:hosts_resource:resource", si, ri)

    for route in scenario.routes:
        if route.origin_id in site_index and route.destination_id in site_index:
            edge("site:connects_to:site", site_index[route.origin_id], site_index[route.destination_id])
        elif route.origin_id in site_index and route.destination_id == "LAUNCH_EXIT":
            edge("site:connects_to:launch_site", site_index[route.origin_id], 0)
            edge("launch_site:reachable_from:site", 0, site_index[route.origin_id])
    for action, attributes in zip(actions, attrs_by_action):
        origin_id = attributes.get("origin_id")
        target_id = action.target_location_id
        if origin_id in site_index and target_id in site_index:
            edge("site:connects_to:site", site_index[origin_id], site_index[target_id])
        if origin_id in site_index and action.action_type is ActionType.LAUNCH:
            edge("site:connects_to:launch_site", site_index[origin_id], 0)
            edge("launch_site:reachable_from:site", 0, site_index[origin_id])

    if scenario.physical_model is not None:
        from .four_stage_physics import PhysicalPose, body_polygon

        for left_position, left_id in enumerate(site_ids):
            left_pose = site_pose[left_id]
            if left_pose is None:
                continue
            for right_position in range(left_position + 1, len(site_ids)):
                right_id = site_ids[right_position]
                right_pose = site_pose[right_id]
                if right_pose is None:
                    continue
                conflict = False
                for aircraft_id in aircraft_ids:
                    try:
                        body = scenario.physical_model.aircraft_body(aircraft_id, "UNFOLDED")
                    except StopIteration:
                        continue
                    left_shape = body_polygon(body, PhysicalPose.from_xyh_deg(left_pose))
                    right_shape = body_polygon(body, PhysicalPose.from_xyh_deg(right_pose))
                    if left_shape.distance(right_shape) < scenario.physical_model.clearance_m + 1e-9:
                        conflict = True
                        break
                if conflict:
                    edge("site:conflicts_with:site", left_position, right_position)
                    edge("site:conflicts_with:site", right_position, left_position)

    for reservation_number, (_source, _action_number, reservation) in enumerate(reservation_records):
        for entity_id in reservation.entity_ids:
            if entity_id in aircraft_index:
                ai = aircraft_index[entity_id]
                edge("aircraft:participates_in:reservation", ai, reservation_number)
                edge("reservation:belongs_to_aircraft:aircraft", reservation_number, ai)
            if entity_id in vehicle_index:
                vi = vehicle_index[entity_id]
                edge("vehicle:participates_in:reservation", vi, reservation_number)
                edge("reservation:belongs_to_vehicle:vehicle", reservation_number, vi)
        for zone_id in reservation.conflict_zone_ids:
            zi = conflict_zone_index[zone_id]
            edge("reservation:reserves:conflict_zone", reservation_number, zi)
            edge("conflict_zone:reserved_by:reservation", zi, reservation_number)

    for aircraft_id in sorted(allowed_aircraft, key=lambda item: aircraft_index.get(item, 10**9)):
        if aircraft_id in aircraft_index:
            ai = aircraft_index[aircraft_id]
            edge("aircraft:allowed_at:launch_site", ai, 0)
            edge("launch_site:allows:aircraft", 0, ai)

    action_rows: list[list[float]] = []
    action_links: list[FourStageActionLinks] = []
    for action_number, (action, attributes) in enumerate(zip(actions, attrs_by_action)):
        aircraft_id = action.aircraft_id
        aircraft = aircraft_state.get(aircraft_id or "")
        start_pose = None
        if action.action_type is ActionType.RECOVER and scenario.physical_model is not None:
            start_pose = scenario.physical_model.recovery_entry_pose.as_xyh_deg()
        elif aircraft is not None:
            start_pose = aircraft.pose_xyh
        end_pose = action.target_pose_xyh
        if end_pose is None and action.target_location_id in site_pose:
            end_pose = site_pose[action.target_location_id]
        if end_pose is None and action.action_type is ActionType.LAUNCH and scenario.physical_model is not None:
            end_pose = scenario.physical_model.launch_exit_pose.as_xyh_deg()
        status = str(action.planning_result_status or "NONE")
        reachability = str(attributes.get("exit_reachability", "NOT_APPLICABLE"))
        if action.action_type is ActionType.ADVANCE:
            source = "ADVANCE"
        elif not action.physical_candidate_id:
            source = "P1_ROUTE"
        elif attributes.get("free_recovery"):
            source = "P2_FREE"
        else:
            source = "P2_FORMAL"
        if not action.physical_candidate_id:
            evidence = "P1_PREVALIDATED"
        elif any(item.certification_method.value == "SAMPLED_ONLY" for item in action.physical_trajectories):
            evidence = "P2_MIXED_SAMPLED"
        elif action.physical_trajectories:
            evidence = "P2_CONTINUOUS"
        else:
            evidence = "OTHER"
        mode = action.movement_mode.value if action.movement_mode is not None else "NONE"
        zones = {
            str(item) for item in attributes.get("conflict_zone_ids", ())
        }
        for reservation in action.physical_reservations:
            zones.update(str(item) for item in reservation.conflict_zone_ids)
        target_snapshot = site_state.get(action.target_location_id or "")
        release_values = [
            target_snapshot.reserved_until_min
            if target_snapshot is not None
            else None
        ]
        release_values.extend(
            resource_state[item].available_at_min
            for item in action.resource_ids
            if item in resource_state
        )
        if action.vehicle_id in vehicle_state:
            release_values.append(vehicle_state[action.vehicle_id].available_at_min)
        actual_releases = [float(item) for item in release_values if item is not None]
        target_release = max(actual_releases, default=now)
        profile = None
        profile_ids = tuple(str(item) for item in attributes.get("kinematic_profile_ids", ()))
        if scenario.physical_model is not None and profile_ids:
            try:
                profile = scenario.physical_model.profile(profile_ids[0])
            except StopIteration:
                profile = None
        if profile is None and action.movement_mode is MotionMode.TAXI_FORWARD:
            profile = scenario.taxi_kinematics
        elif (
            profile is None
            and action.movement_mode in {MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2}
            and action.vehicle_id in vehicle_specs
        ):
            profile = vehicle_specs[action.vehicle_id].kinematics
        profile_identity = (
            profile_ids[0]
            if profile_ids
            else f"P1:{mode}"
            if mode != "NONE"
            else "NONE"
        )
        profile_index, profile_known = _vocabulary_feature(
            profile_identity, norm.kinematic_profile_vocabulary
        )
        operation = operation_specs.get(action.task_id or "")
        requires_unfolded = (
            action.action_type is ActionType.LAUNCH
            or operation is not None
            and WingState.UNFOLDED in operation.required_wing_states
        )
        requires_running = (
            action.action_type in {ActionType.RECOVER, ActionType.LAUNCH}
            or action.movement_mode is MotionMode.TAXI_FORWARD
            or operation is not None
            and EngineState.RUNNING in operation.required_engine_states
        )
        requires_warm = (
            action.action_type is ActionType.LAUNCH
            and aircraft_id is not None
            and aircraft_specs[aircraft_id].require_warm_up_for_launch
        ) or (
            operation is not None
            and operation.required_warm_up_completed is True
        )
        resource_load = sum(
            1.0 / max(1, resource_specs[item].capacity)
            for item in action.resource_ids
            if item in resource_specs
        )
        action_rows.append(
            _one_hot(action.action_type.value, tuple(item.value for item in ActionType))
            + _one_hot(mode, ("NONE", "TAXI_FORWARD", "TOW_TYPE_1", "TOW_TYPE_2"))
            + _one_hot(status, ("NONE", "SUCCESS", "NO_PATH", "PROVEN_INFEASIBLE", "TIMEOUT", "ERROR"))
            + _one_hot(reachability, ("NOT_APPLICABLE", "SUCCESS", "UNKNOWN", "PROVEN_INFEASIBLE"))
            + _one_hot(evidence, ("P1_PREVALIDATED", "P2_CONTINUOUS", "P2_MIXED_SAMPLED", "OTHER"))
            + _one_hot(source, ("ADVANCE", "P1_ROUTE", "P2_FORMAL", "P2_FREE"))
            + [
                action.estimated_duration_min / norm.time_scale_min,
                float(attributes.get("path_length_m") or 0.0) / coordinate_diagonal,
                float(attributes.get("minimum_clearance_m") or 0.0) / coordinate_diagonal,
            ]
            + _pose_features(start_pose, coordinate_norm)
            + _pose_features(end_pose, coordinate_norm)
            + [
                len(action.resource_ids) / norm.resource_count_scale,
                resource_load,
                len(zones) / norm.site_count_scale,
                _time_delta(target_release, now, norm.time_scale_min),
                (
                    (recovery_rank[aircraft_id] - state.recovery_index) / max(1, len(aircraft_ids))
                    if aircraft_id in recovery_rank
                    else 0.0
                ),
                (
                    (launch_rank[aircraft_id] - state.launch_index) / max(1, len(aircraft_ids))
                    if aircraft_id in launch_rank
                    else 0.0
                ),
                state.physical_state_revision / norm.revision_scale,
                float(action.action_type is ActionType.ADVANCE),
                (
                    action.estimated_duration_min / norm.time_scale_min
                    if action.action_type is ActionType.ADVANCE
                    else 0.0
                ),
                profile_index,
                profile_known,
                (float(profile.maximum_speed_mps) / norm.speed_scale_mps if profile is not None else 0.0),
                (float(profile.maximum_acceleration_mps2) / norm.acceleration_scale_mps2 if profile is not None else 0.0),
                (float(profile.minimum_turn_radius_m) / norm.turn_radius_scale_m if profile is not None else 0.0),
                float(requires_unfolded),
                float(requires_running),
                float(requires_warm),
            ]
        )
        action_links.append(
            FourStageActionLinks(
                aircraft_index=aircraft_index.get(action.aircraft_id or "", -1),
                task_index=task_index.get(action.task_id or "", -1),
                target_site_index=site_index.get(action.target_location_id or "", -1),
                vehicle_index=vehicle_index.get(action.vehicle_id or "", -1),
                launch_site_index=(0 if action.action_type is ActionType.LAUNCH else -1),
                resource_indices=tuple(
                    resource_index[item]
                    for item in action.resource_ids
                    if item in resource_index
                ),
                reservation_indices=tuple(action_reservation_indices[action_number]),
                conflict_zone_indices=tuple(
                    conflict_zone_index[item] for item in zone_ids if item in zones
                ),
            )
        )
    if any(len(row) != ACTION_FEATURE_DIM for row in action_rows):
        actual = sorted({len(row) for row in action_rows})
        raise RuntimeError(f"action feature implementation {actual!r} != schema {ACTION_FEATURE_DIM}")

    node_type_slices: dict[str, tuple[int, int]] = {}
    padded_rows: list[list[float]] = []
    cursor = 0
    for node_type in NODE_TYPE_NAMES:
        rows = node_rows[node_type]
        node_type_slices[node_type] = (cursor, cursor + len(rows))
        for row in rows:
            padded_rows.append(row + [0.0] * (MAX_NODE_FEATURE_DIM - len(row)))
        cursor += len(rows)
    node_matrix = np.asarray(padded_rows, dtype=np.float32)
    if node_matrix.size == 0:
        node_matrix = np.empty((0, MAX_NODE_FEATURE_DIM), dtype=np.float32)
    action_matrix = np.asarray(action_rows, dtype=np.float32)
    if action_matrix.size == 0:
        action_matrix = np.empty((0, ACTION_FEATURE_DIM), dtype=np.float32)
    local_edge_index = {
        relation: (
            np.asarray(edge_rows[relation], dtype=np.int64).T
            if edge_rows[relation]
            else np.empty((2, 0), dtype=np.int64)
        )
        for relation in EDGE_TYPE_NAMES
    }
    flat_edges: list[tuple[int, int]] = []
    flat_edge_types: list[int] = []
    for relation_id, relation in enumerate(EDGE_TYPE_NAMES):
        source_type, _relation_name, target_type = relation.split(":", 2)
        source_offset = node_type_slices[source_type][0]
        target_offset = node_type_slices[target_type][0]
        values = local_edge_index[relation]
        for column in range(values.shape[1]):
            flat_edges.append(
                (
                    source_offset + int(values[0, column]),
                    target_offset + int(values[1, column]),
                )
            )
            flat_edge_types.append(relation_id)
    edge_index = (
        np.asarray(flat_edges, dtype=np.int64).T
        if flat_edges
        else np.empty((2, 0), dtype=np.int64)
    )
    edge_type_ids = np.asarray(flat_edge_types, dtype=np.int64)

    def global_index(node_type: str, local_index: int) -> int:
        return (
            node_type_slices[node_type][0] + local_index
            if local_index >= 0
            else -1
        )

    absolute_links = tuple(
        FourStageActionLinks(
            aircraft_index=global_index("aircraft", item.aircraft_index),
            task_index=global_index("task", item.task_index),
            target_site_index=global_index("site", item.target_site_index),
            vehicle_index=global_index("vehicle", item.vehicle_index),
            launch_site_index=global_index("launch_site", item.launch_site_index),
            resource_indices=tuple(
                global_index("resource", value) for value in item.resource_indices
            ),
            reservation_indices=tuple(
                global_index("reservation", value)
                for value in item.reservation_indices
            ),
            conflict_zone_indices=tuple(
                global_index("conflict_zone", value)
                for value in item.conflict_zone_indices
            ),
        )
        for item in action_links
    )
    return FourStageGraphObservation(
        scenario_identity=scenario.config.scenario_identity,
        layout_family=layout_family,
        state_fingerprint=state.fingerprint(),
        physical_state_revision=state.physical_state_revision,
        normalization=norm,
        node_features=node_matrix,
        node_type_slices=node_type_slices,
        node_ids=node_ids,
        edge_index=edge_index,
        edge_type_ids=edge_type_ids,
        action_features=action_matrix,
        action_ids=tuple(item.action_id for item in actions),
        action_fingerprints=tuple(item.fingerprint() for item in actions),
        action_links=absolute_links,
        committed_reservation_count=len(committed_reservations),
        candidate_reservation_count=len(candidate_reservations),
        coordinate_bounds_xy_m=tuple(float(item) for item in coordinate_bounds),
        coordinate_length_scale_m=coordinate_diagonal,
    )


__all__ = [
    "FOUR_STAGE_GRAPH_SCHEMA_VERSION",
    "FOUR_STAGE_ACTION_SCHEMA_VERSION",
    "GRAPH_SCHEMA_VERSION",
    "ACTION_SCHEMA_VERSION",
    "NODE_TYPE_NAMES",
    "EDGE_TYPE_NAMES",
    "NODE_FEATURE_NAMES",
    "NODE_FEATURE_DIMS",
    "MAX_NODE_FEATURE_DIM",
    "ACTION_FEATURE_NAMES",
    "ACTION_FEATURE_DIM",
    "FourStageNormalizationSpec",
    "FourStageActionLinks",
    "FourStageGraphObservation",
    "build_four_stage_observation",
]
