from __future__ import annotations

from dataclasses import replace

import numpy as np

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    ArrivalConfig,
    EnvironmentFrame,
    MotionMode,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import (
    ACTION_FEATURE_DIM,
    EDGE_TYPE_NAMES,
    MAX_NODE_FEATURE_DIM,
    NODE_FEATURE_DIMS,
    NODE_TYPE_NAMES,
    FourStageGraphObservation,
    FourStageNormalizationSpec,
    build_four_stage_observation,
)
from deck_rl_v2.rl.four_stage_physics import PhysicalPose
from deck_rl_v2.rl.four_stage_policy import DeterministicFourStagePolicy

from scenario_fixtures import (
    p1_lifecycle_scenario,
    single_aircraft_scenario,
    two_aircraft_scenario,
)
from test_p2_environment_integration import physical_lifecycle_scenario


def _edge_count(observation, relation: str) -> int:
    relation_id = EDGE_TYPE_NAMES.index(relation)
    return int(np.count_nonzero(observation.edge_type_ids == relation_id))


def _renamed_single_scenario():
    scenario = single_aircraft_scenario()
    aircraft_map = {"A1": "JET_X"}
    site_map = {"R1": "PAD_R", "P1": "PAD_P"}
    resource_map = {"SERVICE_1": "RESOURCE_X"}
    vehicle_map = {"T1": "TRACTOR_X"}
    operation_map = {"A1:service": "JOB_SERVICE", "A1:warmup": "JOB_WARM"}
    zone_map = {
        "RECOVERY_LANE": "ZONE_ALPHA",
        "CENTER_LANE": "ZONE_BETA",
        "LAUNCH_LANE": "ZONE_GAMMA",
    }

    def endpoint(value: str) -> str:
        return site_map.get(value, value)

    config = replace(
        scenario.config,
        scenario_identity="renamed-single",
        recovery_order=("JET_X",),
        launch_order=("JET_X",),
        arrival=ArrivalConfig(
            scenario.config.arrival.mode,
            fixed_times_min=(("JET_X", 0.0),),
        ),
    )
    aircraft = tuple(
        replace(
            item,
            aircraft_id=aircraft_map[item.aircraft_id],
            recovery_operation_ids=tuple(
                operation_map[value] for value in item.recovery_operation_ids
            ),
            support_operation_ids=tuple(
                operation_map[value] for value in item.support_operation_ids
            ),
            prelaunch_operation_ids=tuple(
                operation_map[value] for value in item.prelaunch_operation_ids
            ),
        )
        for item in scenario.aircraft
    )
    sites = tuple(
        replace(
            item,
            site_id=site_map[item.site_id],
            compatible_aircraft_ids=tuple(
                aircraft_map[value] for value in item.compatible_aircraft_ids
            ),
        )
        for item in scenario.sites
    )
    resources = tuple(
        replace(
            item,
            resource_id=resource_map[item.resource_id],
            site_ids=tuple(endpoint(value) for value in item.site_ids),
        )
        for item in scenario.resources
    )
    vehicles = tuple(
        replace(
            item,
            vehicle_id=vehicle_map[item.vehicle_id],
            initial_location_id=endpoint(item.initial_location_id),
            compatible_aircraft_ids=tuple(
                aircraft_map[value] for value in item.compatible_aircraft_ids
            ),
        )
        for item in scenario.vehicles
    )
    operations = tuple(
        replace(
            item,
            operation_id=operation_map[item.operation_id],
            aircraft_id=aircraft_map[item.aircraft_id],
            predecessor_ids=tuple(
                operation_map[value] for value in item.predecessor_ids
            ),
            mutex_operation_ids=tuple(
                operation_map[value] for value in item.mutex_operation_ids
            ),
            eligible_site_ids=tuple(endpoint(value) for value in item.eligible_site_ids),
            resource_ids=tuple(resource_map[value] for value in item.resource_ids),
        )
        for item in scenario.operations
    )
    routes = tuple(
        replace(
            item,
            route_id=f"RENAMED_ROUTE_{index}",
            origin_id=endpoint(item.origin_id),
            destination_id=endpoint(item.destination_id),
            vehicle_id=(vehicle_map[item.vehicle_id] if item.vehicle_id else None),
            vehicle_start_location_id=(
                endpoint(item.vehicle_start_location_id)
                if item.vehicle_start_location_id
                else None
            ),
            compatible_aircraft_ids=tuple(
                aircraft_map[value] for value in item.compatible_aircraft_ids
            ),
            conflict_zone_ids=tuple(zone_map[value] for value in item.conflict_zone_ids),
        )
        for index, item in enumerate(scenario.routes)
    )
    return replace(
        scenario,
        config=config,
        aircraft=aircraft,
        sites=sites,
        resources=resources,
        vehicles=vehicles,
        operations=operations,
        routes=routes,
    )


def test_graph_contains_all_nine_node_types_and_key_relations() -> None:
    scenario = single_aircraft_scenario()
    observation = build_four_stage_observation(
        scenario, FourStageEventEnv(scenario).frame()
    )

    assert tuple(observation.node_type_slices) == NODE_TYPE_NAMES
    assert all(
        observation.slice_for(name).stop > observation.slice_for(name).start
        for name in NODE_TYPE_NAMES
    )
    assert observation.node_features.shape[1] == MAX_NODE_FEATURE_DIM
    assert observation.action_features.shape[1] == ACTION_FEATURE_DIM
    assert _edge_count(observation, "aircraft:owns:task") == 2
    assert _edge_count(observation, "task:requires:resource") == 1
    assert _edge_count(observation, "aircraft:compatible_with:vehicle") == 1
    assert _edge_count(observation, "site:connects_to:site") >= 1
    assert _edge_count(observation, "site:connects_to:launch_site") == 1
    assert _edge_count(observation, "reservation:reserves:conflict_zone") >= 1
    assert _edge_count(observation, "global:has_aircraft:aircraft") == 1


def test_builder_emits_every_versioned_relation_type_across_public_frames() -> None:
    relations: set[str] = set()

    def remember(observation) -> None:
        relations.update(
            EDGE_TYPE_NAMES[int(relation_id)]
            for relation_id in observation.edge_type_ids.tolist()
        )

    remember(
        build_four_stage_observation(
            single_aircraft_scenario(),
            FourStageEventEnv(single_aircraft_scenario()).frame(),
        )
    )

    lifecycle = p1_lifecycle_scenario()
    lifecycle = replace(
        lifecycle,
        operations=tuple(
            replace(operation, mutex_operation_ids=("A1:final",))
            if operation.operation_id == "A1:service"
            else replace(operation, mutex_operation_ids=("A1:service",))
            if operation.operation_id == "A1:final"
            else operation
            for operation in lifecycle.operations
        ),
        routes=tuple(
            replace(route, conflict_zone_ids=("TOW_ZONE",))
            if route.motion_mode in {MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2}
            else route
            for route in lifecycle.routes
        ),
    )
    lifecycle_env = FourStageEventEnv(lifecycle)
    policy = DeterministicFourStagePolicy()
    for _ in range(100):
        frame = lifecycle_env.frame()
        remember(build_four_stage_observation(lifecycle, frame))
        if lifecycle_env.done:
            break
        lifecycle_env.step(policy.choose(frame.candidate_actions))
    assert lifecycle_env.episode_artifact().success

    physical = physical_lifecycle_scenario()
    assert physical.physical_model is not None
    close_model = replace(
        physical.physical_model,
        location_poses=tuple(
            replace(item, pose=PhysicalPose(22.0, 0.0, 0.0))
            if item.location_id == "P1"
            else item
            for item in physical.physical_model.location_poses
        ),
    )
    close_sites = replace(physical, physical_model=close_model)
    remember(
        build_four_stage_observation(
            close_sites,
            FourStageEventEnv(close_sites).frame(),
        )
    )

    assert relations == set(EDGE_TYPE_NAMES), sorted(set(EDGE_TYPE_NAMES) - relations)


def test_lossless_committed_and_candidate_reservations_are_one_node_each() -> None:
    scenario = physical_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    initial = env.frame()
    initial_observation = build_four_stage_observation(scenario, initial)
    expected_candidates = sum(
        len(item.physical_reservations) for item in initial.candidate_actions
    )
    assert initial_observation.committed_reservation_count == len(
        initial.state.physical_reservations
    )
    assert initial_observation.candidate_reservation_count == expected_candidates

    recover = initial.candidate_actions[0]
    result = env.step(recover)
    running = build_four_stage_observation(scenario, result.frame)
    reservation_slice = running.slice_for("reservation")
    assert running.committed_reservation_count == len(
        result.frame.state.physical_reservations
    )
    assert reservation_slice.stop - reservation_slice.start == (
        running.committed_reservation_count + running.candidate_reservation_count
    )
    assert running.reservation_encoding == "LOSSLESS_INTERVAL_NODES_V1"
    assert running.markov_boundary == (
        "LOSSLESS_RESERVATIONS_PENDING_EVENTS_SUMMARIZED"
    )
    assert running.is_markov is False
    assert _edge_count(running, "reservation:reserves:conflict_zone") > 0
    assert _edge_count(running, "aircraft:participates_in:reservation") > 0


def test_graph_is_deterministic_read_only_round_trippable_and_side_effect_free() -> None:
    scenario = physical_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    frame = env.frame()
    state_before = frame.state.fingerprint()
    scenario_before = scenario.fingerprint()
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))

    left = build_four_stage_observation(scenario, frame, normalization)
    right = build_four_stage_observation(scenario, frame, normalization)
    restored = FourStageGraphObservation.from_dict(left.as_dict())

    assert left.fingerprint() == right.fingerprint() == restored.fingerprint()
    assert np.array_equal(left.node_features, right.node_features)
    assert np.array_equal(left.action_features, right.action_features)
    assert np.array_equal(left.edge_index, right.edge_index)
    assert left.node_features.flags.writeable is False
    assert left.action_features.flags.writeable is False
    assert left.edge_index.flags.writeable is False
    assert left.edge_type_ids.flags.writeable is False
    assert frame.state.fingerprint() == state_before
    assert scenario.fingerprint() == scenario_before
    assert env.frame().state.fingerprint() == state_before


def test_entity_renaming_changes_mappings_not_numeric_semantics() -> None:
    original = single_aircraft_scenario()
    renamed = _renamed_single_scenario()
    normalization = FourStageNormalizationSpec.from_scenarios((original, renamed))
    left = build_four_stage_observation(
        original, FourStageEventEnv(original).frame(), normalization
    )
    right = build_four_stage_observation(
        renamed, FourStageEventEnv(renamed).frame(), normalization
    )

    assert left.node_ids != right.node_ids
    assert left.action_ids != right.action_ids
    renamed_ids = {
        "global": {"GLOBAL": "GLOBAL"},
        "aircraft": {"A1": "JET_X"},
        "task": {"A1:service": "JOB_SERVICE", "A1:warmup": "JOB_WARM"},
        "site": {"R1": "PAD_R", "P1": "PAD_P"},
        "resource": {"SERVICE_1": "RESOURCE_X"},
        "vehicle": {"T1": "TRACTOR_X"},
        "conflict_zone": {
            "RECOVERY_LANE": "ZONE_ALPHA",
            "CENTER_LANE": "ZONE_BETA",
            "LAUNCH_LANE": "ZONE_GAMMA",
        },
        "reservation": {
            value: value for value in left.node_ids["reservation"]
        },
        "launch_site": {"LAUNCH_EXIT": "LAUNCH_EXIT"},
    }
    right_global_to_left: dict[int, int] = {}
    for node_type in NODE_TYPE_NAMES:
        left_slice = left.slice_for(node_type)
        right_slice = right.slice_for(node_type)
        right_local = {
            identity: index
            for index, identity in enumerate(right.node_ids[node_type])
        }
        for left_local, left_id in enumerate(left.node_ids[node_type]):
            right_id = renamed_ids[node_type][left_id]
            right_index = right_local[right_id]
            assert np.array_equal(
                left.node_features[left_slice.start + left_local],
                right.node_features[right_slice.start + right_index],
            )
            right_global_to_left[right_slice.start + right_index] = (
                left_slice.start + left_local
            )
    assert np.array_equal(left.action_features, right.action_features)
    left_edges = sorted(
        (
            int(left.edge_type_ids[index]),
            int(left.edge_index[0, index]),
            int(left.edge_index[1, index]),
        )
        for index in range(left.edge_index.shape[1])
    )
    renamed_edges = sorted(
        (
            int(right.edge_type_ids[index]),
            right_global_to_left[int(right.edge_index[0, index])],
            right_global_to_left[int(right.edge_index[1, index])],
        )
        for index in range(right.edge_index.shape[1])
    )
    assert left_edges == renamed_edges


def test_entity_counts_change_rows_but_never_schema_widths() -> None:
    one = single_aircraft_scenario()
    two = two_aircraft_scenario()
    normalization = FourStageNormalizationSpec.from_scenarios((one, two))
    first = build_four_stage_observation(
        one, FourStageEventEnv(one).frame(), normalization
    )
    second = build_four_stage_observation(
        two, FourStageEventEnv(two).frame(), normalization
    )

    assert first.features_for("aircraft").shape[0] == 1
    assert second.features_for("aircraft").shape[0] == 2
    for name in NODE_TYPE_NAMES:
        assert first.features_for(name).shape[1] == NODE_FEATURE_DIMS[name]
        assert second.features_for(name).shape[1] == NODE_FEATURE_DIMS[name]
    assert first.action_features.shape[1] == second.action_features.shape[1] == 58
