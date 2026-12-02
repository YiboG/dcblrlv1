from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ActionType,
    EnvironmentFrame,
    MotionMode,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import (
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_NAMES,
    FourStageNormalizationSpec,
    build_four_stage_observation,
)
from deck_rl_v2.rl.four_stage_policy import DeterministicFourStagePolicy

from scenario_fixtures import p1_lifecycle_scenario, single_aircraft_scenario
from test_p2_environment_integration import physical_threshold_scenario


FEATURE = {name: index for index, name in enumerate(ACTION_FEATURE_NAMES)}


def _advance_until(env: FourStageEventEnv, predicate):
    policy = DeterministicFourStagePolicy()
    for _ in range(200):
        actions = env.candidate_actions()
        match = next((item for item in actions if predicate(item)), None)
        if match is not None:
            return match
        env.step(policy.choose(actions))
    raise AssertionError("requested action was not reached")


def _in_slice(index: int, observation, node_type: str) -> bool:
    bounds = observation.slice_for(node_type)
    return bounds.start <= index < bounds.stop


def test_action_rows_match_current_candidate_catalogue_exactly() -> None:
    scenario = physical_threshold_scenario(13)
    env = FourStageEventEnv(scenario)
    frame = env.frame()
    observation = build_four_stage_observation(scenario, frame)

    assert observation.action_features.shape == (
        len(frame.candidate_actions),
        ACTION_FEATURE_DIM,
    )
    assert observation.action_ids == tuple(
        item.action_id for item in frame.candidate_actions
    )
    assert observation.action_fingerprints == tuple(
        item.fingerprint() for item in frame.candidate_actions
    )
    assert len(observation.action_links) == len(frame.candidate_actions)
    assert np.isfinite(observation.action_features).all()


def test_advance_action_has_no_entity_links_and_exact_public_event_delta() -> None:
    scenario = single_aircraft_scenario()
    env = FourStageEventEnv(scenario)
    recover = next(
        item for item in env.candidate_actions() if item.action_type is ActionType.RECOVER
    )
    frame = env.step(recover).frame
    observation = build_four_stage_observation(scenario, frame)
    index = next(
        offset
        for offset, item in enumerate(frame.candidate_actions)
        if item.action_type is ActionType.ADVANCE
    )
    action = frame.candidate_actions[index]
    row = observation.action_features[index]
    links = observation.action_links[index]

    assert row[FEATURE["type_advance"]] == 1.0
    assert row[FEATURE["is_advance"]] == 1.0
    assert row[FEATURE["advance_next_event_delta_norm"]] == np.float32(
        action.estimated_duration_min / observation.normalization.time_scale_min
    )
    assert links.aircraft_index == -1
    assert links.task_index == -1
    assert links.target_site_index == -1
    assert links.vehicle_index == -1
    assert links.launch_site_index == -1
    assert links.resource_indices == ()
    assert links.reservation_indices == ()
    assert links.conflict_zone_indices == ()


def test_free_point_reachability_three_state_schema_is_explicit() -> None:
    scenario = physical_threshold_scenario(13)
    env = FourStageEventEnv(scenario)
    frame = env.frame()
    free = next(
        item
        for item in frame.candidate_actions
        if item.action_type is ActionType.RECOVER
        and dict(item.attributes).get("free_recovery")
    )
    variants = []
    for status in ("SUCCESS", "UNKNOWN", "PROVEN_INFEASIBLE"):
        attributes = dict(free.attributes)
        attributes["exit_reachability"] = status
        variants.append(
            replace(
                free,
                action_id=f"reachability:{status}",
                attributes=tuple(sorted(attributes.items())),
            )
        )
    synthetic = EnvironmentFrame(
        state=frame.state,
        candidate_actions=tuple(variants),
        complete_legal_action_count=len(variants),
    )
    observation = build_four_stage_observation(scenario, synthetic)

    expected_columns = (
        "exit_success",
        "exit_unknown",
        "exit_proven_infeasible",
    )
    for index, column in enumerate(expected_columns):
        row = observation.action_features[index]
        assert row[FEATURE[column]] == 1.0
        assert sum(
            row[FEATURE[name]]
            for name in (
                "exit_not_applicable",
                "exit_success",
                "exit_unknown",
                "exit_proven_infeasible",
            )
        ) == 1.0
        assert row[FEATURE["source_p2_free"]] == 1.0
        assert observation.action_links[index].target_site_index >= 0


def test_task_action_links_concrete_resource_instance() -> None:
    scenario = p1_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    service = _advance_until(env, lambda item: item.task_id == "A1:service")
    frame = env.frame()
    observation = build_four_stage_observation(scenario, frame)
    index = frame.candidate_actions.index(service)
    links = observation.action_links[index]

    assert _in_slice(links.aircraft_index, observation, "aircraft")
    assert _in_slice(links.task_index, observation, "task")
    assert _in_slice(links.target_site_index, observation, "site")
    assert len(links.resource_indices) == 1
    assert _in_slice(links.resource_indices[0], observation, "resource")
    assert observation.action_features[index, FEATURE["resource_count_norm"]] > 0.0
    assert observation.action_features[index, FEATURE["resource_load_fraction"]] > 0.0


def test_tow_action_links_vehicle_candidate_reservation_and_conflict_zone() -> None:
    base = p1_lifecycle_scenario()
    scenario = replace(
        base,
        routes=tuple(
            replace(item, conflict_zone_ids=("TOW_ZONE",))
            if item.motion_mode in {MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2}
            else item
            for item in base.routes
        ),
    )
    env = FourStageEventEnv(scenario)
    tow = _advance_until(
        env,
        lambda item: item.action_type is ActionType.MOVE
        and item.movement_mode in {MotionMode.TOW_TYPE_1, MotionMode.TOW_TYPE_2},
    )
    frame = env.frame()
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    observation = build_four_stage_observation(scenario, frame, normalization)
    index = frame.candidate_actions.index(tow)
    links = observation.action_links[index]
    row = observation.action_features[index]

    assert _in_slice(links.aircraft_index, observation, "aircraft")
    assert _in_slice(links.target_site_index, observation, "site")
    assert _in_slice(links.vehicle_index, observation, "vehicle")
    assert len(links.reservation_indices) == 1
    assert _in_slice(links.reservation_indices[0], observation, "reservation")
    assert len(links.conflict_zone_indices) == 1
    assert _in_slice(links.conflict_zone_indices[0], observation, "conflict_zone")
    assert row[FEATURE["mode_tow_type_1"]] == 1.0
    assert row[FEATURE["evidence_p1_prevalidated"]] == 1.0
    assert row[FEATURE["source_p1_route"]] == 1.0
    assert row[FEATURE["kinematic_profile_known"]] == 1.0
    assert row[FEATURE["maximum_speed_norm"]] == pytest.approx(
        scenario.vehicles[0].kinematics.maximum_speed_mps
        / normalization.speed_scale_mps
    )
    assert row[FEATURE["maximum_acceleration_norm"]] == pytest.approx(
        scenario.vehicles[0].kinematics.maximum_acceleration_mps2
        / normalization.acceleration_scale_mps2
    )
    assert row[FEATURE["minimum_turn_radius_norm"]] == pytest.approx(
        scenario.vehicles[0].kinematics.minimum_turn_radius_m
        / normalization.turn_radius_scale_m
    )
    assert row[FEATURE["conflict_zone_count_norm"]] > 0.0


def test_p1_taxi_action_encodes_declared_kinematic_envelope() -> None:
    scenario = p1_lifecycle_scenario()
    env = FourStageEventEnv(scenario)
    frame = env.reset()
    recover = next(
        item
        for item in frame.candidate_actions
        if item.action_type is ActionType.RECOVER
        and item.movement_mode is MotionMode.TAXI_FORWARD
    )
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    observation = build_four_stage_observation(scenario, frame, normalization)
    row = observation.action_features[frame.candidate_actions.index(recover)]

    assert row[FEATURE["kinematic_profile_known"]] == 1.0
    assert row[FEATURE["maximum_speed_norm"]] == pytest.approx(
        scenario.taxi_kinematics.maximum_speed_mps / normalization.speed_scale_mps
    )
    assert row[FEATURE["maximum_acceleration_norm"]] == pytest.approx(
        scenario.taxi_kinematics.maximum_acceleration_mps2
        / normalization.acceleration_scale_mps2
    )
    assert row[FEATURE["minimum_turn_radius_norm"]] == pytest.approx(
        scenario.taxi_kinematics.minimum_turn_radius_m
        / normalization.turn_radius_scale_m
    )
