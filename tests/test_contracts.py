from __future__ import annotations

import json
from pathlib import Path

from deck_rl import (
    CONFIG_SCHEMA_VERSION,
    ENVIRONMENT_SCHEMA_VERSION,
    SCENARIO_MANIFEST_SCHEMA_VERSION,
    SCHEDULE_SCHEMA_VERSION,
    VISUALIZATION_SCHEMA_VERSION,
    DeckOperationEnv,
    generate_scenario,
    load_scenario,
    payload_fingerprint,
    scenario_fingerprint,
    serialize_action,
    serialize_environment_frame,
    serialize_env_state,
    serialize_step_result,
)
from deck_rl.contracts import (
    ACTION_CONTRACT,
    ENVIRONMENT_FRAME_CONTRACT,
    ENVIRONMENT_STATE_CONTRACT,
    SCENARIO_MANIFEST_CONTRACT,
    SCHEDULE_CONTRACT,
    STEP_RESULT_CONTRACT,
    VISUALIZATION_CONTRACT,
)
from deck_rl.scenario_generator import scenario_manifest
from deck_rl.visualization import build_visualization_payload


CONFIG = "configs/ford_one_stop.yaml"
GOLDEN = Path(__file__).parent / "fixtures" / "contracts" / "ford_one_stop_v1.json"


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_config_and_generated_scenario_fingerprints_match_v1_golden() -> None:
    expected = _golden()
    config = load_scenario(CONFIG)

    assert config.schema_version == CONFIG_SCHEMA_VERSION == 1
    assert scenario_fingerprint(config) == expected["config_fingerprint"]
    assert scenario_fingerprint(load_scenario(CONFIG)) == expected["config_fingerprint"]
    assert (
        scenario_fingerprint(generate_scenario(config, 11))
        == expected["generated_seed_11_fingerprint"]
    )


def test_public_environment_contract_matches_v1_golden() -> None:
    expected = _golden()
    config = load_scenario(CONFIG)
    environment = DeckOperationEnv(config, seed=0)
    frame = environment.reset(seed=0)
    serialized_frame = serialize_environment_frame(frame)

    assert serialized_frame["contract"] == ENVIRONMENT_FRAME_CONTRACT
    assert serialized_frame["schema_version"] == ENVIRONMENT_SCHEMA_VERSION == 1
    assert serialized_frame["payload_sha256"] == expected["initial_frame"]["payload_sha256"]
    assert [action.label for action in frame.candidate_actions] == expected["initial_frame"][
        "candidate_action_labels"
    ]
    assert len(frame.state.aircraft) == expected["initial_frame"]["aircraft_count"]
    assert len(frame.state.tasks) == expected["initial_frame"]["task_count"]
    assert len(frame.state.resources) == expected["initial_frame"]["resource_count"]
    assert len(frame.state.sites) == expected["initial_frame"]["site_count"]
    assert len(frame.state.runways) == expected["initial_frame"]["runway_count"]

    serialized_state = serialize_env_state(frame.state)
    assert serialized_state["contract"] == ENVIRONMENT_STATE_CONTRACT
    assert serialized_state["payload_sha256"] == expected["initial_state_payload_sha256"]

    action = frame.candidate_actions[0]
    serialized_action = serialize_action(action)
    assert serialized_action["contract"] == ACTION_CONTRACT
    assert serialized_action["payload_sha256"] == expected["first_action_payload_sha256"]

    result = environment.step(action)
    serialized_result = serialize_step_result(result)
    assert serialized_result["contract"] == STEP_RESULT_CONTRACT
    assert serialized_result["payload_sha256"] == expected["first_step_payload_sha256"]
    json.dumps(serialized_frame, ensure_ascii=False)
    json.dumps(serialized_result, ensure_ascii=False)


def test_artifact_contracts_match_v1_golden_and_share_scenario_identity() -> None:
    expected = _golden()
    config = load_scenario(CONFIG)
    environment = DeckOperationEnv(config, seed=0)
    frame = environment.reset(seed=0)
    environment.step(frame.candidate_actions[0])

    manifest = scenario_manifest(config)
    schedule = environment.summary()
    visualization = build_visualization_payload(config, schedule)

    assert manifest["contract"] == SCENARIO_MANIFEST_CONTRACT
    assert manifest["schema_version"] == SCENARIO_MANIFEST_SCHEMA_VERSION == 1
    assert schedule["contract"] == SCHEDULE_CONTRACT
    assert schedule["schema_version"] == SCHEDULE_SCHEMA_VERSION == 1
    assert visualization["contract"] == VISUALIZATION_CONTRACT
    assert visualization["schemaVersion"] == VISUALIZATION_SCHEMA_VERSION == 1
    assert manifest["scenario_fingerprint"] == schedule["scenario_fingerprint"]
    assert schedule["scenario_fingerprint"] == visualization["scenarioFingerprint"]

    assert payload_fingerprint(manifest) == expected["fixed_manifest_sha256"]
    assert payload_fingerprint(schedule) == expected["running_schedule_sha256"]
    assert payload_fingerprint(visualization) == expected["running_visualization_sha256"]
