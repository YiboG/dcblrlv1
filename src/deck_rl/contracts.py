"""Versioned, deterministic serialization contracts for deck-operation artifacts.

Phase one of the environment refactor freezes the current V1 boundary without
changing simulator behaviour.  Later refactors may reorganize implementation
modules, but changing one of these payloads requires either backwards-compatible
fields or an explicit schema-version increment.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Mapping


CONFIG_CONTRACT = "deck-ops/config"
SCENARIO_MANIFEST_CONTRACT = "deck-ops/scenario-manifest"
ENVIRONMENT_STATE_CONTRACT = "deck-ops/environment-state"
ENVIRONMENT_FRAME_CONTRACT = "deck-ops/environment-frame"
ACTION_CONTRACT = "deck-ops/action"
STEP_RESULT_CONTRACT = "deck-ops/step-result"
SCHEDULE_CONTRACT = "deck-ops/schedule"
VISUALIZATION_CONTRACT = "deck-ops/visualization"

CONFIG_SCHEMA_VERSION = 1
SCENARIO_MANIFEST_SCHEMA_VERSION = 1
ENVIRONMENT_SCHEMA_VERSION = 1
SCHEDULE_SCHEMA_VERSION = 1
VISUALIZATION_SCHEMA_VERSION = 1


def canonical_data(value: Any) -> Any:
    """Convert supported model values into deterministic JSON-compatible data."""

    if isinstance(value, Enum):
        return canonical_data(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: canonical_data(getattr(value, field.name))
            for field in fields(value)
            if not (
                field.metadata.get("contract_omit_if_empty")
                and not getattr(value, field.name)
            )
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
    if hasattr(value, "item") and callable(value.item):
        # NumPy scalars can occur in diagnostic ``info`` dictionaries.
        return canonical_data(value.item())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported contract value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return the canonical UTF-8 JSON representation used for fingerprints."""

    return json.dumps(
        canonical_data(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def payload_fingerprint(value: Any) -> str:
    """Return a stable SHA-256 digest for any supported contract payload."""

    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def scenario_fingerprint(config: Any) -> str:
    """Fingerprint the fully resolved scenario, including generated positions."""

    return payload_fingerprint(
        {
            "contract": CONFIG_CONTRACT,
            "schema_version": CONFIG_SCHEMA_VERSION,
            "config": config,
        }
    )


def _action_body(action: Any) -> dict[str, Any]:
    body = canonical_data(action)
    if not isinstance(body, dict):
        raise TypeError("action contract requires a dataclass-like value")
    return {"label": action.label, **body}


def _envelope(contract: str, payload_name: str, payload: Any) -> dict[str, Any]:
    normalized = canonical_data(payload)
    return {
        "contract": contract,
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "payload_sha256": payload_fingerprint(normalized),
        payload_name: normalized,
    }


def serialize_action(action: Any) -> dict[str, Any]:
    """Serialize one legal/candidate action using the frozen V1 contract."""

    return _envelope(ACTION_CONTRACT, "action", _action_body(action))


def serialize_env_state(state: Any) -> dict[str, Any]:
    """Serialize the immutable public environment state."""

    return _envelope(ENVIRONMENT_STATE_CONTRACT, "state", state)


def serialize_environment_frame(frame: Any) -> dict[str, Any]:
    """Serialize reset output: immutable state plus ordered candidate actions."""

    return _envelope(
        ENVIRONMENT_FRAME_CONTRACT,
        "frame",
        {
            "state": frame.state,
            "candidate_actions": [_action_body(action) for action in frame.candidate_actions],
        },
    )


def serialize_step_result(result: Any) -> dict[str, Any]:
    """Serialize a complete environment transition result."""

    return _envelope(
        STEP_RESULT_CONTRACT,
        "result",
        {
            "state": result.state,
            "candidate_actions": [_action_body(action) for action in result.candidate_actions],
            "reward": result.reward,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "done": result.done,
            "info": result.info,
        },
    )
