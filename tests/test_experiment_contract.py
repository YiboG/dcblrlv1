from __future__ import annotations

import pytest

from deck_rl.ppo import EvaluationCase, balanced_evaluation_cases


def _case(seed: int, split: str, *, replicate_index: int = 0) -> EvaluationCase:
    return EvaluationCase(
        seed=seed,
        recovery_count=3,
        split=split,
        scenario_family="deck",
        replicate_index=replicate_index,
    )


def _row(case: EvaluationCase, seed, fingerprint):
    return {
        "case_uid": case.case_uid,
        "split": case.split,
        "scenario_family": case.scenario_family,
        "replicate_index": case.replicate_index,
        "requested_seed": case.seed,
        "seed": seed,
        "requested_recovery_count": case.recovery_count,
        "recovery_count": case.recovery_count,
        "requested_initial_count": case.initial_count,
        "requested_launch_count": case.launch_count,
        "scenario_fingerprint": fingerprint,
    }


def test_valid_split_collections_pass() -> None:
    from deck_rl.experiment import validate_case_collections

    validate_case_collections({
        "train": [_case(100, "train")],
        "test": [_case(200, "test")],
    })


def test_requested_scenario_collision_across_splits_is_rejected() -> None:
    from deck_rl.experiment import validate_case_collections

    with pytest.raises(ValueError, match="requested scenario collision"):
        validate_case_collections({
            "train": [_case(100, "train", replicate_index=0)],
            "test": [_case(100, "test", replicate_index=1)],
        })


def test_duplicate_case_uid_is_rejected_before_evaluation() -> None:
    from deck_rl.experiment import validate_case_collections

    case = _case(100, "train")
    with pytest.raises(ValueError, match="case_uid collision"):
        validate_case_collections({"train": [case, case]})


def test_case_split_must_match_collection_and_supported_values() -> None:
    from deck_rl.experiment import validate_case_collections

    with pytest.raises(ValueError, match="does not match collection split"):
        validate_case_collections({"train": [_case(100, "test")]})
    with pytest.raises(ValueError, match="unsupported split"):
        validate_case_collections({"other": [_case(100, "other")]})


def test_fixed_scenario_cannot_supply_independent_formal_cases() -> None:
    from deck_rl.experiment import validate_case_collections

    cases = balanced_evaluation_cases(100, 2, (3,), split="test")
    with pytest.raises(ValueError, match="fixed scenario cannot provide independent"):
        validate_case_collections({"test": cases}, fixed_scenario=True)

    legacy = balanced_evaluation_cases(100, 2, (3,))
    validate_case_collections({"unspecified": legacy}, fixed_scenario=True)


def test_materialized_seed_collision_across_splits_is_rejected() -> None:
    from deck_rl.experiment import validate_materialized_manifests

    train = _case(100, "train", replicate_index=0)
    test = _case(200, "test", replicate_index=1)
    with pytest.raises(ValueError, match="materialized seed collision"):
        validate_materialized_manifests({
            "train": [_row(train, 999, "fingerprint-a")],
            "test": [_row(test, 999, "fingerprint-b")],
        })


def test_materialized_fingerprint_collision_across_splits_is_rejected() -> None:
    from deck_rl.experiment import validate_materialized_manifests

    train = _case(100, "train", replicate_index=0)
    test = _case(200, "test", replicate_index=1)
    with pytest.raises(ValueError, match="scenario fingerprint collision"):
        validate_materialized_manifests({
            "train": [_row(train, 101, "same-fingerprint")],
            "test": [_row(test, 202, "same-fingerprint")],
        })


def test_materialized_manifest_validation_accepts_distinct_and_failed_cases() -> None:
    from deck_rl.experiment import validate_materialized_manifests

    train = _case(100, "train", replicate_index=0)
    test = _case(200, "test", replicate_index=1)
    validate_materialized_manifests({
        "train": [_row(train, 101, "fingerprint-a")],
        "test": [_row(test, None, None)],
    })


def test_fingerprint_collision_is_global_across_family_labels() -> None:
    from deck_rl.experiment import validate_materialized_manifests

    train = _case(100, "train", replicate_index=0)
    test = _case(200, "test", replicate_index=1)
    first = _row(train, 101, "same-fingerprint")
    second = _row(test, 202, "same-fingerprint")
    second["scenario_family"] = "different-user-label"

    with pytest.raises(ValueError, match="scenario fingerprint collision"):
        validate_materialized_manifests({"train": [first], "test": [second]})


def test_legacy_fixed_scenario_may_repeat_fingerprint_only_when_explicitly_allowed() -> None:
    from deck_rl.experiment import validate_materialized_manifests

    first = _case(100, "unspecified", replicate_index=0)
    second = _case(200, "unspecified", replicate_index=1)
    manifests = {
        "unspecified": [
            _row(first, 100, "same-fingerprint"),
            _row(second, 200, "same-fingerprint"),
        ]
    }

    validate_materialized_manifests(
        manifests,
        allow_duplicate_fingerprints=True,
    )
    with pytest.raises(ValueError, match="scenario fingerprint collision"):
        validate_materialized_manifests(manifests)


def test_registry_detects_cross_run_requested_collision(tmp_path) -> None:
    from deck_rl.experiment import (
        register_materialized_manifests,
        validate_registry_case_requests,
    )

    registry = tmp_path / "registry.json"
    train = _case(100, "train", replicate_index=0)
    validate_registry_case_requests(registry, [train], "train")
    register_materialized_manifests(
        registry,
        {"train": [_row(train, 101, "fingerprint-a")]},
    )

    test = _case(100, "test", replicate_index=1)
    with pytest.raises(ValueError, match="requested scenario collision"):
        validate_registry_case_requests(registry, [test], "test")


def test_register_multi_split_batch_checks_requested_keys_together(tmp_path) -> None:
    from deck_rl.experiment import register_materialized_manifests

    train = _case(100, "train", replicate_index=0)
    test = _case(100, "test", replicate_index=1)
    with pytest.raises(ValueError, match="requested scenario collision"):
        register_materialized_manifests(
            tmp_path / "registry.json",
            {
                "train": [_row(train, 101, "fingerprint-a")],
                "test": [_row(test, 202, "fingerprint-b")],
            },
        )
