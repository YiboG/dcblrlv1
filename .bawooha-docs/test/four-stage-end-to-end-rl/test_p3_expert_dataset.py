from __future__ import annotations

from dataclasses import replace
from copy import deepcopy

import pytest

from deck_rl_v2.rl.four_stage_contracts import (
    ArrivalConfig,
    ArrivalMode,
    StageRelationMode,
)
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import FourStageNormalizationSpec
from deck_rl_v2.rl.train_four_stage_bc import (
    DatasetSplit,
    FourStageDatasetManifest,
    FourStageDatasetScenario,
    FourStageExpertDataset,
    FourStageExpertSample,
    collect_expert_episode,
    samples_from_saved_plan,
)

from p3_learning_fixtures import SemanticRuleExpert, physical_learning_scenario
from test_p2_environment_integration import physical_threshold_scenario


def _collect(*, max_decisions: int = 10_000):
    scenario = physical_learning_scenario(layout="horizontal")
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    result = collect_expert_episode(
        FourStageEventEnv(scenario),
        SemanticRuleExpert(),
        layout_family="p3-horizontal-layout",
        scenario_seed=101,
        normalization=normalization,
        max_decisions=max_decisions,
    )
    return scenario, result


def test_successful_expert_requires_both_independent_audits_and_exact_candidates():
    _scenario, result = _collect()

    assert result.diagnostic.accepted
    assert result.diagnostic.business_audit_status == "PASS"
    assert result.diagnostic.physical_audit_status == "PASS"
    assert result.samples
    assert all(item.episode_success for item in result.samples)
    assert all(
        item.candidate_actions[item.expert_action_index]["action_id"]
        == item.expert_action_id
        and item.candidate_actions[item.expert_action_index][
            "action_fingerprint"
        ]
        == item.expert_action_fingerprint
        for item in result.samples
    )


@pytest.mark.parametrize("audit_name", ["audit_business", "audit_physics"])
def test_audit_failure_rejects_the_whole_expert_episode(monkeypatch, audit_name):
    scenario = physical_learning_scenario(layout="horizontal")
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    env = FourStageEventEnv(scenario)
    monkeypatch.setattr(
        env,
        audit_name,
        lambda: {"status": "FAIL", "checks": {}, "issues": [{"forced": True}]},
    )

    result = collect_expert_episode(
        env,
        SemanticRuleExpert(),
        layout_family="p3-horizontal-layout",
        scenario_seed=102,
        normalization=normalization,
    )

    assert not result.diagnostic.accepted
    assert result.samples == ()


def test_truncated_episode_and_coverage_failure_are_diagnostics_only():
    _scenario, truncated = _collect(max_decisions=1)
    assert not truncated.diagnostic.accepted
    assert not truncated.diagnostic.success
    assert truncated.samples == ()

    scenario = physical_learning_scenario(layout="horizontal")
    normalization = FourStageNormalizationSpec.from_scenarios((scenario,))
    missing = collect_expert_episode(
        FourStageEventEnv(scenario),
        lambda _frame: {
            "action_id": "missing-action",
            "action_fingerprint": "missing-fingerprint",
        },
        layout_family="p3-horizontal-layout",
        scenario_seed=103,
        normalization=normalization,
    )
    assert missing.samples == ()
    assert not missing.diagnostic.accepted
    assert missing.diagnostic.coverage_failure_count == 1
    assert len(missing.coverage_failures) == 1


def test_legacy_plan_without_per_state_catalogue_is_not_relabelled():
    with pytest.raises(ValueError, match="lacks policy_decisions"):
        samples_from_saved_plan(
            {
                "decisions": [{"action_id": "recover:A1"}],
                "business_audit_results": {"status": "PASS"},
                "physical_audit_results": {"status": "PASS"},
            }
        )


def test_dataset_json_round_trip_binds_manifest_and_exact_samples(tmp_path):
    scenario, result = _collect()
    manifest = FourStageDatasetManifest(
        training_seed=7,
        scenarios=(
            FourStageDatasetScenario.from_scenario(
                scenario,
                layout_family="p3-horizontal-layout",
                split=DatasetSplit.TRAIN,
                scenario_seed=101,
                expert_source="deterministic_rule",
            ),
        ),
    )
    dataset = FourStageExpertDataset(
        manifest,
        result.samples,
        (result.diagnostic,),
        result.coverage_failures,
    )
    target = dataset.write_json(tmp_path / "expert-dataset.json")
    restored = FourStageExpertDataset.read_json(target)

    assert restored.dataset_identity == dataset.dataset_identity
    assert restored.manifest.dataset_identity == manifest.dataset_identity
    assert len(restored.samples) == len(dataset.samples)
    assert restored.samples[0].observation.fingerprint() == (
        dataset.samples[0].observation.fingerprint()
    )


def test_expert_sample_rejects_tampered_state_candidate_and_graph_bindings():
    _scenario, result = _collect()
    original = result.samples[0].as_dict()

    tampered_state = deepcopy(original)
    tampered_state["state_payload"]["time_min"] = 999.0
    with pytest.raises(ValueError, match="state payload fingerprint"):
        FourStageExpertSample.from_dict(tampered_state)

    tampered_candidate = deepcopy(original)
    tampered_candidate["candidate_actions"][0]["action"][
        "estimated_duration_min"
    ] += 1.0
    with pytest.raises(ValueError, match="candidate action payload fingerprint"):
        FourStageExpertSample.from_dict(tampered_candidate)

    tampered_graph = deepcopy(original)
    tampered_graph["observation"]["action_fingerprints"][0] = "0" * 64
    with pytest.raises(ValueError, match="graph action fingerprints"):
        FourStageExpertSample.from_dict(tampered_graph)


def test_manifest_enforces_layout_and_fingerprint_isolation_and_p3_coverage():
    train = physical_learning_scenario(layout="horizontal")
    threshold12 = physical_threshold_scenario(12)
    threshold13_base = physical_threshold_scenario(13)
    threshold13 = replace(
        threshold13_base,
        config=replace(
            threshold13_base.config,
            scenario_identity="p3-threshold-13-min-barrier",
            arrival=ArrivalConfig(
                ArrivalMode.MIN_INTERVAL,
                minimum_intervals_min=(1.0,) * 12,
            ),
            prelaunch_launch_mode=StageRelationMode.BATCH_BARRIER,
        ),
    )
    manifest = FourStageDatasetManifest(
        training_seed=7,
        scenarios=(
            FourStageDatasetScenario.from_scenario(
                train,
                layout_family="p3-horizontal-layout",
                split=DatasetSplit.TRAIN,
                scenario_seed=101,
                expert_source="deterministic_rule",
            ),
            FourStageDatasetScenario.from_scenario(
                threshold12,
                layout_family="p3-threshold-12-layout",
                split=DatasetSplit.VALIDATION,
                scenario_seed=212,
                expert_source="deterministic_rule",
            ),
            FourStageDatasetScenario.from_scenario(
                threshold13,
                layout_family="p3-threshold-13-layout",
                split=DatasetSplit.TEST,
                scenario_seed=313,
                expert_source="deterministic_rule",
            ),
        ),
    )
    manifest.validate(require_p3_coverage=True)

    leaked = replace(
        manifest.scenarios[1],
        layout_family=manifest.scenarios[0].layout_family,
    )
    with pytest.raises(ValueError, match="leaks across splits"):
        FourStageDatasetManifest(
            training_seed=7,
            scenarios=(manifest.scenarios[0], leaked),
        )

    fingerprint_leak = replace(
        manifest.scenarios[1],
        scenario_fingerprint=manifest.scenarios[0].scenario_fingerprint,
    )
    with pytest.raises(ValueError, match="fingerprint leaks"):
        FourStageDatasetManifest(
            training_seed=7,
            scenarios=(manifest.scenarios[0], fingerprint_leak),
        )

    identity_leak = replace(
        manifest.scenarios[1],
        scenario_identity=manifest.scenarios[0].scenario_identity,
    )
    with pytest.raises(ValueError, match="scenario identity.*leaks across splits"):
        FourStageDatasetManifest(
            training_seed=7,
            scenarios=(manifest.scenarios[0], identity_leak),
        )
