"""Reproduce the bounded P3 behavior-cloning acceptance run.

This script deliberately stops at behavior cloning.  It trains on one audited
two-candidate layout, evaluates classification on a different layout family,
then loads the saved checkpoint and drives that validation scenario through
the complete P0--P2 environment and both independent audits.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[3]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
VENV_SITE_PACKAGES = REPOSITORY_ROOT / ".venv" / "Lib" / "site-packages"
for entry in (str(VENV_SITE_PACKAGES), str(SOURCE_ROOT), str(SCRIPT_DIR)):
    if entry == str(VENV_SITE_PACKAGES) and not VENV_SITE_PACKAGES.is_dir():
        continue
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch

from deck_rl_v2.rl.four_stage_contracts import ArrivalConfig, ArrivalMode, StageRelationMode
from deck_rl_v2.rl.four_stage_env import FourStageEventEnv
from deck_rl_v2.rl.four_stage_observation import FourStageNormalizationSpec
from deck_rl_v2.rl.four_stage_policy import (
    FourStageGraphActorCritic,
    FourStageNetworkConfig,
    load_four_stage_policy,
    save_four_stage_policy,
)
from deck_rl_v2.rl.train_four_stage_bc import (
    BCTrainingConfig,
    DatasetSplit,
    FourStageDatasetManifest,
    FourStageDatasetScenario,
    FourStageExpertDataset,
    collect_expert_episode,
    evaluate_learned_rollouts,
    train_behavior_clone,
)

from p3_learning_fixtures import (
    SemanticRuleExpert,
    physical_learning_scenario,
    turning_learning_scenario,
)
from test_p2_environment_integration import physical_threshold_scenario


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _coverage_scenarios():
    """Return manifest-only threshold cases; they never enter BC selection."""

    threshold_12_base = physical_threshold_scenario(12)
    threshold_12 = replace(
        threshold_12_base,
        config=replace(
            threshold_12_base.config,
            scenario_identity="p3-manifest-threshold-12-fixed-overlap",
        ),
    )
    threshold_13_base = physical_threshold_scenario(13)
    threshold_13 = replace(
        threshold_13_base,
        config=replace(
            threshold_13_base.config,
            scenario_identity="p3-manifest-threshold-13-min-barrier",
            arrival=ArrivalConfig(
                ArrivalMode.MIN_INTERVAL,
                minimum_intervals_min=(1.0,) * 12,
            ),
            prelaunch_launch_mode=StageRelationMode.BATCH_BARRIER,
        ),
    )
    return threshold_12, threshold_13


def run(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    training_seed = 5
    train_scenario_seed = 1_025
    validation_scenario_seed = 2_025
    train_scenario = turning_learning_scenario()
    validation_scenario = physical_learning_scenario(
        layout="vertical",
        arrival_mode=ArrivalMode.MIN_INTERVAL,
        relation_mode=StageRelationMode.PER_AIRCRAFT_OVERLAP,
    )
    threshold_12, threshold_13 = _coverage_scenarios()

    normalization = FourStageNormalizationSpec.from_scenarios(
        (train_scenario, validation_scenario)
    )
    expert = SemanticRuleExpert()
    train_collection = collect_expert_episode(
        FourStageEventEnv(train_scenario),
        expert,
        split=DatasetSplit.TRAIN,
        layout_family="p3-turning-horizontal-layout",
        scenario_seed=train_scenario_seed,
        expert_source="semantic_deterministic_rule",
        normalization=normalization,
    )
    validation_collection = collect_expert_episode(
        FourStageEventEnv(validation_scenario),
        expert,
        split=DatasetSplit.VALIDATION,
        layout_family="p3-vertical-heldout-layout",
        scenario_seed=validation_scenario_seed,
        expert_source="semantic_deterministic_rule",
        normalization=normalization,
    )
    if not train_collection.diagnostic.accepted:
        raise RuntimeError(f"training expert rejected: {train_collection.diagnostic.detail}")
    if not validation_collection.diagnostic.accepted:
        raise RuntimeError(
            f"validation expert rejected: {validation_collection.diagnostic.detail}"
        )
    max_candidates = max(
        len(sample.candidate_actions) for sample in train_collection.samples
    )
    if max_candidates < 2:
        raise RuntimeError("minimal training evidence requires a multi-candidate state")

    manifest = FourStageDatasetManifest(
        training_seed=training_seed,
        scenarios=(
            FourStageDatasetScenario.from_scenario(
                train_scenario,
                layout_family="p3-turning-horizontal-layout",
                split=DatasetSplit.TRAIN,
                scenario_seed=train_scenario_seed,
                expert_source="semantic_deterministic_rule",
            ),
            FourStageDatasetScenario.from_scenario(
                validation_scenario,
                layout_family="p3-vertical-heldout-layout",
                split=DatasetSplit.VALIDATION,
                scenario_seed=validation_scenario_seed,
                expert_source="semantic_deterministic_rule",
            ),
            FourStageDatasetScenario.from_scenario(
                threshold_12,
                layout_family="p3-threshold-12-layout",
                split=DatasetSplit.VALIDATION,
                scenario_seed=12_012,
                expert_source="manifest_coverage_only",
            ),
            FourStageDatasetScenario.from_scenario(
                threshold_13,
                layout_family="p3-threshold-13-layout",
                split=DatasetSplit.TEST,
                scenario_seed=13_013,
                expert_source="manifest_coverage_only",
            ),
        ),
    )
    manifest.validate(require_p3_coverage=True)
    coverage_failures = (
        train_collection.coverage_failures
        + validation_collection.coverage_failures
    )
    dataset = FourStageExpertDataset(
        manifest=manifest,
        samples=train_collection.samples + validation_collection.samples,
        diagnostics=(
            train_collection.diagnostic,
            validation_collection.diagnostic,
        ),
        coverage_failures=coverage_failures,
    )
    dataset_path = dataset.write_json(output_dir / "expert_dataset.json")

    network_config = FourStageNetworkConfig(
        hidden_dim=16,
        num_layers=1,
        heads=2,
        dropout=0.0,
    )
    training_config = BCTrainingConfig(
        epochs=20,
        batch_size=4,
        learning_rate=0.003,
        training_seed=training_seed,
        device="cpu",
    )
    policy = FourStageGraphActorCritic(network_config)
    attempted_decisions = sum(
        item.attempted_state_count for item in dataset.diagnostics
    )
    training = train_behavior_clone(
        policy,
        dataset.samples_for(DatasetSplit.TRAIN),
        dataset.samples_for(DatasetSplit.VALIDATION),
        config=training_config,
        coverage_failure_count=len(dataset.coverage_failures),
        attempted_decision_count=attempted_decisions,
    )
    initial_loss = float(training.initial_train_metrics["loss"])
    final_loss = float(training.final_train_metrics["loss"])
    if initial_loss <= 0.05 or final_loss >= initial_loss * 0.1:
        raise RuntimeError(
            f"BC loss did not materially fall: {initial_loss} -> {final_loss}"
        )
    if float(training.final_train_metrics["top1_accuracy"]) != 1.0:
        raise RuntimeError("minimal training set was not overfit")

    checkpoint_path = save_four_stage_policy(
        policy,
        output_dir / "four_stage_bc.pt",
        normalization=normalization,
        training_config=training_config.as_dict(),
        dataset_identity=dataset.dataset_identity,
        scenario_identities=tuple(
            item.scenario_identity for item in manifest.scenarios
        ),
        training_metrics=training.as_dict(),
    )
    restored = load_four_stage_policy(
        checkpoint_path,
        normalization=normalization,
        device="cpu",
    )
    policy.eval()
    restored.eval()
    with torch.no_grad():
        expected_logits, expected_value = policy(train_collection.samples[0].observation)
        actual_logits, actual_value = restored(train_collection.samples[0].observation)
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_value, expected_value, rtol=0.0, atol=0.0)
    if int(torch.argmax(actual_logits).item()) != int(torch.argmax(expected_logits).item()):
        raise RuntimeError("checkpoint round-trip changed deterministic action selection")

    rollout = evaluate_learned_rollouts(
        restored,
        normalization,
        (
            (
                "p3-vertical-heldout-layout",
                FourStageEventEnv(validation_scenario),
            ),
        ),
    )
    if (
        rollout["success_rate"] != 1.0
        or rollout["business_audit_pass_rate"] != 1.0
        or rollout["physical_audit_pass_rate"] != 1.0
    ):
        raise RuntimeError(f"held-out complete rollout failed: {rollout}")

    training_report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "P3 behavior cloning only",
        "dataset_identity": dataset.dataset_identity,
        "dataset_sha256": _sha256(dataset_path),
        "network_config": network_config.as_dict(),
        "training_config": training_config.as_dict(),
        "training_result": training.as_dict(),
        "expert_data": {
            "source": "semantic_deterministic_rule",
            "successful_expert_episodes": 2,
            "train_samples": len(train_collection.samples),
            "validation_samples": len(validation_collection.samples),
            "candidate_coverage_failure_count": len(dataset.coverage_failures),
            "candidate_coverage_failure_ratio": training.coverage_failure_ratio,
            "maximum_training_candidate_count": max_candidates,
            "business_audit_statuses": [
                item.business_audit_status for item in dataset.diagnostics
            ],
            "physical_audit_statuses": [
                item.physical_audit_status for item in dataset.diagnostics
            ],
        },
        "split_contract": {
            "train_layout_families": ["p3-turning-horizontal-layout"],
            "validation_layout_families": [
                "p3-vertical-heldout-layout",
                "p3-threshold-12-layout",
            ],
            "test_layout_families": ["p3-threshold-13-layout"],
            "test_samples_used_for_selection": 0,
            "validation_used_for_checkpoint_selection": False,
        },
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_round_trip": {
            "logits_bitwise_equal": True,
            "value_bitwise_equal": True,
            "argmax_equal": True,
        },
        "ppo_updates": 0,
        "beam_evaluations": 0,
        "best_of_n_evaluations": 0,
        "optimization_claim": (
            "Classification accuracy is reported separately and is not a "
            "makespan-optimality claim."
        ),
    }
    training_report_path = _write_json(
        output_dir / "training_report.json", training_report
    )
    rollout_report_path = _write_json(
        output_dir / "heldout_rollout_report.json",
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "classification_metrics": {
                "validation_loss": training.final_validation_metrics["loss"],
                "validation_top1_accuracy": training.final_validation_metrics[
                    "top1_accuracy"
                ],
            },
            "complete_rollout": rollout,
            "physical_certification_boundary": (
                "P2 SAMPLED_ONLY coupled towing remains sampled-only; this "
                "single-aircraft taxi rollout does not expand that boundary."
            ),
        },
    )

    summary = {
        "output_dir": str(output_dir.resolve()),
        "dataset": str(dataset_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "training_report": str(training_report_path.resolve()),
        "heldout_rollout_report": str(rollout_report_path.resolve()),
        "dataset_identity": dataset.dataset_identity,
        "train_samples": len(train_collection.samples),
        "validation_samples": len(validation_collection.samples),
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "train_top1_accuracy": training.final_train_metrics["top1_accuracy"],
        "validation_top1_accuracy": training.final_validation_metrics[
            "top1_accuracy"
        ],
        "candidate_coverage_failures": len(dataset.coverage_failures),
        "heldout_success_rate": rollout["success_rate"],
        "heldout_makespans_min": rollout["successful_makespans_min"],
        "business_audit_pass_rate": rollout["business_audit_pass_rate"],
        "physical_audit_pass_rate": rollout["physical_audit_pass_rate"],
        "ppo_updates": 0,
    }
    _write_json(output_dir / "run_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the bounded P3 BC acceptance training and audited rollout"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "runs" / "p3-minimal",
    )
    args = parser.parse_args(argv)
    summary = run(args.output_dir.resolve())
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
