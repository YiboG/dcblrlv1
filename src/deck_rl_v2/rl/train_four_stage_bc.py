"""Audited expert data and behavior cloning for the four-stage policy.

P3 stops at behavior cloning: this module never performs PPO and never
fabricates labels for expert actions absent from the current candidate set.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .four_stage_contracts import (
    ActionCandidate,
    EnvironmentFrame,
    FourStageScenario,
    TruncationReason,
    canonical_data,
    contract_fingerprint,
)
from .four_stage_env import FourStageEventEnv
from .four_stage_observation import (
    FOUR_STAGE_ACTION_SCHEMA_VERSION,
    FOUR_STAGE_GRAPH_SCHEMA_VERSION,
    FourStageGraphObservation,
    FourStageNormalizationSpec,
    build_four_stage_observation,
)
from .four_stage_policy import (
    DeterministicFourStagePolicy,
    FourStageGraphActorCritic,
    FourStageNetworkConfig,
    run_learned_episode,
    save_four_stage_policy,
)


EXPERT_DATASET_SCHEMA_VERSION = 1
BC_TRAINING_SCHEMA_VERSION = 1


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def _identifier(name: str, value: str) -> None:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed identifier")


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _audit_summary(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": str(value.get("status", "MISSING")),
        "checks": canonical_data(value.get("checks", {})),
        "issue_count": len(value.get("issues", ())),
        "certification_boundary": canonical_data(
            value.get("certification_boundary")
        ),
    }


def _candidate_rows(actions: Sequence[ActionCandidate]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "index": index,
            "action_id": action.action_id,
            "action_fingerprint": action.fingerprint(),
            "action": action.as_dict(),
        }
        for index, action in enumerate(actions)
    )


@dataclass(frozen=True)
class CandidateCoverageFailure:
    scenario_identity: str
    physical_state_revision: int
    state_fingerprint: str
    candidate_action_ids: tuple[str, ...]
    candidate_action_fingerprints: tuple[str, ...]
    requested_action_id: str | None
    requested_action_fingerprint: str | None
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return canonical_data(asdict(self))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CandidateCoverageFailure":
        return cls(
            str(raw["scenario_identity"]),
            int(raw["physical_state_revision"]),
            str(raw["state_fingerprint"]),
            tuple(str(item) for item in raw["candidate_action_ids"]),
            tuple(str(item) for item in raw["candidate_action_fingerprints"]),
            None if raw.get("requested_action_id") is None else str(raw["requested_action_id"]),
            None if raw.get("requested_action_fingerprint") is None else str(raw["requested_action_fingerprint"]),
            str(raw["reason"]),
        )


@dataclass(frozen=True)
class FourStageExpertSample:
    scenario_identity: str
    scenario_fingerprint: str
    layout_family: str
    split: DatasetSplit
    scenario_seed: int
    expert_source: str
    physical_state_revision: int
    state_fingerprint: str
    frame_fingerprint: str
    state_payload: dict[str, Any]
    candidate_actions: tuple[dict[str, Any], ...]
    observation: FourStageGraphObservation
    expert_action_id: str
    expert_action_fingerprint: str
    expert_action_index: int
    action_type: str
    business_stage: str
    estimated_duration_min: float
    episode_success: bool
    episode_makespan_min: float
    business_audit_summary: dict[str, Any]
    physical_audit_summary: dict[str, Any]
    schema_version: int = EXPERT_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "scenario_identity", "scenario_fingerprint", "layout_family",
            "expert_source", "state_fingerprint", "frame_fingerprint",
            "expert_action_id", "expert_action_fingerprint", "action_type",
            "business_stage",
        ):
            _identifier(name, str(getattr(self, name)))
        if self.schema_version != EXPERT_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported expert-sample schema version")
        if self.physical_state_revision < 0:
            raise ValueError("physical_state_revision must be non-negative")
        if contract_fingerprint(self.state_payload) != self.state_fingerprint:
            raise ValueError("state payload fingerprint differs from the expert sample")
        if self.state_payload.get("scenario_identity") != self.scenario_identity:
            raise ValueError("state payload scenario identity differs from the expert sample")
        if int(self.state_payload.get("physical_state_revision", -1)) != (
            self.physical_state_revision
        ):
            raise ValueError("state payload revision differs from the expert sample")
        if not 0 <= self.expert_action_index < len(self.candidate_actions):
            raise ValueError("expert action index is outside the candidate catalogue")
        candidate_ids: list[str] = []
        candidate_fingerprints: list[str] = []
        for expected_index, row in enumerate(self.candidate_actions):
            if int(row.get("index", -1)) != expected_index:
                raise ValueError("candidate catalogue indices must be contiguous and ordered")
            action_payload = row.get("action")
            if not isinstance(action_payload, Mapping):
                raise ValueError("candidate row requires a complete action payload")
            action_id = str(row.get("action_id", ""))
            action_fingerprint = str(row.get("action_fingerprint", ""))
            if action_payload.get("action_id") != action_id:
                raise ValueError("candidate action identity differs from its payload")
            if contract_fingerprint(action_payload) != action_fingerprint:
                raise ValueError("candidate action payload fingerprint mismatch")
            candidate_ids.append(action_id)
            candidate_fingerprints.append(action_fingerprint)
        selected = self.candidate_actions[self.expert_action_index]
        if (
            selected.get("action_id") != self.expert_action_id
            or selected.get("action_fingerprint") != self.expert_action_fingerprint
        ):
            raise ValueError("expert action does not match its exact candidate row")
        selected_payload = selected["action"]
        if selected_payload.get("action_type") != self.action_type:
            raise ValueError("expert action type differs from its candidate payload")
        if not math.isclose(
            float(selected_payload.get("estimated_duration_min", math.nan)),
            float(self.estimated_duration_min),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("expert action duration differs from its candidate payload")
        if tuple(self.observation.action_ids) != tuple(candidate_ids):
            raise ValueError("graph action rows do not match candidate catalogue")
        if tuple(self.observation.action_fingerprints) != tuple(
            candidate_fingerprints
        ):
            raise ValueError("graph action fingerprints do not match candidate catalogue")
        if (
            self.observation.state_fingerprint != self.state_fingerprint
            or self.observation.physical_state_revision != self.physical_state_revision
        ):
            raise ValueError("graph state identity differs from the expert sample")
        if _finite("estimated duration", self.estimated_duration_min) < 0 or _finite(
            "episode makespan", self.episode_makespan_min
        ) < 0:
            raise ValueError("durations must be non-negative")
        if self.business_audit_summary.get("status") != "PASS":
            raise ValueError("expert sample requires a passing business audit")
        if self.physical_audit_summary.get("status") != "PASS":
            raise ValueError("expert sample requires a passing physical audit")
        if not self.episode_success:
            raise ValueError("ordinary expert samples require final episode success")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario_identity": self.scenario_identity,
            "scenario_fingerprint": self.scenario_fingerprint,
            "layout_family": self.layout_family,
            "split": self.split.value,
            "scenario_seed": self.scenario_seed,
            "expert_source": self.expert_source,
            "physical_state_revision": self.physical_state_revision,
            "state_fingerprint": self.state_fingerprint,
            "frame_fingerprint": self.frame_fingerprint,
            "state_payload": canonical_data(self.state_payload),
            "candidate_actions": canonical_data(self.candidate_actions),
            "observation": self.observation.as_dict(),
            "expert_action_id": self.expert_action_id,
            "expert_action_fingerprint": self.expert_action_fingerprint,
            "expert_action_index": self.expert_action_index,
            "action_type": self.action_type,
            "business_stage": self.business_stage,
            "estimated_duration_min": self.estimated_duration_min,
            "episode_success": self.episode_success,
            "episode_makespan_min": self.episode_makespan_min,
            "business_audit_summary": canonical_data(self.business_audit_summary),
            "physical_audit_summary": canonical_data(self.physical_audit_summary),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageExpertSample":
        return cls(
            scenario_identity=str(raw["scenario_identity"]),
            scenario_fingerprint=str(raw["scenario_fingerprint"]),
            layout_family=str(raw["layout_family"]),
            split=DatasetSplit(str(raw["split"])),
            scenario_seed=int(raw["scenario_seed"]),
            expert_source=str(raw["expert_source"]),
            physical_state_revision=int(raw["physical_state_revision"]),
            state_fingerprint=str(raw["state_fingerprint"]),
            frame_fingerprint=str(raw["frame_fingerprint"]),
            state_payload=dict(raw["state_payload"]),
            candidate_actions=tuple(dict(item) for item in raw["candidate_actions"]),
            observation=FourStageGraphObservation.from_dict(raw["observation"]),
            expert_action_id=str(raw["expert_action_id"]),
            expert_action_fingerprint=str(raw["expert_action_fingerprint"]),
            expert_action_index=int(raw["expert_action_index"]),
            action_type=str(raw["action_type"]),
            business_stage=str(raw["business_stage"]),
            estimated_duration_min=float(raw["estimated_duration_min"]),
            episode_success=bool(raw["episode_success"]),
            episode_makespan_min=float(raw["episode_makespan_min"]),
            business_audit_summary=dict(raw["business_audit_summary"]),
            physical_audit_summary=dict(raw["physical_audit_summary"]),
            schema_version=int(raw.get("schema_version", 0)),
        )


@dataclass(frozen=True)
class ExpertEpisodeDiagnostic:
    scenario_identity: str
    scenario_fingerprint: str
    layout_family: str
    split: DatasetSplit
    scenario_seed: int
    expert_source: str
    accepted: bool
    success: bool
    terminal_reason: str
    decision_count: int
    attempted_state_count: int
    makespan_min: float | None
    business_audit_status: str
    physical_audit_status: str
    coverage_failure_count: int
    detail: str

    def as_dict(self) -> dict[str, Any]:
        payload = canonical_data(asdict(self))
        payload["split"] = self.split.value
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExpertEpisodeDiagnostic":
        return cls(
            str(raw["scenario_identity"]), str(raw["scenario_fingerprint"]),
            str(raw["layout_family"]), DatasetSplit(str(raw["split"])),
            int(raw["scenario_seed"]), str(raw["expert_source"]),
            bool(raw["accepted"]), bool(raw["success"]),
            str(raw["terminal_reason"]), int(raw["decision_count"]),
            int(raw["attempted_state_count"]),
            None if raw.get("makespan_min") is None else float(raw["makespan_min"]),
            str(raw["business_audit_status"]), str(raw["physical_audit_status"]),
            int(raw["coverage_failure_count"]), str(raw["detail"]),
        )


@dataclass(frozen=True)
class ExpertCollectionResult:
    samples: tuple[FourStageExpertSample, ...]
    diagnostic: ExpertEpisodeDiagnostic
    coverage_failures: tuple[CandidateCoverageFailure, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples": [item.as_dict() for item in self.samples],
            "diagnostic": self.diagnostic.as_dict(),
            "coverage_failures": [item.as_dict() for item in self.coverage_failures],
        }


# Concise public alias used by dataset tooling and acceptance tests.
CollectionResult = ExpertCollectionResult


@dataclass(frozen=True)
class FourStageDatasetScenario:
    scenario_identity: str
    scenario_fingerprint: str
    layout_family: str
    split: DatasetSplit
    scenario_seed: int
    expert_source: str
    fleet_size: int
    arrival_mode: str
    stage_relation_mode: str

    def __post_init__(self) -> None:
        for name in (
            "scenario_identity", "scenario_fingerprint", "layout_family",
            "expert_source", "arrival_mode", "stage_relation_mode",
        ):
            _identifier(name, str(getattr(self, name)))
        if self.fleet_size < 1:
            raise ValueError("fleet_size must be positive")

    def as_dict(self) -> dict[str, Any]:
        payload = canonical_data(asdict(self))
        payload["split"] = self.split.value
        return payload

    @classmethod
    def from_scenario(
        cls, scenario: FourStageScenario, *, layout_family: str,
        split: DatasetSplit, scenario_seed: int, expert_source: str,
    ) -> "FourStageDatasetScenario":
        return cls(
            scenario.config.scenario_identity, scenario.fingerprint(), layout_family,
            split, scenario_seed, expert_source, len(scenario.aircraft),
            scenario.config.arrival.mode.value,
            scenario.config.stage_relation_mode.value,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageDatasetScenario":
        return cls(
            str(raw["scenario_identity"]), str(raw["scenario_fingerprint"]),
            str(raw["layout_family"]), DatasetSplit(str(raw["split"])),
            int(raw["scenario_seed"]), str(raw["expert_source"]),
            int(raw["fleet_size"]), str(raw["arrival_mode"]),
            str(raw["stage_relation_mode"]),
        )


@dataclass(frozen=True)
class FourStageDatasetManifest:
    training_seed: int
    scenarios: tuple[FourStageDatasetScenario, ...]
    graph_schema_version: int = FOUR_STAGE_GRAPH_SCHEMA_VERSION
    action_schema_version: int = FOUR_STAGE_ACTION_SCHEMA_VERSION
    schema_version: int = EXPERT_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXPERT_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported dataset manifest version")
        if self.graph_schema_version != FOUR_STAGE_GRAPH_SCHEMA_VERSION:
            raise ValueError("manifest graph schema does not match runtime")
        if self.action_schema_version != FOUR_STAGE_ACTION_SCHEMA_VERSION:
            raise ValueError("manifest action schema does not match runtime")
        if not self.scenarios:
            raise ValueError("dataset manifest requires scenarios")
        self.validate(require_p3_coverage=False)

    @property
    def dataset_identity(self) -> str:
        return contract_fingerprint({
            "schema_version": self.schema_version,
            "graph_schema_version": self.graph_schema_version,
            "action_schema_version": self.action_schema_version,
            "training_seed": self.training_seed,
            "scenarios": [item.as_dict() for item in self.scenarios],
        })

    def validate(self, *, require_p3_coverage: bool = True) -> None:
        by_identity: dict[str, DatasetSplit] = {}
        by_layout: dict[str, DatasetSplit] = {}
        by_fingerprint: dict[str, DatasetSplit] = {}
        identities: set[tuple[str, DatasetSplit]] = set()
        for item in self.scenarios:
            prior = by_identity.setdefault(item.scenario_identity, item.split)
            if prior is not item.split:
                raise ValueError(
                    f"scenario identity {item.scenario_identity!r} leaks across splits"
                )
            prior = by_layout.setdefault(item.layout_family, item.split)
            if prior is not item.split:
                raise ValueError(f"layout family {item.layout_family!r} leaks across splits")
            prior = by_fingerprint.setdefault(item.scenario_fingerprint, item.split)
            if prior is not item.split:
                raise ValueError("scenario fingerprint leaks across splits")
            key = (item.scenario_identity, item.split)
            if key in identities:
                raise ValueError("duplicate scenario identity inside one split")
            identities.add(key)
        if not require_p3_coverage:
            return
        held_out = [item for item in self.scenarios if item.split is not DatasetSplit.TRAIN]
        if not any(item.fleet_size == 12 for item in held_out):
            raise ValueError("validation/test manifest must include a 12-aircraft case")
        if not any(item.fleet_size == 13 for item in held_out):
            raise ValueError("validation/test manifest must include a 13-aircraft case")
        if not {"FIXED", "MIN_INTERVAL"} <= {item.arrival_mode for item in self.scenarios}:
            raise ValueError("manifest must cover both arrival modes")
        if not {"BATCH_BARRIER", "PER_AIRCRAFT_OVERLAP"} <= {
            item.stage_relation_mode for item in self.scenarios
        }:
            raise ValueError("manifest must cover both stage-relation modes")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_identity": self.dataset_identity,
            "graph_schema_version": self.graph_schema_version,
            "action_schema_version": self.action_schema_version,
            "training_seed": self.training_seed,
            "scenarios": [item.as_dict() for item in self.scenarios],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageDatasetManifest":
        result = cls(
            int(raw["training_seed"]),
            tuple(FourStageDatasetScenario.from_dict(item) for item in raw["scenarios"]),
            int(raw["graph_schema_version"]), int(raw["action_schema_version"]),
            int(raw["schema_version"]),
        )
        if raw.get("dataset_identity") not in {None, result.dataset_identity}:
            raise ValueError("dataset manifest identity does not match contents")
        return result


@dataclass(frozen=True)
class FourStageExpertDataset:
    manifest: FourStageDatasetManifest
    samples: tuple[FourStageExpertSample, ...]
    diagnostics: tuple[ExpertEpisodeDiagnostic, ...]
    coverage_failures: tuple[CandidateCoverageFailure, ...] = ()

    def __post_init__(self) -> None:
        scenarios = {(item.scenario_identity, item.split): item for item in self.manifest.scenarios}
        for sample in self.samples:
            scenario = scenarios.get((sample.scenario_identity, sample.split))
            if scenario is None:
                raise ValueError("expert sample is absent from dataset manifest")
            if (
                scenario.scenario_fingerprint != sample.scenario_fingerprint
                or scenario.layout_family != sample.layout_family
                or scenario.scenario_seed != sample.scenario_seed
            ):
                raise ValueError("expert sample identity disagrees with manifest")
            if (
                sample.observation.graph_schema_version != self.manifest.graph_schema_version
                or sample.observation.action_schema_version != self.manifest.action_schema_version
            ):
                raise ValueError("sample schema disagrees with manifest")

    def samples_for(self, split: DatasetSplit) -> tuple[FourStageExpertSample, ...]:
        return tuple(item for item in self.samples if item.split is split)

    @property
    def dataset_identity(self) -> str:
        """Bind the manifest, exact graph/candidate labels and diagnostics."""

        return contract_fingerprint({
            "manifest_identity": self.manifest.dataset_identity,
            "samples": [item.as_dict() for item in self.samples],
            "diagnostics": [item.as_dict() for item in self.diagnostics],
            "coverage_failures": [item.as_dict() for item in self.coverage_failures],
        })

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EXPERT_DATASET_SCHEMA_VERSION,
            "dataset_identity": self.dataset_identity,
            "manifest": self.manifest.as_dict(),
            "samples": [item.as_dict() for item in self.samples],
            "diagnostics": [item.as_dict() for item in self.diagnostics],
            "coverage_failures": [item.as_dict() for item in self.coverage_failures],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FourStageExpertDataset":
        if int(raw.get("schema_version", 0)) != EXPERT_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported expert dataset schema")
        result = cls(
            FourStageDatasetManifest.from_dict(raw["manifest"]),
            tuple(FourStageExpertSample.from_dict(item) for item in raw["samples"]),
            tuple(ExpertEpisodeDiagnostic.from_dict(item) for item in raw.get("diagnostics", ())),
            tuple(CandidateCoverageFailure.from_dict(item) for item in raw.get("coverage_failures", ())),
        )
        if raw.get("dataset_identity") not in {None, result.dataset_identity}:
            raise ValueError("expert dataset identity does not match its contents")
        return result

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.as_dict(), ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def read_json(cls, path: str | Path) -> "FourStageExpertDataset":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _expert_reference(value: Any) -> tuple[str | None, str | None]:
    if isinstance(value, ActionCandidate):
        return value.action_id, value.fingerprint()
    if isinstance(value, Mapping):
        action_id = value.get("action_id")
        fingerprint = value.get("action_fingerprint", value.get("fingerprint"))
        return (
            None if action_id is None else str(action_id),
            None if fingerprint is None else str(fingerprint),
        )
    if isinstance(value, tuple) and len(value) == 2:
        return str(value[0]), str(value[1])
    return (str(value), None) if isinstance(value, str) else (None, None)


def _choose_expert(expert: Any, frame: EnvironmentFrame) -> Any:
    if hasattr(expert, "choose"):
        return expert.choose(frame.candidate_actions)
    if callable(expert):
        return expert(frame)
    raise TypeError("expert must provide choose(actions) or be callable(frame)")


def collect_expert_episode(
    env: FourStageEventEnv,
    expert: Any | None = None,
    *,
    split: DatasetSplit = DatasetSplit.TRAIN,
    layout_family: str,
    scenario_seed: int,
    expert_source: str = "deterministic_rule",
    normalization: FourStageNormalizationSpec | None = None,
    max_decisions: int = 10_000,
    reset: bool = True,
) -> ExpertCollectionResult:
    """Collect one trace and admit it only after success plus both audits."""

    _identifier("layout_family", layout_family)
    _identifier("expert_source", expert_source)
    if max_decisions < 1:
        raise ValueError("max_decisions must be positive")
    if reset:
        env.reset()
    expert = expert or DeterministicFourStagePolicy()
    scenario = env.scenario
    identity = scenario.config.scenario_identity
    scenario_fingerprint = scenario.fingerprint()
    provisional: list[dict[str, Any]] = []
    failures: list[CandidateCoverageFailure] = []
    detail = ""

    while not env.done and len(provisional) < max_decisions:
        frame = env.frame()
        actions = frame.candidate_actions
        if not actions:
            detail = "active episode exposed an empty candidate catalogue"
            break
        observation = build_four_stage_observation(
            scenario, frame, normalization=normalization,
            layout_family=layout_family,
        )
        if tuple(observation.action_ids) != tuple(item.action_id for item in actions):
            raise RuntimeError("observation action rows do not match environment order")
        requested_id, requested_fingerprint = _expert_reference(
            _choose_expert(expert, frame)
        )
        matches = [
            index for index, candidate in enumerate(actions)
            if candidate.action_id == requested_id
            and candidate.fingerprint() == requested_fingerprint
        ]
        if len(matches) != 1:
            failures.append(CandidateCoverageFailure(
                identity, frame.state.physical_state_revision,
                frame.state.fingerprint(), tuple(item.action_id for item in actions),
                tuple(item.fingerprint() for item in actions), requested_id,
                requested_fingerprint,
                "expert action is missing from the exact current candidate catalogue",
            ))
            detail = "candidate coverage failure"
            break
        index = matches[0]
        action = actions[index]
        attributes = dict(action.attributes)
        provisional.append({
            "scenario_identity": identity,
            "scenario_fingerprint": scenario_fingerprint,
            "layout_family": layout_family,
            "split": split,
            "scenario_seed": scenario_seed,
            "expert_source": expert_source,
            "physical_state_revision": frame.state.physical_state_revision,
            "state_fingerprint": frame.state.fingerprint(),
            "frame_fingerprint": frame.fingerprint(),
            "state_payload": frame.state.as_dict(),
            "candidate_actions": _candidate_rows(actions),
            "observation": observation,
            "expert_action_id": action.action_id,
            "expert_action_fingerprint": action.fingerprint(),
            "expert_action_index": index,
            "action_type": action.action_type.value,
            "business_stage": str(
                attributes.get(
                    "business_stage",
                    attributes.get("stage", frame.state.phase.value),
                )
            ),
            "estimated_duration_min": action.estimated_duration_min,
        })
        try:
            env.step(action)
        except (RuntimeError, ValueError) as error:
            detail = f"expert execution failed: {error}"
            break

    if not env.done and len(provisional) >= max_decisions:
        env.truncate(
            TruncationReason.EXTERNAL_STEP_LIMIT,
            detail=f"expert collection reached {max_decisions} decisions",
        )
    artifact = env.episode_artifact()
    plan = env.export_plan()
    business = dict(plan.get("business_audit_results", {}))
    physical = dict(plan.get("physical_audit_results", {}))
    exact_execution = (
        len(artifact.actions) == len(provisional)
        and all(
            action.action_id == row["expert_action_id"]
            and action.fingerprint() == row["expert_action_fingerprint"]
            for action, row in zip(artifact.actions, provisional)
        )
    )
    accepted = bool(
        artifact.success and not failures and exact_execution
        and business.get("status") == "PASS"
        and physical.get("status") == "PASS"
        and artifact.makespan_min is not None
    )
    if not detail:
        if not artifact.success:
            detail = "episode did not complete successfully"
        elif business.get("status") != "PASS":
            detail = "business audit did not pass"
        elif physical.get("status") != "PASS":
            detail = "physical audit did not pass"
        elif not exact_execution:
            detail = "executed identities differ from collected labels"
        else:
            detail = "accepted audited expert episode"
    samples: tuple[FourStageExpertSample, ...] = ()
    if accepted:
        assert artifact.makespan_min is not None
        samples = tuple(
            FourStageExpertSample(
                **row, episode_success=True,
                episode_makespan_min=artifact.makespan_min,
                business_audit_summary=_audit_summary(business),
                physical_audit_summary=_audit_summary(physical),
            )
            for row in provisional
        )
    diagnostic = ExpertEpisodeDiagnostic(
        identity, scenario_fingerprint, layout_family, split, scenario_seed,
        expert_source, accepted, artifact.success,
        artifact.end.terminal_reason.value, artifact.decision_count,
        len(provisional) + len(failures), artifact.makespan_min,
        str(business.get("status", "MISSING")),
        str(physical.get("status", "MISSING")), len(failures), detail,
    )
    return ExpertCollectionResult(samples, diagnostic, tuple(failures))


def samples_from_saved_plan(plan: Mapping[str, Any]) -> tuple[FourStageExpertSample, ...]:
    """Reject legacy plans that did not persist exact per-state catalogues."""

    rows = plan.get("policy_decisions")
    if not rows:
        raise ValueError(
            "saved plan lacks policy_decisions with full state, candidate catalogue, "
            "graph observation and exact expert index; labels cannot be reconstructed"
        )
    if (
        plan.get("business_audit_results", {}).get("status") != "PASS"
        or plan.get("physical_audit_results", {}).get("status") != "PASS"
    ):
        raise ValueError("saved expert plan did not pass both independent audits")
    return tuple(
        FourStageExpertSample.from_dict(
            item.get("expert_sample", item) if isinstance(item, Mapping) else item
        )
        for item in rows
    )


def masked_cross_entropy(
    logits: torch.Tensor,
    expert_action_index: int,
    action_mask: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Compute ``-log pi(expert)`` over the current allowed action set."""

    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("masked cross entropy requires non-empty 1-D logits")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("policy logits contain NaN or Inf")
    if not 0 <= expert_action_index < logits.numel():
        raise IndexError("expert action index is outside logits")
    if action_mask is None:
        allowed = torch.arange(logits.numel(), device=logits.device)
    else:
        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
        if mask.shape != logits.shape:
            raise ValueError("action mask shape does not match logits")
        allowed = torch.nonzero(mask, as_tuple=False).flatten()
        if allowed.numel() == 0:
            raise ValueError("masked cross entropy received an empty action set")
        if not bool(mask[expert_action_index]):
            raise ValueError("expert action is masked out")
    target_matches = torch.nonzero(
        allowed == int(expert_action_index), as_tuple=False
    ).flatten()
    if target_matches.numel() != 1:
        raise ValueError("expert action is absent from allowed action set")
    return F.cross_entropy(
        logits[allowed].reshape(1, -1), target_matches[0].reshape(1)
    )


@dataclass(frozen=True)
class BCTrainingConfig:
    epochs: int = 40
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    max_grad_norm: float = 0.5
    training_seed: int = 7
    device: str = "cpu"
    top_k: tuple[int, ...] = (1, 3)
    reset_parameters: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be finite and non-negative")
        if self.max_grad_norm <= 0.0 or not math.isfinite(self.max_grad_norm):
            raise ValueError("max_grad_norm must be finite and positive")
        if not self.top_k or any(item < 1 for item in self.top_k):
            raise ValueError("top_k entries must be positive")

    def as_dict(self) -> dict[str, Any]:
        return canonical_data(asdict(self))


@dataclass(frozen=True)
class BCTrainingResult:
    training_config: BCTrainingConfig
    train_sample_count: int
    validation_sample_count: int
    coverage_failure_count: int
    coverage_failure_ratio: float
    initial_train_metrics: dict[str, Any]
    final_train_metrics: dict[str, Any]
    initial_validation_metrics: dict[str, Any]
    final_validation_metrics: dict[str, Any]
    history: tuple[dict[str, Any], ...]
    state_dict_fingerprint: str
    schema_version: int = BC_TRAINING_SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "training_config": self.training_config.as_dict(),
            "train_sample_count": self.train_sample_count,
            "validation_sample_count": self.validation_sample_count,
            "coverage_failure_count": self.coverage_failure_count,
            "coverage_failure_ratio": self.coverage_failure_ratio,
            "initial_train_metrics": canonical_data(self.initial_train_metrics),
            "final_train_metrics": canonical_data(self.final_train_metrics),
            "initial_validation_metrics": canonical_data(self.initial_validation_metrics),
            "final_validation_metrics": canonical_data(self.final_validation_metrics),
            "history": canonical_data(self.history),
            "state_dict_fingerprint": self.state_dict_fingerprint,
        }


def _policy_state_fingerprint(policy: nn.Module) -> str:
    digest = sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _finite_policy(policy: nn.Module) -> None:
    for name, parameter in policy.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f"policy parameter {name} contains NaN or Inf")


def _bucket_metrics(rows: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    return {
        key: {
            "correct": int(value[0]),
            "total": int(value[1]),
            "accuracy": value[0] / value[1] if value[1] else 0.0,
        }
        for key, value in sorted(rows.items())
    }


def evaluate_behavior_clone(
    policy: FourStageGraphActorCritic,
    samples: Sequence[FourStageExpertSample],
    *,
    top_k: Sequence[int] = (1, 3),
) -> dict[str, Any]:
    if not samples:
        return {
            "sample_count": 0,
            "loss": 0.0,
            "top1_accuracy": 0.0,
            "topk_accuracy": {str(item): 0.0 for item in top_k},
            "by_action_type": {},
            "by_stage": {},
        }
    losses: list[float] = []
    top_hits = {int(item): 0 for item in {*top_k, 1}}
    by_action: dict[str, list[int]] = {}
    by_stage: dict[str, list[int]] = {}
    policy.eval()
    with torch.no_grad():
        for sample in samples:
            logits, value = policy(sample.observation)
            if logits.shape != (len(sample.candidate_actions),):
                raise ValueError("policy logits do not match candidate count")
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise FloatingPointError("actor/critic output contains NaN or Inf")
            losses.append(float(masked_cross_entropy(
                logits, sample.expert_action_index
            ).item()))
            order = torch.argsort(logits, descending=True)
            correct = int(order[0].item() == sample.expert_action_index)
            for key, table in (
                (sample.action_type, by_action),
                (sample.business_stage, by_stage),
            ):
                row = table.setdefault(key, [0, 0])
                row[0] += correct
                row[1] += 1
            for item in top_hits:
                top_hits[item] += int(
                    sample.expert_action_index
                    in order[: min(item, logits.numel())].tolist()
                )
    count = len(samples)
    return {
        "sample_count": count,
        "loss": float(np.mean(losses)),
        "top1_accuracy": top_hits.get(1, 0) / count,
        "topk_accuracy": {
            str(item): hits / count for item, hits in sorted(top_hits.items())
        },
        "by_action_type": _bucket_metrics(by_action),
        "by_stage": _bucket_metrics(by_stage),
    }


def train_behavior_clone(
    policy: FourStageGraphActorCritic,
    train_samples: Sequence[FourStageExpertSample],
    validation_samples: Sequence[FourStageExpertSample] = (),
    *,
    config: BCTrainingConfig = BCTrainingConfig(),
    coverage_failure_count: int = 0,
    attempted_decision_count: int | None = None,
) -> BCTrainingResult:
    """Train the masked expert classifier only; no PPO state is created."""

    if not train_samples:
        raise ValueError("behavior cloning requires at least one training sample")
    all_samples = tuple(train_samples) + tuple(validation_samples)
    if any(
        item.observation.graph_schema_version != policy.graph_schema_version
        or item.observation.action_schema_version != policy.action_schema_version
        for item in all_samples
    ):
        raise ValueError("sample schema is incompatible with the policy")
    normalization_ids = {
        item.observation.normalization.fingerprint() for item in all_samples
    }
    if len(normalization_ids) != 1:
        raise ValueError("all BC samples must share one persisted normalization")
    if config.device != "cpu" and not (
        config.device.startswith("cuda") and torch.cuda.is_available()
    ):
        raise RuntimeError(f"requested training device is unavailable: {config.device}")
    random.seed(config.training_seed)
    np.random.seed(config.training_seed)
    torch.manual_seed(config.training_seed)
    policy.to(torch.device(config.device))
    if config.reset_parameters:
        # The seed must cover parameter initialization as well as sample order;
        # callers may construct the module before entering this function.
        for module in policy.modules():
            if module is policy:
                continue
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                reset()
    _finite_policy(policy)
    rng = np.random.default_rng(config.training_seed)
    initial_train = evaluate_behavior_clone(policy, train_samples, top_k=config.top_k)
    initial_validation = evaluate_behavior_clone(
        policy, validation_samples, top_k=config.top_k
    )
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict[str, Any]] = []
    order = np.arange(len(train_samples), dtype=np.int64)
    for epoch in range(1, config.epochs + 1):
        rng.shuffle(order)
        policy.train()
        update_losses: list[float] = []
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            losses: list[torch.Tensor] = []
            for raw_index in indices:
                sample = train_samples[int(raw_index)]
                logits, value = policy(sample.observation)
                if logits.shape != (len(sample.candidate_actions),):
                    raise ValueError("policy logits do not match candidate count")
                if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                    raise FloatingPointError("actor/critic output contains NaN or Inf")
                losses.append(masked_cross_entropy(logits, sample.expert_action_index))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("behavior-cloning loss is not finite")
            loss.backward()
            for name, parameter in policy.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"policy gradient {name} contains NaN or Inf")
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            _finite_policy(policy)
            update_losses.append(float(loss.detach().cpu().item()))
        history.append({
            "epoch": epoch,
            "mean_update_loss": float(np.mean(update_losses)),
            "train": evaluate_behavior_clone(policy, train_samples, top_k=config.top_k),
            "validation": evaluate_behavior_clone(
                policy, validation_samples, top_k=config.top_k
            ),
        })
    attempted = attempted_decision_count
    if attempted is None:
        attempted = len(train_samples) + len(validation_samples) + coverage_failure_count
    return BCTrainingResult(
        config, len(train_samples), len(validation_samples), coverage_failure_count,
        coverage_failure_count / attempted if attempted else 0.0,
        initial_train, evaluate_behavior_clone(policy, train_samples, top_k=config.top_k),
        initial_validation,
        evaluate_behavior_clone(policy, validation_samples, top_k=config.top_k),
        tuple(history), _policy_state_fingerprint(policy),
    )


def evaluate_learned_rollouts(
    policy: FourStageGraphActorCritic,
    normalization: FourStageNormalizationSpec,
    cases: Sequence[tuple[str, FourStageEventEnv]],
) -> dict[str, Any]:
    """Run deterministic validation episodes and report audits separately.

    Classification accuracy is intentionally not used as a substitute for
    complete environment execution.  Every case goes through the same current
    candidate catalogue and execution revalidation as its expert.
    """

    rows: list[dict[str, Any]] = []
    for layout_family, env in cases:
        _identifier("rollout layout_family", layout_family)
        result = run_learned_episode(
            env,
            policy,
            normalization,
            layout_family=layout_family,
            deterministic=True,
        )
        business_status = str(result.business_audit.get("status", "MISSING"))
        physical_status = str(result.physical_audit.get("status", "MISSING"))
        rows.append(
            {
                "scenario_identity": env.config.scenario_identity,
                "layout_family": layout_family,
                "success": result.success,
                "terminal_reason": result.artifact.end.terminal_reason.value,
                "makespan_min": result.makespan_min,
                "decision_count": len(result.action_indices),
                "business_audit_status": business_status,
                "physical_audit_status": physical_status,
                "candidate_catalog_fingerprints": list(
                    result.candidate_catalog_fingerprints
                ),
                "action_indices": list(result.action_indices),
                "selected_action_ids": list(result.action_ids),
                "candidate_action_ids": [
                    list(item) for item in result.candidate_action_ids
                ],
                "observation_fingerprints": list(
                    result.observation_fingerprints
                ),
            }
        )
    total = len(rows)
    successes = sum(int(item["success"]) for item in rows)
    successful_makespans = [
        float(item["makespan_min"])
        for item in rows
        if item["success"] and item["makespan_min"] is not None
    ]
    return {
        "case_count": total,
        "success_count": successes,
        "success_rate": successes / total if total else 0.0,
        "successful_makespans_min": successful_makespans,
        "mean_successful_makespan_min": (
            float(np.mean(successful_makespans))
            if successful_makespans
            else None
        ),
        "business_audit_pass_rate": (
            sum(item["business_audit_status"] == "PASS" for item in rows)
            / total
            if total
            else 0.0
        ),
        "physical_audit_pass_rate": (
            sum(item["physical_audit_status"] == "PASS" for item in rows)
            / total
            if total
            else 0.0
        ),
        "cases": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the four-stage actor with behavior cloning only"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--training-seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--require-manifest-coverage", action="store_true")
    args = parser.parse_args(argv)

    dataset = FourStageExpertDataset.read_json(args.dataset)
    dataset.manifest.validate(require_p3_coverage=args.require_manifest_coverage)
    if args.training_seed != dataset.manifest.training_seed:
        raise ValueError(
            "CLI training seed must match the immutable dataset manifest"
        )
    train_samples = dataset.samples_for(DatasetSplit.TRAIN)
    validation_samples = dataset.samples_for(DatasetSplit.VALIDATION)
    if not train_samples:
        raise ValueError("dataset has no training samples")
    normalizations = {
        item.observation.normalization.fingerprint()
        for item in (*train_samples, *validation_samples)
    }
    if len(normalizations) != 1:
        raise ValueError("train and validation use different normalizations")
    network = FourStageNetworkConfig(
        hidden_dim=args.hidden_dim, num_layers=args.layers,
        heads=args.heads, dropout=args.dropout,
    )
    policy = FourStageGraphActorCritic(network)
    training = BCTrainingConfig(
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, training_seed=args.training_seed,
        device=args.device,
    )
    attempted = sum(item.attempted_state_count for item in dataset.diagnostics)
    result = train_behavior_clone(
        policy, train_samples, validation_samples, config=training,
        coverage_failure_count=len(dataset.coverage_failures),
        attempted_decision_count=attempted,
    )
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_four_stage_policy(
        policy, checkpoint,
        normalization=train_samples[0].observation.normalization,
        training_config=training.as_dict(),
        dataset_identity=dataset.dataset_identity,
        scenario_identities=tuple(
            item.scenario_identity for item in dataset.manifest.scenarios
        ),
        training_metrics=result.as_dict(),
    )
    report = {
        "schema_version": BC_TRAINING_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_identity": dataset.dataset_identity,
        "dataset_statistics": {
            "total_samples": len(dataset.samples),
            "train_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "test_samples": len(dataset.samples_for(DatasetSplit.TEST)),
            "expert_episodes": len(dataset.diagnostics),
            "successful_expert_episodes": sum(
                int(item.accepted) for item in dataset.diagnostics
            ),
            "candidate_coverage_failures": len(dataset.coverage_failures),
            "candidate_coverage_failure_ratio": result.coverage_failure_ratio,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "result": result.as_dict(),
        "test_samples_used_for_selection": 0,
        "ppo_updates": 0,
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False,
                   sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


__all__ = [
    "EXPERT_DATASET_SCHEMA_VERSION", "BC_TRAINING_SCHEMA_VERSION",
    "DatasetSplit", "CandidateCoverageFailure", "FourStageExpertSample",
    "ExpertEpisodeDiagnostic", "ExpertCollectionResult", "CollectionResult",
    "FourStageDatasetScenario", "FourStageDatasetManifest",
    "FourStageExpertDataset", "BCTrainingConfig", "BCTrainingResult",
    "collect_expert_episode", "samples_from_saved_plan",
    "masked_cross_entropy", "evaluate_behavior_clone",
    "train_behavior_clone", "evaluate_learned_rollouts", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
