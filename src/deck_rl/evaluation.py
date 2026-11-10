from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Hashable, Mapping, Sequence

from .config import ScenarioConfig
from .contracts import scenario_fingerprint
from .domain import ActionKind
from .env import DeckOperationEnv
from .experiment import (
    register_materialized_manifests,
    serialize_experiment_execution,
    validate_case_collections,
    validate_materialized_manifests,
    validate_registry_case_requests,
    validate_registry_materialized_candidates,
)
from .interface import Action, EnvironmentFrame, EnvState, StepResult
from .ppo import EvaluationCase
from .scenario_generator import (
    RecoveryPreflightResult,
    generate_scenario,
    preflight_recovery_feasibility,
    scenario_manifest,
)
from .solution_order import compare_solution_quality
from .solver import SolverRegistry, get_solver_registry


EVALUATION_CONTRACT = "deck-ops/algorithm-evaluation"
EVALUATION_SCHEMA_VERSION = 1
DEFAULT_ALGORITHMS = ("heuristic", "ppo", "beam", "lns")
STANDARD_WORK_METRICS = (
    "step_count",
    "expanded_transitions",
    "completion_transitions",
    "unique_states",
    "neighborhoods_generated",
    "repairs_attempted",
    "successful_repairs",
)


@dataclass
class TransitionBudget:
    """Shared explicit-environment-transition budget for one solver run."""

    limit: int
    used: int = 0
    step_attempts: int = 0
    blocked_step_attempts: int = 0
    candidate_action_calls: int = 0
    fork_calls: int = 0

    def __post_init__(self) -> None:
        if self.limit <= 0:
            raise ValueError("transition budget limit must be positive")

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    def metrics(self) -> dict[str, Any]:
        return {
            "evaluation_transition_budget": self.limit,
            "evaluation_env_steps": self.used,
            "evaluation_step_attempts": self.step_attempts,
            "evaluation_blocked_step_attempts": self.blocked_step_attempts,
            "evaluation_candidate_action_calls": self.candidate_action_calls,
            "evaluation_forks": self.fork_calls,
            "evaluation_transition_budget_exhausted": self.exhausted,
        }


class BudgetedEnvironment:
    """Proxy whose forks share one hard budget for explicit ``step`` calls.

    The proxy deliberately does not claim to meter internal feasibility probes
    performed inside ``candidate_actions``.  Those remain visible through wall
    time, while this counter gives all solvers the same outer transition cap.
    """

    def __init__(self, environment: DeckOperationEnv, budget: TransitionBudget) -> None:
        self._environment = environment
        self.budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

    def reset(self, *, seed: int | None = None) -> EnvironmentFrame:
        return self._environment.reset(seed=seed)

    def observe(self) -> EnvState:
        return self._environment.observe()

    def fork(self) -> "BudgetedEnvironment":
        self.budget.fork_calls += 1
        return BudgetedEnvironment(self._environment.fork(), self.budget)

    def state_key(self) -> Hashable:
        return self._environment.state_key()

    def legal_actions(self) -> tuple[Action, ...]:
        if self.budget.exhausted:
            return ()
        return self._environment.legal_actions()

    def candidate_actions(self) -> tuple[Action, ...]:
        self.budget.candidate_action_calls += 1
        if self.budget.exhausted:
            return ()
        return self._environment.candidate_actions()

    def step(self, action: Action) -> StepResult:
        self.budget.step_attempts += 1
        if self.budget.exhausted:
            self.budget.blocked_step_attempts += 1
            return StepResult(
                state=self._environment.observe(),
                candidate_actions=(),
                reward=0.0,
                terminated=False,
                truncated=True,
                info={"reason": "evaluation transition budget exhausted"},
            )
        self.budget.used += 1
        return self._environment.step(action)

    def summary(self) -> dict[str, Any]:
        return self._environment.summary()


@dataclass(frozen=True)
class EvaluationRun:
    """One solver result on one member of a paired scenario suite."""

    case_index: int
    case_id: str
    seed: int
    recovery_count: int | None
    scenario: str
    scenario_fingerprint: str
    algorithm: str
    label: str
    status: str
    makespan_min: float | None
    wall_time_sec: float
    solver_metrics: Mapping[str, Any]
    summary: Mapping[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    case_uid: str | None = None
    split: str = "unspecified"
    scenario_family: str = "default"
    replicate_index: int = 0
    environment_init_sec: float = 0.0
    online_total_wall_time_sec: float = 0.0

    @property
    def success(self) -> bool:
        return self.status == "complete" and self.makespan_min is not None

    @property
    def termination_kind(self) -> str:
        if self.error_type == "ScenarioPreflightRejected":
            return "scenario_not_evaluable"
        if self.error_type is not None:
            return "exception"
        if self.success:
            return "complete"
        if self.status == "deadlock":
            reason = str((self.summary or {}).get("deadlock_reason") or "").lower()
            return (
                "environment_max_time"
                if "maximum scenario time" in reason
                else "environment_deadlock"
            )
        if self.solver_metrics.get("evaluation_transition_budget_exhausted"):
            return "evaluation_transition_budget"
        if self.solver_metrics.get("step_limit_reached"):
            return "solver_step_limit"
        if self.solver_metrics.get("budget_exhausted"):
            return "solver_search_budget"
        if self.solver_metrics.get("no_candidate_actions"):
            return "solver_no_candidate"
        if self.status == "running":
            return "solver_incomplete"
        return "unknown_failure"

    @property
    def schedule_path(self) -> str | None:
        if self.summary is None:
            return None
        return f"schedules/{self.case_id}/{self.algorithm}.json"

    @property
    def reported_hard_constraint_failures(self) -> tuple[str, ...]:
        if self.summary is None:
            return ()
        constraints = self.summary.get("hard_constraints", {})
        if not isinstance(constraints, Mapping):
            return ()
        return tuple(
            sorted(
                str(name)
                for name, value in constraints.items()
                if isinstance(value, bool) and not value
            )
        )

    @property
    def budget_exhausted(self) -> bool:
        value = self.solver_metrics.get("budget_exhausted")
        if value is None:
            value = self.solver_metrics.get("step_limit_reached")
        if value is None:
            value = self.solver_metrics.get(
                "evaluation_transition_budget_exhausted"
            )
        return bool(value)

    @property
    def solution_metrics(self) -> dict[str, Any]:
        if self.summary is None:
            return {}
        records = self.summary.get("records", ())
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            records = ()
        operations: dict[str, int] = {}
        aircraft_movement_operations = {
            "recovery_taxi",
            "relocate",
            "launch_taxi_and_takeoff",
        }
        movement_distance_m = 0.0
        support_vehicle_distance_m = 0.0
        schedule_record_count = 0
        for record in records:
            if not isinstance(record, Mapping):
                continue
            schedule_record_count += 1
            operation = str(record.get("operation") or "unknown")
            operations[operation] = operations.get(operation, 0) + 1
            path = record.get("path", ())
            if not isinstance(path, Sequence) or isinstance(path, (str, bytes)):
                continue
            distance_m = 0.0
            for origin, destination in zip(path, path[1:]):
                if (
                    isinstance(origin, Sequence)
                    and isinstance(destination, Sequence)
                    and len(origin) >= 2
                    and len(destination) >= 2
                ):
                    distance_m += math.hypot(
                        float(destination[0]) - float(origin[0]),
                        float(destination[1]) - float(origin[1]),
                    )
            if operation in aircraft_movement_operations:
                movement_distance_m += distance_m
            else:
                support_vehicle_distance_m += distance_m
        return {
            "elapsed_simulation_min": _finite_number(self.summary.get("time_min")),
            "recovery_completed_at_min": _finite_number(
                self.summary.get("recovery_completed_at_min")
            ),
            "schedule_record_count": schedule_record_count,
            "recovery_taxi_count": operations.get("recovery_taxi", 0),
            "relocate_count": operations.get("relocate", 0),
            "launch_count": operations.get("launch_taxi_and_takeoff", 0),
            "movement_distance_m": round(movement_distance_m, 6),
            "support_vehicle_distance_m": round(support_vehicle_distance_m, 6),
            "operation_counts": dict(sorted(operations.items())),
            "invalid_action_attempts": int(
                ((self.summary.get("configured_parameters") or {})
                 .get("invalid_action_attempts", 0))
            ),
            "motion_planning": dict(
                ((self.summary.get("configured_parameters") or {})
                 .get("motion_planning", {}))
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_index": self.case_index,
            "case_id": self.case_id,
            "seed": self.seed,
            "recovery_count": self.recovery_count,
            "scenario": self.scenario,
            "scenario_fingerprint": self.scenario_fingerprint,
            "algorithm": self.algorithm,
            "label": self.label,
            "status": self.status,
            "success": self.success,
            "termination_kind": self.termination_kind,
            "makespan_min": self.makespan_min,
            "deadlock_reason": (
                (self.summary or {}).get("deadlock_reason")
                if self.summary is not None
                else None
            ),
            "solution_metrics": self.solution_metrics,
            "wall_time_sec": round(self.wall_time_sec, 6),
            "budget_exhausted": self.budget_exhausted,
            "reported_hard_constraint_failures": list(
                self.reported_hard_constraint_failures
            ),
            "solver_metrics": dict(self.solver_metrics),
            "schedule_path": self.schedule_path,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "case_uid": self.case_uid,
            "split": self.split,
            "scenario_family": self.scenario_family,
            "replicate_index": self.replicate_index,
            "environment_init_sec": round(self.environment_init_sec, 6),
            "online_total_wall_time_sec": round(self.online_total_wall_time_sec, 6),
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Machine-readable result plus enough provenance to reproduce every run."""

    generated_at_utc: str
    protocol: Mapping[str, Any]
    cases: tuple[Mapping[str, Any], ...]
    runs: tuple[EvaluationRun, ...]
    aggregates: tuple[Mapping[str, Any], ...]
    stratified_aggregates: tuple[Mapping[str, Any], ...]
    pairwise_vs_baseline: tuple[Mapping[str, Any], ...]
    ranking: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": EVALUATION_CONTRACT,
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "generated_at_utc": self.generated_at_utc,
            "objective": {
                "run_order": [
                    "complete_solution_first",
                    "completed_makespan_min_ascending",
                ],
                "suite_order": [
                    "completed_case_count_descending",
                    "mean_completed_makespan_min_ascending",
                ],
                "failed_makespans_in_mean": False,
            },
            "protocol": dict(self.protocol),
            "cases": [dict(case) for case in self.cases],
            "runs": [run.to_dict() for run in self.runs],
            "aggregates": [dict(item) for item in self.aggregates],
            "stratified_aggregates": [
                dict(item) for item in self.stratified_aggregates
            ],
            "pairwise_vs_baseline": [
                dict(item) for item in self.pairwise_vs_baseline
            ],
            "ranking": list(self.ranking),
        }


def _case_id(
    index: int,
    seed: int,
    recovery_count: int | None,
) -> str:
    count = "fixed" if recovery_count is None else str(recovery_count)
    return f"case_{index:03d}_seed_{seed}_recovery_{count}"


def _materialize_case(
    template: ScenarioConfig,
    case: EvaluationCase,
    *,
    fixed_scenario: bool,
    seed_stride: int,
    max_retries: int,
    require_recovery_preflight: bool = False,
) -> tuple[ScenarioConfig, int, int, RecoveryPreflightResult | None]:
    if fixed_scenario:
        preflight = (
            preflight_recovery_feasibility(template)
            if require_recovery_preflight
            else None
        )
        if preflight is not None and not preflight.passed:
            raise RuntimeError(
                "fixed scenario failed recovery preflight: "
                f"{preflight.reason}"
            )
        return template, case.seed, 0, preflight
    last_error: RuntimeError | None = None
    for retry in range(max_retries + 1):
        materialized_seed = case.seed + retry * seed_stride
        try:
            config = generate_scenario(
                template,
                materialized_seed,
                recovery_count=case.recovery_count,
                initial_count=case.initial_count,
                launch_count=case.launch_count,
            )
            preflight = (
                preflight_recovery_feasibility(config)
                if require_recovery_preflight
                else None
            )
            if preflight is not None and not preflight.passed:
                last_error = RuntimeError(
                    "recovery preflight rejected scenario: "
                    f"{preflight.reason}"
                )
                continue
            return config, materialized_seed, retry, preflight
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError(
        f"failed to materialize requested seed {case.seed} after "
        f"{max_retries + 1} deterministic attempts"
    ) from last_error


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    with candidate.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _mean_numeric_metric(
    runs: Sequence[EvaluationRun],
    key: str,
) -> float | None:
    values = [
        number
        for run in runs
        if (number := _finite_number(run.solver_metrics.get(key))) is not None
    ]
    return statistics.fmean(values) if values else None


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def _aggregate_algorithm(
    algorithm: str,
    runs: Sequence[EvaluationRun],
) -> dict[str, Any]:
    completed = [run for run in runs if run.success]
    makespans = [run.makespan_min for run in completed if run.makespan_min is not None]
    wall_times = [run.wall_time_sec for run in runs if run.status != "not_evaluable"]
    environment_init_times = [
        run.environment_init_sec for run in runs if run.status != "not_evaluable"
    ]
    online_total_times = [
        run.online_total_wall_time_sec
        for run in runs
        if run.status != "not_evaluable"
    ]
    relocation_counts = [
        float(run.solution_metrics["relocate_count"])
        for run in completed
        if "relocate_count" in run.solution_metrics
    ]
    movement_distances = [
        float(run.solution_metrics["movement_distance_m"])
        for run in completed
        if "movement_distance_m" in run.solution_metrics
    ]
    count = len(runs)
    labels = {run.label for run in runs}
    termination_counts: dict[str, int] = {}
    for run in runs:
        termination_counts[run.termination_kind] = (
            termination_counts.get(run.termination_kind, 0) + 1
        )
    mean_work = {
        key: round(value, 6)
        for key in STANDARD_WORK_METRICS
        if (value := _mean_numeric_metric(runs, key)) is not None
    }
    ci_low, ci_high = _wilson_interval(len(completed), count)
    return {
        "algorithm": algorithm,
        "label": next(iter(labels)) if len(labels) == 1 else algorithm,
        "assigned": count,
        "evaluable": sum(run.status != "not_evaluable" for run in runs),
        "executed": sum(run.status != "not_evaluable" for run in runs),
        "runs": count,
        "completed": len(completed),
        "completion_rate": len(completed) / count if count else 0.0,
        "completion_rate_wilson95_low": ci_low,
        "completion_rate_wilson95_high": ci_high,
        "deadlocks": sum(run.status == "deadlock" for run in runs),
        "running_at_limit": sum(run.status == "running" for run in runs),
        "errors": sum(run.error_type is not None for run in runs),
        "termination_counts": dict(sorted(termination_counts.items())),
        "budget_exhausted_runs": sum(run.budget_exhausted for run in runs),
        "evaluation_transition_budget_exhausted_runs": sum(
            bool(
                run.solver_metrics.get(
                    "evaluation_transition_budget_exhausted"
                )
            )
            for run in runs
        ),
        "solver_search_budget_exhausted_runs": sum(
            bool(run.solver_metrics.get("budget_exhausted")) for run in runs
        ),
        "reported_hard_constraint_failure_count": sum(
            len(run.reported_hard_constraint_failures) for run in runs
        ),
        "mean_completed_makespan_min": (
            statistics.fmean(makespans) if makespans else None
        ),
        "median_completed_makespan_min": (
            statistics.median(makespans) if makespans else None
        ),
        "p90_completed_makespan_min": _percentile(makespans, 0.90),
        "p95_completed_makespan_min": _percentile(makespans, 0.95),
        "min_completed_makespan_min": min(makespans) if makespans else None,
        "max_completed_makespan_min": max(makespans) if makespans else None,
        "mean_wall_time_sec": statistics.fmean(wall_times) if wall_times else None,
        "median_wall_time_sec": statistics.median(wall_times) if wall_times else None,
        "p90_wall_time_sec": _percentile(wall_times, 0.90),
        "p95_wall_time_sec": _percentile(wall_times, 0.95),
        "total_wall_time_sec": sum(wall_times),
        "mean_environment_init_sec": (
            statistics.fmean(environment_init_times)
            if environment_init_times
            else None
        ),
        "mean_online_total_wall_time_sec": (
            statistics.fmean(online_total_times) if online_total_times else None
        ),
        "median_online_total_wall_time_sec": (
            statistics.median(online_total_times) if online_total_times else None
        ),
        "p95_online_total_wall_time_sec": _percentile(online_total_times, 0.95),
        "mean_completed_relocate_count": (
            statistics.fmean(relocation_counts) if relocation_counts else None
        ),
        "mean_completed_movement_distance_m": (
            statistics.fmean(movement_distances) if movement_distances else None
        ),
        "mean_solver_work": mean_work,
    }


def _rank_aggregates(
    algorithms: Sequence[str],
    runs: Sequence[EvaluationRun],
) -> tuple[Mapping[str, Any], ...]:
    rows = [
        _aggregate_algorithm(
            algorithm,
            [run for run in runs if run.algorithm == algorithm],
        )
        for algorithm in algorithms
    ]
    rows.sort(key=lambda item: (
        -int(item["completed"]),
        (
            float(item["mean_completed_makespan_min"])
            if item["mean_completed_makespan_min"] is not None
            else math.inf
        ),
        str(item["algorithm"]),
    ))
    return tuple(
        {"rank": rank, **row}
        for rank, row in enumerate(rows, start=1)
    )


def _pairwise_summary(
    baseline_algorithm: str,
    challenger_algorithm: str,
    runs: Sequence[EvaluationRun],
) -> dict[str, Any]:
    baseline = {
        run.case_id: run for run in runs if run.algorithm == baseline_algorithm
    }
    challenger = {
        run.case_id: run for run in runs if run.algorithm == challenger_algorithm
    }
    shared_ids = sorted(set(baseline) & set(challenger))
    wins = ties = losses = 0
    rescued = regressed = both_failed = 0
    completed_deltas: list[float] = []
    completed_relative_deltas: list[float] = []
    for case_id in shared_ids:
        base_run = baseline[case_id]
        challenge_run = challenger[case_id]
        comparison = compare_solution_quality(challenge_run, base_run)
        if comparison < 0:
            wins += 1
        elif comparison > 0:
            losses += 1
        else:
            ties += 1
        if challenge_run.success and not base_run.success:
            rescued += 1
        elif base_run.success and not challenge_run.success:
            regressed += 1
        elif not challenge_run.success and not base_run.success:
            both_failed += 1
        elif (
            challenge_run.makespan_min is not None
            and base_run.makespan_min is not None
        ):
            completed_deltas.append(
                challenge_run.makespan_min - base_run.makespan_min
            )
            if abs(base_run.makespan_min) > 1e-12:
                completed_relative_deltas.append(
                    (challenge_run.makespan_min - base_run.makespan_min)
                    / base_run.makespan_min
                    * 100.0
                )
    return {
        "baseline": baseline_algorithm,
        "algorithm": challenger_algorithm,
        "paired_cases": len(shared_ids),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "rescued_baseline_failures": rescued,
        "regressed_baseline_successes": regressed,
        "both_failed": both_failed,
        "mean_makespan_delta_min_on_joint_completions": (
            statistics.fmean(completed_deltas) if completed_deltas else None
        ),
        "median_makespan_delta_min_on_joint_completions": (
            statistics.median(completed_deltas) if completed_deltas else None
        ),
        "mean_makespan_delta_pct_on_joint_completions": (
            statistics.fmean(completed_relative_deltas)
            if completed_relative_deltas
            else None
        ),
        "not_worse_than_baseline_on_all_cases": losses == 0,
    }


@serialize_experiment_execution
def evaluate_algorithms(
    template: ScenarioConfig,
    cases: Sequence[EvaluationCase],
    algorithms: Sequence[str] = DEFAULT_ALGORITHMS,
    *,
    algorithm_options: Mapping[str, Mapping[str, Any]] | None = None,
    fixed_scenario: bool = False,
    registry: SolverRegistry | None = None,
    baseline_algorithm: str = "heuristic",
    config_source: str | None = None,
    max_env_steps: int | None = None,
    scenario_generation_retries: int = 20,
    require_recovery_preflight: bool = False,
    provenance: Mapping[str, Any] | None = None,
    experiment_registry: str | Path | None = None,
    fail_fast: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> EvaluationReport:
    """Run every algorithm on exactly the same materialized scenarios.

    Solver construction (including checkpoint loading) is intentionally outside
    the timed region.  Each reported wall time covers only ``solver.solve``.
    """

    normalized_algorithms = tuple(str(name).strip().lower() for name in algorithms)
    if not normalized_algorithms or any(not name for name in normalized_algorithms):
        raise ValueError("algorithms cannot be empty")
    if len(set(normalized_algorithms)) != len(normalized_algorithms):
        raise ValueError("algorithms must be unique")
    if not cases:
        raise ValueError("cases cannot be empty")
    split_values = {case.split for case in cases}
    if len(split_values) != 1:
        raise ValueError("one evaluation run must contain exactly one split")
    split = next(iter(split_values))
    validate_case_collections({split: cases}, fixed_scenario=fixed_scenario)
    if experiment_registry is not None:
        validate_registry_case_requests(experiment_registry, cases, split)
    if baseline_algorithm not in normalized_algorithms:
        raise ValueError("baseline_algorithm must be included in algorithms")
    if max_env_steps is not None and max_env_steps <= 0:
        raise ValueError("max_env_steps must be positive when provided")
    if scenario_generation_retries < 0:
        raise ValueError("scenario_generation_retries cannot be negative")

    solver_registry = registry or get_solver_registry()
    unknown = sorted(set(normalized_algorithms) - set(solver_registry.names()))
    if unknown:
        raise ValueError(f"unknown algorithms: {', '.join(unknown)}")
    raw_options = algorithm_options or {}
    options_by_algorithm = {
        algorithm: dict(raw_options.get(algorithm, {}))
        for algorithm in normalized_algorithms
    }
    materialization_cache = {}

    def materialize_cached(index: int, case: EvaluationCase):
        if index not in materialization_cache:
            try:
                materialization_cache[index] = _materialize_case(
                    template,
                    case,
                    fixed_scenario=fixed_scenario,
                    seed_stride=len(cases),
                    max_retries=scenario_generation_retries,
                    require_recovery_preflight=require_recovery_preflight,
                )
            except RuntimeError as exc:
                materialization_cache[index] = exc
        return materialization_cache[index]

    candidate_rows = []
    for index, case in enumerate(cases):
        cached = materialize_cached(index, case)
        if isinstance(cached, RuntimeError):
            continue
        config, materialized_seed, _, _ = cached
        candidate_rows.append({
            "case_uid": case.case_uid,
            "split": case.split,
            "scenario_family": case.scenario_family,
            "replicate_index": case.replicate_index,
            "requested_seed": case.seed,
            "seed": materialized_seed,
            "recovery_count": case.recovery_count,
            "requested_initial_count": case.initial_count,
            "requested_launch_count": case.launch_count,
            "scenario_fingerprint": scenario_fingerprint(config),
        })
    if candidate_rows:
        validate_materialized_manifests(
            {split: candidate_rows},
            allow_duplicate_fingerprints=fixed_scenario and split == "unspecified",
        )
        if experiment_registry is not None:
            validate_registry_materialized_candidates(
                experiment_registry,
                {split: candidate_rows},
                allow_duplicate_fingerprints=fixed_scenario and split == "unspecified",
            )
    # Built-in solvers are stateless across calls.  Constructing once prevents
    # checkpoint I/O from contaminating solve-time measurements.
    solvers = {
        algorithm: solver_registry.create(
            algorithm,
            options_by_algorithm[algorithm],
        )
        for algorithm in normalized_algorithms
    }

    case_rows: list[Mapping[str, Any]] = []
    runs: list[EvaluationRun] = []
    for index, case in enumerate(cases):
        try:
            cached = materialize_cached(index, case)
            if isinstance(cached, RuntimeError):
                raise cached
            config, materialized_seed, generation_retries, preflight = cached
        except RuntimeError as exc:
            # A scale group without any verified scene is explicitly reported
            # as not evaluable.  Do not substitute a weaker scene or let a
            # solver run on an un-gated configuration.
            case_id = _case_id(index, case.seed, case.recovery_count)
            case_rows.append({
                "case_index": index,
                "case_id": case_id,
                "case_uid": case.case_uid,
                "split": case.split,
                "scenario_family": case.scenario_family,
                "replicate_index": case.replicate_index,
                "requested_seed": case.seed,
                "seed": None,
                "scenario_generation_retries": scenario_generation_retries,
                "recovery_count": case.recovery_count,
                "requested_initial_count": case.initial_count,
                "requested_launch_count": case.launch_count,
                "scenario": template.name,
                "scenario_fingerprint": None,
                "actual_recovery_count": None,
                "actual_initial_aircraft_count": None,
                "actual_launch_aircraft_count": None,
                "manifest_path": None,
                "manifest": None,
                "recovery_preflight": {
                    "passed": False,
                    "reason": str(exc),
                    "wall_time_sec": None,
                    "steps": None,
                    "recovery_taxi_started": None,
                },
            })
            for algorithm in normalized_algorithms:
                runs.append(EvaluationRun(
                    case_index=index,
                    case_id=case_id,
                    seed=case.seed,
                    recovery_count=case.recovery_count,
                    scenario=template.name,
                    scenario_fingerprint="",
                    algorithm=algorithm,
                    label=algorithm,
                    status="not_evaluable",
                    makespan_min=None,
                    wall_time_sec=0.0,
                    solver_metrics={},
                    error_type="ScenarioPreflightRejected",
                    error_message=str(exc),
                    case_uid=case.case_uid,
                    split=case.split,
                    scenario_family=case.scenario_family,
                    replicate_index=case.replicate_index,
                ))
            continue
        manifest = scenario_manifest(config)
        case_id = _case_id(index, materialized_seed, case.recovery_count)
        fingerprint = str(manifest["scenario_fingerprint"])
        case_rows.append({
            "case_index": index,
            "case_id": case_id,
            "case_uid": case.case_uid,
            "split": case.split,
            "scenario_family": case.scenario_family,
            "replicate_index": case.replicate_index,
            "requested_seed": case.seed,
            "seed": materialized_seed,
            "scenario_generation_retries": generation_retries,
            "recovery_count": case.recovery_count,
            "requested_initial_count": case.initial_count,
            "requested_launch_count": case.launch_count,
            "scenario": config.name,
            "scenario_fingerprint": fingerprint,
            "actual_recovery_count": len(manifest.get("recovery_aircraft", ())),
            "actual_initial_aircraft_count": len(
                manifest.get("initial_deck_aircraft", ())
            ),
            "actual_launch_aircraft_count": len(
                manifest.get("launch_aircraft_ids", ())
            ),
            "manifest_path": f"scenarios/{case_id}.json",
            "manifest": manifest,
            "recovery_preflight": (
                preflight.as_dict() if preflight is not None else None
            ),
        })
        for algorithm in normalized_algorithms:
            budget = (
                TransitionBudget(max_env_steps)
                if max_env_steps is not None
                else None
            )
            init_started = clock()
            raw_environment = DeckOperationEnv(config, seed=materialized_seed)
            environment = (
                BudgetedEnvironment(raw_environment, budget)
                if budget is not None
                else raw_environment
            )
            environment_init_elapsed = max(0.0, clock() - init_started)
            started = clock()
            try:
                outcome = solvers[algorithm].solve(environment)
                elapsed = max(0.0, clock() - started)
                summary = outcome.summary()
                status = str(summary.get("status", "error"))
                makespan = _finite_number(summary.get("makespan_min"))
                metrics = dict(outcome.metrics)
                if budget is not None:
                    metrics.update(budget.metrics())
                runs.append(EvaluationRun(
                    case_index=index,
                    case_id=case_id,
                    seed=materialized_seed,
                    recovery_count=case.recovery_count,
                    scenario=config.name,
                    scenario_fingerprint=fingerprint,
                    algorithm=outcome.algorithm,
                    label=outcome.label,
                    status=status,
                    makespan_min=makespan,
                    wall_time_sec=elapsed,
                    solver_metrics=metrics,
                    summary=summary,
                    case_uid=case.case_uid,
                    split=case.split,
                    scenario_family=case.scenario_family,
                    replicate_index=case.replicate_index,
                    environment_init_sec=environment_init_elapsed,
                    online_total_wall_time_sec=environment_init_elapsed + elapsed,
                ))
            except Exception as exc:  # noqa: BLE001 - one solver must not erase a suite
                elapsed = max(0.0, clock() - started)
                if fail_fast:
                    raise
                metrics = budget.metrics() if budget is not None else {}
                runs.append(EvaluationRun(
                    case_index=index,
                    case_id=case_id,
                    seed=materialized_seed,
                    recovery_count=case.recovery_count,
                    scenario=config.name,
                    scenario_fingerprint=fingerprint,
                    algorithm=algorithm,
                    label=algorithm,
                    status="error",
                    makespan_min=None,
                    wall_time_sec=elapsed,
                    solver_metrics=metrics,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    case_uid=case.case_uid,
                    split=case.split,
                    scenario_family=case.scenario_family,
                    replicate_index=case.replicate_index,
                    environment_init_sec=environment_init_elapsed,
                    online_total_wall_time_sec=environment_init_elapsed + elapsed,
                ))

    aggregate_rows = _rank_aggregates(normalized_algorithms, runs)
    strata = tuple(
        {
            "recovery_count": recovery_count,
            "case_count": len({
                run.case_id
                for run in runs
                if run.recovery_count == recovery_count
            }),
            "aggregates": _rank_aggregates(
                normalized_algorithms,
                [run for run in runs if run.recovery_count == recovery_count],
            ),
        }
        for recovery_count in sorted(
            {run.recovery_count for run in runs},
            key=lambda value: (-1 if value is None else value),
        )
    )
    pairwise = tuple(
        _pairwise_summary(baseline_algorithm, algorithm, runs)
        for algorithm in normalized_algorithms
        if algorithm != baseline_algorithm
    )
    protocol = {
        "config_source": config_source,
        "template_scenario": template.name,
        "case_manifest_schema_version": 1,
        "split": split,
        "scenario_families": sorted({case.scenario_family for case in cases}),
        "experiment_registry": (
            str(experiment_registry) if experiment_registry is not None else None
        ),
        "paired_scenarios": True,
        "fixed_scenario": fixed_scenario,
        "case_count": len(cases),
        "algorithms": list(normalized_algorithms),
        "baseline_algorithm": baseline_algorithm,
        "solver_options": {
            algorithm: {
                "values": options,
                "sha256": _canonical_hash(options),
                "checkpoint_sha256": _sha256_file(options.get("checkpoint")),
            }
            for algorithm, options in options_by_algorithm.items()
        },
        "config_sha256": _sha256_file(config_source),
        "provenance": dict(provenance or {}),
        "max_env_steps": max_env_steps,
        "scenario_generation_retries": scenario_generation_retries,
        "require_recovery_preflight": require_recovery_preflight,
        "scenario_retry_seed_stride": len(cases),
        "transition_budget_scope": (
            "shared_across_all_explicit_steps_and_forks_within_each_solver_run"
            if max_env_steps is not None
            else None
        ),
        "transition_budget_excludes_internal_candidate_feasibility_probes": True,
        "timed_region": "solver.solve_only",
        "online_total_timed_region": "environment_construction_reset_and_solver.solve",
        "cache_state": "cold_environment_per_run",
        "not_evaluable_runs_excluded_from_wall_time": True,
        "solver_construction_and_checkpoint_loading_timed": False,
        "environment_enforces_legal_action_catalog": True,
        "fail_fast": fail_fast,
    }
    validate_materialized_manifests(
        {split: case_rows},
        allow_duplicate_fingerprints=fixed_scenario and split == "unspecified",
    )
    if experiment_registry is not None:
        register_materialized_manifests(
            experiment_registry,
            {split: case_rows},
            allow_duplicate_fingerprints=fixed_scenario and split == "unspecified",
        )
    return EvaluationReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        protocol=protocol,
        cases=tuple(case_rows),
        runs=tuple(runs),
        aggregates=aggregate_rows,
        stratified_aggregates=strata,
        pairwise_vs_baseline=pairwise,
        ranking=tuple(str(item["algorithm"]) for item in aggregate_rows),
    )


def _format_number(value: Any, digits: int = 4) -> str:
    number = _finite_number(value)
    return "—" if number is None else f"{number:.{digits}f}"


def load_evaluation_report(path: str | Path) -> EvaluationReport:
    """Load raw run artifacts and recompute derived report tables.

    This supports renderer/aggregation upgrades without paying to rerun the
    solvers.  Raw schedules and their original wall-time measurements remain
    authoritative.
    """

    source = Path(path).resolve()
    report_root = source.parent
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("contract") != EVALUATION_CONTRACT:
        raise ValueError(f"unsupported evaluation contract: {payload.get('contract')!r}")
    if int(payload.get("schema_version", -1)) != EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported evaluation schema_version {payload.get('schema_version')!r}"
        )
    protocol = dict(payload["protocol"])
    algorithms = tuple(str(value) for value in protocol["algorithms"])
    cases = tuple(dict(item) for item in payload["cases"])
    runs: list[EvaluationRun] = []
    for item in payload["runs"]:
        schedule_path = item.get("schedule_path")
        summary = None
        if schedule_path:
            schedule_source = (report_root / str(schedule_path)).resolve()
            if not schedule_source.is_relative_to(report_root):
                raise ValueError(
                    f"schedule_path escapes the evaluation directory: {schedule_path!r}"
                )
            summary = json.loads(schedule_source.read_text(encoding="utf-8"))
        runs.append(EvaluationRun(
            case_index=int(item["case_index"]),
            case_id=str(item["case_id"]),
            seed=int(item["seed"]),
            recovery_count=(
                int(item["recovery_count"])
                if item.get("recovery_count") is not None
                else None
            ),
            scenario=str(item["scenario"]),
            scenario_fingerprint=str(item["scenario_fingerprint"]),
            algorithm=str(item["algorithm"]),
            label=str(item["label"]),
            status=str(item["status"]),
            makespan_min=_finite_number(item.get("makespan_min")),
            wall_time_sec=float(item["wall_time_sec"]),
            solver_metrics=dict(item.get("solver_metrics", {})),
            summary=summary,
            error_type=item.get("error_type"),
            error_message=item.get("error_message"),
            case_uid=item.get("case_uid"),
            split=str(item.get("split", "unspecified")),
            scenario_family=str(item.get("scenario_family", "default")),
            replicate_index=int(item.get("replicate_index", 0)),
            environment_init_sec=float(item.get("environment_init_sec", 0.0)),
            online_total_wall_time_sec=float(
                item.get("online_total_wall_time_sec", item["wall_time_sec"])
            ),
        ))
    aggregates = _rank_aggregates(algorithms, runs)
    strata = tuple(
        {
            "recovery_count": recovery_count,
            "case_count": len({
                run.case_id
                for run in runs
                if run.recovery_count == recovery_count
            }),
            "aggregates": _rank_aggregates(
                algorithms,
                [run for run in runs if run.recovery_count == recovery_count],
            ),
        }
        for recovery_count in sorted(
            {run.recovery_count for run in runs},
            key=lambda value: (-1 if value is None else value),
        )
    )
    baseline = str(protocol["baseline_algorithm"])
    pairwise = tuple(
        _pairwise_summary(baseline, algorithm, runs)
        for algorithm in algorithms
        if algorithm != baseline
    )
    return EvaluationReport(
        generated_at_utc=str(payload["generated_at_utc"]),
        protocol=protocol,
        cases=cases,
        runs=tuple(runs),
        aggregates=aggregates,
        stratified_aggregates=strata,
        pairwise_vs_baseline=pairwise,
        ranking=tuple(str(item["algorithm"]) for item in aggregates),
    )


def render_markdown_report(report: EvaluationReport) -> str:
    """Render a compact, review-friendly Chinese baseline report."""

    lines = [
        "# 算法统一评测报告",
        "",
        f"生成时间（UTC）：`{report.generated_at_utc}`",
        "",
        "## 汇总排名",
        "",
        "| 排名 | 算法 | 完成率 | 死锁 | 错误 | 完成样本平均 makespan (min) | 中位数 (min) | 平均耗时 (s) | P95 耗时 (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.aggregates:
        lines.append(
            "| {rank} | {label} (`{algorithm}`) | {completed}/{runs} ({rate:.1%}) | "
            "{deadlocks} | {errors} | {mean} | {median} | {runtime} | {p95} |".format(
                rank=item["rank"],
                label=item["label"],
                algorithm=item["algorithm"],
                completed=item["completed"],
                runs=item["runs"],
                rate=item["completion_rate"],
                deadlocks=item["deadlocks"],
                errors=item["errors"],
                mean=_format_number(item["mean_completed_makespan_min"]),
                median=_format_number(item["median_completed_makespan_min"]),
                runtime=_format_number(item["mean_wall_time_sec"], 3),
                p95=_format_number(item["p95_wall_time_sec"], 3),
            )
        )

    lines.extend([
        "",
        "## 按回收机数量分层",
        "",
        "| 回收机数量 | 分层排名 | 算法 | 完成率 | 平均 makespan (min) | 平均耗时 (s) |",
        "|---:|---:|---|---:|---:|---:|",
    ])
    for stratum in report.stratified_aggregates:
        count_label = (
            "固定场景"
            if stratum["recovery_count"] is None
            else str(stratum["recovery_count"])
        )
        for item in stratum["aggregates"]:
            lines.append(
                "| {count} | {rank} | `{algorithm}` | {completed}/{runs} | {makespan} | {runtime} |".format(
                    count=count_label,
                    rank=item["rank"],
                    algorithm=item["algorithm"],
                    completed=item["completed"],
                    runs=item["runs"],
                    makespan=_format_number(item["mean_completed_makespan_min"]),
                    runtime=_format_number(item["mean_wall_time_sec"], 3),
                )
            )

    baseline = report.protocol["baseline_algorithm"]
    lines.extend([
        "",
        f"## 相对 `{baseline}` 的逐场景配对结果",
        "",
        "| 算法 | 胜 / 平 / 负 | 挽救基线失败 | 退化为失败 | 联合完成时平均 makespan 差值 (min) | 全部场景不劣 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for item in report.pairwise_vs_baseline:
        lines.append(
            "| `{algorithm}` | {wins} / {ties} / {losses} | {rescued} | {regressed} | {delta} | {guard} |".format(
                algorithm=item["algorithm"],
                wins=item["wins"],
                ties=item["ties"],
                losses=item["losses"],
                rescued=item["rescued_baseline_failures"],
                regressed=item["regressed_baseline_successes"],
                delta=_format_number(
                    item["mean_makespan_delta_min_on_joint_completions"]
                ),
                guard="是" if item["not_worse_than_baseline_on_all_cases"] else "否",
            )
        )

    lines.extend([
        "",
        "## 评测口径",
        "",
        f"- 每个算法运行同一组 {report.protocol['case_count']} 个已物化场景；以场景指纹核对配对关系。",
        "- 单场景按“先完成、再最小 makespan”的共享业务比较器判定胜负；双方失败记为同质量，不虚构罚分。",
        "- 汇总排名先比较完成场景数，再比较仅在完成样本上计算的平均 makespan；失败样本不进入 makespan 均值。",
        "- 墙钟耗时只覆盖 `solver.solve`，不含求解器构造与检查点加载；算法专属工作量保留在 JSON/CSV 的 `solver_metrics` 中。",
        "- `evaluation_transition_budget_exhausted_runs` 表示共享环境转移预算；`solver_search_budget_exhausted_runs` 表示 Beam 等算法自身的搜索预算，两者不混为一种终止原因。",
        "- 硬约束由环境合法动作目录执行；报告同时汇总方案中显式为 `false` 的硬约束声明，但该字段不替代独立形式化验证。",
        "",
        "## 可追溯产物",
        "",
        "- `evaluation.json`：完整协议、逐运行记录、汇总和配对结果。",
        "- `runs.csv`：便于统计软件读取的扁平逐运行表。",
        "- `scenarios/`：每个评测场景的版本化清单。",
        "- `schedules/`：每个成功调用的完整求解器输出。",
        "",
    ])
    return "\n".join(lines)


def write_evaluation_artifacts(
    report: EvaluationReport,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write JSON, CSV, Markdown, scenario manifests, and full schedules."""

    root = Path(output_dir)
    scenarios_dir = root / "scenarios"
    schedules_dir = root / "schedules"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    schedules_dir.mkdir(parents=True, exist_ok=True)

    for case in report.cases:
        manifest_path = case.get("manifest_path")
        manifest = case.get("manifest")
        if not manifest_path or not isinstance(manifest, Mapping):
            continue
        path = root / str(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    for run in report.runs:
        if run.summary is None or run.schedule_path is None:
            continue
        path = root / run.schedule_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(run.summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    json_path = root / "evaluation.json"
    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = root / "runs.csv"
    fieldnames = [
        "case_index",
        "case_id",
        "case_uid",
        "split",
        "scenario_family",
        "replicate_index",
        "seed",
        "recovery_count",
        "scenario_fingerprint",
        "algorithm",
        "label",
        "status",
        "success",
        "termination_kind",
        "makespan_min",
        "elapsed_simulation_min",
        "recovery_completed_at_min",
        "relocate_count",
        "movement_distance_m",
        "wall_time_sec",
        "environment_init_sec",
        "online_total_wall_time_sec",
        "budget_exhausted",
        "reported_hard_constraint_failure_count",
        "solver_metrics",
        "schedule_path",
        "error_type",
        "error_message",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for run in report.runs:
            row = run.to_dict()
            writer.writerow({
                "case_index": run.case_index,
                "case_id": run.case_id,
                "case_uid": run.case_uid,
                "split": run.split,
                "scenario_family": run.scenario_family,
                "replicate_index": run.replicate_index,
                "seed": run.seed,
                "recovery_count": run.recovery_count,
                "scenario_fingerprint": run.scenario_fingerprint,
                "algorithm": run.algorithm,
                "label": run.label,
                "status": run.status,
                "success": run.success,
                "termination_kind": run.termination_kind,
                "makespan_min": run.makespan_min,
                "elapsed_simulation_min": run.solution_metrics.get(
                    "elapsed_simulation_min"
                ),
                "recovery_completed_at_min": run.solution_metrics.get(
                    "recovery_completed_at_min"
                ),
                "relocate_count": run.solution_metrics.get("relocate_count"),
                "movement_distance_m": run.solution_metrics.get(
                    "movement_distance_m"
                ),
                "wall_time_sec": row["wall_time_sec"],
                "environment_init_sec": row["environment_init_sec"],
                "online_total_wall_time_sec": row["online_total_wall_time_sec"],
                "budget_exhausted": run.budget_exhausted,
                "reported_hard_constraint_failure_count": len(
                    run.reported_hard_constraint_failures
                ),
                "solver_metrics": json.dumps(
                    dict(run.solver_metrics), ensure_ascii=False, sort_keys=True
                ),
                "schedule_path": run.schedule_path or "",
                "error_type": run.error_type or "",
                "error_message": run.error_message or "",
            })

    markdown_path = root / "report.md"
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    return {
        "json": json_path.resolve(),
        "csv": csv_path.resolve(),
        "markdown": markdown_path.resolve(),
        "scenarios": scenarios_dir.resolve(),
        "schedules": schedules_dir.resolve(),
    }
