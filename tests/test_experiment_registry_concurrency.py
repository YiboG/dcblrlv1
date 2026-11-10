from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event, Thread
import time

import pytest

from deck_rl.experiment import _registry_lock, register_materialized_manifests
from deck_rl.evaluation import evaluate_algorithms
from deck_rl.config import load_scenario
from deck_rl.ppo import EvaluationCase
from deck_rl.solver import SolverOutcome, SolverRegistry


def _row(index: int):
    case = EvaluationCase(
        seed=1000 + index,
        recovery_count=3,
        split="train",
        scenario_family="concurrency",
        replicate_index=index,
    )
    return {
        "case_uid": case.case_uid,
        "split": case.split,
        "scenario_family": case.scenario_family,
        "replicate_index": case.replicate_index,
        "requested_seed": case.seed,
        "seed": 2000 + index,
        "recovery_count": 3,
        "requested_initial_count": None,
        "requested_launch_count": None,
        "scenario_fingerprint": f"fingerprint-{index}",
    }


def test_concurrent_unique_registrations_are_not_lost(tmp_path) -> None:
    registry = tmp_path / "registry.json"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(
            lambda index: register_materialized_manifests(
                registry,
                {"train": [_row(index)]},
            ),
            range(16),
        ))

    payload = json.loads(registry.read_text(encoding="utf-8"))
    assert len(payload["cases"]) == 16
    assert len({row["case_uid"] for row in payload["cases"]}) == 16


def test_concurrent_duplicate_registration_has_one_winner(tmp_path) -> None:
    registry = tmp_path / "registry.json"
    errors = []

    def register_duplicate():
        try:
            register_materialized_manifests(registry, {"train": [_row(0)]})
        except ValueError as exc:
            errors.append(str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: register_duplicate(), range(2)))

    assert len(errors) == 1
    assert "collision" in errors[0]
    payload = json.loads(registry.read_text(encoding="utf-8"))
    assert len(payload["cases"]) == 1


def test_concurrent_evaluations_serialize_solver_execution(tmp_path) -> None:
    registry_path = tmp_path / "evaluation-registry.json"
    first_solver_entered = Event()
    allow_solver_finish = Event()
    solver_calls = []

    class CountingSolver:
        def solve(self, environment):
            solver_calls.append(environment)
            first_solver_entered.set()
            assert allow_solver_finish.wait(timeout=5)
            summary = environment.summary()
            summary["status"] = "complete"
            summary["makespan_min"] = 1.0
            return SolverOutcome(summary, "counting", "Counting", {})

    registry = SolverRegistry()
    registry.register("counting", lambda options: CountingSolver())
    template = load_scenario("configs/ford_one_stop.yaml")

    def run(split, seed):
        evaluate_algorithms(
            template,
            (EvaluationCase(seed, 3, split=split, scenario_family="race"),),
            ("counting",),
            registry=registry,
            baseline_algorithm="counting",
            experiment_registry=registry_path,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(run, "train", 991300),
            pool.submit(run, "test", 991301),
        ]
        assert first_solver_entered.wait(timeout=2)
        assert len(solver_calls) == 1
        allow_solver_finish.set()
        for future in futures:
            future.result()

    assert len(solver_calls) == 2


def test_registry_lock_waits_beyond_windows_retry_limit(tmp_path) -> None:
    registry = tmp_path / "registry.json"
    first_acquired = Event()

    def hold_lock():
        with _registry_lock(registry):
            first_acquired.set()
            time.sleep(11.0)

    holder = Thread(target=hold_lock)
    holder.start()
    assert first_acquired.wait(timeout=2)
    started = time.monotonic()
    with _registry_lock(registry):
        pass
    elapsed = time.monotonic() - started
    holder.join()

    assert elapsed >= 10.0
