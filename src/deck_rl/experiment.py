"""Validation contracts for formal experiment case and manifest collections."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

from .ppo import EvaluationCase


FORMAL_SPLITS = frozenset({"train", "validation", "test", "lockbox"})
SUPPORTED_SPLITS = FORMAL_SPLITS | {"unspecified"}


def _requested_key(case: EvaluationCase) -> tuple[object, ...]:
    return (
        case.scenario_family,
        case.seed,
        case.recovery_count,
        case.initial_count,
        case.launch_count,
    )


def validate_case_collections(
    collections: Mapping[str, Sequence[EvaluationCase]],
    *,
    fixed_scenario: bool = False,
) -> None:
    """Reject split mismatches and requested scenario reuse across collections."""

    seen_uids: set[str] = set()
    seen_requested: set[tuple[object, ...]] = set()
    for split, raw_cases in collections.items():
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"unsupported split: {split!r}")
        cases = tuple(raw_cases)
        if not cases:
            raise ValueError(f"case collection cannot be empty: {split}")
        if fixed_scenario and split != "unspecified" and len(cases) > 1:
            raise ValueError(
                "fixed scenario cannot provide independent formal evaluation cases"
            )
        for case in cases:
            if case.split != split:
                raise ValueError(
                    f"case split {case.split!r} does not match collection split {split!r}"
                )
            if case.case_uid in seen_uids:
                raise ValueError(f"case_uid collision: {case.case_uid}")
            seen_uids.add(case.case_uid)
            key = _requested_key(case)
            if key in seen_requested:
                raise ValueError(f"requested scenario collision: {key}")
            seen_requested.add(key)


def validate_materialized_manifests(
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allow_duplicate_fingerprints: bool = False,
) -> None:
    """Reject actual seed or resolved-fingerprint reuse across split manifests."""

    seen_uids: set[str] = set()
    seen_seeds: set[tuple[object, ...]] = set()
    seen_fingerprints: dict[str, set[str]] = {}
    for split, raw_rows in manifests.items():
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"unsupported split: {split!r}")
        rows = tuple(raw_rows)
        if not rows:
            raise ValueError(f"manifest collection cannot be empty: {split}")
        for row in rows:
            if row.get("split") != split:
                raise ValueError(
                    f"manifest split {row.get('split')!r} does not match collection split {split!r}"
                )
            uid = str(row["case_uid"])
            if uid in seen_uids:
                raise ValueError(f"case_uid collision: {uid}")
            seen_uids.add(uid)
            family = str(row["scenario_family"])
            seed = row.get("seed")
            if seed is not None:
                seed_key = (
                    family,
                    seed,
                    row.get("recovery_count"),
                    row.get("requested_initial_count"),
                    row.get("requested_launch_count"),
                )
                if seed_key in seen_seeds:
                    raise ValueError(f"materialized seed collision: {seed_key}")
                seen_seeds.add(seed_key)
            fingerprint = row.get("scenario_fingerprint")
            if fingerprint:
                fingerprint_key = str(fingerprint)
                existing_splits = seen_fingerprints.get(fingerprint_key, set())
                legacy_duplicate = (
                    allow_duplicate_fingerprints
                    and split == "unspecified"
                    and existing_splits <= {"unspecified"}
                )
                if existing_splits and not legacy_duplicate:
                    raise ValueError(
                        f"scenario fingerprint collision: {fingerprint_key}"
                    )
                existing_splits.add(split)
                seen_fingerprints[fingerprint_key] = existing_splits


REGISTRY_CONTRACT = "deck-ops/experiment-registry"
REGISTRY_SCHEMA_VERSION = 1


_registry_state = threading.local()


@contextmanager
def _registry_lock(path: str | Path):
    key = str(Path(path).resolve())
    handles = getattr(_registry_state, "handles", {})
    depths = getattr(_registry_state, "depths", {})
    if key in handles:
        depths[key] += 1
        try:
            yield
        finally:
            depths[key] -= 1
        return

    lock_path = Path(path).with_suffix(Path(path).suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.25)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    handles[key] = handle
    depths[key] = 1
    _registry_state.handles = handles
    _registry_state.depths = depths
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
        del handles[key]
        del depths[key]


def serialize_experiment_execution(function):
    """Serialize preflight, execution and registration for one formal registry."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        registry = kwargs.get("experiment_registry")
        if registry is None and args:
            registry = getattr(args[0], "experiment_registry", None)
        if registry is None:
            return function(*args, **kwargs)
        with _registry_lock(registry):
            return function(*args, **kwargs)

    return wrapper


def _read_registry(path: str | Path) -> list[Mapping[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("contract") != REGISTRY_CONTRACT:
        raise ValueError(f"unsupported experiment registry: {source}")
    if int(payload.get("schema_version", -1)) != REGISTRY_SCHEMA_VERSION:
        raise ValueError(f"unsupported experiment registry version: {source}")
    rows = payload.get("cases")
    if not isinstance(rows, list):
        raise ValueError(f"experiment registry cases must be a list: {source}")
    return rows


def _case_from_row(row: Mapping[str, Any]) -> EvaluationCase:
    return EvaluationCase(
        seed=int(row["requested_seed"]),
        recovery_count=row.get("recovery_count"),
        initial_count=row.get("requested_initial_count"),
        launch_count=row.get("requested_launch_count"),
        split=str(row["split"]),
        scenario_family=str(row["scenario_family"]),
        replicate_index=int(row.get("replicate_index", 0)),
    )


def validate_registry_case_collections(
    path: str | Path,
    new_collections: Mapping[str, Sequence[EvaluationCase]],
) -> None:
    """Check the complete new split batch against all registered requests."""

    collections: dict[str, list[EvaluationCase]] = {}
    with _registry_lock(path):
        existing = _read_registry(path)
    for row in existing:
        case = _case_from_row(row)
        collections.setdefault(case.split, []).append(case)
    for split, cases in new_collections.items():
        collections.setdefault(split, []).extend(cases)
    validate_case_collections(collections)


def validate_registry_case_requests(
    path: str | Path,
    cases: Sequence[EvaluationCase],
    split: str,
) -> None:
    """Check new cases against all previously registered requested scenarios."""

    validate_registry_case_collections(path, {split: cases})


def _validate_manifest_delta(
    existing: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allow_duplicate_fingerprints: bool,
) -> None:
    """Validate new rows against history without rejudging historical rows."""

    validate_materialized_manifests(
        manifests,
        allow_duplicate_fingerprints=allow_duplicate_fingerprints,
    )
    existing_uids = {str(row["case_uid"]) for row in existing}
    existing_seeds = {
        (
            str(row["scenario_family"]),
            row.get("seed"),
            row.get("recovery_count"),
            row.get("requested_initial_count"),
            row.get("requested_launch_count"),
        )
        for row in existing
        if row.get("seed") is not None
    }
    existing_fingerprints: dict[str, set[str]] = {}
    for row in existing:
        fingerprint = row.get("scenario_fingerprint")
        if fingerprint:
            existing_fingerprints.setdefault(str(fingerprint), set()).add(str(row["split"]))

    for split, rows in manifests.items():
        for row in rows:
            uid = str(row["case_uid"])
            if uid in existing_uids:
                raise ValueError(f"case_uid collision: {uid}")
            if row.get("seed") is not None:
                seed_key = (
                    str(row["scenario_family"]),
                    row.get("seed"),
                    row.get("recovery_count"),
                    row.get("requested_initial_count"),
                    row.get("requested_launch_count"),
                )
                if seed_key in existing_seeds:
                    raise ValueError(f"materialized seed collision: {seed_key}")
            fingerprint = row.get("scenario_fingerprint")
            if fingerprint:
                fingerprint_key = str(fingerprint)
                previous_splits = existing_fingerprints.get(fingerprint_key, set())
                legacy_duplicate = (
                    allow_duplicate_fingerprints
                    and split == "unspecified"
                    and previous_splits <= {"unspecified"}
                )
                if previous_splits and not legacy_duplicate:
                    raise ValueError(
                        f"scenario fingerprint collision: {fingerprint_key}"
                    )


def validate_registry_materialized_candidates(
    path: str | Path,
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allow_duplicate_fingerprints: bool = False,
) -> None:
    """Validate new materialized cases against the registry without writing it."""

    with _registry_lock(path):
        existing = _read_registry(path)
        _validate_manifest_delta(
            existing,
            manifests,
            allow_duplicate_fingerprints=allow_duplicate_fingerprints,
        )


def register_materialized_manifests(
    path: str | Path,
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allow_duplicate_fingerprints: bool = False,
) -> None:
    """Atomically append non-conflicting cases under a cross-process file lock."""

    destination = Path(path)
    with _registry_lock(destination):
        existing = _read_registry(destination)
        validate_registry_case_collections(
            destination,
            {
                split: [_case_from_row(row) for row in rows]
                for split, rows in manifests.items()
            },
        )
        _validate_manifest_delta(
            existing,
            manifests,
            allow_duplicate_fingerprints=allow_duplicate_fingerprints,
        )
        merged = existing + [row for rows in manifests.values() for row in rows]
        payload = {
            "contract": REGISTRY_CONTRACT,
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "cases": merged,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                json.dump(payload, temporary, ensure_ascii=False, indent=2)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, destination)
        finally:
            if temporary_name is not None and os.path.exists(temporary_name):
                os.unlink(temporary_name)
