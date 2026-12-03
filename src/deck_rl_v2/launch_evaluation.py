"""Offline comparison of supplied launch-start records on a single baseline clock."""
from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from workstation_exchange.audit import parse_json

from .launch_evidence import LaunchStart, parse_plan, parse_start


Starts = dict[tuple[str, str], LaunchStart]
EXIT_CODE = {"satisfied": 0, "violated": 1, "insufficient_evidence": 2}


def _candidate_starts(payload: object) -> Starts:
    if not isinstance(payload, dict) or "launch_starts" not in payload:
        return parse_plan(payload)
    if set(payload) != {"launch_starts"} or not isinstance(payload["launch_starts"], list):
        raise ValueError("expected a launch_starts list or a full original-interface plan")
    starts = {}
    for index, row in enumerate(payload["launch_starts"]):
        location = f"launch_starts[{index}]"
        if not isinstance(row, dict) or set(row) != {"aircraft_id", "launch_instance_id", "start_time"}:
            raise ValueError(f"{location}: expected aircraft_id, launch_instance_id, start_time")
        key = row["aircraft_id"], row["launch_instance_id"]
        if not all(isinstance(value, str) and value.strip() for value in key):
            raise ValueError(f"{location}: missing aircraft or launch instance identity")
        if key in starts:
            raise ValueError(f"{location}: duplicate identity {key!r}")
        try:
            starts[key] = LaunchStart(parse_start(row["start_time"]), None)
        except ValueError as exc:
            raise ValueError(f"{location}.start_time: {exc}") from exc
    return starts


def _evaluate(baseline: Starts, candidate: Starts, cut: datetime) -> dict:
    rows = []
    issues = []
    advances = []
    status = "satisfied"
    # Include both sets so missing or extraneous evidence cannot shrink the denominator.
    for aircraft, instance in sorted(baseline.keys() | candidate.keys()):
        key = aircraft, instance
        source, supplied = baseline.get(key), candidate.get(key)
        before = source.time if source else None
        after = supplied.time if supplied else None
        phase, advance, meets = None, None, None
        if before is not None:
            phase = "frozen" if before < cut else "pending"
        if source is None or supplied is None:
            result = "unexpected_instance" if before is None else "missing_instance"
        elif supplied.template_id is not None and supplied.template_id != source.template_id:
            result = "conflicting_template"
        elif phase == "frozen":
            result = "frozen_unchanged" if before == after else "frozen_changed"
        else:
            meets = after <= before
            if after < cut:
                result = "moved_before_cut"
            elif not meets:
                result = "late"
            else:
                # Integer division of timedeltas is exact at the input clock's precision.
                advance = (before - after) // timedelta(microseconds=1)
                advances.append(advance)
                result = "on_time" if advance == 0 else "early"
        if result in {"frozen_changed", "moved_before_cut", "late"}:
            status = "violated"
        elif result in {"missing_instance", "unexpected_instance", "conflicting_template"} and status == "satisfied":
            status = "insufficient_evidence"
        if result not in {"frozen_unchanged", "on_time", "early"}:
            issues.append(f"{aircraft}/{instance}: {result}")
        rows.append({
            "aircraft_id": aircraft, "launch_instance_id": instance, "phase": phase,
            "task_template_id": source.template_id if source else None,
            "baseline_start": before.isoformat(" ") if before is not None else None,
            "candidate_start": after.isoformat(" ") if after is not None else None,
            "upper_bound_met": meets, "advance_us": advance, "result": result,
        })
    metrics = None
    if status == "satisfied":
        metrics = {"max_advance_us": max(advances, default=0), "total_advance_us": sum(advances)}
    return {"status": status, "metrics": metrics, "rows": rows, "issues": issues}


def _insufficient(issue: str) -> dict:
    return {"status": "insufficient_evidence", "metrics": None, "rows": [], "issues": [issue]}


def _candidate_file(path: str | Path, baseline: Starts, cut: datetime) -> dict:
    digest = None
    try:
        data = Path(path).read_bytes()
        digest = sha256(data).hexdigest()
        starts = _candidate_starts(parse_json(data))
        result = _evaluate(baseline, starts, cut)
    except (OSError, ValueError) as exc:
        # Keep the known baseline evidence even if the candidate cannot be decoded.
        result = _evaluate(baseline, {}, cut)
        result.update(status="insufficient_evidence", metrics=None, issues=[f"candidate: {exc}"])
        for row in result["rows"]:
            row["result"] = "unassessed"
    return {**result, "candidate_sha256": digest}


def _score(report: dict) -> tuple[int, int]:
    metrics = report["metrics"]
    return metrics["max_advance_us"], metrics["total_advance_us"]


def evaluate_files(baseline: str | Path, candidate: str | Path, cut: str,
                   compare: str | Path | None = None) -> tuple[dict, int]:
    """Check one or two complete submissions against the same saved task instances.

    The compact candidate form lists aircraft_id, launch_instance_id (source taskID)
    and absolute start_time for every original launch, including frozen history.
    """
    context = {"scope": "recorded_launch_start_times_only", "cut": cut, "baseline_sha256": None}
    try:
        data = Path(baseline).read_bytes()
        context["baseline_sha256"] = sha256(data).hexdigest()
        original = parse_plan(parse_json(data))
        boundary = parse_start(cut)
    except (OSError, ValueError) as exc:
        report = {**context, **_insufficient(f"baseline or cut: {exc}")}
        if compare is not None:
            report["comparison"] = "not_comparable"
        return report, 2

    report = {**context, **_candidate_file(candidate, original, boundary)}
    code = EXIT_CODE[report["status"]]
    if compare is not None:
        other = _candidate_file(compare, original, boundary)
        report["other"] = other
        code = max(code, EXIT_CODE[other["status"]])
        report["comparison"] = "not_comparable"
        if code == 0:
            first, second = _score(report), _score(other)
            if first == second:
                report["comparison"] = "tie"
            else:
                report["comparison"] = "first" if first < second else "second"
    return report, code
