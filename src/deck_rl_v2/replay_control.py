"""Read-only consistency control for a saved replay, with no injected event."""
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .layout_contingency import build_contingency_input
from .saved_report import load_saved_report


def read(path):
    return json.loads(path.read_bytes(), parse_float=Decimal)


def number(value):
    return Decimal(str(value))


def audit_control(directory, source_file, at_min):
    directory = Path(directory)
    source_file = Path(source_file)
    now = number(at_min)
    attempt = read(directory/"attempt.json")
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    if digest != attempt["source_sha256"]:
        raise ValueError("source_sha256 mismatch")
    source = read(source_file)
    if any(source.get(k) for k in ("unAaliResID", "unAaliSiteID")):
        raise ValueError("control requires an event-free source")
    report = load_saved_report(directory)
    stem = report.scenario.name
    raw = read(directory/f"{stem}_plan.json")
    summary = read(directory/f"{stem}_summary.json")
    payload = build_contingency_input(report, float(now))
    snap = payload["snapshot"]
    batch, = [b for b in source["batches"] if b["batchID"] == snap["batchID"]]
    layout, = [l for l in batch["layouts"] if l["layoutID"] == snap["layoutID"]]
    jobs = {j["id"]:j for j in source["baseData"]["job"]}
    catalog = {r["id"] for k in ("fixres","moveres") for r in source["baseData"][k]}
    fixed = {r["id"] for r in source["baseData"]["fixres"]}
    expected = {}
    for obj in layout["aircrafts"]:
        row = raw["schedule"][obj["sid"]]
        for t in obj["tasks"]:
            job = t["jobID"]
            if jobs[job]["bifOccupy"]:
                begin, end = row["launch_start_min"], row["launch_end_min"]
            else:
                begin, end = row["task_starts"][job], row["task_ends"][job]
            if t["taskID"] in expected:
                raise ValueError("duplicate original taskID")
            expected[t["taskID"]] = (obj["sid"], job, begin, end)

    issues = []
    def check(rule, correct):
        if not correct:
            issues.append(rule)

    statuses = Counter()
    task_changes = set()
    snapshot_rows = {row["aircraft_id"]:row for row in snap["baselineSchedule"]}
    check("schedule_coverage",set(snapshot_rows)==set(raw["schedule"]))
    object_changes = {key for key,row in raw["schedule"].items()
                      if any(snapshot_rows.get(key,{}).get(field)!=row.get(field)
                             for field in ("slot_id","runway_id","launch_slot_id"))}
    check("object_assignments",not object_changes)
    remaining = []
    positive_delay = Decimal(0)
    tasks_at_resource = defaultdict(list)
    seen = set()
    progress_mismatches = 0
    for obj in snap["aircraft"]:
        for t in obj["tasks"]:
            tid = t["taskID"]
            if tid in seen or tid not in expected:
                issues.append("task_identity")
                continue
            seen.add(tid)
            owner,job,start,end = expected[tid]
            # Replay v1 uses 2 for finished. The exchange uses 3 for finished.
            state = "3" if end <= now else ("1" if start <= now else "0")
            decoded = {"0":"0","1":"1","2":"3"}.get(t["statue"])
            check("status_encoding", decoded == state)
            statuses[state] += 1
            actual_end = number(t["endMin"])
            if (obj["sid"],t["jobID"],number(t["startMin"]),actual_end) != (owner,job,start,end):
                task_changes.add(tid)
            rest = max(Decimal(0),end-max(now,start))
            # Float timestamps are used by the legacy simulator.
            if abs(number(t["TODotime"])-rest) > Decimal("0.0000001"):
                progress_mismatches += 1
            if end > now:
                remaining.append(actual_end)
                positive_delay += max(Decimal(0),actual_end-end)*60
            if state=="1":
                for rid in t["resourceIDs"]:
                    check("resource_catalog", rid in catalog)
                    tasks_at_resource[rid].append(tid)
    check("task_coverage",seen==set(expected))
    check("active_cut",statuses["1"]>0)
    check("remaining_time",progress_mismatches==0)
    resource_rows = {r["id"]:r for r in snap["resources"]}
    check("resource_coverage",len(resource_rows)==len(snap["resources"])==len(catalog)
          and set(resource_rows)==catalog)
    for rid,r in resource_rows.items():
        check("resource_task_ids",sorted(r["taskIDs"])==sorted(tasks_at_resource.get(rid,[])))
        if rid in fixed:
            check("fixed_busy_state",r["state"]==("busy" if tasks_at_resource.get(rid) else "idle"))
    check("exclusive_resource",all(len(ids)==1 for ids in tasks_at_resource.values()))
    # Saved mobile tracks carry actual resource IDs; compare their active owners separately.
    mobile_active = [track for track in raw["mobile_tracks"] if track["startMin"]<=now<track["endMin"]]
    for track in mobile_active:
        r = resource_rows[track["resourceID"]]
        check("mobile_track_owner",r["aircraftID"]==track["aircraftID"])
    current_batch, = [b for b in payload["batches"] if b["batchID"]==batch["batchID"]]
    baseline_next = {l["layoutID"]:l["time"] for l in batch.get("nextLayouts",[])}
    candidate_next = {l["layoutID"]:l["time"] for l in current_batch.get("nextLayouts",[])}
    check("unchanged_next_layouts",baseline_next==candidate_next)
    check("no_event",not payload["unAaliResID"] and not payload["unAaliSiteID"])
    horizon = (max(remaining)-now)*60 if remaining else Decimal(0)
    reference = (summary["plan"]["makespan_min"]-now)*60
    check("remaining_makespan",horizon==reference)
    check("task_plan_unchanged",not task_changes and positive_delay==0)
    return dict(status="pass" if not issues else "fail",scope="archived replay consistency",
                sourceSHA256=digest, atMinute=float(now), replayEndMinute=float(summary["plan"]["makespan_min"]),
                stateCounts=dict(notStarted=statuses["0"],active=statuses["1"],completed=statuses["3"]),
                totalTaskCount=len(expected),remainingTaskCount=len(remaining),
                progressMismatchCount=progress_mismatches,nextLayoutCount=len(baseline_next),
                nextLayoutsExplicit="nextLayouts" in batch,
                occupiedTaskResourceCount=len(tasks_at_resource),activeMobileTrackCount=len(mobile_active),
                resourceEvidence="snapshot task/resource views are reconstructed; mobile tracks are archived",
                fullResourceExecutionCertified=bool(attempt.get("full_basedata_execution_passed")),
                relativeTimeScore=dict(C=len(task_changes)+len(object_changes),D=float(positive_delay),
                                       L=0 if baseline_next==candidate_next else None,H=float(horizon)),
                replayRemainingSeconds=float(reference),integerHRepresentable=horizon==horizon.to_integral_value(),
                absoluteTimeOriginPresent=bool(source.get("sceStartTime")), issues=issues)
