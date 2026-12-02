"""Offline end-to-end demonstration for the two-workstation inspection fixture."""
import argparse
import json
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from audit_candidate import audit_directory, load_json


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / ".bawooha-docs/特情处置/调整后JSON样例"
RUNS = ROOT / ".bawooha-docs/experiments/双工位端到端/artifacts/runs"
CASES = ("repairable", "resource_fault", "missing_snapshot")
OBJECTIVES = (("C", "changedCount"), ("D", "totalDelaySeconds"),
              ("L", "maxNextDelaySeconds"), ("H", "completionSeconds"))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def shift(stamp, minutes):
    seconds = Decimal(str(minutes)) * 60
    if not seconds.is_finite() or seconds < 0 or seconds != seconds.to_integral_value():
        raise ValueError("expected a nonnegative minute value expressible in whole seconds")
    return str(datetime.fromisoformat(stamp) + timedelta(seconds=int(seconds)))


def difference(new, old):
    return int((datetime.fromisoformat(new) - datetime.fromisoformat(old)).total_seconds())


def blocked_result(header, source, snapshot, task):
    segments = deepcopy(snapshot["executionSegments"])
    segments[-1].update(endTime=source["curTime"], eventID=source["eventID"], endReason="resource_fault")
    state = dict(taskID=task["taskID"], statue="2", TODotime=snapshot["TODotime"], executionSegments=segments)
    reason = dict(code="REQUIRED_RESOURCE_UNAVAILABLE", taskIDs=[task["taskID"]],
                  resourceIDs=[task["resourceID"]], effectiveTime=source["curTime"],
                  remainingMinutes=float(snapshot["TODotime"]),
                  message="进行中的必做初检尚有剩余工作量，唯一主资源从特情时刻至期末不可用。")
    return dict(header, status="infeasible", reason=reason,
                executionEvidenceRef="#/evidence/pausedTask", evidence={"pausedTask":state})


def generate(base, source, route, *, transfer_wait_seconds=0, candidate_id="workstation-repair"):
    """Consumes only input values. It has no filesystem or route-result access."""
    header = {key:source[key] for key in ("schemeID","baselineVersion","eventID","curTime","timeZone")}
    if base != source["baseData"] or base["shipType"] != "TEST-FIXTURE":
        raise ValueError("expected the two-workstation test fixture and matching BaseData")
    snap = source.get("evidence", {}).get("snapshot")
    required_snapshot = ("asOf","activeTaskID","statue","layoutID","batchID","sid",
                         "executionSegments","TODotime","actualLayoutStartTime")
    if not isinstance(snap,dict) or any(k not in snap for k in required_snapshot):
        field = "/evidence/snapshot"
        if isinstance(snap,dict):
            field += "/" + next(k for k in required_snapshot if k not in snap)
        return dict(header, status="invalid_input", reason=dict(code="INVALID_FIELD",
                    fieldPath=field, message="缺少特情时刻的执行实况，无法确定剩余工作。"))

    # The agreed fixture is one inspection, one transfer, then one reinspection.
    plan = deepcopy(source)
    batch, = plan["batches"]
    first, = batch["layouts"]
    second, = batch["nextLayouts"]
    work, = first["aircrafts"]
    follow, = second["aircrafts"]
    check, move = work["tasks"]
    finish, = follow["tasks"]
    tasks = (check, move, finish)
    if ([t["taskType"] for t in tasks] != ["初检","工位间移动","复检"]
            or move["trigger"] != [check["taskID"]] or finish["trigger"] != [move["taskID"]]
            or [t["statue"] for t in tasks] != ["1","0","0"]):
        raise ValueError("expected the inspection fixture's three-task chain")
    if (snap["asOf"] != source["curTime"] or snap["activeTaskID"] != check["taskID"]
            or snap["statue"] != "1" or snap["layoutID"] != first["layoutID"]
            or snap["batchID"] != batch["batchID"] or snap["sid"] != work["sid"]
            or snap["executionSegments"] != check["executionSegments"]
            or len(snap["executionSegments"]) != 1 or "endTime" in snap["executionSegments"][0]
            or snap["executionSegments"][0]["resourceID"] != check["resourceID"]
            or snap["TODotime"] != check["TODotime"]):
        return dict(header, status="invalid_input", reason=dict(code="INVALID_FIELD",
                    fieldPath="/evidence/snapshot", message="执行快照与进行中的初检记录不一致。"))
    if check["resourceID"] in source["unAaliResID"] and Decimal(snap["TODotime"]) > 0:
        return blocked_result(header,source,snap,check)

    before = deepcopy(tasks)
    old_next = second["time"]
    first["time"] = snap["actualLayoutStartTime"]
    check["startTime"] = snap["executionSegments"][0]["startTime"]
    check["endTime"] = shift(source["curTime"], snap["TODotime"])
    templates = {job["id"]:job for job in base["job"]}
    if type(transfer_wait_seconds) is not int or transfer_wait_seconds < 0:
        raise ValueError("transfer_wait_seconds must be a nonnegative integer")
    ready = datetime.fromisoformat(max(check["endTime"], move["startTime"]))
    move["startTime"] = str(ready + timedelta(seconds=transfer_wait_seconds))
    move["endTime"] = shift(move["startTime"], templates[move["jobTemplateID"]]["mtime"])
    second["time"] = max(old_next, finish["startTime"], move["endTime"],
                         shift(first["time"], source["timeIntervalLayout"]))
    finish["startTime"] = second["time"]
    finish["endTime"] = shift(second["time"], templates[finish["jobTemplateID"]]["mtime"])

    changes, delays = [], []
    for old, new in zip(before, tasks):
        fields = [key for key in ("startTime","endTime") if new[key] != old[key]]
        if fields:
            changes.append(dict(taskID=new["taskID"],fields=fields))
        delays.append(dict(taskID=new["taskID"],baselineEnd=old["endTime"],revisedEnd=new["endTime"],
                           delaySeconds=max(0,difference(new["endTime"],old["endTime"]))))
    late = difference(second["time"],old_next)
    detail = dict(baselineVersion=source["baselineVersion"], candidateID=candidate_id,
                  changedObjects=changes, taskDelays=delays, filledFields=[], lastTaskID=finish["taskID"],
                  nextLayoutDelays=[dict(layoutID=second["layoutID"],baselineStart=old_next,
                                         revisedStart=second["time"],delaySeconds=late)])
    plan.update(status="feasible", selectedRoutes=[{key:route[key] for key in ("movementID","requestID")}],
                scoreDetailRef="#/evidence/scoreDetail", evidence=dict(scoreDetail=detail),
                score=dict(changedCount=len(changes),totalDelaySeconds=sum(d["delaySeconds"] for d in delays),
                           maxNextDelaySeconds=late,completionSeconds=difference(finish["endTime"],source["curTime"])))
    return plan


def run_cases(inputs, runs_dir):
    runs_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-",dir=runs_dir))
    results = {}
    for case in CASES:
        folder = run/case
        folder.mkdir()
        for name in ("BaseData.json","route_input.json"):
            shutil.copyfile(inputs/name,folder/name)
        source = load_json(inputs/"layout-input.json")
        if case == "resource_fault":
            segment = source["evidence"]["snapshot"]["executionSegments"][-1]
            source["unAaliResID"] = [segment["resourceID"]]
        elif case == "missing_snapshot":
            del source["evidence"]["snapshot"]
        save(folder/"layout-input.json", source)
        result = generate(load_json(folder/"BaseData.json"), load_json(folder/"layout-input.json"),
                          load_json(folder/"route_input.json"))
        save(folder/"layout-output.json",result)
        # The recorded movement is evidence for the auditor, independent of generation.
        shutil.copyfile(inputs/"route_output.json",folder/"route_output.json")
        audit = audit_directory(folder)
        save(folder/"audit.json",audit)
        results[case] = dict(status=result["status"],audit=audit["status"],score=audit["computedScore"])
    return {"directory":str(run.resolve()), "cases":results}


def rank_audited(audits):
    """Compare only independently verified scores from this fixture run."""
    rows = []
    excluded = []
    for name, audit in audits.items():
        if audit["status"] != "pass" or audit["scoreCheck"] != "verified" or audit["computedScore"] is None:
            excluded.append(name)
            continue
        values = [audit["computedScore"][field] for _, field in OBJECTIVES]
        rows.append({"candidateID": name, "values": values})
    rows.sort(key=lambda row: row["values"])
    previous = None
    for index, row in enumerate(rows, 1):
        if previous is None or previous["values"] != row["values"]:
            row["rank"] = index
        else:
            row["rank"] = previous["rank"]
        previous = row
    winners = [row["candidateID"] for row in rows if row["rank"] == 1]
    deciding = None
    runner = next((row for row in rows if row["rank"] > 1), None)
    if runner:
        best = rows[0]["values"]
        for i, (symbol, field) in enumerate(OBJECTIVES):
            if best[i] != runner["values"][i]:
                deciding = dict(metric=symbol, field=field, firstValue=best[i],
                                comparedWith=runner["candidateID"], otherValue=runner["values"][i])
                break
    return dict(objectives=[symbol for symbol, _ in OBJECTIVES], candidates=rows,
                winners=winners, firstDifference=deciding, excluded=excluded)


def run_ranking(inputs, runs_dir):
    runs_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="ranking-", dir=runs_dir))
    # Read one baseline and one static scene for both schedules.
    filenames = ("BaseData.json", "layout-input.json", "route_input.json", "route_output.json")
    common = {filename: load_json(inputs/filename) for filename in filenames}
    audits = {}
    for name, wait in (("direct", 0), ("wait-5s", 5)):
        folder = run/name
        folder.mkdir()
        for filename, value in common.items():
            save(folder/filename, value)
        candidate = generate(common["BaseData.json"], common["layout-input.json"], common["route_input.json"],
                             transfer_wait_seconds=wait, candidate_id=name)
        save(folder/"layout-output.json", candidate)
        audits[name] = audit_directory(folder)
        save(folder/"audit.json", audits[name])
    ranking = rank_audited(audits)
    ranking["baselineVersion"] = common["layout-input.json"]["baselineVersion"]
    save(run/"ranking.json", ranking)
    return {"directory": str(run.resolve()), "ranking": ranking}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=SAMPLES)
    parser.add_argument("--runs-dir",type=Path,default=RUNS)
    parser.add_argument("--rank", action="store_true", help="audit and rank two workstation transfer times")
    args = parser.parse_args()
    if args.rank:
        report = run_ranking(args.inputs, args.runs_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(len(report["ranking"]["candidates"]) < 2)
    report = run_cases(args.inputs,args.runs_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    expected = dict(zip(CASES, ("feasible","infeasible","invalid_input")))
    return int(any(v["status"] != expected[k] or v["audit"] != "pass" for k,v in report["cases"].items()))


if __name__ == "__main__":
    raise SystemExit(main())
