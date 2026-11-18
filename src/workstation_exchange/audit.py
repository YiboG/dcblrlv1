"""Read-only, offline audit of a five-file candidate exchange. Python 3.10+."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path


FILES = ("BaseData.json", "layout-input.json", "layout-output.json",
         "route_input.json", "route_output.json")
ABSENT = {"missing": True}


class StopCheck(Exception):
    pass


REPLAY_CLOCK = {"origin":"replay start", "unit":"us"}
MICROS = 1_000_000


def timestamp(value):
    if type(value) is int and value >= 0:
        return timedelta(microseconds=value)
    if not isinstance(value,str) or not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d{1,6})?",value):
        raise ValueError(f"invalid exchange timestamp: {value!r}")
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f" if "." in value else "%Y-%m-%d %H:%M:%S")


def seconds(end, start):
    delta = timestamp(end) - timestamp(start)
    return Decimal((delta.days * 86400 + delta.seconds) * MICROS + delta.microseconds) / MICROS


def duration(value):
    result = Decimal(str(value)) * 60
    micros = result * MICROS
    if not result.is_finite() or result < 0 or micros != micros.to_integral_value():
        raise ValueError(f"invalid microsecond precision in minute duration: {value!r}")
    return result


def json_numbers(value):
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        number = float(value)
        if Decimal(str(number)) != value:
            raise ValueError("score outside lossless JSON number range")
        return number
    if isinstance(value,dict):
        return {k:json_numbers(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_numbers(v) for v in value]
    return value


TIME_KEYS = frozenset(("curTime","sceStartTime","sceEndTime","startTime","endTime",
                       "takeoffTime","landingTime","asOf","effectiveTime","actualLayoutStartTime",
                       "baselineStart","revisedStart","baselineEnd","revisedEnd"))


def normalize_times(value, relative, parent=""):
    """Normalize equivalent absolute fractions before sorting and equality checks."""
    if isinstance(value,list):
        for row in value:
            normalize_times(row,relative,parent)
    if not isinstance(value,dict):
        return
    for key,item in value.items():
        is_stamp = (key in TIME_KEYS or (key=="time" and "layoutID" in value)
                    or (key in ("start","end") and parent=="vusableTimeIntervals"))
        if is_stamp and item not in (None,""):
            if (type(item) is int)!=relative:
                raise ValueError(f"{key}: mixed clock representations")
            normalized = timestamp(item)
            if not relative:
                value[key] = str(normalized)
        elif key!="baseData":
            normalize_times(item,relative,key)


def load_json(path):
    return parse_json(path.read_bytes())


def parse_json(data):
    def pairs(entries):
        obj = dict(entries)
        if len(obj) != len(entries):
            raise ValueError("duplicate JSON key")
        return obj

    def invalid(token):
        raise ValueError(f"invalid JSON number: {token}")

    return json.loads(data.decode("utf-8-sig"),
                      object_pairs_hook=pairs, parse_constant=invalid)


class Audit:
    def __init__(self, folder=None):
        self.folder = folder
        self.issues = []
        self.score = None
        self.score_checked = False
        self.blocker = None
        self.context = ""

    def check(self, rule, field, expected, actual, kind="violation"):
        expected, actual = json_numbers(expected), json_numbers(actual)
        if type(expected) in (int,float) and type(actual) in (int,float) and expected == actual:
            return True
        if expected != actual or type(expected) is not type(actual):
            self.issues.append(dict(rule=rule, field=field, expected=expected,
                                    actual=actual, kind=kind))
            return False
        return True

    def need(self, rule, field, expected, actual, kind="insufficient_evidence"):
        if not self.check(rule, field, expected, actual, kind):
            raise StopCheck()

    def resolve(self, ref, inline, default_file, path):
        self.context = path
        filename, sep, pointer = ref.partition("#")
        if not sep or (pointer and not pointer.startswith("/")):
            self.need("reference_format",path,"file#/pointer",ref,"violation")
        value = inline
        if filename and filename != default_file:
            if Path(filename).anchor or ":" in filename or filename.startswith(("/", "\\")):
                self.need("evidence_scope",path,"relative file inside exchange",filename,"violation")
            target = (self.folder / filename).resolve()
            if self.folder.resolve() not in target.parents or Path(filename).is_absolute():
                self.need("evidence_scope",path,"relative file inside exchange",filename,"violation")
            digest = self.digests.get(filename)
            self.need("evidence_digest_required",path,True,bool(digest))
            self.need("external_file_required",path,{"availableFile":filename},
                      {"availableFile":filename} if target.is_file() else ABSENT)
            data = target.read_bytes()
            self.need("evidence_digest",path,digest,hashlib.sha256(data).hexdigest(),"violation")
            value = parse_json(data)
            normalize_times(value,self.relative)
        for part in pointer.split("/")[1:]:
            key = part.replace("~1","/").replace("~0","~")
            value = value[int(key)] if isinstance(value,list) and key.isdecimal() else value[key]
        return value

    def index(self, rows, key, path):
        items = {}
        for i, row in enumerate(rows):
            ident = row[key]
            if not self.check("unique_id", f"{path}/{i}/{key}", False, ident in items):
                raise StopCheck()
            items[ident] = row
        return items

    def match(self, rule, path, old, new, skip=()):
        for k in sorted((old.keys() | new.keys()) - set(skip)):
            self.check(rule, f"{path}/{k}", old.get(k, ABSENT), new.get(k, ABSENT))

    def tree(self, doc, prefix):
        records = {"layout": {}, "object": {}, "task": {}}
        def put(group, key, row, owner, path):
            self.need("unique_id", path, False, key in records[group], "violation")
            records[group][key] = row, owner, path
        self.index(doc["batches"], "batchID", prefix + "/batches")
        for bi, batch in enumerate(doc["batches"]):
            for section in ("layouts", "nextLayouts"):
                for i, lay in enumerate(batch[section]):
                    lp = f"{prefix}/batches/{bi}/{section}/{i}"
                    lid = lay["layoutID"]
                    put("layout", lid, lay, (batch["batchID"], section), lp)
                    for j, obj in enumerate(lay["aircrafts"]):
                        owner = (lid, obj["sid"])
                        op = f"{lp}/aircrafts/{j}"
                        put("object", owner, obj, lid, op)
                        for k, task in enumerate(obj["tasks"]):
                            put("task", task["taskID"], task, owner, f"{op}/tasks/{k}")
        return records

    def run(self, base, original, plan, request, response):
        self.context = FILES[1]
        self.plan = plan
        self.relative = original.get("timeReference") == REPLAY_CLOCK
        self.digests = original.get("evidenceDigests",{})
        src = self.tree(original, FILES[1])
        now = original["curTime"]
        relative = original.get("timeReference") == REPLAY_CLOCK
        self.need("clock_representation",FILES[1]+"/curTime",relative,type(now) is int)
        self.check("clock_agreement",FILES[2]+"/timeReference",
                   original.get("timeReference"),plan.get("timeReference"))
        timestamp(now)
        verdict = plan.get("status")
        if verdict in ("infeasible","invalid_input"):
            fields = ["schemeID","baselineVersion","curTime","eventID"]
            if not self.relative:
                fields.append("timeZone")
            for field in fields:
                self.check("decision_context", FILES[2]+"/"+field, original[field], plan.get(field,ABSENT))
            for field in ("score","scoreDetailRef","batches","selectedRoutes"):
                self.check("failure_envelope", FILES[2]+"/"+field, False, field in plan)
            self.check("base_copy", FILES[1]+"/baseData",base,original["baseData"])
            message = plan.get("reason",{}).get("message")
            self.check("reason_message", FILES[2]+"/reason/message", True,
                       isinstance(message,str) and bool(message.strip()))
        if verdict == "invalid_input":
            reason = plan.get("reason",{})
            self.check("input_reason", FILES[2]+"/reason/code","INVALID_FIELD",reason.get("code"))
            snap = original.get("evidence",{}).get("snapshot")
            if original.get("snapshotRef") not in (None,"layout-input.json#/evidence/snapshot"):
                snap = self.resolve(original["snapshotRef"],original,FILES[1],FILES[1]+"/snapshotRef")
            pointer = reason.get("fieldPath")
            if isinstance(pointer,str) and pointer.startswith("/evidence/snapshot/"):
                key = pointer[len("/evidence/snapshot/"):]
                expected_keys = {"asOf","activeTaskID","statue","layoutID","batchID","sid",
                                 "executionSegments","TODotime","actualLayoutStartTime"}
                self.check("required_snapshot_field",FILES[2]+"/reason/fieldPath",True,key in expected_keys)
                self.check("missing_snapshot_field",FILES[1]+pointer,True,isinstance(snap,dict) and key not in snap)
                return
            self.check("input_location", FILES[2]+"/reason/fieldPath","/evidence/snapshot",pointer)
            invalid = not isinstance(snap,dict)
            if not invalid:
                row = src["task"].get(snap.get("activeTaskID"))
                segments = snap.get("executionSegments")
                invalid = (not row or snap.get("asOf") != now or snap.get("statue") != "1"
                           or (snap.get("layoutID"),snap.get("sid")) != row[1]
                           or snap.get("batchID") != src["layout"][row[1][0]][1][0]
                           or segments != row[0].get("executionSegments") or not segments
                           or "endTime" in segments[-1] or any("endTime" not in s for s in segments[:-1])
                           or segments[-1].get("resourceID") != row[0].get("resourceID")
                           or snap.get("TODotime") != row[0].get("TODotime"))
            self.check("input_defect_confirmed", FILES[1]+"/evidence/snapshot",True,bool(invalid))
            return
        snapshot = self.resolve(original["snapshotRef"],original,FILES[1],FILES[1]+"/snapshotRef")
        self.need("snapshot_time", "layout-input.json/evidence/snapshot/asOf", now, snapshot["asOf"])
        for l,owner,path in src["layout"].values():
            self.context = path
            if l.get("time") in (None,""):
                self.need("baseline_layout_time",path+"/time","recorded layout start time",l.get("time",ABSENT))
        started = [l for l, owner, _ in src["layout"].values()
                   if owner[0] == snapshot["batchID"] and l["time"] <= now]
        latest = max((l["time"] for l in started), default=None)
        self.need("current_layout", "layout-input.json/evidence/snapshot/layoutID",
                  [snapshot["layoutID"]], [l["layoutID"] for l in started if l["time"] == latest])
        active, _, _ = src["task"][snapshot["activeTaskID"]]
        rid = active.get("resourceID")
        if (snapshot["statue"] == active["statue"] == "1" and snapshot["executionSegments"]
                and snapshot["executionSegments"][-1].get("resourceID")==rid
                and rid in original["unAaliResID"] and duration(snapshot["TODotime"]) > 0):
            self.blocker = dict(code="REQUIRED_RESOURCE_UNAVAILABLE", taskID=active["taskID"],
                                resourceID=rid, effectiveTime=now, remainingSeconds=duration(snapshot["TODotime"]))
        self.context = FILES[2]
        if verdict == "infeasible":
            self.check("active_owner",FILES[1]+"/evidence/snapshot/sid",
                       src["task"][active["taskID"]][1],(snapshot["layoutID"],snapshot["sid"]))
            self.check("fault_history",FILES[1]+"/evidence/snapshot/executionSegments",
                       active["executionSegments"],snapshot["executionSegments"])
            self.check("fault_remaining",FILES[1]+"/evidence/snapshot/TODotime",
                       active["TODotime"],snapshot["TODotime"])
            self.need("infeasibility_proof",FILES[2]+"/reason",True,self.blocker is not None,"violation")
            proof = self.blocker
            reason = plan.get("reason",{})
            for key,expected in (("code",proof["code"]),("effectiveTime",now),
                                 ("taskIDs",[proof["taskID"]]),("resourceIDs",[proof["resourceID"]])):
                self.check("infeasibility_proof",FILES[2]+"/reason/"+key,expected,reason.get(key,ABSENT))
            self.check("remaining_seconds",FILES[2]+"/reason/remainingMinutes",
                       proof["remainingSeconds"],duration(reason["remainingMinutes"]))
            paused = self.resolve(plan["executionEvidenceRef"],plan,FILES[2],FILES[2]+"/executionEvidenceRef")
            for key,value in (("taskID",proof["taskID"]),("statue","2"),("TODotime",snapshot["TODotime"])):
                self.check("paused_task",FILES[2]+"/evidence/pausedTask/"+key,value,paused.get(key))
            history = snapshot["executionSegments"]
            closed = dict(history[-1],endTime=now,endReason="resource_fault",eventID=original["eventID"])
            self.check("release_on_fault",FILES[2]+"/evidence/pausedTask/executionSegments",
                       [*history[:-1],closed],paused.get("executionSegments"))
            return
        self.need("candidate_plan", "layout-output.json/status", "feasible", plan.get("status"))
        self.match("baseline", FILES[2], original, plan,
                   ("batches", "evidence", "status", "score", "scoreDetailRef", "selectedRoutes"))
        self.check("base_copy", "layout-input.json/baseData", base, original["baseData"])
        dst = self.tree(plan, FILES[2])
        for group in src:
            self.need("complete_identity", f"layout-output.json/{group}",
                      sorted(src[group]), sorted(dst[group]), "violation")
            for ident, (_, parent, path) in dst[group].items():
                self.check("ownership", path, src[group][ident][1], parent)

        resources = self.index(base["fixres"] + base["moveres"], "id", "BaseData.json/resources")
        jobs = self.index(base["job"], "id", "BaseData.json/job")
        history_rows = snapshot.get("completedTasks",[])
        if "completedTasksRef" in snapshot:
            history_rows = self.resolve(snapshot["completedTasksRef"],original,FILES[1],"snapshot/completedTasksRef")
        completed = self.index(history_rows,"taskID","snapshot/completedTasks")
        windows = defaultdict(list)
        for tid,row in completed.items():
            self.check("history_status","snapshot/completedTasks/"+tid+"/statue","3",row["statue"])
            if tid not in src["task"]:
                self.need("history_record_segments","snapshot/completedTasks/"+tid+"/executionSegments",
                          True,bool(row.get("executionSegments")))
                spans = self.segments(row["executionSegments"],"snapshot/completedTasks/"+tid,now,None)
                self.check("history_span","snapshot/completedTasks/"+tid+"/startTime",spans[0][0],row["startTime"])
                self.check("history_span","snapshot/completedTasks/"+tid+"/endTime",spans[-1][1],row["endTime"])
                self.check("history_completion","snapshot/completedTasks/"+tid+"/endReason",
                           "completed",spans[-1][2]["endReason"])
                for left,right,record in spans:
                    for key in ("resourceID","auxResourceID"):
                        if record.get(key):
                            self.need("resource_exists","snapshot/completedTasks/"+tid+"/"+key,
                                      True,record[key] in resources,"violation")
                            windows[record[key]].append((left,right,"snapshot/completedTasks/"+tid+"/"+key,tid))
            if timestamp(row["endTime"]) > timestamp(now):
                self.check("history_cutoff","snapshot/completedTasks/"+tid+"/endTime",{"atOrBefore":now},row["endTime"])
        task_changes, delays, next_delays, filled = [], [], [], []
        remaining_ends = []
        for tid, (task, owner, path) in dst["task"].items():
            self.context = path
            old = src["task"][tid][0]
            later = src["layout"][owner[0]][1][1] == "nextLayouts"
            fillable = set(old.get("pendingFields", ())) & {"resourceID", "auxResourceID"}
            if later or old["statue"] != "0":
                fillable.clear()
            filled_keys = sorted(k for k in fillable if not old.get(k) and task.get(k))
            if filled_keys:
                filled.append({"taskID": tid, "fields": filled_keys})
            self.match("task_frozen", path, old, task, ["startTime", "endTime", *filled_keys])
            changed = [k for k in ("startTime", "endTime") if old[k] != task[k]]
            if changed:
                task_changes.append(dict(taskID=tid, fields=changed))
            start, end = task["startTime"], task["endTime"]
            length = seconds(end, start)
            template = jobs[old["jobTemplateID"]]
            occupancy = [(start,end,task)]
            if old["statue"] == "1":
                self.need("active_snapshot", path+"/taskID", snapshot["activeTaskID"], tid)
                self.check("snapshot_owner", path+"/taskID", (snapshot["layoutID"],snapshot["sid"]), owner)
                self.check("actual_remaining", path+"/TODotime", snapshot["TODotime"],task.get("TODotime"))
                self.need("segment_evidence",path+"/executionSegments",True,bool(snapshot.get("executionSegments")))
                self.check("actual_segments", path+"/executionSegments",
                           snapshot["executionSegments"], task.get("executionSegments"))
                self.check("actual_start", path+"/startTime", snapshot["executionSegments"][0]["startTime"], start)
                self.check("remaining_seconds", path+"/endTime", duration(snapshot["TODotime"]), seconds(end, now))
                occupancy = self.segments(snapshot["executionSegments"],path,now,end)
            elif old["statue"] == "3":
                self.need("history_evidence",path+"/taskID",True,tid in completed)
                self.check("historical_finish",path+"/endTime",completed[tid]["endTime"],end)
                self.check("historical_start",path+"/startTime",completed[tid]["startTime"],start)
                self.need("history_segments",path+"/executionSegments",True,bool(completed[tid].get("executionSegments")))
                occupancy = self.segments(completed[tid]["executionSegments"],path,now,None)
                self.check("history_span",path+"/startTime",occupancy[0][0],start)
                self.check("history_span",path+"/endTime",occupancy[-1][1],end)
                self.check("history_completion",path+"/executionSegments/endReason","completed",
                           occupancy[-1][2]["endReason"])
                if "executionSegments" in task:
                    self.check("actual_segments",path+"/executionSegments",completed[tid]["executionSegments"],
                               task["executionSegments"])
            elif old["statue"] == "0":
                self.check("unstarted_time", path+"/startTime", True, start >= now)
                self.check("duration_seconds", path+"/endTime", duration(template["mtime"]), length)
            else:
                self.need("history_review", path+"/statue", "0 or 1 in this offline profile", old["statue"])
            if old["statue"] != "3":
                remaining_ends.append((end, tid))
                delays.append(dict(taskID=tid, baselineEnd=old["endTime"], revisedEnd=end,
                                   delaySeconds=max(0, seconds(end, old["endTime"]))))
            self.check("scene_bounds", path+"/endTime", True,
                       original["sceStartTime"] <= start <= end <= original["sceEndTime"])
            if later:
                self.check("next_duration", path+"/endTime", seconds(old["endTime"], old["startTime"]), length)
                self.check("next_delay_only", path+"/startTime", True, start >= old["startTime"])
            intervals = sorted((w["start"], w["end"]) for w in
                               src["object"][owner][0]["vusableTimeIntervals"])
            if intervals:
                covered = start
                for left, right in intervals:
                    self.need("valid_window", path+"/vusableTimeIntervals",
                              True, timestamp(left) < timestamp(right))
                    if left <= covered <= right:
                        covered = right
                if covered < end:
                    self.check("availability", path+"/endTime", {"coveredThrough": covered}, end)
            required = set(old["trigger"])
            for ref in template["vpreJobs"]:
                matches = [k for k,(t,o,_) in src["task"].items() if o[1] == owner[1]
                           and t["flowInstanceID"] == old["flowInstanceID"] and t["jobTemplateID"] == ref]
                matches.extend(k for k,t in completed.items() if k not in src["task"] and t.get("sid")==owner[1]
                               and t.get("flowInstanceID")==old["flowInstanceID"] and t.get("jobTemplateID")==ref)
                self.need("template_binding", path+"/jobTemplateID", 1, len(matches))
                required.update(matches)
            for ref in required:
                if ref in dst["task"]:
                    previous = dst["task"][ref][0]
                else:
                    self.need("historical_predecessor",path+"/trigger",{"completedTask":ref},
                              {"completedTask":ref} if ref in completed else ABSENT)
                    previous = completed[ref]
                if start < previous["endTime"]:
                    self.check("predecessor", path+"/startTime",
                               {"atOrAfter": previous["endTime"], "taskID": ref}, start)
            for other, (t,o,_) in dst["task"].items():
                if (o[1] == owner[1] and t["flowInstanceID"] == old["flowInstanceID"]
                        and t["jobTemplateID"] in template["vmutexJobs"]):
                    self.check("mutex", path+"/startTime", True, end <= t["startTime"] or t["endTime"] <= start)
            types = []
            for role in ("resourceID", "auxResourceID"):
                rid = task.get(role)
                if rid:
                    self.need("resource_exists", path+"/"+role, True, rid in resources, "violation")
                    if end > now:
                        if rid in original["unAaliResID"]:
                            self.check("resource_available", path+"/"+role,
                                       {"excludedIDs":original["unAaliResID"], "from":now}, rid)
                    types.append(resources[rid]["type"])
                for left,right,segment in occupancy:
                    used = segment.get(role)
                    if used:
                        self.check("segment_resource",path+"/"+role,rid,used)
                        windows[used].append((left,right,path+"/"+role,tid))
            self.check("resource_types", path+"/resourceID", sorted(template["vneedResTypes"]), sorted(types))
        for rid, uses in windows.items():
            last_end = last_task = None
            for start, end, path, tid in sorted(uses):
                if last_end and start < last_end and start < end:
                    self.check("exclusive_resource", path, {"freeFrom": last_end, "resource": rid},
                               {"start": start, "previousTask": last_task})
                if last_end is None or end > last_end:
                    last_end, last_task = end, tid

        for key,(obj, _, path) in dst["object"].items():
            self.match("object_frozen", path, src["object"][key][0], obj, ("tasks",))
        ordered = defaultdict(list)
        for lid,(lay, owner, path) in dst["layout"].items():
            old = src["layout"][lid][0]
            self.match("layout_frozen", path, old, lay, ("time", "aircrafts"))
            ordered[owner[0]].append((lay["order"], lay, path))
            times = [t["startTime"] for a in lay["aircrafts"] for t in a["tasks"]]
            if lid == snapshot["layoutID"]:
                self.check("actual_layout_start", path+"/time", snapshot["actualLayoutStartTime"], lay["time"])
            elif times:
                first = min(times)
                self.check("layout_start", path+"/time", max(first,old["time"]) if lay["type"] == 1 else first, lay["time"])
            elif old["time"] != lay["time"]:
                task_changes.append(dict(layoutID=lid,fields=["time"]))
            if owner[1] == "nextLayouts":
                next_delays.append(dict(layoutID=lid, baselineStart=old["time"], revisedStart=lay["time"],
                                        delaySeconds=max(0, seconds(lay["time"],old["time"]))))
        for group in ordered.values():
            ordered_group = sorted(group, key=lambda x:x[0])
            previous = None
            for _,lay,path in ordered_group:
                if not any(a["tasks"] for a in lay["aircrafts"]) and lay["layoutID"] != snapshot["layoutID"]:
                    original_start = src["layout"][lay["layoutID"]][0]["time"]
                    minimum = duration(original["timeIntervalLayout"])
                    lower = timestamp(original_start)
                    if previous is not None:
                        lower = max(lower,timestamp(previous["time"])+timedelta(microseconds=int(minimum*MICROS)))
                    expected = lower // timedelta(microseconds=1) if relative else str(lower)
                    self.check("empty_layout_start",path+"/time",expected,lay["time"])
                previous = lay
            for prev, curr in zip(ordered_group, ordered_group[1:]):
                minimum = duration(original["timeIntervalLayout"])
                gap = seconds(curr[1]["time"],prev[1]["time"])
                if gap < minimum:
                    self.check("layout_interval", curr[2]+"/time", {"minSeconds":minimum}, gap)
        self.routes(base, dst, plan, request, response)
        self.context = "layout-output.json/score"
        self.score = dict(changedCount=len(task_changes), totalDelaySeconds=sum(x["delaySeconds"] for x in delays),
                          maxNextDelaySeconds=max((x["delaySeconds"] for x in next_delays),default=0),
                          completionSeconds=max((seconds(end, now) for end,_ in remaining_ends),default=0))
        self.match("score", self.context, self.score, plan["score"])
        details = self.resolve(plan["scoreDetailRef"],plan,FILES[2],"layout-output.json/scoreDetailRef")
        for field, rows, key in (("taskDelays", delays, "taskID"),("nextLayoutDelays",next_delays,"layoutID"),
                                 ("changedObjects",task_changes,"taskID"),("filledFields",filled,"taskID")):
            def detail_key(row):
                return (row.get(key,""),row.get("layoutID",""))
            self.check("score_detail", "layout-output.json/evidence/scoreDetail/"+field,
                       sorted(rows,key=detail_key), sorted(details[field],key=detail_key))
        self.check("score_baseline", "layout-output.json/evidence/scoreDetail/baselineVersion",
                   original["baselineVersion"], details.get("baselineVersion"))
        if remaining_ends:
            last_time = max(end for end,_ in remaining_ends)
            self.check("last_task", "layout-output.json/evidence/scoreDetail/lastTaskID", True,
                       (last_time,details.get("lastTaskID")) in remaining_ends)
        self.score_checked = True

    def segments(self, records, path, now, planned_end):
        spans = []
        for index, record in enumerate(records):
            field = f"{path}/executionSegments/{index}"
            left = record["startTime"]
            is_open = planned_end is not None and index == len(records)-1
            if is_open:
                self.check("active_segment_open",field+"/endTime",False,"endTime" in record)
                right = planned_end
                self.check("segment_snapshot_time",field+"/startTime",True,timestamp(left)<=timestamp(now))
            else:
                self.need("segment_end_required",field+"/endTime",True,"endTime" in record)
                right = record["endTime"]
                self.check("closed_segment_time",field+"/endTime",True,timestamp(right)<=timestamp(now))
            self.check("segment_duration",field,True,seconds(right,left)>0)
            if spans and timestamp(left)<timestamp(spans[-1][1]):
                self.check("segment_overlap",field+"/startTime",{"atOrAfter":spans[-1][1]},left)
            spans.append((left,right,record))
        return spans

    def routes(self,base,dst,plan,request,response):
        self.context = "route_input.json"
        requests = self.index(request if isinstance(request,list) else [request],"requestID",FILES[3])
        responses = self.index(response if isinstance(response,list) else [response],"requestID",FILES[4])
        selected = self.index(plan["selectedRoutes"],"movementID","layout-output.json/selectedRoutes")
        if not isinstance(request,list) and not isinstance(response,list) and request["requestID"]!=response["requestID"]:
            self.check("request_id","route_output.json/requestID",request["requestID"],response["requestID"])
            return
        groups = defaultdict(list)
        transitions = set()
        for movement, selection in selected.items():
            key = selection["requestID"]
            self.need("request_evidence","selectedRoutes/requestID",True,key in requests)
            self.need("response_evidence","route_output.json/requestID",{"requestID":key},
                      {"requestID":key} if key in responses else ABSENT)
            req,res = requests[key],responses[key]
            self.check("movement_binding","selectedRoutes/movementID",req["movementID"],movement)
            group = (req["sid"],req["fromLayoutID"],req["toLayoutID"],req["taskID"])
            groups[group].append((req,res,selection))
            transitions.add(group[:3])
        for group, parts in groups.items():
            parts.sort(key=lambda row:row[0]["segmentNo"])
            self.check("segment_numbers","route_input.json/segmentNo",list(range(1,len(parts)+1)),
                       [row[0]["segmentNo"] for row in parts])
            elapsed = 0
            last = None
            for i,(req,res,selection) in enumerate(parts):
                self.route(base,dst,req,res,selection,i==0,i==len(parts)-1)
                if last is not None:
                    pose = res["paths"][0][:3]
                    gap = math.hypot(last[0]-pose[0],last[1]-pose[1])
                    angle = abs((math.degrees(last[2]-pose[2])+180)%360-180)
                    if gap > base["deck"]["positionToleranceM"] or angle > base["deck"]["angleToleranceDeg"]:
                        self.check("segment_join","route_output.json/"+req["requestID"]+"/paths/0",last,pose)
                last = res["paths"][-1][:3]
                elapsed += (len(res["paths"])-1)*res["samplePeriodMs"]
            task = dst["task"][group[3]][0]
            self.check("trajectory_ms","route_output.json/paths",seconds(task["endTime"],task["startTime"])*1000,elapsed)
        by_object = defaultdict(list)
        for (lid,sid),(obj,_,_) in dst["object"].items():
            lay,batch,_ = dst["layout"][lid]
            by_object[batch[0],sid].append((lay["order"],lid,obj["location"]))
        for (_,sid), records in by_object.items():
            timeline = sorted(records,key=lambda row:row[0])
            for a,b in zip(timeline,timeline[1:]):
                if a[2]!=b[2]:
                    self.check("movement_coverage","layout-output.json/selectedRoutes",True,(sid,a[1],b[1]) in transitions)

    def route(self,base,dst,req,res,selection,first,last):
        self.check("request_id", "route_output.json/requestID", req["requestID"],res["requestID"])
        self.need("scene_version", "route_input.json/sceneVersion", True, bool(req.get("sceneVersion")))
        self.check("route_accessible", "route_output.json/is_path_accessible", True,res["is_path_accessible"])
        conditions = self.index(selection.get("conditionEvidence",[]),"obstacleID","selectedRoutes/conditionEvidence")
        for obstacle in res["soft_obstacles"]:
            self.need("condition_evidence","selectedRoutes/conditionEvidence",True,obstacle in conditions)
            ref = conditions[obstacle]["evidenceRef"]
            proof = self.resolve(ref,self.plan,FILES[2],"selectedRoutes/conditionEvidence/evidenceRef")
            task = dst["task"][req["taskID"]][0]
            soft = [o["id"] for o in req["obstacles"]+req["anchors_obstacles"] if o["soft"]]
            self.check("soft_object","route_output.json/soft_obstacles",True,obstacle in soft)
            for k,v in (("obstacleID",obstacle),("requestID",req["requestID"]),("satisfied",True),
                        ("sceneVersion",req["sceneVersion"])):
                self.check("condition_binding",ref+"/"+k,v,proof[k])
            covers = (timestamp(proof["startTime"])<=timestamp(task["startTime"])
                      and timestamp(proof["endTime"])>=timestamp(task["endTime"]))
            if not covers:
                self.check("condition_interval",ref,{"covers":[task["startTime"],task["endTime"]]},
                           [proof["startTime"],proof["endTime"]])
        self.need("coordinate_frame", "route_input.json/frameID", base["deck"]["frameID"],req["frameID"])
        task, owner, _ = dst["task"][req["taskID"]]
        self.check("movement_owner", "route_input.json/fromLayoutID", owner,(req["fromLayoutID"], req["sid"]))
        self.context = "route_output.json/paths"
        frames = res["paths"]
        self.need("trajectory_present",self.context,True,bool(frames))
        for i,f in enumerate(frames):
            if not (isinstance(f,list) and len(f)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in f)
                    and type(f[3]) is int and f[3] in (0,1)):
                self.check("frame_format", f"{self.context}/{i}", "[finite x,y,theta, direction 0/1]", f)
                return
        self.check("frame_period","route_output.json/samplePeriodMs",20,res["samplePeriodMs"])
        anchors = {a[3]:a for a in req["anchors"]}
        self.need("unique_anchor","route_input.json/anchors",len(req["anchors"]),len(anchors))
        for i,node in enumerate(res.get("path_nodes",[])):
            self.need("node_reference",f"route_output.json/path_nodes/{i}/id",
                      True,node["id"] in anchors,"violation")
            anchor = anchors[node["id"]]
            if math.hypot(node["x"]-anchor[0],node["y"]-anchor[1]) > base["deck"]["positionToleranceM"]:
                self.check("node_position",f"route_output.json/path_nodes/{i}",anchor[:2],[node["x"],node["y"]])
        for name,layout,frame in (("start","fromLayoutID",frames[0]),("goal","toLayoutID",frames[-1])):
            obj = dst["object"][req[layout],req["sid"]][0]
            if obj["pointType"] == 0:
                self.need("endpoint_known", "route_input.json/"+name, "resolved position", 0)
            point = req[name]
            outside = first if name=="start" else last
            if not isinstance(point,list):
                point = anchors[int(point)]
                matches = [m["anchorID"] for m in base["siteAnchorMap"] if
                           m["shipId"]==req["shipId"] and m["siteCode"]==obj["scurSite"]]
                if outside:
                    self.check("anchor_binding","route_input.json/"+name,matches,[point[3]])
            location = obj["location"] if outside else dict(x=point[0],y=point[1],angle=math.degrees(point[2]))
            poses = [("route_input.json/"+name,point),("route_output.json/paths/"+name,frame)]
            if outside and obj["pointType"] == 1:
                site = self.index(base["cursite"],"ssitesID","BaseData.json/cursite")[obj["scurSite"]]
                loc = site["location"]
                poses.append(("BaseData.json/cursite/"+obj["scurSite"],[loc["x"],loc["y"],math.radians(loc["angle"])]))
            for label,pose in poses:
                error = math.hypot(location["x"]-pose[0],location["y"]-pose[1])
                if error > base["deck"]["positionToleranceM"]:
                    self.check("endpoint_xy",label,[location["x"],location["y"]],pose[:2])
                delta = (math.degrees(pose[2])-location["angle"]+180)%360-180
                if abs(delta)>base["deck"]["angleToleranceDeg"]:
                    self.check("endpoint_angle_deg",label,location["angle"],math.degrees(pose[2]))


def audit_directory(folder):
    audit = Audit(folder)
    control = None
    try:
        documents = []
        for name in FILES:
            audit.context = name
            documents.append(load_json(folder/name))
        original, plan = documents[1:3]
        relative = original.get("timeReference")==REPLAY_CLOCK
        normalize_times(original,relative)
        normalize_times(plan,relative)
        if original.get("timeReference") == REPLAY_CLOCK:
            control = unchanged_time_control(original,plan)
        audit.run(*documents)
    except StopCheck:
        pass
    except KeyError as exc:
        audit.issues.append(dict(rule="missing_field_or_reference", field=f"{audit.context}/{exc.args[0]}",
                                 expected="present and resolvable",actual=ABSENT,kind="insufficient_evidence"))
    except (OSError, ValueError, IndexError, TypeError, AttributeError, OverflowError, InvalidOperation) as exc:
        audit.issues.append(dict(rule="input_or_evidence", field=audit.context, expected="readable, well-formed evidence",
                                 actual=str(exc), kind="insufficient_evidence"))
    status = "pass"
    if audit.issues:
        status = "fail" if any(i["kind"]=="violation" for i in audit.issues) else "undetermined"
    score_rules = {"score", "score_detail", "score_baseline", "last_task", "score_evidence"}
    scoring = "verified" if audit.score_checked else "not_checked"
    if any(issue["rule"] in score_rules for issue in audit.issues):
        scoring = "unverified" if any(i["kind"]=="insufficient_evidence" for i in audit.issues) else "mismatch"
    return dict(status=status, scope="offline exchange checks", scoreCheck=scoring,
                **({"unchangedPlanTimeCheck":control} if control is not None else {}),
                computedScore=json_numbers(audit.score), baselineBlocker=json_numbers(audit.blocker), issues=audit.issues)


def unchanged_time_control(original, plan):
    """Independently measure the unchanged-plan control, without endorsing execution evidence."""
    if original.get("unAaliResID") or original.get("unAaliSiteID"):
        return None
    for key in ("schemeID","curTime","baselineVersion","timeReference","unAaliResID","unAaliSiteID"):
        if key not in original or original[key] != plan.get(key):
            return None
    reader = Audit()
    try:
        src = reader.tree(original,FILES[1])
        dst = reader.tree(plan,FILES[2])
    except StopCheck:
        return None
    if any(src[g].keys()!=dst[g].keys() for g in src):
        return None
    now = original["curTime"]
    if type(now) is not int or now < 0:
        raise ValueError("relative curTime must be nonnegative integer microseconds")
    ends, delays, next_delays = [], [], []
    for group, records in src.items():
        for ident,(old,parent,_) in records.items():
            new,new_parent,_ = dst[group][ident]
            children = {"layout":"aircrafts","object":"tasks","task":None}[group]
            if parent!=new_parent or {k:v for k,v in old.items() if k!=children} != {
                    k:v for k,v in new.items() if k!=children}:
                return None
            if group=="layout" and parent[1]=="nextLayouts":
                next_delays.append(seconds(new["time"],old["time"]))
            if group=="task":
                for stamp in (old["startTime"],old["endTime"],new["startTime"],new["endTime"]):
                    if type(stamp) is not int or stamp<0:
                        raise ValueError("relative task timestamps must be nonnegative integer microseconds")
                if new["endTime"]<new["startTime"]:
                    raise ValueError("reversed task interval")
                if old["endTime"]>now:
                    ends.append(new["endTime"])
                    delays.append(max(0,seconds(new["endTime"],old["endTime"])))
    score = json_numbers(dict(C=0,D=sum(delays),L=max([0]+next_delays),H=seconds(max(ends,default=now),now)))
    fields = ("changedCount","totalDelaySeconds","maxNextDelaySeconds","completionSeconds")
    claimed = plan.get("score",{})
    verified = all(type(claimed.get(k)) in (int,float) and claimed[k]==v
                   for k,v in zip(fields,score.values()))
    return {"scope":"unchanged records in exchange; time and identity only", "matchesReportedScore":verified,
            "remainingTasks":len(ends),"nextLayouts":len(next_delays),"score":score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = audit_directory(parser.parse_args().directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return {"pass":0,"fail":1,"undetermined":2}[result["status"]]
