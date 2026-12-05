"""Compile the system institute's single JSON input into a V2 scenario.

The JSON is the authority for business definitions, geometry and the selected
task instances.  This module never reads a demonstration YAML or a second
BaseData file.  Parsing preserves the complete document; execution explicitly
rejects states that V2 cannot represent faithfully.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .scenario import ScenarioV2

DEFAULT_LAYOUT_INPUT = (
    Path(__file__).resolve().parents[2]
    / ".bawooha-docs/系统院输入输出/layout_input.json"
)


class LayoutInputError(ValueError):
    """The unified input is malformed or contains an invalid reference."""


class UnsupportedLayoutFeature(LayoutInputError):
    """The document is valid, but its requested semantics are unsupported."""


def _error(path: str, message: str) -> None:
    raise LayoutInputError(f"{path}: {message}")


def _unsupported(path: str, message: str) -> None:
    raise UnsupportedLayoutFeature(f"{path}: {message}")


def _object(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        _error(path, "expected an object")
    return value


def _array(value: Any, path: str) -> list:
    if not isinstance(value, list):
        _error(path, "expected an array")
    return value


def _identity(value: Any, path: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        _error(path, "expected a nonempty string or integer identifier")
    if str(value) != str(value).strip():
        _error(path, "identifiers must not contain leading or trailing whitespace")
    return str(value)


def _number(value: Any, path: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _error(path, "expected a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        _error(path, f"expected a finite number >= {minimum}")
    return result


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    result = _number(value, path, minimum=minimum)
    if result != int(result):
        _error(path, "expected an integer")
    return int(result)


def _availability_windows(value: Any, path: str) -> tuple[tuple[float, float], ...]:
    """Read optional aircraft support-work availability windows in minutes."""
    windows = []
    for index, item in enumerate(_array(value, path)):
        if not isinstance(item, dict):
            _error(f"{path}[{index}]", "expected an object")
        start, end = item.get("start", item.get("startMin")), item.get("end", item.get("endMin"))
        if start in (None, "") and end in (None, ""):
            continue
        if isinstance(start, str):
            start = float(start)
        if isinstance(end, str):
            end = float(end)
        start = _number(start, f"{path}[{index}].start", minimum=0.)
        end = _number(end, f"{path}[{index}].end", minimum=0.)
        if end <= start:
            _error(f"{path}[{index}]", "end must be later than start")
        windows.append((start, end))
    windows.sort()
    if any(right > later + 1e-9 for (_, right), (later, _) in zip(windows, windows[1:])):
        _error(path, "availability windows must not overlap")
    return tuple(windows)


def _aircraft_site_type(definition: dict) -> str:
    """Return the C/H launch class while keeping legacy aircraft fixed-wing."""

    geometry = definition.get("geometry")
    geometry = geometry if isinstance(geometry, dict) else {}
    explicit = (
        definition.get("ssitesType")
        or definition.get("aircraftSiteType")
        or geometry.get("ssitesType")
        or geometry.get("aircraft_site_type")
    )
    if explicit not in (None, ""):
        value = str(explicit).upper()
        if value not in {"C", "H"}:
            _error(
                f"baseData.aircraft[{definition.get('stype', '?')}].ssitesType",
                "expected C (fixed-wing) or H (helicopter)",
            )
        return value
    text = " ".join(
        str(value)
        for value in (
            definition.get("stype"),
            definition.get("sourceType"),
            geometry.get("sourceType"),
            geometry.get("source_type"),
        )
        if value not in (None, "")
    ).lower()
    return "H" if "helicopter" in text or "直升机" in text else "C"


def _strings(value: Any, path: str, *, allow_empty: bool = True) -> list[str]:
    values = _array(value, path)
    result = []
    for index, item in enumerate(values):
        if allow_empty and item in (None, ""):
            continue
        result.append(_identity(item, f"{path}[{index}]"))
    if len(result) != len(set(result)):
        _error(path, "duplicate identifiers")
    return result


def _flag(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _error(path, "expected true or false")
    return value


def _finite_tree(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        _error(path, "non-finite numbers are not valid JSON input")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                _error(path, "object keys must be strings")
            _finite_tree(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _finite_tree(child, f"{path}[{index}]")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        _error(path, "expected a JSON value")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            _error(key, "duplicate JSON object key")
        result[key] = value
    return result


def _load(source: str | Path | dict) -> tuple[dict, str, str]:
    if isinstance(source, dict):
        payload = copy.deepcopy(source)
        _finite_tree(payload)
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return payload, "<memory>", hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    path = Path(source).resolve()
    try:
        data = path.read_bytes()
        payload = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LayoutInputError(f"{path}: cannot read standard JSON: {exc}") from exc
    _object(payload, "$")
    _finite_tree(payload)
    return payload, str(path), hashlib.sha256(data).hexdigest()


def _location(value: Any, path: str) -> list[float]:
    obj = _object(value, path)
    result = []
    for key in ("x", "y", "angle"):
        v = obj.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            _error(f"{path}.{key}", "expected a finite coordinate/angle")
        result.append(float(v))
    return result


def _points(value: Any, path: str) -> None:
    points = _array(value, path)
    if len(points) < 3:
        _error(path, "expected at least three points")
    for index, point in enumerate(points):
        if not isinstance(point, list) or len(point) != 2:
            _error(f"{path}[{index}]", "expected [x, y]")
        for n, v in enumerate(point):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                _error(f"{path}[{index}][{n}]", "expected a finite coordinate")


class _Catalogue:
    def __init__(self, payload: dict):
        self.payload = payload
        if payload.get("schema") not in (None, "system-layout-input/1", "basedata-layout-mission/1"):
            _error("schema", "unsupported input schema")
        for field in ("timeIntervalLayout", "timeIntervalTransport", "timeIntervalArrival",
                      "timeIntervalDeparture", "timeSpanEwingDeploy", "timeSpanEwingRetract",
                      "timeSpanDeparture", "timeSpanArrival", "timeSpanHelDeparture", "timeSpanHelArrival"):
            if field in payload:
                _number(payload[field], field)
        self.base = _object(payload.get("baseData"), "baseData")
        deck = _object(self.base.get("deck"), "baseData.deck")
        for field in ("polygon_m", "island_m"):
            _points(deck.get(field), f"baseData.deck.{field}")
        if deck.get("coordinate_unit", "m") != "m" or deck.get("angle_unit", "deg") != "deg":
            _error("baseData.deck", "V2 requires coordinates in metres and angles in degrees")
        self.types = self._index("aircraft", "stype")
        self.sites = self._index("cursite", "ssitesID")
        self.jobs = self._index("job", "id")
        self.fixed = self._index("fixres", "id", allow_empty=True)
        self.mobile = self._index("moveres", "id", allow_empty=True)
        if set(self.fixed) & set(self.mobile):
            _error("baseData", "fixed and mobile resource IDs must be distinct")
        self.aliases: dict[str, set[str]] = {}
        for sid, site in self.sites.items():
            for value in (sid, site.get("id"), site.get("name"), site.get("ssitesid")):
                if value not in (None, ""):
                    self.aliases.setdefault(str(value), set()).add(sid)
            _location(site.get("location"), f"baseData.cursite[{sid}].location")
            for field in ("bIsToSite", "bcanWarm"):
                if field in site:
                    _flag(site[field], f"baseData.cursite[{sid}].{field}")
            for field in ("vsuppJZJTypes",):
                for kind in _strings(site.get(field, []), f"baseData.cursite[{sid}].{field}"):
                    if kind not in self.types:
                        _error(f"baseData.cursite[{sid}].{field}", f"unknown aircraft type {kind!r}")
        self.fixed_sites = {}
        for rid, resource in self.fixed.items():
            _identity(resource.get("type"), f"baseData.fixres[{rid}].type")
            self.fixed_sites[rid] = [self.site(v, f"baseData.fixres[{rid}].zwids")
                                     for v in _strings(resource.get("zwids"), f"baseData.fixres[{rid}].zwids")]
        for rid, resource in self.mobile.items():
            _identity(resource.get("type"), f"baseData.moveres[{rid}].type")
            self.site(resource.get("cspos"), f"baseData.moveres[{rid}].cspos")
            if "speed" in resource:
                _number(resource["speed"], f"baseData.moveres[{rid}].speed")
        for sid, site in self.sites.items():
            for field in ("vexpandExpandCftSites", "vfoldFoldCftSites", "foldFoldCftSites",
                          "vtransferChannelInterferenceSites"):
                for target in _strings(site.get(field, []), f"baseData.cursite[{sid}].{field}"):
                    self.site(target, f"baseData.cursite[{sid}].{field}")
        for jid, job in self.jobs.items():
            prefix = f"baseData.job[{jid}]"
            _identity(job.get("sname"), f"{prefix}.sname")
            _number(job.get("mtime"), f"{prefix}.mtime")
            _flag(job.get("bifOccupy", False), f"{prefix}.bifOccupy")
            for field in ("engineOn", "engineOff", "needelec"):
                if field in job:
                    _flag(job[field], f"{prefix}.{field}")
            kinds = _strings(job.get("vjzjTypes"), f"{prefix}.vjzjTypes")
            if not kinds or set(kinds) - set(self.types):
                _error(f"{prefix}.vjzjTypes", "expected known applicable aircraft types")
            _strings(job.get("vneedResTypes", []), f"{prefix}.vneedResTypes")
            for field in ("vpreJobs", "vmutexJobs"):
                for other in _strings(job.get(field, []), f"{prefix}.{field}"):
                    if other not in self.jobs:
                        _error(f"{prefix}.{field}", f"unknown job {other!r}")
                    if other == jid:
                        _error(f"{prefix}.{field}", "a job cannot reference itself")
        for kind, definition in self.types.items():
            if "default_support_job_ids" not in definition:
                continue
            path = f"baseData.aircraft[{kind}].default_support_job_ids"
            defaults = _strings(definition["default_support_job_ids"], path, allow_empty=False)
            if len(defaults) != len(set(defaults)):
                _error(path, "duplicate default support job IDs")
            for jid in defaults:
                job = self.jobs.get(jid)
                if job is None or job.get("bifOccupy") or kind not in job["vjzjTypes"] or jid in ("W_FOLD", "W_UNFOLD"):
                    _error(path, f"{jid!r} is not an ordinary support job for this aircraft type")
        # Outages refer to concrete catalogue entities. Unlike the legacy
        # location fields, site outages must use ssitesID, never a name/alias.
        self.unavailable_sites = set(_strings(
            payload.get("unAaliSiteID", []), "unAaliSiteID", allow_empty=False))
        unknown_sites = self.unavailable_sites - set(self.sites)
        if unknown_sites:
            _error("unAaliSiteID", f"expected baseData.cursite.ssitesID; unknown site IDs {sorted(unknown_sites)}")
        self.unavailable_resources = set(_strings(
            payload.get("unAaliResID", []), "unAaliResID", allow_empty=False))
        unknown = self.unavailable_resources - (set(self.fixed) | set(self.mobile))
        if unknown:
            _error("unAaliResID", f"unknown resource IDs {sorted(unknown)}")
        self.batches = _array(payload.get("batches"), "batches")
        if not self.batches:
            _error("batches", "at least one batch is required")
        batch_ids: set[str] = set()
        global_tasks: set[str] = set()
        references: list[tuple[str, str]] = []
        for bi, batch in enumerate(self.batches):
            prefix = f"batches[{bi}]"
            _object(batch, prefix)
            bid = _identity(batch.get("batchID"), f"{prefix}.batchID")
            if bid in batch_ids:
                _error(f"{prefix}.batchID", f"duplicate batch {bid!r}")
            batch_ids.add(bid)
            layouts = _array(batch.get("layouts"), f"{prefix}.layouts")
            if not layouts:
                _error(f"{prefix}.layouts", "at least one layout is required")
            layout_ids: set[str] = set()
            for li, layout in enumerate(layouts):
                lp = f"{prefix}.layouts[{li}]"
                _object(layout, lp)
                lid = _identity(layout.get("layoutID"), f"{lp}.layoutID")
                if lid in layout_ids:
                    _error(f"{lp}.layoutID", f"duplicate layout {lid!r}")
                layout_ids.add(lid)
                _flag(layout.get("init", False), f"{lp}.init")
                if _integer(layout.get("type", 2), f"{lp}.type") not in (0, 1, 2):
                    _error(f"{lp}.type", "expected 0, 1 or 2")
                _integer(layout.get("order", li + 1), f"{lp}.order")
                aids, tids = set(), set()
                for ai, aircraft in enumerate(_array(layout.get("aircrafts"), f"{lp}.aircrafts")):
                    ap = f"{lp}.aircrafts[{ai}]"
                    _object(aircraft, ap)
                    aid = _identity(aircraft.get("sid"), f"{ap}.sid")
                    if aid in aids:
                        _error(f"{ap}.sid", f"duplicate aircraft {aid!r}")
                    aids.add(aid)
                    kind = _identity(aircraft.get("stype"), f"{ap}.stype")
                    if kind not in self.types:
                        _error(f"{ap}.stype", f"unknown aircraft type {kind!r}")
                    point_type = _integer(aircraft.get("pointType", 0), f"{ap}.pointType")
                    if point_type not in (0, 1, 2):
                        _error(f"{ap}.pointType", "expected 0, 1 or 2")
                    if aircraft.get("scurSite") not in (None, ""):
                        self.site(aircraft["scurSite"], f"{ap}.scurSite")
                    if point_type == 1 and aircraft.get("scurSite") in (None, ""):
                        _error(f"{ap}.scurSite", "pointType=1 requires a current site")
                    if point_type == 2:
                        _location(aircraft.get("location"), f"{ap}.location")
                    if aircraft.get("location") is not None:
                        _location(aircraft["location"], f"{ap}.location")
                    if aircraft.get("flightSite") not in (None, ""):
                        self.site(aircraft["flightSite"], f"{ap}.flightSite")
                    for sid in _strings(aircraft.get("eligibleFlightSites", []), f"{ap}.eligibleFlightSites"):
                        self.site(sid, f"{ap}.eligibleFlightSites")
                    for field in ("preOrder", "postOrder", "recoveryOrder"):
                        if field in aircraft:
                            _integer(aircraft[field], f"{ap}.{field}")
                    for field in ("arrivalTimeMin", "takeoffTimeMin", "launchDeadlineMin"):
                        if aircraft.get(field) is not None:
                            _number(aircraft[field], f"{ap}.{field}")
                    if "launchRequired" in aircraft:
                        _flag(aircraft["launchRequired"], f"{ap}.launchRequired")
                    if aircraft.get("ewingStatus", "") not in ("", "展开", "折叠", "folded", "unfolded"):
                        _error(f"{ap}.ewingStatus", "unknown wing state")
                    _array(aircraft.get("vusableTimeIntervals", []), f"{ap}.vusableTimeIntervals")
                    for ti, task in enumerate(_array(aircraft.get("tasks", []), f"{ap}.tasks")):
                        tp = f"{ap}.tasks[{ti}]"
                        _object(task, tp)
                        tid = _identity(task.get("taskID"), f"{tp}.taskID")
                        if tid in tids:
                            _error(f"{tp}.taskID", f"duplicate task instance {tid!r} in this layout")
                        tids.add(tid)
                        global_tasks.add(tid)
                        self.job(task, kind, tp)
                        if str(task.get("statue", "0")) not in ("0", "1", "2"):
                            _error(f"{tp}.statue", "expected 0 (pending), 1 (completed), or 2 (skipped)")
                        for field in ("resourceID", "auxResourceID"):
                            if task.get(field) not in (None, ""):
                                rid = _identity(task[field], f"{tp}.{field}")
                                if rid not in self.fixed and rid not in self.mobile:
                                    _error(f"{tp}.{field}", f"unknown resource instance {rid!r}")
                        for field in ("trigger", "mutexTaskIDs"):
                            for ref in _strings(task.get(field, []), f"{tp}.{field}"):
                                if ref == tid:
                                    _error(f"{tp}.{field}", "a task instance cannot reference itself")
                                references.append((f"{tp}.{field}", ref))
        for path, ref in references:
            if ref not in global_tasks:
                _error(path, f"unknown taskID {ref!r}")

    def _index(self, field: str, key: str, *, allow_empty: bool = False) -> dict[str, dict]:
        result = {}
        for index, item in enumerate(_array(self.base.get(field), f"baseData.{field}")):
            prefix = f"baseData.{field}[{index}]"
            _object(item, prefix)
            identity = _identity(item.get(key), f"{prefix}.{key}")
            if identity in result:
                _error(f"{prefix}.{key}", f"duplicate {identity!r}")
            result[identity] = item
        if not result and not allow_empty:
            _error(f"baseData.{field}", "must not be empty")
        return result

    def site(self, value: Any, path: str) -> str:
        alias = _identity(value, path)
        candidates = self.aliases.get(alias, set())
        if len(candidates) != 1:
            _error(path, f"{'ambiguous' if candidates else 'unknown'} site {alias!r}")
        return next(iter(candidates))

    def job(self, task: dict, kind: str, path: str) -> str:
        jid = task.get("jobID")
        if jid not in (None, ""):
            jid = _identity(jid, f"{path}.jobID")
            if jid not in self.jobs:
                _error(f"{path}.jobID", f"unknown BaseData job {jid!r}")
            job = self.jobs[jid]
            if kind not in job["vjzjTypes"]:
                _error(f"{path}.jobID", f"job {jid!r} is not applicable to {kind!r}")
            if task.get("taskType") not in (None, "", job["sname"]):
                _error(f"{path}.taskType", f"does not match BaseData job {jid!r} name")
        else:
            name = _identity(task.get("taskType"), f"{path}.taskType")
            matches = [key for key, item in self.jobs.items()
                       if item["sname"] == name and kind in item["vjzjTypes"]]
            if len(matches) != 1:
                _error(path, f"({kind}, {name}) must uniquely identify a BaseData job; supply jobID")
            jid, job = matches[0], self.jobs[matches[0]]
        if "durationMin" in task and abs(_number(task["durationMin"], f"{path}.durationMin") - float(job["mtime"])) > 1e-9:
            _error(f"{path}.durationMin", "conflicts with baseData.job.mtime")
        if "requiredResourceTypes" in task:
            declared = _strings(task["requiredResourceTypes"], f"{path}.requiredResourceTypes")
            required = _strings(job.get("vneedResTypes", []), f"baseData.job[{jid}].vneedResTypes")
            if set(declared) != set(required):
                _error(f"{path}.requiredResourceTypes", "conflicts with baseData.job.vneedResTypes")
        if "definition" in task and task["definition"] != job:
            _error(f"{path}.definition", "conflicts with the authoritative baseData.job")
        return str(jid)


def read_layout_input(source: str | Path | dict = DEFAULT_LAYOUT_INPUT) -> dict:
    """Read standard JSON, validate IDs/references, and preserve every field.

    Validation is separate from V2 capability checks: an in-progress task or a
    free-position aircraft remains visible to editors even when execution is
    not supported.  The returned document never aliases caller-owned objects.
    """
    payload, _, _ = _load(source)
    _Catalogue(payload)
    return payload


def list_layout_batches(source: str | Path | dict = DEFAULT_LAYOUT_INPUT) -> list[dict]:
    payload = read_layout_input(source)
    return [
        {"batch_id": str(batch["batchID"]), "name": str(batch.get("name", batch["batchID"])),
         "layouts": [
             {"layout_id": str(layout["layoutID"]), "name": str(layout.get("name", layout["layoutID"])),
              "init": layout.get("init", False), "order": layout.get("order", i + 1),
              "type": layout.get("type", 2)}
             for i, layout in enumerate(batch["layouts"])]}
        for batch in payload["batches"]
    ]


def _select(catalogue: _Catalogue, batch_id: str | int | None, layout_id: str | int | None) -> tuple[dict, dict, str]:
    batches = catalogue.batches
    if batch_id is None:
        if len(batches) != 1:
            _error("batch_id", f"multiple independent batches; explicitly select one of {[str(b['batchID']) for b in batches]}")
        batch = batches[0]
    else:
        matches = [b for b in batches if str(b["batchID"]) == str(batch_id)]
        if not matches:
            _error("batch_id", f"unknown batch {batch_id!r}")
        batch = matches[0]
    layouts = batch["layouts"]
    if layout_id is None:
        if len(layouts) == 1:
            layout = layouts[0]
        else:
            initial = [item for item in layouts if item.get("init", False)]
            if len(initial) != 1:
                _error(f"batches[{batch['batchID']}].layouts", "select layout_id or define exactly one init layout")
            layout = initial[0]
    else:
        matches = [item for item in layouts if str(item["layoutID"]) == str(layout_id)]
        if not matches:
            _error("layout_id", f"unknown layout {layout_id!r} in batch {batch['batchID']!r}")
        layout = matches[0]
    prefix = f"batches[{batch['batchID']}].layouts[{layout['layoutID']}]"
    return batch, layout, prefix


def _nonempty(value: Any) -> bool:
    if isinstance(value, list):
        return any(_nonempty(item) for item in value)
    if isinstance(value, dict):
        return any(_nonempty(item) for item in value.values())
    return value not in (None, "", [], {}, 0, 0.0, False)


def _require_zero(obj: dict, fields: tuple[str, ...], path: str) -> None:
    for field in fields:
        if _nonempty(obj.get(field)):
            _unsupported(f"{path}.{field}" if path else field, "V2 does not implement this execution constraint")


def _absolute_minutes(value: Any, payload: dict, path: str) -> float | None:
    if value in (None, ""):
        return None
    if not payload.get("sceStartTime"):
        _error(path, "an absolute timestamp requires sceStartTime")
    try:
        origin = datetime.fromisoformat(str(payload["sceStartTime"]).replace("Z", "+00:00"))
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        minutes = (moment - origin).total_seconds() / 60.0
    except (ValueError, TypeError) as exc:
        raise LayoutInputError(f"{path}: invalid timestamp or timezone inconsistent with sceStartTime") from exc
    if minutes < 0:
        _error(path, "timestamp precedes sceStartTime")
    return minutes


def layout_to_scenario_dict(
    source: str | Path | dict = DEFAULT_LAYOUT_INPUT,
    *, batch_id: str | int | None = None, layout_id: str | int | None = None,
) -> dict:
    """Return the complete in-memory V2 execution contract for one layout."""
    payload, source_path, source_sha256 = _load(source)
    cat = _Catalogue(payload)
    batch, layout, lp = _select(cat, batch_id, layout_id)
    layout_type = int(layout.get("type", 2))
    if layout_type not in (1, 2):
        _unsupported(f"{lp}.type", "V2 currently executes pre-launch (type=1) or inbound recovery (type=2) layouts")
    base = cat.base
    geom = _object(base.get("geometry"), "baseData.geometry")
    for field in ("kinematics", "tow", "simulation"):
        _object(geom.get(field), f"baseData.geometry.{field}")
    mode = geom['simulation'].get('scheduling_mode', 'two_phase')
    if mode not in ('two_phase', 'rolling_serial', 'batch', 'staged_batch'):
        _error('baseData.geometry.simulation.scheduling_mode', 'expected two_phase, rolling_serial, batch or staged_batch')
    batch_mode = mode in ('batch', 'staged_batch')
    batch_geometry = geom.get('batch')
    if isinstance(batch_geometry, dict) and 'multi_site_support' in batch_geometry:
        multi_site = _flag(batch_geometry['multi_site_support'], 'baseData.geometry.batch.multi_site_support')
        if multi_site and mode != 'batch':
            _unsupported('baseData.geometry.batch.multi_site_support', 'requires the batch Cmax workflow')
    if isinstance(batch_geometry, dict) and 'fixed_heading_alternatives' in batch_geometry:
        field = 'baseData.geometry.batch.fixed_heading_alternatives'
        heading_limit = _integer(batch_geometry['fixed_heading_alternatives'], field, minimum=1)
        if heading_limit > 1 and (mode != 'batch' or batch_geometry.get('multi_site_support')):
            _unsupported(field, 'heading alternatives currently require the fixed-slot one-stop Cmax workflow')
    free_config = batch_geometry.get('free_recovery_parking') if isinstance(batch_geometry, dict) else None
    if free_config is not None:
        field = 'baseData.geometry.batch.free_recovery_parking'
        _object(free_config, field)
        if mode != 'batch':
            _unsupported(field, 'requires the batch workflow')
        if free_config != {'mode': 'continuous'}:
            if set(free_config) != {'box_m', 'spacing_m', 'headings_deg'}:
                _error(field, 'expected mode=continuous or box_m, spacing_m and headings_deg')
            for key, expected in (('box_m', 4), ('spacing_m', 2), ('headings_deg', None)):
                values = _array(free_config[key], f'{field}.{key}')
                if (expected is not None and len(values) != expected) or not values:
                    _error(f'{field}.{key}', 'invalid number of values')
                for index, value in enumerate(values):
                    _number(value, f'{field}.{key}[{index}]', minimum=.01 if key=='spacing_m' else -math.inf)
    staged_flow = None
    if mode == 'staged_batch':
        staged_flow = _object(geom.get('staged_flow'), 'baseData.geometry.staged_flow')
        if staged_flow.get('schema') != 'four_stage_v1':
            _error('baseData.geometry.staged_flow.schema', 'expected four_stage_v1')
        for field in ('recovery_slot_ids', 'support_slot_ids', 'prelaunch_slot_ids'):
            ids = _strings(staged_flow.get(field), f'baseData.geometry.staged_flow.{field}')
            if not ids or len(ids) != len(set(ids)):
                _error(f'baseData.geometry.staged_flow.{field}', 'expected nonempty distinct site IDs')
            for sid in ids:
                cat.site(sid, f'baseData.geometry.staged_flow.{field}')
                if sid in cat.unavailable_sites:
                    _error(f'baseData.geometry.staged_flow.{field}', f'site {sid} is unavailable')
        final_jobs = _strings(staged_flow.get('final_support_jobs'), 'baseData.geometry.staged_flow.final_support_jobs')
        if not final_jobs or len(final_jobs) != len(set(final_jobs)) or set(final_jobs) - set(cat.jobs):
            _error('baseData.geometry.staged_flow.final_support_jobs', 'expected nonempty distinct known job IDs')
        _flag(staged_flow.get('reuse_recovery_for_prelaunch'), 'baseData.geometry.staged_flow.reuse_recovery_for_prelaunch')
    static_profile = None
    site_interference_enforced = False
    if geom.get('static_schedule_v1') is not None:
        field = 'baseData.geometry.static_schedule_v1'
        raw_static = _object(geom.get('static_schedule_v1'), field)
        if not batch_mode:
            _unsupported(field, 'requires the batch workflow')
        if raw_static.get('schema') != 'static_schedule_v1':
            _error(f'{field}.schema', 'expected static_schedule_v1')
        site_interference_enforced = _flag(
            raw_static.get('site_interference_enforcement', False),
            f'{field}.site_interference_enforcement',
        )
        left_of = raw_static.get('restricted_left_of_x_m')
        areas = raw_static.get('restricted_areas_m')
        site_list = raw_static.get('restricted_slot_ids')
        if left_of is None and not areas and not site_list:
            _error(field, 'expected restricted_left_of_x_m, restricted_areas_m or restricted_slot_ids')
        if left_of is not None:
            left_of = _number(left_of, f'{field}.restricted_left_of_x_m', minimum=-math.inf)
        polygons = []
        for a_index, ring in enumerate(_array(areas or [], f'{field}.restricted_areas_m')):
            vertices = _array(ring, f'{field}.restricted_areas_m[{a_index}]')
            if len(vertices) < 3:
                _error(f'{field}.restricted_areas_m[{a_index}]', 'expected at least three vertices')
            polygon = []
            for v_index, vertex in enumerate(vertices):
                pair = _array(vertex, f'{field}.restricted_areas_m[{a_index}][{v_index}]')
                if len(pair) != 2:
                    _error(f'{field}.restricted_areas_m[{a_index}][{v_index}]', 'expected [x, y]')
                polygon.append([_number(value, f'{field}.restricted_areas_m[{a_index}][{v_index}][{axis}]',
                                       minimum=-math.inf) for axis, value in zip('xy', pair)])
            polygons.append(polygon)
        mutex = []
        for m_index, pair in enumerate(_array(raw_static.get('global_mutex', []), f'{field}.global_mutex')):
            ids = _strings(pair, f'{field}.global_mutex[{m_index}]')
            if len(ids) != 2 or len(set(ids)) != 2 or set(ids) - set(cat.jobs):
                _error(f'{field}.global_mutex[{m_index}]', 'expected two distinct known job IDs')
            mutex.append(sorted(ids))
        restricted_sites = _strings(raw_static.get('restricted_slot_ids', []),
                                    f'{field}.restricted_slot_ids')
        for sid in restricted_sites:
            cat.site(sid, f'{field}.restricted_slot_ids')
        parking_mode = raw_static.get('parking_mode')
        if parking_mode not in (None, '', 'packed_forward'):
            _error(f'{field}.parking_mode', "expected 'packed_forward' when present")
        static_profile = {
            'schema': 'static_schedule_v1', 'restricted_left_of_x_m': left_of,
            'restricted_areas_m': polygons, 'restricted_slot_ids': restricted_sites,
            'global_mutex': mutex,
            'recovery_rollout_exempt': _flag(raw_static.get('recovery_rollout_exempt', True),
                                             f'{field}.recovery_rollout_exempt'),
        }
        if parking_mode:
            static_profile['parking_mode'] = parking_mode
        if 'recovery_right_of_entry' in raw_static:
            static_profile['recovery_right_of_entry'] = _flag(
                raw_static['recovery_right_of_entry'], f'{field}.recovery_right_of_entry')
        if 'ground_movement_policy' in raw_static:
            ground_movement_policy = raw_static['ground_movement_policy']
            if ground_movement_policy != 'self_taxi_outside_support':
                _error(f'{field}.ground_movement_policy', "expected 'self_taxi_outside_support'")
            static_profile['ground_movement_policy'] = ground_movement_policy
        if 'allow_same_site_departure' in raw_static:
            key = f'{field}.allow_same_site_departure'
            same_site = _flag(raw_static['allow_same_site_departure'], key)
            if same_site and static_profile.get('ground_movement_policy') != 'self_taxi_outside_support':
                _unsupported(key, 'same-site departure requires static self-taxi scheduling')
            static_profile['allow_same_site_departure'] = same_site
        if 'launch_initial_after_recovery' in raw_static:
            static_profile['launch_initial_after_recovery'] = _flag(
                raw_static['launch_initial_after_recovery'],
                f'{field}.launch_initial_after_recovery',
            )
        if 'recovery_slot_assignments' in raw_static:
            key = f'{field}.recovery_slot_assignments'
            raw_assignments = _object(raw_static['recovery_slot_assignments'], key)
            assignments = {}
            for aid, value in raw_assignments.items():
                aid = _identity(aid, f'{key}.aircraft_id')
                sid = cat.site(value, f'{key}.{aid}')
                if sid in cat.unavailable_sites:
                    _error(f'{key}.{aid}', f'site {sid} is unavailable')
                if cat.sites[sid].get('bIsToSite'):
                    _error(f'{key}.{aid}', f'site {sid} is a launch site')
                if sid in assignments.values():
                    _error(key, f'duplicate assigned site {sid}')
                assignments[aid] = sid
            static_profile['recovery_slot_assignments'] = assignments
        if 'ready_slot_assignments' in raw_static:
            key = f'{field}.ready_slot_assignments'
            raw_assignments = _object(raw_static['ready_slot_assignments'], key)
            assignments = {}
            for aid, value in raw_assignments.items():
                aid = _identity(aid, f'{key}.aircraft_id')
                sid = cat.site(value, f'{key}.{aid}')
                if sid in cat.unavailable_sites:
                    _error(f'{key}.{aid}', f'site {sid} is unavailable')
                if sid in assignments.values():
                    _error(key, f'duplicate assigned site {sid}')
                assignments[aid] = sid
            static_profile['ready_slot_assignments'] = assignments
        if 'terminal_slot_assignments' in raw_static:
            key = f'{field}.terminal_slot_assignments'
            raw_assignments = _object(raw_static['terminal_slot_assignments'], key)
            assignments = {}
            for aid, value in raw_assignments.items():
                aid = _identity(aid, f'{key}.aircraft_id')
                sid = cat.site(value, f'{key}.{aid}')
                if sid in cat.unavailable_sites:
                    _error(f'{key}.{aid}', f'site {sid} is unavailable')
                if sid in assignments.values():
                    _error(key, f'duplicate assigned site {sid}')
                assignments[aid] = sid
            static_profile['terminal_slot_assignments'] = assignments
        if 'terminal_heading_assignments' in raw_static:
            key = f'{field}.terminal_heading_assignments'
            raw_assignments = _object(raw_static['terminal_heading_assignments'], key)
            terminal_slots = static_profile.get('terminal_slot_assignments', {})
            assignments = {}
            for aid, value in raw_assignments.items():
                aid = _identity(aid, f'{key}.aircraft_id')
                if aid not in terminal_slots:
                    _error(f'{key}.{aid}', 'requires terminal_slot_assignments for the aircraft')
                heading = _number(value, f'{key}.{aid}', minimum=0.0)
                if heading >= 360.0:
                    _error(f'{key}.{aid}', 'expected an angle in [0, 360)')
                assignments[aid] = heading
            static_profile['terminal_heading_assignments'] = assignments
        if 'terminal_priority_order' in raw_static:
            key = f'{field}.terminal_priority_order'
            order = _strings(raw_static['terminal_priority_order'], key, allow_empty=False)
            if not order:
                _error(key, 'expected a nonempty aircraft ID array')
            terminal_slots = static_profile.get('terminal_slot_assignments', {})
            unknown = set(order) - set(terminal_slots)
            if unknown:
                _error(key, f'aircraft IDs require terminal_slot_assignments: {sorted(unknown)}')
            static_profile['terminal_priority_order'] = order
        if (
            'launch_wave_size' in raw_static
            and 'launch_wave_sizes' in raw_static
        ):
            _error(
                field,
                'launch_wave_size and launch_wave_sizes are mutually exclusive',
            )
        if 'launch_wave_size' in raw_static:
            static_profile['launch_wave_size'] = _integer(
                raw_static['launch_wave_size'], f'{field}.launch_wave_size', minimum=1)
        if 'launch_wave_sizes' in raw_static:
            key = f'{field}.launch_wave_sizes'
            sizes = _array(raw_static['launch_wave_sizes'], key)
            if not sizes:
                _error(key, 'expected a nonempty positive-integer array')
            static_profile['launch_wave_sizes'] = [
                _integer(value, f'{key}[{index}]', minimum=1)
                for index, value in enumerate(sizes)
            ]
        if 'launch_wave_interval_min' in raw_static:
            if not any(
                key in raw_static
                for key in ('launch_wave_size', 'launch_wave_sizes')
            ):
                _error(
                    f'{field}.launch_wave_interval_min',
                    'requires launch_wave_size or launch_wave_sizes',
                )
            static_profile['launch_wave_interval_min'] = _number(
                raw_static['launch_wave_interval_min'],
                f'{field}.launch_wave_interval_min', minimum=0)
    static_schedule = mode == 'batch' and static_profile is not None
    optional_departures = (static_schedule
                           and (static_profile.get('ground_movement_policy') == 'self_taxi_outside_support'
                                or static_profile.get('launch_initial_after_recovery') is True))
    if layout_type == 1 and not static_schedule:
        _unsupported(f"{lp}.type", "pre-launch layouts require static scheduling")
    for field in ("keypoints", "rows"):
        _array(geom.get(field), f"baseData.geometry.{field}")
    stage_intervals = {
        "transport": _number(payload.get("timeIntervalTransport", 0), "timeIntervalTransport"),
        "departure": _number(payload.get("timeIntervalDeparture", 0), "timeIntervalDeparture"),
    }
    _require_zero(payload, (
        "timeIntervalLayout",
        *(('timeSpanEwingDeploy', 'timeSpanEwingRetract') if not batch_mode else ()), "timeSpanArrival",
        "timeSpanHelDeparture", "timeSpanHelArrival", "curTime", "sceEndTime",
    ), "")
    _require_zero(layout, ("time",), lp)
    site_interference = {
        "folded": {},
        "unfolded": {},
        "transfer": {},
        "launch": {},
        "landing": {},
    }
    site_min_use_intervals = {}
    site_availability_windows = {}
    for sid, site in cat.sites.items():
        sp = f"baseData.cursite[{sid}]"
        if site_interference_enforced:
            site_min_use_intervals[sid] = _number(
                site.get("museTimeInterval", 0),
                f"{sp}.museTimeInterval",
            )
        else:
            # Default policy keeps the documented behaviour: non-zero minimum
            # reuse gaps are rejected rather than silently ignored.
            _require_zero(site, ("museTimeInterval",), sp)
            site_min_use_intervals[sid] = 0.0
        folded_targets = {
            cat.site(value, f"{sp}.{field}")
            for field in ("vfoldFoldCftSites", "foldFoldCftSites")
            for value in _strings(site.get(field, []), f"{sp}.{field}")
        }
        expanded_targets = {
            cat.site(value, f"{sp}.vexpandExpandCftSites")
            for value in _strings(
                site.get("vexpandExpandCftSites", []),
                f"{sp}.vexpandExpandCftSites",
            )
        }
        for kind, targets in (
            ("unfolded", expanded_targets | folded_targets),
            ("folded", folded_targets),
        ):
            if sid in targets:
                _error(sp, "a site cannot interfere with itself")
            if targets:
                site_interference[kind][sid] = sorted(targets)
        for kind, fields in (("transfer", ("vtransferChannelInterferenceSites",)),):
            targets = {cat.site(value, f"{sp}.{field}") for field in fields
                       for value in _strings(site.get(field, []), f"{sp}.{field}")}
            if sid in targets:
                _error(sp, "a site cannot interfere with itself")
            if targets:
                site_interference[kind][sid] = sorted(targets)
        launch_targets = {
            cat.site(value, f"{sp}.{field}")
            for field in ("vcftToSites", "vcftTosite", "vcftToSite")
            for value in _strings(site.get(field, []), f"{sp}.{field}")
        }
        if launch_targets:
            site_interference["launch"][sid] = sorted(launch_targets)
        landing = site.get("cftLandSites", "")
        if landing not in (None, "") and not isinstance(landing, str):
            _error(f"{sp}.cftLandSites", "expected a pipe-separated string")
        if isinstance(landing, str) and "Z" in landing.upper():
            site_interference["landing"][sid] = ["Z"]
        site_availability_windows[sid] = _availability_windows(
            site.get("vloTimeIntervals", []), f"{sp}.vloTimeIntervals")
    for rid, resource in cat.fixed.items():
        _require_zero(resource, ("fzresid", "time"), f"baseData.fixres[{rid}]")
    for rid, resource in cat.mobile.items():
        _require_zero(resource, ("fzresid", "bqy"), f"baseData.moveres[{rid}]")

    effective = copy.deepcopy(base)
    effective["fixres"] = [copy.deepcopy(r) for rid, r in cat.fixed.items()
                           if rid not in cat.unavailable_resources]
    effective["moveres"] = [copy.deepcopy(r) for rid, r in cat.mobile.items()
                            if rid not in cat.unavailable_resources]
    for resource in effective["fixres"]:
        resource["zwids"] = [sid for sid in cat.fixed_sites[str(resource["id"])]
                             if sid not in cat.unavailable_sites]
    for resource in effective["moveres"]:
        resource["cspos"] = cat.site(resource["cspos"], "baseData.moveres.cspos")
    fixed = [{"id": str(r["id"]), "type": str(r["type"]), "slot_ids": r["zwids"]}
             for r in effective["fixres"]]
    one_stop = geom.get('simulation', {}).get('one_stop_all_sites', False)
    _flag(one_stop, 'baseData.geometry.simulation.one_stop_all_sites')
    slots = []
    support_ids, launch_ids = [], []
    aircraft_site_types = {
        kind: _aircraft_site_type(definition)
        for kind, definition in cat.types.items()
    }
    launch_supported_types = {}
    for sid, site in cat.sites.items():
        sg = _object(site.get("geometry"), f"baseData.cursite[{sid}].geometry")
        supported = _strings(sg.get("supported_types", site.get("vsuppJZJTypes", [])),
                             f"baseData.cursite[{sid}].geometry.supported_types")
        if not supported or set(supported) - set(cat.types):
            _error(f"baseData.cursite[{sid}].geometry.supported_types", "expected known supported types")
        site_type = str(site.get("ssitesType", "C") or "C").upper()
        if site.get("bIsToSite") and site_type not in {"C", "H"}:
            _error(
                f"baseData.cursite[{sid}].ssitesType",
                "a launch site must declare C (fixed-wing) or H (helicopter)",
            )
        matching_launch_types = [
            kind for kind in supported
            if site_type in {"C", "H"} and aircraft_site_types[kind] == site_type
        ]
        launch_supported_types[sid] = matching_launch_types
        actual_support = any(r["type"] != "R_TO" and sid in r["slot_ids"] for r in fixed)
        actual_launch = (
            bool(site.get("bIsToSite"))
            and bool(matching_launch_types)
            and any(r["type"] == "R_TO" and sid in r["slot_ids"] for r in fixed)
        )
        can_moor = site.get("bcanMoor", True)
        _flag(can_moor, f"baseData.cursite[{sid}].bcanMoor")
        roles = ["launch_staging"] if site.get("bIsToSite") else (
            ["recovery_slot", "support_slot"] if actual_support and can_moor else ["relocation_target"])
        if one_stop and actual_support and can_moor:
            roles = list(dict.fromkeys(roles + ['recovery_slot', 'support_slot']))
        if staged_flow is not None:
            roles = (["launch_staging"] if actual_launch else [])
            for field, role in (('recovery_slot_ids', 'recovery_slot'),
                                ('support_slot_ids', 'support_slot'),
                                ('prelaunch_slot_ids', 'prelaunch_slot')):
                if sid in staged_flow[field]:
                    if not can_moor:
                        _error(
                            f"baseData.geometry.staged_flow.{field}",
                            f"site {sid} has bcanMoor=false",
                        )
                    roles.append(role)
        if sid in cat.unavailable_sites:
            roles = ["unavailable"]
        else:
            if actual_launch:
                launch_ids.append(sid)
            if actual_support and can_moor and (one_stop or not actual_launch or
                                   (staged_flow is not None and sid in staged_flow['support_slot_ids'])):
                support_ids.append(sid)
        slots.append({
            "id": sid, "pose": _location(site["location"], f"baseData.cursite[{sid}].location"),
            "zone": _identity(sg.get("zone"), f"baseData.cursite[{sid}].geometry.zone"),
            "row": _identity(sg.get("row"), f"baseData.cursite[{sid}].geometry.row"),
            "index": _integer(sg.get("index"), f"baseData.cursite[{sid}].geometry.index"),
            "envelope_length_m": _number(sg.get("envelope_length_m"), f"baseData.cursite[{sid}].geometry.envelope_length_m", minimum=1e-9),
            "envelope_width_m": _number(sg.get("envelope_width_m"), f"baseData.cursite[{sid}].geometry.envelope_width_m", minimum=1e-9),
            "supported_types": supported, "roles": roles,
        })
    if not support_ids:
        _error("baseData.fixres", "no available non-launch support/recovery site")
    if not launch_ids:
        _error("baseData", "no available bIsToSite site covered by an R_TO resource")
    types = {}
    for kind, definition in cat.types.items():
        tg = _object(definition.get("geometry"), f"baseData.aircraft[{kind}].geometry")
        for field in ("length_m", "width_m", "min_turn_radius_m", "speed_mps"):
            _number(tg.get(field), f"baseData.aircraft[{kind}].geometry.{field}", minimum=1e-9)
        for field in ("outline_points_m", "unfolded_outline_points_m"):
            _points(tg.get(field), f"baseData.aircraft[{kind}].geometry.{field}")
        types[kind] = copy.deepcopy(tg)
    simulation = copy.deepcopy(geom["simulation"])
    if simulation.get('collision_wings') == 'stateful' and not batch_mode:
        _error('baseData.geometry.simulation.collision_wings','stateful requires batch scheduling')
    if batch_mode and simulation.get('collision_wings') != 'stateful':
        _error('baseData.geometry.simulation.collision_wings', 'batch scheduling requires explicit stateful wing geometry')
    if 'ignore_tractor_collision' in simulation:
        _flag(simulation['ignore_tractor_collision'],'baseData.geometry.simulation.ignore_tractor_collision')
    if 'mobile_dispatch' in simulation:
        _flag(simulation['mobile_dispatch'], 'baseData.geometry.simulation.mobile_dispatch')
    if "timeIntervalArrival" in payload:
        simulation["recovery_interval_min"] = _number(payload["timeIntervalArrival"], "timeIntervalArrival")
    start = _number(simulation.get("recovery_start_min", 0), "baseData.geometry.simulation.recovery_start_min")
    interval = _number(simulation.get("recovery_interval_min", 0), "baseData.geometry.simulation.recovery_interval_min")
    rules = {
        "durations_min": {jid: float(job["mtime"]) for jid, job in cat.jobs.items()},
        "names": {jid: job["sname"] for jid, job in cat.jobs.items()},
        "required_resource_types": {jid: [v for v in job.get("vneedResTypes", []) if v] for jid, job in cat.jobs.items()},
        "precedence": {jid: [v for v in job.get("vpreJobs", []) if v] for jid, job in cat.jobs.items()},
        "mutex": {jid: [v for v in job.get("vmutexJobs", []) if v] for jid, job in cat.jobs.items()},
        "fixed_resources": fixed, "capacities": {r["id"]: 1 for r in fixed}, "task_resources": {},
    }
    aircrafts = layout["aircrafts"]
    local_tasks: dict[str, tuple[str, str]] = {}
    task_instances: dict[str, list[dict]] = {}
    selected_jobs, launch_jobs, task_statuses = {}, {}, {}
    generated_task_aircraft = []
    used_task_ids = {str(task["taskID"]) for aircraft in aircrafts for task in aircraft.get("tasks", [])}
    for ai, aircraft in enumerate(aircrafts):
        aid, kind = str(aircraft["sid"]), str(aircraft["stype"])
        task_instances[aid] = copy.deepcopy(aircraft.get("tasks", []))
        defaults = cat.types[kind].get("default_support_job_ids")
        if "tasks" not in aircraft and defaults is not None:
            ap = f"{lp}.aircrafts[{ai}]"
            launch_required = aircraft.get("launchRequired")
            if mode != "batch" or aircraft.get("pointType", 0) != 0:
                _unsupported(ap, "automatic task generation requires batch inbound recovery")
            if not launch_required and not (optional_departures and launch_required is False):
                _unsupported(f"{ap}.launchRequired", "automatic task generation requires a supported departure selection")
            if aircraft.get("ewingStatus") not in ("展开", "unfolded"):
                _unsupported(f"{ap}.ewingStatus", "batch recovery requires an initially unfolded aircraft")
            task_ids = [*defaults, "W_FOLD", "W_UNFOLD"]
            if launch_required:
                takeoff_jobs = [jid for jid, job in cat.jobs.items() if job.get("bifOccupy") and kind in job["vjzjTypes"]]
                if len(takeoff_jobs) != 1:
                    _error(ap, f"expected exactly one compatible takeoff job for {kind}")
                task_ids.extend(takeoff_jobs)
            for jid in task_ids:
                digest = hashlib.sha256(json.dumps([str(batch["batchID"]), str(layout["layoutID"]), aid, jid]).encode()).hexdigest()
                tid = f"auto-{digest[:24]}"
                if tid in used_task_ids:
                    _error(ap, f"generated taskID {tid} conflicts with an existing task")
                used_task_ids.add(tid)
                task_instances[aid].append({"taskID": tid, "jobID": jid, "statue": "0"})
            generated_task_aircraft.append(aid)
        job_ids = []
        for ti, task in enumerate(task_instances[aid]):
            jid = cat.job(task, kind, f"{lp}.aircrafts[{ai}].tasks[{ti}]")
            task_instances[aid][ti]["jobID"] = jid
            if jid in job_ids:
                _unsupported(f"{lp}.aircrafts[{ai}].tasks[{ti}]", f"repeated instances of BaseData job {jid} on one aircraft cannot be represented")
            job_ids.append(jid)
            local_tasks[str(task["taskID"])] = (aid, jid)
        statuses = {jid: str(task.get("statue", "0")) for jid, task in
                    zip(job_ids, task_instances[aid])}
        task_statuses[aid] = statuses
        selected_jobs[aid] = job_ids
        launch_jobs[aid] = [jid for jid in job_ids
                            if statuses[jid] == "0" and cat.jobs[jid].get("bifOccupy", False)]
    fleet, static, flight_sites, eligible_sites = [], [], {}, {}
    initial_headings = {}
    availability_windows = {}
    effective_graphs: dict[str, tuple[frozenset, frozenset]] = {}
    launch_durations = set()
    rows = copy.deepcopy(geom["rows"])
    members = [str(sid) for index, row in enumerate(rows)
               for sid in _strings(_object(row, f"baseData.geometry.rows[{index}]").get("slot_ids"),
                                   f"baseData.geometry.rows[{index}].slot_ids")]
    if len(members) != len(set(members)) or set(members) != set(cat.sites):
        _error("baseData.geometry.rows", "rows must contain every BaseData site exactly once")
    for ai, aircraft in enumerate(aircrafts):
        ap = f"{lp}.aircrafts[{ai}]"
        aid, kind = str(aircraft["sid"]), str(aircraft["stype"])
        if not batch_mode:
            _require_zero(aircraft, ("vusableTimeIntervals", "postOrder"), ap)
        availability_windows[aid] = _availability_windows(
            aircraft.get("vusableTimeIntervals", []), f"{ap}.vusableTimeIntervals")
        if aircraft.get("launchDeadlineMin") is not None:
            _unsupported(f"{ap}.launchDeadlineMin", "a hard takeoff deadline is not implemented consistently across V2 routes")
        selected = set(selected_jobs[aid])
        statuses = task_statuses[aid]
        pending = {jid for jid, state in statuses.items() if state == "0"}
        completed = {jid for jid, state in statuses.items() if state == "1"}
        skipped = {jid for jid, state in statuses.items() if state == "2"}
        if set(statuses.values()) - {"0", "1", "2"}:
            _error(ap, "task statue must be 0 (pending), 1 (completed), or 2 (skipped)")
        launch_required = aircraft.get("launchRequired", bool(launch_jobs[aid]))
        if launch_required != bool(launch_jobs[aid]):
            _error(f"{ap}.launchRequired", "must agree with the selected BaseData takeoff task")
        if len(launch_jobs[aid]) > 1:
            _unsupported(f"{ap}.tasks", "more than one takeoff task per aircraft is not supported")
        for ti, task in enumerate(task_instances[aid]):
            tp = f"{ap}.tasks[{ti}]"
            jid = local_tasks[str(task["taskID"])][1]
            _require_zero(cat.jobs[jid], ("engineOff", "needelec"), f"baseData.job[{jid}]")
            if not cat.jobs[jid].get("bifOccupy", False):
                _require_zero(cat.jobs[jid], ("engineOn",), f"baseData.job[{jid}]")
            state = statuses[jid]
            if state != "0":
                continue
            _require_zero(task, ("TODotime", "resourceID", "auxResourceID", "startTime", "endTime", "parameter"), tp)
            if "jPeriod" in task and str(task["jPeriod"]) != str(cat.jobs[jid].get("jPeriod", "")):
                _error(f"{tp}.jPeriod", "conflicts with the BaseData job phase")
            predecessors = {v for v in cat.jobs[jid].get("vpreJobs", []) if v}
            mutex = {v for v in cat.jobs[jid].get("vmutexJobs", []) if v}
            for field, target in (("trigger", predecessors), ("mutexTaskIDs", mutex)):
                for ref in task.get(field, []):
                    if not ref:
                        continue
                    owner = local_tasks.get(str(ref))
                    if owner is None:
                        _unsupported(f"{tp}.{field}", f"dependency on task {ref!r} outside the selected layout is not supported")
                    if owner[0] != aid:
                        _unsupported(f"{tp}.{field}", f"cross-aircraft dependency on {ref!r} is not supported")
                    target.add(owner[1])
            missing = predecessors - selected
            if missing:
                _error(f"{tp}.trigger", f"missing mandatory BaseData predecessors {sorted(missing)}; completed work cannot be assumed")
            if predecessors & skipped:
                _error(f"{tp}.trigger", f"active work depends on skipped jobs {sorted(predecessors & skipped)}")
            if not cat.jobs[jid].get("bifOccupy") and any(cat.jobs[v].get("bifOccupy") for v in predecessors):
                _unsupported(f"{tp}.trigger", "support work after a takeoff task cannot be represented")
            graph = (frozenset(predecessors), frozenset(mutex))
            if jid in effective_graphs and effective_graphs[jid] != graph:
                _unsupported(f"{tp}.trigger", f"aircraft-specific graphs for shared jobID {jid} need per-instance scheduling variables")
            effective_graphs[jid] = graph
            rules["precedence"][jid] = sorted(predecessors)
            rules["mutex"][jid] = sorted(mutex)
        # Check the entire instance graph, including takeoff tasks, before the
        # runway job is removed from support work.
        remaining, complete = set(pending), set(completed)
        while remaining:
            ready = {jid for jid in remaining if set(rules["precedence"][jid]) <= complete}
            if not ready:
                _error(f"{ap}.tasks", "cyclic task precedence")
            complete.update(ready)
            remaining.difference_update(ready)
        point_type = int(aircraft.get("pointType", 0))
        initial_slot = None
        initial_wings = None
        if point_type in (1, 2):
            if not aircraft.get("ewingStatus"):
                _error(f"{ap}.ewingStatus", "a static occupant requires an explicit wing state for its physical footprint")
            wings = {"展开": "unfolded", "折叠": "folded", "unfolded": "unfolded", "folded": "folded", "": "folded"}[aircraft.get("ewingStatus", "")]
            if point_type == 1:
                sid = cat.site(aircraft["scurSite"], f"{ap}.scurSite")
                if aircraft.get("location") is not None:
                    supplied = _location(aircraft["location"], f"{ap}.location")
                    actual = _location(cat.sites[sid]["location"], f"baseData.cursite[{sid}].location")
                    if supplied[:2] != actual[:2]:
                        _error(f"{ap}.location", "pointType=1 location conflicts with its BaseData site")
                    if supplied[2] != actual[2]:
                        # On its site with another heading, as at a rescheduling cut point.
                        initial_headings[aid] = supplied[2]
            else:
                sid = f"@layout-point:{aid}"
                if sid in cat.sites:
                    _error(f"{ap}.sid", "derived free-point ID conflicts with a BaseData site")
                row_id = f"@layout-point-row:{aid}"
                pose = _location(aircraft["location"], f"{ap}.location")
                slots.append({"id": sid, "zone": "@free-points", "row": row_id, "index": 0,
                              "pose": pose, "supported_types": [kind], "roles": ["static_obstacle"],
                              "envelope_length_m": types[kind]["length_m"],
                              "envelope_width_m": types[kind].get("unfolded_span_m", types[kind]["width_m"])})
                rows.append({"id": row_id, "zone": "@free-points", "slot_ids": [sid], "entrance_pose": pose})
            active_on_deck = point_type == 1 and static_schedule and bool(selected or launch_required)
            if not active_on_deck:
                if selected or launch_required:
                    _unsupported(
                        f"{ap}.pointType",
                        "active already-on-deck/free-position aircraft require pointType=1 with static scheduling",
                    )
                _require_zero(aircraft, ("flightSite", "eligibleFlightSites", "takeoffTime", "landingTime", "movable",
                                       "takeoffTimeMin", "launchDeadlineMin", "arrivalTimeMin", "preOrder", "recoveryOrder"), ap)
                static.append({"id": aid, "type": kind, "slot": sid, "wings": wings, "movable": False})
                continue
            _require_zero(aircraft, ("landingTime", "movable", "arrivalTimeMin", "preOrder", "recoveryOrder"), ap)
            initial_slot, initial_wings = sid, wings
        if point_type == 0 and (aircraft.get("scurSite") not in (None, "") or aircraft.get("location") is not None):
            _error(f"{ap}.pointType", "pointType=0 is unplaced; a supplied current site/location would otherwise be lost")
        if initial_slot is None:
            inbound_form = {"展开": "unfolded", "折叠": "folded", "unfolded": "unfolded", "folded": "folded", "": None}[aircraft.get("ewingStatus", "")]
            if not batch_mode and inbound_form is not None and inbound_form != simulation.get("collision_wings"):
                _unsupported(f"{ap}.ewingStatus", f"the inbound wing form {inbound_form!r} differs from baseData.geometry.simulation.collision_wings={simulation.get('collision_wings')!r}; V2 uses a single movement collision form")
            order = int(aircraft.get("preOrder") or aircraft.get("recoveryOrder") or ai + 1)
            if aircraft.get("preOrder") and aircraft.get("recoveryOrder") and aircraft["preOrder"] != aircraft["recoveryOrder"]:
                _error(f"{ap}.preOrder", "conflicts with recoveryOrder")
            arrival = aircraft.get("arrivalTimeMin")
            landing = _absolute_minutes(aircraft.get("landingTime"), payload, f"{ap}.landingTime")
            if arrival is not None and landing is not None and abs(float(arrival) - landing) > 1e-9:
                _error(f"{ap}.landingTime", "conflicts with arrivalTimeMin")
            arrival = float(arrival) if arrival is not None else (landing if landing is not None else start + interval * (order - 1))
        else:
            order, arrival = ai + 1, start
        takeoff = aircraft.get("takeoffTimeMin")
        absolute_takeoff = _absolute_minutes(aircraft.get("takeoffTime"), payload, f"{ap}.takeoffTime")
        if takeoff is not None and absolute_takeoff is not None and abs(float(takeoff) - absolute_takeoff) > 1e-9:
            _error(f"{ap}.takeoffTime", "conflicts with takeoffTimeMin")
        if absolute_takeoff is not None:
            # The template calls this the original planned time, whereas V2's
            # field is a release time.  Those are not equivalent semantics.
            _unsupported(f"{ap}.takeoffTime", "an exact/planned takeoff timestamp is not a V2 release time; use explicit takeoffTimeMin release semantics")
        if static_profile and static_profile.get('launch_initial_after_recovery'):
            if initial_slot is not None and not launch_required:
                _unsupported(
                    f"{ap}.launchRequired",
                    "launch_initial_after_recovery requires every initial-deck aircraft to depart",
                )
            if initial_slot is None and launch_required:
                _unsupported(
                    f"{ap}.launchRequired",
                    "launch_initial_after_recovery keeps every newly recovered aircraft on deck",
                )
        if not launch_required and (takeoff is not None or aircraft.get("flightSite") or aircraft.get("eligibleFlightSites")):
            _error(ap, "takeoff configuration requires a selected takeoff task")
        compatible_launch_sites = [
            sid for sid in launch_ids
            if kind in launch_supported_types.get(sid, ())
        ]
        if launch_required and not compatible_launch_sites:
            _error(
                ap,
                f"no launch site combines ssitesType={aircraft_site_types[kind]}, "
                "vsuppJZJTypes and available R_TO coverage",
            )
        if aircraft.get("flightSite"):
            sid = cat.site(aircraft["flightSite"], f"{ap}.flightSite")
            if sid not in compatible_launch_sites:
                _error(
                    f"{ap}.flightSite",
                    "is not compatible by ssitesType/vsuppJZJTypes or lacks available R_TO",
                )
            flight_sites[aid] = sid
        if aircraft.get("eligibleFlightSites"):
            eligible = [cat.site(v, f"{ap}.eligibleFlightSites") for v in aircraft["eligibleFlightSites"]]
            non_launch = {sid for sid in eligible if not cat.sites[sid].get("bIsToSite")}
            if non_launch:
                _error(f"{ap}.eligibleFlightSites", f"contains non-launch sites {sorted(non_launch)}")
            eligible = [sid for sid in eligible if sid in compatible_launch_sites]
            if not eligible:
                _error(
                    f"{ap}.eligibleFlightSites",
                    "all permitted launch sites are unavailable or incompatible by ssitesType/vsuppJZJTypes",
                )
            if aid in flight_sites and flight_sites[aid] not in eligible:
                _error(f"{ap}.flightSite", "is excluded by eligibleFlightSites")
            eligible_sites[aid] = eligible
        elif launch_required:
            eligible_sites[aid] = compatible_launch_sites
        support = [jid for jid in pending if not cat.jobs[jid].get("bifOccupy", False)]
        mobile_kinds = {str(r["type"]) for r in cat.mobile.values()}
        for jid in support:
            mobile_requirements = set(rules["required_resource_types"][jid]) & mobile_kinds
            if mobile_requirements:
                _unsupported(f"baseData.job[{jid}].vneedResTypes", f"mobile-resource support work {sorted(mobile_requirements)} requires explicit vehicle dispatch")
        for jid in launch_jobs[aid]:
            if rules["required_resource_types"][jid] != ["R_TO"]:
                _unsupported(f"baseData.job[{jid}].vneedResTypes", "takeoff currently requires exactly one R_TO resource type")
            launch_durations.add(float(cat.jobs[jid]["mtime"]))
        fleet.append({"id": aid, "type": kind, "tasks": support, "recovery_order": order,
                      "arrival_time_min": arrival, "launch_required": launch_required,
                      "initial_slot": initial_slot, "initial_wings": initial_wings or "unfolded",
                      "takeoff_time_min": takeoff, "launch_deadline_min": aircraft.get("launchDeadlineMin"),
                      "priority": aircraft.get("priority", 0),
                      "launch_order": _integer(aircraft.get('postOrder'),f'{ap}.postOrder',minimum=1) if batch_mode and launch_required else None})
    if not fleet:
        _unsupported(f"{lp}.aircrafts", "the selected layout contains no active aircraft")
    initial_aircraft = [aircraft for aircraft in fleet if aircraft['initial_slot']]
    inbound_aircraft = [aircraft for aircraft in fleet if not aircraft['initial_slot']]
    launch_initial_after_recovery = bool(
        static_profile and static_profile.get('launch_initial_after_recovery')
    )
    if initial_aircraft and inbound_aircraft:
        if not launch_initial_after_recovery:
            _unsupported(
                f"{lp}.aircrafts",
                "active initial-deck aircraft cannot be mixed with inbound recovery aircraft",
            )
        if any(not aircraft['launch_required'] for aircraft in initial_aircraft):
            _unsupported(
                f"{lp}.aircrafts.launchRequired",
                "launch_initial_after_recovery requires every initial-deck aircraft to depart",
            )
        if any(aircraft['launch_required'] for aircraft in inbound_aircraft):
            _unsupported(
                f"{lp}.aircrafts.launchRequired",
                "launch_initial_after_recovery keeps every newly recovered aircraft on deck",
            )
        for index, aircraft in enumerate(initial_aircraft):
            aircraft['recovery_order'] = index - len(initial_aircraft)
    elif launch_initial_after_recovery:
        _error(
            'baseData.geometry.static_schedule_v1.launch_initial_after_recovery',
            "requires both initial-deck and inbound-recovery aircraft",
        )
    recovery_assignments = (
        static_profile.get('recovery_slot_assignments', {})
        if static_profile is not None else {}
    )
    if recovery_assignments:
        field = 'baseData.geometry.static_schedule_v1.recovery_slot_assignments'
        aircraft_by_id = {aircraft['id']: aircraft for aircraft in fleet}
        unknown = set(recovery_assignments) - set(aircraft_by_id)
        if unknown:
            _error(field, f'unknown aircraft IDs {sorted(unknown)}')
        initial_ids = {aircraft['id'] for aircraft in initial_aircraft}
        assigned_initial = set(recovery_assignments) & initial_ids
        if assigned_initial:
            _error(field, f'only inbound aircraft may be assigned; got {sorted(assigned_initial)}')
        for aid, sid in recovery_assignments.items():
            supported = _strings(
                _object(
                    cat.sites[sid].get('geometry'),
                    f'baseData.cursite[{sid}].geometry',
                ).get('supported_types', cat.sites[sid].get('vsuppJZJTypes', [])),
                f'baseData.cursite[{sid}].geometry.supported_types',
            )
            kind = aircraft_by_id[aid]['type']
            if kind not in supported:
                _error(f'{field}.{aid}', f'site {sid} does not support aircraft type {kind}')
    ready_assignments = (
        static_profile.get('ready_slot_assignments', {})
        if static_profile is not None else {}
    )
    if ready_assignments:
        field = 'baseData.geometry.static_schedule_v1.ready_slot_assignments'
        aircraft_by_id = {aircraft['id']: aircraft for aircraft in fleet}
        unknown = set(ready_assignments) - set(aircraft_by_id)
        if unknown:
            _error(field, f'unknown aircraft IDs {sorted(unknown)}')
        non_departing = {
            aid for aid in ready_assignments
            if not aircraft_by_id[aid]['launch_required']
        }
        if non_departing:
            _error(field, f'only launch-required aircraft may be assigned; got {sorted(non_departing)}')
        for aid, sid in ready_assignments.items():
            supported = _strings(
                _object(
                    cat.sites[sid].get('geometry'),
                    f'baseData.cursite[{sid}].geometry',
                ).get('supported_types', cat.sites[sid].get('vsuppJZJTypes', [])),
                f'baseData.cursite[{sid}].geometry.supported_types',
            )
            kind = aircraft_by_id[aid]['type']
            if kind not in supported:
                _error(f'{field}.{aid}', f'site {sid} does not support aircraft type {kind}')
    terminal_assignments = (
        static_profile.get('terminal_slot_assignments', {})
        if static_profile is not None else {}
    )
    if terminal_assignments:
        field = 'baseData.geometry.static_schedule_v1.terminal_slot_assignments'
        aircraft_by_id = {aircraft['id']: aircraft for aircraft in fleet}
        unknown = set(terminal_assignments) - set(aircraft_by_id)
        if unknown:
            _error(field, f'unknown aircraft IDs {sorted(unknown)}')
        for aid, sid in terminal_assignments.items():
            supported = _strings(
                _object(
                    cat.sites[sid].get('geometry'),
                    f'baseData.cursite[{sid}].geometry',
                ).get('supported_types', cat.sites[sid].get('vsuppJZJTypes', [])),
                f'baseData.cursite[{sid}].geometry.supported_types',
            )
            kind = aircraft_by_id[aid]['type']
            if kind not in supported:
                _error(f'{field}.{aid}', f'site {sid} does not support aircraft type {kind}')
    if batch_mode:
        departing = [aircraft for aircraft in fleet if aircraft['launch_required']]
        explicit_wave_sizes = (
            static_profile.get('launch_wave_sizes')
            if static_profile is not None else None
        )
        if (
            explicit_wave_sizes is not None
            and sum(explicit_wave_sizes) != len(departing)
        ):
            _error(
                'baseData.geometry.static_schedule_v1.launch_wave_sizes',
                'sum must equal the number of launch-required aircraft',
            )
        launch_order = [aircraft['launch_order'] for aircraft in departing]
        if len(launch_order) != len(set(launch_order)):
            _error(f'{lp}.aircrafts.postOrder','launch orders must be distinct')
        if not optional_departures and len(departing) != len(fleet):
            _unsupported(f'{lp}.aircrafts.launchRequired', 'selective departure requires static self-taxi scheduling')
        settings = _object(geom.get('batch'), 'baseData.geometry.batch')
        if simulation.get('ignore_tractor_collision') is not True and not geom.get('custom_dynamics'):
            _unsupported('baseData.geometry.simulation.ignore_tractor_collision', 'batch flow currently uses the explicitly requested zero-volume tractor model')
        barriers = _object(settings.get('barriers'), 'baseData.geometry.batch.barriers')
        for barrier in ('all_recovered_before_support', 'all_support_complete_before_launch'):
            if barriers.get(barrier) is not True:
                _error(f'baseData.geometry.batch.barriers.{barrier}', 'batch flow requires this stage barrier')
        for field in ('tow_radius_m', 'tow_speed_mps'):
            if field in settings:
                _number(settings[field], f'baseData.geometry.batch.{field}', minimum=1e-9)
        expected_order = [a['id'] for a in sorted(departing, key=lambda a: a['launch_order'])]
        if settings.get('launch_order', expected_order) != expected_order:
            _error('baseData.geometry.batch.launch_order', 'conflicts with aircraft postOrder')
        for jid in ('W_FOLD','W_UNFOLD'):
            if jid not in cat.jobs or (static_profile is None and (rules['required_resource_types'][jid] or rules['precedence'][jid])):
                _error('baseData.job',f'batch requires resource-free, predecessor-free {jid}')
            if static_profile is None and any(jid not in a['tasks'] for a in fleet):
                _error(f'{lp}.aircrafts.tasks', f'every batch aircraft requires explicit {jid}')
        if staged_flow is not None:
            for jid in staged_flow['final_support_jobs']:
                if cat.jobs[jid].get('bifOccupy', False) or any(jid not in a['tasks'] for a in fleet):
                    _error('baseData.geometry.staged_flow.final_support_jobs', 'final jobs must be selected support jobs for every active aircraft')
            if simulation.get('one_stop_all_sites') is not False:
                _error('baseData.geometry.simulation.one_stop_all_sites', 'staged_batch requires explicit separate stage sites')
        for field, job, duration_field in (('timeSpanEwingRetract', 'W_FOLD', 'fold_duration_min'),
                                           ('timeSpanEwingDeploy', 'W_UNFOLD', 'unfold_duration_min')):
            duration = _number(cat.jobs[job]['mtime'], f'baseData.job[{job}].mtime', minimum=1e-9)
            for container, key, prefix in ((payload, field, ''), (settings, duration_field, 'baseData.geometry.batch.')):
                value = container.get(key)
                if value not in (None, '', 0, '0') and abs(_number(value, prefix+key) - duration) > 1e-9:
                    _error(prefix+key, f'conflicts with {job} mtime')
    if len({a["recovery_order"] for a in fleet}) != len(fleet):
        _error(f"{lp}.aircrafts.preOrder", "active inbound aircraft must have distinct recovery orders")
    from .recovery_parking import FIXED_PARKING_LIMIT, append_free_recovery_slots
    if free_config is not None and len(fleet)>FIXED_PARKING_LIMIT:
        entry = next((point['pose'] for point in geom['keypoints'] if point['id']=='recovery_entry'), None)
        if not isinstance(entry,list) or len(entry)!=3:
            _error('baseData.geometry.keypoints.recovery_entry','expected an explicit recovery pose')
        if free_config.get('mode') != 'continuous':
            try:
                append_free_recovery_slots(layout['layoutID'], free_config, entry, base['deck']['polygon_m'], slots, rows, types)
            except ValueError as exc:
                _error('baseData.geometry.batch.free_recovery_parking', str(exc))
    if len(launch_durations) > 1:
        _unsupported("baseData.job.mtime", "type-dependent takeoff durations need per-aircraft runway intervals")
    launch_duration = next(iter(launch_durations), float(payload.get("timeSpanDeparture", 0)))
    if "timeSpanDeparture" in payload and launch_durations and abs(float(payload["timeSpanDeparture"]) - launch_duration) > 1e-9:
        _error("timeSpanDeparture", "conflicts with the selected BaseData takeoff job mtime")
    if not launch_duration:
        # The loader still requires a runway for missions without departures.
        # Derive a descriptive duration from BaseData rather than a hidden YAML.
        durations = {float(j["mtime"]) for j in cat.jobs.values() if j.get("bifOccupy")}
        if len(durations) != 1:
            _unsupported("baseData.job.mtime", "a unique runway duration is required by the current V2 contract")
        launch_duration = next(iter(durations))
    runway_defaults = _object(geom.get("runway_defaults"), "baseData.geometry.runway_defaults")
    for field in ("width_m", "takeoff_roll_m", "climb_out_m"):
        minimum = 0.0 if field == "takeoff_roll_m" else 1e-9
        _number(runway_defaults.get(field), f"baseData.geometry.runway_defaults.{field}", minimum=minimum)
    runways = []
    for sid in launch_ids:
        pose = _location(cat.sites[sid]["location"], f"baseData.cursite[{sid}].location")
        runways.append({"id": sid, "entry_pose": pose, "heading_deg": pose[2],
                        "launch_duration_min": launch_duration, **copy.deepcopy(runway_defaults)})
    distribution = {"fixed": copy.deepcopy(effective["fixres"]), "mobile": []}
    for resource in effective["moveres"]:
        item = copy.deepcopy(resource)
        item["initialLocation"] = copy.deepcopy(cat.sites[item["cspos"]]["location"])
        distribution["mobile"].append(item)
    return {
        "schema_version": 2, "name": str(layout.get("name") or layout["layoutID"]),
        "deck": copy.deepcopy(base["deck"]), "aircraft_types": types, "slots": slots,
        "rows": rows, "keypoints": copy.deepcopy(geom["keypoints"]), "runways": runways,
        "kinematics": copy.deepcopy(geom["kinematics"]), "tow": copy.deepcopy(geom["tow"]),
        "simulation": simulation, "clearance_m": geom.get("clearance_m"),
        "min_turn_radius_m": geom.get("min_turn_radius_m"), "taxi_speed_mps": geom.get("taxi_speed_mps"),
        "task_rules": rules, "fleet": fleet, "deck_aircraft": static,
        "metadata": {
            # Only present when an aircraft starts on its site with another heading.
            **({"initial_heading_deg": initial_headings} if initial_headings else {}),
            "batch": copy.deepcopy(geom.get('batch', {})),
            "staged_flow": copy.deepcopy(staged_flow),
            "static_schedule_v1": copy.deepcopy(static_profile),
            "custom_dynamics": copy.deepcopy(geom.get('custom_dynamics')),
            "required_motion_backend": 'document_custom_v1' if geom.get('custom_dynamics') else None,
            "slot_catalogue_mode": "alternatives", "two_phase_slots": {"recovery": list(staged_flow['recovery_slot_ids']) if staged_flow is not None else support_ids, "launch": launch_ids},
            "basedata": effective, "resource_distribution": distribution,
            "layout_input": {
                "source_path": source_path, "source_sha256": source_sha256,
                "batch_id": str(batch["batchID"]), "layout_id": str(layout["layoutID"]),
                "source_payload": copy.deepcopy(payload), "task_instances": task_instances,
                "generated_task_aircraft": generated_task_aircraft,
                "selected_job_ids": selected_jobs, "launch_job_ids": launch_jobs,
                "task_statuses": task_statuses,
                "availability_windows_min": {aid: [list(window) for window in windows]
                                             for aid, windows in availability_windows.items()},
                "site_availability_windows_min": {sid: [list(window) for window in windows]
                                                    for sid, windows in site_availability_windows.items()},
                "stage_intervals_min": stage_intervals,
                "flight_sites": flight_sites, "eligible_flight_sites": eligible_sites,
                "site_interference": site_interference,
                "site_min_use_intervals_min": site_min_use_intervals,
                "site_interference_enforced": site_interference_enforced,
                "site_interference_policy": (
                    "actual stationary occupancy is audited against folded/unfolded, "
                    "launch-site and landing-runway exclusions"
                ),
                "unavailable_site_ids": sorted(cat.unavailable_sites),
                "unavailable_resource_ids": sorted(cat.unavailable_resources),
                "effective_basedata_note": "metadata.basedata removes unavailable instances and site coverage; source_payload.baseData retains the complete input.",
                "capabilities": {
                    "declared_site_interference": True,
                    "inbound_recovery": any(not a["initial_slot"] for a in fleet),
                    "static_site_occupants": True, "static_free_points": True,
                    "active_on_deck_tasks": any(a["initial_slot"] for a in fleet),
                    "mixed_initial_recovery": bool(initial_aircraft and inbound_aircraft),
                    "in_progress_tasks": False,
                    "cross_aircraft_dependencies": False,
                    "time_windows": "aircraft and support-site windows",
                    "stage_intervals": "transport and departure",
                    "explicit_mobile_dispatch": simulation.get('mobile_dispatch', False),
                    "wing_changes": 'explicit resource-free operations and stateful geometry' if batch_mode else "instantaneous only; parking and towing use folded outlines, inbound/launch movements use simulation.collision_wings",
                    "engine_state": "takeoff inherently runs with engines on; independent engine-state transitions and electrical flags are unsupported",
                },
            },
        },
    }


def compile_layout_input(
    source: str | Path | dict = DEFAULT_LAYOUT_INPUT,
    *, batch_id: str | int | None = None, layout_id: str | int | None = None,
    input_format: str = "solver",
    scene: str | Path | dict | None = None,
) -> "ScenarioV2":
    """Compile one explicitly selected batch using only the single input JSON.

    ``input_format='interface'`` 时先经 :mod:`deck_rl_v2.interface_input` 用场景模板
    归一化为求解输入；默认 ``'solver'`` 保持既有行为不变。
    """
    from .scenario import scenario_from_dict

    if input_format == "interface":
        from .interface_input import load_interface_input
        source = load_interface_input(source, scene)
    elif input_format != "solver":
        raise ValueError(f"input_format 只能是 solver 或 interface，收到 {input_format!r}")
    elif scene is not None:
        raise ValueError("scene 仅在 input_format='interface' 时使用")
    raw = layout_to_scenario_dict(source, batch_id=batch_id, layout_id=layout_id)
    try:
        return scenario_from_dict(raw, path=raw["metadata"]["layout_input"]["source_path"])
    except LayoutInputError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise LayoutInputError(f"selected layout is not a valid V2 scenario: {exc}") from exc
