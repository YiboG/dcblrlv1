"""Read launch-start evidence from a saved original-interface document."""

from dataclasses import dataclass
from datetime import datetime

from workstation_exchange.audit import timestamp

from .layout_input import _array, _flag, _identity, _object


@dataclass(frozen=True)
class LaunchStart:
    time: datetime
    # A compact candidate names a baseline task instance and inherits its template.
    template_id: str | None


def parse_start(value: str) -> datetime:
    """Read an absolute exchange timestamp, preserving its full precision."""
    if not isinstance(value, str):
        raise ValueError("expected an absolute timestamp string")
    return timestamp(value)


def _rows(record, field):
    for value in _array(record.get(field), field):
        yield _object(value, field)


def _job_catalogue(data):
    by_id, by_type = {}, {}
    for job in _rows(data, "job"):
        jid = _identity(job.get("id"), "job.id")
        name = _identity(job.get("sname"), "job.sname")
        if jid in by_id:
            raise ValueError(f"duplicate job template {jid!r}")
        by_id[jid] = _flag(job.get("bifOccupy"), f"job[{jid}].bifOccupy")
        for kind in _array(job.get("vjzjTypes"), f"job[{jid}].vjzjTypes"):
            key = (_identity(kind, "vjzjTypes"), name)
            by_type.setdefault(key, []).append(jid)
    return by_id, by_type


def parse_plan(payload: dict) -> dict[tuple[str, str], LaunchStart]:
    """Key each launch by the source aircraft and task instance identifiers.

    The original export identifies a job template by aircraft type and task
    name. A layout is a snapshot; matching copies of an instance count once.
    Aircraft-level takeoffTime can signal a missing task but never supplies
    that task's start time.
    """
    doc = _object(payload, "plan")
    by_id, by_type = _job_catalogue(_object(doc.get("baseData"), "baseData"))
    starts = {}
    instances = {}
    expected_aircraft = set()
    batches = _array(doc.get("batches"), "batches")
    if not batches:
        raise ValueError("no batches in plan")
    for batch_index, batch in enumerate(batches):
        layouts = _array(_object(batch, "batch").get("layouts"), "layouts")
        if not layouts:
            raise ValueError("no layouts in batch")
        for layout in layouts:
            aircraft_here, tasks_here = set(), set()
            for aircraft in _rows(_object(layout, "layout"), "aircrafts"):
                aid = _identity(aircraft.get("sid"), "aircraft.sid")
                kind = _identity(aircraft.get("stype"), f"{aid}.stype")
                if aid in aircraft_here:
                    raise ValueError(f"duplicate aircraft {aid!r} in one layout")
                aircraft_here.add(aid)
                if aircraft.get("takeoffTime") not in (None, "") or aircraft.get("launchRequired") is True:
                    expected_aircraft.add(aid)
                for task in _rows(aircraft, "tasks"):
                    tid = _identity(task.get("taskID"), f"{aid}.taskID")
                    if tid in tasks_here:
                        raise ValueError(f"duplicate taskID {tid!r} in one layout")
                    tasks_here.add(tid)
                    name = _identity(task.get("taskType"), f"{tid}.taskType")
                    matches = by_type.get((kind, name), [])
                    raw_jid = task.get("jobID")
                    if raw_jid not in (None, ""):
                        jid = _identity(raw_jid, f"{tid}.jobID")
                        if jid not in matches:
                            raise ValueError(f"jobID conflicts with aircraft/task type for {tid!r}")
                    elif len(matches) == 1:
                        jid = matches[0]
                    else:
                        raise ValueError(f"missing or ambiguous template for {tid!r}: {(kind, name)!r}")
                    signature = (batch_index, aid, jid)
                    if instances.setdefault(tid, signature) != signature:
                        raise ValueError(f"conflicting task identity {tid!r}")
                    if by_id[jid]:
                        key = (aid, tid)
                        try:
                            start = parse_start(task.get("startTime"))
                        except ValueError as exc:
                            raise ValueError(f"{tid}.startTime: {exc}") from exc
                        record = LaunchStart(start, jid)
                        if starts.setdefault(key, record) != record:
                            raise ValueError(f"conflicting launch startTime for {tid!r}")
    missing = expected_aircraft - {aid for aid, _ in starts}
    if missing:
        raise ValueError(f"missing launch task evidence for aircraft {sorted(missing)}")
    return starts
