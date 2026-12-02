"""Build auditable BaseData mission inputs and V2 adapters for the 29-slot deck.

This adapter keeps business identifiers from BaseData.  The association of the
three demonstration silhouettes with the generic A/B/C aircraft classes is an
explicit caller-visible assumption, not a fact inferred from the source JSON.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

DEMO_TO_BASE_TYPE = {"J15": "A类飞机", "F35C": "B类飞机", "E2C": "C类飞机"}


def _nonempty(values: Any) -> list[str]:
    return [str(value) for value in (values or ()) if value]


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources(base_path: str | Path, geometry_path: str | Path) -> tuple[dict, dict]:
    base = json.loads(Path(base_path).read_text(encoding="utf-8-sig"))
    geometry = yaml.safe_load(Path(geometry_path).read_text(encoding="utf-8-sig"))
    sites = {item["ssitesID"]: item for item in base["cursite"]}
    if len(sites) != 29 or len(geometry["slots"]) != 29:
        raise ValueError("Expected the complete 29-slot BaseData and geometry")
    for slot in geometry["slots"]:
        location = sites[slot["id"]]["location"]
        if [location[key] for key in ("x", "y", "angle")] != slot["pose"]:
            raise ValueError(f"{slot['id']}: BaseData and geometry locations disagree")
    for field in ("polygon_m", "island_m"):
        if base["deck"][field] != geometry["deck"][field]:
            raise ValueError(f"BaseData and geometry {field} disagree")
    return base, geometry


def resource_distribution(base: dict) -> dict:
    """Expose actual instance coverage and tractor starts without new resources."""
    sites = {item["ssitesID"]: item for item in base["cursite"]}
    fixed = []
    for resource in base["fixres"]:
        item = copy.deepcopy(resource)
        item["coverageLocations"] = [
            {"siteID": sid, **sites[sid]["location"]} for sid in item["zwids"]
        ]
        fixed.append(item)
    mobile = []
    for resource in base["moveres"]:
        item = copy.deepcopy(resource)
        item["initialLocation"] = copy.deepcopy(sites[item["cspos"]]["location"])
        mobile.append(item)
    launch_sites = [
        copy.deepcopy(site) for site in base["cursite"] if site.get("bIsToSite")
    ]
    return {"fixed": fixed, "mobile": mobile, "launchSites": launch_sites}


def build_task_input(base: dict, demo_fleet: list[dict], count: int, provenance: dict) -> dict:
    """Create concrete aircraft/task instances in a layout-compatible envelope.

    All demonstration aircraft are inbound: pointType=0 denotes off-deck /
    unplaced, rather than an invented initial occupied parking position.
    """
    if len(demo_fleet) != count:
        raise ValueError(f"Expected {count} demo aircraft, got {len(demo_fleet)}")
    aircrafts = []
    jobs_by_type = {
        kind: [job for job in base["job"] if kind in job["vjzjTypes"]]
        for kind in DEMO_TO_BASE_TYPE.values()
    }
    for demo in demo_fleet:
        sid = str(demo["id"])
        kind = DEMO_TO_BASE_TYPE[demo["type"]]
        tasks = []
        for job in jobs_by_type[kind]:
            tasks.append({
                "taskID": f"{sid}:{job['id']}",
                "jobID": job["id"],
                "taskType": job["sname"],
                "durationMin": job["mtime"],
                "requiredResourceTypes": _nonempty(job["vneedResTypes"]),
                "trigger": [f"{sid}:{pre}" for pre in _nonempty(job["vpreJobs"])],
                "mutexTaskIDs": [f"{sid}:{mutex}" for mutex in _nonempty(job["vmutexJobs"])],
                "statue": "0", "TODotime": "", "resourceID": "",
                "auxResourceID": "", "startTime": "", "endTime": "",
                "jPeriod": job["jPeriod"], "parameter": "",
                "definition": copy.deepcopy(job),
            })
        aircrafts.append({
            "sid": sid, "stype": kind,
            "sourceDemoType": demo["type"],
            "recoveryOrder": demo["recovery_order"],
            "launchRequired": bool(demo["launch_required"]),
            "arrivalTimeMin": 3.0 + 2.0 * (int(demo["recovery_order"]) - 1),
            "vusableTimeIntervals": [], "ewingStatus": "展开",
            "scurSite": "", "pointType": 0,
            "location": None,
            "tasks": tasks,
            "preOrder": demo["recovery_order"], "postOrder": 0,
            "flightSite": "", "eligibleFlightSites": ["G17", "G18"],
            "takeoffTime": "", "landingTime": "",
        })
    return {
        "schema": "basedata-layout-mission/1",
        "schemeID": f"basedata29-{count}ac",
        "sceStartTime": "", "sceEndTime": "",
        "timeReference": {"unit": "min", "origin": "simulation start", "absoluteStart": None},
        "baseData": copy.deepcopy(base),
        "resourceDistribution": resource_distribution(base),
        "batches": [{"batchID": f"batch-{count}ac", "layouts": [{
            "layoutID": f"basedata29-{count}ac-inbound", "name": f"29阵位-{count}机回收任务",
            "init": True, "type": 2, "time": "", "order": 1,
            "aircrafts": aircrafts,
        }]}],
        "provenance": provenance,
    }


def build_v2_scenario(base: dict, geometry: dict, demo_fleet: list[dict], count: int, provenance: dict) -> dict:
    scene = copy.deepcopy(geometry)
    scene["name"] = f"basedata29_{count}ac"
    sites = {item["ssitesID"]: item for item in base["cursite"]}
    scene["aircraft_types"] = {
        DEMO_TO_BASE_TYPE[kind]: copy.deepcopy(definition)
        for kind, definition in geometry["aircraft_types"].items()
    }
    # BaseData speed values do not state a unit. Retain the proven V2 motion
    # configuration and record this interpretation rather than silently
    # asserting that these values are metres/second.
    for slot in scene["slots"]:
        slot["supported_types"] = [DEMO_TO_BASE_TYPE[kind] for kind in slot["supported_types"]]
        if sites[slot["id"]].get("bIsToSite"):
            slot["roles"] = ["launch_staging"]
        elif sites[slot["id"]].get("vfixedRes"):
            slot["roles"] = ["recovery_slot", "support_slot"]
        else:
            slot["roles"] = ["relocation_target"]
    scene["runways"] = []
    for site in base["cursite"]:
        if not site.get("bIsToSite"):
            continue
        loc = site["location"]
        scene["runways"].append({
            "id": site["ssitesID"], "entry_pose": [loc["x"], loc["y"], loc["angle"]],
            "heading_deg": loc["angle"], "launch_duration_min": 2.0,
            "width_m": 6.0, "takeoff_roll_m": 100.0, "climb_out_m": 100.0,
        })
    jobs = {job["id"]: job for job in base["job"]}
    scene["task_rules"] = {
        "durations_min": {jid: float(job["mtime"]) for jid, job in jobs.items()},
        "names": {jid: job["sname"] for jid, job in jobs.items()},
        "required_resource_types": {jid: _nonempty(job["vneedResTypes"]) for jid, job in jobs.items()},
        "precedence": {jid: _nonempty(job["vpreJobs"]) for jid, job in jobs.items()},
        "mutex": {jid: _nonempty(job["vmutexJobs"]) for jid, job in jobs.items()},
        "fixed_resources": [
            {"id": res["id"], "type": res["type"], "slot_ids": copy.deepcopy(res["zwids"])}
            for res in base["fixres"]
        ],
        "capacities": {str(res["id"]): 1 for res in base["fixres"]},
        "task_resources": {},
    }
    scene["fleet"] = []
    for demo in demo_fleet:
        kind = DEMO_TO_BASE_TYPE[demo["type"]]
        item = copy.deepcopy(demo)
        item["type"] = kind
        item["tasks"] = [job["id"] for job in base["job"] if kind in job["vjzjTypes"] and not job["bifOccupy"]]
        scene["fleet"].append(item)
    scene.pop("deck_aircraft", None)
    scene["simulation"]["max_time_min"] = 600.0
    scene.setdefault("metadata", {})["two_phase_slots"] = {
        "recovery": [f"G{i:02d}" for i in range(1, 17)],
        "launch": ["G17", "G18"],
    }
    scene["metadata"]["basedata"] = copy.deepcopy(base)
    scene["metadata"]["slot_catalogue_mode"] = "alternatives"
    scene["metadata"]["basedata_input"] = copy.deepcopy(provenance)
    scene["metadata"]["resource_distribution"] = resource_distribution(base)
    return scene


def generate_inputs(root: str | Path, output: str | Path) -> list[dict]:
    root, output = Path(root).resolve(), Path(output).resolve()
    base_path = root / ".bawooha-docs/29阵位-G编号/BaseData_29阵位_G01-G18.json"
    geometry_path = root / ".bawooha-docs/29阵位-G编号/29阵位_G01-G18.yaml"
    base, geometry = load_sources(base_path, geometry_path)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for count in (4, 10, 15):
        demo_path = root / f"configs/deck_v2_{count}ac.yaml"
        demo_fleet = yaml.safe_load(demo_path.read_text(encoding="utf-8-sig"))["fleet"]
        provenance = {
            "baseDataPath": str(base_path), "baseDataSha256": _hash(base_path),
            "geometryPath": str(geometry_path), "geometrySha256": _hash(geometry_path),
            "demoTaskPath": str(demo_path), "demoTaskSha256": _hash(demo_path),
            "demoTypeToBaseTypeAssumption": DEMO_TO_BASE_TYPE,
            "assumptions": [
                "J15=A类飞机, F35C=B类飞机, E2C=C类飞机 is an explicit scenario association, not specified by BaseData.",
                "mtime values are interpreted as minutes, consistent with the layout time fields and V2.",
                "All demo flights arrive off-deck in original recovery order; no initial deck occupants or invented placements.",
                "Use V2 geometry speed/turning configuration; BaseData speed units are unspecified.",
                "Only G01-G16 are configured support/recovery candidates; the 11 unconfigured sites get no invented resources.",
                "Only G17 and G18 with their BaseData R_TO instances are launch points; takeoff job is the runway phase, not duplicate support work.",
                "Runway width=6m, takeoff_roll=100m and climb_out=100m are V2 demonstration motion assumptions, not BaseData facts.",
                "BaseData path distances are retained as source data, not used as physical travel times for the new geometry.",
                "Mobile tractors have actual initial locations; a route must report whether physical tractor dispatch is implemented.",
            ],
        }
        canonical = build_task_input(base, demo_fleet, count, provenance)
        scene = build_v2_scenario(base, geometry, demo_fleet, count, provenance)
        canonical_path = output / f"input_{count}ac.json"
        scene_path = output / f"scenario_{count}ac.yaml"
        request_path = output / f"request_{count}ac.json"
        canonical_path.write_text(json.dumps(canonical, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        scene_path.write_text(yaml.safe_dump(scene, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
        request = {
            "schema": "deck-v2-program/1", "scenario": str(scene_path),
            "output_dir": str(root / f".bawooha-docs/experiments/basedata29-routes/artifacts/runs/v2_{count}ac"),
            "options": {"time_limit_s": 30.0, "seed": 7, "max_repairs": 2, "two_phase": True,
                        "include_images": False, "write_viewer": True, "write_figure": True},
        }
        request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summaries.append({
            "aircraft": count, "typeCounts": dict(Counter(a["type"] for a in scene["fleet"])),
            "supportTasks": sum(len(a["tasks"]) for a in scene["fleet"]),
            "allTaskInstances": sum(len(a["tasks"]) for a in canonical["batches"][0]["layouts"][0]["aircrafts"]),
            "fixedResourceInstances": len(base["fixres"]), "mobileResourceInstances": len(base["moveres"]),
            "launchSites": [r["id"] for r in scene["runways"]],
            "canonicalInput": str(canonical_path), "v2Scenario": str(scene_path), "programRequest": str(request_path),
        })
    (output / "input_manifest.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / ".bawooha-docs/basedata29任务"
    print(json.dumps(generate_inputs(args.root, output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
