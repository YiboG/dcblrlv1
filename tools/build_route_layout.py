"""Export a branch layout once, then reuse its JSON without Git or YAML."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = ROOT / "configs/route_layouts/deck_layout_jn.json"


def export_layout(ref: str) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    source = "configs/deck_v2_291x70.yaml"
    raw = yaml.safe_load(subprocess.check_output(["git", "show", f"{commit}:{source}"], cwd=ROOT))
    return {
        "schema": "route-layout/1",
        "source": {"ref": ref, "commit": commit, "path": source},
        "units": {"length": "m", "angle": "rad"},
        "deck": raw["deck"]["polygon_m"],
        "anchors": [[*s["pose"][:2], math.radians(s["pose"][2]), s["id"], 1] for s in raw["slots"]],
        "obstacles": [{"id": "island", "name": "舰岛", "soft": False, "type": "不可移动", "boundary": raw["deck"]["island_m"]}],
        "slot_envelopes": [{"id": s["id"], "length_m": s.get("envelope_length_m", 22.0), "width_m": s.get("envelope_width_m", 12.0)} for s in raw["slots"]],
        "display": {
            "slots": [{"id": s["id"], "length_m": s.get("envelope_length_m", 22.0), "width_m": s.get("envelope_width_m", 12.0), "launch": "launch_slot" in s.get("roles", [])} for s in raw["slots"]],
            "keypoints": [{"id": k["id"], "pose": [*k["pose"][:2], math.radians(k["pose"][2])]} for k in raw.get("keypoints", [])],
            "runways": [{"id": k["id"], "pose": [*k["entry_pose"][:2], math.radians(k["entry_pose"][2])]} for k in raw.get("runways", [])],
        },
        "aircraft_types": {name: {
            "type": name,
            "boundary_0": item["unfolded_outline_points_m"],
            "boundary_1": item["outline_points_m"],
            "min_radius": item["min_turn_radius_m"],
            "max_speed": item.get("speed_mps", raw["taxi_speed_mps"]),
            "min_speed": 0, "acceleration": 0.2, "angle": 0, "wings": "folded",
        } for name, item in raw["aircraft_types"].items()},
    }


def build_input(layout: dict, start: str, goal: str, aircraft_type: str, mode: int = 1) -> dict:
    ids = {row[3] for row in layout["anchors"]}
    if start not in ids or goal not in ids:
        raise ValueError("start/goal must identify a parking anchor in this layout")
    return {
        "aircraft": copy.deepcopy(layout["aircraft_types"][aircraft_type]),
        "anchors": copy.deepcopy(layout["anchors"]),
        "anchors_obstacles": [],
        "deck": copy.deepcopy(layout["deck"]),
        "obstacles": copy.deepcopy(layout["obstacles"]),
        "start": start, "goal": goal, "mode": mode,
        "layout_source": copy.deepcopy(layout["source"]),
        "display": copy.deepcopy(layout.get("display", {})),
    }


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ref", help="Explicitly refresh layout from a Git branch/commit")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--output", type=Path, default=ROOT / "examples/route/deck_layout_jn_input.json")
    parser.add_argument("--start", default="R201")
    parser.add_argument("--goal", default="BW01")
    parser.add_argument("--aircraft-type", default="F35C", choices=("J15", "F35C", "E2C"))
    parser.add_argument("--mode", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    layout = export_layout(args.source_ref) if args.source_ref else json.loads(args.layout.read_text(encoding="utf-8"))
    payload = build_input(layout, args.start, args.goal, args.aircraft_type, args.mode)
    from deck_rl_v2.route import RouteRequest
    RouteRequest.from_dict(payload)
    if args.source_ref:
        write_json(args.layout, layout)
    write_json(args.output, payload)
    print(args.output)


if __name__ == "__main__":
    main()
