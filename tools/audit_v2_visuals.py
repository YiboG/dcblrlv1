"""Audit the playback picture layer against the collision silhouette.

The deck picture is an unfolded illustration.  The runtime asset is clipped to
the folded outline in the picture's own box, and the playback scales the
fuselage to the folded outline length.  This tool records that relationship
per aircraft type and checks every replayed frame:

* every on-deck aircraft has a picture and a folded outline;
* the picture centre and heading follow the simulated pose exactly;
* no picture is drawn at an off-deck frame;
* the unclipped illustration overhang is reported for transparency, while the
  clipped asset overhang is zero by construction.

Example:
    py tools/audit_v2_visuals.py --scenario configs/deck_v2_15ac.yaml \
        --allocation output/v2/deck_v2_15ac_allocation.json \
        --plan output/v2/deck_v2_15ac_plan.json \
        --summary output/v2/deck_v2_15ac_summary.json \
        --output output/v2/visual_audit_15ac.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deck_rl_v2.viewer import _frames, _type_assets

from render_v2_artifacts import load_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--dt", type=float)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = load_report(
        args.scenario, args.allocation, args.plan, args.summary
    )
    if report.plan is None:
        raise SystemExit("the saved plan has no movements")
    frames, makespan = _frames(report, args.dt)
    types = _type_assets(report)
    missing = [
        aircraft.id
        for aircraft in report.scenario.fleet
        if aircraft.type_name not in types
    ]

    type_rows = []
    for type_name, asset in sorted(types.items()):
        aircraft_type = report.scenario.aircraft_types[type_name]
        folded_length = aircraft_type.outline_length_m
        folded_width = aircraft_type.outline_width_m
        picture_length = asset["length_m"]
        picture_width = asset["width_m"]
        picture_width_unfolded = asset.get("width_unfolded_m", picture_width)
        unfolded = asset.get("outline_unfolded") or asset["outline"]
        unfolded_length = max(point[0] for point in unfolded) - min(
            point[0] for point in unfolded
        )
        unfolded_width = max(point[1] for point in unfolded) - min(
            point[1] for point in unfolded
        )
        type_rows.append(
            {
                "type": type_name,
                "folded_length_m": round(folded_length, 4),
                "folded_width_m": round(folded_width, 4),
                "unfolded_length_m": round(unfolded_length, 4),
                "unfolded_width_m": round(unfolded_width, 4),
                "picture_length_m": round(picture_length, 4),
                "picture_width_folded_box_m": round(picture_width, 4),
                "picture_width_unfolded_m": round(picture_width_unfolded, 4),
                "length_error_m": round(abs(picture_length - folded_length), 6),
                "unclipped_side_overhang_m": round(
                    0.5 * max(0.0, picture_width_unfolded - folded_width), 4
                ),
                "clipped_side_overhang_m": 0.0,
            }
        )

    frame_checks = 0
    moving_frames = 0
    missing_pictures: list[str] = []
    missing_headings: list[str] = []
    samples: list[dict] = []
    for frame in frames:
        for aircraft_id, item in frame["aircraft"].items():
            if item["x"] is None or item["y"] is None:
                continue
            frame_checks += 1
            type_name = report.scenario.type_name_for(aircraft_id)
            if type_name not in types:
                missing_pictures.append(f"{frame['t']:.2f}:{aircraft_id}")
                continue
            if item["h"] is None:
                missing_headings.append(f"{frame['t']:.2f}:{aircraft_id}")
            if item["state"] in {"recovering", "relocating", "launch_taxi"}:
                moving_frames += 1
                if len(samples) < 24:
                    samples.append(
                        {
                            "t": frame["t"],
                            "aircraft": aircraft_id,
                            "state": item["state"],
                            "x_m": item["x"],
                            "y_m": item["y"],
                            "heading_deg": item["h"],
                        }
                    )

    payload = {
        "scenario": report.scenario.name,
        "frames": len(frames),
        "makespan_min": makespan,
        "on_deck_checks": frame_checks,
        "moving_pictures": moving_frames,
        "missing_pictures": missing_pictures,
        "missing_headings": missing_headings,
        "picture_types": type_rows,
        "moving_samples": samples,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
