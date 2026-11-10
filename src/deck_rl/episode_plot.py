"""Episode-level SVG: every movement path, parking pose and support timeline.

The layout drawing shows where aircraft *may* park.  This module shows what a
completed episode actually did: recovery taxis, towing moves, launch taxis,
the final aircraft footprints at their parking sites, the runway exits and a
per-aircraft schedule strip.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from .config import ScenarioConfig
from .domain import Pose
from .geometry import aircraft_polygon

__all__ = ["write_episode_svg"]

_AIRCRAFT_COLORS = {
    "P01": "#dc2626",
    "P02": "#2563eb",
    "P03": "#16a34a",
    "P04": "#ea580c",
    "P05": "#7c3aed",
    "P06": "#9333ea",
    "P07": "#0e7490",
    "P08": "#b45309",
    "BLOCK1": "#f59e0b",
    "FIXED1": "#64748b",
}
_TASK_COLORS = {
    "fuel": "#fbbf24",
    "disarm": "#f87171",
    "arm": "#fb923c",
    "ins": "#60a5fa",
}
_MOVEMENT_STYLE = {
    "recovery_taxi": ("solid", None, "recovery taxi"),
    "relocate": ("dashed", "7 4", "towing"),
    "launch_taxi_and_takeoff": ("dashdot", "8 3 2 3", "launch taxi"),
}


def write_episode_svg(
    config: ScenarioConfig,
    schedule: Mapping[str, Any],
    path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render one completed schedule as a deck map plus a time strip."""

    path = Path(path)
    min_x, min_y, max_x, max_y = config.deck_bounds_m
    width, height = max_x - min_x, max_y - min_y
    scale = 1000.0 / max(width, height)
    left, top, margin = 20.0, 96.0, 20.0
    map_height = height * scale
    records = list(schedule.get("records", []))
    makespan = float(schedule.get("makespan_min") or 0.0)
    axis_max = max(5.0, math.ceil(makespan / 5.0) * 5.0)

    def project(x: float, y: float) -> tuple[float, float]:
        return (left + (x - min_x) * scale, top + (y - min_y) * scale)

    def points_of(sequence) -> str:
        return " ".join(
            f"{px:.2f},{py:.2f}" for px, py in (project(x, y) for x, y in sequence)
        )

    def color_for(aircraft_id: str) -> str:
        return _AIRCRAFT_COLORS.get(aircraft_id, "#334155")

    aircraft_rows = sorted({record["aircraft_id"] for record in records})
    row_count = max(1, len(aircraft_rows))
    movements = [
        record
        for record in records
        if record.get("operation") in _MOVEMENT_STYLE and len(record.get("path") or []) >= 2
    ]
    movements.sort(key=lambda record: (record["start_min"], record["aircraft_id"]))
    table_top = top + map_height + 28.0
    table_height = 24.0 + len(movements) * 16.0
    timeline_top = table_top + table_height + 28.0
    timeline_height = 52.0 + row_count * 20.0
    legend_top = timeline_top + timeline_height + 14.0
    canvas_width = 1000.0 + 2 * margin
    canvas_height = legend_top + 58.0

    title_text = title or f"{schedule.get('scenario', config.name)} · {schedule.get('status', '')}"
    status_text = (
        f"status={schedule.get('status')} · makespan={makespan:.2f} min · "
        f"recovery done={schedule.get('recovery_completed_at_min')} · "
        f"launch barrier={schedule.get('launch_barrier_open')}"
    )

    parked_summary: list[str] = []
    launched_summary: list[str] = []
    for aircraft in config.aircraft:
        view = schedule.get("aircraft", {}).get(aircraft.id, {})
        if view.get("state") == "launched":
            launch = next(
                (
                    record
                    for record in reversed(records)
                    if record["aircraft_id"] == aircraft.id
                    and record.get("operation") == "launch_taxi_and_takeoff"
                ),
                None,
            )
            target = launch["target"] if launch else "?"
            end = float(launch["end_min"]) if launch else 0.0
            launched_summary.append(f"{aircraft.id} → {target} t={end:.2f}")
        elif view.get("state") == "parked" and view.get("site"):
            ends = [
                float(record["end_min"])
                for record in records
                if record["aircraft_id"] == aircraft.id and record.get("path")
            ]
            parked_summary.append(
                f"{aircraft.id} @ {view['site']} t={max(ends) if ends else 0.0:.2f}"
            )
        elif aircraft.fixed:
            parked_summary.append(f"{aircraft.id} 固定位 t=0")
    parked_text = "；".join(parked_summary) if parked_summary else "无"
    launched_text = "；".join(launched_summary) if launched_summary else "无"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width:.0f}" '
        f'height="{canvas_height:.0f}" viewBox="0 0 {canvas_width:.0f} {canvas_height:.0f}" '
        'font-family="Microsoft YaHei, Arial, sans-serif">',
        '<defs>',
        '<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" '
        'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#334155"/></marker>',
        '<marker id="arrow-launch" markerWidth="8" markerHeight="8" refX="7" refY="4" '
        'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#0f766e"/></marker>',
        '</defs>',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{left:.2f}" y="24" font-size="15" font-weight="bold" '
        f'fill="#0f172a">{title_text}</text>',
        f'<text x="{left:.2f}" y="42" font-size="10.5" fill="#475569">{status_text}</text>',
        f'<text x="{left:.2f}" y="61" font-size="10" fill="#334155">'
        f'最终停放 / parked: {parked_text}</text>',
        f'<text x="{left:.2f}" y="77" font-size="10" fill="#334155">'
        f'已放飞 / launched: {launched_text}</text>',
        f'<polygon points="{points_of(config.deck_polygon)}" fill="#ffffff" '
        'stroke="#334155" stroke-width="2"/>',
    ]

    zone_colors = {
        "bow_recovery": "#dbeafe",
        "starboard_transition": "#dcfce7",
        "stern_transition": "#fef3c7",
    }
    for zone, polygon in config.parking_zones.items():
        parts.append(
            f'<polygon points="{points_of(polygon)}" '
            f'fill="{zone_colors.get(zone, "#e2e8f0")}" fill-opacity="0.45" '
            'stroke="#cbd5e1" stroke-width="0.8"/>'
        )
        cx = sum(point[0] for point in polygon) / len(polygon)
        cy = sum(point[1] for point in polygon) / len(polygon)
        px, py = project(cx, cy)
        parts.append(
            f'<text x="{px:.2f}" y="{py:.2f}" font-size="10" fill="#94a3b8" '
            f'text-anchor="middle">{zone}</text>'
        )
    for obstacle in config.deck_obstacles.values():
        parts.append(
            f'<polygon points="{points_of(obstacle)}" fill="#94a3b8" '
            'fill-opacity="0.75" stroke="#475569"/>'
        )
    if config.layout is not None:
        for corridor_id, corridor in config.layout.corridors.items():
            parts.append(
                f'<polyline points="{points_of(corridor.points_m)}" fill="none" '
                'stroke="#fdba74" stroke-width="7" stroke-opacity="0.35"/>'
            )
    for site in config.sites.values():
        if site.source != "sampled":
            continue
        px, py = project(site.pose.x, site.pose.y)
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.2" fill="#94a3b8" '
            'fill-opacity="0.55"/>'
        )

    # ----------------------------------------------------------- runway axis
    for runway in config.runways.values():
        ex, ey = project(runway.entry_pose.x, runway.entry_pose.y)
        ox, oy = project(runway.pose.x, runway.pose.y)
        parts.append(
            f'<line x1="{ex:.2f}" y1="{ey:.2f}" x2="{ox:.2f}" y2="{oy:.2f}" '
            'stroke="#0f766e" stroke-width="2" stroke-dasharray="4 3" stroke-opacity="0.7"/>'
        )
        parts.append(
            f'<text x="{ox + 5:.2f}" y="{oy - 5:.2f}" font-size="9" fill="#115e59">{runway.id}</text>'
        )

    # ------------------------------------------------------- movement paths
    badge_positions: list[tuple[float, float]] = []
    for sequence, record in enumerate(movements, start=1):
        operation = record.get("operation", "")
        path_points = record.get("path") or []
        aircraft_id = record["aircraft_id"]
        color = color_for(aircraft_id)
        _, dash, _ = _MOVEMENT_STYLE[operation]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        projected = [project(point[0], point[1]) for point in path_points]
        parts.append(
            f'<polyline points="{" ".join(f"{px:.2f},{py:.2f}" for px, py in projected)}" '
            f'fill="none" stroke="{color}" stroke-width="2.4" stroke-opacity="0.9" '
            f'stroke-linejoin="round"{dash_attr} marker-end="url(#arrow)"/>'
        )
        start_x, start_y = projected[0]
        end_x, end_y = projected[-1]
        parts.append(
            f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" r="3" fill="{color}"/>'
        )
        parts.append(
            f'<rect x="{end_x - 3:.2f}" y="{end_y - 3:.2f}" width="6" height="6" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
        )
        if operation == "launch_taxi_and_takeoff" and record.get("target") in config.runways:
            runway = config.runways[record["target"]]
            tx, ty = project(runway.pose.x, runway.pose.y)
            angle = math.atan2(ty - end_y, tx - end_x)
            off_x = tx + 18.0 * math.cos(angle)
            off_y = ty + 18.0 * math.sin(angle)
            parts.append(
                f'<line x1="{tx:.2f}" y1="{ty:.2f}" x2="{off_x:.2f}" y2="{off_y:.2f}" '
                'stroke="#0f766e" stroke-width="2.2" marker-end="url(#arrow-launch)"/>'
            )
        label_x, label_y = _polyline_midpoint(projected)
        badge_x, badge_y = _place_badge((label_x, label_y), badge_positions)
        if (badge_x, badge_y) != (label_x, label_y):
            parts.append(
                f'<line x1="{label_x:.2f}" y1="{label_y:.2f}" x2="{badge_x:.2f}" '
                f'y2="{badge_y:.2f}" stroke="{color}" stroke-width="0.8" stroke-opacity="0.6"/>'
            )
        parts.append(
            f'<circle cx="{badge_x:.2f}" cy="{badge_y:.2f}" r="7" fill="{color}" '
            'stroke="#ffffff" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{badge_x:.2f}" y="{badge_y + 3:.2f}" font-size="8" font-weight="bold" '
            f'fill="#ffffff" text-anchor="middle">{sequence}</text>'
        )

    # ------------------------------------------------------ movement table
    parts.append(
        f'<text x="{left:.2f}" y="{table_top - 7:.2f}" font-size="11" font-weight="bold" '
        'fill="#0f172a">移动明细 / movements (simulation minutes)</text>'
    )
    header_y = table_top + 8.0
    for x, label in (
        (left, "#"),
        (left + 26, "aircraft"),
        (left + 92, "operation"),
        (left + 250, "start–end (min)"),
        (left + 380, "target / destination"),
    ):
        parts.append(
            f'<text x="{x:.2f}" y="{header_y:.2f}" font-size="9" font-weight="bold" '
            f'fill="#475569">{label}</text>'
        )
    for sequence, record in enumerate(movements, start=1):
        y = table_top + 24.0 + (sequence - 1) * 16.0
        operation = record.get("operation", "")
        operation_label = _MOVEMENT_STYLE[operation][2]
        target = record.get("target") or ""
        time_text = f'{record["start_min"]:.2f}–{record["end_min"]:.2f}'
        color = color_for(record["aircraft_id"])
        for x, text, fill, bold in (
            (left, str(sequence), color, True),
            (left + 26, record["aircraft_id"], color, False),
            (left + 92, operation_label, "#334155", False),
            (left + 250, time_text, "#334155", False),
            (left + 380, str(target), "#334155", False),
        ):
            weight = ' font-weight="bold"' if bold else ""
            parts.append(
                f'<text x="{x:.2f}" y="{y:.2f}" font-size="9" fill="{fill}"{weight}>{text}</text>'
            )

    # -------------------------------------- initial and final aircraft poses
    def footprint_points(aircraft, pose: Pose) -> str:
        aircraft_type = config.aircraft_types[aircraft.type_name]
        polygon = aircraft_polygon(pose, aircraft_type, 0.0)
        return " ".join(
            f"{px:.2f},{py:.2f}" for px, py in (project(x, y) for x, y in polygon)
        )

    def final_pose(aircraft_id: str) -> tuple[Pose | None, str, float | None]:
        view = schedule.get("aircraft", {}).get(aircraft_id, {})
        if view.get("state") == "launched":
            launch_end = next(
                (
                    float(record["end_min"])
                    for record in reversed(records)
                    if record["aircraft_id"] == aircraft_id
                    and record.get("operation") == "launch_taxi_and_takeoff"
                ),
                None,
            )
            return None, "launched", launch_end
        site_id = view.get("site")
        if site_id and site_id in config.sites:
            site = config.sites[site_id]
            heading = site.pose.heading_deg
            for record in reversed(records):
                if record["aircraft_id"] != aircraft_id or not record.get("path"):
                    continue
                last = record["path"][-1]
                heading = last[2] if len(last) > 2 else heading
                return Pose(last[0], last[1], heading), f"@ {site_id}", float(record["end_min"])
            return site.pose, f"@ {site_id}", None
        for record in reversed(records):
            if record["aircraft_id"] == aircraft_id and record.get("path"):
                last = record["path"][-1]
                if len(last) > 2:
                    return Pose(last[0], last[1], last[2]), "final pose", float(record["end_min"])
        return None, "", None

    for aircraft in config.aircraft:
        color = color_for(aircraft.id)
        pose = aircraft.initial_pose
        if pose is None and aircraft.initial_site:
            pose = config.sites[aircraft.initial_site].pose
        if pose is not None:
            parts.append(
                f'<polygon points="{footprint_points(aircraft, pose)}" fill="{color}" '
                f'fill-opacity="0.10" stroke="{color}" stroke-width="1" stroke-dasharray="3 2"/>'
            )
            px, py = project(pose.x, pose.y)
            parts.append(
                f'<text x="{px + 4:.2f}" y="{py - 4:.2f}" font-size="9" fill="{color}">'
                f'{aircraft.id} initial t=0</text>'
            )
        parked, tag, completion = final_pose(aircraft.id)
        if parked is None:
            # Launched aircraft are summarised in the top status panel with
            # their runway and launch time; the teal arrow marks the takeoff.
            continue
        parts.append(
            f'<polygon points="{footprint_points(aircraft, parked)}" fill="{color}" '
            f'fill-opacity="0.28" stroke="{color}" stroke-width="1.6"/>'
        )
        px, py = project(parked.x, parked.y)
        heading_label = f"h={parked.heading_deg:.0f}°"
        time_label = f"t={completion:.2f}" if completion is not None else ""
        parts.append(
            f'<text x="{px + 10:.2f}" y="{py + 14:.2f}" font-size="10" fill="{color}">'
            f'{aircraft.id} {tag} {time_label} {heading_label}</text>'
        )

    entry = config.ideal_recovery_pose
    ex, ey = project(entry.x, entry.y)
    parts.append(
        f'<circle cx="{ex:.2f}" cy="{ey:.2f}" r="6" fill="none" '
        'stroke="#dc2626" stroke-width="2"/>'
    )
    parts.append(
        f'<text x="{ex + 8:.2f}" y="{ey + 4:.2f}" font-size="9" fill="#b91c1c">recovery entry</text>'
    )

    # -------------------------------------------------------------- timeline
    strip_left = 92.0
    strip_width = 1000.0 - strip_left
    time_scale = strip_width / axis_max

    def time_x(value: float) -> float:
        return left + strip_left + value * time_scale

    parts.append(
        f'<text x="{left:.2f}" y="{timeline_top - 12:.2f}" font-size="12" '
        'font-weight="bold" fill="#0f172a">时间线 / per-aircraft schedule</text>'
    )
    for tick in range(0, int(axis_max) + 1, 5):
        tx = time_x(tick)
        parts.append(
            f'<line x1="{tx:.2f}" y1="{timeline_top:.2f}" x2="{tx:.2f}" '
            f'y2="{timeline_top + 12 + row_count * 20:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.2f}" y="{timeline_top + 26 + row_count * 20:.2f}" font-size="9" '
            f'fill="#64748b" text-anchor="middle">{tick}</text>'
        )
    parts.append(
        f'<text x="{left + strip_left + strip_width / 2:.2f}" '
        f'y="{timeline_top + 42 + row_count * 20:.2f}" font-size="9" fill="#64748b" '
        'text-anchor="middle">仿真时间 / simulation time (min)</text>'
    )
    for row_index, aircraft_id in enumerate(aircraft_rows):
        y = timeline_top + 4 + row_index * 20
        parts.append(
            f'<text x="{left:.2f}" y="{y + 10:.2f}" font-size="10" '
            f'fill="{color_for(aircraft_id)}">{aircraft_id}</text>'
        )
        for record in records:
            if record["aircraft_id"] != aircraft_id:
                continue
            operation = record.get("operation", "")
            start = float(record["start_min"])
            end = float(record["end_min"])
            if end <= start:
                continue
            x0 = time_x(start)
            x1 = time_x(end)
            bar_width = max(2.0, x1 - x0)
            if operation in _TASK_COLORS:
                fill = _TASK_COLORS[operation]
                label = operation
            elif operation in _MOVEMENT_STYLE:
                fill = color_for(aircraft_id)
                label = {"recovery_taxi": "taxi", "relocate": "tow",
                         "launch_taxi_and_takeoff": "launch"}[operation]
            else:
                fill = "#cbd5e1"
                label = operation
            parts.append(
                f'<rect x="{x0:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="12" '
                f'fill="{fill}" fill-opacity="0.85" stroke="#ffffff" stroke-width="0.6"/>'
            )
            if bar_width >= 26:
                text_color = "#ffffff" if operation in _MOVEMENT_STYLE else "#1e293b"
                parts.append(
                    f'<text x="{x0 + 2:.2f}" y="{y + 9:.2f}" font-size="7.5" '
                    f'fill="{text_color}">{label}</text>'
                )

    # ---------------------------------------------------------------- legend
    legend_items = [
        ("aircraft", "Aircraft colours"),
        ("path-style", "solid=recovery, dashed=tow, dashdot=launch"),
        ("footprint", "final footprint at parked site"),
        ("task", "task bars: fuel/disarm/arm/ins"),
        ("takeoff", "teal arrow: runway takeoff"),
    ]
    parts.append(
        f'<text x="{left:.2f}" y="{legend_top:.2f}" font-size="11" font-weight="bold" '
        'fill="#0f172a">图例 / legend</text>'
    )
    for index, (kind, label) in enumerate(legend_items):
        y = legend_top + 18 + index * 14
        if kind == "aircraft":
            for offset, aircraft_id in enumerate(aircraft_rows):
                x = left + 150 + offset * 84
                parts.append(
                    f'<line x1="{x:.2f}" y1="{y - 3:.2f}" x2="{x + 14:.2f}" '
                    f'y2="{y - 3:.2f}" stroke="{color_for(aircraft_id)}" stroke-width="3"/>'
                )
                parts.append(
                    f'<text x="{x + 18:.2f}" y="{y:.2f}" font-size="9" '
                    f'fill="#334155">{aircraft_id}</text>'
                )
            continue
        parts.append(
            f'<text x="{left + 150:.2f}" y="{y:.2f}" font-size="9" fill="#334155">{label}</text>'
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _place_badge(
    midpoint: tuple[float, float], occupied: list[tuple[float, float]]
) -> tuple[float, float]:
    """Place a numbered badge near a path midpoint without overlapping others."""

    candidates = (
        (0.0, -16.0),
        (18.0, -6.0),
        (18.0, 10.0),
        (0.0, 17.0),
        (-18.0, 10.0),
        (-18.0, -6.0),
        (28.0, 0.0),
        (-28.0, 0.0),
        (26.0, -18.0),
        (26.0, 18.0),
        (-26.0, 18.0),
        (-26.0, -18.0),
    )
    for dx, dy in candidates:
        x, y = midpoint[0] + dx, midpoint[1] + dy
        if all(abs(x - ox) > 16.0 or abs(y - oy) > 16.0 for ox, oy in occupied):
            occupied.append((x, y))
            return x, y
    occupied.append(midpoint)
    return midpoint


def _polyline_midpoint(points: list[tuple[float, float]]) -> tuple[float, float]:
    if len(points) < 2:
        return points[0] if points else (0.0, 0.0)
    lengths = [
        math.hypot(right[0] - left[0], right[1] - left[1])
        for left, right in zip(points, points[1:])
    ]
    total = sum(lengths)
    if total <= 1e-9:
        return points[0]
    target = total / 2.0
    walked = 0.0
    for (left, right), length in zip(zip(points, points[1:]), lengths):
        if walked + length >= target:
            ratio = (target - walked) / max(length, 1e-9)
            return (
                left[0] + (right[0] - left[0]) * ratio,
                left[1] + (right[1] - left[1]) * ratio,
            )
        walked += length
    return points[-1]
