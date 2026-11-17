"""SVG drawing for a V2 allocation: deck, slots, paths and support timeline."""

from __future__ import annotations

import base64
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from .geometry import aircraft_polygon, deck_polygon, island_polygon, slot_envelope
from .labels import (
    LEGEND_ISLAND,
    LEGEND_LAUNCH,
    LEGEND_LAUNCH_TAXI,
    LEGEND_RECOVERY,
    LEGEND_RELOCATION,
    TASK_COLORS,
    TASK_LABELS,
    TASK_ORDER,
    keypoint_label,
    outcome_label,
    runway_label,
)
from .pipeline import ScenarioReport


_AIRCRAFT_COLORS = [
    "#dc2626",
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#7c3aed",
    "#9333ea",
    "#0e7490",
    "#b45309",
    "#be123c",
    "#1d4ed8",
    "#15803d",
    "#c2410c",
    "#6d28d9",
    "#a21caf",
    "#0f766e",
]

_TASK_COLORS = TASK_COLORS
_GENERIC_TASK_COLORS = (
    "#a16207", "#be123c", "#c2410c", "#1d4ed8", "#047857", "#7e22ce",
    "#0e7490", "#b45309", "#9f1239", "#4d7c0f", "#4338ca", "#0369a1",
    "#a21caf", "#15803d", "#6d28d9", "#b91c1c", "#854d0e", "#0f766e",
)

_WIDTH = 1320
_MARGIN = 24
_GANTT_ROW = 17
_LABEL_WIDTH = 132
_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "aircraft"


@lru_cache(maxsize=1)
def aircraft_image_manifest() -> dict[str, dict[str, Any]]:
    """Load the normalised aircraft pictures and inline them as data URIs."""

    manifest_path = _ASSETS / "manifest.json"
    if not manifest_path.exists():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest: dict[str, dict[str, Any]] = {}
    for name, item in raw.items():
        image_name = item.get("image_folded") or item["image"]
        image_path = _ASSETS / str(image_name)
        if not image_path.exists():
            image_path = _ASSETS / str(item["image"])
        if not image_path.exists():
            continue
        payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
        original_path = _ASSETS / str(item["image"])
        original_payload = (
            base64.b64encode(original_path.read_bytes()).decode("ascii")
            if original_path.exists()
            else payload
        )
        manifest[name] = {
            **item,
            "href": f"data:image/png;base64,{payload}",
            "href_unfolded": f"data:image/png;base64,{original_payload}",
        }
    return manifest


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _fmt(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _polygon_points(points: Any, xs: Any, ys: Any) -> str:
    return " ".join(f"{xs(x):.2f},{ys(y):.2f}" for x, y in points.exterior.coords[:-1])


def _task_presentation(scenario) -> tuple[tuple[str, ...], dict[str, str], dict[str, str]]:
    """Use scenario task definitions while preserving the legacy legend/order."""
    actual = tuple(dict.fromkeys(task for aircraft in scenario.fleet for task in aircraft.tasks))
    generic = tuple(task for task in actual if task not in TASK_ORDER)
    order = tuple(task for task in TASK_ORDER if not generic or task in actual) + generic
    names = {**TASK_LABELS, **scenario.task_rules.names}
    # BaseData definitions contain every aircraft class, so colours remain
    # stable when a flight list uses only a subset of those classes.
    keys = sorted((set(scenario.task_rules.names) | set(generic)) - set(TASK_ORDER))
    colors = dict(TASK_COLORS)
    colors.update({key: _GENERIC_TASK_COLORS[index % len(_GENERIC_TASK_COLORS)]
                   for index, key in enumerate(keys)})
    return order, names, colors


def aircraft_image_box(
    aircraft_type,
    image: dict[str, Any],
    *,
    image_max_m: float | None = None,
    form: str = "folded",
) -> tuple[float, float]:
    """Return the picture box (length along heading, width across) in metres.

    The illustration is an unfolded top view.  Scaling its fuselage to the
    folded outline length keeps nose, tail and heading aligned with the real
    silhouette; the wings then extend beyond the folded width, which is what
    the unfolded illustration is meant to show.  ``image_max_m`` restores the
    old icon behaviour (longest side capped in metres).
    """

    aspect = float(image["aspect_width_over_height"])
    if image_max_m is not None:
        if aspect >= 1.0:
            width_m = image_max_m
            height_m = width_m / aspect
        else:
            height_m = image_max_m
            width_m = height_m * aspect
        return height_m, width_m
    length_m = aircraft_type.outline_length_m
    if form == "unfolded" and aircraft_type.unfolded_span_m > 0.0:
        return length_m, aircraft_type.unfolded_span_m
    return length_m, length_m * aspect


def write_layout_svg(
    report: ScenarioReport,
    path: str | Path,
    *,
    include_images: bool = True,
    image_max_m: float | None = None,
) -> Path:
    scenario = report.scenario
    plan = report.plan
    deck = deck_polygon(scenario)
    island = island_polygon(scenario)
    minx, miny, maxx, maxy = deck.bounds
    span_x = maxx - minx
    span_y = maxy - miny
    deck_width = _WIDTH - 2 * _MARGIN
    scale = deck_width / span_x
    deck_height = span_y * scale
    deck_bottom = _MARGIN + deck_height

    def xs(x: float) -> float:
        return _MARGIN + (x - minx) * scale

    def ys(y: float) -> float:
        return _MARGIN + (maxy - y) * scale

    aircraft_index = {
        aircraft.id: index for index, aircraft in enumerate(scenario.fleet)
    }
    color = {
        aircraft_id: _AIRCRAFT_COLORS[index % len(_AIRCRAFT_COLORS)]
        for aircraft_id, index in aircraft_index.items()
    }

    makespan = 0.0 if plan is None else plan.makespan_min
    task_order, task_names, task_colors = _task_presentation(scenario)
    legend = [
        (_AIRCRAFT_COLORS[0], LEGEND_RECOVERY),
        *((task_colors[task], task_names.get(task, task)) for task in task_order),
        ("#0891b2", LEGEND_RELOCATION),
        ("#64748b", LEGEND_LAUNCH_TAXI),
        ("#111827", LEGEND_LAUNCH),
    ]
    legend_rows, legend_width = 1, 0.0
    for _, label in legend:
        width = 18 + 7.2 * len(label) + 14
        if legend_width and legend_width + width > _WIDTH - 2 * _MARGIN:
            legend_rows, legend_width = legend_rows + 1, 0.0
        legend_width += width
    gantt_top = deck_bottom + 54
    gantt_height = max(1, len(scenario.fleet)) * _GANTT_ROW
    height = int(gantt_top + gantt_height + 62 + 16 * (legend_rows - 1))
    plot_left = _MARGIN + _LABEL_WIDTH
    plot_width = _WIDTH - plot_left - _MARGIN
    time_scale = plot_width / max(makespan, 1.0)

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" font-family="Segoe UI, Arial, sans-serif">'
    )
    parts.append(f"<title>{_escape(scenario.name)} 有限机位布局</title>")
    parts.append(f'<rect width="{_WIDTH}" height="{height}" fill="#fbfbfd"/>')

    status = outcome_label(report.feasible)
    title = (
        f"{scenario.name}：{len(scenario.fleet)} 架飞机，{len(scenario.slots)} 个机位，"
        f"总时间 {_fmt(makespan)} 分钟（{status}）"
    )
    parts.append(
        f'<text x="{_MARGIN}" y="20" font-size="15" font-weight="600" fill="#111827">'
        f"{_escape(title)}</text>"
    )
    if include_images:
        parts.append(
            f'<text x="{_WIDTH - _MARGIN}" y="20" font-size="8" fill="#64748b" '
            f'text-anchor="end">间距按折叠轮廓计算</text>'
        )

    # Deck and island.
    parts.append(
        f'<polygon points="{_polygon_points(deck, xs, ys)}" fill="#eef2f7" '
        f'stroke="#334155" stroke-width="1.4"/>'
    )
    parts.append(
        f'<polygon points="{_polygon_points(island, xs, ys)}" fill="#475569" '
        f'stroke="#1e293b" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{xs(75.5):.1f}" y="{ys(17.5):.1f}" font-size="9" fill="#f8fafc" '
        f'text-anchor="middle">{LEGEND_ISLAND}</text>'
    )

    # Slot cells.
    occupant: dict[str, str] = {}
    if plan is not None:
        occupant = {
            row.launch_slot_id or row.slot_id: row.aircraft_id
            for row in plan.schedule.schedules.values()
        }
    deck_occupant = {
        item.slot_id: item.id for item in scenario.deck_aircraft
    }
    for slot in scenario.slots:
        envelope = slot_envelope(slot)
        parts.append(
            f'<polygon points="{_polygon_points(envelope, xs, ys)}" fill="none" '
            f'stroke="#94a3b8" stroke-width="0.7" stroke-dasharray="4 3"/>'
        )
        label_x = xs(slot.pose.x)
        label_y = ys(slot.pose.y) - 0.5 * slot.envelope_width_m * scale + 7
        assigned = occupant.get(slot.id) or deck_occupant.get(slot.id)
        label = f"{slot.id} {assigned}" if assigned else slot.id
        fill = (
            color[assigned]
            if assigned in color
            else "#475569"
        )
        parts.append(
            f'<text x="{label_x:.1f}" y="{label_y:.1f}" font-size="7" fill="{fill}" '
            f'text-anchor="middle">{_escape(label)}</text>'
        )

    # Keypoints.
    for keypoint in scenario.keypoints:
        parts.append(
            f'<circle cx="{xs(keypoint.pose.x):.1f}" cy="{ys(keypoint.pose.y):.1f}" r="3" '
            f'fill="#0f766e" stroke="#ecfeff" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{xs(keypoint.pose.x) + 4:.1f}" y="{ys(keypoint.pose.y) - 4:.1f}" '
            f'font-size="6" fill="#0f766e">{_escape(keypoint_label(keypoint.id))}</text>'
        )

    # Runways.
    for runway in scenario.runways:
        cx = xs(runway.entry_pose.x)
        cy = ys(runway.entry_pose.y)
        theta = math.radians(runway.heading_deg)
        tip_x = cx + 16 * math.cos(theta)
        tip_y = cy - 16 * math.sin(theta)
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{tip_x:.1f}" y2="{tip_y:.1f}" '
            f'stroke="#111827" stroke-width="1.6"/>'
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#111827"/>'
        )
        parts.append(
            f'<text x="{cx + 6:.1f}" y="{cy + 12:.1f}" font-size="8" fill="#111827">'
            f"{_escape(runway_label(runway.id))}</text>"
        )

    # Parked footprints, aircraft pictures and movement paths.
    if plan is not None:
        for aircraft in scenario.fleet:
            if plan.diagnostic_only:
                continue
            schedule_row = plan.schedule.schedules[aircraft.id]
            slot = scenario.slot_by_id[schedule_row.launch_slot_id or schedule_row.slot_id]
            footprint = aircraft_polygon(
                scenario.aircraft_types[aircraft.type_name],
                slot.pose,
            )
            parts.append(
                f'<g data-aircraft="{_escape(aircraft.id)}" data-final-footprint="1">'
                f'<polygon points="{_polygon_points(footprint, xs, ys)}" '
                f'fill="{color[aircraft.id]}" fill-opacity="0.10" '
                f'stroke="{color[aircraft.id]}" stroke-width="1.2"/></g>'
            )

        images = aircraft_image_manifest() if include_images else {}
        for aircraft in scenario.fleet:
            if plan.diagnostic_only:
                continue
            schedule_row = plan.schedule.schedules[aircraft.id]
            slot = scenario.slot_by_id[schedule_row.launch_slot_id or schedule_row.slot_id]
            image = images.get(aircraft.type_name)
            if image is None:
                continue
            aircraft_type = scenario.aircraft_types[aircraft.type_name]
            height_m, width_m = aircraft_image_box(
                aircraft_type, image, image_max_m=image_max_m
            )
            width_px = width_m * scale
            height_px = height_m * scale
            cx = xs(slot.pose.x)
            cy = ys(slot.pose.y)
            angle = 90.0 - slot.pose.heading_deg
            parts.append(
                f'<g data-aircraft="{_escape(aircraft.id)}" data-aircraft-image="1" '
                f'transform="translate({cx:.2f},{cy:.2f}) rotate({angle:.2f})">'
                f'<image x="{-0.5 * width_px:.2f}" y="{-0.5 * height_px:.2f}" '
                f'width="{width_px:.2f}" height="{height_px:.2f}" '
                f'href="{image["href"]}" preserveAspectRatio="none"/></g>'
            )

        for occupant in scenario.deck_aircraft:
            slot = scenario.slot_by_id[occupant.slot_id]
            aircraft_type = scenario.aircraft_types[occupant.type_name]
            footprint = aircraft_polygon(
                aircraft_type, slot.pose, form=occupant.wings
            )
            parts.append(
                f'<g data-deck-aircraft="{_escape(occupant.id)}">'
                f'<polygon points="{_polygon_points(footprint, xs, ys)}" '
                f'fill="#64748b" fill-opacity="0.12" stroke="#475569" '
                f'stroke-width="1.2"/></g>'
            )
            image = images.get(occupant.type_name)
            if image is None:
                continue
            height_m, width_m = aircraft_image_box(aircraft_type, image)
            width_px = width_m * scale
            height_px = height_m * scale
            cx = xs(slot.pose.x)
            cy = ys(slot.pose.y)
            angle = 90.0 - slot.pose.heading_deg
            href = (
                image["href"]
                if occupant.wings == "folded"
                else image.get("href_unfolded", image["href"])
            )
            parts.append(
                f'<g data-deck-aircraft="{_escape(occupant.id)}" '
                f'data-aircraft-image="1" '
                f'transform="translate({cx:.2f},{cy:.2f}) rotate({angle:.2f})">'
                f'<image x="{-0.5 * width_px:.2f}" y="{-0.5 * height_px:.2f}" '
                f'width="{width_px:.2f}" height="{height_px:.2f}" '
                f'href="{href}" preserveAspectRatio="none"/></g>'
            )

        for movement in plan.movements.values():
            if len(movement.poses) < 2:
                continue
            points = " ".join(
                f"{xs(pose.x):.2f},{ys(pose.y):.2f}" for pose in movement.poses
            )
            dash = "" if movement.kind == "recovery" else ' stroke-dasharray="7 4"'
            parts.append(
                f'<polyline points="{points}" fill="none" '
                f'stroke="{color[movement.aircraft_id]}" stroke-width="1.7" '
                f'stroke-opacity="0.85"{dash}/>'
            )
            start = movement.poses[0]
            parts.append(
                f'<circle cx="{xs(start.x):.1f}" cy="{ys(start.y):.1f}" r="2.6" '
                f'fill="{color[movement.aircraft_id]}"/>'
            )
            if movement.runway_id:
                end = movement.poses[-1]
                parts.append(
                    f'<circle cx="{xs(end.x):.1f}" cy="{ys(end.y):.1f}" r="3.4" '
                    f'fill="none" stroke="{color[movement.aircraft_id]}" stroke-width="1.4"/>'
                )
                runway = next(
                    (
                        item
                        for item in scenario.runways
                        if item.id == movement.runway_id
                    ),
                    None,
                )
                if runway is not None:
                    total = runway.takeoff_roll_m + runway.climb_out_m
                    theta = math.radians(runway.heading_deg)
                    takeoff_end_x = xs(
                        runway.entry_pose.x + total * math.cos(theta)
                    )
                    takeoff_end_y = ys(
                        runway.entry_pose.y + total * math.sin(theta)
                    )
                    parts.append(
                        f'<line x1="{xs(runway.entry_pose.x):.1f}" '
                        f'y1="{ys(runway.entry_pose.y):.1f}" '
                        f'x2="{takeoff_end_x:.1f}" y2="{takeoff_end_y:.1f}" '
                        f'stroke="{color[movement.aircraft_id]}" '
                        f'stroke-width="1.3" stroke-dasharray="2 3" '
                        f'stroke-opacity="0.8"/>'
                    )

    # Gantt timeline.
    parts.append(
        f'<line x1="{_MARGIN}" y1="{deck_bottom + 10}" x2="{_WIDTH - _MARGIN}" '
        f'y2="{deck_bottom + 10}" stroke="#cbd5e1" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{_MARGIN}" y="{deck_bottom + 34}" font-size="11" font-weight="600" '
        f'fill="#111827">保障与移动时间线（仿真分钟，结束 = {_fmt(makespan)}）</text>'
    )

    axis_y = gantt_top + gantt_height + 14
    for tick in range(0, int(makespan) + 10, 10):
        tick_x = plot_left + tick * time_scale
        if tick_x > plot_left + plot_width:
            break
        parts.append(
            f'<line x1="{tick_x:.1f}" y1="{gantt_top - 4}" x2="{tick_x:.1f}" '
            f'y2="{axis_y}" stroke="#e2e8f0" stroke-width="0.6"/>'
        )
        parts.append(
            f'<text x="{tick_x:.1f}" y="{axis_y + 13}" font-size="7" fill="#64748b" '
            f'text-anchor="middle">{tick}</text>'
        )

    if plan is not None:
        ordered = sorted(
            () if plan.diagnostic_only else scenario.fleet,
            key=lambda aircraft: (
                plan.schedule.schedules[aircraft.id].recovery_start_min,
                aircraft.id,
            ),
        )
        for index, aircraft in enumerate(ordered):
            row = plan.schedule.schedules[aircraft.id]
            row_top = gantt_top + index * _GANTT_ROW
            center = row_top + _GANTT_ROW / 2
            parts.append(
                f'<line x1="{plot_left}" y1="{center:.1f}" x2="{plot_left + plot_width}" '
                f'y2="{center:.1f}" stroke="#f1f5f9" stroke-width="0.8"/>'
            )
            target = (
                f"{row.slot_id} -> {row.launch_slot_id}"
                if row.launch_slot_id is not None and row.launch_slot_id != row.slot_id
                else row.slot_id
            )
            label = f"{aircraft.id} → {target}"
            parts.append(
                f'<text x="{_MARGIN}" y="{center + 3:.1f}" font-size="8" fill="{color[aircraft.id]}">'
                f"{_escape(label)}</text>"
            )

            def bar(start: float, end: float, fill: str, opacity: float = 1.0,
                    task_id: str | None = None) -> None:
                if end <= start:
                    return
                x1 = plot_left + start * time_scale
                x2 = plot_left + end * time_scale
                attributes = '' if task_id is None else f' data-task="{_escape(task_id)}"'
                tooltip = '' if task_id is None else (
                    f'<title>{_escape(task_names.get(task_id, task_id))} '
                    f'[{_escape(task_id)}] {_fmt(start)}–{_fmt(end)} 分钟</title>'
                )
                parts.append(
                    f'<rect x="{x1:.2f}" y="{row_top + 3:.2f}" width="{max(0.6, x2 - x1):.2f}" '
                    f'height="{_GANTT_ROW - 6}" fill="{fill}" fill-opacity="{opacity:.2f}" '
                    f'rx="1.5"{attributes}>{tooltip}</rect>'
                )

            bar(row.recovery_start_min, row.recovery_end_min, color[aircraft.id])
            for task in task_order:
                if task not in row.task_starts:
                    continue
                bar(row.task_starts[task], row.task_ends[task], task_colors[task], 0.9, task)
            if row.relocation_start_min is not None and row.relocation_end_min is not None:
                bar(row.relocation_start_min, row.relocation_end_min, "#0891b2", 0.9)
            if row.launch_move_start_min is not None and row.launch_move_end_min is not None:
                bar(row.launch_move_start_min, row.launch_move_end_min, "#64748b")
            if row.launch_start_min is not None and row.launch_end_min is not None:
                bar(row.launch_start_min, row.launch_end_min, "#111827")

    # Legend.
    legend_y = height - 18 - 16 * (legend_rows - 1)
    legend_x = _MARGIN
    for fill, label in legend:
        width = 18 + 7.2 * len(label) + 14
        if legend_x > _MARGIN and legend_x + width > _WIDTH - _MARGIN:
            legend_x, legend_y = _MARGIN, legend_y + 16
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y - 7}" width="9" height="9" fill="{fill}" rx="1"/>'
        )
        parts.append(
            f'<text x="{legend_x + 13}" y="{legend_y + 1}" font-size="8" fill="#334155">'
            f"{_escape(label)}</text>"
        )
        legend_x += width

    parts.append("</svg>")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(parts), encoding="utf-8")
    return target
