"""Draw the reference-aligned V2 deck, finite slots and numbered stations.

Run after tools/build_v2_deck_config.py. This is a geometry preview, not a
solved allocation: every slot is illustrated with the same folded J-15.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from deck_rl_v2.geometry import aircraft_polygon, slot_envelope
from deck_rl_v2.scenario import load_scenario_v2

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "figures" / "v2_spotting_zones.png"
REFERENCE = ROOT / "configs" / "deck_reference_layout.yaml"

# Visible landing-strip edges, drawn for context without planning constraints.
LANDING_EDGES_PX = (((39, 180), (1113, 31)), ((58, 350), (1127, 181)))


def _font(size: int, *, bold: bool = False):
    candidates = (
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _polygons(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [item for item in geometry.geoms if item.geom_type == "Polygon"]


def _dashed_line(draw, points, fill, *, width=1, dash=6, gap=4):
    for left, right in zip(points, points[1:]):
        dx, dy = right[0] - left[0], right[1] - left[1]
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        cursor = 0.0
        while cursor < length:
            end = min(length, cursor + dash)
            draw.line(
                (left[0] + dx * cursor / length, left[1] + dy * cursor / length,
                 left[0] + dx * end / length, left[1] + dy * end / length),
                fill=fill, width=width,
            )
            cursor += dash + gap


def render(path: Path = TARGET) -> Path:
    scenario = load_scenario_v2(ROOT / "configs" / "deck_v2_15ac.yaml")
    reference = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    deck = Polygon(scenario.deck_polygon)
    island = Polygon(scenario.island_polygon)
    minx, miny, maxx, maxy = deck.bounds
    width, margin, header, footer = 1800, 36, 132, 100
    scale = (width - 2 * margin) / (maxx - minx)
    height = math.ceil(header + (maxy - miny) * scale + footer)

    def screen(point):
        x, y = point
        return (margin + (x - minx) * scale, header + (maxy - y) * scale)

    left, top, right, bottom = reference["pixel_bounds"]
    length_m, width_m = reference["dimensions_m"]
    origin_x, origin_y = reference["origin_m"]

    def metric(point):
        x, y = point
        return (origin_x + (x - left) * length_m / (right - left),
                origin_y + (bottom - y) * width_m / (bottom - top))

    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    title_font, text_font = _font(29, bold=True), _font(17)
    small_font, label_font, number_font = _font(14), _font(16, bold=True), _font(18, bold=True)
    draw.text((margin, 20), "甲板轮廓与阵位 · 参考图调整", font=title_font, fill="#172b45")
    draw.text((margin, 66), "19 个规划位置：15 个保障位 / 3 个待飞位 / 1 个通道预留位   ·   以折叠 J-15 示意", font=text_font, fill="#53657d")
    draw.text((margin, 94), "舰艉在左，舰艏在右；箭头表示机头方向。", font=small_font, fill="#7b8798")

    def polygon(geometry, *, fill, outline, line_width=1):
        for item in _polygons(geometry):
            points = [screen(point) for point in item.exterior.coords[:-1]]
            draw.polygon(points, fill=fill)
            if outline is not None:
                draw.line(points + [points[0]], fill=outline, width=line_width, joint="curve")

    polygon(deck, fill="#f2f5f9", outline="#e34841", line_width=3)
    band_points = [metric(point) for point in
                   (LANDING_EDGES_PX[0][0], LANDING_EDGES_PX[0][1],
                    LANDING_EDGES_PX[1][1], LANDING_EDGES_PX[1][0])]
    polygon(Polygon(band_points).intersection(deck), fill="#e9edf3", outline=None)
    for edge in LANDING_EDGES_PX:
        _dashed_line(draw, [screen(metric(point)) for point in edge], "#bac5d3", width=2, dash=12, gap=7)

    for runway in scenario.runways:
        theta = math.radians(runway.heading_deg)
        start = (runway.entry_pose.x, runway.entry_pose.y)
        end = (start[0] + runway.takeoff_roll_m * math.cos(theta),
               start[1] + runway.takeoff_roll_m * math.sin(theta))
        _dashed_line(draw, [screen(start), screen(end)], "#8a9bb0", width=1, dash=8, gap=6)

    polygon(island, fill="#455771", outline="#334258", line_width=2)
    label = island.representative_point()
    draw.text(screen((label.x, label.y)), "舰岛", anchor="mm", font=text_font, fill="#ffffff")

    for slot in scenario.slots:
        cell = [screen(point) for point in slot_envelope(slot).exterior.coords]
        _dashed_line(draw, cell, "#a8b5c8", dash=5, gap=4)
        if "corridor" in slot.roles:
            cx, cy = screen((slot.pose.x, slot.pose.y))
            draw.text((cx, cy + 24), "SP01 通道预留",
                      anchor="mm", font=small_font, fill="#697b91")
            continue
        launch = "launch_slot" in slot.roles
        polygon(aircraft_polygon(scenario.aircraft_types["J15"], slot.pose),
                fill="#b5d9c9" if launch else "#c6d4e4",
                outline="#3e7b63" if launch else "#566f8b")
        cx, cy = screen((slot.pose.x, slot.pose.y))
        theta = math.radians(slot.pose.heading_deg)
        vx, vy = math.cos(theta), -math.sin(theta)
        tip = (cx + 10.4 * scale * vx, cy + 10.4 * scale * vy)
        draw.line((cx, cy, tip[0], tip[1]), fill="#183e63", width=2)
        draw.polygon((tip, (tip[0] - 7 * vx - 3 * vy, tip[1] - 7 * vy + 3 * vx),
                      (tip[0] - 7 * vx + 3 * vy, tip[1] - 7 * vy - 3 * vx)), fill="#183e63")
        box = draw.textbbox((0, 0), slot.id, font=label_font)
        text_width = box[2] - box[0]
        if abs(math.sin(theta)) < 0.15:
            tx, ty = cx, cy + 0.5 * slot.envelope_width_m * scale + 10
        else:
            tx, ty = cx + 35, cy + 11
        # Keep nearby station circles visible in the dense upper-left area.
        if slot.id == "SQ02":
            tx, ty = cx - 35, cy + 60
        elif slot.id == "R204":
            tx, ty = tx + 15, ty + 8
        draw.rounded_rectangle((tx - text_width / 2 - 4, ty - 11,
                                tx + text_width / 2 + 4, ty + 12),
                               radius=4, fill="#ffffff")
        draw.text((tx, ty), slot.id, anchor="mm", font=label_font, fill="#344c68")

    for runway in scenario.runways:
        cx, cy = screen((runway.entry_pose.x, runway.entry_pose.y))
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#273e5d")
        draw.text((cx - 7, cy + 12), f"{runway.id} 起点", anchor="ra", font=small_font, fill="#273e5d")

    for station in scenario.metadata["reference_stations"]:
        cx, cy = screen(station["pose"][:2])
        number = station["id"].removeprefix("CAT")
        radius = 17
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill="#fff5c9", outline="#e6ad00", width=3)
        draw.text((cx, cy - 1), number,
                  anchor="mm", font=number_font, fill="#9a6d00")
        draw.line((cx + radius, cy, cx + radius + 48, cy), fill="#e6ad00", width=3)
        draw.text((cx, cy + 31), f"原图 {number}", anchor="mm", font=small_font, fill="#9a6d00")

    draw.line([screen(point) for point in deck.exterior.coords], fill="#e34841", width=3, joint="curve")
    y, x = height - 73, margin
    legend = (("#c6d4e4", "回收 / 保障机位"), ("#b5d9c9", "起飞停放位"),
              ("#fff5c9", "原图 1–4 号参考点"), ("#273e5d", "实际弹射起点 / 滑跑线"),
              ("#e9edf3", "着舰区参考带（仅示意）"))
    for color, text in legend:
        draw.rounded_rectangle((x, y, x + 22, y + 15), radius=3, fill=color, outline="#8d9db0")
        draw.text((x + 31, y - 3), text, font=small_font, fill="#53657d")
        x += 280
    draw.text((margin, height - 38),
              "参考图未标比例尺：沿用 291.6 × 70.1333 米，分别换算横纵坐标；遮挡边线插值连接。此图不代表测绘数据。",
              font=small_font, fill="#7b8798")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    args = parser.parse_args()
    print(f"wrote {render(args.output)}")


if __name__ == "__main__":
    main()
