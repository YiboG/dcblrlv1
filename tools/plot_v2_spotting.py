"""Draw the legacy parking zones, the landing band and the V2 slot catalogue.

This is a documentation figure: it shows why the revised slots sit along the
deck edges and why the old centreline row was removed.  The legacy foul lines are non-hard and the stern/port waiting slots share that band in time.  Coordinates are the
legacy carrier-deck-v1 pixel coordinates divided by 15, clipped to the V2 deck.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from deck_rl_v2.geometry import slot_envelope
from deck_rl_v2.scenario import load_scenario_v2

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "figures" / "v2_spotting_zones.png"

ZONES = {
    "landing park (bow/starboard)": (
        [(1248, 155), (1248, 436), (3480, 888), (4492, 802), (4492, 477), (3457, 381), (3157, 155)],
        (30, 100, 220, 40),
        (30, 100, 220),
    ),
    "launch park (starboard)": (
        [(1248, 155), (1248, 479), (2800, 780), (2800, 155)],
        (220, 120, 30, 40),
        (220, 120, 30),
    ),
    "launch park (stern/port)": (
        [(1348, 1138), (549, 1138), (472, 1082), (472, 877), (119, 848), (197, 339),
         (312, 340), (312, 155), (908, 155), (908, 407), (1248, 407), (1248, 479),
         (1348, 500)],
        (20, 150, 80, 40),
        (20, 150, 80),
    ),
}
FOUL_LINES = [
    [(250, 341), (829, 435), (923, 431), (1309, 492), (1936, 638), (3482, 887)],
    [(129, 781), (2236, 1127)],
]
LANDING_BAND = FOUL_LINES[0] + [FOUL_LINES[1][-1], FOUL_LINES[1][0], FOUL_LINES[0][0]]
LANDING_POINT = (1620, 788)


def _polygons(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [item for item in geometry.geoms if item.geom_type == "Polygon"]


def main() -> None:
    scenario = load_scenario_v2(ROOT / "configs" / "deck_v2_15ac.yaml")
    deck = Polygon(scenario.deck_polygon)
    minx, miny, maxx, maxy = deck.bounds
    width = 1600
    margin = 18
    legend_height = 92
    scale = (width - 2 * margin) / (maxx - minx)
    height = int(legend_height + (maxy - miny) * scale + 2 * margin)
    sx = lambda x: margin + (x - minx) * scale
    sy = lambda y: height - margin - (y - miny) * scale

    base = Image.new("RGBA", (width, height), (250, 250, 252, 255))
    draw = ImageDraw.Draw(base, "RGBA")

    def draw_polygon(geometry, fill, outline, line_width=1):
        ink = outline if len(outline) == 4 else outline + (255,)
        for polygon in _polygons(geometry):
            points = [(sx(x), sy(y)) for x, y in polygon.exterior.coords[:-1]]
            draw.polygon(points, fill=fill, outline=ink)
            if line_width > 1:
                draw.line(points + [points[0]], fill=ink, width=line_width)

    draw_polygon(deck, (235, 238, 242, 255), (30, 30, 30, 255), 2)
    draw_polygon(
        Polygon(scenario.island_polygon),
        (80, 90, 105, 255),
        (30, 30, 30, 255),
        1,
    )
    draw.text((sx(75.5) - 17, sy(15.0) - 4), "island", fill=(255, 255, 255, 255))

    draw_polygon(
        Polygon([(x / 15.0, y / 15.0) for x, y in LANDING_BAND]).intersection(deck),
        (220, 40, 40, 36),
        (200, 0, 80),
    )
    for line in FOUL_LINES:
        draw.line([(sx(x / 15.0), sy(y / 15.0)) for x, y in line], fill=(200, 0, 80, 180), width=2)
    px, py = sx(LANDING_POINT[0] / 15.0), sy(LANDING_POINT[1] / 15.0)
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(200, 0, 80, 255))
    draw.text((px + 6, py - 4), "landing point", fill=(200, 0, 80, 255))

    for name, (polygon, fill, outline) in ZONES.items():
        geometry = Polygon([(x / 15.0, y / 15.0) for x, y in polygon]).intersection(deck)
        draw_polygon(geometry, fill, outline, 2)

    for runway in scenario.runways:
        rx, ry = sx(runway.entry_pose.x), sy(runway.entry_pose.y)
        draw.ellipse((rx - 4, ry - 4, rx + 4, ry + 4), fill=(20, 20, 20, 255))
        draw.text((rx + 5, ry - 4), runway.id, fill=(20, 20, 20, 255))

    for slot in scenario.slots:
        polygon = slot_envelope(slot)
        points = [(sx(x), sy(y)) for x, y in polygon.exterior.coords[:-1]]
        draw.polygon(points, fill=(255, 255, 255, 150), outline=(90, 110, 140, 230))
        cx, cy = sx(slot.pose.x), sy(slot.pose.y)
        theta = math.radians(slot.pose.heading_deg)
        draw.line(
            (cx, cy, cx + 9 * scale * math.cos(theta), cy - 9 * scale * math.sin(theta)),
            fill=(20, 20, 20, 220),
            width=2,
        )
        draw.text((cx - 8, cy + 2), slot.id, fill=(40, 40, 40, 255))

    legend_y = 8
    for name, (_, fill, outline) in ZONES.items():
        draw.rectangle((12, legend_y, 24, legend_y + 10), fill=fill[:3] + (200,), outline=outline + (255,))
        draw.text((28, legend_y - 1), name, fill=(30, 30, 30, 255))
        legend_y += 16
    draw.rectangle((12, legend_y, 24, legend_y + 10), fill=(220, 40, 40, 80), outline=(200, 0, 80, 255))
    draw.text((28, legend_y - 1), "foul-line band (time-shared, not a hard keep-clear)", fill=(30, 30, 30, 255))
    draw.text((28, legend_y + 19), "black line = parked heading; stern/port waiting slots share the foul-line band in time", fill=(80, 80, 80, 255))

    base.convert("RGB").save(TARGET)
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
