"""Generate the V2 deck catalogue from the user reference drawing.

Pixel anchors in configs/deck_reference_layout.yaml preserve the reference
perimeter, island, numbered stations and parking poses for audit/regeneration.
Only the aircraft silhouettes are read from the frozen V1 source profile.

Run: py tools/build_v2_deck_config.py
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs" / "carrier_deck_v1_geometry.yaml"
REFERENCE = ROOT / "configs" / "deck_reference_layout.yaml"
TARGET = ROOT / "configs" / "deck_v2_291x70.yaml"


def _format_outline(points: list[list[float]]) -> str:
    inner = ", ".join(f"[{x:g}, {y:g}]" for x, y in points)
    return f"[{inner}]"


def main() -> None:
    source = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    reference = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    left, top, right, bottom = reference["pixel_bounds"]
    deck_length, deck_width = reference["dimensions_m"]
    origin_x, origin_y = reference["origin_m"]
    scale_x = deck_length / (right - left)
    scale_y = deck_width / (bottom - top)

    def metric(point):
        x, y = point
        return [round(origin_x + (x - left) * scale_x, 4),
                round(origin_y + (bottom - y) * scale_y, 4)]

    polygon = [metric(point) for point in reference["polygon_px"]]
    island = [metric(point) for point in reference["island_px"]]

    outline_lines: list[str] = []
    # Folded dimensions used by the planning geometry.  Sources:
    # J-15: length 21.9 m, folded span 7.4 m (unfolded 14.7 m).  Some sources
    #       quote 22.28 m length; that exceeds the 22 m planning cell, so the
    #       21.9 m figure is used and the discrepancy is documented.
    # F-35C: length 15.7 m, folded span 9.1 m (unfolded 13.1 m).
    # E-2C: length 17.55 m, folded/stowed span 8.94 m (unfolded 24.56 m).
    dimensions = {
        "J15": (21.9, 7.4),
        "F35C": (15.7, 9.1),
        "E2C": (17.55, 8.94),
    }
    unfolded_dimensions = {
        "J15": (21.9, 14.7),
        "F35C": (15.7, 13.1),
        "E2C": (17.55, 24.56),
    }
    # Unfolded top-view outlines from the legacy ``shape_res.py`` in
    # ``D:\project\dcbl\code(1)\code\common``; pixel coordinates are divided
    # by 15 and rescaled to the researched unfolded span.
    unfolded_outline_px = {
        "J15": [
            (145.0, 0.0), (118.0, -8.0), (52.0, -15.0), (-39.0, -101.0),
            (-95.0, -101.0), (-80.0, -31.0), (-115.0, -65.0),
            (-125.0, -57.0), (-132.0, -6.0), (-145.0, 0.0),
            (-132.0, 6.0), (-125.0, 57.0), (-115.0, 65.0),
            (-80.0, 31.0), (-95.0, 101.0), (-39.0, 101.0),
            (52.0, 15.0), (118.0, 8.0), (145.0, 0.0),
        ],
        "F35C": [
            (105.0, 0.0), (94.0, 6.0), (52.0, 11.0), (43.0, 15.0),
            (48.0, 20.0), (42.0, 23.0), (10.0, 24.0), (-34.0, 88.0),
            (-52.0, 88.0), (-66.0, 30.0), (-86.0, 58.0), (-94.0, 58.0),
            (-105.0, 14.0), (-75.0, 9.0), (-81.0, 5.0), (-81.0, -5.0),
            (-75.0, -9.0), (-105.0, -14.0), (-94.0, -58.0),
            (-86.0, -58.0), (-66.0, -30.0), (-52.0, -88.0),
            (-34.0, -88.0), (10.0, -24.0), (42.0, -23.0), (48.0, -20.0),
            (43.0, -15.0), (52.0, -11.0), (94.0, -6.0), (105.0, 0.0),
        ],
        "E2C": [
            (118.0, 0.0), (101.0, 11.0), (33.0, 12.0), (30.0, 33.0),
            (61.0, 45.0), (28.0, 54.0), (13.0, 165.0), (-4.0, 165.0),
            (-15.0, 59.0), (-48.0, 43.0), (-78.0, 12.0), (-87.0, 10.0),
            (-91.0, 54.0), (-101.0, 59.0), (-118.0, 59.0),
            (-118.0, -59.0), (-101.0, -59.0), (-91.0, -54.0),
            (-87.0, -10.0), (-78.0, -12.0), (-48.0, -43.0),
            (-15.0, -59.0), (-4.0, -165.0), (13.0, -165.0),
            (28.0, -54.0), (61.0, -45.0), (30.0, -33.0), (33.0, -12.0),
            (101.0, -11.0), (118.0, 0.0),
        ],
    }

    def scaled_outline(px_points, length, width):
        raw = [(float(x) / 15.0, float(y) / 15.0) for x, y in px_points]
        min_x = min(x for x, _ in raw)
        max_x = max(x for x, _ in raw)
        min_y = min(y for _, y in raw)
        max_y = max(y for _, y in raw)
        center_x = 0.5 * (min_x + max_x)
        center_y = 0.5 * (min_y + max_y)
        return [
            [
                round(center_x + (x - center_x) * length / (max_x - min_x), 4),
                round(center_y + (y - center_y) * width / (max_y - min_y), 4),
            ]
            for x, y in raw
        ]

    for name, item in source["aircraft_types"].items():
        px = item["outline_points_px"]
        length, width = dimensions[name]
        points = scaled_outline(px, length, width)
        unfolded_length, unfolded_span = unfolded_dimensions[name]
        unfolded_points = scaled_outline(
            unfolded_outline_px[name], unfolded_length, unfolded_span
        )
        outline_lines.append(f"  {name}:")
        outline_lines.append(f"    length_m: {length:g}")
        outline_lines.append(f"    width_m: {width:g}")
        outline_lines.append(f"    unfolded_span_m: {unfolded_span:g}")
        outline_lines.append(f"    min_turn_radius_m: 5.0")
        outline_lines.append(f"    outline_points_m: {_format_outline(points)}")
        outline_lines.append(
            f"    unfolded_outline_points_m: {_format_outline(unfolded_points)}"
        )

    # Keep operational IDs and row order while deriving every pose from the
    # same reference calibration as the perimeter and numbered stations.
    slots: list[tuple[str, str, int, str, float, float, float]] = []
    rows: list[tuple[str, str, list[str], list[float]]] = []
    for row_id, entrance in reference["row_entrances"].items():
        members = [item for item in reference["slots"] if item["row"] == row_id]
        for index, item in enumerate(members):
            x, y = metric(item["point_px"])
            slots.append((item["id"], row_id, index, item["zone"], x, y,
                          float(item["heading_deg"])))
        rows.append((row_id, members[0]["zone"], [item["id"] for item in members],
                     metric(entrance)))

    slot_lines: list[str] = []
    roles_by_slot = {
        item["id"]: item["roles"] for item in reference["slots"] if "roles" in item
    }
    for slot_id, row_id, index, zone, x, y, heading in slots:
        roles = roles_by_slot.get(slot_id)
        role_text = ", roles: [" + ", ".join(roles) + "]" if roles else ""
        slot_lines.append(
            "  - {id: %s, row: %s, index: %d, zone: %s, pose: [%.3f, %.3f, %.3f], "
            "supported_types: [J15, F35C, E2C]%s}"
            % (slot_id, row_id, index, zone, x, y, heading, role_text)
        )

    row_lines: list[str] = []
    for row_id, zone, ids, entrance in rows:
        row_lines.append(
            "  - {id: %s, zone: %s, slot_ids: [%s], entrance_pose: [%.3f, %.3f, 0.0]}"
            % (row_id, zone, ", ".join(ids), entrance[0], entrance[1])
        )

    keypoint_lines = []
    for item in reference["keypoints"]:
        x, y = metric(item["point_px"])
        corridor = f", corridor: {item['corridor']}" if "corridor" in item else ""
        keypoint_lines.append(
            f"  - {{id: {item['id']}, kind: {item['kind']}{corridor}, "
            f"pose: [{x:.4f}, {y:.4f}, 0.0]}}"
        )

    runway_lines = []
    for item in reference["runways"]:
        x, y, heading = item["entry_pose_m"]
        runway_lines.append(
            f"  - {{id: {item['id']}, entry_pose: [{x:.4f}, {y:.4f}, {heading:.4f}], "
            f"heading_deg: {heading:.4f}, launch_duration_min: 1.0, width_m: 6.0, "
            "takeoff_roll_m: 100.0, climb_out_m: 100.0}"
        )

    station_lines = []
    for item in reference["stations"]:
        x, y = metric(item["point_px"])
        dx, dy = item["direction_px"]
        heading = math.degrees(math.atan2(-dy * scale_y, dx * scale_x)) % 360.0
        station_lines.append(
            f"    - {{id: {item['id']}, pose: [{x:.4f}, {y:.4f}, {heading:.4f}]}}"
        )

    polygon_text = "\n".join(f"    - [{x:g}, {y:g}]" for x, y in polygon)
    island_text = "\n".join(f"    - [{x:g}, {y:g}]" for x, y in island)

    text = f"""# V2 finite-slot deck catalogue, aligned to the user reference drawing.
#
# Geometry/poses: configs/deck_reference_layout.yaml (pixel anchors, x right/y down).
# No drawing scale is available: preserve the existing 291.6 m x 70.1333 m
# nominal calibration with independent x/y scales. Obscured edge is interpolated.
# Folded silhouettes: frozen carrier-deck-v1 profile; planning cells 22 m x 12 m.
# Keep slot IDs/row order so existing mission requests remain compatible.
#
# Regenerate with: py tools/build_v2_deck_config.py
schema_version: 2
name: deck_v2_291x70
deck:
  nominal_dimensions_m: [{deck_length:g}, {deck_width:g}]
  polygon_m:
{polygon_text}
  island_m:
{island_text}
clearance_m: 1.0
min_turn_radius_m: 5.0
taxi_speed_mps: 2.0
kinematics:
  # 回收起步直行段与放飞末端对正段；需求要求可配置。
  recovery_initial_straight_m: 6.0
  launch_final_straight_m: 5.0
  # 最大转向角；与 min_turn_radius_m 一致（7.0 / tan(54.4623222°) = 5.0 m）。
  wheelbase_m: 7.0
  max_steer_deg: 54.462322208
tow:
  # 需求：在机头加圆/方碰撞体表示牵引车；半径待甲方标定。
  collision_radius_m: 2.0
  collision_shape: circle
simulation:
  dt_min: 0.05
  max_time_min: 180.0
  recovery_start_min: 3.0
  recovery_interval_min: 2.0
  # 允许同时滑行/调运的飞机数；回收段仍按入口顺序串行。
  max_concurrent_movements: 3
  # 碰撞几何使用折叠轮廓；展开形态用于图片/回放。
  collision_wings: folded
aircraft_types:
{chr(10).join(outline_lines)}
slots:
{chr(10).join(slot_lines)}
rows:
{chr(10).join(row_lines)}
keypoints:
{chr(10).join(keypoint_lines)}
runways:
{chr(10).join(runway_lines)}
task_rules:
  fuel_base_min: 3.0
  fuel_per_ton_min: 1.0
  weapon_by_type_min: {{A: 3.0, B: 4.0, C: 5.0}}
  ins_min: 8.0
  capacities: {{fuel: 5, weapon: 5, ins: 4}}
  task_resources: {{fuel: fuel, arm: weapon, disarm: weapon, ins: ins}}
  precedence:
    arm: [disarm]
    ins: [fuel, disarm, arm]
metadata:
  deck_source: user reference drawing 1.png, red flight-deck perimeter
  island_source: user reference drawing 1.png, starboard island footprint
  slot_source: reference-aligned finite catalogue, 22 m x 12 m cells
  reference_layout: configs/deck_reference_layout.yaml
  calibration: existing nominal dimensions, independent x/y pixel scales
  numbered_station_source: four yellow diagram circles, independent of runway entries
  runway_source: planning entries retaining 100 m ground roll within the revised perimeter
  reference_stations:
{chr(10).join(station_lines)}
"""
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
