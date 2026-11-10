"""Generate the V2 deck/aircraft catalogue from the existing OSINT geometry.

This is a one-off data builder kept in the repository so that the 22-slot
catalogue can be regenerated and audited.  It does not import or modify V1
runtime objects; it only reads the V1 source profile for the digitised deck
polygon and the folded aircraft silhouettes.

Run: py tools/build_v2_deck_config.py
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs" / "carrier_deck_v1_geometry.yaml"
TARGET = ROOT / "configs" / "deck_v2_291x70.yaml"


def _format_outline(points: list[list[float]]) -> str:
    inner = ", ".join(f"[{x:g}, {y:g}]" for x, y in points)
    return f"[{inner}]"


def main() -> None:
    source = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    deck = source["deck"]
    polygon = [[round(float(x), 4), round(float(y), 4)] for x, y in deck["polygon_m"]]

    # The expert brief replaces the source island footprint with a 30 m x 10 m
    # island at the same starboard deck edge.
    island = [[60.5, 10.3333], [90.5, 10.3333], [90.5, 20.3333], [60.5, 20.3333]]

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

    # Edge parking derived from the legacy carrier-deck-v1 parking zones and
    # the OSINT spotting practice: aircraft sit along the deck edge, noses
    # inboard/forward, tails outboard, and the angled landing area stays clear.
    #
    # R1/R2: starboard launch-park row, nose forward toward CAT1/CAT2.
    # BW:    bow recovery-park row, nose forward along the landing rollout.
    # SP/SQ: stern/port launch-park rows, noses angled toward CAT3/CAT4.
    slots: list[tuple[str, str, int, str, float, float, float]] = []
    rows: list[tuple[str, str, list[str], tuple[float, float]]] = []

    r1_ids = [f"R1{index:02d}" for index in range(1, 6)]
    for index, x in enumerate((107.0, 130.0, 153.0, 176.0, 199.0)):
        slots.append((r1_ids[index], "R1", index, "starboard", x, 21.0, 0.0))
    rows.append(("R1", "starboard", r1_ids, (95.0, 21.0)))

    r2_ids = [f"R2{index:02d}" for index in range(1, 5)]
    # R2 is the non-launch recovery row.  The 43 m line leaves a clear tow lane
    # between R1 and R2 for recovery-park -> launch-park moves.
    for index, x in enumerate((107.0, 130.0, 153.0, 176.0)):
        slots.append((r2_ids[index], "R2", index, "starboard", x, 43.0, 0.0))
    rows.append(("R2", "starboard", r2_ids, (95.0, 43.0)))

    bw_ids = [f"BW{index:02d}" for index in range(1, 5)]
    for index, x in enumerate((212.0, 235.0, 258.0, 281.0)):
        slots.append((bw_ids[index], "BW", index, "bow", x, 40.0, 0.0))
    rows.append(("BW", "bow", bw_ids, (198.0, 40.0)))

    sp_ids = ["SP01", "SP02"]
    for index, x in enumerate((82.0, 56.0)):
        slots.append((sp_ids[index], "SP", index, "stern", x, 40.0, 24.0))
    rows.append(("SP", "stern", sp_ids, (95.0, 40.0)))

    sq_ids = ["SQ01", "SQ02"]
    for index, x in enumerate((82.0, 56.0)):
        slots.append((sq_ids[index], "SQ", index, "stern", x, 60.0, 48.0))
    rows.append(("SQ", "stern", sq_ids, (95.0, 60.0)))

    # Two extra stern/port recovery spots for the recovery-park -> launch-park
    # flow.  They sit far from the launch entrance, so recovery paths do not
    # cross the launch spots.
    slots.append(("SP04", "SP", 2, "stern", 38.0, 44.0, 48.0))
    slots.append(("SP03", "SP", 3, "stern", 24.0, 44.0, 24.0))
    # Replace the SP row with the four-slot order near -> far.
    rows = [
        ("SP", "stern", ["SP01", "SP02", "SP04", "SP03"], (95.0, 40.0))
        if row[0] == "SP"
        else row
        for row in rows
    ]

    slot_lines: list[str] = []
    for slot_id, row_id, index, zone, x, y, heading in slots:
        slot_lines.append(
            "  - {id: %s, row: %s, index: %d, zone: %s, pose: [%.3f, %.3f, %.3f], "
            "supported_types: [J15, F35C, E2C]}"
            % (slot_id, row_id, index, zone, x, y, heading)
        )

    row_lines: list[str] = []
    for row_id, zone, ids, entrance in rows:
        row_lines.append(
            "  - {id: %s, zone: %s, slot_ids: [%s], entrance_pose: [%.3f, %.3f, 0.0]}"
            % (row_id, zone, ", ".join(ids), entrance[0], entrance[1])
        )

    keypoint_lines = [
        "  - {id: recovery_entry, kind: recovery_entry, pose: [100.0, 50.0, 0.0]}",
        "  - {id: K_STERN, kind: corridor_vertex, corridor: stern_lane, pose: [86.0, 50.0, 0.0]}",
        "  - {id: K_STERN_LOW, kind: corridor_vertex, corridor: stern_lane, pose: [86.0, 26.0, 0.0]}",
        "  - {id: K_STERN_HIGH, kind: corridor_vertex, corridor: stern_lane, pose: [86.0, 65.0, 0.0]}",
        "  - {id: K_WAIST, kind: corridor_vertex, corridor: waist_lane, pose: [98.0, 26.0, 0.0]}",
        "  - {id: K_ROW_A_END, kind: corridor_vertex, corridor: waist_lane, pose: [212.0, 16.0, 0.0]}",
        "  - {id: K_BOW_CENTER, kind: corridor_vertex, corridor: bow_lane, pose: [210.0, 52.0, 0.0]}",
        "  - {id: K_BOW, kind: corridor_vertex, corridor: bow_lane, pose: [255.0, 50.0, 0.0]}",
        "  - {id: K_ROW_B_EAST, kind: corridor_vertex, corridor: bow_lane, pose: [280.0, 36.0, 0.0]}",
        "  - {id: K_CAT3, kind: corridor_vertex, corridor: launch_lane, pose: [150.0, 62.0, 0.0]}",
        "  - {id: K_CAT4, kind: corridor_vertex, corridor: launch_lane, pose: [120.0, 72.0, 0.0]}",
    ]

    runway_lines = [
        "  - {id: CAT1, entry_pose: [183.444, 25.634, 4.46], heading_deg: 4.46, launch_duration_min: 1.0, width_m: 6.0, takeoff_roll_m: 100.0, climb_out_m: 100.0}",
        "  - {id: CAT2, entry_pose: [183.405, 45.887, 1.45], heading_deg: 1.45, launch_duration_min: 1.0, width_m: 6.0, takeoff_roll_m: 100.0, climb_out_m: 100.0}",
        "  - {id: CAT3, entry_pose: [101.070, 59.082, 5.55], heading_deg: 5.55, launch_duration_min: 1.0, width_m: 6.0, takeoff_roll_m: 100.0, climb_out_m: 100.0}",
        "  - {id: CAT4, entry_pose: [87.133, 71.867, 0.0], heading_deg: 0.0, launch_duration_min: 1.0, width_m: 6.0, takeoff_roll_m: 100.0, climb_out_m: 100.0}",
    ]

    polygon_text = "\n".join(f"    - [{x:g}, {y:g}]" for x, y in polygon)
    island_text = "\n".join(f"    - [{x:g}, {y:g}]" for x, y in island)

    text = f"""# V2 finite-slot deck catalogue.
#
# Deck polygon and folded silhouettes: the existing carrier-deck-v1 OSINT
# profile (configs/carrier_deck_v1_geometry.yaml), 15 px/m calibration.
# Island footprint: 30 m x 10 m per the expert brief.
# Slots follow the legacy carrier-deck-v1 parking zones and the OSINT spotting
# practice: edge parking, noses inboard/forward, tails toward the edge, and the
# angled landing area between the foul lines left clear.
# Slot cells: 22 m x 12 m planning envelope; aircraft silhouettes remain the
# original folded outlines, so the cell is only a reservation envelope.
#
# Regenerate with: py tools/build_v2_deck_config.py
schema_version: 2
name: deck_v2_291x70
deck:
  nominal_dimensions_m: [291.6, 70.1333]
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
  deck_source: carrier-deck-v1 digitised outline, 15 px/m
  island_source: expert brief, 30 m x 10 m
  slot_source: generated finite catalogue, 22 m x 12 m cells
"""
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
