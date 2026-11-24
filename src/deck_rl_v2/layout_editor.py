"""Visual deck and aircraft geometry editor for YAML and unified layout JSON."""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import yaml
from shapely.geometry import Point, Polygon
from shapely.validation import explain_validity

from .scenario import _parse_aircraft_types, load_scenario_v2
from .case_editor import CaseDialog, CaseDraft, validate_case
from .layout_editor_io import _editor_data, build_unified_output, load_editor_document
from .layout_input import DEFAULT_LAYOUT_INPUT

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "deck_v2_4ac.yaml"
CASE_DIRECTORY = DEFAULT_LAYOUT_INPUT.parent / "算例"
AIRCRAFT_LAYER = "飞机轮廓"
OUTLINE_FIELDS = {"folded": "outline_points_m", "unfolded": "unfolded_outline_points_m"}


class LayoutDocument:
    """Edit geometry while retaining the source's complete business document."""

    def __init__(self, path):
        self.source = Path(path).resolve()
        self.data, self.unified_payload = load_editor_document(self.source)
        self.case_algorithm = None
        self.case_template = None
        self.saved = self.snapshot()
        self.undo_stack = []
        self.redo_stack = []
        self.destination = None
        self.json_template_path = None
        self.aircraft_type = next(iter(self.data["aircraft_types"]))
        self.wing_form = "folded"
        self._initial_outlines = {
            name: {field: copy.deepcopy(definition.get(field)) for field in OUTLINE_FIELDS.values()}
            for name, definition in self.data["aircraft_types"].items()
        }

    def select_aircraft(self, type_name, form="folded"):
        if type_name not in self.data["aircraft_types"] or form not in OUTLINE_FIELDS:
            raise ValueError("请选择已有机型和折叠／展开形态")
        self.aircraft_type, self.wing_form = type_name, form

    def aircraft_outline(self, type_name=None, form=None):
        """Return editable vertices without duplicate closure or adjacent points.

        Missing legacy outlines preview the same rectangle used by geometry;
        merely viewing the preview never changes the document.
        """
        type_name = type_name or self.aircraft_type
        definition = self.data["aircraft_types"][type_name]
        form = form or self.wing_form
        field = OUTLINE_FIELDS[form]
        raw = definition.get(field)
        if not raw and form == "unfolded":
            field = OUTLINE_FIELDS["folded"]
            raw = definition.get("outline_points_m")
        if not raw:
            length = definition["length_m"]
            width = (definition.get("unfolded_span_m") or definition["width_m"]) if form == "unfolded" else definition["width_m"]
            raw = [[-length/2, -width/2], [length/2, -width/2], [length/2, width/2], [-length/2, width/2]]
        if raw != self._initial_outlines[type_name][field]:
            # Preserve indices while a drag temporarily overlaps two vertices.
            # Only legacy source closures/duplicates are hidden from editing.
            return [list(p[:2]) for p in raw]
        points = []
        for point in raw:
            xy = list(point[:2])
            if not points or xy != points[-1]:
                points.append(xy)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        return points

    def _store_aircraft_outline(self, points):
        definition = self.data["aircraft_types"][self.aircraft_type]
        definition[OUTLINE_FIELDS[self.wing_form]] = points
        # Declared envelopes must continue to contain an enlarged silhouette.
        # Keep nominal dimensions when shrinking, and retain the other form.
        length = max(p[0] for p in points) - min(p[0] for p in points)
        width = max(p[1] for p in points) - min(p[1] for p in points)
        definition["length_m"] = max(definition["length_m"], length)
        width_key = "width_m" if self.wing_form == "folded" else "unfolded_span_m"
        definition[width_key] = max(definition.get(width_key, 0), width)

    @property
    def dirty(self):
        return (self.data, self.unified_payload, self.case_algorithm) != self.saved

    def snapshot(self):
        return copy.deepcopy(self.data), self.unified_payload, self.case_algorithm

    def apply_case(self, payload, algorithm):
        edited = _editor_data(payload)
        self.checkpoint()
        self.data, self.unified_payload, self.case_algorithm = edited, payload, algorithm

    def checkpoint(self):
        self.undo_stack.append(self.snapshot())
        self.undo_stack = self.undo_stack[-100:]
        self.redo_stack.clear()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.snapshot())
            self.data, self.unified_payload, self.case_algorithm = self.undo_stack.pop()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.snapshot())
            self.data, self.unified_payload, self.case_algorithm = self.redo_stack.pop()

    def objects(self, layer):
        if layer == AIRCRAFT_LAYER:
            return [(f"顶点 {i + 1:02}", p, None) for i, p in enumerate(self.aircraft_outline())]
        if layer in ("甲板轮廓", "舰岛轮廓"):
            key = "polygon_m" if layer == "甲板轮廓" else "island_m"
            return [(f"顶点 {i + 1:02}", p, None) for i, p in enumerate(self.data["deck"][key])]
        key, pose_key = {
            "停机／保障阵位": ("slots", "pose"),
            "行入口": ("rows", "entrance_pose"),
            "通道／回收点": ("keypoints", "pose"),
            "弹射入口": ("runways", "entry_pose"),
        }[layer]
        return [(str(p["id"]), p[pose_key], p) for p in self.data.get(key, [])]

    def set_pose(self, layer, index, values):
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("坐标和朝向必须为有限数字")
        if layer == AIRCRAFT_LAYER:
            points = self.aircraft_outline()
            points[index] = [round(float(v), 4) for v in values[:2]]
            self._store_aircraft_outline(points)
            return
        _, pose, item = self.objects(layer)[index]
        pose[:2] = [round(float(v), 4) for v in values[:2]]
        if layer not in ("甲板轮廓", "舰岛轮廓"):
            if len(pose) == 2:
                pose.append(0.0)
            pose[2] = float(values[2]) % 360
        if layer == "弹射入口":
            item["heading_deg"] = float(values[2]) % 360
            if len(pose) == 2:
                pose.append(item["heading_deg"])
        if self.unified_payload is not None:
            # Unified sites and launch entries are two views of one location.
            if layer == "弹射入口":
                other = next(slot for slot in self.data["slots"] if str(slot["id"]) == str(item["id"]))
                other["pose"] = list(pose)
            elif layer == "停机／保障阵位":
                for runway in self.data["runways"]:
                    if str(runway["id"]) == str(item["id"]):
                        runway["entry_pose"] = list(pose)
                        runway["heading_deg"] = pose[2]

    def suggest_slot_id(self, row_id):
        used = {str(slot["id"]) for slot in self.data["slots"]}
        number = 1
        while f"{row_id}{number:02d}" in used:
            number += 1
        return f"{row_id}{number:02d}"

    def prepare_slot(self, slot_id, row_id, pose, position=None, template_id=None):
        """Validate before any mutation. Position is zero-based in row.slot_ids."""
        if self.unified_payload is not None:
            raise ValueError("统一 JSON 的新增阵位需同时定义业务属性和资源覆盖，请先在原 JSON 中定义阵位后重新打开。")
        slot_id = str(slot_id).strip()
        if not slot_id:
            raise ValueError("阵位编号不能为空")
        slots = {str(slot["id"]): slot for slot in self.data["slots"]}
        if slot_id in slots:
            raise ValueError(f"阵位编号 {slot_id} 已存在，请使用其他编号")
        row = next((row for row in self.data["rows"] if str(row["id"]) == row_id), None)
        if row is None:
            raise ValueError("请选择已有的所属行")
        members = row["slot_ids"]
        if position is None:
            position = len(members)
        if not isinstance(position, int) or not 0 <= position <= len(members):
            raise ValueError(f"行内位置需在 1 到 {len(members) + 1} 之间")
        try:
            values = [float(v) for v in pose]
        except (TypeError, ValueError):
            raise ValueError("坐标和朝向必须是数字") from None
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("请输入有限的 X、Y 和朝向")
        if template_id is None:
            template_id = str(members[-1])
        if template_id not in slots:
            raise ValueError("请选择已有阵位作为属性模板")
        slot = copy.deepcopy(slots[template_id])
        slot.update(id=slot_id, row=row_id, zone=row.get("zone", slots[str(members[0])]["zone"]),
                    index=position, pose=[round(values[0], 4), round(values[1], 4), values[2] % 360])
        return slot, row, position

    def add_slot(self, slot_id, row_id, pose, position=None, template_id=None):
        slot, row, position = self.prepare_slot(slot_id, row_id, pose, position, template_id)
        self.checkpoint()
        self.data["slots"].append(slot)
        row["slot_ids"].insert(position, slot["id"])
        slots = {str(item["id"]): item for item in self.data["slots"]}
        for index, member in enumerate(row["slot_ids"]):
            slots[str(member)]["index"] = index
        return len(self.data["slots"]) - 1

    def add_keypoint(self, point_id, kind, corridor, pose):
        """Add a routing point while keeping its semantic metadata explicit."""
        point_id = str(point_id).strip()
        kind = str(kind).strip()
        corridor = str(corridor).strip()
        if not point_id:
            raise ValueError("通道／回收点编号不能为空")
        if any(str(item["id"]) == point_id for item in self.data.get("keypoints", ())):
            raise ValueError(f"通道／回收点编号 {point_id} 已存在")
        if kind not in ("corridor_vertex", "recovery_entry", "recovery_route_node"):
            raise ValueError("点类型只能是 corridor_vertex、recovery_entry 或 recovery_route_node")
        if kind in ("corridor_vertex", "recovery_route_node") and not corridor:
            raise ValueError("通道顶点和回收航路线节点需要填写所属通道")
        if kind == "recovery_entry" and point_id != "recovery_entry":
            raise ValueError("回收入口的编号必须为 recovery_entry，以便算法识别")
        if kind == "recovery_entry" and any(item.get("kind") == "recovery_entry" for item in self.data["keypoints"]):
            raise ValueError("每个布局只能有一个回收入口；请编辑现有 recovery_entry")
        try:
            values = [float(value) for value in pose]
        except (TypeError, ValueError):
            raise ValueError("坐标和朝向必须是数字") from None
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError("请输入有限的 X、Y 和朝向")
        point = {"id": point_id, "kind": kind, "pose": [round(values[0], 4), round(values[1], 4), values[2] % 360]}
        if corridor:
            point["corridor"] = corridor
        self.checkpoint()
        self.data["keypoints"].append(point)
        return len(self.data["keypoints"]) - 1

    def add_runway(self, runway_id, pose=None):
        """Add a launch point; unified inputs bind it to an existing site."""
        runway_id = str(runway_id).strip()
        if not runway_id:
            raise ValueError("起飞点编号不能为空")
        if any(str(item["id"]) == runway_id for item in self.data.get("runways", ())):
            raise ValueError(f"起飞点 {runway_id} 已存在")
        template = copy.deepcopy(next(iter(self.data.get("runways", ())), {}))
        if not template:
            template = {"launch_duration_min": 1.0, "width_m": 6.0, "takeoff_roll_m": 100.0, "climb_out_m": 100.0}
        if self.unified_payload is not None:
            slot = next((item for item in self.data["slots"] if str(item["id"]) == runway_id), None)
            if slot is None:
                raise ValueError("统一 JSON 的起飞点必须选择已有停机／保障阵位")
            values = list(slot["pose"])
        else:
            try:
                values = [float(value) for value in pose]
            except (TypeError, ValueError):
                raise ValueError("坐标和朝向必须是数字") from None
            if len(values) != 3 or not all(math.isfinite(value) for value in values):
                raise ValueError("请输入有限的 X、Y 和朝向")
        template.update(id=runway_id, entry_pose=[round(values[0], 4), round(values[1], 4), values[2] % 360], heading_deg=values[2] % 360)
        self.checkpoint()
        self.data.setdefault("runways", []).append(template)
        return len(self.data["runways"]) - 1

    def delete_slot(self, slot_id):
        if self.unified_payload is not None:
            raise ValueError("统一 JSON 的删除阵位需同步资源和所有批次引用，请先在原 JSON 中调整后重新打开。")
        slots = self.data["slots"]
        target = next((slot for slot in slots if str(slot["id"]) == slot_id), None)
        if target is None:
            raise ValueError(f"阵位 {slot_id} 不存在")
        if len(slots) <= 1:
            raise ValueError("场景至少需要保留一个阵位")
        references = []
        for aircraft in self.data.get("deck_aircraft", []) or []:
            if str(aircraft.get("slot", aircraft.get("slot_id", ""))).strip() == slot_id:
                references.append(f"甲板飞机 {aircraft['id']}")
        for aircraft in self.data.get("fleet", []) or []:
            if aircraft.get("initial_slot") == slot_id:
                references.append(f"机队飞机 {aircraft['id']}")
        if references:
            raise ValueError(f"阵位 {slot_id} 仍被{'、'.join(references)}引用；请先调整对应飞机的阵位")
        self.checkpoint()
        self.data["slots"] = [slot for slot in slots if slot is not target]
        remaining = {str(slot["id"]): slot for slot in self.data["slots"]}
        rows = []
        for row in self.data["rows"]:
            row["slot_ids"] = [member for member in row["slot_ids"] if str(member) != slot_id]
            if not row["slot_ids"]:
                continue  # The loader requires every retained row to be nonempty.
            for index, member in enumerate(row["slot_ids"]):
                remaining[str(member)]["index"] = index
            rows.append(row)
        self.data["rows"] = rows

    def vertices(self, layer):
        if layer == AIRCRAFT_LAYER:
            return self.aircraft_outline()
        if layer not in ("甲板轮廓", "舰岛轮廓"):
            raise ValueError("仅轮廓支持增删顶点")
        return self.data["deck"]["polygon_m" if layer == "甲板轮廓" else "island_m"]

    def insert_vertex(self, layer, index):
        points = self.vertices(layer)
        a, b = points[index], points[(index + 1) % len(points)]
        self.checkpoint()
        points.insert(index + 1, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        if layer == AIRCRAFT_LAYER:
            self._store_aircraft_outline(points)

    def delete_vertex(self, layer, index):
        points = self.vertices(layer)
        if len(points) <= 3:
            raise ValueError("轮廓至少保留三个顶点")
        self.checkpoint()
        points.pop(index)
        if layer == AIRCRAFT_LAYER:
            self._store_aircraft_outline(points)

    def validate(self):
        errors, warnings = [], []
        try:
            _parse_aircraft_types(self.data["aircraft_types"], self.data.get("min_turn_radius_m", 5), self.data.get("taxi_speed_mps", 2))
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(f"飞机几何参数无效：{exc}")
        for name, definition in self.data["aircraft_types"].items():
            for form, field in OUTLINE_FIELDS.items():
                if not definition.get(field):
                    if self.unified_payload is not None:
                        errors.append(f"{name} {'折叠' if form == 'folded' else '展开'}飞机轮廓缺失；统一 JSON 需要完整的两种形态轮廓")
                    continue
                label = f"{name} {'折叠' if form == 'folded' else '展开'}"
                try:
                    points = definition[field]
                    if len(points) < 3 or any(len(p) != 2 or not all(math.isfinite(float(v)) for v in p) for p in points):
                        raise ValueError("至少需要三个有限坐标顶点")
                    polygon = Polygon(points)
                    if not polygon.is_valid or polygon.area <= 1e-8:
                        raise ValueError(explain_validity(polygon))
                except (ValueError, TypeError) as exc:
                    errors.append(f"{label}飞机轮廓无效：{exc}")
        polygons = []
        for key, label in (("polygon_m", "甲板"), ("island_m", "舰岛")):
            points = self.data["deck"][key]
            if len(points) < 3 or not all(len(p) >= 2 and all(math.isfinite(float(v)) for v in p[:2]) for p in points):
                errors.append(f"{label}需至少三个有限坐标顶点")
                continue
            poly = Polygon(points)
            if not poly.is_valid or poly.area <= 1e-8:
                errors.append(f"{label}轮廓无效：{explain_validity(poly)}")
            polygons.append(poly)
        if errors:
            return errors, warnings
        deck, island = polygons
        if not deck.buffer(1e-7).covers(island):
            errors.append("舰岛轮廓超出甲板边界")
        for layer in ("停机／保障阵位", "行入口", "通道／回收点", "弹射入口"):
            for name, pose, _ in self.objects(layer):
                if not all(math.isfinite(float(v)) for v in pose):
                    errors.append(f"{name}存在非有限坐标")
                    continue
                point = Point(pose[:2])
                if not deck.covers(point) or island.contains(point):
                    warnings.append(f"{name}中心不在可用甲板内")
        warnings.append("保存检查只检查轮廓与坐标；飞机间距、牵引车和路径可行性需重新运行算法验证。")
        return errors, warnings

    def save(self, destination, *, template_path=None):
        errors, _ = self.validate()
        if errors:
            raise ValueError("\n".join(errors))
        destination = Path(destination).resolve()
        if destination == self.case_template:
            raise ValueError("请为新算例选择不同的文件名，不能覆盖模板。")
        is_json = destination.suffix.lower() == ".json"
        if destination.suffix.lower() not in (".json", ".yaml", ".yml"):
            raise ValueError("请选择 .json、.yaml 或 .yml 文件")
        if self.unified_payload is not None and not is_json:
            raise ValueError("统一输入包含完整业务批次，请保存为统一 layout JSON。")
        payload = build_unified_output(self.data, self.unified_payload,
                                       template_path or self.json_template_path) if is_json else None
        # Serialize the resolved document, so moving it cannot break extends links.
        fd, temporary = tempfile.mkstemp(prefix=".layout-", suffix=destination.suffix, dir=destination.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                if is_json:
                    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                else:
                    yaml.safe_dump(self.data, stream, allow_unicode=True, sort_keys=False)
            if is_json:
                if self.case_algorithm:
                    validate_case(temporary, self.case_algorithm)
                else:
                    load_editor_document(temporary)
            else:
                load_scenario_v2(temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.destination = destination
        if is_json and template_path is not None:
            self.json_template_path = template_path
        self.saved = self.snapshot()
        return destination


LAYERS = ("停机／保障阵位", "甲板轮廓", "舰岛轮廓", AIRCRAFT_LAYER, "行入口", "通道／回收点", "弹射入口")
POSE_LAYERS = ("停机／保障阵位", "行入口", "通道／回收点", "弹射入口")


class NewSlotDialog(simpledialog.Dialog):
    """Collect a new slot without changing the document on cancel."""

    def __init__(self, parent, doc, template_id=None):
        self.doc = doc
        self.templates = {str(slot["id"]): slot for slot in doc.data["slots"]}
        self.template_id = template_id or next(iter(self.templates))
        self.fields = {}
        super().__init__(parent, title="新增阵位")

    def body(self, master):
        template = self.templates[self.template_id]
        row_id = str(template["row"])
        row = next(row for row in self.doc.data["rows"] if str(row["id"]) == row_id)
        defaults = {
            "id": self.doc.suggest_slot_id(row_id), "row": row_id,
            "template": self.template_id, "position": str(len(row["slot_ids"]) + 1),
            "x": str(template["pose"][0]), "y": str(template["pose"][1]),
            "heading": str(template["pose"][2] if len(template["pose"]) > 2 else 0),
        }
        labels = (("id", "阵位编号"), ("row", "所属行"), ("position", "行内位置（1 起）"),
                  ("template", "属性模板"), ("x", "X (m)"), ("y", "Y (m)"), ("heading", "朝向 (°)"))
        first = None
        for index, (key, label) in enumerate(labels):
            ttk.Label(master, text=label).grid(row=index, column=0, sticky="w", padx=8, pady=5)
            variable = self.fields[key] = tk.StringVar(value=defaults[key])
            if key in ("row", "template"):
                values = [str(row["id"]) for row in self.doc.data["rows"]] if key == "row" else list(self.templates)
                widget = ttk.Combobox(master, textvariable=variable, values=values, state="readonly", width=23)
                if key == "row":
                    widget.bind("<<ComboboxSelected>>", self.row_changed)
            else:
                widget = ttk.Entry(master, textvariable=variable, width=25)
            widget.grid(row=index, column=1, sticky="ew", padx=8, pady=5)
            if first is None:
                first = widget
        ttk.Label(master, text="行内位置按入口近端 → 远端排序。\n沿用模板的机型、用途和尺寸。\n初始位置沿用模板；新增后请拖到空位。",
                  foreground="#64748b", wraplength=340).grid(row=len(labels), column=0, columnspan=2, padx=8, pady=10, sticky="w")
        return first

    def buttonbox(self):
        box = ttk.Frame(self, padding=8)
        ttk.Button(box, text="新增", command=self.ok).pack(side="left", padx=5)
        ttk.Button(box, text="取消", command=self.cancel).pack(side="left", padx=5)
        box.pack()
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def row_changed(self, _event=None):
        row_id = self.fields["row"].get()
        row = next(row for row in self.doc.data["rows"] if str(row["id"]) == row_id)
        self.fields["id"].set(self.doc.suggest_slot_id(row_id))
        self.fields["position"].set(str(len(row["slot_ids"]) + 1))

    def validate(self):
        try:
            self.pending = (
                self.fields["id"].get(), self.fields["row"].get(),
                [float(self.fields[key].get()) for key in ("x", "y", "heading")],
                int(self.fields["position"].get()) - 1, self.fields["template"].get(),
            )
            self.doc.prepare_slot(*self.pending)
        except (ValueError, TypeError) as exc:
            messagebox.showerror("无法新增阵位", str(exc), parent=self)
            return False
        return True

    def apply(self):
        self.result = self.pending


class EditPointDialog(simpledialog.Dialog):
    """Edit one named pose without making the point identity ambiguous."""

    def __init__(self, parent, layer, name, pose):
        self.layer = layer
        self.name = name
        self.pose = pose
        self.fields = {}
        self.result = None
        super().__init__(parent, title=f"编辑{layer}")

    def body(self, master):
        ttk.Label(master, text=f"{self.layer}：{self.name}").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=8, pady=(8, 5)
        )
        for row, (key, label, value) in enumerate(
            zip(("x", "y", "heading"), ("X (m)", "Y (m)", "朝向 (°)"), list(self.pose[:3])), start=1
        ):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=5)
            variable = self.fields[key] = tk.StringVar(value=f"{value:.4f}")
            entry = ttk.Entry(master, textvariable=variable, width=25)
            entry.grid(row=row, column=1, sticky="ew", padx=8, pady=5)
            if row == 1:
                first = entry
        ttk.Label(
            master, text="编号及业务属性保持不变；朝向会规范化到 0°–360°。",
            foreground="#64748b", wraplength=330,
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=8, pady=(4, 10))
        return first

    def validate(self):
        try:
            values = [float(self.fields[key].get()) for key in ("x", "y", "heading")]
        except ValueError:
            messagebox.showerror("坐标错误", "请输入 X、Y 和朝向的有限数字", parent=self)
            return False
        if not all(math.isfinite(value) for value in values):
            messagebox.showerror("坐标错误", "请输入 X、Y 和朝向的有限数字", parent=self)
            return False
        self.result = values
        return True


class NewKeypointDialog(simpledialog.Dialog):
    """Collect the routing metadata that makes a new deck point usable."""

    def __init__(self, parent, doc):
        self.doc = doc
        self.fields = {}
        self.result = None
        super().__init__(parent, title="新增通道／回收点")

    def body(self, master):
        defaults = {"id": "K_NEW", "kind": "corridor_vertex", "corridor": "new_lane", "x": "0", "y": "0", "heading": "0"}
        labels = (("id", "点编号"), ("kind", "点类型"), ("corridor", "所属通道"),
                  ("x", "X (m)"), ("y", "Y (m)"), ("heading", "朝向 (°)"))
        first = None
        for row, (key, label) in enumerate(labels):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=5)
            variable = self.fields[key] = tk.StringVar(value=defaults[key])
            if key == "kind":
                widget = ttk.Combobox(master, textvariable=variable,
                                      values=("corridor_vertex", "recovery_route_node", "recovery_entry"), state="readonly", width=23)
            else:
                widget = ttk.Entry(master, textvariable=variable, width=25)
            widget.grid(row=row, column=1, sticky="ew", padx=8, pady=5)
            if first is None:
                first = widget
        ttk.Label(master, text="通道顶点和回收航路线节点必须指定所属通道；回收入口每个布局只能有一个。",
                  foreground="#64748b", wraplength=340).grid(row=len(labels), column=0, columnspan=2,
                                                                padx=8, pady=(4, 10), sticky="w")
        return first

    def validate(self):
        try:
            self.pending = (
                self.fields["id"].get(), self.fields["kind"].get(), self.fields["corridor"].get(),
                [float(self.fields[key].get()) for key in ("x", "y", "heading")],
            )
            # Validate without changing the document.
            point_id, kind, corridor, pose = self.pending
            if not point_id.strip() or kind not in ("corridor_vertex", "recovery_entry", "recovery_route_node"):
                raise ValueError("请填写唯一编号并选择点类型")
            if kind in ("corridor_vertex", "recovery_route_node") and not corridor.strip():
                raise ValueError("通道顶点和回收航路线节点需要填写所属通道")
            if kind == "recovery_entry" and point_id != "recovery_entry":
                raise ValueError("回收入口编号必须为 recovery_entry")
            if not all(math.isfinite(value) for value in pose):
                raise ValueError("请输入有限的 X、Y 和朝向")
        except ValueError as exc:
            messagebox.showerror("无法新增通道／回收点", str(exc), parent=self)
            return False
        return True

    def apply(self):
        self.result = self.pending


class NewRunwayDialog(simpledialog.Dialog):
    """Create a launch point without breaking unified site/resource links."""

    def __init__(self, parent, doc):
        self.doc = doc
        self.fields = {}
        self.result = None
        super().__init__(parent, title="新增起飞点")

    def body(self, master):
        existing = {str(item["id"]) for item in self.doc.data.get("runways", ())}
        candidates = [str(item["id"]) for item in self.doc.data["slots"] if str(item["id"]) not in existing]
        if self.doc.unified_payload is not None:
            ttk.Label(master, text="选择已有阵位").grid(row=0, column=0, sticky="w", padx=8, pady=5)
            self.fields["id"] = tk.StringVar(value=candidates[0] if candidates else "")
            box = ttk.Combobox(master, textvariable=self.fields["id"], values=candidates, state="readonly", width=25)
            box.grid(row=0, column=1, sticky="ew", padx=8, pady=5)
            ttk.Label(master, text="统一 JSON 会把该阵位设为起飞点，并按现有 R_TO 资源模板新增一项起飞资源。\n位置和朝向与阵位共用；请先在“停机／保障阵位”中调整位置。若任务已限制可选起飞点，仍需在业务输入中把该阵位加入对应 aircrafts.eligibleFlightSites。",
                      foreground="#64748b", wraplength=360).grid(row=1, column=0, columnspan=2, padx=8, pady=(4, 10), sticky="w")
            self.candidates = candidates
            return box
        defaults = {"id": "CAT_NEW", "x": "0", "y": "0", "heading": "0"}
        first = None
        for row, (key, label) in enumerate((("id", "起飞点编号"), ("x", "X (m)"), ("y", "Y (m)"), ("heading", "朝向 (°)"))):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=5)
            self.fields[key] = tk.StringVar(value=defaults[key])
            entry = ttk.Entry(master, textvariable=self.fields[key], width=25)
            entry.grid(row=row, column=1, sticky="ew", padx=8, pady=5)
            if first is None:
                first = entry
        return first

    def validate(self):
        try:
            point_id = self.fields["id"].get().strip()
            if not point_id:
                raise ValueError("起飞点编号不能为空")
            if self.doc.unified_payload is not None:
                if point_id not in self.candidates:
                    raise ValueError("请选择未作为起飞点的已有阵位")
                self.pending = (point_id, None)
            else:
                pose = [float(self.fields[key].get()) for key in ("x", "y", "heading")]
                if not all(math.isfinite(value) for value in pose):
                    raise ValueError("请输入有限的 X、Y 和朝向")
                self.pending = (point_id, pose)
        except ValueError as exc:
            messagebox.showerror("无法新增起飞点", str(exc), parent=self)
            return False
        return True

    def apply(self):
        self.result = self.pending


class _WindowsShortcutIme:
    """Temporarily detach IME from the focused non-text widget, never globally.

    Restore the exact old context on focus loss, before focusing text controls.
    See Microsoft's ImmAssociateContext contract; HWND/HIMC are pointer-sized.
    """

    def __init__(self):
        self.active = None
        self.associate = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            try:
                imm = ctypes.WinDLL("imm32", use_last_error=True)
                imm.ImmAssociateContext.argtypes = [wintypes.HWND, ctypes.c_void_p]
                imm.ImmAssociateContext.restype = ctypes.c_void_p
                self.associate = imm.ImmAssociateContext
            except (OSError, AttributeError):
                pass

    def detach(self, widget):
        self.restore()
        if self.associate is not None:
            hwnd = widget.winfo_id()
            previous = self.associate(hwnd, None)
            self.active = (hwnd, previous)

    def restore(self):
        if self.active is not None:
            hwnd, previous = self.active
            self.active = None
            self.associate(hwnd, previous)


_TEXT_WIDGETS = ("Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox")


class LayoutEditor(tk.Toplevel):
    def __init__(self, parent, path=DEFAULT, on_saved=None):
        super().__init__(parent)
        self.withdraw()
        try:
            self.doc = LayoutDocument(path)
        except Exception:
            self.destroy()
            raise
        self.on_saved = on_saved
        self.geometry("1280x760")
        self.minsize(940, 660)
        self.layer = tk.StringVar(value=LAYERS[0])
        self.status = tk.StringVar()
        self.coords = [tk.StringVar() for _ in range(3)]
        self.snap = tk.StringVar(value="0.1")
        self.aircraft_choice = tk.StringVar(value=self.doc.aircraft_type)
        self.wing_choice = tk.StringVar(value="折叠")
        self.selected = None
        self.dragging = False
        self.view = None
        self._shortcut_ime = _WindowsShortcutIme()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Control-z>", lambda e: self.history(False))
        self.bind("<Control-y>", lambda e: self.history(True))
        self.bind("<Control-s>", lambda e: self.save())
        self.bind("<Escape>", lambda e: self.cancel_drag())
        self.bind("<KeyPress>", self.rotation_key, add="+")
        self.bind("<Delete>", self.delete_slot_key, add="+")
        self.bind("<FocusIn>", self._shortcut_focus_in, add="+")
        self.bind("<FocusOut>", lambda e: self._shortcut_ime.restore(), add="+")
        self.bind("<Destroy>", self._shortcut_destroy, add="+")
        self.refresh()
        self.deiconify()

    def _build(self):
        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        actions = ttk.Frame(bar)
        actions.pack(fill="x")
        for label, command in (("打开…", self.open), ("从模板新建…", self.new_case), ("编排算例…", self.edit_case),
                               ("保存", self.save), ("另存为…", lambda: self.save(True)),
                               ("导出统一 JSON…", self.export_json),
                               ("撤销", lambda: self.history(False)), ("重做", lambda: self.history(True)),
                               ("检查布局", self.check), ("适应窗口", self.fit)):
            ttk.Button(actions, text=label, command=command).pack(side="left", padx=3)
        options = ttk.Frame(bar)
        options.pack(fill="x", pady=(5, 0))
        ttk.Label(options, text="吸附步长(m)").pack(side="left", padx=(3, 4))
        self.snap_box = ttk.Combobox(options, textvariable=self.snap, values=("0", "0.1", "0.5", "1"), width=6)
        self.snap_box.pack(side="left")
        self.status_label = ttk.Label(self, textvariable=self.status, padding=10, anchor="w")
        self.status_label.pack(side="bottom", fill="x")
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10)
        left = ttk.Frame(body, padding=6)
        body.add(left, weight=0)
        box = ttk.Combobox(left, textvariable=self.layer, values=LAYERS, state="readonly", width=25)
        box.pack(fill="x", pady=(0, 8))
        box.bind("<<ComboboxSelected>>", lambda e: self.change_layer())
        self.aircraft_controls = ttk.Frame(left)
        ttk.Label(self.aircraft_controls, text="机型 / 机翼形态").pack(anchor="w")
        aircraft_row = ttk.Frame(self.aircraft_controls)
        aircraft_row.pack(fill="x", pady=3)
        self.aircraft_box = ttk.Combobox(aircraft_row, textvariable=self.aircraft_choice,
                                        values=list(self.doc.data["aircraft_types"]), state="readonly", width=15)
        self.aircraft_box.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.wing_box = ttk.Combobox(aircraft_row, textvariable=self.wing_choice,
                                    values=("折叠", "展开"), state="readonly", width=6)
        self.wing_box.pack(side="left")
        for control in (self.aircraft_box, self.wing_box):
            control.bind("<<ComboboxSelected>>", lambda e: self.change_aircraft())
        table = ttk.Frame(left)
        self.object_table = table
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("x", "y", "heading"), show="tree headings", height=2, selectmode="browse")
        self.tree.heading("#0", text="对象／顶点")
        self.tree.column("#0", width=98)
        for key, label in (("x", "X (m)"), ("y", "Y (m)"), ("heading", "朝向 (°)")):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=67, anchor="e")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.tree_select)
        self.tree.bind("<Double-1>", self.open_point_editor)
        self.coordinate_entries = []
        for label, variable in zip(("X (m)", "Y (m)", "朝向 (°)"), self.coords):
            row = ttk.Frame(left)
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=label, width=11).pack(side="left")
            entry = ttk.Entry(row, textvariable=variable, width=15)
            entry.pack(side="right", fill="x", expand=True)
            entry.bind("<Return>", lambda e: self.apply())
            self.coordinate_entries.append(entry)
        rotation = ttk.Frame(left)
        rotation.pack(fill="x", pady=3)
        self.rotation_buttons = {}
        for degrees in (-5, -1, 1, 5):
            button = ttk.Button(rotation, text=f"{degrees:+d}°", width=5,
                                command=lambda d=degrees: self.rotate_slot(d))
            button.pack(side="left", fill="x", expand=True, padx=1)
            self.rotation_buttons[degrees] = button
        ttk.Button(left, text="应用坐标／朝向", command=self.apply).pack(fill="x", pady=5)
        self.edit_point_button = ttk.Button(left, text="编辑选中点…", command=self.open_point_editor, state="disabled")
        self.edit_point_button.pack(fill="x", pady=(0, 3))
        point_actions = ttk.Frame(left)
        point_actions.pack(fill="x", pady=3)
        self.new_keypoint_button = ttk.Button(point_actions, text="新增通道／回收点…", command=self.new_keypoint)
        self.new_keypoint_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.new_runway_button = ttk.Button(point_actions, text="新增起飞点…", command=self.new_runway)
        self.new_runway_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        slot_actions = ttk.Frame(left)
        slot_actions.pack(fill="x", pady=3)
        self.new_slot_button = ttk.Button(slot_actions, text="新增阵位…", command=self.new_slot)
        self.new_slot_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.delete_slot_button = ttk.Button(slot_actions, text="删除阵位", command=self.delete_selected_slot, state="disabled")
        self.delete_slot_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        vertex_actions = ttk.Frame(left)
        vertex_actions.pack(fill="x", pady=3)
        self.insert_vertex_button = ttk.Button(vertex_actions, text="插入中点", command=self.insert)
        self.insert_vertex_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.delete_vertex_button = ttk.Button(vertex_actions, text="删除顶点", command=self.delete)
        self.delete_vertex_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        self.geometry_hint = tk.StringVar()
        ttk.Label(left, textvariable=self.geometry_hint, foreground="#64748b", wraplength=245).pack(anchor="w", pady=3)
        self.interaction_hint = ttk.Label(left, foreground="#64748b")
        self.interaction_hint.pack(anchor="w", pady=3)
        self.canvas = tk.Canvas(body, bg="#f1f5f9", highlightthickness=0)
        body.add(self.canvas, weight=1)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-3>", lambda e: setattr(self, "pan", (e.x, e.y)))
        self.canvas.bind("<B3-Motion>", self.pan_view)

    def refresh(self):
        selected = self.selected
        self.tree.delete(*self.tree.get_children())
        for i, (name, pose, _) in enumerate(self.doc.objects(self.layer.get())):
            heading = pose[2] if len(pose) > 2 else None
            self.tree.insert("", "end", iid=str(i), text=name, values=(
                f"{pose[0]:.3f}", f"{pose[1]:.3f}", "" if heading is None else f"{heading:.1f}",
            ))
        if selected is not None and self.tree.exists(str(selected)):
            self.tree.selection_set(str(selected))
            self.tree.see(str(selected))
        else:
            self.selected = None
            for variable in self.coords:
                variable.set("")
        self.update_slot_actions()
        self.title(f"甲板算例编辑器{' *' if self.doc.dirty else ''} — {self.doc.destination or self.doc.source}")
        self.draw()

    def change_layer(self):
        self.release()
        self.selected = None
        self.view = None
        self.refresh()

    def change_aircraft(self):
        self.release()
        self.doc.select_aircraft(self.aircraft_choice.get(), "folded" if self.wing_choice.get() == "折叠" else "unfolded")
        self.selected = None
        self.view = None
        self.refresh()

    def tree_select(self, _event=None):
        values = self.tree.selection()
        if not values:
            return
        self.selected = int(values[0])
        self.update_slot_actions()
        pose = self.doc.objects(self.layer.get())[self.selected][1]
        for var, value in zip(self.coords, list(pose) + [0]):
            var.set(f"{value:.4f}")
        self.draw()

    def fit(self):
        self.view = None
        self.draw()

    def projection(self):
        if self.view is None:
            points = self.doc.aircraft_outline() if self.layer.get() == AIRCRAFT_LAYER else self.doc.data["deck"]["polygon_m"]
            if self.layer.get() == AIRCRAFT_LAYER:
                other = "unfolded" if self.doc.wing_form == "folded" else "folded"
                points += self.doc.aircraft_outline(form=other)
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            scale = min(max(1, self.canvas.winfo_width() - 90) / max(1, max(xs) - min(xs)),
                        max(1, self.canvas.winfo_height() - 90) / max(1, max(ys) - min(ys)))
            if self.canvas.winfo_width() > 10:
                self.view = [scale, self.canvas.winfo_width()/2 - (min(xs)+max(xs))/2*scale,
                             self.canvas.winfo_height()/2 + (min(ys)+max(ys))/2*scale]
            return [scale, self.canvas.winfo_width()/2 - (min(xs)+max(xs))/2*scale,
                    self.canvas.winfo_height()/2 + (min(ys)+max(ys))/2*scale]
        return self.view

    def screen(self, x, y):
        scale, ox, oy = self.projection()
        return x*scale + ox, oy - y*scale

    def world(self, x, y):
        scale, ox, oy = self.projection()
        return (x-ox)/scale, (oy-y)/scale

    def draw(self):
        self.canvas.delete("all")
        scale, _, _ = self.projection()
        # A world-aligned metre grid, coarsened at low zoom.
        step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if s*scale >= 65), 500)
        x0, y1 = self.world(0, 0)
        x1, y0 = self.world(self.canvas.winfo_width(), self.canvas.winfo_height())
        for x in range(math.floor(x0/step)*step, math.ceil(x1/step)*step+1, step):
            px, _ = self.screen(x, 0)
            self.canvas.create_line(px, 0, px, self.canvas.winfo_height(), fill="#e2e8f0")
            self.canvas.create_text(px+3, 12, text=f"{x}m", anchor="w", fill="#94a3b8")
        for y in range(math.floor(y0/step)*step, math.ceil(y1/step)*step+1, step):
            _, py = self.screen(0, y)
            self.canvas.create_line(0, py, self.canvas.winfo_width(), py, fill="#e2e8f0")
        if self.layer.get() == AIRCRAFT_LAYER:
            self.draw_aircraft()
            self.update_status()
            return
        for key, fill, outline in (("polygon_m", "#ffffff", "#e45757"), ("island_m", "#cbd5e1", "#475569")):
            points = [v for p in self.doc.data["deck"][key] for v in self.screen(*p[:2])]
            if len(points) >= 6:
                self.canvas.create_polygon(points, fill=fill, outline=outline, width=2)
        for name, pose, item in self.doc.objects("停机／保障阵位"):
            x, y = pose[:2]
            theta = math.radians(pose[2] if len(pose)>2 else 0)
            length, width = item.get("envelope_length_m", 22), item.get("envelope_width_m", 12)
            points = []
            for a,b in ((-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2)):
                points.extend(self.screen(x+a*math.cos(theta)-b*math.sin(theta), y+a*math.sin(theta)+b*math.cos(theta)))
            self.canvas.create_polygon(points, fill="", outline="#93c5fd", dash=(4,3))
            self.canvas.create_line(*self.screen(x,y), *self.screen(x+length/2*math.cos(theta),y+length/2*math.sin(theta)), arrow="last", fill="#2563eb")
            sx, sy = self.screen(x,y)
            self.canvas.create_text(sx, sy+12, text=name, fill="#2563eb", font=("Microsoft YaHei UI",9))
        self.draw_handles()
        self.update_status()

    def draw_handles(self):
        for i, (name, pose, _) in enumerate(self.doc.objects(self.layer.get())):
            x, y = self.screen(*pose[:2])
            color = "#f97316" if i == self.selected else "#0f766e"
            r = 7 if i == self.selected else 4
            self.canvas.create_oval(x-r,y-r,x+r,y+r, fill=color, outline="white", width=1)
            if self.layer.get() != "停机／保障阵位":
                self.canvas.create_text(x+9,y-9,text=name,anchor="w",fill=color)
    def draw_aircraft(self):
        origin = self.screen(0, 0)
        self.canvas.create_line(0, origin[1], self.canvas.winfo_width(), origin[1], fill="#94a3b8", dash=(3, 3))
        self.canvas.create_line(origin[0], 0, origin[0], self.canvas.winfo_height(), fill="#94a3b8", dash=(3, 3))
        other_form = "unfolded" if self.doc.wing_form == "folded" else "folded"
        other = [v for p in self.doc.aircraft_outline(form=other_form) for v in self.screen(*p)]
        if len(other) >= 6:
            self.canvas.create_polygon(other, fill="", outline="#94a3b8", dash=(5, 4), width=2)
        points = self.doc.aircraft_outline()
        vertices = [v for p in points for v in self.screen(*p)]
        if len(vertices) >= 6:
            self.canvas.create_polygon(vertices, fill="#dbeafe", outline="#2563eb", width=2)
        self.canvas.create_text(18, 28, anchor="nw", fill="#334155",
                                text=f"{self.doc.aircraft_type} · {self.wing_choice.get()} · 机体局部坐标（米）\n+X 向机头，+Y 向左翼；灰色虚线为另一形态")
        self.draw_handles()

    def update_status(self):
        layer = self.layer.get()
        label = f"{layer} · {self.doc.aircraft_type} · {self.wing_choice.get()}" if layer == AIRCRAFT_LAYER else layer
        self.status.set(f"{label} · {len(self.doc.objects(layer))} 个点 · 坐标单位：米 · {'有未保存修改' if self.doc.dirty else '已载入／已保存'}")
        self.title(f"甲板算例编辑器{' *' if self.doc.dirty else ''} — {self.doc.destination or self.doc.source}")

    def press(self, e):
        self.canvas.focus_set()
        candidates = []
        for i, (_, pose, _) in enumerate(self.doc.objects(self.layer.get())):
            x,y = self.screen(*pose[:2])
            candidates.append((math.hypot(x-e.x,y-e.y),i))
        if not candidates or min(candidates)[0] > 14:
            return
        self.selected = min(candidates)[1]
        self.tree.selection_set(str(self.selected))
        self.tree_select()
        self.dragging = False
        self.drag_ready = True

    def motion(self, e):
        if not getattr(self, "drag_ready", False):
            return
        try:
            step = float(self.snap.get())
            if not math.isfinite(step) or step < 0:
                raise ValueError()
        except ValueError:
            self.status.set("吸附步长请输入大于等于 0 的有限数字")
            return
        if not self.dragging:
            self.doc.checkpoint()
            self.dragging = True
        x, y = self.world(e.x,e.y)
        if step:
            x,y = round(x/step)*step, round(y/step)*step
        pose = self.doc.objects(self.layer.get())[self.selected][1]
        heading = pose[2] if len(pose)>2 else 0
        self.doc.set_pose(self.layer.get(),self.selected,[x,y,heading])
        self.draw()

    def release(self, _event=None):
        self.drag_ready = False
        if self.dragging:
            self.dragging = False
            self.refresh()
            self.tree_select()

    def cancel_drag(self):
        if self.dragging:
            self.doc.undo()
            self.doc.redo_stack.clear()
        self.drag_ready = self.dragging = False
        self.refresh()

    def zoom(self, e):
        self.release()
        x,y = self.world(e.x,e.y)
        scale = min(100, max(0.2, self.projection()[0]*(1.15 if e.delta>0 else 1/1.15)))
        self.view = [scale,e.x-x*scale,e.y+y*scale]
        self.draw()

    def pan_view(self, e):
        self.release()
        x,y = getattr(self,"pan",(e.x,e.y))
        self.view = list(self.projection())
        self.view[1] += e.x-x
        self.view[2] += e.y-y
        self.pan = (e.x,e.y)
        self.draw()

    def _shortcut_focus_in(self, event):
        if event.widget.winfo_class() in _TEXT_WIDGETS:
            self._shortcut_ime.restore()
        else:
            self._shortcut_ime.detach(event.widget)

    def _shortcut_destroy(self, event):
        if event.widget is self:
            self._shortcut_ime.restore()

    def rotation_key(self, event):
        key = event.keysym.lower()
        if os.name == "nt":
            key = {0x51: "q", 0x45: "e"}.get(getattr(event, "keycode", None), key)
        if key not in ("q", "e") or event.state & (0x4 | 0x8 | 0x20000):
            return None
        # Typing in coordinate fields and dialogs must never rotate a slot.
        if event.widget.winfo_class() in _TEXT_WIDGETS:
            return None
        degrees = 1 if event.state & 0x1 else 5
        if self.rotate_slot(degrees if key == "q" else -degrees):
            return "break"
        return None

    def rotate_slot(self, degrees):
        """Rotate any selected, orientable point (kept name for button callbacks)."""
        if self.layer.get() not in POSE_LAYERS or self.selected is None:
            return False
        self.release()
        objects = self.doc.objects(self.layer.get())
        if not 0 <= self.selected < len(objects):
            return False
        _, pose, _ = objects[self.selected]
        angle = ((pose[2] if len(pose) > 2 else 0) + degrees) % 360
        self.doc.checkpoint()
        self.doc.set_pose(self.layer.get(), self.selected, [pose[0], pose[1], angle])
        self.refresh()
        self.tree_select()
        self.status.set(
            f"{self.layer.get()} {objects[self.selected][0]} 朝向 {angle:.1f}°；"
            "Q/E 旋转 5°，Shift+Q/E 微调 1°。"
        )
        return True

    def apply(self):
        if self.selected is None:
            return
        try:
            values = [float(v.get()) for v in self.coords[:2]]
            values.append(0.0 if self.layer.get() in (AIRCRAFT_LAYER, "甲板轮廓", "舰岛轮廓") else float(self.coords[2].get()))
            if not all(math.isfinite(v) for v in values):
                raise ValueError("请输入有限数字")
            self.doc.checkpoint()
            self.doc.set_pose(self.layer.get(),self.selected,values)
            self.refresh()
        except ValueError as exc:
            messagebox.showerror("坐标错误",str(exc),parent=self)

    def open_point_editor(self, _event=None):
        """Open an explicit editor for an existing named point.

        Outline vertices continue to use the coordinate controls because they
        have no heading.  Existing point IDs stay immutable here: row IDs,
        corridor IDs, and runway IDs are referenced elsewhere in a layout.
        """
        if self.layer.get() not in POSE_LAYERS or self.selected is None:
            return "break" if _event is not None else None
        self.release()
        name, pose, _ = self.doc.objects(self.layer.get())[self.selected]
        dialog = EditPointDialog(self, self.layer.get(), name, pose)
        if dialog.result is None:
            return "break" if _event is not None else None
        self.doc.checkpoint()
        self.doc.set_pose(self.layer.get(), self.selected, dialog.result)
        self.refresh()
        self.tree_select()
        self.status.set(f"已编辑{self.layer.get()} {name}；Ctrl+Z 可撤销。")
        return "break" if _event is not None else None

    def new_keypoint(self):
        self.release()
        dialog = NewKeypointDialog(self, self.doc)
        if dialog.result is None:
            return
        try:
            self.selected = self.doc.add_keypoint(*dialog.result)
        except ValueError as exc:
            messagebox.showerror("无法新增通道／回收点", str(exc), parent=self)
            return
        self.layer.set("通道／回收点")
        self.refresh()
        self.tree_select()
        self.status.set("已新增通道／回收点；可拖拽或编辑坐标，保存后请重新运行路径检查。")

    def new_runway(self):
        self.release()
        dialog = NewRunwayDialog(self, self.doc)
        if dialog.result is None:
            return
        try:
            self.selected = self.doc.add_runway(*dialog.result)
        except ValueError as exc:
            messagebox.showerror("无法新增起飞点", str(exc), parent=self)
            return
        self.layer.set("弹射入口")
        self.refresh()
        self.tree_select()
        self.status.set("已新增起飞点；统一 JSON 会同时写入该阵位和 R_TO 起飞资源。若任务限制可选起飞点，请同步更新 eligibleFlightSites 后重新运行算法检查。")

    def update_slot_actions(self):
        layer = self.layer.get()
        orientable = layer in POSE_LAYERS and self.selected is not None
        enabled = layer == "停机／保障阵位" and self.selected is not None and self.doc.unified_payload is None
        self.delete_slot_button.configure(state="normal" if enabled else "disabled")
        self.new_slot_button.configure(state="normal" if self.doc.unified_payload is None else "disabled")
        self.new_keypoint_button.configure(state="normal" if layer == "通道／回收点" else "disabled")
        has_new_runway_candidate = any(
            str(slot["id"]) not in {str(runway["id"]) for runway in self.doc.data.get("runways", ())}
            for slot in self.doc.data["slots"]
        )
        self.new_runway_button.configure(
            state="normal" if layer == "弹射入口" and (self.doc.unified_payload is None or has_new_runway_candidate) else "disabled"
        )
        self.edit_point_button.configure(state="normal" if orientable else "disabled")
        for button in self.rotation_buttons.values():
            button.configure(state="normal" if orientable else "disabled")
        outline = layer in (AIRCRAFT_LAYER, "甲板轮廓", "舰岛轮廓")
        for button in (self.insert_vertex_button, self.delete_vertex_button):
            button.configure(state="normal" if outline and self.selected is not None else "disabled")
        self.coordinate_entries[2].configure(state="disabled" if outline else "normal")
        if layer in POSE_LAYERS:
            self.interaction_hint.configure(text="左键拖拽 · 滚轮缩放 · 右键平移\nQ / E：逆／顺时针 5°\nShift + Q / E：微调 1°\n0°向右，90°向上；Esc 取消拖动")
        else:
            self.interaction_hint.configure(text="左键拖拽顶点 · 滚轮缩放\n右键平移 · Esc 取消拖动" if outline else "左键拖拽 · 滚轮缩放\n右键平移 · Esc 取消拖动")
        if layer == AIRCRAFT_LAYER:
            self.aircraft_controls.pack(fill="x", pady=(0, 5), before=self.object_table)
            points = self.doc.aircraft_outline()
            length = max(p[0] for p in points) - min(p[0] for p in points)
            span = max(p[1] for p in points) - min(p[1] for p in points)
            self.geometry_hint.set(f"轮廓长 {length:.3f} m，宽 {span:.3f} m\n同机型共用；扩大时同步声明尺寸")
        else:
            self.aircraft_controls.pack_forget()
            self.geometry_hint.set("统一 JSON：阵位增删需同步业务定义和资源覆盖。" if self.doc.unified_payload is not None else "")

    def delete_slot_key(self, event):
        if event.widget.winfo_class() in _TEXT_WIDGETS or event.state & (0x4 | 0x8 | 0x20000):
            return None
        if self.layer.get() == "停机／保障阵位" and self.selected is not None:
            self.delete_selected_slot()
            return "break"
        return None

    def delete_selected_slot(self):
        if self.layer.get() != "停机／保障阵位" or self.selected is None:
            return
        self.release()
        slot_id = self.doc.objects(self.layer.get())[self.selected][0]
        try:
            self.doc.delete_slot(slot_id)
        except ValueError as exc:
            messagebox.showerror("无法删除阵位", str(exc), parent=self)
            return
        self.selected = min(self.selected, len(self.doc.data["slots"]) - 1)
        self.refresh()
        self.tree_select()
        self.status.set(f"已删除阵位 {slot_id}；Ctrl+Z 可撤销。保存后请重新运行算法。")

    def new_slot(self):
        self.release()
        template_id = None
        if self.layer.get() == "停机／保障阵位" and self.selected is not None:
            template_id = self.doc.objects(self.layer.get())[self.selected][0]
        dialog = NewSlotDialog(self, self.doc, template_id)
        if dialog.result is None:
            return
        try:
            self.selected = self.doc.add_slot(*dialog.result)
        except ValueError as exc:
            messagebox.showerror("无法新增阵位", str(exc), parent=self)
            return
        self.layer.set("停机／保障阵位")
        self.refresh()
        self.tree_select()
        self.status.set("已新增阵位；请拖到空位或输入坐标，保存后重新运行算法检查间距与路径。")

    def insert(self):
        if self.selected is None:
            return
        try:
            self.doc.insert_vertex(self.layer.get(),self.selected)
            self.selected += 1
            self.refresh()
        except ValueError as exc:
            messagebox.showinfo("增删顶点",str(exc),parent=self)

    def delete(self):
        if self.selected is None:
            return
        try:
            self.doc.delete_vertex(self.layer.get(),self.selected)
            self.selected = None
            self.refresh()
        except ValueError as exc:
            messagebox.showinfo("增删顶点",str(exc),parent=self)

    def history(self, redo):
        self.release()
        (self.doc.redo if redo else self.doc.undo)()
        self.selected = None
        self.refresh()

    def check(self):
        errors,warnings = self.doc.validate()
        if not errors and self.doc.case_algorithm:
            try:
                validate_case(build_unified_output(self.doc.data, self.doc.unified_payload), self.doc.case_algorithm)
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(str(exc))
        messagebox.showinfo("布局检查", "\n".join(errors+warnings) if errors else "轮廓检查通过。\n"+"\n".join(warnings), parent=self)

    def export_json(self):
        self.save(True, json_only=True)

    def save(self, save_as=False, *, json_only=False):
        self.release()
        path = self.doc.destination
        unified = self.doc.unified_payload is not None or json_only
        if save_as or path is None:
            path = filedialog.asksaveasfilename(
                parent=self, title="保存统一 layout JSON" if unified else "保存布局",
                initialdir=CASE_DIRECTORY if self.doc.case_algorithm and CASE_DIRECTORY.is_dir() else self.doc.source.parent,
                initialfile=(f'{self.doc.unified_payload["schemeID"]}.json' if self.doc.case_template and self.doc.case_algorithm
                             else "edited_layout.json" if unified else "edited_layout.yaml"),
                defaultextension=".json" if unified else ".yaml",
                filetypes=[("统一 layout JSON", "*.json")] if unified else [("YAML", "*.yaml *.yml"), ("统一 layout JSON", "*.json")])
        if not path:
            return
        template_path = None
        if Path(path).suffix.lower() == ".json" and self.doc.unified_payload is None and self.doc.json_template_path is None:
            # A YAML geometry file has no authoritative business task catalogue.
            if not self.doc.data.get("metadata", {}).get("layout_input", {}).get("source_payload"):
                template_path = filedialog.askopenfilename(
                    parent=self, title="选择匹配机型与阵位编号的统一 JSON 业务模板",
                    initialdir=ROOT/".bawooha-docs"/"系统院输入输出", filetypes=[("统一 layout JSON", "*.json")])
                if not template_path:
                    return
        try:
            path = self.doc.save(path, template_path=template_path)
        except Exception as exc:
            messagebox.showerror("保存失败",str(exc),parent=self)
            return
        self.refresh()
        self.status.set(f"已保存：{path}。请重新运行算法检查路径和间距。")
        if self.on_saved:
            self.on_saved(path)

    def can_discard(self):
        return not self.doc.dirty or messagebox.askyesno("未保存修改", "放弃未保存的修改？",parent=self)

    def new_case(self):
        self.release()
        if not self.can_discard():
            return
        path = filedialog.askopenfilename(parent=self, title="选择完整的算例 JSON 模板",
                                          initialdir=CASE_DIRECTORY, filetypes=[("算例 JSON", "*.json")])
        if not path:
            return
        try:
            doc = LayoutDocument(path)
            draft = CaseDraft(doc.unified_payload, new=True)
            result = CaseDialog(self, draft).result
            if not result:
                return
            doc.apply_case(*result)
            doc.case_template = doc.source
            doc.undo_stack.clear()
        except (ValueError, TypeError, KeyError, OSError) as exc:
            messagebox.showerror("无法新建算例", str(exc), parent=self)
            return
        self.show_document(doc)
        self.status.set("算例校验通过，尚未保存。请保存到「算例」目录。")

    def edit_case(self):
        self.release()
        if self.doc.unified_payload is None:
            messagebox.showinfo("算例编排", "请打开完整的算例 JSON，或从 JSON 模板新建。", parent=self)
            return
        try:
            draft = CaseDraft(build_unified_output(self.doc.data, self.doc.unified_payload))
            result = CaseDialog(self, draft, self.doc.case_algorithm).result
            if not result:
                return
            self.doc.apply_case(*result)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            messagebox.showerror("无法编排算例", str(exc), parent=self)
            return
        self.selected = None
        self.refresh()
        self.status.set("算例校验通过，尚未保存。")

    def open(self):
        if not self.can_discard():
            return
        path = filedialog.askopenfilename(parent=self, initialdir=self.doc.source.parent,
                                          filetypes=[("布局文件", "*.json *.yaml *.yml"), ("统一 layout JSON", "*.json"), ("YAML", "*.yaml *.yml")])
        if not path:
            return
        try:
            doc = LayoutDocument(path)
        except Exception as exc:
            messagebox.showerror("打开失败",str(exc),parent=self)
            return
        self.show_document(doc)

    def show_document(self, doc):
        self.doc = doc
        self.aircraft_choice.set(doc.aircraft_type)
        self.wing_choice.set("折叠")
        self.aircraft_box.configure(values=list(doc.data["aircraft_types"]))
        self.selected = None
        self.view = None
        self.refresh()

    def close(self):
        self.release()
        if self.can_discard():
            self.destroy()


def main():
    import sys
    root = tk.Tk()
    root.withdraw()
    try:
        source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LAYOUT_INPUT
        if len(sys.argv) == 1 and not DEFAULT_LAYOUT_INPUT.is_file():
            source = filedialog.askopenfilename(
                parent=root,
                title="选择甲板算例或布局文件",
                initialdir=CASE_DIRECTORY if CASE_DIRECTORY.is_dir() else DEFAULT_LAYOUT_INPUT.parent,
                filetypes=[("布局文件", ("*.json", "*.yaml", "*.yml")), ("所有文件", "*")],
            )
            if not source:
                root.destroy()
                return
        editor = LayoutEditor(root, source)
    except Exception as exc:
        messagebox.showerror("布局编辑器", str(exc), parent=root)
        root.destroy()
        return
    editor.bind("<Destroy>", lambda e: root.destroy() if e.widget is editor else None, add="+")
    root.mainloop()


if __name__ == "__main__":
    main()
