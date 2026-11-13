"""Visual V2 layout editor. Run: python -m deck_rl_v2.layout_editor [scene.yaml]."""
from __future__ import annotations

import copy
import math
import os
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import yaml
from shapely.geometry import Point, Polygon
from shapely.validation import explain_validity

from .scenario import _load_yaml_with_inheritance, load_scenario_v2

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "deck_v2_4ac.yaml"


class LayoutDocument:
    """Edits a fully resolved scenario; source files remain untouched until save."""

    def __init__(self, path):
        self.source = Path(path).resolve()
        load_scenario_v2(self.source)
        self.data = _load_yaml_with_inheritance(self.source)
        self.saved = copy.deepcopy(self.data)
        self.undo_stack = []
        self.redo_stack = []
        self.destination = None

    @property
    def dirty(self):
        return self.data != self.saved

    def checkpoint(self):
        self.undo_stack.append(copy.deepcopy(self.data))
        self.undo_stack = self.undo_stack[-100:]
        self.redo_stack.clear()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(copy.deepcopy(self.data))
            self.data = self.undo_stack.pop()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(copy.deepcopy(self.data))
            self.data = self.redo_stack.pop()

    def objects(self, layer):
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

    def suggest_slot_id(self, row_id):
        used = {str(slot["id"]) for slot in self.data["slots"]}
        number = 1
        while f"{row_id}{number:02d}" in used:
            number += 1
        return f"{row_id}{number:02d}"

    def prepare_slot(self, slot_id, row_id, pose, position=None, template_id=None):
        """Validate before any mutation. Position is zero-based in row.slot_ids."""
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

    def delete_slot(self, slot_id):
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
        if layer not in ("甲板轮廓", "舰岛轮廓"):
            raise ValueError("仅轮廓支持增删顶点")
        return self.data["deck"]["polygon_m" if layer == "甲板轮廓" else "island_m"]

    def insert_vertex(self, layer, index):
        points = self.vertices(layer)
        a, b = points[index], points[(index + 1) % len(points)]
        self.checkpoint()
        points.insert(index + 1, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])

    def delete_vertex(self, layer, index):
        points = self.vertices(layer)
        if len(points) <= 3:
            raise ValueError("轮廓至少保留三个顶点")
        self.checkpoint()
        points.pop(index)

    def validate(self):
        errors, warnings = [], []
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

    def save(self, destination):
        errors, _ = self.validate()
        if errors:
            raise ValueError("\n".join(errors))
        destination = Path(destination).resolve()
        # Serialize the resolved document, so moving it cannot break extends links.
        fd, temporary = tempfile.mkstemp(prefix=".layout-", suffix=".yaml", dir=destination.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                yaml.safe_dump(self.data, stream, allow_unicode=True, sort_keys=False)
            load_scenario_v2(temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.destination = destination
        self.saved = copy.deepcopy(self.data)
        return destination


LAYERS = ("停机／保障阵位", "甲板轮廓", "舰岛轮廓", "行入口", "通道／回收点", "弹射入口")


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
        for label, command in (("打开 YAML", self.open), ("保存", self.save), ("另存为…", lambda: self.save(True)),
                               ("撤销", lambda: self.history(False)), ("重做", lambda: self.history(True)),
                               ("检查布局", self.check), ("适应窗口", self.fit)):
            ttk.Button(bar, text=label, command=command).pack(side="left", padx=3)
        ttk.Label(bar, text="吸附步长(m)").pack(side="left", padx=(18, 4))
        ttk.Combobox(bar, textvariable=self.snap, values=("0", "0.1", "0.5", "1"), width=6).pack(side="left")
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10)
        left = ttk.Frame(body, padding=6)
        body.add(left, weight=0)
        box = ttk.Combobox(left, textvariable=self.layer, values=LAYERS, state="readonly", width=25)
        box.pack(fill="x", pady=(0, 8))
        box.bind("<<ComboboxSelected>>", lambda e: self.change_layer())
        table = ttk.Frame(left)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("x", "y"), show="tree headings", height=10, selectmode="browse")
        self.tree.heading("#0", text="对象／顶点")
        self.tree.column("#0", width=98)
        for key in ("x", "y"):
            self.tree.heading(key, text=f"{key.upper()} (m)")
            self.tree.column(key, width=67, anchor="e")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.tree_select)
        for label, variable in zip(("X (m)", "Y (m)", "朝向 (°)"), self.coords):
            row = ttk.Frame(left)
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=label, width=11).pack(side="left")
            entry = ttk.Entry(row, textvariable=variable, width=15)
            entry.pack(side="right", fill="x", expand=True)
            entry.bind("<Return>", lambda e: self.apply())
        rotation = ttk.Frame(left)
        rotation.pack(fill="x", pady=3)
        self.rotation_buttons = {}
        for degrees in (-5, -1, 1, 5):
            button = ttk.Button(rotation, text=f"{degrees:+d}°", width=5,
                                command=lambda d=degrees: self.rotate_slot(d))
            button.pack(side="left", fill="x", expand=True, padx=1)
            self.rotation_buttons[degrees] = button
        ttk.Button(left, text="应用坐标／朝向", command=self.apply).pack(fill="x", pady=5)
        slot_actions = ttk.Frame(left)
        slot_actions.pack(fill="x", pady=3)
        ttk.Button(slot_actions, text="新增阵位…", command=self.new_slot).pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.delete_slot_button = ttk.Button(slot_actions, text="删除阵位", command=self.delete_selected_slot, state="disabled")
        self.delete_slot_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        ttk.Button(left, text="在选中顶点后插入中点", command=self.insert).pack(fill="x", pady=3)
        ttk.Button(left, text="删除选中顶点", command=self.delete).pack(fill="x", pady=3)
        ttk.Label(left, text="左键拖拽 · 滚轮缩放 · 右键平移\nQ / E：逆／顺时针 5°\nShift + Q / E：微调 1°\n0°向右，90°向上；Esc 取消拖动", foreground="#64748b").pack(anchor="w", pady=10)
        self.canvas = tk.Canvas(body, bg="#f1f5f9", highlightthickness=0)
        body.add(self.canvas, weight=1)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-3>", lambda e: setattr(self, "pan", (e.x, e.y)))
        self.canvas.bind("<B3-Motion>", self.pan_view)
        ttk.Label(self, textvariable=self.status, padding=10, anchor="w").pack(fill="x")

    def refresh(self):
        selected = self.selected
        self.tree.delete(*self.tree.get_children())
        for i, (name, pose, _) in enumerate(self.doc.objects(self.layer.get())):
            self.tree.insert("", "end", iid=str(i), text=name, values=(f"{pose[0]:.3f}", f"{pose[1]:.3f}"))
        if selected is not None and self.tree.exists(str(selected)):
            self.tree.selection_set(str(selected))
            self.tree.see(str(selected))
        else:
            self.selected = None
            for variable in self.coords:
                variable.set("")
        self.update_slot_actions()
        self.title(f"甲板布局编辑器{' *' if self.doc.dirty else ''} — {self.doc.destination or self.doc.source}")
        self.draw()

    def change_layer(self):
        self.selected = None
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
            points = self.doc.data["deck"]["polygon_m"]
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
        for i, (name, pose, _) in enumerate(self.doc.objects(self.layer.get())):
            x, y = self.screen(*pose[:2])
            color = "#f97316" if i == self.selected else "#0f766e"
            r = 7 if i == self.selected else 4
            self.canvas.create_oval(x-r,y-r,x+r,y+r, fill=color, outline="white", width=1)
            if self.layer.get() != "停机／保障阵位":
                self.canvas.create_text(x+9,y-9,text=name,anchor="w",fill=color)
        self.status.set(f"{self.layer.get()} · {len(self.doc.objects(self.layer.get()))} 个点 · 坐标单位：米 · {'有未保存修改' if self.doc.dirty else '已载入／已保存'}")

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
        if self.layer.get() != "停机／保障阵位" or self.selected is None:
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
        self.status.set(f"阵位 {objects[self.selected][0]} 朝向 {angle:.1f}°；Q/E 旋转 5°，Shift+Q/E 微调 1°。")
        return True

    def apply(self):
        if self.selected is None:
            return
        try:
            values = [float(v.get()) for v in self.coords]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("请输入有限数字")
            self.doc.checkpoint()
            self.doc.set_pose(self.layer.get(),self.selected,values)
            self.refresh()
        except ValueError as exc:
            messagebox.showerror("坐标错误",str(exc),parent=self)

    def update_slot_actions(self):
        enabled = self.layer.get() == "停机／保障阵位" and self.selected is not None
        self.delete_slot_button.configure(state="normal" if enabled else "disabled")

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
        messagebox.showinfo("布局检查", "\n".join(errors+warnings) if errors else "轮廓检查通过。\n"+"\n".join(warnings), parent=self)

    def save(self, save_as=False):
        self.release()
        path = self.doc.destination
        if save_as or path is None:
            path = filedialog.asksaveasfilename(parent=self, title="保存独立的 V2 场景配置", initialdir=ROOT/"configs",
                                                initialfile="edited_layout.yaml", defaultextension=".yaml", filetypes=[("YAML","*.yaml")])
        if not path:
            return
        try:
            path = self.doc.save(path)
        except Exception as exc:
            messagebox.showerror("保存失败",str(exc),parent=self)
            return
        self.refresh()
        self.status.set(f"已保存：{path}。请重新运行算法检查路径和间距。")
        if self.on_saved:
            self.on_saved(path)

    def can_discard(self):
        return not self.doc.dirty or messagebox.askyesno("未保存修改", "放弃未保存的修改？",parent=self)

    def open(self):
        if not self.can_discard():
            return
        path = filedialog.askopenfilename(parent=self, initialdir=ROOT/"configs", filetypes=[("YAML","*.yaml *.yml")])
        if not path:
            return
        try:
            doc = LayoutDocument(path)
        except Exception as exc:
            messagebox.showerror("打开失败",str(exc),parent=self)
            return
        self.doc = doc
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
        editor = LayoutEditor(root, sys.argv[1] if len(sys.argv)>1 else DEFAULT)
    except Exception as exc:
        messagebox.showerror("布局编辑器", str(exc), parent=root)
        root.destroy()
        return
    editor.bind("<Destroy>", lambda e: root.destroy() if e.widget is editor else None, add="+")
    root.mainloop()


if __name__ == "__main__":
    main()
