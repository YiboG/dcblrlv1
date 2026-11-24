"""Desktop demo GUI for the V2 layout / two-phase / path pipeline.

Run from the project root:

    py -m deck_rl_v2.gui

The GUI is a thin viewer around the same solvers used by the CLI.  It runs the
pipeline in a worker thread, logs the phases, draws the deck, paths and Gantt,
and replays the fixed-step simulator with a time slider.
"""

from __future__ import annotations

from .algorithms import (ALGORITHMS, algorithm_capability, execution_text, algorithm_id,
                         solve_with_algorithm, validate_selection, execution_label,
                         execution_record, UnsupportedAlgorithmError, export_rejection)
from .batch_visits import HOP

import math
import json
import os
import queue
import threading
import time
import tkinter as tk
import yaml
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from tkinter import messagebox, ttk

from .figure import write_layout_svg
from .geometry import (
    aircraft_polygon,
    deck_polygon,
    display_form_for_state,
    island_polygon,
    slot_envelope,
    tow_polygon,
)
from .labels import (
    LEGEND_ISLAND,
    LEGEND_TUG,
    TASK_COLORS,
    TASK_LABELS,
    TASK_ORDER,
    aircraft_type_label,
    runway_label,
    solver_label,
    state_label,
    status_label,
)
from .pipeline import export_report, solve_scenario
from .contingencies import apply_contingencies
from .scenario import apply_mission_input, load_scenario_v2
from .layout_input import DEFAULT_LAYOUT_INPUT, compile_layout_input, list_layout_batches
from .simulator import DeckSimulatorV2
from .two_phase import solve_two_phase_scenario

try:
    from PIL import Image, ImageChops, ImageDraw, ImageTk
except Exception:  # pragma: no cover - optional image path
    Image = None
    ImageChops = None
    ImageDraw = None
    ImageTk = None


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "configs"
DEMO_ALGORITHM_IDS = (
    "batch_cmax_cp",
    "masked_ppo_curve_rrt",
    "static_deck_v1",
    "static_deck_rl_v1",
)
STATIC_DECK_ALGORITHM_IDS = frozenset({
    "static_deck_v1",
    "static_deck_rl_v1",
})
ASSET_ROOT = ROOT / "assets" / "aircraft"
OUTPUT_ROOT = ROOT / "output" / "gui"
# 预生成的特情处置演示结果；环境变量可指向别处，便于换案例而不改代码。
CONTINGENCY_DEMO_DIR = Path(os.environ.get(
    "DECK_V2_CONTINGENCY_DEMO",
    str(OUTPUT_ROOT / "特情演示-B07-TO-不可用")))

HISTORICAL_SCENARIOS = {
    "历史 YAML · 4 机（4ac）": CONFIG_ROOT / "deck_v2_4ac.yaml",
    "历史 YAML · 10 机（10ac）": CONFIG_ROOT / "deck_v2_10ac.yaml",
    "历史 YAML · 15 机（15ac）": CONFIG_ROOT / "deck_v2_15ac.yaml",
    "历史 YAML · 照片18阵位 · 15机任务": CONFIG_ROOT / "photo_18_305x71m_15ac.yaml",
}
BASEDATA_ROOT = ROOT / ".bawooha-docs" / "basedata29任务"
BASEDATA_SCENARIOS = {
    count: f"历史 YAML · BaseData 29阵位 · {count}机" for count in (4, 10, 15)
}
HISTORICAL_SCENARIOS.update({label: BASEDATA_ROOT / f"scenario_{count}ac.yaml"
                  for count, label in BASEDATA_SCENARIOS.items()
                  if (BASEDATA_ROOT / f"scenario_{count}ac.yaml").exists()})
SCENARIOS: dict[str, Path] = {}
SCENARIO_SELECTIONS: dict[str, dict] = {}
SCENARIO_DIRECTORY_SETTING = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / ".deck_rl_v2" / "scenario_directory.txt"


def _initial_scenario_directory() -> Path:
    try:
        saved = SCENARIO_DIRECTORY_SETTING.read_text(encoding="utf-8")
        if saved and Path(saved).is_absolute() and Path(saved).is_dir():
            return Path(saved)
    except (OSError, ValueError):
        pass
    return Path(os.environ.get("DECK_V2_CONFIG_DIR", str(DEFAULT_LAYOUT_INPUT.parent / "算例"))).resolve()


SCENARIO_DIRECTORY = _initial_scenario_directory()


def refresh_scenario_choices(directory: Path | None = None) -> None:
    """Discover input configurations in one directory; labels are filenames."""
    choices: dict[str, Path] = {}
    selections: dict[str, dict] = {}
    directory = Path(directory or SCENARIO_DIRECTORY)
    sources = sorted((p for p in directory.iterdir() if p.is_file()
                      and p.suffix.lower() in {'.json', '.yaml', '.yml'}),
                     key=lambda p: (p.name != DEFAULT_LAYOUT_INPUT.name, p.name.casefold())) if directory.exists() else []
    for source in sources:
        try:
            if source.suffix.lower() != '.json':
                raw = yaml.safe_load(source.read_text(encoding='utf-8-sig'))
                if isinstance(raw, dict) and raw.get('schema_version') == 2 and 'fleet' in raw:
                    choices[source.name] = source.resolve()
                continue
            raw = json.loads(source.read_text(encoding='utf-8-sig'))
            if not isinstance(raw, dict) or not {'baseData', 'batches'} <= raw.keys():
                continue
            batches = list_layout_batches(source)
            for batch in batches:
                label = source.name if len(batches) == 1 else f"{source.name} · {batch['batch_id']}"
                choices[label] = source.resolve()
                selections[label] = {"batch_id": batch["batch_id"], "layout_id": None}
        except (ValueError, OSError, yaml.YAMLError):
            continue
    if not choices:
        label = DEFAULT_LAYOUT_INPUT.name
        choices[label] = DEFAULT_LAYOUT_INPUT
        selections[label] = {"batch_id": None, "layout_id": None}
    SCENARIOS.clear()
    SCENARIOS.update(choices)
    SCENARIO_SELECTIONS.clear()
    SCENARIO_SELECTIONS.update(selections)


def load_gui_scenario(path: Path, *, batch_id=None, layout_id=None):
    if path.suffix.lower() == ".json":
        return compile_layout_input(path, batch_id=batch_id, layout_id=layout_id)
    return load_scenario_v2(path)


def prepare_gui_execution_scenario(scenario, selected_algorithm: str):
    """Keep the static-deck candidate catalogue identical across entry points.

    The generic execution projection deliberately trims a unified input to the
    normal recovery/support/launch pools. Static-deck scheduling instead uses
    its complete declared slot catalogue for recovery parking, temporary
    relocation, support, and launch staging. Applying that generic trim only
    in the GUI would make it solve a different problem from the CLI.
    """
    if selected_algorithm in STATIC_DECK_ALGORITHM_IDS:
        return scenario, None

    from .execution_input import prepare_execution_scenario
    prepared = prepare_execution_scenario(scenario)
    return prepared, prepared.metadata.get("execution_projection", {})


refresh_scenario_choices()


STAGED_FLOW_LABEL = '回收布列→保障站→起飞前停机展翼→滑行放飞'


def _source_scheduling_mode(scenario):
    """Presentation follows the selected input, including partial replay plans."""
    return scenario.metadata.get('layout_input', {}).get('source_payload', {}).get(
        'baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode')


def _flow_label(scenario, plan=None):
    mode = _source_scheduling_mode(scenario)
    if mode == 'staged_batch':
        return STAGED_FLOW_LABEL
    if mode == 'batch' or (mode is None and plan is not None and plan.batch_context):
        if scenario.metadata.get('batch', {}).get('multi_site_support'):
            return '整批回收→多阵位保障→顺序放飞'
        return '整批回收→整批保障→顺序放飞'
    if mode == 'rolling_serial':
        return '原位滚动一站式'
    return ''


def _flow_gate_markers(scenario, plan):
    landing=(('landing_gate_min','全批着舰通道释放','#d97706'),) if plan.batch_context.get('landing_route') else ()
    if _source_scheduling_mode(scenario) == 'staged_batch':
        return landing+(('recovery_gate_min', '全批回收停妥', '#2563eb'),
                ('readiness_gate_min', '全批待飞就绪', '#16a34a'))
    if plan.batch_context:
        return landing+(('recovery_gate_min', '全批回收', '#2563eb'),
                ('service_gate_min', '全批保障', '#16a34a'))
    return ()


def _flow_gate_value(scenario, plan, key):
    if key=="landing_gate_min":return plan.batch_context.get("landing_route",{}).get("protected_until_min")
    if _source_scheduling_mode(scenario) == 'staged_batch':
        staged = plan.batch_context.get('staged_flow', {})
        if key in staged:
            return staged[key]
    return plan.batch_context.get(key)


def _flow_summary(scenario, plan):
    ctx = plan.batch_context
    def minute(key):
        value = _flow_gate_value(scenario, plan, key)
        return '未完成' if value is None else f'{value:.2f} 分钟'
    if _source_scheduling_mode(scenario) == 'staged_batch':
        return (f'{STAGED_FLOW_LABEL}：全批回收停妥 {minute("recovery_gate_min")}，'
                f'全批起飞前保障完成并待飞 {minute("readiness_gate_min")}；'
                f'首架计划抵达至末架放飞 {minute("objective_elapsed_min")}。'
                f'放飞次序：{"→".join(ctx.get("launch_order", ()))}')
    return (f'整批流程：回收完成 {minute("recovery_gate_min")}，'
            f'保障完成 {minute("service_gate_min")}；'
            f'首架计划抵达至末架放飞 {minute("objective_elapsed_min")}。'
            f'放飞次序：{"→".join(ctx.get("launch_order", ()))}')


class ScenarioPathTooltip:
    """Path tooltip for both the selected value and open dropdown rows."""

    def __init__(self, widget):
        self.widget = widget
        self.window = None
        self.pending = None
        self.text = ''
        self.motion_command = widget.register(self._row_motion)
        self.leave_command = widget.register(self.hide)
        widget.bind('<Enter>', self._selected, add='+')
        widget.bind('<Leave>', lambda _event: self.hide(), add='+')
        widget.bind('<ButtonPress>', lambda _event: self.hide(), add='+')
        widget.bind('<Destroy>', lambda _event: self.hide(), add='+')

    def show(self, label, x, y):
        path = SCENARIOS.get(label)
        text = str(path.resolve()) if path else ''
        if text == self.text and (self.window or self.pending):
            return
        self.hide()
        self.text = text
        if text:
            def display():
                self.pending = None
                self.window = tk.Toplevel(self.widget)
                self.window.overrideredirect(True)
                self.window.attributes('-topmost', True)
                ttk.Label(self.window, text=text, padding=6, relief='solid').pack()
                self.window.geometry(f'+{x + 12}+{y + 18}')
            self.pending = self.widget.after(450, display)

    def hide(self):
        if self.pending:
            self.widget.after_cancel(self.pending)
            self.pending = None
        if self.window:
            self.window.destroy()
            self.window = None
        self.text = ''

    def _selected(self, event):
        self.show(self.widget.get(), event.x_root, event.y_root)

    def bind_dropdown(self):
        popdown = self.widget.tk.call('ttk::combobox::PopdownWindow', self.widget)
        self.listbox = f'{popdown}.f.l'
        self.widget.tk.call('bind', self.listbox, '<Motion>', f'{self.motion_command} %y %X %Y')
        self.widget.tk.call('bind', self.listbox, '<Leave>', self.leave_command)
        self.widget.tk.call('bind', self.listbox, '<Unmap>', self.leave_command)

    def _row_motion(self, y, x_root, y_root):
        index = int(self.widget.tk.call(self.listbox, 'nearest', y))
        values = self.widget.cget('values')
        if 0 <= index < len(values):
            self.show(values[index], int(x_root), int(y_root))

COLORS = [
    "#dc2626", "#2563eb", "#16a34a", "#ea580c", "#7c3aed",
    "#9333ea", "#0e7490", "#b45309", "#be123c", "#1d4ed8",
    "#15803d", "#c2410c", "#6d28d9", "#a21caf", "#0f766e",
]


@dataclass(frozen=True)
class Projection:
    minx: float
    maxy: float
    scale: float
    offset_x: float
    offset_y: float

    def px(self, x: float) -> float:
        return self.offset_x + (x - self.minx) * self.scale

    def py(self, y: float) -> float:
        return self.offset_y + (self.maxy - y) * self.scale


def projection_for(scenario, width: int, height: int, margin: int = 18) -> Projection:
    return projection_for_bounds(deck_polygon(scenario).bounds, width, height, margin)


def projection_for_bounds(bounds, width: int, height: int, margin: int = 18) -> Projection:
    """Shared aspect-preserving projection for YAML and input-only JSON scenes."""
    minx, miny, maxx, maxy = bounds
    span_x = max(maxx - minx, 1e-9)
    span_y = max(maxy - miny, 1e-9)
    scale = min(max(1, width - 2 * margin) / span_x, max(1, height - 2 * margin) / span_y)
    used_w = span_x * scale
    used_h = span_y * scale
    return Projection(
        minx=minx,
        maxy=maxy,
        scale=scale,
        offset_x=(width - used_w) / 2.0,
        offset_y=(height - used_h) / 2.0,
    )


def _display_aircraft(canvas, scenario, polygon, pose, projection, tag):
    coords = _polygon_coords(polygon, projection)
    payload = scenario.metadata.get("layout_input", {}).get("source_payload", {})
    scale = payload.get("display", {}).get("aircraft_outline_scale", 1)
    if isinstance(scale, (int, float)) and 0 < scale < 1:
        canvas.create_polygon(coords, fill="", outline="#64748b", width=1,
                              dash=(3, 2), tags=(tag,))
        centre = (projection.px(pose.x), projection.py(pose.y))
        return [centre[i % 2] + scale * (v - centre[i % 2]) for i, v in enumerate(coords)]
    return coords


def _polygon_coords(polygon, projection: Projection) -> list[float]:
    coords: list[float] = []
    for x, y in polygon.exterior.coords[:-1]:
        coords.extend((projection.px(x), projection.py(y)))
    return coords


def _color_for(index: int) -> str:
    return COLORS[index % len(COLORS)]


def _path_pose(movement, fraction: float):
    """Interpolate a movement pose and its travel-direction tangent."""

    poses = movement.poses
    if not poses:
        return None, None
    if len(poses) == 1:
        return poses[0], None
    distances = [0.0]
    for left, right in zip(poses, poses[1:]):
        distances.append(
            distances[-1] + math.hypot(right.x - left.x, right.y - left.y)
        )
    total = distances[-1]
    target = max(0.0, min(1.0, fraction)) * total
    index = 0
    while index + 1 < len(distances) and distances[index + 1] < target:
        index += 1
    index = min(index, len(poses) - 2)
    left = poses[index]
    right = poses[index + 1]
    span = distances[index + 1] - distances[index]
    ratio = 0.0 if span <= 1e-12 else (target - distances[index]) / span
    pose = type(left)(
        left.x + (right.x - left.x) * ratio,
        left.y + (right.y - left.y) * ratio,
        left.heading_deg
        + ((right.heading_deg - left.heading_deg + 180.0) % 360.0 - 180.0)
        * ratio,
    )
    dx = right.x - left.x
    dy = right.y - left.y
    length = math.hypot(dx, dy)
    tangent = (dx / length, dy / length) if length > 1e-12 else None
    return pose, tangent


def render_aircraft_rgba(
    type_name: str,
    heading: float,
    scale: float,
    aircraft_type=None,
    form: str = "folded",
):
    """Return a rotated RGBA aircraft picture clipped to the folded outline."""

    if Image is None:
        return None
    type_name = {"A类飞机": "J15", "B类飞机": "F35C", "C类飞机": "E2C"}.get(type_name, type_name)
    folded_path = ASSET_ROOT / f"{type_name}_folded.png"
    if form == "folded":
        path = folded_path if folded_path.exists() else ASSET_ROOT / f"{type_name}.png"
    else:
        path = ASSET_ROOT / f"{type_name}.png"
    if not path.exists():
        return None
    length_m = 10.0 if aircraft_type is None else aircraft_type.outline_length_m
    target = max(8, int(round(length_m * scale)))
    try:
        source = Image.open(path).convert("RGBA")
        aspect = source.width / max(1, source.height)
        if form == "unfolded" and aircraft_type is not None:
            aspect = (
                aircraft_type.unfolded_span_m
                / max(1e-9, aircraft_type.outline_length_m)
            )
        width_px = max(6, int(round(target * aspect)))
        height_px = max(6, int(round(target)))
        image = source.resize((width_px, height_px), Image.LANCZOS)
        if (
            form == "folded"
            and not folded_path.exists()
            and aircraft_type is not None
            and aircraft_type.outline_points_m
        ):
            unfolded_width_m = length_m * aspect
            points = [
                (
                    (0.5 - float(by) / unfolded_width_m) * width_px,
                    (0.5 - float(bx) / length_m) * height_px,
                )
                for bx, by in aircraft_type.outline_points_m
            ]
            mask = Image.new("L", (width_px, height_px), 0)
            ImageDraw.Draw(mask).polygon(points, fill=255)
            image.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
        return image.rotate(
            -(90.0 - heading), expand=True, resample=Image.BICUBIC
        )
    except Exception:
        return None


class DeckAircraftDialog(tk.Toplevel):
    """Editor for aircraft already parked on deck (static obstacles)."""

    def __init__(
        self,
        parent: tk.Misc,
        scenario,
        entries: list[dict[str, object]],
        on_apply,
    ) -> None:
        super().__init__(parent)
        self.title("甲板已有飞机（静止障碍）")
        self.transient(parent)
        self.geometry("920x560")
        self.minsize(760, 420)
        self.resizable(True, True)
        self.scenario = scenario
        self.on_apply = on_apply
        self.entries = [dict(item) for item in entries]
        self.id_var = tk.StringVar(value=self._next_id())
        self.type_var = tk.StringVar(value=next(iter(scenario.aircraft_types)))
        self.slot_var = tk.StringVar(value=scenario.slots[0].id)
        self.wings_var = tk.StringVar(value="折翼")
        self._build()
        self._refresh()
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda _event: self._close())

    def _next_id(self) -> str:
        used = {str(item["id"]) for item in self.entries}
        index = 1
        while f"D{index:02d}" in used:
            index += 1
        return f"D{index:02d}"

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="添加甲板飞机", padding=8)
        form.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(form, text="编号").grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.id_var, width=8).grid(
            row=0, column=1, padx=(4, 12)
        )
        ttk.Label(form, text="机型").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            form,
            textvariable=self.type_var,
            values=list(self.scenario.aircraft_types),
            width=8,
            state="readonly",
        ).grid(row=0, column=3, padx=(4, 12))
        ttk.Label(form, text="机位").grid(row=0, column=4, sticky="w")
        ttk.Combobox(
            form,
            textvariable=self.slot_var,
            values=[slot.id for slot in self.scenario.slots],
            width=8,
            state="readonly",
        ).grid(row=0, column=5, padx=(4, 12))
        ttk.Label(form, text="形态").grid(row=0, column=6, sticky="w")
        ttk.Combobox(
            form,
            textvariable=self.wings_var,
            values=["折翼", "展开"],
            width=6,
            state="readonly",
        ).grid(row=0, column=7, padx=(4, 12))
        ttk.Button(form, text="添加", command=self._add).grid(row=0, column=8)

        hint = ttk.Label(
            self,
            text="这些飞机不参与回收/放飞；占用机位会从分配中排除，路径会绕开。当前只支持静止障碍。",
            foreground="#475569",
            wraplength=760,
        )
        hint.pack(fill="x", padx=12, pady=(0, 6))

        table_frame = ttk.Frame(self, padding=(10, 0))
        table_frame.pack(fill="both", expand=True)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table_frame,
            columns=("id", "type", "slot", "wings"),
            show="headings",
            height=8,
        )
        for column, title, width in (
            ("id", "编号", 70),
            ("type", "机型", 90),
            ("slot", "机位", 90),
            ("wings", "形态", 80),
        ):
            self.tree.heading(column, text=title)
            self.tree.column(
                column, width=width, minwidth=width, anchor="center", stretch=False
            )
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.tree.yview
        )
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)

        buttons = ttk.Frame(self, padding=10)
        buttons.pack(fill="x", side="bottom")
        ttk.Button(buttons, text="删除选中", command=self._remove).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(buttons, text="清空", command=self._clear).pack(
            side="left", padx=6
        )
        ttk.Button(buttons, text="应用并关闭", command=self._close).pack(
            side="right", padx=6
        )

    def _refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, item in enumerate(self.entries):
            self.tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    item["id"],
                    item.get("type", ""),
                    item.get("slot", ""),
                    "折翼" if item.get("wings", "folded") == "folded" else "展开",
                ),
            )

    def _add(self) -> None:
        aircraft_id = self.id_var.get().strip()
        type_name = self.type_var.get().strip()
        slot_id = self.slot_var.get().strip()
        wings = "folded" if self.wings_var.get() == "折翼" else "unfolded"
        if not aircraft_id:
            messagebox.showerror("输入错误", "编号不能为空", parent=self)
            return
        if any(str(item["id"]) == aircraft_id for item in self.entries):
            messagebox.showerror("输入错误", f"编号 {aircraft_id} 已存在", parent=self)
            return
        if any(str(item.get("slot")) == slot_id for item in self.entries):
            messagebox.showerror("输入错误", f"机位 {slot_id} 已被占用", parent=self)
            return
        candidate = {
            "id": aircraft_id,
            "type": type_name,
            "slot": slot_id,
            "wings": wings,
            "movable": False,
        }
        try:
            apply_mission_input(
                self.scenario,
                deck_aircraft=[*self.entries, candidate],
            )
        except ValueError as exc:
            messagebox.showerror("输入错误", str(exc), parent=self)
            return
        self.entries.append(candidate)
        self.id_var.set(self._next_id())
        self._refresh()

    def _remove(self) -> None:
        selected = list(self.tree.selection())
        if not selected:
            return
        indices = sorted((int(item) for item in selected), reverse=True)
        for index in indices:
            if 0 <= index < len(self.entries):
                del self.entries[index]
        self._refresh()

    def _clear(self) -> None:
        self.entries.clear()
        self._refresh()

    def _close(self) -> None:
        self.on_apply(self.entries)
        self.destroy()


class ContingencyDialog(tk.Toplevel):
    """Editor for the three contingencies the planner can absorb.

    Catapult failure and blocked spots are scenario edits; an urgent task is a
    flight with an arrival time and a launch deadline.  Mid-execution insertion,
    where movements already under way must not move, stays on the ``insert``
    command because it needs a reference plan.
    """

    def __init__(
        self,
        parent: tk.Misc,
        scenario,
        failures: set[str],
        tasks: list[dict[str, object]],
        on_apply,
    ) -> None:
        super().__init__(parent)
        self.title("特情设置")
        self.transient(parent)
        self.geometry("720x520")
        self.minsize(640, 460)
        self.scenario = scenario
        self.on_apply = on_apply
        self.failures = set(failures)
        self.tasks = [dict(item) for item in tasks]
        self.failure_vars = {
            runway.id: tk.BooleanVar(value=runway.id in self.failures)
            for runway in scenario.runways
        }
        self.task_id = tk.StringVar(value=self._next_id())
        self.task_type = tk.StringVar(value=next(iter(scenario.aircraft_types)))
        self.task_arrival = tk.StringVar(value="20")
        self.task_deadline = tk.StringVar(value="35")
        self.task_priority = tk.StringVar(value="1")
        self._build()
        self._refresh()
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda _event: self._close())

    def _next_id(self) -> str:
        used = {str(item["aircraft"]) for item in self.tasks}
        index = 1
        while f"T{index:02d}" in used:
            index += 1
        return f"T{index:02d}"

    def _build(self) -> None:
        runway_box = ttk.LabelFrame(self, text="弹射器失效", padding=8)
        runway_box.pack(fill="x", padx=10, pady=(10, 4))
        for runway in self.scenario.runways:
            ttk.Checkbutton(
                runway_box,
                text=f"{runway_label(runway.id)}（{runway.id}）",
                variable=self.failure_vars[runway.id],
            ).pack(side="left", padx=(0, 12))

        task_box = ttk.LabelFrame(self, text="临时任务（计划阶段插入）", padding=8)
        task_box.pack(fill="x", padx=10, pady=4)
        row = ttk.Frame(task_box)
        row.pack(fill="x")
        for column, (label, variable, width) in enumerate(
            (
                ("编号", self.task_id, 7),
                ("机型", self.task_type, 8),
                ("到达", self.task_arrival, 7),
                ("截止", self.task_deadline, 7),
                ("优先权", self.task_priority, 5),
            )
        ):
            ttk.Label(row, text=label).grid(row=0, column=column * 2, sticky="w")
            if label == "机型":
                ttk.Combobox(
                    row,
                    textvariable=variable,
                    values=list(self.scenario.aircraft_types),
                    width=width,
                    state="readonly",
                ).grid(row=0, column=column * 2 + 1, padx=(4, 10))
            else:
                ttk.Entry(row, textvariable=variable, width=width).grid(
                    row=0, column=column * 2 + 1, padx=(4, 10)
                )
        ttk.Button(row, text="添加", command=self._add_task).grid(
            row=0, column=10, padx=(4, 0)
        )
        ttk.Label(
            task_box,
            text="到达与截止为仿真分钟；任务按加油与惯导对齐保安排程，完整任务清单请在请求 JSON 中给出。",
            foreground="#475569",
            wraplength=640,
        ).pack(fill="x", pady=(6, 0))

        table_frame = ttk.Frame(self, padding=(10, 4))
        table_frame.pack(fill="both", expand=True)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table_frame,
            columns=("id", "type", "arrival", "deadline", "priority"),
            show="headings",
            height=7,
        )
        for column, title, width in (
            ("id", "编号", 80),
            ("type", "机型", 90),
            ("arrival", "到达（分钟）", 110),
            ("deadline", "截止（分钟）", 110),
            ("priority", "优先权", 80),
        ):
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, minwidth=width, anchor="center")
        self.tree.grid(row=0, column=0, sticky="nsew")

        buttons = ttk.Frame(self, padding=10)
        buttons.pack(fill="x", side="bottom")
        ttk.Button(buttons, text="删除选中", command=self._remove_task).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(buttons, text="清空临时任务", command=self._clear_tasks).pack(
            side="left", padx=6
        )
        ttk.Button(buttons, text="应用并关闭", command=self._close).pack(
            side="right", padx=6
        )

    def _refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, item in enumerate(self.tasks):
            self.tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    item["aircraft"],
                    item["type"],
                    f"{item['freeze_min']:.2f}",
                    f"{item['launch_deadline_min']:.2f}",
                    item["priority"],
                ),
            )

    def _add_task(self) -> None:
        aircraft_id = self.task_id.get().strip()
        if not aircraft_id:
            messagebox.showerror("输入错误", "编号不能为空", parent=self)
            return
        if any(str(item["aircraft"]) == aircraft_id for item in self.tasks):
            messagebox.showerror("输入错误", f"编号 {aircraft_id} 已存在", parent=self)
            return
        try:
            arrival = float(self.task_arrival.get())
            deadline = float(self.task_deadline.get())
            priority = int(self.task_priority.get())
        except ValueError:
            messagebox.showerror("输入错误", "到达、截止与优先权必须是数字", parent=self)
            return
        if deadline <= arrival:
            messagebox.showerror("输入错误", "截止时刻必须晚于到达时刻", parent=self)
            return
        self.tasks.append(
            {
                "aircraft": aircraft_id,
                "type": self.task_type.get(),
                "freeze_min": arrival,
                "launch_deadline_min": deadline,
                "priority": priority,
            }
        )
        self.task_id.set(self._next_id())
        self._refresh()

    def _remove_task(self) -> None:
        selected = sorted((int(item) for item in self.tree.selection()), reverse=True)
        for index in selected:
            if 0 <= index < len(self.tasks):
                del self.tasks[index]
        self._refresh()

    def _clear_tasks(self) -> None:
        self.tasks.clear()
        self._refresh()

    def _close(self) -> None:
        failures = {
            runway_id
            for runway_id, variable in self.failure_vars.items()
            if variable.get()
        }
        if len(failures) >= len(self.scenario.runways):
            messagebox.showerror("输入错误", "至少保留一部弹射器", parent=self)
            return
        self.on_apply(failures, self.tasks)
        self.destroy()


class DeckDemoGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("舰载机甲板布局—路径—调度演示")
        self.root.geometry("1420x920")
        self.root.minsize(1100, 720)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.root.configure(background="#f4f6f8")

        refresh_scenario_choices()
        self.scenario_var = tk.StringVar(value=list(SCENARIOS)[0])
        self.mode_var = tk.StringVar(value=ALGORITHMS["batch_cmax_cp"]["label"])
        self.static_policy_var = tk.StringVar(value="")
        self.time_limit_var = tk.StringVar(value="20")
        self.seed_var = tk.StringVar(value="7")
        self.status_var = tk.StringVar(value="就绪")
        self.phase_var = tk.StringVar(value="等待运行")
        self.time_var = tk.DoubleVar(value=0.0)
        self.show_all_paths_var = tk.BooleanVar(value=False)
        self.deck_aircraft: list[dict[str, object]] = []
        self.deck_dialog = None
        self.runway_failures: set[str] = set()
        self.urgent_tasks: list[dict[str, object]] = []
        self.contingency_dialog = None
        self.replay_contingency_dialog = None
        self.route_window = None
        self.route_demo = None
        self.metrics_vars = {
            "分配状态": tk.StringVar(value="-"),
            "分配总时间": tk.StringVar(value="-"),
            "重放总时间": tk.StringVar(value="-"),
            "尝试次数": tk.StringVar(value="-"),
            "最终停放最小间距": tk.StringVar(value="-"),
            "放飞统计": tk.StringVar(value="-"),
            "路径最小间距": tk.StringVar(value="-"),
            "碰撞复核": tk.StringVar(value="-"),
            "间距审计": tk.StringVar(value="-"),
            "甲板已有飞机": tk.StringVar(value="0"),
            "固定资源作业": tk.StringVar(value="-"),
            "移动资源执行": tk.StringVar(value="-"),
            "BaseData 声明干涉": tk.StringVar(value="-"),
        }

        self.report = None
        self.simulator: DeckSimulatorV2 | None = None
        self._precomputed_audit = None
        # Scenario used to draw the deck before a plan exists; the deck-aircraft
        # dialog needs it so an applied entry shows up immediately.
        self.preview_scenario = None
        self._scenario_cache: dict[tuple, object] = {}
        self.paths: dict[str, Path] = {}
        self.projection: Projection | None = None
        self.running = False
        self.playing = False
        self.play_after: str | None = None
        self.poll_after: str | None = None
        self.resize_after: str | None = None
        self.event_queue: queue.Queue = queue.Queue()
        self._image_cache: dict[tuple, object] = {}
        self._static_drawn = False

        self._build_ui()
        self._poll_queue()
        self.preview_after = self.root.after(60, self._preview)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        menu = tk.Menu(self.root)
        self.demo_menu = tk.Menu(menu, tearoff=False)
        self.demo_menu.add_command(label="V2 布局—路径—调度", command=self.root.lift)
        self.demo_menu.add_command(label="route-json-interface", command=self._open_route_demo)
        self.demo_menu.add_command(label="甲板算例编辑器", command=self._open_layout_editor)
        self.demo_menu.add_separator()
        self.demo_menu.add_command(label="特情处置演示 · B07 与 TO_INTERSECTION 不可用",
                                   command=self._open_contingency_demo)
        menu.add_cascade(label="演示", menu=self.demo_menu)
        self.root.configure(menu=menu)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)

        top = ttk.Frame(self.root, padding=(10, 8))
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text="场景").pack(side="left")
        scenario_box = ttk.Combobox(
            top,
            textvariable=self.scenario_var,
            values=list(SCENARIOS),
            width=39,
            state="readonly",
        )
        self.scenario_box = scenario_box
        self.scenario_tooltip = ScenarioPathTooltip(scenario_box)
        scenario_box.configure(postcommand=self._refresh_scenario_menu)
        scenario_box.pack(side="left", padx=(4, 12))
        scenario_box.bind("<<ComboboxSelected>>", self._on_scenario_selected)
        ttk.Button(top, text="选择目录", command=self._choose_scenario_directory).pack(side="left", padx=(0, 12))
        ttk.Label(top, text="算法").pack(side="left")
        mode_box = ttk.Combobox(
            top,
            textvariable=self.mode_var,
            values=[ALGORITHMS[key]["label"] for key in DEMO_ALGORITHM_IDS],
            width=24,
            state="readonly",
        )
        self.execution_var = tk.StringVar(value="所选算法、实际算法与业务流程将在运行/回放时分别显示")
        ttk.Label(self.root,textvariable=self.execution_var,wraplength=1100).grid(row=3,column=0,sticky="ew",padx=10)
        self.mode_box = mode_box
        mode_box.bind("<<ComboboxSelected>>", self._on_mode_selected)
        mode_box.pack(side="left", padx=(4, 12))
        ttk.Label(top, text="求解预算（秒）").pack(side="left")
        ttk.Spinbox(
            top,
            from_=5,
            to=3600,
            increment=5,
            width=5,
            textvariable=self.time_limit_var,
        ).pack(side="left", padx=(4, 12))
        ttk.Label(top, text="随机种子").pack(side="left")
        ttk.Entry(top, width=6, textvariable=self.seed_var).pack(side="left", padx=(4, 12))

        actions = ttk.Frame(self.root, padding=(10, 0, 10, 4))
        actions.grid(row=1, column=0, sticky="ew")
        self.run_button = ttk.Button(actions, text="运行算法", command=self._run, width=10)
        self.run_button.pack(side="left", padx=(4, 8))
        ttk.Label(actions, text="静态RL策略").pack(side="left", padx=(4, 2))
        ttk.Entry(actions, textvariable=self.static_policy_var, width=34).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(
            actions, text="选择策略", command=self._choose_static_policy, width=8
        ).pack(side="left", padx=(0, 8))
        self.play_button = ttk.Button(
            actions, text="播放", command=self._toggle_play, state="disabled", width=8
        )
        self.play_button.pack(side="left", padx=4)
        ttk.Button(actions, text="初始", command=lambda: self._set_time(0.0), width=6).pack(
            side="left", padx=4
        )
        ttk.Button(
            actions,
            text="最终",
            command=lambda: self._set_time(self._makespan()),
            width=6,
        ).pack(side="left", padx=4)
        ttk.Checkbutton(
            actions,
            text="显示全部路径",
            variable=self.show_all_paths_var,
            command=self._on_path_mode_changed,
        ).pack(side="left", padx=4)
        self.deck_button = ttk.Button(
            actions,
            text="甲板已有飞机（0）",
            command=self._open_deck_dialog,
        )
        self.deck_button.pack(side="left", padx=4)
        self.contingency_button = ttk.Button(
            actions,
            text="特情（0）",
            command=self._open_contingency_dialog,
        )
        self.contingency_button.pack(side="left", padx=4)
        self.replay_contingency_button = ttk.Button(
            actions, text="回放特情", command=self._open_replay_contingency, state="disabled"
        )
        self.replay_contingency_button.pack(side="left", padx=4)
        ttk.Button(actions, text="打开产物", command=self._open_artifacts, width=9).pack(
            side="left", padx=4
        )
        self.demo_result_button = ttk.Button(
            actions, text="特情演示", command=self._open_contingency_demo, width=9
        )
        self.demo_result_button.pack(side="left", padx=4)
        ttk.Label(actions, textvariable=self.status_var, foreground="#475569").pack(
            side="right"
        )

        controls = ttk.Frame(self.root, padding=(10, 2))
        controls.grid(row=2, column=0, sticky="ew")
        ttk.Label(controls, textvariable=self.phase_var).pack(side="left")
        self.progress = ttk.Progressbar(
            controls, mode="indeterminate", length=160
        )
        self.progress.pack(side="left", padx=(12, 12))
        self.time_scale = ttk.Scale(
            controls,
            from_=0.0,
            to=1.0,
            variable=self.time_var,
            command=lambda value: self._set_time(float(value), from_scale=True),
        )
        self.time_scale.pack(side="left", fill="x", expand=True, padx=(4, 8))
        self.time_label = ttk.Label(controls, text="仿真时间 0.00 分钟", width=20)
        self.time_label.pack(side="left")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.grid(row=4, column=0, sticky="nsew")
        self.playback_tab = ttk.Frame(self.notebook)
        self.playback_tab.columnconfigure(0, weight=1)
        self.playback_tab.rowconfigure(0, weight=1)
        self.notebook.add(self.playback_tab, text="甲板布局 / 轨迹回放")
        content = ttk.Frame(self.playback_tab, padding=(10, 4, 10, 8))
        content.grid(row=0, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        content.rowconfigure(1, weight=0)

        self.canvas = tk.Canvas(
            content,
            background="#f8fafc",
            highlightthickness=0,
            height=560,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.gantt = tk.Canvas(
            content,
            background="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
            height=190,
        )
        self.gantt.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.gantt.bind("<Configure>", self._on_canvas_resize)

        side = ttk.Frame(content, padding=(10, 0, 0, 0))
        side.grid(row=0, column=1, rowspan=2, sticky="ns")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)

        metrics = ttk.LabelFrame(side, text="结果指标", padding=8)
        metrics.grid(row=0, column=0, sticky="ew")
        for row, (label, variable) in enumerate(self.metrics_vars.items()):
            ttk.Label(metrics, text=label, width=17).grid(
                row=row, column=0, sticky="w", pady=1
            )
            ttk.Label(metrics, textvariable=variable).grid(
                row=row, column=1, sticky="w", pady=1
            )

        table_frame = ttk.LabelFrame(side, text="最终分配", padding=6)
        table_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(
            table_frame,
            columns=("type", "recovery", "launch", "finish", "state"),
            show="headings",
            height=12,
        )
        for column, title, width in (
            ("type", "机型", 62),
            ("recovery", "回收位", 72),
            ("launch", "起飞等待位", 82),
            ("finish", "完成时间", 70),
            ("state", "状态", 70),
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, anchor="center")
        self.table.grid(row=0, column=0, sticky="nsew")

        log_frame = ttk.LabelFrame(side, text="算法过程", padding=6)
        log_frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(
            log_frame,
            width=44,
            height=15,
            wrap="word",
            state="disabled",
            font=("Consolas", 9),
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)
        self.log.tag_configure("phase", foreground="#0f766e", font=("Consolas", 9, "bold"))
        self.log.tag_configure("error", foreground="#b91c1c")
        self.log.tag_configure("ok", foreground="#15803d")

        side.columnconfigure(0, weight=1)
        side.rowconfigure(2, weight=1)

        self._append_log(f"默认输入：{DEFAULT_LAYOUT_INPUT}；4 / 10 / 15 机为三个独立输入，当前选择：{self.scenario_var.get()}。", "phase")
        self.notebook.select(self.playback_tab)
        self._update_source_controls()

    def _choose_scenario_directory(self):
        global SCENARIO_DIRECTORY
        if self.running:
            return
        selected = filedialog.askdirectory(parent=self.root, title="选择场景扫描目录",
                                           initialdir=SCENARIO_DIRECTORY, mustexist=True)
        if not selected:
            return
        directory = Path(selected).resolve()
        try:
            SCENARIO_DIRECTORY_SETTING.parent.mkdir(parents=True, exist_ok=True)
            SCENARIO_DIRECTORY_SETTING.write_text(str(directory), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("无法保存扫描目录", str(exc), parent=self.root)
            return
        SCENARIO_DIRECTORY = directory
        self._refresh_scenario_menu(reload_preview=True)

    def _choose_static_policy(self):
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="选择静态链 RL 策略检查点",
            filetypes=(("PyTorch checkpoint", "*.pt"), ("All files", "*.*")),
        )
        if selected:
            self.static_policy_var.set(selected)

    def _refresh_scenario_menu(self, *, reload_preview=False):
        if self.running:
            return
        previous = self.scenario_var.get()
        refresh_scenario_choices()
        self.scenario_box.configure(values=list(SCENARIOS))
        self.scenario_tooltip.bind_dropdown()
        if previous not in SCENARIOS:
            self.scenario_var.set(next(iter(SCENARIOS)))
            reload_preview = True
        if reload_preview:
            self._on_scenario_selected()

    def _select_basedata_input(self, count: int, batch_id=None) -> None:
        if self.running:
            return
        from .gui_results import current_batch_for_count
        batch_id = batch_id or current_batch_for_count(ROOT, count)
        label = next((name for name, selection in SCENARIO_SELECTIONS.items()
                      if selection["batch_id"] == batch_id), None)
        if label is None:
            messagebox.showerror("输入缺失", f"统一输入中未找到 {count} 机批次。")
            return
        if label not in SCENARIOS:
            messagebox.showerror("输入缺失", f"未找到 {count} 机 BaseData 输入。")
            return
        self._stop_play()
        self.report, self.simulator, self.paths = None, None, {}
        self.play_button.configure(state="disabled")
        self.scenario_var.set(label)
        self.deck_aircraft = []
        self.runway_failures = set()
        self.urgent_tasks = []
        self.deck_button.configure(text="甲板已有飞机（0）")
        self.gantt.delete("all")
        self.table.delete(*self.table.get_children())
        for variable in self.metrics_vars.values():
            variable.set("-")
        self.notebook.select(self.playback_tab)
        self._preview()
        self.phase_var.set(f"统一输入 · {batch_id} · {count} 机；资源标注为嵌入 BaseData 覆盖和初始位置")
        self.status_var.set("输入预览；不是已完成方案")
        from .gui_results import saved_attempt
        attempt = saved_attempt(ROOT, count)
        if count != 4:
            self._append_log(f"本次已保存结果：{attempt.get('failure') or attempt.get('notes') or attempt.get('status')}", "error")

    def _on_scenario_selected(self, _event=None) -> None:
        if self.running:
            return
        self._stop_play()
        self.report, self.simulator, self.paths = None, None, {}
        self._business_audit = None
        self.preview_scenario = None
        self.deck_aircraft = []
        self.runway_failures = set()
        self.urgent_tasks = []
        self._update_source_controls()
        self.play_button.configure(state="disabled")
        self.gantt.delete("all")
        self.table.delete(*self.table.get_children())
        for variable in self.metrics_vars.values():
            variable.set("-")
        self.notebook.select(self.playback_tab)
        self._preview()
        try:
            scenario = self._load_selected_scenario()
            capability = algorithm_capability(scenario, self.mode_var.get())
        except (OSError, ValueError, yaml.YAMLError) as error:
            self.execution_var.set("场景加载失败：未进入算法能力检查")
            self.status_var.set("场景加载失败")
            self._append_log(str(error), "error")
            return
        if capability["status"] == "ready":
            self.execution_var.set("场景已加载；所选算法可进入求解。实际算法将在求解返回后核验。")
            self.status_var.set("场景输入预览；算法可执行")
        else:
            self.execution_var.set(
                "场景已加载；所选算法能力不匹配。"
                + execution_text(capability["execution"])
            )
            self.status_var.set("场景已加载；算法能力不匹配")
            self._append_log(capability["reason"], "error")

    def _on_mode_selected(self, _event=None) -> None:
        if self.running:
            return
        self._on_scenario_selected()
        if self.mode_var.get() in ("自定义动力学模型",ALGORITHMS["document_control_search"]["label"]):
            self.status_var.set("自定义动力学模型：等待运行")
            self.phase_var.set("从所选JSON读取文档模型参数与碰撞多边形；运行时验证完整性")

    def _update_source_controls(self) -> None:
        unified = self.scenario_var.get() in SCENARIO_SELECTIONS
        self.deck_button.configure(state="disabled" if unified else "normal", text="已有飞机：读取统一输入" if unified else f"甲板已有飞机（{len(self.deck_aircraft)}）")
        self.contingency_button.configure(state="disabled" if unified else "normal", text="特情：读取统一输入" if unified else "特情（0）")
        self.replay_contingency_button.configure(state="normal" if (
            not self.running and self.report is not None and self.report.feasible
            and self.report.scenario.metadata.get("layout_input", {}).get("source_payload")
            and self.report.scenario.metadata.get('motion_backend') != 'document_custom_v1'
        ) else "disabled")

    def _load_selected_scenario(self):
        path = SCENARIOS[self.scenario_var.get()]
        selection = SCENARIO_SELECTIONS.get(self.scenario_var.get(), {})
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, selection.get("batch_id"), selection.get("layout_id"))
        if key not in self._scenario_cache:
            self._scenario_cache[key] = load_gui_scenario(path, **selection)
        return self._scenario_cache[key]

    def _load_saved_basedata(self, count: int = 4) -> None:
        if self.running:
            return
        from .gui_results import result_paths, saved_attempt
        from .saved_report import load_saved_report
        attempt = saved_attempt(ROOT, count)
        if not attempt.get("geometric_plan_feasible"):
            self._select_basedata_input(count)
            return
        self._stop_play()
        self.status_var.set("加载已保存回放…")
        self.root.update_idletasks()
        try:
            report = load_saved_report(result_paths(ROOT, count)[1])
        except Exception as exc:
            messagebox.showerror("回放加载失败", str(exc))
            self.status_var.set("回放加载失败")
            return
        self.scenario_var.set(BASEDATA_SCENARIOS[count])
        self.deck_aircraft = []
        self.notebook.select(self.playback_tab)
        paths = {key: Path(value) if Path(value).is_absolute() else ROOT / value
                 for key, value in attempt.get("artifacts", {}).items()}
        self._on_done(report, paths)
        self.phase_var.set(f"已保存 {count} 机回放 · {report.plan.makespan_min:.2f} 分钟 · 车辆空驶未认证")
        self.status_var.set("飞机流程通过；完整资源执行未完成")
        self._append_log("加载本次真实保存方案，未重新求解。牵引车独立空驶/调配尚未认证。", "phase")
        self._set_time(10.0)

    # --------------------------------------------------------------- helpers
    def _append_log(self, message: str, tag: str = "") -> None:
        self.log.configure(state="normal")
        stamp = time.strftime("%H:%M:%S")
        self.log.insert("end", f"[{stamp}] {message}\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _makespan(self) -> float:
        if self.report is None or self.report.plan is None:
            return 0.0
        return float(self.report.plan.makespan_min)

    def _set_time(self, value: float, *, from_scale: bool = False) -> None:
        makespan = self._makespan()
        value = max(0.0, min(float(value), makespan))
        self.time_var.set(value)
        if not from_scale:
            self.time_scale.set(value)
        self.time_label.configure(
            text=f"仿真时间 {value:.2f} / {makespan:.2f} 分钟"
        )
        if self.simulator is not None:
            self._draw_frame(value)
            self._draw_gantt_cursor(value)

    def _toggle_play(self) -> None:
        if self.simulator is None:
            return
        if self.playing:
            self._stop_play()
            return
        self.playing = True
        self.play_button.configure(text="暂停")
        self._play_tick()

    def _stop_play(self) -> None:
        self.playing = False
        self.play_button.configure(text="播放")
        if self.play_after is not None:
            self.root.after_cancel(self.play_after)
            self.play_after = None

    def _play_tick(self) -> None:
        if not self.playing:
            return
        makespan = self._makespan()
        current = float(self.time_var.get())
        step = 0.10
        if current >= makespan - 1e-9:
            self._stop_play()
            self._set_time(makespan)
            return
        self._set_time(min(makespan, current + step))
        self.play_after = self.root.after(70, self._play_tick)

    def _open_replay_contingency(self) -> None:
        if self.running:
            return
        if self.report is not None and self.report.scenario.metadata.get('motion_backend') == 'document_custom_v1':
            messagebox.showinfo('回放特情', '自定义动力学模型暂不支持特情重规划；请在所选JSON中修改任务后重新运行。')
            return
        if self.replay_contingency_dialog is not None:
            self.replay_contingency_dialog.lift()
            return
        if (self.report is None or self.report.plan is None or not self.report.feasible
                or not self.report.scenario.metadata.get("layout_input", {}).get("source_payload")):
            messagebox.showinfo("回放特情", "请先运行或加载统一 JSON 输入的成功回放。")
            return
        self._stop_play()
        from .contingency_gui import ReplayContingencyDialog
        self.replay_contingency_dialog = ReplayContingencyDialog(self)

    def _open_deck_dialog(self) -> None:
        if self.deck_dialog is not None:
            try:
                self.deck_dialog.lift()
                return
            except tk.TclError:
                self.deck_dialog = None
        try:
            scenario = self._load_selected_scenario()
        except Exception as exc:  # pragma: no cover - GUI safety
            messagebox.showerror("场景加载失败", str(exc))
            return
        self.deck_dialog = DeckAircraftDialog(
            self.root,
            scenario,
            self.deck_aircraft,
            self._apply_deck_entries,
        )

    def _open_contingency_dialog(self) -> None:
        if self.contingency_dialog is not None:
            try:
                self.contingency_dialog.lift()
                return
            except tk.TclError:
                self.contingency_dialog = None
        try:
            scenario = self._load_selected_scenario()
        except Exception as exc:  # pragma: no cover - GUI safety
            messagebox.showerror("场景加载失败", str(exc))
            return
        self.contingency_dialog = ContingencyDialog(
            self.root,
            scenario,
            self.runway_failures,
            self.urgent_tasks,
            self._apply_contingency_entries,
        )

    def _apply_contingency_entries(
        self, failures: set[str], tasks: list[dict[str, object]]
    ) -> None:
        self.runway_failures = set(failures)
        self.urgent_tasks = [dict(item) for item in tasks]
        self.contingency_dialog = None
        total = len(self.runway_failures) + len(self.urgent_tasks)
        self.contingency_button.configure(text=f"特情（{total}）")
        stale = self.report is not None
        if stale:
            self.report = None
            self.simulator = None
            self.paths = {}
            self._static_drawn = False
            self.table.delete(*self.table.get_children())
            for variable in self.metrics_vars.values():
                variable.set("-")
            self.phase_var.set("特情已更新，等待重新运行")
        if self.runway_failures:
            names = "、".join(runway_label(item) for item in sorted(self.runway_failures))
            self._append_log(f"弹射器失效：{names}", "phase")
        if self.urgent_tasks:
            names = "、".join(str(item["aircraft"]) for item in self.urgent_tasks)
            self._append_log(f"临时任务：{names}", "phase")
        if not self.runway_failures and not self.urgent_tasks:
            self._append_log("特情已清空", "phase")
        if stale:
            self._append_log("原计划已失效，请重新运行", "phase")
        self._preview()

    def _contingency_payload(self) -> list[dict[str, object]]:
        payload: list[dict[str, object]] = [
            {"kind": "runway_failure", "runway": runway_id}
            for runway_id in sorted(self.runway_failures)
        ]
        for task in self.urgent_tasks:
            payload.append(
                {
                    "kind": "urgent_task",
                    "freeze_min": float(task["freeze_min"]),
                    "aircraft": {
                        "aircraft": task["aircraft"],
                        "type": task["type"],
                        "landing_time_min": float(task["freeze_min"]),
                        "launch_deadline_min": float(task["launch_deadline_min"]),
                        "priority": int(task["priority"]),
                        "tasks": ["fuel", "ins"],
                    },
                }
            )
        return payload

    def _apply_deck_entries(self, entries: list[dict[str, object]]) -> None:
        self.deck_aircraft = [dict(item) for item in entries]
        self.deck_dialog = None
        self.deck_button.configure(
            text=f"甲板已有飞机（{len(self.deck_aircraft)}）"
        )
        # A solved plan describes the old deck, so it is dropped rather than
        # shown next to obstacles it never accounted for.
        stale = self.report is not None
        if stale:
            self.report = None
            self.simulator = None
            self.paths = {}
            self._static_drawn = False
            self.table.delete(*self.table.get_children())
            for variable in self.metrics_vars.values():
                variable.set("-")
            self.phase_var.set("甲板已更新，等待重新运行")
        self.metrics_vars["甲板已有飞机"].set(str(len(self.deck_aircraft)))
        if self.deck_aircraft:
            names = "、".join(str(item["id"]) for item in self.deck_aircraft)
            self._append_log(f"甲板已有飞机（静止障碍）：{names}", "phase")
        else:
            self._append_log("甲板已有飞机已清空", "phase")
        if stale:
            self._append_log("原计划已失效，请重新运行", "phase")
        self._preview()

    def _run(self) -> None:
        if self.running:
            return
        self.notebook.select(self.playback_tab)
        try:
            scenario_path = SCENARIOS[self.scenario_var.get()]
            selected_algorithm=algorithm_id(self.mode_var.get())
        except (KeyError,ValueError):
            messagebox.showerror('请选择算法与输入','请选择配置文件和明确的求解算法；历史结果不能恢复缺失的算法选择。')
            return
        selection = SCENARIO_SELECTIONS.get(self.scenario_var.get(), {})
        static_policy_path = self.static_policy_var.get().strip() or None
        if selected_algorithm == 'static_deck_rl_v1' and static_policy_path is None:
            messagebox.showerror(
                '缺少策略',
                'static_deck_rl_v1 要求选择版本化静态链策略检查点。',
            )
            return
        motion_backend = "document_custom_v1" if selected_algorithm=="document_control_search" else "legacy"
        two_phase = selected_algorithm!="single_phase_hybrid"
        try:
            limit = float(self.time_limit_var.get())
            seed = int(self.seed_var.get())
        except ValueError:
            messagebox.showerror("参数错误", "求解预算和随机种子必须是数字")
            return
        deck_snapshot = [dict(item) for item in self.deck_aircraft]
        contingency_snapshot = self._contingency_payload()
        self.execution_var.set("所选算法："+ALGORITHMS[selected_algorithm]["label"]+"；实际算法：待执行；业务：待读取 JSON")
        self._stop_play()
        self.report = None
        self.simulator = None
        self.paths = {}
        self._static_drawn = False
        self.canvas.delete("all")
        self.gantt.delete("all")
        self.table.delete(*self.table.get_children())
        for variable in self.metrics_vars.values():
            variable.set("-")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.running = True
        self.replay_contingency_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.play_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("运行中…")
        self.phase_var.set("准备加载场景")
        if motion_backend == "document_custom_v1":
            self.root.title(f"V2 自定义动力学模型 · {scenario_path.name}")
        self._append_log(
            f"开始：{self.scenario_var.get()}，{ALGORITHMS[selected_algorithm]['label']}，预算 {limit:g} 秒，随机种子 {seed}",
            "phase",
        )
        if deck_snapshot:
            self._append_log(
                f"甲板已有飞机：{', '.join(str(item['id']) for item in deck_snapshot)}",
                "phase",
            )

        thread = threading.Thread(
            target=self._worker,
            args=(
                scenario_path,
                two_phase,
                limit,
                seed,
                deck_snapshot,
                contingency_snapshot,
                selection.get("batch_id"),
                selection.get("layout_id"),
                motion_backend,
                selected_algorithm,
                static_policy_path,
            ),
            daemon=True,
        )
        thread.start()

    def _worker(
        self,
        scenario_path: Path,
        two_phase: bool,
        limit: float,
        seed: int,
        deck_aircraft: list[dict[str, object]] | None = None,
        contingencies: list[dict[str, object]] | None = None,
        batch_id=None,
        layout_id=None,
        motion_backend: str = "legacy",
        algorithm: str | None = None,
        static_policy_path: str | None = None,
    ) -> None:
        def progress(message: str) -> None:
            self.event_queue.put(("log", message))

        selected_algorithm=algorithm_id(algorithm) if algorithm is not None else (
            'document_control_search' if motion_backend=='document_custom_v1' else
            'two_phase_cp' if two_phase else 'single_phase_hybrid')

        def input_error(title: str, label: str, error: Exception) -> None:
            self.event_queue.put(("execution", {
                "selected_algorithm": selected_algorithm, "executed_algorithm": None,
                "status": "rejected", "business_flow": {"label": label},
            }))
            self.event_queue.put(("error", f"{scenario_path.name}：{error}", "", title))

        worker_started = time.perf_counter()
        motion_backend='document_custom_v1' if selected_algorithm=='document_control_search' else 'legacy'
        try:
            if motion_backend not in {"legacy", "document_custom_v1"}:
                raise ValueError(f"不支持的运动模型：{motion_backend}")
            custom = motion_backend == "document_custom_v1"
            if custom and contingencies:
                raise ValueError("自定义动力学模型暂不支持特情重规划；不会降级为旧运动模型")
            progress(f"加载场景：{scenario_path.name}")
            try:
                scenario = load_gui_scenario(scenario_path, batch_id=batch_id, layout_id=layout_id)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                input_error("场景加载失败", "场景未加载", exc)
                return
            validate_selection(scenario,selected_algorithm)
            if custom:
                if deck_aircraft:
                    raise ValueError("自定义动力学模型请在所选JSON中配置已有飞机")
                from .custom_solver import prepare_custom_scenario

                progress("自定义动力学模型：验证文档参数、参考点和碰撞多边形")
                scenario = prepare_custom_scenario(scenario)
            if scenario_path.suffix.lower() == ".json":
                progress(f"统一 JSON 输入：batch_id={batch_id}；阵位 / 资源 / 机型 / 任务均来自此文件")
                if deck_aircraft or contingencies:
                    raise ValueError("统一输入任务请在 layout_input.json 中编辑已有飞机与特情，不能叠加历史界面输入")
                try:
                    scenario, info = prepare_gui_execution_scenario(
                        scenario, selected_algorithm,
                    )
                except ValueError as exc:
                    input_error("场景准备失败", "执行候选无效", exc)
                    return
                if info is None:
                    progress(
                        "静态联合调度：保留统一输入的完整候选阵位目录，"
                        "与 CLI 使用同一执行场景。"
                    )
                else:
                    progress(
                        f"纯内存执行候选过滤：保留 {len(scenario.slots)} 个候选；"
                        f"完整阵位声明保留在统一输入。{info}"
                    )
            elif scenario.metadata.get("basedata") and not custom:
                from .basedata_benchmark import execution_projection
                runtime_dir = ROOT / ".bawooha-docs/test/basedata29-gui/runs" / scenario.name
                runtime_path = runtime_dir / "execution_scenario.yaml"
                info = execution_projection(scenario_path, runtime_path)
                progress(f"BaseData 安全执行投影：29候选 → {info['active_catalogue_count']}候选，保留原坐标")
                scenario = load_scenario_v2(runtime_path)
            if deck_aircraft:
                scenario = apply_mission_input(
                    scenario, deck_aircraft=deck_aircraft
                )
            if contingencies:
                raise UnsupportedAlgorithmError(scenario,selected_algorithm,'特情覆盖尚未注册为独立算法')
            algorithm_options = (
                {'rl_policy_path': static_policy_path}
                if selected_algorithm == 'static_deck_rl_v1' else {}
            )
            input_seconds = time.perf_counter()-worker_started
            report=solve_with_algorithm(scenario,algorithm=selected_algorithm,
                scenario_path=str(scenario_path),time_limit_seconds=limit,seed=seed,
                progress=progress,**algorithm_options)
            optimization = report.plan.batch_context.get('optimization') if report.plan else None
            if optimization:
                optimization['input_seconds'] = input_seconds
            execution = report.execution
            if (execution.get("selected_algorithm") != selected_algorithm
                    or execution.get("executed_algorithm") != selected_algorithm):
                selected_label = ALGORITHMS[selected_algorithm]["label"]
                returned = execution.get("executed_algorithm")
                returned_label = ALGORITHMS.get(returned, {}).get("label", returned or "缺失")
                self.event_queue.put(("execution", {
                    "selected_algorithm": selected_algorithm, "executed_algorithm": "未确认",
                    "business_flow": {"label": "返回结果未通过身份校验"},
                }))
                self.event_queue.put(("error", f"界面所选算法：{selected_label}；返回的执行算法：{returned_label}",
                                      "", "算法执行记录不匹配"))
                return
            progress(execution_label(report))
            progress("导出 JSON / SVG 产物")
            from datetime import datetime
            output_dir=OUTPUT_ROOT / f"{scenario.name}_{selected_algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            paths = export_report(report, output_dir, dt_min=scenario.dt_min)
            if report.plan is not None:
                paths["figure"] = write_layout_svg(
                    report,
                    output_dir / f"{scenario.name}_layout.svg",
                )
                from .viewer import write_viewer
                paths['viewer'] = write_viewer(report, output_dir / 'viewer.html', svg_path=paths['figure'])
            if optimization:
                timing = dict(input_seconds=input_seconds,solver_seconds=report.wall_seconds,
                              export_and_viewer_seconds=time.perf_counter()-worker_started-input_seconds-report.wall_seconds,
                              end_to_end_wall_seconds=time.perf_counter()-worker_started)
                (output_dir/'gui_timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
            self.event_queue.put(("done", report, paths))
        except UnsupportedAlgorithmError as exc:
            from datetime import datetime

            directory=OUTPUT_ROOT / ('rejected_'+selected_algorithm+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            message = str(exc)
            try:
                path = export_rejection(exc, directory)
                message += f"；拒绝记录：{path}"
            except OSError as export_error:
                message += f"；拒绝记录保存失败：{export_error}"
            self.event_queue.put(('execution',exc.execution))
            self.event_queue.put(("error", message, "", "算法能力不匹配"))
        except Exception as exc:  # pragma: no cover - GUI safety
            import traceback

            self.event_queue.put(("error", str(exc), traceback.format_exc()))

    def _poll_queue(self) -> None:
        try:
            while True:
                event = self.event_queue.get_nowait()
                kind = event[0]
                if kind == "log":
                    self._append_log(event[1], "phase" if "阶段" in event[1] else "")
                    if '已有可行方案，继续优化' in event[1] or '返回当前最好认证方案' in event[1]:
                        self.status_var.set(event[1])
                elif kind == "execution":
                    self.execution_var.set(execution_text(event[1]))
                elif kind == "done":
                    self._on_done(event[1], event[2])
                elif kind == "demo_ready":
                    self._precomputed_audit = event[3]
                    self.demo_result_button.configure(state="normal")
                    self._on_done(event[1], event[2])
                elif kind == "error":
                    self._on_error(*event[1:])
        except queue.Empty:
            pass
        self.poll_after = self.root.after(100, self._poll_queue)

    def _on_done(self, report, paths) -> None:
        if report.plan is None:
            from .mission import diagnostic_plan
            report.plan = (report.failure.partial_plan if report.failure else None) or diagnostic_plan(
                report.scenario, report.allocation,
                reason=report.failure.reason if report.failure else '; '.join(report.notes) or '未生成轨迹')
        self.running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.report = report
        self.paths = paths
        self.execution_var.set(execution_label(report))
        self._append_log(execution_label(report),"phase")
        custom = report.scenario.metadata.get('motion_backend') == 'document_custom_v1'
        if custom:
            self.mode_var.set('自定义动力学模型')
            self.root.title(('V2 自定义动力学诊断 · ' if not report.feasible else 'V2 自定义动力学回放 · ') + report.scenario.name)
        if self.preview_after is not None:
            self.root.after_cancel(self.preview_after)
            self.preview_after = None
        source = report.scenario.metadata.get('layout_input', {})
        source_path = source.get('source_path')
        if source_path:
            label = next((name for name, path in SCENARIOS.items()
                          if path.resolve() == Path(source_path).resolve()
                          and SCENARIO_SELECTIONS.get(name, {}).get('batch_id') in (None,source.get('batch_id'))), None)
            if label:
                self.scenario_var.set(label)
            self.phase_var.set(f"{Path(source_path).name} · {source.get('batch_id', '')} · {len(report.scenario.fleet)} 架任务飞机"
                              + (' · 自定义动力学模型' if custom else '')
                              + (' · ' + _flow_label(report.scenario, report.plan) if _flow_label(report.scenario, report.plan) else ''))
        selected=execution_record(report).get('selected_algorithm')
        if selected in ALGORITHMS:
            self.mode_var.set(ALGORITHMS[selected]['label'])
        self.preview_scenario = report.scenario
        if 'civil_airport' in report.scenario.metadata:
            self.root.title('民用机场地面调度演示')
        if custom:
            self.phase_var.set(f"文档六状态铰接模型 · {len(report.scenario.fleet)}架 · 整批回收→保障→顺序放飞")
        self.simulator = DeckSimulatorV2(report.plan) if report.plan is not None else None
        self._update_source_controls()
        self.replay_contingency_button.configure(state="normal" if (
            report.feasible and report.scenario.metadata.get("layout_input", {}).get("source_payload")
            and not custom
        ) else "disabled")
        self._business_audit = None
        precomputed = self._precomputed_audit
        self._precomputed_audit = None
        if precomputed is not None:
            self._business_audit = precomputed
        elif report.plan is not None and not report.plan.diagnostic_only and report.scenario.metadata.get("basedata"):
            from .basedata_audit import audit_basedata_plan
            self._business_audit = audit_basedata_plan(report.scenario, report.plan)
        self._update_metrics()
        self._populate_table()
        makespan = self._makespan()
        self.time_scale.configure(to=max(makespan, 1e-6))
        self._set_time(0.0)
        self.play_button.configure(
            state="normal" if self.simulator is not None else "disabled"
        )
        self._draw_all()
        if report.plan is not None and report.plan.diagnostic_only:
            self.status_var.set(('自定义动力学模型：' if custom else '') + '求解失败：诊断回放（未通过认证）')
            prefix = (STAGED_FLOW_LABEL + ' · ' if _source_scheduling_mode(report.scenario) == 'staged_batch'
                      else '自定义动力学模型 · ' if custom else '')
            self.phase_var.set(prefix + '；'.join(report.plan.issues))
            self._append_log('诊断回放：仅显示已生成的候选轨迹，停在失败时刻；缺失轨迹不补画。' + '；'.join(report.plan.issues), 'error')
        elif report.feasible and report.scenario.metadata.get("basedata"):
            business = self._business_audit or {}
            if business.get("status") == "PASS":
                self.status_var.set("完成：完整 BaseData 执行通过")
                optimization = report.plan.batch_context.get('optimization')
                if optimization:
                    self.status_var.set('返回当前最好认证方案；' + optimization['termination_reason'])
                self._append_log("飞机重放、间距与作业资源审计通过；BaseData 声明干涉仅保留参考。", "ok")
            elif business.get("status") == "FAIL":
                self.status_var.set("飞机几何通过；BaseData 执行审计未通过")
                issues = [issue for section in ("jobs", "mobile") for issue in business.get(section, {}).get("issues", [])]
                self._append_log("BaseData 执行审计未通过：" + "；".join(issues[:6]), "error")
            else:
                self.status_var.set("飞机几何通过；完整资源执行未认证")
                self._append_log("飞机重放和间距通过。固定资源与移动资源审计分别列示；完整 BaseData 执行尚未通过。BaseData 声明干涉仅供参考，不参与算法。", "phase")
        elif report.feasible:
            civil = report.plan.batch_context.get('civil_airport_audit')
            if civil:
                self.status_var.set('完成：机后净空、资源和离场顺序通过')
                self._append_log('离场顺序 ' + ' → '.join(civil['actual_departure_order']), 'ok')
            else:
                self.status_var.set("完成：可行")
                self._append_log("完成：整体可行，间距审计通过。", "ok")
        elif report.plan is not None:
            self.status_var.set("完成：有未通过项")
            issues = list(report.plan.issues)
            if report.audit is not None:
                issues.extend(report.audit.issues)
            if report.clearance is not None:
                issues.extend(report.clearance.violations)
            self._append_log("完成：存在未通过项 " + "；".join(issues[:6]), "error")
        else:
            self.status_var.set("完成：未生成计划")
            self._append_log(
                f"完成：未生成计划。诊断：{report.notes or report.failure}",
                "error",
            )
        if report.plan is not None:
            self._append_log(
                f"重放总时间 {report.plan.makespan_min:.2f} 分钟，"
                f"分配{status_label(report.allocation.status)}"
                + (
                    f"，总时间 {report.allocation.makespan_min:.2f} 分钟"
                    if report.allocation.makespan_min is not None
                    else ""
                )
                + f"（{solver_label(report.allocation.solver)}）"
            )
            if ((report.plan.batch_context or _source_scheduling_mode(report.scenario) == 'staged_batch')
                    and 'civil_airport' not in report.scenario.metadata):
                self._append_log(_flow_summary(report.scenario, report.plan))

    def _on_error(self, message: str, trace: str, title: str = "运行失败") -> None:
        self.running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.demo_result_button.configure(state="normal")
        self.replay_contingency_button.configure(state="normal" if (
            self.report is not None and self.report.feasible
            and self.report.scenario.metadata.get("layout_input", {}).get("source_payload")
            and self.report.scenario.metadata.get('motion_backend') != 'document_custom_v1'
        ) else "disabled")
        self.status_var.set(title)
        self._append_log(f"{title}：{message}", "error")
        self._append_log(trace.strip().splitlines()[-1] if trace else "", "error")
        messagebox.showerror(title, message)

    def _update_metrics(self) -> None:
        report = self.report
        if report is None:
            return
        allocation = report.allocation
        plan = report.plan
        audit = report.audit
        clearance = report.clearance
        self.metrics_vars["分配状态"].set(status_label(allocation.status))
        self.metrics_vars["分配总时间"].set(
            f"{allocation.makespan_min:.2f} 分钟"
            if allocation.makespan_min is not None
            else "-"
        )
        self.metrics_vars["重放总时间"].set(
            (f"{plan.batch_context['objective_elapsed_min']:.2f} 分钟（首到→末飞）"
             if plan is not None and 'objective_elapsed_min' in plan.batch_context
             else f"{plan.makespan_min:.2f} 分钟" if plan is not None else "-")
        )
        self.metrics_vars["尝试次数"].set(str(report.attempts))
        self.metrics_vars["最终停放最小间距"].set(
            f"{clearance.final_min_m:.2f} 米"
            if clearance is not None and clearance.final_min_m is not None
            else ("无（全部放飞）" if clearance is not None else "-")
        )
        if plan is not None:
            launched = sum(
                row.launch_end_min is not None
                for row in plan.schedule.schedules.values()
            )
            self.metrics_vars["放飞统计"].set(
                f"{launched}/{len(plan.scenario.fleet)} 已放飞"
            )
        else:
            self.metrics_vars["放飞统计"].set("-")
        self.metrics_vars["路径最小间距"].set(
            f"{clearance.path_min_m:.2f} 米"
            if clearance is not None and clearance.path_min_m is not None
            else "-"
        )
        self.metrics_vars["碰撞复核"].set(
            (
                f"通过（{clearance.path_min_m:.2f} 米）"
                if clearance is not None and clearance.ok and clearance.path_min_m is not None
                else "未通过/缺失"
            )
        )
        self.metrics_vars["间距审计"].set(
            "通过" if clearance is not None and clearance.ok else "未通过/缺失"
        )
        self.metrics_vars["甲板已有飞机"].set(
            str(len(report.scenario.deck_aircraft))
        )
        business = getattr(self, "_business_audit", None)
        self.metrics_vars["固定资源作业"].set(
            "通过" if business and business['jobs']['status'] == 'PASS'
            else "未通过" if business else "—"
        )
        self.metrics_vars["移动资源执行"].set(
            "通过" if business and business['mobile']['status'] == 'PASS'
            else "未实现 / 未认证" if business else "—"
        )
        self.metrics_vars["BaseData 声明干涉"].set("仅参考，不参与算法" if self.report.scenario.metadata.get("basedata") else "—")

    def _populate_table(self) -> None:
        self.table.delete(*self.table.get_children())
        if self.report is None:
            return
        plan = self.report.plan
        if plan is None:
            return
        for aircraft in self.report.scenario.fleet:
            schedule = plan.schedule.schedules.get(aircraft.id)
            if schedule is None:
                continue
            state = state_label(
                "launched"
                if aircraft.launch_required
                else "parked"
            )
            if plan.diagnostic_only:
                state = '未完成（诊断）'
            self.table.insert(
                "",
                "end",
                values=(
                    aircraft_type_label(aircraft.type_name),
                    schedule.slot_id,
                    schedule.launch_slot_id or "-",
                    '-' if plan.diagnostic_only else f"{schedule.finish_min:.1f}",
                    state,
                ),
            )
        for occupant in self.report.scenario.deck_aircraft:
            self.table.insert(
                "",
                "end",
                values=(
                    aircraft_type_label(occupant.type_name),
                    occupant.slot_id,
                    "-",
                    "-",
                    "甲板障碍",
                ),
            )

    # --------------------------------------------------------------- drawing
    def _on_canvas_resize(self, _event=None) -> None:
        if self.resize_after is not None:
            self.root.after_cancel(self.resize_after)
        self.resize_after = self.root.after(120, self._redraw_after_resize)

    def _redraw_after_resize(self) -> None:
        self.resize_after = None
        if self.report is not None:
            self._draw_all()
        elif self.preview_scenario is not None:
            self._draw_static()

    def _draw_all(self) -> None:
        if self.report is None:
            self._draw_static()
            return
        self._draw_static()
        self._draw_frame(float(self.time_var.get()))
        self._draw_gantt()
        self._draw_gantt_cursor(float(self.time_var.get()))

    def _preview(self) -> None:
        """Draw the selected deck, including applied deck aircraft."""

        if self.running:
            return
        try:
            self.preview_scenario = self._load_selected_scenario()
        except Exception as exc:  # pragma: no cover - GUI safety
            messagebox.showerror("场景加载失败", str(exc))
            return
        self._update_source_controls()
        self.metrics_vars["BaseData 声明干涉"].set("仅参考，不参与算法" if self.preview_scenario.metadata.get("basedata") else "—")
        selection = SCENARIO_SELECTIONS.get(self.scenario_var.get())
        if 'civil_airport' in self.preview_scenario.metadata:
            self.root.title('民用机场地面调度演示')
            self.phase_var.set(f'{self.scenario_var.get()} · {len(self.preview_scenario.fleet)} 架 · 进场、保障和顺序离场')
        elif selection:
            self.root.title('舰载机甲板布局—路径—调度演示')
            self.phase_var.set(f"{SCENARIOS[self.scenario_var.get()].name} · {selection['batch_id']} · {len(self.preview_scenario.fleet)} 架任务飞机")
            flow = _flow_label(self.preview_scenario)
            if flow:
                self.phase_var.set(self.phase_var.get() + ' · ' + flow)
            if self.mode_var.get() == '自定义动力学模型':
                self.phase_var.set(self.phase_var.get() + ' · 自定义动力学模型')
        if self.report is None:
            self._static_drawn = False
            self._draw_static()

    def _draw_static(self) -> None:
        self.canvas.delete("all")
        self._static_drawn = False
        if self.report is not None:
            scenario = self.report.scenario
            occupants = [
                (str(item.id), item.type_name, item.slot_id, item.wings)
                for item in self.report.scenario.deck_aircraft
            ]
            plan_schedules = (
                self.report.plan.schedule.schedules if self.report.plan else {}
            )
        elif self.preview_scenario is not None:
            scenario = self.preview_scenario
            occupants = [(str(item.id), item.type_name, item.slot_id, item.wings)
                         for item in scenario.deck_aircraft] + [
                (
                    str(item["id"]),
                    str(item.get("type", "")),
                    str(item.get("slot", "")),
                    str(item.get("wings", "folded")),
                )
                for item in self.deck_aircraft
            ]
            plan_schedules = {}
        else:
            return
        width = max(self.canvas.winfo_width(), 400)
        height = max(self.canvas.winfo_height(), 300)
        projection = projection_for(scenario, width, height, margin=18)
        self.projection = projection
        deck = deck_polygon(scenario)
        island = island_polygon(scenario)

        self.canvas.create_polygon(
            _polygon_coords(deck, projection),
            fill="#eef2f7",
            outline="#334155",
            width=1.4,
        )
        self.canvas.create_polygon(
            _polygon_coords(island, projection),
            fill="#475569",
            outline="#1e293b",
            width=1.0,
        )
        island_center = island.representative_point()
        cx, cy = projection.px(island_center.x), projection.py(island_center.y)
        self.canvas.create_text(cx, cy, text=LEGEND_ISLAND, fill="#f8fafc", font=("Segoe UI", 8))

        launch_slots = {
            schedule.launch_slot_id
            for schedule in plan_schedules.values()
            if schedule.launch_slot_id is not None
        }
        for slot in scenario.slots:
            coords = _polygon_coords(slot_envelope(slot), projection)
            is_launch = slot.id in launch_slots or bool({"launch_slot", "launch_staging"}.intersection(slot.roles))
            fill = "#dcfce7" if is_launch else "#f1f5f9"
            outline = "#16a34a" if is_launch else "#94a3b8"
            self.canvas.create_polygon(
                coords, fill=fill, outline=outline, width=0.8, dash=(3, 2)
            )
            x = projection.px(slot.pose.x)
            y = projection.py(slot.pose.y)
            self.canvas.create_text(
                x,
                y,
                text=slot.id,
                fill="#475569",
                font=("Segoe UI", 7),
            )

        for keypoint in scenario.keypoints:
            x = projection.px(keypoint.pose.x)
            y = projection.py(keypoint.pose.y)
            self.canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#0f766e")
            self.canvas.create_text(
                x + 4, y - 5, text=keypoint.id, fill="#0f766e", font=("Segoe UI", 6)
            )

        failed = self.runway_failures if self.report is None else set()
        for runway in scenario.runways:
            x = projection.px(runway.entry_pose.x)
            y = projection.py(runway.entry_pose.y)
            is_failed = runway.id in failed
            color = "#b91c1c" if is_failed else "#111827"
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color)
            label = f"{runway.id}（失效）" if is_failed else runway.id
            self.canvas.create_text(
                x + 4, y + 8, text=label, fill=color, font=("Segoe UI", 7)
            )

        # With a solved plan the frame layer already draws the deck aircraft at
        # their own state; only the preview needs them drawn here.
        for occupant_id, occupant_type, occupant_slot, occupant_wings in (
            occupants if self.report is None else ()
        ):
            slot = scenario.slot_by_id.get(occupant_slot)
            aircraft_type = scenario.aircraft_types.get(occupant_type)
            if slot is None or aircraft_type is None:
                continue
            polygon = aircraft_polygon(
                aircraft_type,
                slot.pose,
                form="unfolded" if occupant_wings == "unfolded" else "folded",
            )
            self.canvas.create_polygon(
                _display_aircraft(self.canvas, scenario, polygon, slot.pose, projection, "occupant"),
                fill="#fde68a",
                outline="#b45309",
                width=1.2,
                tags=("occupant",),
            )
            self.canvas.create_text(
                projection.px(slot.pose.x),
                projection.py(slot.pose.y) - 12,
                text=f"{occupant_slot} {occupant_id}",
                fill="#92400e",
                font=("Segoe UI", 7, "bold"),
                tags=("occupant",),
            )

        self.canvas.create_text(
            18,
            16,
            text="播放时显示当前路径；勾选“显示全部路径”查看整体规划；黄色小方块=牵引车",
            anchor="nw",
            fill="#64748b",
            font=("Segoe UI", 8),
            tags=("plan",),
        )
        self._static_drawn = True

        base = scenario.metadata.get("basedata")
        if base:
            sites = {s['ssitesID']: s for s in base['cursite']}
            # Show initial markers only when no independent vehicle trajectory
            # exists; dispatched vehicles are drawn at their actual replay pose.
            from .viewer import _has_mobile_display
            for resource in (() if self.report and _has_mobile_display(self.report.plan) else base['moveres']):
                loc = sites[resource['cspos']]['location']
                x, y = projection.px(loc['x']), projection.py(loc['y'])
                self.canvas.create_rectangle(x-4, y-4, x+4, y+4, fill="#f59e0b", outline="#92400e", tags=('resource_initial',))
                self.canvas.create_text(x+6, y+12, text=f"{resource['name']} 初始{resource['cspos']}", anchor='w', fill="#92400e", font=("Microsoft YaHei UI", 7), tags=('resource_initial',))
            for sid, site in sites.items():
                types = site.get('vfixedRes', [])
                if not types:
                    continue
                loc = site['location']
                self.canvas.create_text(projection.px(loc['x']), projection.py(loc['y'])+20,
                    text=' / '.join(types), fill='#0369a1', font=("Segoe UI", 6), tags=('resource_coverage',))

    def _on_path_mode_changed(self) -> None:
        if self.report is not None:
            self._draw_paths(float(self.time_var.get()))

    def _draw_paths(self, time_min: float) -> None:
        self.canvas.delete("paths")
        if self.report is None or self.report.plan is None or self.projection is None:
            return
        projection = self.projection
        color_index = {
            aircraft.id: index
            for index, aircraft in enumerate(self.report.scenario.fleet)
        }
        show_all = self.show_all_paths_var.get()
        for movement in self.report.plan.movements.values():
            active = (
                movement.start_min - 1e-9
                <= time_min
                <= movement.end_min + 1e-9
            )
            if not show_all and not active:
                continue
            coords: list[float] = []
            for pose in movement.poses:
                coords.extend((projection.px(pose.x), projection.py(pose.y)))
            if len(coords) < 4:
                continue
            color = _color_for(color_index[movement.aircraft_id])
            dash = ()
            if movement.kind == "relocate":
                dash = (2, 2)
            elif movement.kind == "launch":
                dash = (5, 3)
            line_options = {
                "fill": color,
                "width": 2.4 if active else 0.8,
                "tags": ("paths",),
            }
            if dash:
                line_options["dash"] = dash
            self.canvas.create_line(coords, **line_options)
            if movement.kind == "launch" and movement.runway_id:
                runway = next(
                    (
                        item
                        for item in self.report.scenario.runways
                        if item.id == movement.runway_id
                    ),
                    None,
                )
                if runway is not None:
                    total = runway.takeoff_roll_m + runway.climb_out_m
                    theta = math.radians(runway.heading_deg)
                    start_x = projection.px(runway.entry_pose.x)
                    start_y = projection.py(runway.entry_pose.y)
                    end_x = projection.px(
                        runway.entry_pose.x + total * math.cos(theta)
                    )
                    end_y = projection.py(
                        runway.entry_pose.y + total * math.sin(theta)
                    )
                    self.canvas.create_line(
                        start_x,
                        start_y,
                        end_x,
                        end_y,
                        fill=color,
                        width=1.0,
                        dash=(2, 3),
                        tags=("paths",),
                    )

    def _draw_frame(self, time_min: float) -> None:
        if not self._static_drawn:
            self._draw_static()
        self.canvas.delete("dynamic")
        if self.report is None or self.report.plan is None or self.projection is None:
            return
        self._draw_paths(time_min)
        scenario = self.report.scenario
        projection = self.projection
        landing=self.report.plan.batch_context.get('landing_route')
        if landing:
            until=landing.get('protected_until_min')
            protected=until is None or time_min<until
            if protected:
                for polygon in landing.get('polygons',[]):
                    coords=[v for x,y in polygon for v in (projection.px(x),projection.py(y))]
                    self.canvas.create_polygon(coords,fill='#fbbf24',stipple='gray25',outline='#d97706',
                        dash=(4,2),tags=('dynamic','landing_reservation'))
            text=('着舰通道保留：禁止停放/保障及无关转场' if protected else '全批已着舰：通道已释放')
            if until is not None:text+=f'（释放时刻 {until:.2f} 分钟）'
            self.canvas.create_text(12,30,text=text,anchor='nw',fill='#b45309' if protected else '#15803d',
                tags=('dynamic','landing_status'))
        if self.report.plan.diagnostic_only:
            self.canvas.create_text(12, 12, text='失败诊断（候选轨迹，未通过认证）：' + '；'.join(self.report.plan.issues),
                anchor='nw', fill='#b91c1c', tags=('dynamic',))
            for aid, sid in self.report.failure.forbidden if self.report.failure else ():
                slot = scenario.slot_by_id.get(sid)
                if slot:
                    px, py = projection.px(slot.pose.x), projection.py(slot.pose.y)
                    self.canvas.create_oval(px-12, py-12, px+12, py+12, outline='#dc2626', width=2, tags=('dynamic',))
        simulator = self.simulator or DeckSimulatorV2(self.report.plan)
        frame = simulator.frame_at(time_min)
        context = self.report.plan.batch_context
        windows = context.get('civil_airport_audit', {}).get('engine', {}).get('protected_windows', {})
        if windows:
            from .ground_actions import rear_clearance
            for aid, intervals in windows.items():
                pose = frame.pose(aid)
                if pose is None or not any(start <= time_min < end for start, end in intervals):
                    continue
                region = rear_clearance(scenario.aircraft_type(aid), pose, wing_form=frame.aircraft[aid].wings)
                self.canvas.create_polygon(_polygon_coords(region, projection), fill='#fde68a', stipple='gray50',
                                           outline='#d97706', tags=('dynamic','rear_clearance'))
                action = next((event['kind'] for event in context['ground_engine_events'][aid]
                               if event['start_min'] <= time_min < event['end_min']), None)
                label = {'shutdown':'关机', 'warmup':'暖机'}.get(action, '机后净空')
                self.canvas.create_text(projection.px(region.centroid.x), projection.py(region.centroid.y)-12,
                                        text=label, fill='#92400e', tags=('dynamic','rear_clearance'))
        from .viewer import _has_mobile_display
        if _has_mobile_display(self.report.plan):
            from .mobile_dispatch import mobile_resource_states, mobile_resource_footprint
            for rid, state in mobile_resource_states(self.report.plan, time_min, simulator=simulator).items():
                pose = state['pose']
                px, py = projection.px(pose.x), projection.py(pose.y)
                radius = max(2, scenario.tow_collision_radius_m * projection.scale)
                self.canvas.create_polygon(_polygon_coords(mobile_resource_footprint(scenario,pose),projection),
                    fill='#f59e0b', outline='#92400e', tags=('dynamic','mobile_resource'))
                self.canvas.create_text(px+radius+2, py, text=f"牵引车{rid} {state['kind']}",
                    anchor='w', fill='#92400e', font=('Segoe UI',7), tags=('dynamic','mobile_resource'))
        color_index = {
            aircraft_id: index
            for index, aircraft_id in enumerate(
                [aircraft.id for aircraft in scenario.fleet]
                + [occupant.id for occupant in scenario.deck_aircraft]
            )
        }
        for aircraft_id, item in frame.aircraft.items():
            if item.x is None or item.y is None:
                continue
            x = projection.px(item.x)
            y = projection.py(item.y)
            color = _color_for(color_index[aircraft_id])
            pose = frame.pose(aircraft_id)
            if pose is None:
                continue
            type_name = scenario.type_name_for(aircraft_id)
            occupant = scenario.deck_by_id.get(aircraft_id)
            form = display_form_for_state(
                item.state, scenario.collision_wings,
                wings=occupant.wings if occupant is not None else item.wings,
            )
            polygon = aircraft_polygon(
                scenario.aircraft_types[type_name],
                pose,
                form=form,
            )
            self.canvas.create_polygon(
                _display_aircraft(self.canvas, scenario, polygon, pose, projection, "dynamic"),
                fill=color,
                outline=color,
                width=1.2,
                tags=("dynamic",),
            )
            self.canvas.create_text(
                x + 8,
                y - 8,
                text=aircraft_id,
                fill=color,
                font=("Segoe UI", 7, "bold"),
                tags=("dynamic",),
            )
            schedule = self.report.plan.schedule.schedules.get(aircraft_id)
            if item.state == "support" and item.task and schedule is not None:
                label = scenario.task_rules.names.get(item.task, TASK_LABELS.get(item.task, item.task))
                start = schedule.task_starts.get(item.task)
                end = schedule.task_ends.get(item.task)
                text = (
                    f"{label} {start:.1f}-{end:.1f}"
                    if start is not None and end is not None
                    else label
                )
                badge_width = max(34, 6.0 * len(text) + 8)
                badge_y = y - 18
                self.canvas.create_rectangle(
                    x - badge_width / 2,
                    badge_y - 8,
                    x + badge_width / 2,
                    badge_y + 8,
                    fill="#ffffff",
                    outline=TASK_COLORS.get(item.task, "#334155"),
                    width=1.2,
                    tags=("dynamic", "task"),
                )
                self.canvas.create_text(
                    x,
                    badge_y,
                    text=text,
                    fill="#0f172a",
                    font=("Segoe UI", 7, "bold"),
                    tags=("dynamic", "task"),
                )
            if item.state == "relocating" and not self.report.plan.mobile_tracks:
                radius = self.report.scenario.tow_collision_radius_m
                if radius > 0.0:
                    tractor = tow_polygon(
                        self.report.scenario.aircraft_types[
                            self.report.scenario.type_name_for(aircraft_id)
                        ],
                        pose,
                        radius,
                        self.report.scenario.tow_collision_shape,
                    )
                    if not tractor.is_empty:
                        self.canvas.create_polygon(
                            _polygon_coords(tractor, projection),
                            fill="#f59e0b",
                            outline="#111827",
                            width=1.2,
                            tags=("dynamic", "tug"),
                        )
                        centre = tractor.centroid
                        self.canvas.create_text(
                            projection.px(centre.x),
                            projection.py(centre.y),
                            text="牵",
                            fill="#111827",
                            font=("Segoe UI", 6, "bold"),
                            tags=("dynamic", "tug"),
                        )
        self.canvas.create_text(
            max(self.canvas.winfo_width(), 400) - 12,
            12,
            text=f"仿真时间 {time_min:.2f} 分钟",
            anchor="ne",
            fill="#334155",
            font=("Segoe UI", 9, "bold"),
            tags=("dynamic",),
        )

    def _aircraft_photo(
        self, type_name: str, heading: float, scale: float, form: str = "folded"
    ):
        if Image is None or ImageTk is None:
            return None
        aircraft_type = None
        if self.report is not None:
            aircraft_type = self.report.scenario.aircraft_types.get(type_name)
        length_m = 10.0 if aircraft_type is None else aircraft_type.outline_length_m
        target = max(8, int(round(length_m * scale)))
        key = (type_name, form, round(heading / 5.0) % 72, target)
        photo = self._image_cache.get(key)
        if photo is not None:
            return photo
        rotated = render_aircraft_rgba(
            type_name, heading, scale, aircraft_type, form=form
        )
        if rotated is None:
            return None
        background = Image.new("RGBA", rotated.size, (238, 242, 247, 255))
        background.alpha_composite(rotated)
        photo = ImageTk.PhotoImage(background.convert("RGB"))
        self._image_cache[key] = photo
        return photo

    def _draw_gantt(self) -> None:
        self.gantt.delete("all")
        if self.report is None or self.report.plan is None:
            return
        plan = self.report.plan
        scenario = self.report.scenario
        width = max(self.gantt.winfo_width(), 500)
        height = max(self.gantt.winfo_height(), 170)
        margin = 12
        label_width = 128
        left = margin + label_width
        plot_width = max(80, width - left - margin)
        makespan = max(plan.makespan_min, 1e-6)
        row_height = max(9, (height - 32) // max(len(scenario.fleet), 1))
        top = 18
        time_scale = plot_width / makespan
        if plan.diagnostic_only:
            self.gantt.create_text(margin, 8,
                text='失败诊断：' + (_flow_label(scenario, plan) or '候选轨迹') + '（未通过认证）',
                anchor='w', fill='#b91c1c')
            for index, aircraft in enumerate(scenario.fleet):
                y = top + index * row_height
                self.gantt.create_text(margin, y + 5, text=aircraft.id, anchor='w')
                for movement in plan.movements.values():
                    if movement.aircraft_id != aircraft.id:
                        continue
                    self.gantt.create_rectangle(left + movement.start_min * time_scale, y,
                        left + min(movement.end_min, makespan) * time_scale, y + 8,
                        fill=_color_for(index), outline='')
            return
        for tick in range(0, int(makespan) + 10, 10):
            x = left + tick * time_scale
            if x > left + plot_width:
                break
            self.gantt.create_line(x, top - 4, x, height - 10, fill="#e2e8f0")
            self.gantt.create_text(
                x, height - 3, text=str(tick), fill="#64748b", font=("Segoe UI", 7)
            )
        color_index = {
            aircraft.id: index
            for index, aircraft in enumerate(scenario.fleet)
        }
        for row_index, aircraft in enumerate(scenario.fleet):
            schedule = plan.schedule.schedules[aircraft.id]
            y = top + row_index * row_height
            self.gantt.create_text(
                margin,
                y + row_height / 2,
                text=f"{aircraft.id} → {schedule.launch_slot_id or schedule.slot_id}",
                anchor="w",
                fill=_color_for(color_index[aircraft.id]),
                font=("Consolas", 7),
            )
            def bar(start, end, fill, opacity=1.0, label=None):
                if end <= start:
                    return
                x1 = left + start * time_scale
                x2 = left + end * time_scale
                self.gantt.create_rectangle(
                    x1,
                    y + 1,
                    max(x1 + 1, x2),
                    y + row_height - 1,
                    fill=fill,
                    outline="",
                    tags=("support_bar",) if label else (),
                )
                if label and x2-x1 > 34:
                    self.gantt.create_text((x1+x2)/2, y+row_height/2, text=label,
                                          fill="#0f172a", font=("Microsoft YaHei UI", 6),
                                          tags=("support_label",))
            bar(schedule.recovery_start_min, schedule.recovery_end_min, _color_for(color_index[aircraft.id]))
            task_sites = plan.batch_context.get('support_task_sites', {}).get(aircraft.id, {})
            for task in aircraft.tasks:
                if task in schedule.task_starts:
                    bar(
                        schedule.task_starts[task],
                        schedule.task_ends[task],
                        TASK_COLORS.get(task, ("#bfdbfe", "#fde68a", "#bbf7d0", "#ddd6fe")[aircraft.tasks.index(task) % 4]),
                        label=f'{task} · {task_sites[task]}' if task in task_sites else
                        task if task in scenario.task_rules.names else None,
                    )
            for movement in plan.movements.values():
                if movement.aircraft_id == aircraft.id and movement.kind == HOP:
                    bar(movement.start_min, movement.end_min, '#0891b2', label='保障转场')
            if _source_scheduling_mode(scenario) == 'staged_batch':
                for movement in plan.movements.values():
                    if movement.aircraft_id == aircraft.id and movement.kind in {'support_transfer', 'prelaunch_transfer'}:
                        bar(movement.start_min, movement.end_min,
                            '#0891b2' if movement.kind == 'support_transfer' else '#7c3aed',
                            label='至保障站' if movement.kind == 'support_transfer' else '至起飞前停机位')
            elif schedule.relocation_start_min is not None and schedule.relocation_end_min is not None:
                bar(schedule.relocation_start_min, schedule.relocation_end_min, "#0891b2")
            if schedule.launch_move_start_min is not None and schedule.launch_move_end_min is not None:
                bar(schedule.launch_move_start_min, schedule.launch_move_end_min, "#64748b")
            if schedule.launch_start_min is not None and schedule.launch_end_min is not None:
                bar(schedule.launch_start_min, schedule.launch_end_min, "#111827")
        self.gantt.create_text(
            left,
            8,
            text=((_flow_label(scenario, plan) or '回收 / 保障 / 调运 / 放飞') + '（仿真分钟）'),
            anchor="w",
            fill="#334155",
            font=("Segoe UI", 8),
        )
        if plan.batch_context:
            for key, label, color in _flow_gate_markers(scenario, plan):
                at = _flow_gate_value(scenario, plan, key)
                if at is None:
                    continue
                x = left + at * time_scale
                self.gantt.create_line(x, top - 3, x, height - 10, fill=color, width=2, dash=(4, 2), tags=('batch_gate',))
                self.gantt.create_text(x + 3, top - 1, text=label, anchor='nw', fill=color,
                    font=('Microsoft YaHei UI', 7), tags=('batch_gate',))
        self._gantt_geometry = (left, plot_width, top, row_height, makespan)

    def _draw_gantt_cursor(self, time_min: float) -> None:
        self.gantt.delete("cursor")
        if self.report is None or self.report.plan is None:
            return
        geometry = getattr(self, "_gantt_geometry", None)
        if geometry is None:
            return
        left, plot_width, top, row_height, makespan = geometry
        x = left + min(max(time_min, 0.0), makespan) * (plot_width / max(makespan, 1e-6))
        self.gantt.create_line(
            x,
            top - 4,
            x,
            top + row_height * len(self.report.scenario.fleet) + 2,
            fill="#dc2626",
            width=1.5,
            tags=("cursor",),
        )

    def _open_layout_editor(self):
        from .layout_editor import LayoutEditor
        selection = dict(SCENARIO_SELECTIONS.get(self.scenario_var.get(), {}))
        try:
            LayoutEditor(self.root, SCENARIOS[self.scenario_var.get()],
                         lambda path: self._layout_saved(path, selection=selection))
        except Exception as exc:
            messagebox.showerror("算例编辑器", str(exc), parent=self.root)

    def _layout_saved(self, path, *, selection=None):
        path = Path(path).resolve()
        preferred = dict(selection if selection is not None else
                         SCENARIO_SELECTIONS.get(self.scenario_var.get(), {}))
        choices, selections = {}, {}
        if path.suffix.lower() == ".json":
            try:
                batches = list_layout_batches(path)
            except (ValueError, OSError) as exc:
                messagebox.showerror("布局已保存，无法载入", str(exc), parent=self.root)
                return
            for batch in batches:
                name = path.name if len(batches) == 1 else f"{path.name} · {batch['batch_id']}"
                layouts = batch["layouts"]
                layout_ids = {item["layout_id"] for item in layouts}
                selected_layout = (preferred.get("layout_id")
                                   if preferred.get("batch_id") == batch["batch_id"] else None)
                initial = [item for item in layouts if item["init"]]
                if selected_layout in layout_ids or len(layouts) == 1 or len(initial) == 1:
                    choices[name] = path
                    selections[name] = {"batch_id": batch["batch_id"],
                                        "layout_id": selected_layout if selected_layout in layout_ids else None}
                else:
                    # An ambiguous input needs an explicit layout selection.
                    for layout in layouts:
                        label = f"{name} · {layout['layout_id']}"
                        choices[label] = path
                        selections[label] = {"batch_id": batch["batch_id"], "layout_id": layout["layout_id"]}
        else:
            choices[path.name] = path
        for label, source in list(SCENARIOS.items()):
            if source.resolve() == path:
                SCENARIOS.pop(label)
                SCENARIO_SELECTIONS.pop(label, None)
        # A same-named file in a different directory must remain selectable.
        registered = {}
        for label, source in choices.items():
            name = label if label not in SCENARIOS else f"{label} · {path.parent}"
            SCENARIOS[name] = source
            SCENARIO_SELECTIONS.pop(name, None)
            if label in selections:
                SCENARIO_SELECTIONS[name] = selections[label]
            registered[name] = selections.get(label, {})
        name = next((label for label, item in registered.items()
                     if item.get("batch_id") == preferred.get("batch_id")
                     and (not preferred.get("layout_id") or item.get("layout_id") == preferred["layout_id"])),
                    next(iter(registered)))
        self.scenario_box.configure(values=list(SCENARIOS))
        for key in list(self._scenario_cache):
            if key == path or (isinstance(key, tuple) and key and key[0] == str(path)):
                self._scenario_cache.pop(key, None)
        if self.running:
            self._append_log(f"编辑布局已保存至 {path}；当前求解结束后可在场景下拉框选择。")
            return
        self.scenario_var.set(name)
        self._on_scenario_selected()
        self._append_log(f"已加载编辑后的布局：{path}，请重新运行算法。")

    def _open_contingency_demo(self) -> None:
        """Load the prepared contingency replay in a worker so the window stays responsive."""
        directory = Path(CONTINGENCY_DEMO_DIR)
        if not directory.is_dir():
            messagebox.showinfo(
                "特情处置演示",
                f"演示结果尚未生成：\n{directory}\n\n"
                "先运行 tools/build_contingency_demo.py 生成结果目录。",
                parent=self.root)
            return
        if self.running:
            messagebox.showinfo("特情处置演示", "已有任务在运行，请等待完成。", parent=self.root)
            return
        self.running = True
        self.demo_result_button.configure(state="disabled")
        self.status_var.set("正在加载特情演示结果…（首次加载约需 1 分钟）")
        self._append_log("加载特情处置演示结果", "phase")
        self.progress.start(12)

        def work() -> None:
            try:
                from .saved_report import load_saved_report
                report = load_saved_report(directory, allow_failed=True)
                audit = None
                if (report.plan is not None and not report.plan.diagnostic_only
                        and report.scenario.metadata.get("basedata")):
                    from .basedata_audit import audit_basedata_plan
                    audit = audit_basedata_plan(report.scenario, report.plan)
                self.event_queue.put(("demo_ready", report, {"directory": directory}, audit))
            except Exception as exc:  # pragma: no cover - GUI safety
                import traceback
                self.event_queue.put(("error", f"特情演示加载失败：{exc}", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _open_route_demo(self) -> None:
        if self.route_window is not None:
            try:
                if self.route_window.winfo_exists():
                    self.route_window.deiconify()
                    self.route_window.lift()
                    return
            except tk.TclError:
                pass
        from .route_gui import RouteDemoGUI

        self.route_window = tk.Toplevel(self.root)
        self.route_demo = RouteDemoGUI(self.route_window)

    def _open_artifacts(self) -> None:
        target = None
        if self.paths:
            target = next(iter(self.paths.values())).parent
        elif OUTPUT_ROOT.exists():
            target = OUTPUT_ROOT
        if target is None:
            messagebox.showinfo("产物", "尚未生成产物，请先运行算法。")
            return
        try:
            os.startfile(str(target))
        except Exception:
            messagebox.showinfo("产物", str(target))

    def _on_close(self) -> None:
        if self.replay_contingency_dialog is not None:
            self.replay_contingency_dialog._close()
        if self.route_demo is not None and self.route_window is not None and self.route_window.winfo_exists():
            self.route_demo._on_close()
        self._stop_play()
        for after_id in (self.poll_after, self.resize_after, self.play_after, self.preview_after):
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except tk.TclError:
                    pass
        self.root.destroy()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="V2 desktop demonstrations")
    parser.add_argument("--demo", choices=("v2", "route-json-interface"), default="v2")
    parser.add_argument("--saved-replay", type=int, choices=(4, 10, 15),
                        help="open the saved BaseData result; unsuccessful tasks show their input/diagnostic")
    parser.add_argument("--autoplay", action="store_true", help="start an available saved replay automatically")
    parser.add_argument('--replay-dir', type=Path, help='open an exported result directory, including failure diagnostics')
    args = parser.parse_args(argv)
    if args.replay_dir and args.saved_replay is not None:
        parser.error('choose --replay-dir or --saved-replay')
    root = tk.Tk()
    if args.demo == "route-json-interface":
        from .route_gui import RouteDemoGUI

        RouteDemoGUI(root)
    else:
        app = DeckDemoGUI(root)
        if args.replay_dir is not None:
            def open_replay():
                try:
                    from .saved_report import load_saved_report
                    report = load_saved_report(args.replay_dir, allow_failed=True)
                    source_name = Path(report.scenario.metadata.get('layout_input', {}).get('source_path', '')).name
                    label = next((name for name,path in SCENARIOS.items() if path.name == source_name), None)
                    if label:
                        app.scenario_var.set(label)
                    rolling = report.scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode') == 'rolling_serial'
                    root.title(('V2 失败诊断回放 · ' if not report.feasible else 'V2 整批回放 · ' if report.plan and report.plan.batch_context else 'V2 原位一站式回放 · ' if rolling else 'V2 保存结果回放 · ') + report.scenario.name)
                    app._on_done(report, {'directory': args.replay_dir})
                    if args.autoplay:
                        app._toggle_play()
                except Exception as exc:
                    messagebox.showerror('回放加载失败', str(exc))
            root.after(200, open_replay)
        if args.saved_replay is not None:
            def open_saved():
                app._load_saved_basedata(args.saved_replay)
                if args.autoplay and app.simulator is not None:
                    app._toggle_play()
            root.after(200, open_saved)
    root.mainloop()


if __name__ == "__main__":
    main()

