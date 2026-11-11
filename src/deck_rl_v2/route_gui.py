"""Input-only route demo using the V2 desktop viewer's drawing conventions.

Run with ``python -m deck_rl_v2.gui --demo route-json-interface`` or open the
route entry in the existing V2 GUI.  Calculation and JSON export are separate
actions. All Tk operations remain on the main thread.
"""

from __future__ import annotations

import math
import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from shapely.geometry import Polygon

from .gui import ImageTk, _polygon_coords, projection_for_bounds, render_aircraft_rgba
from .scenario import AircraftTypeV2
from .route import RouteOptions, RouteRequest
from .route.motion import RoutePose
from .route.scene import RouteScene, transform_outline
from .route_demo import (
    ALGORITHMS, DemoPaths, RoutePlayback, export_response, load_paths,
    save_paths, scan_inputs,
)


STATUS_LABELS = {
    "FOUND": "已找到可执行路径", "NEEDS_CLEARANCE": "需先移走软障碍",
    "PROVEN_UNREACHABLE": "已证不可达", "NOT_FOUND": "本次搜索未找到路径",
    "SEARCH_LIMIT": "搜索预算耗尽", "OUTPUT_LIMIT": "轨迹超过输出上限",
    "NUMERICAL_LIMIT": "超出可认证数值范围", "INVALID_INPUT": "输入不符合协议",
}


class RouteDemoGUI:
    """Scene preview, asynchronous calculation, fixed-frame replay and export."""

    def __init__(self, root: tk.Tk | tk.Toplevel, settings_path: Path | None = None):
        self.root = root
        self.settings_path = settings_path
        self.paths = load_paths(config_path=settings_path)
        self.request = None
        self.scene = None
        self.display = {}
        self.aircraft_visual_type = None
        self._aircraft_images = {}
        self.result = None
        self.playback = None
        self.source_path = None
        self._files = {}
        self.projection = None
        self.running = False
        self.playing = False
        self._closed = False
        self._generation = 0
        self._last_tick = 0.0
        self.play_after = None
        self.poll_after = None
        self.resize_after = None
        self.event_queue = queue.Queue()
        self.input_var = tk.StringVar(root)
        self.algorithm_var = tk.StringVar(root, value=next(iter(ALGORITHMS)))
        self.status_var = tk.StringVar(root, value="选择输入 JSON 预览场景")
        self.time_var = tk.DoubleVar(root, value=0.0)
        self.speed_var = tk.StringVar(root, value="1×")
        self.show_all_paths_var = tk.BooleanVar(root, value=True)
        self.input_dir_var = tk.StringVar(root)
        self.output_dir_var = tk.StringVar(root)
        self.metric_vars = {
            name: tk.StringVar(root, value="—") for name in
            ("结果状态", "路径长度", "轨迹时长", "轨迹帧数", "运动模式", "机翼状态", "需清场障碍")
        }
        root.title("route-json-interface · 单机路径规划演示")
        root.geometry("1420x900")
        root.minsize(1040, 680)
        root.configure(background="#f4f6f8")
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.bind("<Destroy>", self._on_destroy, add="+")
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        self._build_ui()
        self._update_paths_labels()
        self._refresh_inputs()
        self.poll_after = root.after(50, self._poll_queue)

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(3, weight=1)
        menu = tk.Menu(self.root)
        settings = tk.Menu(menu, tearoff=False)
        self.path_menu = tk.Menu(settings, tearoff=False)
        self.path_menu.add_command(label="输入 JSON 目录…", command=lambda: self._choose_directory("input"))
        self.path_menu.add_command(label="结果 JSON 目录…", command=lambda: self._choose_directory("output"))
        settings.add_cascade(label="路径设置", menu=self.path_menu)
        menu.add_cascade(label="设置", menu=settings)
        menu.add_command(label="关闭", command=self._on_close)
        self.root.configure(menu=menu)

        top = ttk.Frame(self.root, padding=(12, 10, 12, 5))
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="输入 JSON").grid(row=0, column=0, sticky="w")
        self.input_box = ttk.Combobox(top, textvariable=self.input_var, state="readonly", width=35)
        self.input_box.grid(row=0, column=1, sticky="ew", padx=(6, 6))
        self.input_box.bind("<<ComboboxSelected>>", self._select_input)
        self.refresh_button = ttk.Button(top, text="刷新", command=self._refresh_inputs, width=7)
        self.refresh_button.grid(row=0, column=2, padx=(0, 16))
        ttk.Label(top, text="规划算法").grid(row=0, column=3)
        self.algorithm_box = ttk.Combobox(top, textvariable=self.algorithm_var, values=list(ALGORITHMS), state="readonly", width=31)
        self.algorithm_box.grid(row=0, column=4, padx=(6, 12))
        self.algorithm_box.bind("<<ComboboxSelected>>", self._algorithm_changed)
        self.run_button = ttk.Button(top, text="计算路径", command=self._run, state="disabled")
        self.run_button.grid(row=0, column=5, padx=(0, 6))
        self.export_button = ttk.Button(top, text="输出 JSON", command=self._export_json, state="disabled")
        self.export_button.grid(row=0, column=6)

        controls = ttk.Frame(self.root, padding=(12, 4))
        controls.grid(row=1, column=0, sticky="ew")
        controls.columnconfigure(7, weight=1)
        self.play_button = ttk.Button(controls, text="播放", command=self._toggle_play, state="disabled", width=7)
        self.play_button.grid(row=0, column=0, padx=(0, 5))
        self.initial_button = ttk.Button(controls, text="初始", command=lambda: self._jump_to(0.0), state="disabled", width=7)
        self.initial_button.grid(row=0, column=1, padx=(0, 5))
        self.final_button = ttk.Button(controls, text="最终", command=lambda: self._jump_to(self._duration()), state="disabled", width=7)
        self.final_button.grid(row=0, column=2, padx=(0, 10))
        ttk.Checkbutton(controls, text="显示全部路径", variable=self.show_all_paths_var, command=self._draw_frame).grid(row=0, column=3, padx=(0, 12))
        ttk.Label(controls, text="倍速").grid(row=0, column=4)
        self.speed_box = ttk.Combobox(controls, textvariable=self.speed_var, values=["0.25×", "0.5×", "1×", "2×", "4×", "8×"], state="readonly", width=6)
        self.speed_box.grid(row=0, column=5, padx=(4, 12))
        self.progress = ttk.Progressbar(controls, mode="indeterminate", length=85)
        self.progress.grid(row=0, column=6, padx=(0, 12))
        self.time_scale = ttk.Scale(controls, from_=0, to=0.01, variable=self.time_var, command=self._on_slider, state="disabled")
        self.time_scale.grid(row=0, column=7, sticky="ew")
        self.time_label = ttk.Label(controls, text="0.00 / 0.00 秒", width=23, anchor="e")
        self.time_label.grid(row=0, column=8, padx=(8, 0))

        directories = ttk.Frame(self.root, padding=(12, 0, 12, 6))
        directories.grid(row=2, column=0, sticky="ew")
        directories.columnconfigure(0, weight=1)
        directories.columnconfigure(1, weight=1)
        ttk.Label(directories, textvariable=self.input_dir_var, foreground="#64748b").grid(row=0, column=0, sticky="w")
        ttk.Label(directories, textvariable=self.output_dir_var, foreground="#64748b").grid(row=0, column=1, sticky="e")

        content = ttk.Frame(self.root, padding=(12, 0, 12, 8))
        content.grid(row=3, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(content, background="#f8fafc", highlightthickness=1, highlightbackground="#cbd5e1")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_resize)
        side = ttk.Frame(content, padding=(12, 0, 0, 0), width=310)
        side.grid(row=0, column=1, sticky="ns")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(2, weight=1)
        metrics = ttk.LabelFrame(side, text="路径规划结果", padding=10)
        metrics.grid(row=0, column=0, sticky="ew")
        for row, (name, variable) in enumerate(self.metric_vars.items()):
            ttk.Label(metrics, text=name, width=13).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(metrics, textvariable=variable, wraplength=190).grid(row=row, column=1, sticky="w", pady=3)
        nodes = ttk.LabelFrame(side, text="关键路径节点", padding=6)
        nodes.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.node_table = ttk.Treeview(nodes, columns=("id", "x", "y"), show="headings", height=8)
        for name, title, width in (("id", "节点", 155), ("x", "X / m", 65), ("y", "Y / m", 65)):
            self.node_table.heading(name, text=title)
            self.node_table.column(name, width=width, stretch=name == "id", anchor="w" if name == "id" else "e")
        self.node_table.pack(fill="both", expand=True)
        log_frame = ttk.LabelFrame(side, text="状态与说明", padding=6)
        log_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(log_frame, state="disabled", width=39, height=10, wrap="word", font=("Segoe UI", 9), relief="flat")
        self.log.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.tag_configure("error", foreground="#b91c1c")
        self.log.tag_configure("ok", foreground="#15803d")
        ttk.Label(self.root, textvariable=self.status_var, padding=(12, 5), foreground="#334155").grid(row=4, column=0, sticky="ew")

    def _append_log(self, message, tag=""):
        if self._closed:
            return
        self.log.configure(state="normal")
        self.log.insert("end", f"[{time.strftime('%H:%M:%S')}] {message}\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _update_paths_labels(self):
        self.input_dir_var.set(f"输入目录：{self.paths.input_dir}")
        self.output_dir_var.set(f"输出目录：{self.paths.output_dir}")

    def _clear_result(self):
        self._stop_play()
        self.result = None
        self.playback = None
        self.time_var.set(0.0)
        self.time_scale.configure(to=0.01, state="disabled")
        self.time_label.configure(text="0.00 / 0.00 秒")
        for widget in (self.play_button, self.initial_button, self.final_button, self.export_button):
            widget.configure(state="disabled")
        for name, variable in self.metric_vars.items():
            variable.set("—")
        self.node_table.delete(*self.node_table.get_children())

    def _refresh_inputs(self):
        if self.running or self._closed:
            return
        old = self.input_var.get()
        try:
            self._files = {path.name: path for path in scan_inputs(self.paths.input_dir)}
        except (OSError, ValueError) as exc:
            self._files = {}
            self._append_log(f"扫描失败：{exc}", "error")
        self.input_box.configure(values=list(self._files))
        selected = old if old in self._files else "route_input.json" if "route_input.json" in self._files else next(iter(self._files), "")
        self.input_var.set(selected)
        self._select_input()
        if not self._files:
            self.status_var.set("输入目录中没有 JSON 文件，请通过“设置 → 路径设置”选择目录。")

    def _select_input(self, _event=None):
        if self.running or self._closed:
            return
        self._generation += 1
        self._clear_result()
        self.request = None
        self.scene = None
        self.display = {}
        self.aircraft_visual_type = None
        self._aircraft_images.clear()
        self.source_path = self._files.get(self.input_var.get())
        self.run_button.configure(state="disabled")
        if self.source_path is None:
            self._draw_scene()
            return
        try:
            self.request = RouteRequest.from_json(self.source_path)
            self.scene = RouteScene.from_request(self.request)
            metadata = json.loads(self.source_path.read_text(encoding="utf-8-sig"))
            self.aircraft_visual_type = metadata.get("aircraft", {}).get("type")
            self.display = metadata.get("display", {})
            if not isinstance(self.display, dict):
                self.display = {}
        except Exception as exc:
            self.request = None
            self.scene = None
            self.status_var.set(f"无法加载输入：{self.source_path.name}")
            self._append_log(f"输入加载失败：{exc}", "error")
            self._draw_scene()
            return
        self.run_button.configure(state="normal")
        self.metric_vars["运动模式"].set("前进 / 倒车" if self.request.mode == 1 else "只前进")
        self.metric_vars["机翼状态"].set("折叠" if self.request.aircraft.wings == "folded" else "展开")
        self.status_var.set(f"已加载 {self.source_path.name}，可点击“计算路径”。")
        self._append_log(f"已加载 {self.source_path.name}：{len(self.request.anchors)} 个阵位、{len(self.scene.obstacles)} 个障碍。")
        self._draw_scene()

    def _algorithm_changed(self, _event=None):
        if not self.running:
            self._clear_result()
            self.status_var.set("算法已选择，可点击“计算路径”。" if self.request is not None else "请先选择有效输入 JSON。")
            self._draw_scene()

    def _set_running(self, running):
        self.running = running
        for widget in (self.input_box, self.algorithm_box):
            widget.configure(state="disabled" if running else "readonly")
        self.refresh_button.configure(state="disabled" if running else "normal")
        self.run_button.configure(state="normal" if not running and self.request is not None else "disabled")
        self.export_button.configure(state="normal" if not running and self.result is not None else "disabled")
        for index in range(2):
            self.path_menu.entryconfigure(index, state="disabled" if running else "normal")
        if running:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _run(self):
        if self.running or self.request is None or self._closed:
            return
        algorithm = ALGORITHMS.get(self.algorithm_var.get())
        if algorithm is None:
            self.status_var.set("请选择有效的规划算法。")
            return
        self._clear_result()
        self._generation += 1
        generation = self._generation
        request = self.request
        self._set_running(True)
        self.status_var.set("正在计算路径…")
        self._append_log(f"开始计算：{self.algorithm_var.get()}；安全间距 1 m，计算预算 15 s。")
        self._draw_scene()
        events = self.event_queue

        def worker():
            try:
                response = algorithm(request, RouteOptions())
                events.put((generation, response, None))
            except Exception as exc:
                events.put((generation, None, str(exc)))

        threading.Thread(target=worker, name="route-json-planner", daemon=True).start()

    def _poll_queue(self):
        self.poll_after = None
        if self._closed:
            return
        try:
            while True:
                generation, response, error = self.event_queue.get_nowait()
                if generation != self._generation:
                    continue
                self._set_running(False)
                if error is not None:
                    self.status_var.set("路径计算失败")
                    self._append_log(error, "error")
                    continue
                self._on_result(response)
        except queue.Empty:
            pass
        self.poll_after = self.root.after(50, self._poll_queue)

    def _on_result(self, response):
        self.result = response
        try:
            self.playback = RoutePlayback(response)
        except ValueError as exc:
            self.playback = None
            self._append_log(f"轨迹无法播放：{exc}", "error")
        label = STATUS_LABELS.get(response.status, response.status)
        self.metric_vars["结果状态"].set(label)
        self.metric_vars["路径长度"].set("—" if response.cost is None else f"{response.cost:.3f} m")
        self.metric_vars["轨迹时长"].set(f"{self._duration():.2f} s" if self._has_frames() else "—")
        self.metric_vars["轨迹帧数"].set(str(len(response.paths)))
        self.metric_vars["运动模式"].set("前进 / 倒车" if self.request.mode == 1 else "只前进")
        self.metric_vars["机翼状态"].set("折叠" if self.request.aircraft.wings == "folded" else "展开")
        self.metric_vars["需清场障碍"].set(", ".join(map(str, response.soft_obstacles)) or "无")
        self.status_var.set(f"{label} · {response.status}")
        self._append_log(f"{label}（{response.status}）\n{response.reason}", "ok" if self._has_frames() else "error")
        for node in response.path_nodes:
            self.node_table.insert("", "end", values=(node["id"], f"{node['x']:.2f}", f"{node['y']:.2f}"))
        self.export_button.configure(state="normal")
        if self._has_frames():
            self.time_scale.configure(to=max(self._duration(), 0.01), state="normal")
            for widget in (self.play_button, self.initial_button, self.final_button):
                widget.configure(state="normal")
        self._draw_scene()
        self._set_time(0.0)

    def _has_frames(self):
        return self.playback is not None and self.playback.has_frames

    def _duration(self):
        return self.playback.duration_s if self._has_frames() else 0.0

    def _on_slider(self, value):
        if self._has_frames():
            self._set_time(float(value), from_scale=True)
            self._last_tick = time.monotonic()

    def _set_time(self, value, *, from_scale=False):
        value = max(0.0, min(float(value), self._duration()))
        self.time_var.set(value)
        self.time_label.configure(text=f"{value:.2f} / {self._duration():.2f} 秒")
        self._draw_frame()

    def _jump_to(self, value):
        self._stop_play()
        self._set_time(value)

    def _toggle_play(self):
        if not self._has_frames() or self._closed:
            return
        if self.playing:
            self._stop_play()
            return
        if self.time_var.get() >= self._duration() - 1e-9:
            self._set_time(0)
        if self._duration() <= 0:
            return
        self.playing = True
        self.play_button.configure(text="暂停")
        self._last_tick = time.monotonic()
        self.play_after = self.root.after(30, self._play_tick)

    def _stop_play(self):
        self.playing = False
        if self.play_after is not None:
            try:
                self.root.after_cancel(self.play_after)
            except tk.TclError:
                pass
            self.play_after = None
        if not self._closed:
            self.play_button.configure(text="播放")

    def _play_tick(self):
        self.play_after = None
        if not self.playing or self._closed:
            return
        now = time.monotonic()
        try:
            speed = float(self.speed_var.get().rstrip("×"))
        except ValueError:
            speed = 1.0
        self._set_time(self.time_var.get() + (now - self._last_tick) * speed)
        self._last_tick = now
        if self.time_var.get() >= self._duration() - 1e-9:
            self._stop_play()
        else:
            self.play_after = self.root.after(30, self._play_tick)

    def _choose_directory(self, kind):
        if self.running or self._closed:
            return
        existing = self.paths.input_dir if kind == "input" else self.paths.output_dir
        selected = filedialog.askdirectory(parent=self.root, title="选择输入 JSON 目录" if kind == "input" else "选择结果 JSON 目录", initialdir=str(existing if existing.exists() else existing.parent))
        if not selected:
            return
        candidate = DemoPaths(Path(selected), self.paths.output_dir) if kind == "input" else DemoPaths(self.paths.input_dir, Path(selected))
        try:
            save_paths(candidate, config_path=self.settings_path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法保存路径设置", str(exc), parent=self.root)
            return
        self.paths = candidate
        self._update_paths_labels()
        self._append_log(f"已更新{'输入' if kind == 'input' else '输出'}目录：{selected}")
        if kind == "input":
            self._refresh_inputs()

    def _export_json(self):
        if self.running or self.result is None or self.source_path is None or self._closed:
            return
        try:
            destination = export_response(self.result, self.source_path, self.paths.output_dir)
        except (OSError, ValueError) as exc:
            messagebox.showerror("输出 JSON 失败", str(exc), parent=self.root)
            return
        self.status_var.set(f"已输出：{destination}")
        self._append_log(f"JSON 已输出到 {destination}", "ok")

    def _on_resize(self, _event=None):
        if self._closed:
            return
        if self.resize_after is not None:
            self.root.after_cancel(self.resize_after)
        self.resize_after = self.root.after(80, self._redraw_after_resize)

    def _redraw_after_resize(self):
        self.resize_after = None
        if not self._closed:
            self._draw_scene()

    def _draw_scene(self):
        if self._closed:
            return
        self.canvas.delete("all")
        if self.scene is None or self.request is None:
            self.projection = None
            self.canvas.create_text(max(300, self.canvas.winfo_width()) / 2, max(300, self.canvas.winfo_height()) / 2, text="请选择有效的 route_input JSON\n设置 → 路径设置 → 输入 JSON 目录", fill="#64748b", justify="center", font=("Segoe UI", 14))
            return
        bounds = [self.scene.deck.bounds]
        bounds.extend(item.polygon.bounds for item in self.scene.obstacles)
        for pose in (self.request.start, self.request.goal):
            bounds.append(Polygon(transform_outline(self.scene.outline, pose)).bounds)
        minx, miny = min(b[0] for b in bounds), min(b[1] for b in bounds)
        maxx, maxy = max(b[2] for b in bounds), max(b[3] for b in bounds)
        projection = projection_for_bounds((minx, miny, maxx, maxy), max(200, self.canvas.winfo_width()), max(200, self.canvas.winfo_height()), margin=18)
        self.projection = projection
        self.canvas.create_polygon(_polygon_coords(self.scene.deck, projection), fill="#eef2f7", outline="#334155", width=1.4, tags="deck")
        blockers = set(map(str, self.result.soft_obstacles)) if self.result is not None else set()
        for obstacle in self.scene.obstacles:
            fill = "#fde68a" if obstacle.soft else "#475569"
            outline = "#b91c1c" if str(obstacle.id) in blockers else "#a16207" if obstacle.soft else "#475569"
            self.canvas.create_polygon(_polygon_coords(obstacle.polygon, projection), fill=fill, outline=outline, width=3 if str(obstacle.id) in blockers else 1.5, dash=(5, 3) if obstacle.soft else (), tags=("obstacle", "soft-obstacle" if obstacle.soft else "hard-obstacle"))
            center = obstacle.polygon.representative_point()
            self.canvas.create_text(projection.px(center.x), projection.py(center.y), text="舰岛" if str(obstacle.id) == "island" else str(obstacle.id), fill="#92400e" if obstacle.soft else "#f8fafc", font=("Segoe UI", 8), tags="obstacle-label")
        slots = {str(s.get("id")): s for s in self.display.get("slots", []) if isinstance(s, dict)} if isinstance(self.display.get("slots", []), list) else {}
        for anchor in self.request.anchors:
            x, y = projection.px(anchor.pose.x), projection.py(anchor.pose.y)
            slot = slots.get(str(anchor.id), {})
            length, width = slot.get("length_m"), slot.get("width_m")
            valid = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in (length, width))
            if valid:
                rectangle = ((-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2))
                shape = Polygon(transform_outline(rectangle, anchor.pose))
                launch = slot.get("launch") is True
                self.canvas.create_polygon(_polygon_coords(shape, projection), fill="#dcfce7" if launch else "#f1f5f9", outline="#16a34a" if launch else "#94a3b8", width=0.8, dash=(3,2), tags=("anchor", "slot-envelope"))
            else:
                self.canvas.create_oval(x-2,y-2,x+2,y+2,fill="#64748b",tags="anchor")
            self.canvas.create_text(x, y, text=str(anchor.id), fill="#475569", font=("Segoe UI", 7), tags="anchor")
        for group, color in (("keypoints", "#0f766e"), ("runways", "#111827")):
            entries = self.display.get(group, [])
            for item in entries if isinstance(entries, list) else []:
                p = item.get("pose") if isinstance(item, dict) else None
                if not isinstance(p, list) or len(p) != 3 or not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in p):
                    continue
                x,y = projection.px(p[0]), projection.py(p[1])
                self.canvas.create_oval(x-2,y-2,x+2,y+2,fill=color,tags="layout-marker")
                self.canvas.create_text(x+4,y-5,text=str(item.get("id","")),fill=color,font=("Segoe UI",6),tags="layout-marker")
        goal_shape = Polygon(transform_outline(self.scene.outline, self.request.goal))
        self.canvas.create_polygon(_polygon_coords(goal_shape, projection), fill="", outline="#16a34a", dash=(6, 3), width=2, tags="goal")
        for pose, text, color in ((self.request.start, "起点", "#0369a1"), (self.request.goal, "终点", "#15803d")):
            self.canvas.create_text(projection.px(pose.x), projection.py(pose.y) + 22, text=text, fill=color, font=("Segoe UI", 10, "bold"), tags="endpoint-label")
        for i, (color, text) in enumerate((("#38bdf8", "被规划飞机"), ("#475569", "硬障碍"), ("#fde68a", "软障碍"), ("#16a34a", "目标轮廓"))):
            x = 16 + i * 140
            self.canvas.create_rectangle(x, 16, x + 13, 29, fill=color, outline="", tags="legend")
            self.canvas.create_text(x + 20, 22, text=text, anchor="w", fill="#334155", font=("Segoe UI", 9), tags="legend")
        self.canvas.create_text(16, self.canvas.winfo_height() - 14, text="坐标与轮廓均来自输入 JSON · 距离 m · 时间 s · 角度 rad", anchor="w", fill="#64748b", font=("Segoe UI", 9), tags="legend")
        self._draw_frame()

    def _draw_frame(self):
        if self._closed or self.projection is None or self.request is None:
            return
        self.canvas.delete("route-dynamic")
        self.canvas.delete("route-path")
        projection = self.projection
        pose, direction = self.request.start, 0
        if self._has_frames():
            pose, direction = self.playback.frame_at(self.time_var.get())
            points = self.result.paths
            dt = self.result.diagnostics.get("sample_period_s", 0.02)
            end_index = min(len(points) - 1, max(0, int(self.time_var.get() / dt + 1e-9)))
            if self.show_all_paths_var.get():
                self._draw_polyline(points, len(points) - 1, "#94a3b8", 2, dashed=True)
            self._draw_polyline(points, end_index, "#0284c7", 3)
        body = Polygon(transform_outline(self.scene.outline, pose))
        photo = self._aircraft_photo(pose, projection.scale)
        self.canvas.create_polygon(_polygon_coords(body, projection), fill="" if photo is not None else "#38bdf8", outline="#075985", width=1.2 if photo is not None else 2.5, tags=("route-dynamic", "planned-aircraft"))
        x, y = projection.px(pose.x), projection.py(pose.y)
        if photo is not None:
            self.canvas.create_image(x, y, image=photo, anchor="center", tags=("route-dynamic", "aircraft-image"))
        radius = max(math.hypot(a, b) for a, b in self.scene.outline)
        arrow_length = max(16, min(60, radius * projection.scale))
        self.canvas.create_line(x, y, x + math.cos(pose.theta) * arrow_length, y - math.sin(pose.theta) * arrow_length, fill="#075985", width=2, arrow="last", tags="route-dynamic")
        self.canvas.create_text(x, y - 24, text="被规划飞机" + (" · 后退" if direction else " · 前进") if self._has_frames() else "被规划飞机", fill="#075985", font=("Segoe UI", 10, "bold"), tags="route-dynamic")
        self.canvas.tag_raise("legend")

    def _aircraft_photo(self, pose, scale):
        """Reuse V2 image rendering; dimensions always come from this request."""
        if ImageTk is None or self.aircraft_visual_type not in ("J15", "F35C", "E2C"):
            return None
        craft = self.request.aircraft
        def extent(points, axis):
            return max(p[axis] for p in points) - min(p[axis] for p in points)
        model = AircraftTypeV2(
            name=self.aircraft_visual_type,
            length_m=extent(craft.folded, 0), width_m=extent(craft.folded, 1),
            outline_points_m=craft.folded, min_turn_radius_m=craft.min_radius,
            speed_mps=craft.max_speed, unfolded_outline_points_m=craft.unfolded,
            unfolded_span_m=extent(craft.unfolded, 1),
        )
        heading = math.degrees(pose.theta)
        key = (self.aircraft_visual_type, craft.wings, round(heading, 2), round(scale, 3))
        if key not in self._aircraft_images:
            image = render_aircraft_rgba(self.aircraft_visual_type, heading, scale, model, form=craft.wings)
            if image is None:
                return None
            if len(self._aircraft_images) >= 128:
                self._aircraft_images.pop(next(iter(self._aircraft_images)))
            self._aircraft_images[key] = ImageTk.PhotoImage(image, master=self.root)
        return self._aircraft_images[key]

    def _draw_polyline(self, points, end_index, color, width, dashed=False):
        if end_index < 1:
            return
        stride = max(1, end_index // 2500)
        indices = list(range(0, end_index, stride)) + [end_index]
        coords = []
        for index in indices:
            coords.extend((self.projection.px(points[index][0]), self.projection.py(points[index][1])))
        self.canvas.create_line(coords, fill=color, width=width, dash=(5, 3) if dashed else (), tags="route-path")

    def _on_destroy(self, event):
        if event.widget is self.root:
            self._cleanup()

    def _cleanup(self):
        if self._closed:
            return
        self._closed = True
        # Destroy may arrive after child widgets have already been destroyed.
        # Mark closed first so _stop_play does not configure a dead button.
        self._stop_play()
        self._generation += 1
        for name in ("poll_after", "resize_after", "play_after"):
            after_id = getattr(self, name)
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, name, None)

    def _on_close(self):
        if self._closed:
            return
        self._cleanup()
        try:
            self.root.destroy()
        except tk.TclError:
            pass
