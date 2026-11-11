"""Independent, snapshot-based desktop experiment for V2 execution deviations."""

from __future__ import annotations

import copy
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from deck_rl.domain import Pose

from .geometry import aircraft_polygon, deck_polygon, form_for_state, island_polygon, slot_envelope, tow_polygon
from .labels import TASK_COLORS, TASK_LABELS, state_label
from .simulator import DeckSimulatorV2


PHASES = {"回收滑行": "recovery", "转运至等待位": "relocate", "起飞滑行": "launch"}
DEVIATIONS = {"延迟开始": "delay", "提前开始": "advance", "行进速度变化": "speed"}
PRESETS = {"轻微延误": "mild", "通道冲突": "conflict", "多机扰动": "multi", "自定义": "custom"}
STATUS_LABELS = {"completed": "演示完成", "unsafe": "存在未解决风险", "blocked": "调度受阻，已暂停", "cancelled": "已取消"}
OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output" / "dynamic"


class DynamicPlanningWindow(tk.Toplevel):
    """A non-modal window: editing here never mutates its parent plan."""

    def __init__(self, parent, plan, *, on_close=None) -> None:
        super().__init__(parent)
        self.title("舰载机甲板—动态调度与路径规划")
        self.geometry("1420x900")
        self.minsize(1100, 720)
        self.configure(background="#f4f6f8")
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.baseline = copy.deepcopy(plan)
        self.scenario = self.baseline.scenario
        self._on_close_callback = on_close
        self.result = None
        self.disturbances = []
        self._baseline_simulator = DeckSimulatorV2(self.baseline)
        self._queue = queue.Queue()
        self._cancel = threading.Event()
        self._busy = False
        self._closed = False
        self._playing = False
        self._poll_after = self._play_after = self._resize_after = None
        self._last_tick = time.monotonic()
        self._image_cache = {}
        self._conflict_rows = {}
        self._selected_ids = set()
        self._editing = False
        self._configuration_widgets = []

        self.mode_var = tk.StringVar(value="动态调整")
        self.preset_var = tk.StringVar(value="自定义")
        self.aircraft_var = tk.StringVar(value=self.scenario.fleet[0].id)
        self.phase_var = tk.StringVar(value="转运至等待位")
        self.deviation_var = tk.StringVar(value="延迟开始")
        self.value_var = tk.StringVar(value="30")
        self.value_label = tk.StringVar(value="偏差大小（秒）")
        self.time_var = tk.DoubleVar(value=0.0)
        self.speed_var = tk.StringVar(value="30×")
        self.show_baseline_var = tk.BooleanVar(value=True)
        self.show_conflicts_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="等待配置并运行实验")
        self.time_label_var = tk.StringVar(value="仿真时间 0.00 分钟")
        self.note_var = tk.StringVar(value="选择预设或加入偏差后运行。偏差从所选阶段开始生效。")
        self.log_open_var = tk.BooleanVar(value=False)
        self.metrics_vars = {
            label: tk.StringVar(value="—") for label in (
                "本次模式", "累计预测冲突", "待解决冲突", "受影响飞机", "重新调度次数", "额外等待", "完工时间变化", "最终放飞", "预测最小间距", "采样校验",
            )
        }
        self._build_ui()
        self._refresh_events()
        self._poll_queue()
        self.after_idle(self._redraw)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        top = ttk.Frame(self, padding=(10, 8))
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text=f"基准：{self.scenario.name} · {len(self.scenario.fleet)} 机 · {self.baseline.makespan_min:.2f} 分钟").pack(side="left")
        self.play_button = ttk.Button(top, text="播放", state="disabled", command=self._toggle_play)
        self.play_button.pack(side="left", padx=(18, 4))
        self.next_button = ttk.Button(top, text="下一事件", state="disabled", command=self._next_event)
        self.next_button.pack(side="left", padx=4)
        ttk.Label(top, text="回放倍率").pack(side="left", padx=(12, 4))
        ttk.Combobox(top, textvariable=self.speed_var, values=("1×", "5×", "10×", "30×", "60×"), state="readonly", width=6).pack(side="left")
        ttk.Button(top, text="返回 V2", command=self._close).pack(side="right")

        content = ttk.Frame(self, padding=(10, 0, 10, 8))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        left = ttk.Frame(content)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, background="#f8fafc", highlightthickness=0, height=500)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self._select_aircraft_on_canvas)
        timeline = ttk.Frame(left, padding=(0, 5))
        timeline.grid(row=1, column=0, sticky="ew")
        self.time_scale = ttk.Scale(timeline, from_=0, to=max(self.baseline.makespan_min, 1e-6), variable=self.time_var, command=self._on_time_scale)
        self.time_scale.pack(side="left", fill="x", expand=True)
        ttk.Label(timeline, textvariable=self.time_label_var, width=29).pack(side="right", padx=(8, 0))
        self.gantt = tk.Canvas(left, background="#ffffff", highlightthickness=1, highlightbackground="#cbd5e1", height=210)
        self.gantt.grid(row=2, column=0, sticky="ew")
        self.gantt.bind("<Configure>", self._on_resize)
        self.gantt.configure(yscrollincrement=20)
        self.gantt.bind("<MouseWheel>", lambda e: self.gantt.yview_scroll(-int(e.delta / 120), "units"))

        side = ttk.Frame(content, padding=(10, 0, 0, 0), width=380)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)
        ttk.Label(side, textvariable=self.status_var, wraplength=360, foreground="#334155").grid(row=0, column=0, sticky="ew", pady=(2, 6))
        self.notebook = ttk.Notebook(side)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.settings_tab = ttk.Frame(self.notebook, padding=9)
        self.results_tab = ttk.Frame(self.notebook, padding=9)
        self.aircraft_tab = ttk.Frame(self.notebook, padding=9)
        self.notebook.add(self.settings_tab, text="调度设置")
        self.notebook.add(self.results_tab, text="冲突结果")
        self.notebook.add(self.aircraft_tab, text="飞机状态")
        self._build_settings()
        self._build_results()
        self._build_aircraft()

        log_header = ttk.Frame(side)
        log_header.grid(row=2, column=0, sticky="ew", pady=(7, 0))
        ttk.Checkbutton(log_header, text="展开调度记录", variable=self.log_open_var, command=self._toggle_log).pack(side="left")
        self.export_button = ttk.Button(log_header, text="导出结果", state="disabled", command=self._export)
        self.export_button.pack(side="right")
        self.log_frame = ttk.Frame(side)
        self.log_frame.columnconfigure(0, weight=1)
        self.log = tk.Text(self.log_frame, height=6, width=34, wrap="word", state="disabled", font=("Microsoft YaHei", 9))
        self.log.grid(row=0, column=0, sticky="ew")
        log_scroll = ttk.Scrollbar(self.log_frame, command=self.log.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=log_scroll.set)
        ttk.Label(self, textvariable=self.note_var, padding=(10, 5), wraplength=1300, foreground="#475569").grid(row=2, column=0, sticky="ew")

    def _combo(self, parent, label, variable, values, row, column, command=None):
        box = ttk.Frame(parent)
        box.grid(row=row, column=column, sticky="ew", padx=(0, 6) if column == 0 else (6, 0), pady=(0, 8))
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text=label).grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(box, textvariable=variable, values=values, state="readonly", width=17)
        combo.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        if command:
            combo.bind("<<ComboboxSelected>>", command)
        self._configuration_widgets.append((combo, "readonly"))
        return combo

    def _build_settings(self) -> None:
        tab = self.settings_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)
        fields = ttk.Frame(tab)
        fields.grid(row=0, column=0, sticky="ew")
        fields.columnconfigure(0, weight=1)
        fields.columnconfigure(1, weight=1)
        self._combo(fields, "执行模式", self.mode_var, ("动态调整", "不调整对照"), 0, 0, lambda _e: self._invalidate_result())
        self._combo(fields, "预设情景", self.preset_var, tuple(PRESETS), 0, 1, self._preset_selected)
        self._combo(fields, "飞机", self.aircraft_var, tuple(a.id for a in self.scenario.fleet), 1, 0)
        self._combo(fields, "任务阶段", self.phase_var, tuple(PHASES), 1, 1)
        self._combo(fields, "执行偏差", self.deviation_var, tuple(DEVIATIONS), 2, 0, self._deviation_selected)
        value = ttk.Frame(fields)
        value.grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))
        value.columnconfigure(0, weight=1)
        ttk.Label(value, textvariable=self.value_label).grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(value, textvariable=self.value_var, width=17)
        entry.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        self._configuration_widgets.append((entry, "normal"))
        actions = ttk.Frame(tab)
        actions.grid(row=1, column=0, sticky="ew", pady=(0, 7))
        for text, command in (("加入偏差", self._add_disturbance), ("删除选中", self._remove_disturbance), ("清空", self._clear_disturbances)):
            b = ttk.Button(actions, text=text, command=command)
            b.pack(side="left", padx=(0, 5))
            self._configuration_widgets.append((b, "normal"))
        listing = ttk.Frame(tab)
        listing.grid(row=2, column=0, sticky="nsew")
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(0, weight=1)
        self.event_table = ttk.Treeview(listing, columns=("aircraft", "phase", "deviation"), show="headings", height=5)
        for key, title, width in (("aircraft", "飞机", 46), ("phase", "阶段", 96), ("deviation", "执行偏差", 123)):
            self.event_table.heading(key, text=title)
            self.event_table.column(key, width=width, stretch=True)
        self.event_table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.event_table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.event_table.configure(yscrollcommand=scroll.set)
        ttk.Label(tab, text="速度以计划速度为基准；未加入列表的编辑不生效。", wraplength=330, foreground="#64748b").grid(row=3, column=0, sticky="ew", pady=(7, 4))
        layers = ttk.Frame(tab)
        layers.grid(row=4, column=0, sticky="ew")
        ttk.Checkbutton(layers, text="原方案路径", variable=self.show_baseline_var, command=self._redraw).pack(side="left")
        ttk.Checkbutton(layers, text="预测冲突区域", variable=self.show_conflicts_var, command=self._redraw).pack(side="left", padx=(8, 0))
        buttons = ttk.Frame(tab)
        buttons.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.run_button = ttk.Button(buttons, text="运行实验", command=self._run)
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.reset_button = ttk.Button(buttons, text="回到起点", command=lambda: self._set_time(0.0))
        self.reset_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.progress = ttk.Progressbar(tab, mode="indeterminate")
        self.progress.grid(row=6, column=0, sticky="ew", pady=(8, 0))

    def _build_results(self) -> None:
        tab = self.results_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        metrics = ttk.Frame(tab)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for row, (label, variable) in enumerate(self.metrics_vars.items()):
            ttk.Label(metrics, text=label, width=16).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Label(metrics, textvariable=variable, wraplength=205).grid(row=row, column=1, sticky="w", pady=2)
        self.conflict_table = ttk.Treeview(tab, columns=("time", "aircraft", "action"), show="headings", height=5)
        for key, text, width in (("time", "预测时刻", 70), ("aircraft", "涉及飞机", 95), ("action", "处理状态", 130)):
            self.conflict_table.heading(key, text=text)
            self.conflict_table.column(key, width=width)
        self.conflict_table.grid(row=1, column=0, sticky="nsew")
        self.conflict_table.bind("<<TreeviewSelect>>", self._select_conflict)
        self.conflict_note = tk.StringVar(value="运行后展示预测冲突与采取的措施。")
        ttk.Label(tab, textvariable=self.conflict_note, wraplength=330).grid(row=2, column=0, sticky="ew", pady=(8, 0))

    def _build_aircraft(self) -> None:
        self.aircraft_tab.columnconfigure(0, weight=1)
        self.aircraft_tab.rowconfigure(0, weight=1)
        self.aircraft_table = ttk.Treeview(self.aircraft_tab, columns=("id", "state", "finish"), show="headings", height=13)
        for key, text, width in (("id", "飞机", 52), ("state", "当前状态", 125), ("finish", "完成偏差", 98)):
            self.aircraft_table.heading(key, text=text)
            self.aircraft_table.column(key, width=width)
        self.aircraft_table.grid(row=0, column=0, sticky="nsew")
        self.aircraft_table.bind("<<TreeviewSelect>>", self._select_aircraft)
        ttk.Label(self.aircraft_tab, text="选中飞机可在甲板和时间图中定位。", wraplength=330).grid(row=1, column=0, sticky="ew", pady=(8, 0))

    def _invalidate_result(self) -> None:
        if self._editing:
            return
        self._stop_play()
        self.result = None
        self.play_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.status_var.set("设置已更新，请重新运行实验")
        self.note_var.set("当前只显示基准方案；尚未计算本次设置的执行结果。")
        self.conflict_table.delete(*self.conflict_table.get_children())
        self._conflict_rows.clear()
        for variable in self.metrics_vars.values():
            variable.set("—")
        self._set_time(0.0)

    def _deviation_selected(self, _event=None) -> None:
        speed = DEVIATIONS[self.deviation_var.get()] == "speed"
        self.value_label.set("计划速度（%）" if speed else "偏差大小（秒）")
        self.value_var.set("80" if speed else "30")

    def _add_disturbance(self) -> None:
        from .dynamic import Disturbance

        try:
            value = float(self.value_var.get())
            mode = DEVIATIONS[self.deviation_var.get()]
            kind = PHASES[self.phase_var.get()]
            if not math.isfinite(value) or (mode == "speed" and not 25 <= value <= 120) or (mode != "speed" and not 0 <= value <= 600):
                raise ValueError("时间偏差请设置为 0～600 秒；速度比例请设置为 25%～120%。")
            if self.baseline.movement(self.aircraft_var.get(), kind) is None:
                raise ValueError("该飞机没有所选任务阶段，请更换阶段。")
            event = Disturbance(self.aircraft_var.get(), kind, mode, value / 100 if mode == "speed" else value)
            if any(d.aircraft_id == event.aircraft_id and d.kind == event.kind and d.mode == event.mode for d in self.disturbances):
                raise ValueError("同一飞机、阶段和偏差类型已存在，请先删除旧设置。")
        except ValueError as exc:
            messagebox.showerror("偏差设置", str(exc), parent=self)
            return
        self.disturbances.append(event)
        self.preset_var.set("自定义")
        self._refresh_events()
        self._invalidate_result()

    def _remove_disturbance(self) -> None:
        selected = {int(i) for i in self.event_table.selection()}
        self.disturbances = [d for i, d in enumerate(self.disturbances) if i not in selected]
        self.preset_var.set("自定义")
        self._refresh_events()
        self._invalidate_result()

    def _clear_disturbances(self) -> None:
        self.disturbances.clear()
        self.preset_var.set("自定义")
        self._refresh_events()
        self._invalidate_result()

    def _refresh_events(self) -> None:
        self.event_table.delete(*self.event_table.get_children())
        phase_names = {v: k for k, v in PHASES.items()}
        for i, d in enumerate(self.disturbances):
            description = f"速度 {d.value * 100:g}%" if d.mode == "speed" else f"{'延迟' if d.mode == 'delay' else '提前'} {d.value:g} 秒"
            self.event_table.insert("", "end", iid=str(i), values=(d.aircraft_id, phase_names[d.kind], description))

    def _preset_selected(self, _event=None) -> None:
        self._invalidate_result()
        name = PRESETS[self.preset_var.get()]
        if name == "custom":
            return
        self._start_job("preset", name)

    def _run(self) -> None:
        if not self._busy:
            self._invalidate_result()
            self._start_job("run", (tuple(self.disturbances), self.mode_var.get() == "动态调整"))

    def _start_job(self, kind, payload) -> None:
        if self._busy:
            return
        self._busy = True
        self._cancel = threading.Event()
        cancel = self._cancel
        baseline = self.baseline
        events = self._queue
        self.run_button.configure(text="取消计算", command=self._cancel_job)
        self.status_var.set("正在寻找情景…" if kind == "preset" else "正在计算偏差执行与动态调整…")
        self.progress.start(15)
        for widget, _state in self._configuration_widgets:
            widget.configure(state="disabled")
        self.reset_button.configure(state="disabled")
        self._append_log("寻找可复现的情景。" if kind == "preset" else f"开始实验：{self.mode_var.get()}，{len(self.disturbances)} 条偏差。")
        def worker():
            try:
                from .dynamic import make_preset, run_dynamic_experiment

                kwargs = dict(progress=lambda msg: events.put(("log", msg)), cancel=cancel)
                if kind == "preset":
                    result = make_preset(baseline, payload, **kwargs)
                else:
                    deviations, controlled = payload
                    result = run_dynamic_experiment(baseline, deviations, controlled=controlled, **kwargs)
                events.put((kind, result))
            except Exception as exc:
                events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def _cancel_job(self) -> None:
        self._cancel.set()
        self.status_var.set("正在取消计算…")
        self.run_button.configure(state="disabled")

    def _finish_job(self) -> None:
        self._busy = False
        self.progress.stop()
        self.run_button.configure(text="运行实验", command=self._run, state="normal")
        self.reset_button.configure(state="normal")
        for widget, state in self._configuration_widgets:
            widget.configure(state=state)

    def _poll_queue(self) -> None:
        if self._closed:
            return
        try:
            while True:
                kind, value = self._queue.get_nowait()
                if kind == "log":
                    self._append_log(value)
                elif kind == "preset":
                    self._finish_job()
                    if self._cancel.is_set():
                        self.status_var.set("情景选择已取消")
                        continue
                    self.disturbances = list(value.disturbances)
                    self._refresh_events()
                    self.status_var.set("情景已就绪，请运行实验")
                    self.note_var.set(value.note)
                    self._append_log(value.note)
                elif kind == "run":
                    self._finish_job()
                    self._on_result(value)
                elif kind == "error":
                    self._finish_job()
                    self.status_var.set("本次计算失败")
                    self.note_var.set(value)
                    self._append_log(value)
                    messagebox.showerror("动态规划", value, parent=self)
        except queue.Empty:
            pass
        self._poll_after = self.after(100, self._poll_queue)

    def _on_result(self, result) -> None:
        self.result = result
        self.status_var.set(STATUS_LABELS.get(result.status, result.status))
        self.play_button.configure(state="normal" if result.end_time_min > 0 else "disabled")
        self.next_button.configure(state="normal" if result.events else "disabled")
        self.export_button.configure(state="normal")
        self.time_scale.configure(to=max(result.end_time_min, 1e-6))
        ids = sorted({d.aircraft_id for d in result.disturbances} | {i for c in result.conflicts for i in c.aircraft_ids})
        delta = result.makespan_min - self.baseline.makespan_min
        values = {
            "本次模式": "动态调整" if result.controlled else "不调整对照",
            "累计预测冲突": str(len(result.conflicts)),
            "待解决冲突": str(result.unresolved_count), "受影响飞机": "、".join(ids) or "无",
            "重新调度次数": str(result.replan_count), "额外等待": f"{result.total_wait_min * 60:.1f} 秒",
            "完工时间变化": f"{delta * 60:+.1f} 秒" if result.status == "completed" else "未完成，不作完工比较",
            "最终放飞": f"{result.finished_count}/{sum(a.launch_required for a in self.scenario.fleet)}",
            "预测最小间距": "—" if result.audit.min_clearance_m is None else f"{result.audit.min_clearance_m:.2f} 米",
            "采样校验": "通过" if result.audit.feasible else ("未完成" if result.status in {"blocked", "cancelled"} else "未通过"),
        }
        for label, value in values.items():
            self.metrics_vars[label].set(value)
        self.conflict_table.delete(*self.conflict_table.get_children())
        self._conflict_rows = {}
        for i, conflict in enumerate(result.conflicts):
            self.conflict_table.insert("", "end", iid=str(i), values=(f"{conflict.time_min:.2f} 分", "/".join(conflict.aircraft_ids), "已调整" if conflict.resolved else "未解决"))
            self._conflict_rows[str(i)] = conflict
        self.conflict_note.set("本次未发现预测占用冲突。" if not result.conflicts else "选中记录可定位发现时刻，查看处理原因。")
        self.note_var.set("预测最小间距来自候选方案采样，可能涉及尚未执行的时刻；回放仅到已计算的执行边界。")
        for event in result.events:
            self._append_log(f"[{event.time_min:.3f} 分] {event.message}")
        if result.audit.issues:
            self._append_log("；".join(result.audit.issues[:6]))
        self._set_time(0.0)

    def _toggle_log(self) -> None:
        if self.log_open_var.get():
            self.log_frame.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        else:
            self.log_frame.grid_remove()

    def _append_log(self, message) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", str(message) + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _on_time_scale(self, value) -> None:
        self._set_time(float(value))

    def _set_time(self, value) -> None:
        limit = self.result.end_time_min if self.result is not None else 0.0
        self.time_var.set(min(max(float(value), 0.0), limit))
        self.time_label_var.set(f"仿真时间 {self.time_var.get():.2f} / {limit:.2f} 分钟")
        if not self._closed:
            self._redraw()

    def _toggle_play(self) -> None:
        if self.result is None:
            return
        if self._playing:
            self._stop_play()
        else:
            if self.time_var.get() >= self.result.end_time_min:
                self._set_time(0.0)
            self._playing = True
            self.play_button.configure(text="暂停")
            self._last_tick = time.monotonic()
            self._play_tick()

    def _play_tick(self) -> None:
        if not self._playing or self._closed or self.result is None:
            return
        now = time.monotonic()
        elapsed = min(now - self._last_tick, 0.5)
        self._last_tick = now
        self._set_time(self.time_var.get() + elapsed * float(self.speed_var.get().rstrip("×")) / 60)
        if self.time_var.get() >= self.result.end_time_min:
            self._stop_play()
        else:
            self._play_after = self.after(100, self._play_tick)

    def _stop_play(self) -> None:
        self._playing = False
        self.play_button.configure(text="播放")
        if self._play_after:
            self.after_cancel(self._play_after)
            self._play_after = None

    def _next_event(self) -> None:
        if self.result is None:
            return
        self._stop_play()
        times = sorted({e.time_min for e in self.result.events} | {c.detected_at_min for c in self.result.conflicts} | {c.time_min for c in self.result.conflicts})
        self._set_time(next((t for t in times if t > self.time_var.get() + 1e-6), self.result.end_time_min))

    def _on_resize(self, _event=None) -> None:
        if self._resize_after:
            self.after_cancel(self._resize_after)
        self._resize_after = self.after(100, self._redraw)

    def _redraw(self) -> None:
        if self._closed:
            return
        self._resize_after = None
        self._draw_map()
        self._draw_gantt()

    def _draw_map(self) -> None:
        from .gui import _polygon_coords, projection_for, render_aircraft_rgba, ImageTk
        from .concurrency import MoveTrack

        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        projection = projection_for(self.scenario, width, height, margin=24)
        self.projection = projection
        canvas.create_polygon(_polygon_coords(deck_polygon(self.scenario), projection), fill="#edf2f7", outline="#334155", width=1)
        island = island_polygon(self.scenario)
        canvas.create_polygon(_polygon_coords(island, projection), fill="#475569", outline="#334155")
        canvas.create_text(projection.px(island.centroid.x), projection.py(island.centroid.y), text="舰岛", fill="#ffffff", font=("Microsoft YaHei", 8))
        for slot in self.scenario.slots:
            canvas.create_polygon(_polygon_coords(slot_envelope(slot), projection), fill="", outline="#94a3b8", dash=(3, 3))
            canvas.create_text(projection.px(slot.pose.x), projection.py(slot.pose.y), text=slot.id, fill="#64748b", font=("Segoe UI", 8))
        for runway in self.scenario.runways:
            x, y = projection.px(runway.entry_pose.x), projection.py(runway.entry_pose.y)
            canvas.create_oval(x-3, y-3, x+3, y+3, fill="#334155", outline="")
            canvas.create_text(x+4, y+8, text=runway.id, anchor="w", fill="#334155", font=("Segoe UI", 8))
        if self.show_baseline_var.get():
            for movement in self.baseline.movements.values():
                if self._selected_ids and movement.aircraft_id not in self._selected_ids:
                    continue
                self._draw_path(movement, projection, fill="#94a3b8", dash=(4, 4), width=1)
        t = self.time_var.get()
        plan = self.result.plan if self.result is not None else self.baseline
        if self.result is not None:
            committed = self.result.status == "completed"
            future_routes = self._future_route_candidates(t)
            for movement in future_routes:
                color = "#15803d" if committed else "#b45309"
                options = dict(fill=color, width=2, tags=("future-route", f"future:{movement.aircraft_id}"))
                if not committed:
                    options["dash"] = (5, 3)
                self._draw_path(movement, projection, **options)
            if future_routes:
                phase_names = {v: k for k, v in PHASES.items()}
                summary = ("下一段：" if committed else "候选未提交：") + "；".join(
                    f"{m.aircraft_id} {phase_names.get(m.kind, m.kind)}" for m in future_routes
                )
                canvas.create_text(12, 32, text=summary, anchor="nw", fill="#15803d" if committed else "#b45309",
                                   font=("Microsoft YaHei", 8), width=max(100, width-24), tags=("future-label",))
            for movement in plan.movements.values():
                if self._selected_ids and movement.aircraft_id not in self._selected_ids:
                    continue
                if movement.end_min < t:
                    self._draw_path(movement, projection, fill="#2563eb", width=2)
                elif movement.start_min <= t:
                    track = MoveTrack(movement.aircraft_id, movement.kind, movement.poses, movement.length_m, movement.start_min, movement.end_min)
                    current = track.pose_at(t)
                    target = max(0, min(1, (t-movement.start_min) / max(movement.duration_min, 1e-9))) * movement.length_m
                    index = next((i for i, distance in enumerate(track._distances) if distance >= target), len(movement.poses)-1)
                    remainder_color = "#15803d" if committed else "#b45309"
                    for poses, color in ((movement.poses[:index]+(current,), "#2563eb"), ((current,)+movement.poses[index:], remainder_color)):
                        coords = [value for p in poses for value in (projection.px(p.x), projection.py(p.y))]
                        if len(coords) >= 4:
                            options = dict(fill=color, width=2.2)
                            if not committed and color == remainder_color:
                                options["dash"] = (5, 3)
                            canvas.create_line(coords, **options)
            if self.show_conflicts_var.get():
                visible = [c for c in self.result.conflicts if c.detected_at_min <= t + 1e-6 and c.end_min >= t - 1e-6]
                for conflict in visible:
                    if conflict.x is None or conflict.y is None:
                        continue
                    x, y = projection.px(conflict.x), projection.py(conflict.y)
                    radius = max(12, 7 * projection.scale)
                    canvas.create_oval(x-radius, y-radius, x+radius, y+radius, outline="#dc2626", dash=(3, 3), width=2)
                    canvas.create_text(x, y-radius-9, text="预测占用冲突", fill="#b91c1c", font=("Microsoft YaHei", 8))
            frame = self.result.frame_at(t)
        else:
            frame = self._baseline_simulator.frame_at(0.0)
        self._current_frame = frame
        for aircraft_id, item in frame.aircraft.items():
            if item.x is None or item.y is None:
                continue
            pose = Pose(item.x, item.y, item.heading_deg or 0)
            aircraft_type = self.scenario.aircraft_types[self.scenario.type_name_for(aircraft_id)]
            occupant = self.scenario.deck_by_id.get(aircraft_id)
            form = occupant.wings if occupant else form_for_state(item.state)
            color = "#b45309" if aircraft_id in self._selected_ids else "#2563a5"
            canvas.create_polygon(_polygon_coords(aircraft_polygon(aircraft_type, pose, form=form), projection), fill="", outline=color, width=2 if aircraft_id in self._selected_ids else 1, tags=("aircraft", f"aircraft:{aircraft_id}"))
            key = (aircraft_type.name, form, round(pose.heading_deg / 5) % 72, round(projection.scale, 2))
            if key not in self._image_cache:
                rgba = render_aircraft_rgba(aircraft_type.name, pose.heading_deg, projection.scale, aircraft_type, form=form)
                self._image_cache[key] = ImageTk.PhotoImage(rgba, master=self) if rgba is not None and ImageTk is not None else None
            image = self._image_cache[key]
            x, y = projection.px(item.x), projection.py(item.y)
            if image is not None:
                canvas.create_image(x, y, image=image, tags=("aircraft", f"aircraft:{aircraft_id}"))
            canvas.create_text(x + 8, y - 12, text=aircraft_id, anchor="w", fill=color, font=("Segoe UI", 8, "bold"), tags=("aircraft", f"aircraft:{aircraft_id}"))
            if self.result is not None and item.state in {"parked", "runway"} and aircraft_id in self.baseline.schedule.schedules:
                base_row = self.baseline.schedule.schedules[aircraft_id]
                actual_row = self.result.plan.schedule.schedules[aircraft_id]
                delayed = any(a is not None and b is not None and a <= t < b for a, b in (
                    (getattr(base_row, key), getattr(actual_row, key)) for key in ("relocation_start_min", "launch_move_start_min", "launch_start_min")
                ))
                if delayed:
                    canvas.create_text(x, y+17, text="等待放行", fill="#b45309", font=("Microsoft YaHei", 8))
            if item.state == "relocating" and self.scenario.tow_collision_radius_m > 0:
                tow = tow_polygon(aircraft_type, pose, self.scenario.tow_collision_radius_m, self.scenario.tow_collision_shape)
                canvas.create_polygon(_polygon_coords(tow, projection), fill="#facc15", outline="#a16207")
        legend = "灰虚线：原方案　蓝：已执行　绿：当前/下一段路线　红：预测冲突"
        if self.result is not None and self.result.status != "completed":
            legend = "灰虚线：原方案　蓝：已执行　橙虚线：候选未提交　红：预测冲突"
        canvas.create_text(12, 12, text=legend, anchor="nw", fill="#64748b", font=("Microsoft YaHei", 8))
        if self.result is None:
            canvas.create_text(width/2, 45, text="等待运行本次实验", fill="#64748b", font=("Microsoft YaHei", 10))
        self._update_aircraft_table(frame)

    def _draw_path(self, movement, projection, **options):
        coords = [value for p in movement.poses for value in (projection.px(p.x), projection.py(p.y))]
        if len(coords) >= 4:
            self.canvas.create_line(coords, **options)

    def _future_route_candidates(self, time_min):
        """Show one next segment per selection, or the next relevant event."""
        if self.result is None:
            return ()
        future = sorted((m for m in self.result.plan.movements.values() if m.start_min > time_min + 1e-8),
                        key=lambda m: (m.start_min, m.aircraft_id, m.kind))
        if not future:
            return ()
        ids = set(self._selected_ids)
        if not ids:
            available = {m.aircraft_id for m in future}
            next_event = next((e for e in sorted(self.result.events, key=lambda e: e.time_min)
                               if e.time_min > time_min + 1e-8 and set(e.aircraft_ids) & available), None)
            ids = set(next_event.aircraft_ids) & available if next_event else {future[0].aircraft_id}
        selected = {}
        for movement in future:
            if movement.aircraft_id in ids:
                selected.setdefault(movement.aircraft_id, movement)
        routes = tuple(selected.values())
        return routes if self._selected_ids else routes[:3]

    def _draw_gantt(self) -> None:
        self.gantt.delete("all")
        width = max(self.gantt.winfo_width(), 200)
        left, top, row_height = 84, 30, 29
        limit = max(self.baseline.makespan_min, self.result.makespan_min if self.result else 0, 1e-6)
        scale = (width - left - 18) / limit
        self.gantt.create_text(10, 10, anchor="w", text="上：基准方案　下：本次实验　橙色：开始时间顺延（分钟）", fill="#475569", font=("Microsoft YaHei", 8))
        for n in range(6):
            tick = limit * n / 5
            x = left + tick * scale
            self.gantt.create_text(x, 23, text=f"{tick:.0f}", fill="#64748b", font=("Segoe UI", 7))
            self.gantt.create_line(x, top, x, top + row_height * len(self.scenario.fleet), fill="#e2e8f0")
        for index, aircraft in enumerate(self.scenario.fleet):
            y = top + index * row_height
            self.gantt.create_text(8, y + 12, anchor="w", text=aircraft.id, fill="#b45309" if aircraft.id in self._selected_ids else "#334155", font=("Segoe UI", 8))
            for offset, plan in ((1, self.baseline), (13, self.result.plan if self.result else None)):
                if plan is None:
                    continue
                row = plan.schedule.schedules[aircraft.id]
                intervals = [(row.recovery_start_min, row.recovery_end_min, "#60a5fa")]
                intervals += [(row.task_starts[k], row.task_ends[k], TASK_COLORS.get(k, "#a78bfa")) for k in row.task_starts]
                intervals += [(row.relocation_start_min, row.relocation_end_min, "#0891b2"), (row.launch_move_start_min, row.launch_move_end_min, "#16a34a"), (row.launch_start_min, row.launch_end_min, "#334155")]
                for start, end, color in intervals:
                    if start is None or end is None or end <= start:
                        continue
                    if offset == 13 and self.result.status != "completed":
                        end = min(end, self.result.end_time_min)
                        if end <= start:
                            continue
                    self.gantt.create_rectangle(left+start*scale, y+offset, max(left+start*scale+1, left+end*scale), y+offset+8, fill=color, outline="")
            if self.result is not None:
                base = self.baseline.schedule.schedules[aircraft.id]
                actual = self.result.plan.schedule.schedules[aircraft.id]
                for key in ("recovery_start_min", "relocation_start_min", "launch_move_start_min"):
                    a, b = getattr(base, key), getattr(actual, key)
                    if a is not None and b is not None and b > a + 1e-6:
                        end = min(b, self.result.end_time_min)
                        if end > a:
                            self.gantt.create_rectangle(left+a*scale, y+23, left+end*scale, y+26, fill="#d97706", outline="")
        cursor = left + self.time_var.get() * scale
        self.gantt.create_line(cursor, top-4, cursor, top+len(self.scenario.fleet)*row_height, fill="#dc2626", width=1.4)
        self.gantt.configure(scrollregion=(0, 0, width, top + row_height * len(self.scenario.fleet) + 8))

    def _update_aircraft_table(self, frame) -> None:
        for aircraft_id, item in frame.aircraft.items():
            delta = "—"
            if self.result is not None and aircraft_id in self.baseline.schedule.schedules:
                if self.result.status == "completed":
                    delta = f"{(self.result.plan.schedule.schedules[aircraft_id].finish_min-self.baseline.schedule.schedules[aircraft_id].finish_min)*60:+.1f} 秒"
                else:
                    delta = "未完成"
            values = (aircraft_id, state_label(item.state), delta)
            if self.aircraft_table.exists(aircraft_id):
                self.aircraft_table.item(aircraft_id, values=values)
            else:
                self.aircraft_table.insert("", "end", iid=aircraft_id, values=values)

    def _select_conflict(self, _event=None) -> None:
        selection = self.conflict_table.selection()
        if not selection:
            return
        conflict = self._conflict_rows.get(selection[0])
        if conflict:
            self._selected_ids = set(conflict.aircraft_ids)
            self.conflict_note.set(conflict.action or "未找到可执行的调整措施。")
            self._stop_play()
            self._set_time(conflict.detected_at_min)

    def _select_aircraft(self, _event=None) -> None:
        selected = set(self.aircraft_table.selection())
        if selected != self._selected_ids:
            self._selected_ids = selected
            self._redraw()

    def _select_aircraft_on_canvas(self, event) -> None:
        closest = self.canvas.find_closest(event.x, event.y)
        tags = self.canvas.gettags(closest) if closest else ()
        aircraft_id = next((tag.split(":", 1)[1] for tag in tags if tag.startswith("aircraft:")), None)
        if aircraft_id:
            self._selected_ids = {aircraft_id}
            self.aircraft_table.selection_set(aircraft_id)
            self.notebook.select(self.aircraft_tab)
            self._redraw()

    def _export(self) -> None:
        if self.result is None:
            return
        from .dynamic import export_dynamic_result

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        selected = filedialog.askdirectory(parent=self, title="选择动态实验结果目录", initialdir=str(OUTPUT_ROOT))
        if not selected:
            return
        try:
            target = Path(selected) / time.strftime("experiment-%Y%m%d-%H%M%S")
            paths = export_dynamic_result(self.result, target)
            self.note_var.set(f"本次结果已导出：{target}")
            self._append_log(f"已导出 {len(paths)} 个文件：{target}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc), parent=self)

    def _close(self) -> None:
        if self._closed:
            return
        self._stop_play()
        self._cancel.set()
        self._closed = True
        for after_id in (self._poll_after, self._resize_after):
            if after_id:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
        if self._on_close_callback:
            self._on_close_callback()
        self.destroy()
