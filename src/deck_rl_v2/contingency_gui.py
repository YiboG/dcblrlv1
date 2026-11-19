"""Pause a unified-input replay and send its state to the layout recommender."""

from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime


OBJECTIVES = {
    "优先减少布列改动": ["min_changes", "min_makespan", "min_transport"],
    "优先缩短完成时间": ["min_makespan", "min_changes", "min_transport"],
    "优先减少调运距离": ["min_transport", "min_changes", "min_makespan"],
}


class ReplayContingencyDialog(tk.Toplevel):
    """Keep an immutable replay reference; all Tk updates stay on its thread."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.report = app.report
        self.time_min = float(app.time_var.get())
        self.events = queue.Queue()
        self.busy = False
        self.closed = False
        self.poll_after = None
        self.title(f"回放特情处置 · {self.time_min:.2f} 分钟")
        self.geometry("1000x750")
        self.minsize(820, 600)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.transient(app.root)
        source = self.report.scenario.metadata["layout_input"]["source_payload"]
        base = source["baseData"]
        self.resources = [*base.get("fixres", []), *base.get("moveres", [])]
        self.sites = base["cursite"]
        self.objective_var = tk.StringVar(value=next(iter(OBJECTIVES)))
        root = Path(__file__).resolve().parents[2]
        destination = root / ".bawooha-docs/特情处置/exports" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.directory_var = tk.StringVar(value=str(destination))
        self.status_var = tk.StringVar(value="已暂停回放，请选择本次任务停用的资源和执行位。")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)
        ttk.Label(self, text=f"当前回放 {self.time_min:.3f} 分钟 · {self.report.scenario.name}",
                  font=("Microsoft YaHei UI", 12, "bold")).grid(row=0, column=0, sticky="w", padx=14, pady=(14, 5))
        ttk.Label(self, text="导出当前轮廓、位置、任务进度与资源关系；推荐方案保留既定放飞顺序。按 Ctrl 可多选。",
                  wraplength=940).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 10))
        selections = ttk.Frame(self)
        selections.grid(row=2, column=0, sticky="nsew", padx=14)
        selections.columnconfigure(0, weight=1)
        selections.columnconfigure(1, weight=1)
        self.resource_list = self._list(selections, 0, "本次不可用资源实例")
        self.site_list = self._list(selections, 1, "本次不可用执行位")
        for index, resource in enumerate(self.resources):
            self.resource_list.insert("end", f"{resource['id']} · {resource.get('type', '')} · {resource.get('sname', resource.get('name', ''))}")
            if str(resource["id"]) in {str(v) for v in source.get("unAaliResID", [])}:
                self.resource_list.selection_set(index)
        for index, site in enumerate(self.sites):
            self.site_list.insert("end", f"{site['ssitesID']} · {site.get('name', '')}")
            if str(site["ssitesID"]) in {str(v) for v in source.get("unAaliSiteID", [])}:
                self.site_list.selection_set(index)
        options = ttk.Frame(self, padding=(14, 10))
        options.grid(row=3, column=0, sticky="ew")
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="优化目标").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Combobox(options, textvariable=self.objective_var, state="readonly", values=list(OBJECTIVES), width=30).grid(row=0, column=1, sticky="w")
        ttk.Label(options, text="输出目录").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(options, textvariable=self.directory_var).grid(row=1, column=1, sticky="ew", pady=(10, 0))
        ttk.Button(options, text="选择…", command=self._choose_directory).grid(row=1, column=2, padx=(8, 0), pady=(10, 0))
        result = ttk.LabelFrame(self, text="处置结果", padding=8)
        result.grid(row=4, column=0, sticky="nsew", padx=14, pady=(0, 10))
        result.rowconfigure(0, weight=1)
        result.columnconfigure(0, weight=1)
        self.details = tk.Text(result, wrap="word", height=10, state="disabled", font=("Microsoft YaHei UI", 10))
        self.details.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(result, orient="vertical", command=self.details.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.details.configure(yscrollcommand=scroll.set)
        actions = ttk.Frame(self, padding=(14, 0, 14, 12))
        actions.grid(row=5, column=0, sticky="ew")
        self.export_button = ttk.Button(actions, text="导出当前输入", command=self._export_input)
        self.export_button.pack(side="left")
        self.recommend_button = ttk.Button(actions, text="推荐新布列并导出", command=self._recommend)
        self.recommend_button.pack(side="left", padx=8)
        ttk.Button(actions, text="关闭", command=self._close).pack(side="right")
        ttk.Label(self, textvariable=self.status_var, wraplength=940).grid(row=6, column=0, sticky="w", padx=14, pady=(0, 12))
        self._poll()

    @staticmethod
    def _list(parent, column, title):
        frame = ttk.LabelFrame(parent, text=title, padding=6)
        frame.grid(row=0, column=column, sticky="nsew", padx=(0, 6) if column == 0 else (6, 0))
        frame.columnconfigure(0, weight=1)
        box = tk.Listbox(frame, selectmode="extended", exportselection=False, height=10,
                         font=("Microsoft YaHei UI", 10))
        box.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=box.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        box.configure(yscrollcommand=scroll.set)
        return box

    def _choose_directory(self):
        chosen = filedialog.askdirectory(parent=self, title="选择特情处置输出目录")
        if chosen:
            self.directory_var.set(chosen)

    def _payload(self):
        from .layout_contingency import build_contingency_input

        return build_contingency_input(
            self.report, self.time_min,
            unavailable_resources=[self.resources[i]["id"] for i in self.resource_list.curselection()],
            unavailable_sites=[self.sites[i]["ssitesID"] for i in self.site_list.curselection()],
            objectives=OBJECTIVES[self.objective_var.get()],
        )

    def _export_input(self):
        try:
            payload = self._payload()
            directory = self._directory()
            path = directory / "layout-input.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            self.status_var.set(f"已导出当前输入：{path}")
            self.app._append_log(f"回放特情输入已导出：{path}", "phase")
        except Exception as exc:
            messagebox.showerror("特情输入导出失败", str(exc), parent=self)

    def _directory(self):
        if not self.directory_var.get().strip():
            raise ValueError("请选择输出目录")
        directory = Path(self.directory_var.get()).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _recommend(self):
        if self.busy:
            return
        try:
            payload = self._payload()
            directory = self._directory()
            limit = float(self.app.time_limit_var.get())
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("求解预算必须大于零")
        except Exception as exc:
            messagebox.showerror("特情输入无效", str(exc), parent=self)
            return
        self.busy = True
        self.export_button.configure(state="disabled")
        self.recommend_button.configure(state="disabled")
        self.status_var.set("正在生成并检查推荐布列…")
        def work():
            try:
                from .layout_contingency import recommend_layout
                result = recommend_layout(payload, time_limit_seconds=limit, baseline_report=self.report,
                                          progress=lambda value: self.events.put(("log", str(value))))
                paths = result.write(directory)
                self.events.put(("done", result, paths))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def _show(self, text):
        self.details.configure(state="normal")
        self.details.insert("end", text + "\n")
        self.details.see("end")
        self.details.configure(state="disabled")

    def _poll(self):
        if self.closed:
            return
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "log":
                    self._show(event[1])
                elif event[0] == "done":
                    result, paths = event[1:]
                    output = result.output
                    if output.get("status") == "BASELINE_UNCHANGED":
                        title, status = "无故障对照通过，沿用原回放计划。", "无故障对照已导出"
                    elif result.feasible:
                        title, status = "已生成推荐布列", "推荐已导出"
                    else:
                        title, status = "未找到满足约束的推荐布列", "未找到方案，诊断已导出"
                    self._show("\n" + title)
                    self._show(json.dumps({key: value for key, value in output.items()
                                           if key in {"status", "reason", "diagnostics", "metrics", "executionCertified", "warnings"}},
                                          ensure_ascii=False, indent=2))
                    recommendation = output.get("recommendation", {})
                    values = recommendation.get("objectiveValues", {})
                    if values:
                        self._show(f"变更飞机 {values.get('min_changes', '—')} 架；预计完成 {values.get('min_makespan', 0):.2f} 分钟；调运距离 {values.get('min_transport', 0):.1f} 米。")
                    if not output.get("executionCertified", False):
                        self._show("执行尚未认证：车辆空驶、接驳、脱离和连续车辆间距需要后续检查。")
                    if recommendation.get("checks"):
                        self._show("检查结果：" + json.dumps(recommendation["checks"], ensure_ascii=False))
                    planned = output.get("planningInput", {}).get("jzjTasks", [])
                    if any(aircraft.get("jzjJobs") for aircraft in planned):
                        self._show("\n待调度工序的新执行位与时间（分钟）：")
                        for aircraft in planned:
                            for job in aircraft.get("jzjJobs", []):
                                resources = "、".join(map(str, job.get("resourceIDs", []))) or "无"
                                self._show(f"{aircraft['jzjID']} · {job.get('taskType', job['taskID'])} → {job['ssitesID']}；资源 {resources}；{job['startMin']:.2f}–{job['endMin']:.2f}")
                    self._show("输出文件：\n" + "\n".join(f"{key}：{path}" for key, path in paths.items()))
                    self._show("原回放保留在当前时刻；推荐方案的执行认证状态请查看上述检查结果。")
                    self.status_var.set(status)
                    self.app._append_log(f"回放 {self.time_min:.3f} 分钟特情处置：{output.get('status', '')}；{self.directory_var.get()}", "phase")
                    self._finished()
                elif event[0] == "error":
                    self._show("失败：" + event[1])
                    self.status_var.set("处置失败")
                    self._finished()
        except queue.Empty:
            pass
        self.poll_after = self.after(100, self._poll)

    def _finished(self):
        self.busy = False
        self.export_button.configure(state="normal")
        self.recommend_button.configure(state="normal")

    def _close(self):
        self.closed = True
        if self.poll_after is not None:
            self.after_cancel(self.poll_after)
        self.app.replay_contingency_dialog = None
        self.destroy()
