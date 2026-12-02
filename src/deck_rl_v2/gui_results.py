"""Read-only desktop presentation of the saved BaseData benchmark evidence."""
from __future__ import annotations

import json
import hashlib
import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def layout_sources(root: Path) -> list[Path]:
    folder = root / ".bawooha-docs/系统院输入输出"
    default = folder / "layout_input.json"
    # The 4ac named copy is an independent export of the default input. Avoid
    # showing the same task twice while keeping the default entry stable.
    return ([default] if default.exists() else []) + sorted(
        path for path in folder.glob("layout_input_*ac.json")
        if path.name != "layout_input_4ac.json")


def result_paths(root: Path, count: int) -> tuple[Path, Path]:
    matches = [entry["input_path"] for entry in current_batches(root) if entry["count"] == count]
    source = matches[0] if len(matches) == 1 else root / ".bawooha-docs/系统院输入输出/layout_input.json"
    return source, root / f".bawooha-docs/experiments/basedata29-routes/artifacts/runs/stable/v2_{count}ac"


def has_results(root: Path) -> bool:
    return bool(layout_sources(root)) or (root / ".bawooha-docs/basedata29任务/input_4ac.json").exists()


def current_batches(root: Path) -> list[dict]:
    """Describe actual batches in the current JSON, never historical task files."""
    entries = []
    for source in layout_sources(root):
        payload = read_json(source, {})
        for index, batch in enumerate(payload.get("batches", [])):
            batch_id = str(batch.get("batchID", batch.get("id", index)))
            layouts = batch.get("layouts", [])
            initial = [item for item in layouts if item.get("init") is True]
            layout = layouts[0] if len(layouts) == 1 else initial[0] if len(initial) == 1 else None
            count = len(layout.get("aircrafts", [])) if layout else 0
            name = batch.get("name") or (layout or {}).get("name") or batch_id
            entries.append({"batch_id": batch_id, "name": str(name), "count": count,
                            "input_path": source, "label": f"{name} [{source.name}]",
                            "batch": batch, "layout": layout})
    return entries


def current_batch_for_count(root: Path, count: int):
    matches = [item["batch_id"] for item in current_batches(root) if item["count"] == count]
    return matches[0] if len(matches) == 1 else None


def saved_attempt(root: Path, count: int) -> dict:
    input_path, run_dir = result_paths(root, count)
    attempt = read_json(run_dir / "attempt.json", {})
    if not attempt:
        return attempt
    # Saved curves belong to their saved geometry, not to a newly edited
    # current input. Retain the evidence but do not offer it as a current pass.
    import yaml
    scene_path = run_dir / 'execution_scenario.yaml'
    saved = {}
    if scene_path.exists():
        saved = (yaml.safe_load(scene_path.read_text(encoding='utf-8-sig')) or {}).get('metadata', {}).get('layout_input', {})
    current_hash = hashlib.sha256(input_path.read_bytes()).hexdigest() if input_path.exists() else None
    selection = next((item for item in current_batches(root) if item['batch_id'] == current_batch_for_count(root, count)), {})
    if (not current_hash or saved.get('source_sha256') != current_hash
            or saved.get('batch_id') != selection.get('batch_id')
            or saved.get('layout_id') != (selection.get('layout') or {}).get('layoutID')):
        attempt = {**attempt, 'input_changed': True,
                   'historical_geometric_plan_feasible': attempt.get('geometric_plan_feasible', False),
                   'geometric_plan_feasible': False, 'full_basedata_execution_passed': False,
                   'status': 'STALE_INPUT'}
    return attempt


def v2_status(attempt: dict) -> str:
    if not attempt:
        return "尚无运行记录"
    if attempt.get('input_changed'):
        return "历史运行记录\n待用统一输入重新验证"
    if attempt.get("full_basedata_execution_passed"):
        return "完整资源执行通过"
    if attempt.get("geometric_plan_feasible"):
        return f"飞机流程通过 · {attempt.get('makespan_min', 0):.2f} 分钟\n固定资源通过；车辆未完成"
    if attempt.get("allocation_solver") == "two-phase-support-capacity-bound":
        matched = re.search(r'only (\d+) resource-compatible', ' '.join(attempt.get('notes', [])))
        return "当前模型不可行\n" + (f"仅 {matched[1]} 个兼容保障位" if matched else "兼容保障位不足")
    return "未完成 · 回收路径受阻" if attempt.get("failure") else "未完成 · " + str(attempt.get("allocation_status", attempt.get("status", "未知")))


class BaseDataResultsPanel(ttk.Frame):
    def __init__(self, parent, app, root: Path):
        super().__init__(parent, padding=14)
        self.app, self.project_root = app, root
        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)
        ttk.Label(self, text="统一输入任务配置 / 历史技术路线结果", font=("Microsoft YaHei UI", 17, "bold"), foreground="#0f172a").grid(row=0, column=0, sticky="w")
        ttk.Label(self, text="4 / 10 / 15 机各读取独立 JSON 及其嵌入 BaseData；下列矩阵为已保存运行证据，按输入哈希校验", foreground="#475569").grid(row=1, column=0, sticky="w", pady=(4, 10))
        self.banner_var = tk.StringVar()
        banner = tk.Label(self, textvariable=self.banner_var, anchor="w", justify="left", background="#fff7ed", foreground="#9a3412", padx=12, pady=10, font=("Microsoft YaHei UI", 10))
        banner.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.matrix = ttk.Treeview(self, columns=("route", "4", "10", "15"), show="headings", height=3, style="BaseResults.Treeview")
        app.style.configure("BaseResults.Treeview", rowheight=54)
        for key, title, width in (("route", "技术路线", 230), ("4", "4 机", 330), ("10", "10 机", 300), ("15", "15 机", 300)):
            self.matrix.heading(key, text=title)
            self.matrix.column(key, width=width, minwidth=180, stretch=True, anchor="w")
        self.matrix.grid(row=3, column=0, sticky="ew")
        actions = ttk.Frame(self)
        actions.grid(row=4, column=0, sticky="ew", pady=12)
        ttk.Label(actions, text="查看任务：").pack(side="left")
        self.batch_entries = current_batches(root)
        self.count_var = tk.StringVar(value=self.batch_entries[0]["label"] if self.batch_entries else "当前输入无批次")
        self.count_box = ttk.Combobox(actions, state="readonly", values=[item["label"] for item in self.batch_entries], textvariable=self.count_var, width=33)
        self.count_box.pack(side="left", padx=(0, 8))
        self.count_box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_detail())
        ttk.Button(actions, text="预览此批次与资源", command=lambda: app._select_basedata_input(self.count(), self.batch_id())).pack(side="left", padx=4)
        self.replay_button = ttk.Button(actions, text="加载已保存 4 机回放", command=lambda: app._load_saved_basedata(4))
        self.replay_button.pack(side="left", padx=4)
        ttk.Button(actions, text="刷新结果", command=self.refresh).pack(side="left", padx=4)
        self.input_summary = tk.StringVar()
        ttk.Label(actions, textvariable=self.input_summary, foreground="#475569").pack(side="right")
        detail = ttk.Panedwindow(self, orient="horizontal")
        detail.grid(row=5, column=0, sticky="nsew")
        notebook = ttk.Notebook(detail)
        detail.add(notebook, weight=3)
        self.tasks_tab = ttk.Frame(notebook, padding=6)
        self.resources_tab = ttk.Frame(notebook, padding=6)
        notebook.add(self.tasks_tab, text="作业名称 / 先后 / 所需资源")
        notebook.add(self.resources_tab, text="保障资源 / 初始位置 / 覆盖阵位")
        self.tasks = self._tree(self.tasks_tab, (("plane", "飞机", 70), ("id", "工序", 65), ("name", "BaseData 作业名称", 155), ("duration", "分钟", 65), ("pre", "前置工序", 170), ("res", "所需资源", 100)))
        self.resources = self._tree(self.resources_tab, (("id", "资源编号", 90), ("type", "类型", 80), ("name", "资源名称", 220), ("sites", "覆盖位 / 初始位置", 270)))
        diag = ttk.LabelFrame(detail, text="当前任务的结果说明", padding=10)
        detail.add(diag, weight=2)
        diag.columnconfigure(0, weight=1)
        diag.rowconfigure(0, weight=1)
        self.diagnostics = tk.Text(diag, width=49, height=18, wrap="word", font=("Microsoft YaHei UI", 10), background="#f8fafc", relief="flat")
        self.diagnostics.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(diag, orient="vertical", command=self.diagnostics.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.diagnostics.configure(yscrollcommand=scroll.set)
        self.refresh()

    @staticmethod
    def _tree(parent, columns):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        tree = ttk.Treeview(parent, columns=tuple(c[0] for c in columns), show="headings", height=16)
        for key, title, width in columns:
            tree.heading(key, text=title)
            tree.column(key, width=width, minwidth=60, anchor="w")
        tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=scroll.set)
        xscroll = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
        xscroll.grid(row=1, column=0, sticky="ew")
        tree.configure(xscrollcommand=xscroll.set)
        return tree

    def count(self):
        return next((item["count"] for item in self.batch_entries if item["label"] == self.count_var.get()), 0)

    def batch_id(self):
        return next((item["batch_id"] for item in self.batch_entries if item["label"] == self.count_var.get()), None)

    def refresh(self):
        selected = self.batch_id()
        self.batch_entries = current_batches(self.project_root)
        self.count_box.configure(values=[item["label"] for item in self.batch_entries])
        if self.batch_entries:
            self.count_var.set(next((item["label"] for item in self.batch_entries if item["batch_id"] == selected), self.batch_entries[0]["label"]))
        self.matrix.delete(*self.matrix.get_children())
        v1 = read_json(self.project_root / '.bawooha-docs/experiments/basedata29-v1/artifacts/runs/route_matrix.json', [])
        for label, methods in (("V1 规则 / 搜索", ("rules", "beam")), ("V1 H-GAT + 搜索", ("hgat", "hgat_beam"))):
            values = []
            for count in (4, 10, 15):
                runs = [r for r in v1 if r.get('aircraft') == count and r.get('method') in methods]
                values.append("历史通过 · 新输入待验" if any(r.get('fully_validated') for r in runs) else "历史未完成 · 回收路径受阻" if runs else "尚无运行记录")
            self.matrix.insert("", "end", values=(label, *values))
        self.matrix.insert("", "end", values=("V2 有限阵位 / 两阶段", *(v2_status(saved_attempt(self.project_root, n)) for n in (4, 10, 15))))
        four = saved_attempt(self.project_root, 4)
        self.banner_var.set(
            "4 机：飞机重放 / 间距 / 固定资源作业已通过。三辆牵引车的独立空驶与调配尚未认证，完整资源执行未通过。"
            if four.get('geometric_plan_feasible') and four.get('basedata_audit', {}).get('jobs', {}).get('status') == 'PASS'
            else "当前任务与资源来自统一 JSON。矩阵展示历史运行证据；与当前文件哈希不一致的记录不作为当前任务通过结果。"
        )
        self.replay_button.configure(state="normal" if four.get('geometric_plan_feasible') else "disabled")
        self.refresh_detail()

    def refresh_detail(self):
        count = self.count()
        input_path = result_paths(self.project_root, count)[0]
        payload = read_json(input_path, {})
        self.tasks.delete(*self.tasks.get_children())
        self.resources.delete(*self.resources.get_children())
        entry = next((item for item in self.batch_entries if item['batch_id'] == self.batch_id()), {})
        layout = entry.get('layout') or {}
        craft = layout.get('aircrafts', [])
        base = payload.get('baseData', {})
        jobs_by_id = {str(job['id']): job for job in base.get('job', [])}
        jobs = sum(len(a.get('tasks', [])) for a in craft)
        self.input_summary.set(f"{len(craft)} 架飞机 · {jobs} 个作业实例 · {len(base.get('cursite', []))} 阵位")
        for aircraft in craft:
            for task in aircraft.get('tasks', []):
                job_id = str(task.get('jobID', ''))
                definition = jobs_by_id.get(job_id, {})
                required = task.get('requiredResourceTypes', definition.get('vneedResTypes', []))
                self.tasks.insert('', 'end', values=(aircraft.get('sid', ''), job_id, task.get('taskType', definition.get('sname', job_id)), task.get('durationMin', definition.get('mtime', '')), '、'.join(str(p).split(':')[-1] for p in task.get('trigger', definition.get('vpreJobs', [])) if p) or '无', '、'.join(str(r) for r in required if r) or '无'))
        from .basedata_input import resource_distribution
        distribution = resource_distribution(base) if base else {}
        for resource in distribution.get('fixed', []):
            self.resources.insert('', 'end', values=(resource['id'], resource['type'], resource['name'], '、'.join(resource['zwids'])))
        for resource in distribution.get('mobile', []):
            loc = resource['initialLocation']
            self.resources.insert('', 'end', values=(resource['id'], resource['type'], resource['name'], f"初始 {resource['cspos']} ({loc['x']:g}, {loc['y']:g})"))
        attempt = saved_attempt(self.project_root, count)
        launch_ids = [str(site['ssitesID']) for site in base.get('cursite', []) if site.get('bIsToSite')]
        lines = [f"当前批次：{entry.get('batch_id', '未选择')} · {count} 架飞机",
                 f"当前布列：{layout.get('layoutID', '未选择')}",
                 f"输入：{input_path}", '',
                 f"嵌入 BaseData：{len(base.get('cursite', []))} 阵位、{len(base.get('fixres', []))} 个固定资源实例、{len(base.get('moveres', []))} 个可移动资源实例。",
                 f"起飞阵位：{' / '.join(launch_ids) or '未配置'}。",
                 '工序、前置与资源需求读取所选批次；资源覆盖与初始位置读取同一文件的 BaseData。', '',
                 'BaseData 声明的阵位干涉仅保留参考，不参与算法；实际占用、轮廓间距与路径仍须验证。', '',
                 f"已保存历史记录：{v2_status(attempt).replace(chr(10), '；')}", '']
        if not entry.get('layout'):
            lines += ['当前批次没有唯一初始布列；请在输入中明确唯一 init，不能隐式选择布列。', '']
        if attempt.get('input_changed'):
            lines += ['已保存结果与当前统一输入的哈希或批次不同。以下记录仅供历史分析；当前输入需重新运行验证，旧成功回放已禁用。', '']
        elif attempt:
            audit = {} if attempt.get('input_changed') else attempt.get('basedata_audit', {})
            lines += [f"飞机流程 / 逐帧重放 / 间距：{'通过' if attempt.get('geometric_plan_feasible') else '未通过'}", f"固定资源作业审计：{audit.get('jobs', {}).get('status', '未完成')}", f"移动资源执行：{audit.get('mobile', {}).get('status', '未完成')}", '']
        lines += ['历史诊断：', str(attempt.get('failure', '')), *attempt.get('notes', [])]
        self.diagnostics.configure(state='normal')
        self.diagnostics.delete('1.0', 'end')
        self.diagnostics.insert('1.0', '\n'.join(lines))
        self.diagnostics.configure(state='disabled')
