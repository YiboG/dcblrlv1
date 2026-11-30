"""Author an inbound scheduling case without rebuilding the BaseData catalogue."""
from __future__ import annotations

import copy
import math
from tkinter import messagebox, simpledialog, ttk
import tkinter as tk
from uuid import uuid4

from .algorithms import ALGORITHMS, validate_selection
from .layout_input import compile_layout_input, read_layout_input


FLOWS = {
    "two_phase": "两停位回收保障",
    "batch": "整批回收、原位保障",
    "staged_batch": "四阶段保障",
    "rolling_serial": "逐机串行保障",
}
BATCH_FLOWS = {"batch", "staged_batch"}


class CaseDraft:
    def __init__(self, template, *, new=False):
        self.payload = read_layout_input(template)
        self.base = self.payload["baseData"]
        self.geometry = self.base["geometry"]
        self.jobs = {str(job["id"]): job for job in self.base["job"]}
        self.simple_batch = self.geometry["simulation"].get("scheduling_mode") == "batch" and (
            new or all("tasks" not in aircraft for batch in self.payload["batches"]
                       for layout in batch["layouts"] for aircraft in layout["aircrafts"])
        )
        if new:
            if self.simple_batch:
                self.copy_template_defaults()
            identity = f"case-{uuid4().hex[:12]}"
            self.payload["schemeID"] = identity
            self.payload["batches"] = [{
                "batchID": identity, "name": "新算例", "layouts": [{
                    "layoutID": f"{identity}-inbound", "name": "新算例",
                    "init": True, "type": 2, "order": 1, "time": "", "aircrafts": [],
                }],
            }]
        batches = self.payload["batches"]
        if len(batches) != 1 or len(batches[0]["layouts"]) != 1:
            raise ValueError("第一版只编排单批次、单布列算例。可用「从模板新建」从此文件提取基础数据。")
        self.batch = batches[0]
        self.layout = self.batch["layouts"][0]
        if self.layout.get("type", 2) != 2:
            raise ValueError("第一版只编排回收类布列（type=2）；原布局仍可用于图形编辑。")
        self.types = [str(item["stype"]) for item in self.base["aircraft"]]
        self.runways = [str(site["ssitesID"]) for site in self.base["cursite"] if site.get("bIsToSite")]

    def copy_template_defaults(self):
        recipes = {}
        for batch in self.payload["batches"]:
            for layout in batch["layouts"]:
                for aircraft in layout["aircrafts"]:
                    tasks = aircraft.get("tasks", [])
                    recipe = tuple(sorted(self.job_id(aircraft, task) for task in tasks))
                    ordinary = tuple(jid for jid in recipe if jid not in ("W_FOLD", "W_UNFOLD")
                                     and not self.jobs[jid].get("bifOccupy"))
                    if ordinary:
                        recipes.setdefault(aircraft["stype"], set()).add(ordinary)
        for definition in self.base["aircraft"]:
            choices = recipes.get(definition["stype"], ())
            if "default_support_job_ids" not in definition and len(choices) == 1:
                definition["default_support_job_ids"] = list(next(iter(choices)))

    @property
    def fleet(self):
        return self.layout["aircrafts"]

    @property
    def can_select_departure(self):
        static = self.geometry.get("static_schedule_v1") or {}
        return (self.geometry["simulation"].get("scheduling_mode") == "batch"
                and static.get("ground_movement_policy") == "self_taxi_outside_support")

    def job_id(self, aircraft, task):
        if task.get("jobID"):
            return str(task["jobID"])
        return next(key for key, job in self.jobs.items()
                    if job["sname"] == task["taskType"] and aircraft["stype"] in job["vjzjTypes"])

    def job_links(self, key, field):
        return [value for value in self.jobs[key].get(field, ()) if value]

    def set_aircraft(self, index, *, sid, kind, wings, arrival, recovery, departure, runways=(), jobs=None,
                     fixed_runway="", relations=None, launch_required=True):
        sid = sid.strip()
        if not sid or any(item["sid"] == sid for pos, item in enumerate(self.fleet) if pos != index):
            raise ValueError("飞机编号不能为空或重复。")
        if kind not in self.types or wings not in ("展开", "折叠"):
            raise ValueError("请选择有效的机型和翼态。")
        arrival = None if arrival in (None, "") else float(arrival)
        recovery, departure = int(recovery), int(departure)
        if (arrival is not None and (not math.isfinite(arrival) or arrival < 0)) or recovery < 1 or departure < 1:
            raise ValueError("到达分钟须为非负有限值，顺序须为正整数。")
        if not set(runways) <= set(self.runways):
            raise ValueError("候选起飞位必须是基础数据中的起飞位。")
        previous = self.fleet[index] if index is not None else {}
        if fixed_runway and fixed_runway not in self.runways and fixed_runway != str(previous.get("flightSite", "")):
            raise ValueError("指定起飞位必须是基础数据中的起飞位。")
        if previous and (previous["sid"], previous["stype"]) != (sid, kind):
            raise ValueError("修改已有飞机的编号或机型请通过删除后新建。")
        if previous.get("pointType", 0) != 0:
            raise ValueError("已布列飞机不支持在第一版中编辑；不会改写其位置。")
        result = copy.deepcopy(previous)
        result.update(sid=sid, stype=kind, ewingStatus=wings, flightSite=fixed_runway,
                      preOrder=recovery, recoveryOrder=recovery, eligibleFlightSites=list(runways))
        result.setdefault("pointType", 0)
        if arrival is None:
            result.pop("arrivalTimeMin", None)
        else:
            result["arrivalTimeMin"] = arrival
        if jobs is None:
            definition = next(entry for entry in self.base["aircraft"] if entry["stype"] == kind)
            if not self.simple_batch or "default_support_job_ids" not in definition:
                raise ValueError(f"{kind} 缺少明确的默认保障清单，请选择含该机型标准保障配置的整批模板。")
            if "tasks" in previous:
                raise ValueError("不能覆盖已有飞机的显式任务。")
            if not launch_required and not self.can_select_departure:
                raise ValueError("逐机选择放飞要求静态自行滑行流程。")
            result["launchRequired"] = launch_required
            self.store_aircraft(index, result, departure)
            return
        existing = {self.job_id(previous, task): task for task in previous.get("tasks", [])}
        if len(existing) != len(previous.get("tasks", [])):
            raise ValueError("当前飞机有同一作业的多个实例，第一版不支持编辑。")
        selected = dict.fromkeys(jobs)
        for key in selected:
            if key not in self.jobs or kind not in self.jobs[key]["vjzjTypes"]:
                raise ValueError(f"作业 {key} 不适用于 {kind}。")
            missing = set(self.job_links(key, "vpreJobs")) - selected.keys()
            if missing:
                raise ValueError(f"作业 {key} 缺少必选前置作业：{', '.join(sorted(missing))}")
        launches = [key for key in selected if self.jobs[key].get("bifOccupy")]
        if len(launches) > 1 or ((runways or fixed_runway) and not launches and not self.can_select_departure):
            raise ValueError("每架飞机最多选一项起飞作业；指定候选起飞位时必须选择起飞作业。")
        ids = {key: existing[key]["taskID"] if key in existing else f"task-{uuid4().hex[:24]}"
               for key in selected}
        tasks = []
        for key in selected:
            job = self.jobs[key]
            task = copy.deepcopy(existing.get(key, {
                "taskID": ids[key], "jobID": key, "taskType": job["sname"], "statue": "0",
                "trigger": [ids[value] for value in self.job_links(key, "vpreJobs")],
                "mutexTaskIDs": [ids[value] for value in self.job_links(key, "vmutexJobs") if value in ids],
            }))
            for field, catalogue in (("trigger", "vpreJobs"), ("mutexTaskIDs", "vmutexJobs")):
                if (key, field) in (relations or {}):
                    refs = set(relations[key, field])
                    if key in refs or not refs <= ids.keys():
                        raise ValueError(f"作业 {key} 的关系只能引用本机其他已选作业。")
                    refs.update(self.job_links(key, catalogue))
                    task[field] = [ids[value] for value in ids if value in refs]
            if "jPeriod" in job:
                task.setdefault("jPeriod", job["jPeriod"])
            tasks.append(task)
        result.update(launchRequired=bool(launches), tasks=tasks)
        self.store_aircraft(index, result, departure)

    def store_aircraft(self, index, result, departure):
        if self.can_select_departure and not result["launchRequired"]:
            result.update(flightSite="", eligibleFlightSites=[], postOrder=0)
            for field in ("takeoffTime", "takeoffTimeMin", "launchDeadlineMin"):
                result.pop(field, None)
        self.launch_ranks[result["sid"]] = departure
        if index is None:
            self.fleet.append(result)
        else:
            self.fleet[index] = result

    @property
    def launch_ranks(self):
        if not hasattr(self, "_launch_ranks"):
            self._launch_ranks = {str(item["sid"]): item.get("postOrder") or index
                                  for index, item in enumerate(self.fleet, 1)}
        return self._launch_ranks

    def configure(self, *, name, flow, interval, sites, resources, multi_site_support=None):
        name, interval = name.strip(), float(interval)
        if not name or flow not in FLOWS or not math.isfinite(interval) or interval < 0:
            raise ValueError("请输入算例名称、流程和非负有限的到达间隔。")
        self.batch["name"] = self.layout["name"] = name
        self.payload.update(timeIntervalArrival=interval, unAaliSiteID=list(sites), unAaliResID=list(resources))
        simulation = self.geometry["simulation"]
        simulation.update(scheduling_mode=flow, recovery_interval_min=interval)
        if multi_site_support is not None and flow == "batch" and "batch" in self.geometry:
            settings = self.geometry["batch"]
            if multi_site_support or "multi_site_support" in settings:
                settings["multi_site_support"] = multi_site_support
        for item in self.fleet:
            item["postOrder"] = self.launch_ranks[str(item["sid"])] if flow in BATCH_FLOWS and item.get("launchRequired") else 0
        if flow in BATCH_FLOWS and "batch" in self.geometry:
            self.geometry["batch"]["launch_order"] = [
                item["sid"] for item in sorted(self.fleet, key=lambda item: item["postOrder"]) if item["postOrder"]
            ]

    def validate(self, algorithm):
        return validate_case(self.payload, algorithm)


def validate_case(payload, algorithm):
    scenario = compile_layout_input(payload)
    validate_selection(scenario, algorithm)
    return scenario


class _Form(simpledialog.Dialog):
    def field(self, master, label, value, *, values=None, locked=False):
        row = ttk.Frame(master)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=21).pack(side="left")
        variable = tk.StringVar(master, value=value)
        if values is None:
            widget = ttk.Entry(row, textvariable=variable, width=45, state="readonly" if locked else "normal")
        else:
            widget = ttk.Combobox(row, textvariable=variable, values=values, width=43,
                                  state="disabled" if locked else "readonly")
        widget.pack(side="left", fill="x", expand=True)
        return variable, widget

    def warn(self, exc):
        messagebox.showerror("算例编辑", str(exc), parent=self)
        return False


class AircraftDialog(_Form):
    def __init__(self, parent, draft, index, flow):
        self.draft, self.index, self.flow = draft, index, flow
        self.original = draft.fleet[index] if index is not None else {}
        self.existing = {draft.job_id(self.original, task): task for task in self.original.get("tasks", [])}
        self.relations = {}
        super().__init__(parent, "飞机与作业")

    def body(self, master):
        item = self.original
        rank = max((entry.get("recoveryOrder") or entry.get("preOrder") or 0 for entry in self.draft.fleet), default=0) + 1
        self.sid, focus = self.field(master, "飞机编号", item.get("sid", ""), locked=bool(item))
        self.kind, kinds = self.field(master, "机型", item.get("stype", self.draft.types[0]), values=self.draft.types, locked=bool(item))
        collision_wings = self.draft.geometry["simulation"].get("collision_wings")
        wings = item.get("ewingStatus") or collision_wings
        wings = {"folded": "折叠", "unfolded": "展开"}.get(wings, wings)
        self.wings, _ = self.field(master, "初始翼态", wings if wings in ("展开", "折叠") else "展开",
                                   values=("展开",) if self.draft.simple_batch else ("展开", "折叠"))
        arrival = item.get("arrivalTimeMin")
        self.arrival, _ = self.field(master, "到达分钟（可留空）", "" if arrival is None else arrival)
        self.recovery, _ = self.field(master, "回收顺序", item.get("preOrder") or item.get("recoveryOrder") or rank)
        self.departure, _ = self.field(master, "起飞顺序（整批/四阶段）",
                                       self.draft.launch_ranks.get(str(item.get("sid")), rank),
                                       locked=self.flow not in BATCH_FLOWS)
        if self.draft.simple_batch:
            self.launch_required = tk.BooleanVar(master, value=item.get("launchRequired", True))
            if self.draft.can_select_departure:
                ttk.Checkbutton(master, text="本机完成保障后放飞", variable=self.launch_required).pack(anchor="w")
            ttk.Label(master, text="按机型默认清单生成保障作业。").pack(anchor="w", pady=5)
            return focus
        self.runways, _ = self.field(master, "候选起飞位（空格分隔）", " ".join(map(str, item.get("eligibleFlightSites", []))))
        fixed = str(item.get("flightSite") or "")
        self.fixed_runway, _ = self.field(master, "指定起飞位（可留空）", fixed,
                                          values=tuple(dict.fromkeys(("", *self.draft.runways, fixed))))
        ttk.Label(master, text="可选起飞位：" + "  ".join(self.draft.runways), wraplength=520).pack(anchor="w")
        ttk.Label(master, text="勾选本机作业（含起飞作业即要求起飞），可多选。").pack(anchor="w")
        self.job_box = tk.Listbox(master, selectmode="multiple", exportselection=False, height=10)
        self.job_box.pack(fill="both", expand=True)
        self.job_box.bind("<<ListboxSelect>>", self.show_jobs)
        self.details = ttk.Label(master, wraplength=520)
        self.details.pack(anchor="w")
        ttk.Button(master, text="编辑当前作业的前置 / 互斥…", command=self.edit_relations).pack(anchor="w")
        kinds.bind("<<ComboboxSelected>>", self.populate)
        self.populate()
        return focus

    def populate(self, _event=None):
        self.relations.clear()
        self.job_box.delete(0, tk.END)
        self.keys = [key for key, job in self.draft.jobs.items() if self.kind.get() in job["vjzjTypes"]]
        for pos, key in enumerate(self.keys):
            job = self.draft.jobs[key]
            self.job_box.insert(tk.END, f'{key}  {job["sname"]}  ·  {job["mtime"]} 分钟')
            if key in self.existing:
                self.job_box.selection_set(pos)
        self.show_jobs()

    def show_jobs(self, _event=None):
        selected = [self.keys[pos] for pos in self.job_box.curselection()]
        self.details.configure(text="已选：" + ("、".join(selected) or "无"))

    def edit_relations(self):
        key = self.keys[self.job_box.index(tk.ACTIVE)] if self.keys else None
        if not key or self.job_box.index(tk.ACTIVE) not in self.job_box.curselection():
            self.warn("请先选中并激活要编辑关系的作业。")
            return
        task_keys = {task["taskID"]: jid for jid, task in self.existing.items()}
        working = {}
        for field, catalogue, label in (("trigger", "vpreJobs", "前置"), ("mutexTaskIDs", "vmutexJobs", "互斥")):
            refs = self.existing.get(key, {}).get(field, [])
            if any(ref and ref not in task_keys for ref in refs):
                self.warn("该作业包含本机以外的任务引用，不能覆盖；请保留原始任务。")
                return
            mandatory = set(self.draft.job_links(key, catalogue))
            extra = self.relations.get((key, field), {task_keys[ref] for ref in refs if ref} - mandatory)
            result = simpledialog.askstring(label, f"{key} 基础{label}（保留）：{', '.join(sorted(mandatory)) or '无'}\n额外{label}作业 ID（空格分隔）：",
                                            initialvalue=" ".join(sorted(extra)), parent=self)
            if result is None:
                return
            working[key, field] = set(result.split())
        self.relations.update(working)

    def validate(self):
        try:
            simple = self.draft.simple_batch
            self.draft.set_aircraft(
                self.index, sid=self.sid.get(), kind=self.kind.get(), wings=self.wings.get(),
                arrival=self.arrival.get(), fixed_runway=self.original.get("flightSite", "") if simple else self.fixed_runway.get(),
                recovery=self.recovery.get(), departure=self.departure.get(),
                runways=self.original.get("eligibleFlightSites", ()) if simple else self.runways.get().split(),
                jobs=None if simple else [self.keys[pos] for pos in self.job_box.curselection()], relations=self.relations,
                launch_required=self.launch_required.get() if simple else True,
            )
        except (ValueError, TypeError) as exc:
            return self.warn(exc)
        return True

    def apply(self):
        self.result = True


class CaseDialog(_Form):
    def __init__(self, parent, draft, algorithm=None):
        self.draft = draft
        self.algorithm = algorithm
        super().__init__(parent, "算例编排")

    def body(self, master):
        payload = self.draft.payload
        simulation = self.draft.geometry["simulation"]
        self.name, focus = self.field(master, "算例名称", self.draft.layout.get("name", ""))
        self.flow_labels = {f"{label} ({key})": key for key, label in FLOWS.items()}
        mode = simulation.get("scheduling_mode", "two_phase")
        self.flow, _ = self.field(master, "业务流程", next((label for label, key in self.flow_labels.items() if key == mode), ""),
                                  values=tuple(self.flow_labels), locked=self.draft.simple_batch)
        self.interval, _ = self.field(master, "到达间隔（分钟）", payload.get("timeIntervalArrival", simulation.get("recovery_interval_min", 0)))
        self.sites, _ = self.field(master, "禁用阵位 ID（空格分隔）", " ".join(map(str, payload.get("unAaliSiteID", []))))
        self.resources, _ = self.field(master, "禁用资源 ID（空格分隔）", " ".join(map(str, payload.get("unAaliResID", []))))
        self.multi_site_support = tk.BooleanVar(master, value=self.draft.geometry.get("batch", {}).get("multi_site_support", False))
        if mode == "batch":
            ttk.Checkbutton(master, text="允许跨阵位保障（Cmax 自选站点及转场次数）", variable=self.multi_site_support).pack(anchor="w")
        self.algorithms = {item["label"]: key for key, item in ALGORITHMS.items()}
        self.algorithm_choice, _ = self.field(master, "用于校验的算法", ALGORITHMS[self.algorithm]["label"] if self.algorithm else "",
                                             values=tuple(self.algorithms))
        ttk.Label(master, text="基础资源、作业定义和高级约束沿用模板；算法选择不写入 JSON。\n"
                               "未填写逐机到达时间时，以场景的回收起始时间和到达间隔推算。").pack(anchor="w", pady=5)
        self.table = tk.Listbox(master, height=10, width=88, exportselection=False)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Double-Button-1>", lambda _event: self.edit(selected=True))
        actions = ttk.Frame(master)
        actions.pack(fill="x", pady=4)
        for label, command in (("添加飞机…", self.edit), ("编辑飞机与作业…", lambda: self.edit(selected=True)),
                               ("删除飞机", self.delete)):
            ttk.Button(actions, text=label, command=command).pack(side="left", padx=3)
        self.refresh()
        return focus

    def refresh(self, index=0):
        self.table.delete(0, tk.END)
        for item in self.draft.fleet:
            jobs = (", ".join(self.draft.job_id(item, task) for task in item["tasks"])
                    if "tasks" in item else "机型默认保障")
            required = item.get("launchRequired")
            if required is None:
                required = any(str(task.get("statue", "0")) == "0"
                               and self.draft.jobs[self.draft.job_id(item, task)].get("bifOccupy")
                               for task in item.get("tasks", ()))
            departure = "放飞" if required else "留场"
            self.table.insert(tk.END, f'{item["sid"]}   {item["stype"]}   到达 {item.get("arrivalTimeMin", "自动")}   {departure}   {jobs}')
        if self.draft.fleet:
            self.table.selection_set(min(index, len(self.draft.fleet) - 1))

    def edit(self, selected=False):
        selection = self.table.curselection()
        if selected and not selection:
            return
        index = selection[0] if selected else None
        if AircraftDialog(self, self.draft, index, self.flow_labels.get(self.flow.get())).result:
            self.refresh(index if index is not None else len(self.draft.fleet) - 1)

    def delete(self):
        selection = self.table.curselection()
        if selection and messagebox.askyesno("删除飞机", "删除所选飞机及其任务？", parent=self):
            del self.draft.fleet[selection[0]]
            self.refresh(selection[0])

    def buttonbox(self):
        buttons = ttk.Frame(self, padding=6)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="校验并应用", command=self.ok).pack(side="right", padx=4)
        ttk.Button(buttons, text="取消", command=self.cancel).pack(side="right", padx=4)
        self.bind("<Escape>", self.cancel)

    def validate(self):
        if self.algorithm_choice.get() not in self.algorithms:
            return self.warn("请明确选择用于测试的算法。")
        try:
            self.draft.configure(name=self.name.get(), flow=self.flow_labels.get(self.flow.get()),
                                 interval=self.interval.get(), sites=self.sites.get().split(),
                                 resources=self.resources.get().split(), multi_site_support=self.multi_site_support.get())
            self.algorithm = self.algorithms[self.algorithm_choice.get()]
            self.draft.validate(self.algorithm)
        except (ValueError, TypeError, KeyError) as exc:
            return self.warn(exc)
        return True

    def apply(self):
        self.result = (self.draft.payload, self.algorithm)
