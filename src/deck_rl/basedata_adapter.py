"""Explicit experimental V1 bridge for the BaseData 29-slot benchmark.

This does not mutate the frozen V1 contracts or reinterpret jobs as fuel/INS.
Fixed devices are selected by instance and coverage, not pooled by type.
Relocations are deliberately gated: V1 has no independent empty-tractor route
model. A failed/gated rollout is evidence, not a successful benchmark result.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import yaml

from .baseline import HeuristicPolicy
from .config import load_scenario
from .domain import (
    Action, ActionKind, AircraftDefinition, AircraftState, AircraftType,
    EventKind, ParkingSite, Pose, Runway, TaskState,
)
from .env import DeckOperationEnv

UNRESOURCED = "__no_declared_resource__"


def make_config(scene: dict[str, Any], root: Path, *, curve=False):
    """Build V1's data objects without inventing a pre-recovery aircraft.

    V1's general profile validator requires an initial on-deck aircraft, while
    all three requested demo fleets consist entirely of arriving aircraft.
    This bridge constructs typed objects and lets the environment validate its
    actual initial geometry, rather than adding a phantom aircraft.
    """
    template = load_scenario(root / ("configs/ford_one_stop_curvature.yaml" if curve else "configs/ford_one_stop.yaml"))
    base = scene["metadata"]["basedata"]
    jobs = {str(j["id"]): j for j in base["job"]}
    support = {jid: j for jid, j in jobs.items() if int(j.get("jPeriod", 1)) != 2}
    deck = tuple(tuple(p) for p in scene["deck"]["polygon_m"])
    sites = {
        s["id"]: ParkingSite(s["id"], "deck", Pose(*s["pose"]), source="sampled")
        for s in scene["slots"]
    }
    types = {
        name: AircraftType(
            name=name, length_m=float(t["length_m"]), width_m=float(t["width_m"]),
            outline_points_m=tuple(tuple(p) for p in t["outline_points_m"]),
            wheelbase_m=float(scene.get("kinematics",{}).get("wheelbase_m",7.)),
        ) for name, t in scene["aircraft_types"].items()
    }
    fleet = tuple(AircraftDefinition(
        id=a["id"], type_name=a["type"], recovery_order=a.get("recovery_order"),
        launch_required=bool(a.get("launch_required", True)), movable=True, fixed=False,
        initial_site=a.get("initial_slot"), initial_pose=None, tasks=tuple(a["tasks"]),
        fuel_tons=float(a.get("fuel_tons", 0)), weapon_type=str(a.get("weapon_type", "A")),
        relocation_required=False,
    ) for a in scene["fleet"])
    runways = {}
    for r in scene["runways"]:
        pose = Pose(*r["entry_pose"])
        # Only the two BaseData launch points are used. The small occupied
        # reference polygon is an interface placeholder, not a runway model.
        square = ((pose.x-.25,pose.y-.25),(pose.x+.25,pose.y-.25),
                  (pose.x+.25,pose.y+.25),(pose.x-.25,pose.y+.25))
        runways[r["id"]] = Runway(r["id"], pose, pose, "basedata_launch_point", float(r['launch_duration_min']), .5, square)
    resources = {str(r["id"]): 1 for r in base["fixres"]}
    # Type labels remain observation references; availability is overridden by
    # concrete instance selection below and never checked through these sums.
    resources.update({str(r["type"]): 1 for r in base["fixres"]})
    resources.update({UNRESOURCED: len(fleet), "R015": len(base["moveres"])})
    task_resources = {
        jid: next((str(t) for t in j["vneedResTypes"] if t), UNRESOURCED)
        for jid, j in support.items()
    }
    planner = (replace(template.environment.motion_planner, hybrid_max_expansions=600)
               if curve else replace(template.environment.motion_planner, planner_mode=None))
    environment = replace(
        template.environment, recovery_start_time_min=float(scene["simulation"].get("recovery_start_min", 3)),
        recovery_parking_zone="deck", recovery_parking_zones=("deck",),
        relocation_target_zones=("deck",), relocation_zone_sequence=(),
        relocation_prerequisite_tasks=tuple(support), post_relocation_tasks=(),
        relocation_resource="R015", motion_planner=planner,
        enforce_full_aircraft_envelope=True, integrated_action_mask=False,
        parking_reachability_check=False,
    )
    recovery = next(p for p in scene["keypoints"] if p["id"] == "recovery_entry")
    return replace(
        template, name=scene["name"] + "_v1_bridge",
        deck_nominal_dimensions_m=tuple(scene["deck"]["nominal_dimensions_m"]),
        deck_polygon=deck, deck_obstacles={"island":tuple(tuple(p) for p in scene["deck"]["island_m"])},
        parking_zones={"deck":deck}, sites=sites, runways=runways,
        ideal_recovery_pose=Pose(*recovery["pose"]), aircraft_types=types, aircraft=fleet,
        resources=resources, support_enabled_operations=tuple(support),
        support_task_precedence={jid:tuple(scene.get('task_rules', {}).get('precedence', {}).get(jid, tuple(p for p in j['vpreJobs'] if p))) for jid,j in support.items()},
        task_resources=task_resources, task_fixed_duration_min={jid:float(j["mtime"]) for jid,j in support.items()},
        recovery_interval_min=float(scene["simulation"].get("recovery_interval_min", 2)),
        taxi_speed_mps=1., tow_speed_mps=1., safety_margin_m=float(scene.get("clearance_m", 1)),
        max_time_min=float(scene["simulation"].get("max_time_min", 600)),
        max_parking_targets=29, max_relocation_targets=29, parking_lookahead_depth=0,
        parking_sampling_enabled=False, parking_sampling_zone_headings_deg={"deck":0.},
        parking_sampling_zone_id_prefixes={"deck":"G"},
        parking_sampling_zone_heading_options_deg={}, generation=None, layout=None,
        environment=environment,
    )


class BaseDataHeuristic(HeuristicPolicy):
    """Use BaseData precedence/duration without the four-name V1 dictionary."""
    def score(self, state, action):
        if action.kind == ActionKind.START_TASK:
            ready = next(t for t in state.tasks if t.aircraft_id == action.aircraft_id and t.task_type == action.task_type)
            return (0., -ready.duration_min, action.label)
        if action.kind == ActionKind.PARK:
            return (1., action.duration_min, action.label)
        if action.kind == ActionKind.LAUNCH:
            return (2., action.duration_min, action.label)
        if action.kind == ActionKind.RELOCATE:
            return (3., action.duration_min, action.label)
        return (4.,)


class BaseDataEnv(DeckOperationEnv):
    def __init__(self, config, base, *, seed=7, layout_constraints=None, task_rules=None, supported_slots=None):
        self.base = base
        self.job_catalog = {str(j["id"]):j for j in base["job"]}
        self.fixed_catalog = {str(r["id"]):r for r in base["fixres"]}
        self.site_catalog = {s["ssitesID"]:s for s in base["cursite"]}
        self.extra_locks = {}
        self.launch_locks = {}
        self.bridge_diagnostics = []
        self.layout_constraints = layout_constraints or {}
        self.bridge_task_rules = task_rules or {}
        self.supported_slots = supported_slots
        super().__init__(config, seed=seed)

    def reset(self, *, seed=None):
        self.extra_locks={}
        self.launch_locks={}
        self.bridge_diagnostics=[]
        return super().reset(seed=seed)

    def fork(self):
        other = super().fork()
        other.extra_locks = copy.deepcopy(self.extra_locks)
        other.launch_locks = dict(self.launch_locks)
        other.bridge_diagnostics = list(self.bridge_diagnostics)
        return other

    def state_key(self):
        return super().state_key() + (tuple(sorted(self.extra_locks.items())), tuple(sorted(self.launch_locks.items())))

    def summary(self):
        payload=super().summary()
        # The bridge accepts the demo's empty initial deck; the legacy report
        # otherwise prints a hard-coded assertion about a nonempty deck.
        payload['hard_constraints']['pre_recovery_deck_nonempty']=False
        payload['basedata_bridge']={
            'fixed_resources':'concrete instance IDs with coverage and unit capacity',
            'relocation':'unsupported; no relocation action is exposed',
            'runtime_wing_geometry':'V1 folded outline only; launch remains uncertified',
        }
        for record in payload.get('records',[]):
            job=self.job_catalog.get(record['operation'])
            if job:
                record['job_id']=job['id']
                record['operation_name']=job['sname']
        return payload

    def _instances(self, aircraft_id, job_id, *, site_id=None, available=True):
        site = site_id or self.aircraft[aircraft_id].site_id
        required = [t for t in self.job_catalog[job_id]["vneedResTypes"] if t]
        chosen = []
        for resource_type in required:
            candidates = [rid for rid,r in self.fixed_catalog.items()
                          if r["type"]==resource_type and site in r["zwids"]
                          and (not available or self.resources_in_use.get(rid,0)==0)
                          and rid not in chosen]
            if not candidates:
                return None
            chosen.append(sorted(candidates)[0])
        return tuple(chosen)

    def _task_ready(self, task):
        aircraft = self.aircraft[task.aircraft_id]
        if task.state != TaskState.PENDING or aircraft.state != AircraftState.PARKED or aircraft.pose is None:
            return False
        if not self._tasks_done(task.aircraft_id, task.predecessors):
            return False
        rules = self.bridge_task_rules.get('mutex', {})
        mutex = set(rules.get(task.task_type, (m for m in self.job_catalog[task.task_type].get('vmutexJobs', []) if m)))
        if mutex & aircraft.active_tasks:
            return False
        if any(task.task_type in rules.get(t, self.job_catalog[t].get('vmutexJobs', [])) for t in aircraft.active_tasks):
            return False
        return self._instances(task.aircraft_id, task.task_type) is not None

    def _start_task(self, action):
        task = self.tasks[(action.aircraft_id, action.task_type)]
        selected = self._instances(action.aircraft_id, action.task_type)
        if selected is None:
            raise ValueError("BaseData resource unavailable at current site")
        task.resource = selected[0] if selected else UNRESOURCED
        self.extra_locks[(action.aircraft_id, action.task_type)] = selected[1:]
        for rid in selected[1:]:
            self.resources_in_use[rid] += 1
        super()._start_task(action)
        if not selected:
            self.records[-1] = replace(self.records[-1], resource=None)

    def _parking_action(self, aircraft_id, site_id, target_pose=None):
        if self.supported_slots is not None and self.aircraft[aircraft_id].definition.type_name not in self.supported_slots.get(site_id, ()):
            return None
        site = self.site_catalog.get(site_id,{})
        if not site.get("bcanMoor", False) or site.get("bIsToSite", False):
            return None
        if any(self._instances(aircraft_id,t,site_id=site_id,available=False) is None for t in self.aircraft[aircraft_id].definition.tasks):
            return None
        return super()._parking_action(aircraft_id,site_id,target_pose)

    def _relocation_actions(self, *, prune_candidates):
        # Do not pretend pooled tow capacity accounts for three tractor
        # positions or empty repositioning. Such actions remain unsupported.
        return []

    def _launch_job(self, aircraft_id):
        type_name=self.aircraft[aircraft_id].definition.type_name
        matches=[j for j in self.job_catalog.values() if int(j.get("jPeriod",1))==2 and type_name in j["vjzjTypes"]]
        if len(matches)!=1:
            raise ValueError(f"{type_name}: expected one BaseData launch job")
        return matches[0]

    def _launch_action(self, aircraft_id, runway_id):
        specified = self.layout_constraints.get('flight_sites', {}).get(aircraft_id)
        eligible = self.layout_constraints.get('eligible_flight_sites', {}).get(aircraft_id)
        if (specified and specified != runway_id) or (eligible and runway_id not in eligible):
            return None
        job=self._launch_job(aircraft_id)
        if not self._tasks_done(aircraft_id,tuple(p for p in job["vpreJobs"] if p)):
            return None
        if self._instances(aircraft_id,job["id"],site_id=runway_id) is None:
            return None
        return super()._launch_action(aircraft_id,runway_id)

    def _start_launch(self,action):
        job=self._launch_job(action.aircraft_id)
        selected=self._instances(action.aircraft_id,job["id"],site_id=action.target_id)
        if not selected:
            raise ValueError("No BaseData R_TO instance available")
        for rid in selected:
            self.resources_in_use[rid]+=1
        self.launch_locks[action.aircraft_id]=selected
        super()._start_launch(action)
        self.records[-1]=replace(self.records[-1],operation=job["id"],resource=selected[0])

    def _process_events_at_current_time(self):
        completed=[(e.kind,e.aircraft_id,e.payload) for e in self.events if abs(e.time-self.time_min)<=1e-9]
        super()._process_events_at_current_time()
        for kind, aid, payload in completed:
            if kind==EventKind.TASK_DONE:
                for rid in self.extra_locks.pop((aid,str(payload["task_type"])),()):
                    self.resources_in_use[rid]-=1
            elif kind==EventKind.LAUNCH_DONE:
                for rid in self.launch_locks.pop(aid,()):
                    self.resources_in_use[rid]-=1


def attempt(scene_path: Path, output_path: Path, *, checkpoint: Path|None=None, max_steps=600, wall_budget=45., beam=False, curve=False, batch_id=None, layout_id=None):
    root=Path(__file__).resolve().parents[2]
    scene=yaml.safe_load(scene_path.read_text(encoding="utf-8-sig"))
    supported_slots = None
    if 'baseData' in scene and 'batches' in scene:
        from deck_rl_v2.layout_input import layout_to_scenario_dict
        from deck_rl_v2.scenario import scenario_from_dict
        from deck_rl_v2.execution_input import prepare_execution_scenario

        scene = layout_to_scenario_dict(scene_path, batch_id=batch_id, layout_id=layout_id)
        executable = prepare_execution_scenario(scenario_from_dict(scene, path=scene_path))
        if executable.deck_aircraft:
            raise ValueError('V1 bridge does not support initial static deck aircraft from layout_input')
        for index, aircraft in enumerate(executable.fleet):
            expected_arrival = executable.recovery_start_min + index * executable.recovery_interval_min
            if abs(aircraft.arrival_time_min - expected_arrival) > 1e-6:
                raise ValueError('V1 bridge supports only uniformly spaced arrival times')
            if aircraft.takeoff_time_min is not None or aircraft.launch_deadline_min is not None:
                raise ValueError('V1 bridge does not implement explicit launch release/deadline windows')
        supported_slots = {s.id: s.supported_types for s in executable.slots}
        scene['metadata']['execution_projection'] = executable.metadata['execution_projection']
    base=scene["metadata"]["basedata"]
    started=time.perf_counter()
    result={"scene":str(scene_path),"route":"v1_rules" if checkpoint is None else "v1_hgat_ood_probe",
            "aircraft":len(scene["fleet"]),"completed":False,"fully_validated":False,
            "layout_input": {key: scene['metadata'].get('layout_input', {}).get(key)
                             for key in ('source_path', 'source_sha256', 'batch_id', 'layout_id')},
            "assumptions":["C05 declares no resource; no equipment is fabricated.",
              "Job mutex applies within one aircraft.",
              "Original generic operation IDs and durations are retained.",
              "No initial on-deck aircraft is fabricated for the all-arrival demo fleets."],
            "limitations":["Independent tractor empty-travel/repositioning is unsupported; relocation actions are gated.",
              "V1 does not carry two wing outlines per runtime aircraft; launch geometry is not certified.",
              "Runways are launch-point placeholders, not a new physical runway-dynamics model."]}
    labels=[]
    try:
        config=make_config(scene,root,curve=curve)
        result["motion_mode"]=config.environment.motion_planner.planner_mode or "legacy_dogleg"
        env=BaseDataEnv(config,base, layout_constraints=scene['metadata'].get('layout_input'),
                        task_rules=scene.get('task_rules'), supported_slots=supported_slots)
        rule=BaseDataHeuristic()
        learned=None
        if checkpoint:
            from .hgat_policy import load_hgat_policy
            from .graph_observation import build_graph_observation
            from .layout import LayoutGraph
            learned=load_hgat_policy(str(checkpoint))
            learned.eval()
            graph=LayoutGraph.from_scenario(config)
            result["checkpoint_loaded"]=str(checkpoint)
            result["checkpoint_semantics"]="OOD: task identity features still only encode fuel/disarm/arm/ins; BaseData IDs are all-zero in those four channels. This is an inference probe, not trained compatibility."
        if beam:
            from .search import BaselinePreservingBeamSolver
            from .integrated_feasibility import HGATActionScorer
            solver=BaselinePreservingBeamSolver(
                baseline=rule, guidance=HGATActionScorer(learned,graph) if learned is not None else None,
                beam_width=4, branch_width=3, max_steps=min(max_steps,150),
                max_expanded_transitions=64, completion_rollouts=1,
            )
            searched=solver.solve(env)
            result["search_summary"]=searched.summary()["solver"]
            env=searched.selected.environment
            labels=list(searched.selected.action_labels)
            result["status"]="COMPLETE_UNCERTIFIED" if env.done and not env.deadlocked else "DEADLOCK" if env.deadlocked else "SEARCH_BUDGET_EXHAUSTED"
        while not beam and not env.done and len(labels)<max_steps:
            if time.perf_counter()-started>wall_budget:
                result["status"]="WALL_BUDGET_EXHAUSTED"
                break
            actions=env.candidate_actions()
            if not actions:
                result["status"]="NO_LEGAL_ACTION"
                break
            if learned is not None:
                import torch
                observation=build_graph_observation(env.observe(),actions,graph)
                with torch.no_grad():
                    selected,_,_=learned.act(observation,deterministic=True)
                result["checkpoint_inference_calls"]=result.get("checkpoint_inference_calls",0)+1
            else:
                selected=rule.choose(env.observe(),actions)
            labels.append(actions[selected].label)
            env.step(actions[selected])
        result.setdefault("status", "COMPLETE_UNCERTIFIED" if env.done and not env.deadlocked else "DEADLOCK" if env.deadlocked else "STEP_BUDGET_EXHAUSTED")
        result["completed"]=bool(env.done and not env.deadlocked)
        result["summary"]=env.summary()
        result["action_labels"]=labels
        result["resource_instance_records"]=[{
            **asdict(r),
            'operation_name':env.job_catalog.get(r.operation,{}).get('sname',r.operation),
        } for r in env.records]
        result["mobile_resource_initial_locations"]=[{
            **r, 'location':env.site_catalog[r['cspos']]['location']
        } for r in base['moveres']]
        result["job_definitions"]=base["job"]
    except Exception as exc:
        import traceback
        result["status"]="ERROR"
        result["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
    result["wall_seconds"]=time.perf_counter()-started
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    return result


def main():
    parser=argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scenario",type=Path,help="explicit historical YAML input")
    source.add_argument("--layout-input",type=Path,help="complete unified JSON input")
    parser.add_argument('--batch-id')
    parser.add_argument('--layout-id')
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--wall-budget",type=float,default=45.)
    parser.add_argument("--beam",action="store_true",help="bounded 64-transition beam search; wall-budget is for rollout mode")
    parser.add_argument("--curve",action="store_true",help="try existing V1 Hybrid A-star profile with a bounded expansion count")
    args=parser.parse_args()
    selected = args.scenario or args.layout_input or (Path(__file__).resolve().parents[2] / '.bawooha-docs/系统院输入输出/layout_input.json')
    result=attempt(selected,args.output,checkpoint=args.checkpoint,wall_budget=args.wall_budget,beam=args.beam,curve=args.curve,
                   batch_id=args.batch_id,layout_id=args.layout_id)
    print(json.dumps({k:result.get(k) for k in ("route","aircraft","status","completed","fully_validated","wall_seconds","error")},ensure_ascii=False))
    return 0 if result["completed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
