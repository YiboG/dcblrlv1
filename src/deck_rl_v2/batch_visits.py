"""CP-SAT visit chains for the finite-catalogue batch solver."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import hypot

from .allocator import _scaled, _unscaled
from .path_network import slot_node
from .recovery_parking import is_free_recovery_site


HOP = "support_hop"


@dataclass
class Visit:
    arrival: object
    leave: object
    present: object
    choices: dict
    tasks: dict


class SupportVisits:
    def __init__(self, model, scene, fleet, options, first, runway_choices, horizon, gate, recovered,
                 departure, shapes, sweep, tow, pose_for, *, empty_budget, tractor, free_only=False):
        self.visits, self.final, self.hops = {}, {}, []
        self.model, self.scene, self.horizon = model, scene, horizon
        self.tractor = tractor
        self.free_sites = {slot.id for slot in scene.slots if is_free_recovery_site(slot)}
        parking, traversals, tractor_intervals = defaultdict(list), {}, []
        paths = {}
        for aircraft in fleet:
            aid = aircraft.id
            keys = options[aid]
            visits = []
            for index in range(2 if free_only else len(aircraft.tasks) + 1):
                present = model.NewBoolVar(f"visit_{aid}_{index}")
                arrival = recovered[aid] if index == 0 else model.NewIntVar(0, horizon, f"arrive_{aid}_{index}")
                leave = model.NewIntVar(0, horizon, f"leave_{aid}_{index}")
                choices = {key: first[aid, key] if index == 0 else model.NewBoolVar(f"park_{aid}_{index}_{key}")
                           for key in keys}
                model.Add(sum(choices.values()) == present)
                if index:
                    model.Add(sum(choice for key, choice in choices.items() if key[1] in self.free_sites) == 0)
                tasks = {job: model.NewBoolVar(f"job_visit_{aid}_{job}_{index}") for job in aircraft.tasks}
                for job, selected in tasks.items():
                    covering = [choice for key, choice in choices.items()
                                if key[1] not in self.free_sites and scene.task_rules.supports((job,), key[1])]
                    model.Add(selected <= sum(covering))
                if index:
                    model.Add(present <= visits[-1].present)
                    model.Add(sum(tasks.values()) >= present)
                    for key, selected in choices.items():
                        model.AddImplication(selected, runway_choices[aid][key[2]])
                model.Add(tasks["W_FOLD"] == tasks["W_UNFOLD"])
                span = model.NewIntVar(0, horizon, f"stay_{aid}_{index}")
                model.Add(leave == arrival + span).OnlyEnforceIf(present)
                for key, selected in choices.items():
                    interval = model.NewOptionalIntervalVar(arrival, span, leave, selected, f"occupy_{aid}_{index}_{key}")
                    parking[key].append((aid, interval))
                visits.append(Visit(arrival, leave, present, choices, tasks))
            self.visits[aid] = visits
            if free_only:
                model.Add(visits[1].present == sum(choice for key, choice in visits[0].choices.items()
                                                  if key[1] in self.free_sites))
            self.final[aid] = {}
            for key in keys:
                final_choices = []
                for index, visit in enumerate(visits):
                    if index == len(visits) - 1:
                        selected = visit.choices[key]
                    else:
                        selected = model.NewBoolVar(f"final_{aid}_{index}_{key}")
                        following = visits[index + 1].present
                        model.Add(selected <= visit.choices[key])
                        model.Add(selected + following <= 1)
                        model.Add(selected >= visit.choices[key] - following)
                    model.Add(visit.leave == departure[aid]).OnlyEnforceIf(selected)
                    final_choices.append(selected)
                final = model.NewBoolVar(f"departure_site_{aid}_{key}")
                model.Add(final == sum(final_choices))
                self.final[aid][key] = final
            model.AddExactlyOne(self.final[aid].values())
            for previous, current in zip(visits, visits[1:]):
                links = []
                reserve_start = model.NewIntVar(0, horizon, f"empty_tow_{aid}_{len(self.hops)}")
                model.Add(reserve_start == previous.leave - empty_budget).OnlyEnforceIf(current.present)
                model.Add(reserve_start >= gate).OnlyEnforceIf(current.present)
                for left, take_left in previous.choices.items():
                    if free_only and left[1] not in self.free_sites:
                        continue
                    for right, take_right in current.choices.items():
                        if right[1] in self.free_sites or left[1] == right[1] or left[2] != right[2]:
                            continue
                        pair = left, right
                        if pair not in paths:
                            path = tow[left[0]].plan_between(pose_for(left), pose_for(right))
                            swept = sweep(left[0], path.poses) if path and path.duration_min > 0 else None
                            paths[pair] = (path, swept) if swept is not None else None
                        if paths[pair] is None:
                            continue
                        path, swept = paths[pair]
                        chosen = model.NewBoolVar(f"hop_{aid}_{len(self.hops)}")
                        model.AddImplication(chosen, take_left)
                        model.AddImplication(chosen, take_right)
                        duration = _scaled(path.duration_min)
                        tow_interval = model.NewOptionalIntervalVar(previous.leave, duration, current.arrival, chosen,
                                                                   f"hop_interval_{aid}_{len(self.hops)}")
                        reserve = model.NewOptionalIntervalVar(reserve_start, empty_budget + duration, current.arrival,
                                                              chosen, f"tractor_{aid}_{len(self.hops)}")
                        traversals.setdefault(pair, (swept, []))[1].append((aid, tow_interval))
                        tractor_intervals.append(reserve)
                        self.hops.append((aid, left, right, chosen, previous.leave, current.arrival, path))
                        links.append(chosen)
                model.Add(sum(links) == current.present)
        model.AddNoOverlap(tractor_intervals)
        for occupants in parking.values():
            model.AddNoOverlap(interval for _, interval in occupants)
        for (first_key, first_group), (second_key, second_group) in combinations(parking.items(), 2):
            if first_key[1] == second_key[1] or shapes[first_key].distance(shapes[second_key]) < scene.clearance_m:
                model.AddNoOverlap(interval for _, interval in (*first_group, *second_group))
        for key, occupants in parking.items():
            crossing_intervals = []
            for swept, crossings in traversals.values():
                if swept.intersects(shapes[key]):
                    crossing_intervals.extend(crossings)
            for aid, wait in occupants:
                other_moves = [interval for other_aid, interval in crossing_intervals if aid != other_aid]
                if other_moves:
                    model.AddNoOverlap([wait, *other_moves])

    def job_sites(self, aid, job, start, end):
        visits = self.visits[aid]
        self.model.AddExactlyOne(visit.tasks[job] for visit in visits)
        by_site = {}
        for visit in visits:
            assigned = visit.tasks[job]
            self.model.Add(start >= visit.arrival).OnlyEnforceIf(assigned)
            self.model.Add(end <= visit.leave).OnlyEnforceIf(assigned)
            for key, at_site in visit.choices.items():
                if key[1] in self.free_sites or not self.scene.task_rules.supports((job,), key[1]):
                    continue
                used = self.model.NewBoolVar(f"task_at_{aid}_{job}_{key}_{len(by_site)}")
                self.model.Add(used <= assigned)
                self.model.Add(used <= at_site)
                self.model.Add(used >= assigned + at_site - 1)
                by_site.setdefault(key[1], []).append(used)
        return {site: sum(choices) for site, choices in by_site.items()}

    def hold_departure_tractor(self, start, budget):
        for _, _, _, selected, _, end, _ in self.hops:
            self.model.Add(start >= end + budget).OnlyEnforceIf(selected)

    def extract(self, solver):
        hops = [(aid, left[1], right[1], _unscaled(solver.Value(start)), _unscaled(solver.Value(end)), path)
                for aid, left, right, selected, start, end, path in self.hops if solver.Value(selected)]
        locations, selected_keys = {}, {}
        for aid, visits in self.visits.items():
            selected_keys[aid] = [key for visit in visits for key, chosen in visit.choices.items() if solver.Value(chosen)]
            locations[aid] = {job: key[1] for visit in visits for key, chosen in visit.choices.items()
                              if solver.Value(chosen) for job, selected in visit.tasks.items() if solver.Value(selected)}
        return sorted(hops, key=lambda hop: hop[3]), locations, selected_keys


def empty_budget(poses, speed_mps):
    return _scaled(hypot(max(p.x for p in poses) - min(p.x for p in poses),
                         max(p.y for p in poses) - min(p.y for p in poses)) / (speed_mps * 60))


def actual_visits(plan, row):
    """Derive stationary visit windows from executed movements, not task metadata."""
    from .parking_heading import allowed as parking_pose_allowed

    by_node = {slot_node(site.id): site for site in plan.scenario.slots}
    site_id = row.slot_id
    start = row.recovery_end_min
    windows = []
    hops = sorted((move for move in plan.movements.values()
                   if move.aircraft_id == row.aircraft_id and move.kind == HOP), key=lambda move: move.start_min)
    for move in hops:
        endpoints = tuple(by_node.get(node) for node in move.node_ids)
        if (len(endpoints) != 2 or any(site is None for site in endpoints) or endpoints[0].id != site_id
                or endpoints[1].id == site_id or not move.poses or move.end_min <= move.start_min
                or not parking_pose_allowed(plan.scenario, move.poses[0], endpoints[0].pose)
                or not parking_pose_allowed(plan.scenario, move.poses[-1], endpoints[1].pose)
                or move.start_min < start - 1e-6):
            raise ValueError("invalid physical support visit endpoints or order")
        windows.append((site_id, start, move.start_min))
        site_id, start = endpoints[1].id, move.end_min
    if row.relocation_start_min is None or row.relocation_start_min < start - 1e-6:
        raise ValueError("missing or premature departure from final support site")
    departure = plan.movement(row.aircraft_id, "relocate")
    if (departure is None or not departure.node_ids or departure.node_ids[0] != slot_node(site_id)
            or abs(departure.start_min - row.relocation_start_min) > 1e-6):
        raise ValueError("departure does not start at the final support visit")
    windows.append((site_id, start, row.relocation_start_min))
    return windows
