"""Bounded event-driven execution experiments on an immutable V2 reference.

Deviations are revealed at a movement's release (speed changes last for that
whole stage). Executed and committed motion is never shifted. Future releases
are repaired using temporal reservations; a sampled SIPP search on the existing
heading graph is the bounded fallback. No mid-motion emergency braking or
continuous physical safety guarantee is implied by this execution model.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Event
from typing import Callable

from deck_rl.domain import Pose

from .concurrency import MoveTrack, cumulative_distances
from .geometry import (aircraft_polygon, collision_form_for_state, deck_polygon,
                       island_polygon, tow_footprint)
from .mission import MissionPlan, _deadline_report
from .simulator import DeckSimulatorV2, Frame


@dataclass(frozen=True)
class Disturbance:
    aircraft_id: str
    kind: str
    mode: str
    value: float


@dataclass(frozen=True)
class DynamicOptions:
    dt_min: float = 1 / 120
    reaction_seconds: float = 3.0
    max_delay_min: float = 10.0
    max_repairs: int = 40
    enable_reroute: bool = True
    max_wall_seconds: float = 45.0

    def __post_init__(self):
        for name in ('dt_min', 'max_wall_seconds'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('reaction_seconds', 'max_delay_min'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.max_repairs < 0:
            raise ValueError('max_repairs must be nonnegative')


@dataclass(frozen=True)
class DynamicEvent:
    time_min: float
    kind: str
    message: str
    aircraft_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DynamicConflict:
    time_min: float
    end_min: float
    aircraft_ids: tuple[str, str]
    x: float
    y: float
    distance_m: float | None
    resolved: bool = False
    action: str = ''
    detected_at_min: float = 0.0


@dataclass(frozen=True)
class DynamicAudit:
    feasible: bool
    min_clearance_m: float | None
    samples: int
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class PresetResult:
    disturbances: tuple[Disturbance, ...]
    note: str
    conflict_found: bool = False


@dataclass
class DynamicResult:
    baseline: MissionPlan
    plan: MissionPlan
    disturbances: tuple[Disturbance, ...]
    controlled: bool
    status: str
    events: tuple[DynamicEvent, ...]
    conflicts: tuple[DynamicConflict, ...]
    audit: DynamicAudit
    wall_seconds: float
    replan_count: int
    total_wait_min: float
    end_time_min: float
    _simulator: DeckSimulatorV2 = field(init=False, repr=False)

    def __post_init__(self):
        self._simulator = DeckSimulatorV2(self.plan)

    @property
    def makespan_min(self) -> float:
        return self.plan.makespan_min

    @property
    def unresolved_count(self) -> int:
        return sum(not item.resolved for item in self.conflicts)

    @property
    def finished_count(self) -> int:
        return sum(aircraft.launch_required and
                   self.plan.schedule.schedules[aircraft.id].launch_end_min is not None and
                   self.plan.schedule.schedules[aircraft.id].launch_end_min <= self.end_time_min + 1e-8
                   for aircraft in self.plan.scenario.fleet)

    def frame_at(self, time_min: float) -> Frame:
        if not math.isfinite(time_min):
            raise ValueError('time_min must be finite')
        return self._simulator.frame_at(max(0.0, min(time_min, self.end_time_min)))


class _Stopped(Exception):
    pass


class _Budget:
    def __init__(self, options, cancel):
        self.start = time.perf_counter()
        self.options = options
        self.cancel = cancel

    def check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise _Stopped('cancelled')
        if time.perf_counter() - self.start > self.options.max_wall_seconds:
            raise _Stopped('budget')


@dataclass
class _Activity:
    key: str
    aircraft: str
    kind: str
    start: float
    duration: float
    floor: float

    @property
    def end(self):
        return self.start + self.duration


class _Timeline:
    """Preserve original releases and resource lanes; only shift the future."""
    def __init__(self, plan):
        self.plan = copy.deepcopy(plan)
        self.activities: dict[str, _Activity] = {}
        self.own_edges: list[tuple[str, str, float]] = []
        self.hard_edges: list[tuple[str, str, float]] = []
        self._build()

    def _add(self, key, aircraft, kind, start, end):
        self.activities[key] = _Activity(key, aircraft, kind, start, end - start, start)

    def _build(self):
        scenario = self.plan.scenario
        for aircraft in scenario.fleet:
            aid = aircraft.id
            row = self.plan.schedule.schedules[aid]
            for kind, start, end in (
                ('recovery', row.recovery_start_min, row.recovery_end_min),
                ('relocate', row.relocation_start_min, row.relocation_end_min),
                ('launch', row.launch_move_start_min, row.launch_move_end_min),
                ('takeoff', row.launch_start_min, row.launch_end_min),
            ):
                if start is not None and end is not None:
                    self._add(f'{kind}:{aid}', aid, kind, start, end)
            recovery = f'recovery:{aid}'
            tasks = []
            for task, start in row.task_starts.items():
                key = f'task:{aid}:{task}'
                tasks.append(key)
                self._add(key, aid, 'task', start, row.task_ends[task])
                self.own_edges.append((recovery, key, 0))
                for pred in scenario.task_rules.predecessors(task, row.task_starts):
                    self.own_edges.append((f'task:{aid}:{pred}', key, 0))
            previous = tasks or [recovery]
            for kind in ('relocate', 'launch', 'takeoff'):
                key = f'{kind}:{aid}'
                if key in self.activities:
                    self.own_edges.extend((pred, key, 0) for pred in previous)
                    previous = [key]
            # Arrival is an actual availability constraint even in the control.
            self.activities[recovery].floor = max(row.recovery_start_min, aircraft.arrival_time_min)
        # Freeze the baseline crew lane assignment. This retains capacities
        # without reassigning crews under work that is already in progress.
        resources: dict[str, list[_Activity]] = {}
        for activity in self.activities.values():
            if activity.kind == 'task':
                task = activity.key.split(':', 2)[2]
                resources.setdefault(scenario.task_rules.resource(task), []).append(activity)
        for resource, activities in resources.items():
            lanes = [None] * max(1, scenario.task_rules.capacities.get(resource, 1))
            for activity in sorted(activities, key=lambda a: (a.start, a.key)):
                lane = min(range(len(lanes)), key=lambda i: -math.inf if lanes[i] is None else lanes[i].end)
                if lanes[lane] is not None:
                    self.hard_edges.append((lanes[lane].key, activity.key, 0))
                lanes[lane] = activity
        recoveries = sorted((a for a in self.activities.values() if a.kind == 'recovery'), key=lambda a: (a.start, a.key))
        for left, right in zip(recoveries, recoveries[1:]):
            self.hard_edges.append((left.key, right.key, scenario.recovery_interval_min - left.duration))
        for activity in self.activities.values():
            if activity.kind == 'relocate':
                self.hard_edges.extend((a.key, activity.key, 0) for a in recoveries)
            if activity.kind == 'launch':
                for aircraft in scenario.fleet:
                    if not aircraft.launch_required:
                        continue
                    row = self.plan.schedule.schedules[aircraft.id]
                    keys = [f'task:{aircraft.id}:{task}' for task in row.task_starts] or [f'recovery:{aircraft.id}']
                    self.hard_edges.extend((key, activity.key, 0) for key in keys)
        # Preserve catapult/row entry order already certified by the reference.
        groups: dict[tuple, list[_Activity]] = {}
        for activity in self.activities.values():
            row = self.plan.schedule.schedules[activity.aircraft]
            if activity.kind == 'takeoff':
                groups.setdefault(('runway', row.runway_id), []).append(activity)
            if activity.kind == 'relocate':
                groups.setdefault(('recovery_row', scenario.slot_by_id[row.slot_id].row), []).append(activity)
            if activity.kind == 'launch':
                slot = scenario.slot_by_id[row.launch_slot_id or row.slot_id]
                groups.setdefault(('launch_row', slot.row), []).append(activity)
        for group, activities in groups.items():
            ordered = sorted(activities, key=lambda a: (a.start, a.key))
            for left, right in zip(ordered, ordered[1:]):
                source = f'takeoff:{left.aircraft}' if group[0] == 'runway' else left.key
                # Taxi may approach while the preceding aircraft launches;
                # the catapult itself is exclusive for the takeoff interval.
                # Full footprint reservations govern that taxi approach.
                target = right.key
                if source in self.activities and target in self.activities:
                    lag = min(0, self.activities[target].start - self.activities[source].end)
                    self.hard_edges.append((source, target, lag))

    def propagate(self, *, controlled, freeze=-math.inf, exempt=()):
        edges = self.own_edges + (self.hard_edges if controlled else [])
        exempt = set(exempt)
        old = {key: a.start for key, a in self.activities.items()}
        for activity in self.activities.values():
            activity.start = max(activity.start, activity.floor)
        for _ in range(len(self.activities) + 1):
            changed = False
            for source, target, lag in edges:
                left, right = self.activities[source], self.activities[target]
                required = left.end + lag
                if required > right.start + 1e-8:
                    if old[target] < freeze - 1e-8 and target not in exempt:
                        return False
                    right.start = required
                    changed = True
            if not changed:
                self.sync()
                return True
        return False

    def sync(self):
        rows = {}
        for aid, row in self.plan.schedule.schedules.items():
            changes = {}
            for kind, sfield, efield in (
                ('recovery', 'recovery_start_min', 'recovery_end_min'),
                ('relocate', 'relocation_start_min', 'relocation_end_min'),
                ('launch', 'launch_move_start_min', 'launch_move_end_min'),
                ('takeoff', 'launch_start_min', 'launch_end_min'),
            ):
                activity = self.activities.get(f'{kind}:{aid}')
                if activity is None:
                    continue
                changes[sfield], changes[efield] = activity.start, activity.end
                if kind != 'takeoff':
                    key = f'{kind}:{aid}'
                    if key in self.plan.movements:
                        self.plan.movements[key] = replace(self.plan.movements[key], start_min=activity.start, end_min=activity.end)
            starts = {task: self.activities[f'task:{aid}:{task}'].start for task in row.task_starts}
            ends = {task: self.activities[f'task:{aid}:{task}'].end for task in row.task_starts}
            support_end = max([changes['recovery_end_min']] + list(ends.values()))
            finish = changes.get('launch_end_min', support_end)
            rows[aid] = replace(row, **changes, task_starts=starts, task_ends=ends,
                                support_end_min=support_end, finish_min=finish)
        self.plan.schedule.schedules = rows
        self.plan.makespan_min = max(row.finish_min for row in rows.values())
        self.plan.schedule.makespan_min = self.plan.makespan_min
        self.plan.deadlines = _deadline_report(self.plan.scenario, self.plan.schedule)


class _Occupancy:
    def __init__(self, plan, options):
        self.plan = plan
        self.scenario = plan.scenario
        self.simulator = DeckSimulatorV2(plan)
        self.options = options
        self.deck = deck_polygon(self.scenario)
        self.island = island_polygon(self.scenario)
        self.radii = {}
        for type_name, definition in self.scenario.aircraft_types.items():
            outlines = definition.outline_points_m + definition.unfolded_outline_points_m
            radius = max((math.hypot(x, y) for x, y in outlines), default=.5 * math.hypot(definition.length_m, max(definition.width_m, definition.unfolded_span_m)))
            self.radii[type_name] = radius + self.scenario.tow_collision_radius_m + self.scenario.clearance_m
        speeds = [m.length_m / max(m.duration_min, 1e-6) for m in plan.movements.values()]
        for aid, poses in plan.takeoff_tracks.items():
            row = plan.schedule.schedules[aid]
            if row.launch_start_min is not None and row.launch_end_min > row.launch_start_min:
                speeds.append(cumulative_distances(poses)[-1] / (row.launch_end_min - row.launch_start_min))
        self.dt = min(options.dt_min, .75 / max(speeds, default=120))
        self.shape = lru_cache(maxsize=12000)(self._shape)

    def items(self, t):
        result = {}
        for definition in self.scenario.fleet:
            item, _ = self.simulator._aircraft_frame(definition.id, self.plan.schedule.schedules[definition.id], t)
            if item.x is not None:
                result[definition.id] = item
        # Deck occupants are permanent reservations, including unfolded wings.
        for occupant in self.scenario.deck_aircraft:
            from .simulator import AircraftFrame
            pose = self.scenario.slot_by_id[occupant.slot_id].pose
            result[occupant.id] = AircraftFrame(occupant.id, 'parked', pose.x, pose.y,
                pose.heading_deg, occupant.slot_id, None, wings=occupant.wings)
        return result

    def _shape(self, item):
        definition = self.scenario.aircraft_types[self.scenario.type_name_for(item.aircraft_id)]
        pose = Pose(item.x, item.y, item.heading_deg or 0)
        if item.state == 'relocating':
            return tow_footprint(definition, pose, self.scenario.tow_collision_radius_m,
                                 self.scenario.tow_collision_shape, form='folded')
        return aircraft_polygon(definition, pose, form=collision_form_for_state(
            item.state, self.scenario.collision_wings, wings=item.wings))

    def times(self, start=0.0, end=None):
        end = self.plan.makespan_min if end is None else end
        times = {max(0.0, start), end}
        spans = [(m.start_min, m.end_min) for m in self.plan.movements.values()]
        spans += [(r.launch_start_min, r.launch_end_min) for r in self.plan.schedule.schedules.values() if r.launch_start_min is not None]
        for left, right in spans:
            left, right = max(start, left), min(end, right)
            if right < left:
                continue
            steps = max(1, math.ceil((right - left) / self.dt))
            for i in range(steps + 1):
                times.add(left + (right - left) * i / steps)
            times.add(max(start, left - 1e-7))
            times.add(min(end, right + 1e-7))
        return sorted(t for t in times if start - 1e-8 <= t <= end + 1e-8)

    def scan(self, budget, *, start=0.0, end=None, first_only=False):
        minimum = math.inf
        issues: list[str] = []
        conflicts: dict[tuple[str, str], DynamicConflict] = {}
        samples = 0
        for t in self.times(start, end):
            budget.check()
            items = self.items(t)
            samples += 1
            moving = []
            for aid, item in items.items():
                # The V2 cap applies to taxi/tow movements. Catapult roll and
                # climb-out remain geometric reservations, outside that cap.
                if item.state in {'recovering', 'relocating', 'launch_taxi'}:
                    moving.append(aid)
                if item.state not in {'takeoff_roll', 'climb_out'}:
                    shape = self.shape(item)
                    if not self.deck.covers(shape) or shape.distance(self.island) < self.scenario.clearance_m - 1e-6:
                        text = f'{aid}: 甲板边界或舰岛间距校验未通过'
                        if text not in issues:
                            issues.append(text)
                            conflicts[(aid, '舰岛/边界')] = DynamicConflict(t, t, (aid, '舰岛/边界'), item.x, item.y, None, action=text)
            ids = sorted(items)
            for index, aid in enumerate(ids):
                left = items[aid]
                for bid in ids[index + 1:]:
                    right = items[bid]
                    threshold = self.radii[self.scenario.type_name_for(aid)] + self.radii[self.scenario.type_name_for(bid)]
                    center_gap = math.hypot(left.x - right.x, left.y - right.y)
                    if center_gap > threshold and center_gap - threshold >= minimum:
                        continue
                    gap = self.shape(left).distance(self.shape(right))
                    minimum = min(minimum, gap)
                    if gap < self.scenario.clearance_m - 1e-6:
                        pair = (aid, bid)
                        if pair in conflicts:
                            conflicts[pair] = replace(conflicts[pair], end_min=t, distance_m=min(gap, conflicts[pair].distance_m))
                        else:
                            conflicts[pair] = DynamicConflict(t, t, pair, (left.x + right.x) / 2,
                                (left.y + right.y) / 2, gap, action='安全间距不足')
            if len(moving) > self.scenario.max_concurrent_movements:
                pair = (moving[0], moving[-1])
                conflicts.setdefault(pair, DynamicConflict(t, t, pair, items[pair[0]].x,
                    items[pair[0]].y, None, action='超过地面运动并发上限'))
            if first_only and conflicts:
                break
        ordered = sorted(conflicts.values(), key=lambda c: c.time_min)
        if ordered:
            issues.extend(f'{c.aircraft_ids[0]} / {c.aircraft_ids[1]}: {c.action}' for c in ordered)
        return DynamicAudit(not issues, None if math.isinf(minimum) else minimum, samples, tuple(issues)), ordered


def _validate(plan, disturbances):
    if not plan.valid:
        raise ValueError('静态基准方案未通过校验')
    seen = set()
    for item in disturbances:
        if item.kind not in {'recovery', 'relocate', 'launch'} or plan.movement(item.aircraft_id, item.kind) is None:
            raise ValueError(f'{item.aircraft_id}: 不存在该运动阶段 {item.kind}')
        if item.mode not in {'delay', 'advance', 'speed'} or not math.isfinite(item.value):
            raise ValueError('偏差类型或数值无效')
        if item.mode == 'speed' and not .25 <= item.value <= 1.2:
            raise ValueError('速度倍率范围为 0.25～1.20（实验模型范围）')
        if item.mode != 'speed' and not 0 <= item.value <= 600:
            raise ValueError('提前/延迟范围为 0～600 秒')
        key = (item.aircraft_id, item.kind)
        if key in seen:
            raise ValueError('同一飞机同一阶段只允许一条偏差，请先删除旧设置')
        seen.add(key)


def _deviation_time(timeline, item):
    activity = timeline.activities[f'{item.kind}:{item.aircraft_id}']
    if item.mode != 'advance':
        return activity.start
    own_ready = max((timeline.activities[source].end + lag for source, target, lag in timeline.own_edges if target == activity.key), default=0)
    if item.kind == 'recovery':
        own_ready = max(own_ready, timeline.plan.scenario.aircraft_by_id[item.aircraft_id].arrival_time_min)
    return max(0, own_ready, activity.start - item.value / 60)


def _candidate_keys(timeline, conflict, freeze):
    # A stationary endpoint may be repaired only by delaying its *unstarted*
    # incoming movement. An aircraft already parked is never teleported away.
    candidates = []
    for activity in timeline.activities.values():
        if activity.aircraft not in conflict.aircraft_ids or activity.kind not in {'recovery', 'relocate', 'launch', 'takeoff'}:
            continue
        if activity.start < freeze - 1e-8 or activity.start > conflict.time_min + 1e-6:
            continue
        later = [a for a in timeline.activities.values() if a.aircraft == activity.aircraft and a.kind in {'recovery', 'relocate', 'launch', 'takeoff'} and a.start > activity.start + 1e-8]
        if activity.end < conflict.time_min and later and min(a.start for a in later) <= conflict.time_min:
            continue
        candidates.append(activity)
    scenario = timeline.plan.scenario
    return [a.key for a in sorted(candidates, key=lambda a: (
        scenario.aircraft_by_id[a.aircraft].priority, -a.start, a.key))]


def _idle_gaps(timeline):
    """Stationary gaps keyed by stage, without duplicate downstream shifts."""
    gaps = {}
    for aircraft in timeline.plan.scenario.fleet:
        aid = aircraft.id
        gaps[f'recovery:{aid}'] = max(0, timeline.activities[f'recovery:{aid}'].start - aircraft.arrival_time_min)
        incoming = timeline.activities[f'recovery:{aid}'].end
        tasks = sorted((a.start, a.end, a.key) for a in timeline.activities.values()
                       if a.aircraft == aid and a.kind == 'task')
        for start, end, key in tasks:
            gaps[key] = max(0, start - incoming)
            incoming = max(incoming, end)
        for kind in ('relocate', 'launch', 'takeoff'):
            activity = timeline.activities.get(f'{kind}:{aid}')
            if activity is not None:
                gaps[activity.key] = max(0, activity.start - incoming)
                incoming = activity.end
    return gaps


def _added_wait(before, after):
    old = _idle_gaps(before)
    return sum(max(0, value - old.get(key, 0)) for key, value in _idle_gaps(after).items())


def _try_wait(timeline, key, conflict, freeze, options, budget):
    original = timeline.activities[key]
    # Bounded sampled earliest feasible release. Check the complete aircraft
    # history as well as both endpoints, so an unsafe wait is never accepted.
    step = max(options.dt_min, .05)
    # Dense near the current release, coarser farther away; event boundaries
    # are also probed. Keep time for alternate priority / route searches.
    offsets = {min(i * step, options.max_delay_min) for i in range(1, 11)}
    offsets.update(i * .5 for i in range(1, math.ceil(options.max_delay_min / .5) + 1)
                   if i * .5 <= options.max_delay_min)
    offsets.add(options.max_delay_min)
    for activity in timeline.activities.values():
        if activity.aircraft in conflict.aircraft_ids and activity.aircraft != original.aircraft:
            offsets.add(activity.end + step - original.start)
    for offset in sorted(v for v in offsets if 0 < v <= options.max_delay_min):
        budget.check()
        trial = copy.deepcopy(timeline)
        candidate = trial.activities[key]
        candidate.start += offset
        candidate.floor = candidate.start
        if not trial.propagate(controlled=True, freeze=freeze):
            continue
        if trial.plan.makespan_min > trial.plan.scenario.max_time_min:
            break
        occupancy = _Occupancy(trial.plan, options)
        _, remaining = occupancy.scan(budget, start=max(0, freeze - options.reaction_seconds / 60),
                                      end=min(trial.plan.makespan_min, conflict.end_min + options.dt_min), first_only=True)
        if not remaining:
            return trial, candidate.start - original.start
        # A different earlier conflict needs a different local ordering.
        if remaining[0].time_min < conflict.time_min - .1:
            break
    return None


def _try_reroute(timeline, key, freeze, options, budget):
    """SIPP on curvature-valid edges; no intermediate stopping is permitted.

    All edge reservations include moving/parked footprints. The assembled
    movement and terminal occupancy receive a separate full-plan audit.
    """
    from .path_network import build_taxi_network, build_tow_network, NetworkEdge
    from .sipp import TimedEdge, sipp_plan
    activity = timeline.activities[key]
    if activity.kind not in {'relocate', 'launch'} or activity.start < freeze - 1e-8:
        return None
    movement = timeline.plan.movements[key]
    if movement.length_m <= 1e-8:
        return None
    scenario = timeline.plan.scenario
    aircraft = scenario.aircraft_by_id[activity.aircraft]
    budget.check()
    network = (build_tow_network(scenario, aircraft.type_name) if activity.kind == 'relocate'
               else build_taxi_network(scenario, aircraft.type_name, wings=scenario.collision_wings))
    budget.check()
    nodes = dict(network.nodes)
    nodes['dynamic:start'], nodes['dynamic:goal'] = movement.poses[0], movement.poses[-1]
    edges = {name: list(outgoing) for name, outgoing in network.edges.items()}
    edges['dynamic:start'], edges['dynamic:goal'] = [], []
    # Preserve runway alignment by reconnecting only to the final straight
    # section of the baseline launch path, never a side-on runway shortcut.
    suffix = ()
    if activity.kind == 'launch' and len(movement.poses) > 2:
        need = max(scenario.launch_final_straight_m, 5.0)
        length = 0.0
        cut = len(movement.poses) - 1
        while cut > 0 and length < need:
            p, q = movement.poses[cut - 1:cut + 1]
            length += math.hypot(p.x - q.x, p.y - q.y)
            cut -= 1
        suffix = movement.poses[cut:]
        nodes['dynamic:goal'] = suffix[0]
    for name, pose in list(network.nodes.items()):
        for source, target in [('dynamic:start', name), (name, 'dynamic:goal')]:
            curve = network._connector(nodes[source], nodes[target])
            if curve.length_m < 150 and network._curve_ok(curve, ()):
                edges[source].append(NetworkEdge(source, target, curve.poses, curve.length_m))
    speed = movement.length_m / movement.duration_min
    occupancy = _Occupancy(timeline.plan, options)
    aid = activity.aircraft
    base_item = occupancy.items(activity.start + 1e-7).get(aid)
    if base_item is None:
        return None
    start, horizon = activity.start, min(activity.start + options.max_delay_min + 4, scenario.max_time_min)

    def clear_pose(pose, t):
        budget.check()
        item = replace(base_item, x=pose.x, y=pose.y, heading_deg=pose.heading_deg)
        footprint = occupancy.shape(item)
        for other_id, other in occupancy.items(t).items():
            if other_id != aid and footprint.distance(occupancy.shape(other)) < scenario.clearance_m + .05:
                return False
        return True

    # Shrink unsafe sampled transitions. Intermediate nodes are transit-only;
    # start waiting is checked over its whole sampled interval.
    safe = {}
    for name, pose in nodes.items():
        budget.check()
        intervals, begin = [], None
        count = math.ceil((horizon - start) / options.dt_min)
        for i in range(count + 1):
            at = min(horizon, start + i * options.dt_min)
            ok = clear_pose(pose, at)
            if ok and begin is None:
                begin = at
            if begin is not None and (not ok or i == count):
                end = at - options.dt_min if not ok else at
                if end >= begin:
                    intervals.append((begin, end))
                begin = None
        safe[name] = tuple(intervals)
    timed = {name: [TimedEdge(edge.start, edge.goal, edge.length_m / speed, edge) for edge in outgoing]
             for name, outgoing in edges.items()}

    def edge_clear(edge, depart):
        data = edge.payload
        track = MoveTrack(aid, activity.kind, data.poses, data.length_m, depart, depart + edge.duration)
        steps = max(1, math.ceil(edge.duration / occupancy.dt))
        for i in range(steps + 1):
            t = depart + edge.duration * i / steps
            if not clear_pose(track.pose_at(t), t):
                return False
        return True

    route = sipp_plan('dynamic:start', 'dynamic:goal', timed, safe, start,
        edge_clear=edge_clear, wait_allowed={'dynamic:start'}, time_step=.05,
        max_expansions=1600,
        heuristic=lambda name: math.hypot(nodes[name].x - nodes['dynamic:goal'].x,
                                          nodes[name].y - nodes['dynamic:goal'].y) / speed)
    if not route:
        return None
    poses = []
    for part in route:
        poses.extend(part.edge.payload.poses if not poses else part.edge.payload.poses[1:])
    if suffix:
        poses.extend(suffix[1:])
    length = cumulative_distances(tuple(poses))[-1]
    trial = copy.deepcopy(timeline)
    candidate = trial.activities[key]
    candidate.start = route[0].depart
    candidate.floor = candidate.start
    candidate.duration = length / speed
    trial.plan.movements[key] = replace(movement, poses=tuple(poses), length_m=length,
        node_ids=tuple([part.edge.start for part in route] + ['dynamic:goal']))
    if not trial.propagate(controlled=True, freeze=freeze):
        return None
    if trial.plan.makespan_min > scenario.max_time_min:
        return None
    # Includes the protected final straight, endpoint occupation and waiting.
    _, remaining = _Occupancy(trial.plan, options).scan(budget, start=max(0, freeze - options.reaction_seconds / 60), first_only=True)
    return (trial, max(0, candidate.start - activity.start)) if not remaining else None


def run_dynamic_experiment(plan: MissionPlan, disturbances, *, controlled=True,
                           options=None, progress=None, cancel=None) -> DynamicResult:
    options = options or DynamicOptions()
    disturbances = tuple(disturbances)
    _validate(plan, disturbances)
    baseline = copy.deepcopy(plan)
    timeline = _Timeline(plan)
    budget = _Budget(options, cancel)
    events, history = [], []
    repairs, wait = 0, 0.0
    now, end, status = 0.0, 0.0, 'completed'
    audit = DynamicAudit(False, None, 0, ('实验尚未完成',))

    def emit(kind, message, ids=(), at=None):
        events.append(DynamicEvent(now if at is None else at, kind, message, tuple(ids)))
        if progress:
            progress(message)

    try:
        budget.check()
        pending = list(disturbances)
        emit('start', '开始执行偏差实验；已执行轨迹与进行中的运动保持不变')
        while pending:
            budget.check()
            item = min(pending, key=lambda d: _deviation_time(timeline, d))
            pending.remove(item)
            now = max(now, _deviation_time(timeline, item))
            key = f'{item.kind}:{item.aircraft_id}'
            activity = timeline.activities[key]
            previous_start = activity.start
            if item.mode == 'delay':
                activity.start += item.value / 60
                activity.floor = activity.start
                detail = f'延迟 {item.value:g} 秒'
            elif item.mode == 'advance':
                activity.start = now
                activity.floor = now
                detail = f'请求提前 {item.value:g} 秒，实际提前 {(previous_start-now)*60:.1f} 秒'
            else:
                activity.duration /= item.value
                detail = f'速度变为计划的 {item.value * 100:g}%（持续本阶段）'
            emit('deviation', f'{item.aircraft_id} / {item.kind}：{detail}', (item.aircraft_id,))
            freeze = now + options.reaction_seconds / 60
            if not timeline.propagate(controlled=False, freeze=now, exempt=(key,)):
                status = 'blocked'
                emit('blocked', '任务先后关系无法在保留执行历史的条件下接续')
                break
            occupancy = _Occupancy(timeline.plan, options)
            predicted_audit, predicted = occupancy.scan(budget, start=now)
            for conflict in predicted:
                history.append(replace(conflict, detected_at_min=now))
                emit('prediction', f'预测 {conflict.aircraft_ids[0]} / {conflict.aircraft_ids[1]} 在 {conflict.time_min:.3f} 分钟发生冲突', conflict.aircraft_ids)
            if not controlled:
                # Once the forecast reaches a conflict, later deviations are
                # not executed or logged as if the aircraft passed through it.
                next_trigger = min((_deviation_time(timeline, d) for d in pending), default=math.inf)
                if predicted and predicted[0].time_min <= next_trigger:
                    status = 'unsafe'
                    end = max(0, predicted[0].time_min - options.dt_min)
                    audit = predicted_audit
                    emit('unsafe', '预测执行存在未解决冲突，回放截断于冲突前')
                    break
                continue
            before = {k: a.start for k, a in timeline.activities.items()}
            actions = []
            dependency_trial = copy.deepcopy(timeline)
            if not dependency_trial.propagate(controlled=True, freeze=freeze, exempt=(key,)):
                status = 'blocked'
                emit('blocked', '资源或阶段约束需要改变已经提交的动作，暂停实验')
                break
            shifts = [max(0, a.start - before[k]) for k, a in dependency_trial.activities.items()
                      if a.kind in {'recovery', 'relocate', 'launch', 'takeoff'} and k != key]
            if any(shifts):
                repairs += 1
                wait += _added_wait(timeline, dependency_trial)
                emit('retime', '更新回收顺序、保障资源、阶段屏障和后续放行时间')
                old_gaps = _idle_gaps(timeline)
                for activity_key, gap in _idle_gaps(dependency_trial).items():
                    added = gap - old_gaps.get(activity_key, 0)
                    activity = dependency_trial.activities[activity_key]
                    if added > 1e-6 and activity.start > before[activity_key] + 1e-6:
                        stage = {'recovery': '回收滑行', 'relocate': '转运', 'launch': '起飞滑行',
                                 'takeoff': '起飞', 'task': '保障任务'}[activity.kind]
                        message = f'{activity.aircraft} / {stage}：增加等待 {added * 60:.1f} 秒，放行时刻 {activity.start:.3f} 分钟'
                        actions.append(message)
                        emit('wait', message, (activity.aircraft,))
            timeline = dependency_trial
            while True:
                budget.check()
                audit, remaining = _Occupancy(timeline.plan, options).scan(budget, start=now)
                if not remaining:
                    break
                conflict = remaining[0]
                if not any(c.aircraft_ids == conflict.aircraft_ids and not c.resolved for c in history):
                    history.append(replace(conflict, detected_at_min=now))
                if repairs >= options.max_repairs:
                    status = 'blocked'
                    emit('blocked', '达到局部修复次数上限，未找到可执行的后续方案')
                    break
                keys = _candidate_keys(timeline, conflict, freeze)
                solution, selected, method = None, None, 'wait'
                for candidate in keys:
                    solution = _try_wait(timeline, candidate, conflict, freeze, options, budget)
                    if solution:
                        selected = candidate
                        break
                if solution is None and options.enable_reroute:
                    for candidate in keys:
                        emit('search', f'{candidate}：尝试 SIPP 局部时空绕行')
                        solution = _try_reroute(timeline, candidate, freeze, options, budget)
                        if solution:
                            selected, method = candidate, 'reroute'
                            break
                if solution is None:
                    status = 'blocked'
                    emit('blocked', '在当前预约、等待与局部搜索范围内未找到安全接续；停止在本次决策时刻')
                    break
                previous = timeline
                timeline, added_wait = solution
                repairs += 1
                wait += _added_wait(previous, timeline)
                message = f'{selected}：' + ('局部路线已更新' if method == 'reroute' else f'在出发位等待 {added_wait * 60:.1f} 秒后放行')
                actions.append(message)
                emit(method, message, (timeline.activities[selected].aircraft,))
            if status == 'blocked':
                break
            history = [replace(c, resolved=True, action='；'.join(actions) or '后续占用校验通过，原预测已解除') if not c.resolved else c for c in history]
        if status == 'completed':
            audit, remaining = _Occupancy(timeline.plan, options).scan(budget)
            if timeline.plan.makespan_min > timeline.plan.scenario.max_time_min:
                status = 'blocked'
                end = now
                emit('blocked', '后续任务超出当前场景的规划时间上限')
                audit = replace(audit, feasible=False, issues=audit.issues + ('超出规划时间上限',))
            elif remaining:
                status = 'unsafe' if not controlled else 'blocked'
                for conflict in remaining:
                    if not any(c.aircraft_ids == conflict.aircraft_ids and not c.resolved for c in history):
                        history.append(replace(conflict, detected_at_min=now))
                # The comparison can show the first conflict, but never play
                # an aircraft through an already known collision.
                end = max(0, remaining[0].time_min - options.dt_min) if not controlled else now
                emit('unsafe' if not controlled else 'blocked', '预测执行存在未解决冲突，回放截断于冲突前' if not controlled else '执行校验未通过，保留安全前缀')
            else:
                end = timeline.plan.makespan_min
                history = [replace(c, resolved=True,
                    action='后续执行偏差使该预测不再成立，最终执行校验通过')
                    if not c.resolved else c for c in history]
                emit('completed', '本次实验完成，采样执行校验通过', at=end)
        elif status != 'unsafe':
            end = now
    except _Stopped as exc:
        status = 'cancelled' if str(exc) == 'cancelled' else 'blocked'
        end = now
        emit(status, '实验已取消' if status == 'cancelled' else '达到计算时间上限；尚未验证的后续轨迹不予回放')
    if status != 'completed':
        audit = replace(audit, feasible=False, issues=tuple(dict.fromkeys(audit.issues + (events[-1].message,))))
    timeline.plan.valid = status == 'completed' and audit.feasible
    timeline.plan.issues = audit.issues
    timeline.plan.schedule.solver = 'dynamic-reservations-sipp' if controlled else 'perturbed-reference'
    return DynamicResult(baseline, timeline.plan, disturbances, controlled, status,
        tuple(sorted(events, key=lambda e: e.time_min)), tuple(history), audit,
        time.perf_counter() - budget.start, repairs, wait, end)


def make_preset(plan: MissionPlan, name: str, *, progress=None, cancel=None) -> PresetResult:
    if name not in {'mild', 'conflict', 'multi'}:
        raise ValueError('未知预设情景')
    moves = sorted((m for m in plan.movements.values() if m.kind in {'relocate', 'launch'}), key=lambda m: m.start_min)
    if not moves:
        moves = sorted(plan.movements.values(), key=lambda m: m.start_min)
    if not moves:
        return PresetResult((), '基准方案没有可设置偏差的运动阶段')
    first = moves[0]
    if name == 'mild':
        return PresetResult((Disturbance(first.aircraft_id, first.kind, 'delay', 15),), '单架飞机延迟 15 秒；是否产生冲突由实际执行检查决定')
    if name == 'multi':
        chosen, seen = [], set()
        for movement in moves:
            if movement.aircraft_id not in seen:
                chosen.append(Disturbance(movement.aircraft_id, movement.kind,
                    'delay' if len(chosen) % 2 == 0 else 'speed', 30 if len(chosen) % 2 == 0 else .8))
                seen.add(movement.aircraft_id)
            if len(chosen) >= 3:
                break
        return PresetResult(tuple(chosen), '最多三架飞机分别延迟或减速；不预设一定发生冲突')
    if len(plan.scenario.fleet) < 2 and not plan.scenario.deck_aircraft:
        return PresetResult((), '只有一架飞机，无法构造多机占用冲突')
    # Delay a shared-corridor trajectory so its geometric crossing aligns with
    # another trajectory. Verify every candidate; never promise a conflict.
    from shapely.geometry import LineString
    candidates = []
    for left in moves:
        line_left = LineString([(p.x, p.y) for p in left.poses])
        for right in plan.movements.values():
            if right.aircraft_id == left.aircraft_id:
                continue
            line_right = LineString([(p.x, p.y) for p in right.poses])
            if line_left.distance(line_right) > 18:
                continue
            from shapely.ops import nearest_points
            p, q = nearest_points(line_left, line_right)
            left_at = left.start_min + line_left.project(p, normalized=True) * left.duration_min
            right_at = right.start_min + line_right.project(q, normalized=True) * right.duration_min
            delta = right_at - left_at
            if .05 < delta <= 10:
                candidates.append((delta, left))
    # Prefer deviations discovered before launch: more affected aircraft are
    # still parked and can obey a safe release decision at that point.
    candidates.sort(key=lambda pair: ({'relocate': 0, 'recovery': 1, 'launch': 2}.get(pair[1].kind, 3), pair[0]))
    preset_start = time.perf_counter()
    for delay, movement in candidates[:16]:
        if cancel is not None and cancel.is_set():
            return PresetResult((), '情景搜索已取消')
        if time.perf_counter() - preset_start > 20:
            break
        if progress:
            progress(f'正在验证 {movement.aircraft_id} 的共用通道偏差…')
        disturbance = Disturbance(movement.aircraft_id, movement.kind, 'delay', delay * 60)
        result = run_dynamic_experiment(plan, (disturbance,), controlled=False,
            options=DynamicOptions(dt_min=1/60, max_wall_seconds=5, enable_reroute=False), cancel=cancel)
        if result.status == 'unsafe' and result.conflicts:
            return PresetResult((disturbance,), f'已验证：{movement.aircraft_id} 延迟 {delay*60:.1f} 秒将产生预测占用冲突', True)
    return PresetResult((Disturbance(first.aircraft_id, first.kind, 'delay', 30),),
        '在本次有限搜索中未找到经过验证的冲突情景；已设置普通延迟 30 秒，不保证产生冲突')


def export_dynamic_result(result: DynamicResult, output_dir) -> dict[str, Path]:
    from .pipeline import _movement_payload, _schedule_payload
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = output / 'dynamic_experiment.json'
    payload = {
        'scenario': result.plan.scenario.name, 'status': result.status,
        'controlled': result.controlled, 'disturbances': [asdict(d) for d in result.disturbances],
        'baseline_makespan_min': result.baseline.makespan_min,
        'makespan_min': result.makespan_min, 'end_time_min': result.end_time_min,
        'replan_count': result.replan_count, 'total_wait_min': result.total_wait_min,
        'unresolved_count': result.unresolved_count, 'audit': asdict(result.audit),
        'audit_scope': 'candidate_plan_including_predicted_future',
        'deadlines': None if result.plan.deadlines is None else result.plan.deadlines.as_dict(),
        'events': [asdict(e) for e in result.events], 'conflicts': [asdict(c) for c in result.conflicts],
        'validation': '离散轮廓与占用采样校验；不构成连续物理安全证明',
        'execution_model': '任务开始前/开始时的单次偏差；不支持任意中途偏航与应急制动',
    }
    summary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    paths = {'summary': summary}
    for label, plan in [('baseline', result.baseline), ('dynamic', result.plan)]:
        path = output / f'{label}_plan.json'
        path.write_text(json.dumps({
            'scenario': plan.scenario.name, 'makespan_min': plan.makespan_min,
            'valid': plan.valid, 'schedule': {aid: _schedule_payload(row) for aid, row in plan.schedule.schedules.items()},
            'movements': {key: _movement_payload(m) for key, m in plan.movements.items()},
            'replay_end_min': plan.makespan_min if label == 'baseline' else result.end_time_min,
        }, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        paths[label] = path
    frames = output / 'dynamic_frames.csv'
    with frames.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time_min', 'aircraft_id', 'state', 'x_m', 'y_m', 'heading_deg'])
        steps = math.ceil(result.end_time_min / .05)
        for index in range(steps + 1):
            frame = result.frame_at(min(result.end_time_min, index * .05))
            for aid, item in frame.aircraft.items():
                writer.writerow([frame.time_min, aid, item.state, item.x, item.y, item.heading_deg])
    paths['frames'] = frames
    return paths
