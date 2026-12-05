"""Engine state and exhaust-clearance checks for ground operation timelines."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math

from shapely.affinity import rotate, translate
from shapely.geometry import box

from .geometry import aircraft_polygon


DEFAULT_REAR_DISTANCE_M = 20.


@dataclass(frozen=True)
class EngineAction:
    kind: str
    start_min: float
    end_min: float
    site: str | None = None


def rear_clearance(aircraft_type, pose, *, wing_form='unfolded', distance_m=DEFAULT_REAR_DISTANCE_M, from_center=False):
    """The protected rectangle begins at the current tail, at fixed folded width."""
    from deck_rl.domain import Pose

    tail = (0. if from_center else
            aircraft_polygon(aircraft_type, Pose(0., 0., 0.), form=wing_form).bounds[0])
    half_width = aircraft_type.outline_width_for('folded') / 2.
    return _rear_rectangle(tail, half_width, distance_m, pose.x, pose.y, pose.heading_deg)


@lru_cache(maxsize=2048)
def _rear_rectangle(tail, half_width, distance_m, x, y, heading):
    region = box(tail - distance_m, -half_width, tail, half_width)
    return translate(rotate(region, heading, origin=(0., 0.)), x, y)


EPS = 1e-8


def swept_outline(left, right, outline):
    """Enclose translation and shortest-angle rotation between replay poses."""
    if left is None or right is None:
        known = left or right
        return outline(*known) if known else None
    a = outline(*left)
    if left == right:
        return a
    b = outline(*right)
    pa, pb = left[0], right[0]
    radius = max(math.hypot(x-pa.x, y-pa.y) for x,y in a.exterior.coords)
    angle = math.radians(abs((pb.heading_deg-pa.heading_deg+180)%360-180))
    return a.union(b).convex_hull.buffer(radius*(1-math.cos(angle*.5)) + EPS)


def _centered_rear_radius(aircraft_type):
    return math.hypot(DEFAULT_REAR_DISTANCE_M, aircraft_type.outline_width_for('folded') / 2)


def centered_rear_parking_core(aircraft_type, pose):
    """Interior shared by endpoints within the parking and heading tolerances."""
    # Allow 1 mm of translation and 1 microradian of rotation, both larger than
    # the parking-centre (1e-5 m) and connector-heading (1e-7 rad) tolerances.
    inset = .001 + _centered_rear_radius(aircraft_type) * 1e-6
    return rear_clearance(aircraft_type, pose, from_center=True).buffer(-inset)


def centered_rear_path_clear(aircraft_type, poses, obstacles):
    """Test the same continuous rear sweeps, constructing only those near an obstacle."""
    radius = _centered_rear_radius(aircraft_type)
    obstacles_with_bounds = [(obstacle, obstacle.bounds) for obstacle in obstacles]

    def outline(pose, form):
        return rear_clearance(aircraft_type, pose, wing_form=form, from_center=True)

    previous = poses[0]
    for current in poses[1:] or (previous,):
        angle = math.radians(abs((current.heading_deg - previous.heading_deg + 180) % 360 - 180))
        # Endpoint hull fits within one radius of the centre segment. Include the
        # rotational padding used by swept_outline and round the box outwards.
        reach = radius + radius * (1 - math.cos(angle * .5)) + 2 * EPS
        min_x = math.nextafter(min(previous.x, current.x) - reach, -math.inf)
        max_x = math.nextafter(max(previous.x, current.x) + reach, math.inf)
        min_y = math.nextafter(min(previous.y, current.y) - reach, -math.inf)
        max_y = math.nextafter(max(previous.y, current.y) + reach, math.inf)
        sweep = None
        for obstacle, (left, bottom, right, top) in obstacles_with_bounds:
            if right < min_x or top < min_y or left > max_x or bottom > max_y:
                continue
            if sweep is None:
                sweep = swept_outline((previous, 'unfolded'), (current, 'unfolded'), outline)
            if sweep.intersects(obstacle):
                return False
        previous = current
    return True


def engine_intervals(enter_min, leave_min, actions, warm_sites, *, initial_on=True):
    """Validate state transitions and return half-open protected intervals.

    Shutdown protects until completion. A warm-up both starts protection and
    blocks self-powered motion until it finishes.
    """
    actions = sorted(actions, key=lambda action: action.start_min)
    active = bool(initial_on)
    on_since = enter_min if active else None
    available = enter_min
    intervals = []
    for action in actions:
        start, end = action.start_min, action.end_min
        if not (math.isfinite(start) and math.isfinite(end) and available <= start + EPS
                and start < end <= leave_min + EPS):
            raise ValueError('engine action is outside the ground interval or overlaps another engine action')
        if action.kind == 'shutdown':
            if not active or abs(end - start - 1.) > 1e-7:
                raise ValueError('shutdown needs one minute with the engine on')
            assert on_since is not None
            intervals.append((on_since, end))
            active = False
            on_since = None
        elif action.kind == 'warmup':
            if active or action.site not in warm_sites or abs(end - start - 3.) > 1e-7:
                raise ValueError('warm-up needs three minutes at a declared warm-up site with the engine off')
            active, on_since = True, start
        else:
            raise ValueError(f'unsupported engine action {action.kind}')
        available = end
    if active:
        assert on_since is not None
        intervals.append((on_since, leave_min))
    return tuple(intervals)


def motion_state_issues(moves, enter_min, leave_min, actions, warm_sites, *, initial_on=True):
    """Require a complete event chain for the engine state declared by each leg."""
    protected = engine_intervals(
        enter_min, leave_min, actions, warm_sites, initial_on=initial_on)
    issues = []
    for move in moves:
        start, end = move.start_min, move.end_min
        if any(min(a.end_min, end) > max(a.start_min, start) + 1e-8 for a in actions):
            issues.append(f'{move.kind}: engine action overlaps movement')
        if move.engine_on and not any(a <= start + EPS and end <= b + EPS for a, b in protected):
            issues.append(f'{move.kind}: no continuous engine-on interval for self-powered motion')
        if move.engine_on is False and any(min(b, end) > max(a, start) + 1e-8 for a, b in protected):
            issues.append(f'{move.kind}: towing begins before the engine has completed shutdown')
    return issues


def audit_ground_engine_states(plan, events):
    """Check the actual movement chain and stand occupancy at engine transitions."""
    from .simulator import DeckSimulatorV2

    scene = plan.scenario
    warm_sites = declared_warm_sites(scene)
    simulator = DeckSimulatorV2(plan)
    issues, windows = [], {}
    initial_states = plan.batch_context.get('initial_engine_on', {})
    for aid, row in plan.schedule.schedules.items():
        departing = scene.aircraft_by_id[aid].launch_required
        actions = tuple(events.get(aid, ()))
        initial_on = (initial_states.get(aid, True)
                      if isinstance(initial_states, dict) else bool(initial_states))
        if departing:
            if row.launch_start_min is None or row.launch_end_min is None:
                issues.append(f'{aid}: missing departure time for engine-state audit')
                continue
            fraction = plan.takeoff_roll_fraction[aid]
            leave = row.launch_start_min + (row.launch_end_min - row.launch_start_min) * fraction
        else:
            leave = plan.makespan_min
            if any(action.kind == 'warmup' for action in actions):
                issues.append(f'{aid}: aircraft retained on deck has a departure warm-up')
        moves = [move for move in plan.movements.values() if move.aircraft_id == aid]
        try:
            windows[aid] = engine_intervals(
                row.recovery_start_min, leave, actions, warm_sites, initial_on=initial_on)
            issues.extend(f'{aid}/{issue}' for issue in motion_state_issues(moves, row.recovery_start_min,
                leave, actions, warm_sites, initial_on=initial_on))
        except ValueError as error:
            issues.append(f'{aid}: {error}')
            continue
        if departing and not any(start <= row.launch_start_min + EPS <= end + EPS
                                 for start, end in windows[aid]):
            issues.append(f'{aid}: engine is off at the start of flight')
        for action in actions:
            if action.kind != 'warmup':
                continue
            frame, _ = simulator._batch_aircraft_frame(aid, (action.start_min + action.end_min) * .5)
            position = scene.slot_by_id[action.site].pose
            if frame.x is None or math.hypot(frame.x - position.x, frame.y - position.y) > 1e-5:
                issues.append(f'{aid}: warm-up action does not occupy its declared stand')
    return dict(status='FAIL' if issues else 'PASS', issues=issues, protected_windows=windows)


def _rear_times(plan, protected_windows):
    scene = plan.scenario
    times = {t for windows in protected_windows.values() for window in windows for t in window}
    for move in plan.movements.values():
        times.update((move.start_min, move.end_min))
        cursor = 0.
        distances = []
        for left, right in zip(move.poses, move.poses[1:]):
            cursor += math.hypot(right.x-left.x, right.y-left.y)
            distances.append(cursor)
        if cursor > EPS:
            times.update(move.start_min + step / cursor * move.duration_min for step in distances)
    for task in plan.wing_tasks:
        times.update((task.start_min, task.end_min))
    for aid, row in plan.schedule.schedules.items():
        if row.launch_start_min is not None:
            duration = row.launch_end_min-row.launch_start_min
            count = len(plan.takeoff_tracks.get(aid, ()))
            times.update((row.launch_start_min, row.launch_end_min))
            times.update(row.launch_start_min+duration*i/max(1,count-1) for i in range(count))
    return sorted(times)


def _rear_intervals(plan, protected_windows, rear_zone, queue, indices, _check_budget=None):
    """Rear-zone sweep hits over ``queue[i]:queue[i+1]`` for ``i in indices``.

    Returns ``(checked, hits)``. A hit is ``(i, key, start)``; only the first
    hit of a key is kept, in the order the serial pass records them.
    """
    from deck_rl.domain import Pose
    from .geometry import island_polygon
    from .simulator import DeckSimulatorV2

    scene = plan.scenario
    simulator = DeckSimulatorV2(plan)
    island = island_polygon(scene)
    obstacles = {a.id: aircraft_polygon(scene.aircraft_types[a.type_name], scene.slot_by_id[a.slot_id].pose, form=a.wings)
                 for a in scene.deck_aircraft}

    @lru_cache(maxsize=512)
    def frame(aid, t):
        item, _ = simulator._batch_aircraft_frame(aid, t)
        if item.x is None:
            return None
        return Pose(item.x, item.y, item.heading_deg), item.wings

    @lru_cache(maxsize=2048)
    def body(aid, pose, form):
        return aircraft_polygon(scene.aircraft_type(aid), pose, form=form)

    hits, seen, checked = [], set(), 0
    for i in indices:
        start, end = queue[i], queue[i+1]
        if _check_budget is not None:
            _check_budget()
        if end-start < 1e-10:
            continue
        sample_end = math.nextafter(end, start)
        for aid, windows in protected_windows.items():
            if not any(left <= start and end <= right for left,right in windows):
                continue
            definition = scene.aircraft_type(aid)
            plume = swept_outline(frame(aid,start), frame(aid,sample_end),
                          lambda pose,form:rear_zone(definition,pose,wing_form=form))
            if plume is None:
                continue
            checked += 1
            if island.intersects(plume) and (aid,'island') not in seen:
                seen.add((aid,'island'))
                hits.append((i,(aid,'island'),start))
            for other, shape in obstacles.items():
                if plume.intersects(shape) and (aid,other) not in seen:
                    seen.add((aid,other))
                    hits.append((i,(aid,other),start))
            for other in plan.schedule.schedules:
                if other == aid:
                    continue
                shape = swept_outline(frame(other,start), frame(other,sample_end),
                                      lambda pose,form:body(other,pose,form))
                if shape is not None and plume.intersects(shape) and (aid,other) not in seen:
                    seen.add((aid,other))
                    hits.append((i,(aid,other),start))
    return checked, hits


def _rear_shard(plan, protected_windows, rear_zone, shard, shards):
    """Evaluate the interleaved interval slice ``i % shards == shard`` of one rear-zone sweep audit."""
    windows = dict(protected_windows)
    queue = _rear_times(plan, windows)
    checked, hits = _rear_intervals(plan, windows, rear_zone, queue, range(shard, len(queue)-1, shards))
    return dict(checked=checked, hits=hits)


def audit_rear_sweeps(plan, protected_windows, *, rear_zone=rear_clearance, _check_budget=None, _executor=None):
    """Check conservative continuous rear-zone sweeps against aircraft and the island.

    ``_executor(function, args)`` has worker processes evaluate interleaved
    intervals and returns one result per shard; ``None`` keeps the audit here.
    """
    protected_windows = dict(protected_windows)
    queue = _rear_times(plan, protected_windows)
    parts = None
    if _executor is not None and len(queue) >= 128:
        parts = _executor(_rear_shard, (plan, tuple(protected_windows.items()), rear_zone))
    if parts is None:
        checked, hits = _rear_intervals(plan, protected_windows, rear_zone, queue, range(len(queue)-1), _check_budget)
    else:
        checked = sum(part['checked'] for part in parts)
        hits = sorted((hit for part in parts for hit in part['hits']), key=lambda hit: hit[0])
    found = {}
    for _, key, start in hits:
        found.setdefault(key, start)
    return dict(status='FAIL' if found else 'PASS', checked_intervals=checked,
                conflicts=[dict(aircraft=aid, obstacle=other, time_min=t) for (aid,other),t in found.items()])


def declared_warm_sites(scene):
    warm_sites = {item['ssitesID'] for item in scene.metadata.get('basedata', {}).get('cursite', ())
                  if item.get('bcanWarm') and item['ssitesID'] in scene.slot_by_id}
    warm_sites.update(slot.id for slot in scene.slots if 'engine_warmup' in slot.roles)
    return warm_sites


def insert_ground_engine_events(plan, *, shutdown_offsets=None, warmup_offsets=None,
                                warmup_sites=None, launch_extensions=None):
    """Insert stationary shutdown/warm-up windows and shift the execution timeline.

    The input motion order is retained. Shutdown is inserted immediately before
    each recovery tow; warm-up is inserted at the selected departure stand before
    forward taxi. Offsets therefore expose explicit stationary timing choices
    without changing any chosen parking or departure position.
    """
    scene = plan.scenario
    if plan.diagnostic_only:
        raise ValueError('diagnostic plans cannot be certified for engine operations')
    warm_sites = declared_warm_sites(scene) if warmup_sites is None else set(warmup_sites)
    shutdown_offsets = shutdown_offsets or {}
    warmup_offsets = warmup_offsets or {}
    timeline = []
    launch_extensions = launch_extensions or {}
    extension_deltas = []
    for aid, row in plan.schedule.schedules.items():
        tow = plan.movement(aid, 'recovery_tow')
        if tow is None or row.launch_start_min is None:
            raise ValueError(f'{aid}: ground engine timing needs recovery tow and launch windows')
        shutdown_offset = max(0., float(shutdown_offsets.get(aid, 0.)))
        warmup_offset = max(0., float(warmup_offsets.get(aid, 0.)))
        if not all(math.isfinite(v) for v in (shutdown_offset, warmup_offset)):
            raise ValueError(f'{aid}: ground engine offsets must be finite')
        warmup_site = launch_extensions.get(aid, {}).get('warmup_site', row.runway_id)
        if warmup_site not in warm_sites:
            raise ValueError(f'{aid}: selected warm-up stand {warmup_site} cannot warm the engine')
        timeline.extend((
            (tow.start_min + shutdown_offset, 1., aid, 'shutdown', None),
            (row.launch_start_min + warmup_offset, 3., aid, 'warmup', warmup_site),
        ))
        if aid in launch_extensions:
            extension_deltas.append((row.launch_start_min,
                                     max(0., float(launch_extensions[aid]['extra_duration_min']))))
    timeline.sort()
    all_marks = sorted(timeline + extension_deltas)

    def at(t, *, inclusive=True):
        if t is None:
            return None
        return t + sum(delta for mark, delta, *_ in all_marks
                       if mark < t or inclusive and mark == t)

    def window(start, end):
        return at(start), at(end, inclusive=start == end)

    events = {aid: [] for aid in plan.schedule.schedules}
    for mark, duration, aid, kind, site in timeline:
        start = at(mark, inclusive=False)
        events[aid].append(EngineAction(kind, start, start + duration, site))
    changes = {}
    for key, move in plan.movements.items():
        start, end = window(move.start_min, move.end_min)
        extension = launch_extensions.get(move.aircraft_id, {}) if move.kind == 'launch' else {}
        if extension:
            changes[key] = replace(
                move, start_min=start, end_min=end, poses=tuple(extension['poses']),
                length_m=float(extension['length_m']), node_ids=tuple(extension['node_ids']),
                runway_id=extension['runway_id'], wing_form='unfolded',
                motion_model='taxi_forward', engine_on=True)
        else:
            changes[key] = replace(move, start_min=start, end_min=end)
    schedules = {}
    for aid, row in plan.schedule.schedules.items():
        taxi = changes[f'launch:{aid}']
        schedules[aid] = replace(row, recovery_start_min=at(row.recovery_start_min),
            recovery_end_min=at(row.recovery_end_min, inclusive=False),
            task_starts={job: at(value) for job, value in row.task_starts.items()},
            task_ends={job: at(value, inclusive=False) for job, value in row.task_ends.items()},
            support_end_min=at(row.support_end_min, inclusive=False),
            relocation_start_min=at(row.relocation_start_min),
            relocation_end_min=at(row.relocation_end_min, inclusive=False),
            launch_move_start_min=taxi.start_min, launch_move_end_min=taxi.end_min,
            launch_start_min=at(row.launch_start_min),
            launch_end_min=at(row.launch_end_min, inclusive=False),
            finish_min=at(row.finish_min, inclusive=False))
        if aid in launch_extensions:
            schedules[aid] = replace(schedules[aid], runway_id=launch_extensions[aid]['runway_id'])
    finish = max(row.finish_min for row in schedules.values())
    allocation = replace(plan.allocation, schedules=schedules, makespan_min=finish)
    context = dict(plan.batch_context)
    context['recovery_gate_min'] = max(row.recovery_end_min for row in schedules.values())
    context['service_gate_min'] = max(row.support_end_min for row in schedules.values())
    context['objective_elapsed_min'] = finish - context['objective_start_min']
    context['ground_engine_events'] = {aid: [asdict(action) for action in values]
                                       for aid, values in events.items()}
    if launch_extensions:
        context['ground_engine_arrangements'] = {
            aid: dict(warmup_site=values['warmup_site'], runway_id=values['runway_id'],
                      launch_taxi_duration_min=values['taxi_duration_min'])
            for aid, values in launch_extensions.items()}
    context['tow_attachments'] = [dict(item, start_min=at(item['start_min']),
                                       end_min=at(item['end_min'], inclusive=False))
                                  for item in context['tow_attachments']]
    mobile_tracks = []
    for item in plan.mobile_tracks:
        start, end = window(item['startMin'], item['endMin'])
        mobile_tracks.append(dict(item, startMin=start, endMin=end))
    wings = tuple(replace(task, start_min=at(task.start_min),
                          end_min=at(task.end_min, inclusive=False))
                  for task in plan.wing_tasks)
    if launch_extensions:
        from .path_network import build_takeoff_track
        takeoff_tracks, fractions = dict(plan.takeoff_tracks), dict(plan.takeoff_roll_fraction)
        for aid, extension in launch_extensions.items():
            runway = next(item for item in scene.runways if item.id == extension['runway_id'])
            takeoff_tracks[aid], fractions[aid] = build_takeoff_track(runway)
    else:
        takeoff_tracks = plan.takeoff_tracks
        fractions = plan.takeoff_roll_fraction
    from .mission import _deadline_report
    deadlines = _deadline_report(scene, allocation)
    return replace(plan, allocation=allocation, schedule=allocation, movements=changes,
                   makespan_min=finish, mobile_tracks=mobile_tracks, wing_tasks=wings,
                   takeoff_tracks=takeoff_tracks, takeoff_roll_fraction=fractions,
                   deadlines=deadlines, batch_context=context), events
