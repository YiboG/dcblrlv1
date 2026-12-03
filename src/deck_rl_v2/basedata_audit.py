"""Audit actual V2 schedules against BaseData business identifiers/resources.

Geometric aircraft feasibility does not prove tractor availability. A separate
mobile audit deliberately reports NOT_IMPLEMENTED until explicit vehicle
tracks have been supplied, rather than interpreting movement concurrency as
three vehicles dispatched from their real initial positions.
"""

from __future__ import annotations

from .run_timing import timed

import copy
import math
from typing import Any

from shapely.geometry import Point, Polygon

from deck_rl.domain import Pose

from .geometry import aircraft_polygon, collision_form_for_state
from .recovery_parking import is_free_recovery_site, uses_support_visits
from .simulator import DeckSimulatorV2

EPS = 1e-6


def _base(plan) -> dict:
    base = plan.scenario.metadata.get('basedata')
    if not isinstance(base, dict):
        raise ValueError('BaseData audit requires scenario.metadata.basedata')
    return base


def _overlap(a, b):
    return min(a[1], b[1]) > max(a[0], b[0]) + EPS


def _static_visits(plan, row):
    """Stationary visits from physical transfers, independent of row aliases."""
    from .parking_heading import allowed
    scene = plan.scenario
    recovery = plan.movement(row.aircraft_id, 'recovery')
    if recovery is not None and recovery.poses:
        pose, node = recovery.poses[-1], 'slot:' + row.slot_id
        first = row.recovery_end_min
    else:
        aircraft = scene.aircraft_by_id[row.aircraft_id]
        if not aircraft.initial_slot or aircraft.initial_slot not in scene.slot_by_id:
            raise ValueError('missing recovery endpoint for static visits')
        pose = scene.slot_by_id[aircraft.initial_slot].pose
        node = 'slot:' + aircraft.initial_slot
        first = row.recovery_end_min
    visits = []
    moves = sorted((m for m in plan.movements.values() if m.aircraft_id == row.aircraft_id
                    and m.kind not in {'landing', 'recovery', 'launch'}), key=lambda m:m.start_min)
    last = (row.launch_end_min if scene.aircraft_by_id[row.aircraft_id].launch_required
            else plan.makespan_min)
    for move in [*moves, None]:
        site = scene.slot_by_id.get(node.removeprefix('slot:'))
        end = move.start_min if move is not None else last
        if site is None or not allowed(scene, pose, site.pose) or end is None or end < first-EPS:
            raise ValueError('invalid actual static visit location or interval')
        visits.append((site.id, first, end))
        if move is not None:
            if not move.poses or not move.node_ids:
                raise ValueError('missing static transfer endpoint')
            pose, node, first = move.poses[-1], move.node_ids[-1], move.end_min
    return visits


def audit_support_jobs(plan) -> dict[str, Any]:
    """Check original job duration, precedence, mutex and physical coverage.

    Selected layout instances retain their original task IDs and concrete
    dependency graph. Legacy scenarios use the complete per-type job recipe.
    All support and launch task instances are emitted, including C05's explicit
    unspecified-resource assumption. Fixed-resource reservations use instance
    IDs, never a global pooled DEV capacity.
    """
    from .staged_audit import is_staged
    staged = is_staged(plan)
    from .static_contract import optional, WINGS
    optional_wings = optional(plan)
    base = _base(plan)
    jobs = {str(job['id']): job for job in base['job']}
    resources = {str(r['id']): r for r in base['fixres']}
    issues, assumptions, instances = [], [], []
    layout = plan.scenario.metadata.get('layout_input', {})
    selected_instances = layout.get('task_instances') if isinstance(layout, dict) else None
    task_statuses = layout.get('task_statuses', {}) if isinstance(layout, dict) else {}
    availability = layout.get('availability_windows_min', {}) if isinstance(layout, dict) else {}
    site_availability = layout.get('site_availability_windows_min', {}) if isinstance(layout, dict) else {}
    explicit_instances = 'layout_input' in plan.scenario.metadata
    cp_resources = (plan.batch_context or {}).get("support_resource_assignments",
                                                 (plan.batch_context or {}).get("cp_support_resources"))
    static = bool(plan.batch_context.get('static_schedule_v1'))
    multi = uses_support_visits(plan.scenario) and not static
    if explicit_instances and not isinstance(selected_instances, dict):
        return dict(status='FAIL', issues=['Selected layout task instances are missing or invalid.'],
                    assumptions=[], task_instances=[], instance_calendar={})
    for aircraft in plan.scenario.fleet:
        row = plan.schedule.schedules.get(aircraft.id)
        if row is None:
            issues.append(f'{aircraft.id}: no actual schedule')
            continue
        if static:
            try:
                static_visits = _static_visits(plan, row)
            except ValueError as exc:
                issues.append(f'{aircraft.id}: {exc}')
                continue
        if multi:
            from .batch_visits import actual_visits
            try:
                visits = actual_visits(plan, row)
            except ValueError as exc:
                issues.append(f'{aircraft.id}: {exc}')
                continue
            visit_work = set()
        if explicit_instances:
            sources = selected_instances.get(aircraft.id)
            if not isinstance(sources, list):
                issues.append(f'{aircraft.id}: selected task instances are missing')
                continue
            expected, source_by_job = [], {}
            for source in sources:
                jid = str(source.get('jobID', ''))
                if jid not in jobs:
                    issues.append(f'{aircraft.id}: unknown selected job {jid}')
                    continue
                if jid in source_by_job:
                    issues.append(f'{aircraft.id}: duplicate selected job {jid}')
                    continue
                if aircraft.type_name not in jobs[jid]['vjzjTypes']:
                    issues.append(f'{aircraft.id}/{jid}: job is incompatible with aircraft type')
                if not source.get('taskID'):
                    issues.append(f'{aircraft.id}/{jid}: selected taskID is missing')
                    continue
                source_by_job[jid] = source
                expected.append(jobs[jid])
        else:
            expected = [j for j in jobs.values() if aircraft.type_name in j['vjzjTypes']]
            source_by_job = {str(j['id']): {
                'taskID': f"{aircraft.id}:{j['id']}", 'jobID': str(j['id'])
            } for j in expected}
        statuses = task_statuses.get(aircraft.id, {})
        active = {str(job['id']) for job in expected if statuses.get(str(job['id']), '0') == '0' and (not optional_wings or job['id'] not in WINGS)}
        expected_support = {j['id'] for j in expected if not j['bifOccupy'] and str(j['id']) in active}
        if set(aircraft.tasks) != expected_support:
            issues.append(f'{aircraft.id}: support task IDs differ from selected BaseData jobs')
        if explicit_instances:
            launches = [job for job in expected if job['bifOccupy'] and str(job['id']) in active]
            if len(launches) != int(aircraft.launch_required):
                issues.append(f'{aircraft.id}: selected launch jobs differ from launch_required')
        for job in expected:
            jid = str(job['id'])
            if jid not in active:
                continue
            source = source_by_job[jid]
            launch = bool(job['bifOccupy'])
            if launch and not aircraft.launch_required:
                continue
            if launch:
                start, end, site = row.launch_start_min, row.launch_end_min, row.runway_id
            else:
                start, end, site = row.task_starts.get(jid), row.task_ends.get(jid), row.slot_id
                if optional_wings:
                    site = plan.batch_context['support_sites'].get(aircraft.id, row.slot_id)
                if staged and jid == 'W_UNFOLD':
                    site = row.launch_slot_id
            if start is None or end is None:
                issues.append(f'{aircraft.id}/{jid}: missing actual times')
                continue
            if static and not launch:
                matching = [(sid, first, last) for sid, first, last in static_visits
                            if start >= first-EPS and end <= last+EPS]
                if len(matching) != 1:
                    issues.append(f'{aircraft.id}/{jid}: task is not contained in one actual stationary support visit')
                    continue
                site, _, _ = matching[0]
                if site != plan.batch_context.get('support_sites', {}).get(aircraft.id):
                    issues.append(f'{aircraft.id}/{jid}: declared support site differs from actual visit')
            if multi and not launch:
                matching = [index for index, (_, first, last) in enumerate(visits)
                            if start >= first - EPS and end <= last + EPS]
                if not matching:
                    issues.append(f'{aircraft.id}/{jid}: task is not contained in an actual stationary support visit')
                    continue
                assigned = (plan.batch_context or {}).get("support_task_sites", {}).get(aircraft.id, {}).get(jid)
                visit = next((index for index in matching if visits[index][0] == assigned), None)
                if visit is None:
                    issues.append(f'{aircraft.id}/{jid}: CP support site differs from the actual visit')
                    continue
                site = visits[visit][0]
                if is_free_recovery_site(plan.scenario.slot_by_id[site]):
                    issues.append(f'{aircraft.id}/{jid}: support cannot take place at a free recovery position')
                visit_work.add(visit)
            start, end = float(start), float(end)
            if not all(math.isfinite(v) for v in (start, end)) or end < start:
                issues.append(f'{aircraft.id}/{jid}: invalid actual times')
                continue
            if abs(end - start - float(job['mtime'])) > EPS:
                issues.append(f'{aircraft.id}/{jid}: duration {end-start} differs from mtime={job["mtime"]}')
            windows = availability.get(aircraft.id, ())
            if not launch and windows and not any(float(left) <= start + EPS and end <= float(right) + EPS
                                                  for left, right in windows):
                issues.append(f'{aircraft.id}/{jid}: support work is outside its declared availability window')
            site_windows = site_availability.get(site, ())
            if not launch and site_windows and not any(float(left) <= start + EPS and end <= float(right) + EPS
                                                       for left, right in site_windows):
                issues.append(f'{aircraft.id}/{jid}: support work is outside its support-site availability window')
            arrival = row.recovery_end_min
            if staged and not launch:
                movement = plan.movement(aircraft.id, 'prelaunch_transfer' if jid == 'W_UNFOLD' else 'support_transfer')
                arrival = movement.end_min if movement else math.inf
            if not launch and start < arrival - EPS:
                issues.append(f'{aircraft.id}/{jid}: starts before support-site arrival')
            if not launch and not static:
                departure = row.launch_move_start_min if staged and jid == 'W_UNFOLD' else getattr(row, 'relocation_start_min', None)
                if departure is None:
                    departure = getattr(row, 'launch_move_start_min', None)
                if departure is not None and end > departure + EPS:
                    issues.append(f'{aircraft.id}/{jid}: support continues after departing its resource site')
            if launch and not staged and getattr(row, 'launch_slot_id', None) not in (None, site):
                issues.append(f'{aircraft.id}/{jid}: launch resource site differs from actual launch staging site')
            requirements = [str(v) for v in job['vneedResTypes'] if v]
            if not requirements and not (plan.batch_context and jid in {'W_FOLD', 'W_UNFOLD'}):
                assumption = f'{jid}: BaseData leaves resource requirements unspecified; reserve no additional resource.'
                if assumption not in assumptions:
                    assumptions.append(assumption)
            candidates = [[rid for rid, r in resources.items()
                           if r['type'] == kind and site in r['zwids']]
                          for kind in requirements]
            if not all(candidates):
                issues.append(f'{aircraft.id}/{jid}: required resource does not cover {site}')
            if cp_resources is not None and not launch and jid not in {'W_FOLD', 'W_UNFOLD'}:
                chosen = cp_resources.get(aircraft.id, {}).get(jid)
                if not isinstance(chosen, list) or len(chosen) != len(candidates) or any(
                    rid not in group for rid, group in zip(chosen, candidates)
                ):
                    issues.append(f'{aircraft.id}/{jid}: invalid planned physical resource reservation')
                else:
                    candidates = [[rid] for rid in chosen]
            def related(field, job_field, rule_field):
                if optional_wings:
                    return [str(source_by_job[p]['taskID']) for p in getattr(plan.scenario.task_rules, rule_field, {}).get(jid, ()) if p in source_by_job and p in active]
                inactive_task_ids = {
                    str(item['taskID']) for predecessor, item in source_by_job.items()
                    if statuses.get(str(predecessor), '0') != '0'
                }
                declared = [str(value) for value in source.get(field, ())
                            if value and str(value) not in inactive_task_ids]
                predecessors = set(filter(None, job.get(job_field, ())))
                # The effective rules include the BaseData graph and concrete
                # instance additions compiled from this selected layout.
                predecessors.update(getattr(plan.scenario.task_rules, rule_field, {}).get(jid, ()))
                for predecessor in sorted(predecessors):
                    if statuses.get(str(predecessor), '0') != '0':
                        continue
                    target = source_by_job.get(str(predecessor))
                    if target is None:
                        if field == 'trigger':
                            issues.append(f'{aircraft.id}/{jid}: predecessor job {predecessor} is not selected')
                        continue
                    if str(target['taskID']) not in declared:
                        declared.append(str(target['taskID']))
                return declared

            instance = dict(source)
            instance.update(taskID=str(source['taskID']), aircraftID=aircraft.id,
                            jobID=jid, taskType=job['sname'], siteID=site,
                            startMin=start, endMin=end, durationMin=float(job['mtime']),
                            requiredResourceTypes=requirements, resourceIDs=[],
                            resourceCandidates=candidates,
                            trigger=related('trigger', 'vpreJobs', 'precedence'),
                            mutexTaskIDs=related('mutexTaskIDs', 'vmutexJobs', 'mutex'),
                            isLaunch=launch)
            instances.append(instance)
        if multi and set(range(1, len(visits))) - visit_work:
            issues.append(f'{aircraft.id}: an additional support stop completed no work')

    timed = {}
    for instance in instances:
        tid = instance['taskID']
        if tid in timed:
            issues.append(f'{tid}: duplicate task instance ID')
        timed[tid] = (instance['startMin'], instance['endMin'])
    for instance in instances:
        tid = instance['taskID']
        start, end = timed[tid]
        for predecessor in instance['trigger']:
            if predecessor not in timed or timed[predecessor][1] > start + EPS:
                issues.append(f'{tid}: predecessor {predecessor} incomplete')
        for other in instance['mutexTaskIDs']:
            if other not in timed:
                issues.append(f'{tid}: mutex task {other} is missing')
            elif _overlap((start, end), timed[other]):
                issues.append(f'{tid}: overlaps mutex {other}')

    # The supplied BaseData has exactly one instance per (site, resource type).
    # For a richer input with alternatives, use complete backtracking rather
    # than reporting a greedy instance-choice failure as infeasibility.
    requests = [(instance, group) for instance in instances for group in instance['resourceCandidates']]
    requests.sort(key=lambda x: (len(x[1]), x[0]['startMin'], x[0]['taskID']))
    calendars: dict[str, list] = {}
    visits = [0]

    def assign(index):
        visits[0] += 1
        if visits[0] > 100000:
            return None
        if index == len(requests):
            return True
        instance, candidates = requests[index]
        interval = (instance['startMin'], instance['endMin'])
        for rid in candidates:
            if rid in instance['resourceIDs'] or any(_overlap(interval, other) for other in calendars.get(rid, ())):
                continue
            calendars.setdefault(rid, []).append(interval)
            instance['resourceIDs'].append(rid)
            answer = assign(index + 1)
            if answer:
                return True
            instance['resourceIDs'].pop()
            calendars[rid].pop()
            if answer is None:
                return None
        return False

    answer = assign(0)
    if answer is False:
        issues.append('No conflict-free physical resource-instance assignment covers the actual task times.')
    elif answer is None:
        issues.append('Physical resource assignment audit reached its search budget; no feasibility claim.')
    return dict(status='PASS' if not issues else 'FAIL', issues=issues,
                assumptions=assumptions, task_instances=instances,
                instance_calendar=calendars)


def audit_mobile_resources(plan, mobile_tracks: list[dict] | None = None) -> dict[str, Any]:
    """Validate explicit vehicle tracks; absent tracks are NOT_IMPLEMENTED.

    A track declares resourceID, kind(empty/tow), startMin/endMin, poses
    [x,y,heading_deg], and aircraftID for a tow. Tracks must begin at the real
    initial site, remain continuous and match actual relocation time/geometry.
    A return-to-depot leg is optional: a vehicle may continue from the last
    destination, but it cannot teleport to its next pickup.
    """
    base = _base(plan)
    sites = {s['ssitesID']: s for s in base['cursite']}
    vehicles = {str(r['id']): r for r in base['moveres'] if r['type'] == 'R015'}
    initial = {rid: dict(siteID=r['cspos'], location=sites[r['cspos']]['location'])
               for rid, r in vehicles.items()}
    relocations = [m for m in plan.movements.values() if m.kind == 'relocate']
    if mobile_tracks is None:
        mobile_tracks = getattr(plan, 'mobile_tracks', None)
    if not mobile_tracks and relocations:
        return dict(status='NOT_IMPLEMENTED', initial_positions=initial, tracks=[],
                    issues=['Actual aircraft relocation exists, but no explicit tractor empty/tow trajectories were planned. Initial locations and empty-travel availability are unverified.'])
    from .mobile_dispatch import audit_mobile_dispatch
    result = audit_mobile_dispatch(plan, mobile_tracks or [])
    result['initial_positions'] = initial
    return result



def audit_site_interference(plan) -> dict[str, Any]:
    """Report whether BaseData exclusion declarations are algorithm binding.

    The declarations stay reference data unless the input opts in through
    ``static_schedule_v1.site_interference_enforcement``.  Enforcing them
    retroactively would reject plans that earlier releases certified, so the
    default preserves the documented "declarations are not applied" policy.
    """
    layout = plan.scenario.metadata.get('layout_input', {})
    declared = layout.get('site_interference', {})
    if not layout.get('site_interference_enforced'):
        return dict(status='NOT_APPLIED', issues=[], policy='reference_only',
                    declarations=copy.deepcopy(declared),
                    note='BaseData site-interference declarations are retained for display and do not constrain algorithms or execution acceptance. Actual geometry, paths and same-site occupancy are audited separately.')
    return dict(status='PASS', issues=[], policy='actual_stationary_occupancy',
                declarations=copy.deepcopy(declared),
                note=('Folded/unfolded, occupied-site-to-launch-site and landing-runway '
                      'exclusions are enforced by the site-occupancy audit.'))


def audit_site_occupancy(plan) -> dict[str, Any]:
    """Check actual site occupancy, reuse gaps and declared physical exclusions."""
    from .staged_audit import is_staged
    staged = is_staged(plan)
    scene = plan.scenario
    if 'layout_input' not in scene.metadata:
        return dict(status='PASS', issues=[], occupancy=[], conflicts=[],
                    note='Legacy input retains its historical occupancy audit.')
    issues, occupancy, conflicts = [], [], []
    makespan = getattr(plan, 'makespan_min', None)
    if makespan is None or not math.isfinite(float(makespan)) or makespan < 0:
        return dict(status='FAIL', issues=['Actual makespan is missing or invalid for site-occupancy audit.'],
                    occupancy=[], conflicts=[])
    makespan = float(makespan)

    def occupy(aid, site, phase, start, end):
        if (not site or start is None or end is None
                or not all(math.isfinite(float(v)) for v in (start, end))
                or float(start) < -EPS or float(end) < float(start) - EPS
                or float(end) > makespan + EPS):
            issues.append(f'{aid}/{phase}: missing or invalid actual site-occupancy interval')
            return
        occupancy.append(dict(aircraftID=aid, siteID=site, phase=phase,
                              startMin=float(start), endMin=float(end)))

    for aircraft in scene.fleet:
        row = plan.schedule.schedules.get(aircraft.id)
        if row is None:
            issues.append(f'{aircraft.id}: no actual schedule for site-occupancy audit')
            continue
        if plan.batch_context.get('static_schedule_v1'):
            try:
                for site, first, last in _static_visits(plan, row):
                    occupy(aircraft.id, site, 'stationary', first, last)
            except ValueError as exc:
                issues.append(f'{aircraft.id}: {exc}')
            continue
        if staged:
            support_move = plan.movement(aircraft.id, 'support_transfer')
            pre_move = plan.movement(aircraft.id, 'prelaunch_transfer')
            final_move = plan.movement(aircraft.id, 'launch')
            if not support_move or not pre_move or not final_move:
                issues.append(f'{aircraft.id}: missing actual stage transfers for site occupancy')
                continue
            # Derive the recovery site from its actual physical endpoint. A
            # replay-context claim alone is not occupancy evidence.
            recovery = sorted((m for m in plan.movements.values() if m.aircraft_id == aircraft.id and m.kind in {'recovery','recovery_tow'}), key=lambda m:m.end_min)
            recovery_site = next((s.id for s in scene.slots if recovery and recovery[-1].poses
                and math.hypot(s.pose.x-recovery[-1].poses[-1].x,s.pose.y-recovery[-1].poses[-1].y)<1e-5), None)
            occupy(aircraft.id,recovery_site,'recovery_parking',row.recovery_end_min,support_move.start_min)
            occupy(aircraft.id,row.slot_id,'support',support_move.end_min,pre_move.start_min)
            occupy(aircraft.id,row.launch_slot_id,'prelaunch_parking',pre_move.end_min,final_move.start_min)
            occupy(aircraft.id,row.runway_id,'takeoff',final_move.end_min,row.launch_end_min)
            continue
        support_end = makespan
        if aircraft.launch_required:
            support_end = getattr(row, 'relocation_start_min', None)
            if support_end is None:
                support_end = getattr(row, 'launch_move_start_min', None)
        if uses_support_visits(scene):
            from .batch_visits import actual_visits
            try:
                for site, first, last in actual_visits(plan, row):
                    occupy(aircraft.id, site, 'support', first, last)
            except ValueError as exc:
                issues.append(f'{aircraft.id}: {exc}')
        else:
            occupy(aircraft.id, row.slot_id, 'support', row.recovery_end_min, support_end)
        if aircraft.launch_required:
            launch_site = getattr(row, 'launch_slot_id', None) or getattr(row, 'runway_id', None)
            launch_arrival = getattr(row, 'relocation_end_min', None)
            if launch_arrival is None:
                launch_arrival = getattr(row, 'launch_move_end_min', None)
            occupy(aircraft.id, launch_site, 'launch', launch_arrival,
                   getattr(row, 'launch_end_min', None))
    for aircraft in scene.deck_aircraft:
        occupy(aircraft.id, aircraft.slot_id, 'static', 0.0, makespan)
    reported = set()

    def issue_once(key, message, payload=None):
        if key in reported:
            return
        reported.add(key)
        issues.append(message)
        if payload is not None:
            conflicts.append(payload)

    for index, left in enumerate(occupancy):
        for right in occupancy[index + 1:]:
            if left['aircraftID'] == right['aircraftID']:
                continue
            overlap = (max(left['startMin'], right['startMin']),
                       min(left['endMin'], right['endMin']))
            if overlap[1] <= overlap[0] + EPS:
                continue
            if left['siteID'] == right['siteID']:
                issue_once(
                    ("same-site", left['aircraftID'], right['aircraftID'],
                     left['siteID'], overlap),
                    f"{left['aircraftID']}@{left['siteID']} and "
                    f"{right['aircraftID']}@{right['siteID']}: "
                    f'actual same-site occupancy overlaps at '
                    f'{overlap[0]:.6f}-{overlap[1]:.6f} min',
                    dict(kind='same_site', left=left, right=right,
                         overlapStartMin=overlap[0], overlapEndMin=overlap[1]),
                )

    layout = scene.metadata.get('layout_input', {})
    if not layout.get('site_interference_enforced'):
        return dict(status='FAIL' if issues else 'PASS', issues=issues,
                    occupancy=occupancy, conflicts=conflicts,
                    assumptions=['Static aircraft occupy their actual site throughout the plan; BaseData cross-site exclusion declarations are not applied.'])
    declared = layout.get('site_interference', {})
    folded = declared.get('folded', {}) if isinstance(declared, dict) else {}
    unfolded = declared.get('unfolded', {}) if isinstance(declared, dict) else {}
    launch_blocks = declared.get('launch', {}) if isinstance(declared, dict) else {}
    landing_blocks = declared.get('landing', {}) if isinstance(declared, dict) else {}

    def forms_during(aid, start, end):
        from .batch_audit import wing_state_at
        points = [start + EPS, (start + end) * .5, max(start + EPS, end - EPS)]
        for task in getattr(plan, 'wing_tasks', ()):
            if task.aircraft_id == aid and start-EPS <= task.start_min <= end+EPS:
                points.extend((max(start + EPS, task.start_min-EPS),
                               min(end-EPS, task.start_min+EPS)))
            if task.aircraft_id == aid and start-EPS <= task.end_min <= end+EPS:
                points.extend((max(start + EPS, task.end_min-EPS),
                               min(end-EPS, task.end_min+EPS)))
        result = set()
        for point in points:
            if point < start-EPS or point > end+EPS:
                continue
            try:
                result.add(wing_state_at(plan, aid, point))
            except (KeyError, ValueError):
                occupant = scene.deck_by_id.get(aid)
                result.add(occupant.wings if occupant is not None else scene.collision_wings)
        return result or {scene.collision_wings}

    def blocked_targets(site, aid, start, end):
        targets = set()
        for form in forms_during(aid, start, end):
            if form in {'unfolded', 'transition'}:
                targets.update(unfolded.get(site, ()))
            if form in {'folded', 'transition'}:
                targets.update(folded.get(site, ()))
        return targets

    for index, left in enumerate(occupancy):
        for right in occupancy[index + 1:]:
            if left['aircraftID'] == right['aircraftID']:
                continue
            overlap = (max(left['startMin'], right['startMin']),
                       min(left['endMin'], right['endMin']))
            if overlap[1] <= overlap[0] + EPS:
                continue
            for blocker, blocked in ((left, right), (right, left)):
                if blocked['siteID'] in blocked_targets(
                    blocker['siteID'], blocker['aircraftID'], *overlap
                ):
                    issue_once(
                        ("wing-site", blocker['aircraftID'], blocked['aircraftID'],
                         blocker['siteID'], blocked['siteID'], overlap),
                        f"{blocker['aircraftID']}@{blocker['siteID']} wing state "
                        f"blocks {blocked['aircraftID']}@{blocked['siteID']} at "
                        f"{overlap[0]:.6f}-{overlap[1]:.6f} min",
                        dict(kind='wing_site_interference', blocker=blocker,
                             blocked=blocked, overlapStartMin=overlap[0],
                             overlapEndMin=overlap[1]),
                    )
                if (blocked['phase'] in {'launch', 'takeoff'}
                        and blocked['siteID'] in launch_blocks.get(blocker['siteID'], ())):
                    issue_once(
                        ("launch-site", blocker['aircraftID'], blocked['aircraftID'],
                         blocker['siteID'], blocked['siteID'], overlap),
                        f"{blocker['aircraftID']}@{blocker['siteID']} blocks launch "
                        f"site {blocked['siteID']} used by {blocked['aircraftID']} at "
                        f"{overlap[0]:.6f}-{overlap[1]:.6f} min",
                        dict(kind='occupied_site_blocks_launch', blocker=blocker,
                             blocked=blocked, overlapStartMin=overlap[0],
                             overlapEndMin=overlap[1]),
                    )

    minimums = layout.get('site_min_use_intervals_min', {})
    for site, minimum in minimums.items():
        minimum = float(minimum)
        if minimum <= EPS:
            continue
        records = sorted(
            (dict(item) for item in occupancy if item['siteID'] == site),
            key=lambda item: (item['startMin'], item['endMin'], item['aircraftID']),
        )
        episodes = []
        for record in records:
            if (episodes and episodes[-1]['aircraftID'] == record['aircraftID']
                    and record['startMin'] <= episodes[-1]['endMin'] + EPS):
                episodes[-1]['endMin'] = max(
                    episodes[-1]['endMin'], record['endMin']
                )
            else:
                episodes.append(record)
        for previous, current in zip(episodes, episodes[1:]):
            if current['startMin'] < previous['endMin'] - EPS:
                continue
            gap = current['startMin'] - previous['endMin']
            if gap < minimum - EPS:
                issue_once(
                    ("minimum-reuse", site, previous['aircraftID'],
                     current['aircraftID'], previous['endMin'], current['startMin']),
                    f"{site}: reuse gap {gap:.6f} min between "
                    f"{previous['aircraftID']} and {current['aircraftID']} is below "
                    f"museTimeInterval={minimum:.6f} min",
                    dict(kind='minimum_use_interval', previous=previous,
                         current=current, gapMin=gap, requiredMin=minimum),
                )

    recovery_windows = []
    for aircraft in scene.fleet:
        if aircraft.initial_slot is not None:
            continue
        row = plan.schedule.schedules.get(aircraft.id)
        if row is None:
            continue
        start, end = row.recovery_start_min, row.recovery_end_min
        if (start is not None and end is not None
                and math.isfinite(float(start)) and math.isfinite(float(end))
                and end > start + EPS):
            recovery_windows.append((aircraft.id, float(start), float(end)))
    for occupied in occupancy:
        if occupied['siteID'] not in landing_blocks:
            continue
        for aircraft_id, start, end in recovery_windows:
            overlap = (max(occupied['startMin'], start),
                       min(occupied['endMin'], end))
            if overlap[1] <= overlap[0] + EPS:
                continue
            issue_once(
                ("landing-runway", occupied['aircraftID'], occupied['siteID'],
                 aircraft_id, overlap),
                f"{occupied['aircraftID']}@{occupied['siteID']} interferes with "
                f"{aircraft_id} landing/recovery runway use at "
                f"{overlap[0]:.6f}-{overlap[1]:.6f} min",
                dict(kind='landing_runway_interference', occupied=occupied,
                     recoveringAircraftID=aircraft_id,
                     overlapStartMin=overlap[0], overlapEndMin=overlap[1]),
            )
    return dict(status='FAIL' if issues else 'PASS', issues=issues,
                occupancy=occupancy, conflicts=conflicts,
                assumptions=[
                    'Static aircraft occupy their actual site throughout the plan.',
                    'museTimeInterval is measured from the previous occupancy end '
                    'to the next occupancy start in the input time unit.',
                    'A transition wing state conservatively applies both folded '
                    'and unfolded interference declarations.',
                ])


def audit_recovery_intervals(plan) -> dict[str, Any]:
    """Audit actual recovery starts, including delays after arrival releases."""
    scene = plan.scenario
    if not scene.metadata.get('layout_input'):
        return dict(status='PASS', issues=[], recoveries=[],
                    note='Legacy input retains its historical recovery semantics.')
    initial = [aircraft for aircraft in scene.fleet if aircraft.initial_slot]
    inbound = [aircraft for aircraft in scene.fleet if not aircraft.initial_slot]
    initial_ids = {aircraft.id for aircraft in initial}
    invalid = [
        f'{movement.aircraft_id}/{movement.kind}'
        for movement in plan.movements.values()
        if movement.aircraft_id in initial_ids
        and movement.kind in {'landing', 'recovery'}
    ]
    if invalid:
        return dict(
            status='FAIL',
            issues=[
                'Initial-deck aircraft contain landing or recovery movements: '
                + ', '.join(invalid)
            ],
            recoveries=[],
            mode='mixed_initial_recovery' if inbound else 'initial_deck',
        )
    if not inbound:
        return dict(status='PASS', issues=[], recoveries=[], mode='initial_deck',
                    initial_slots={aircraft.id: aircraft.initial_slot for aircraft in initial},
                    note='All active aircraft start on deck, so no recovery interval applies.')
    mixed_initial_recovery = bool(
        (scene.metadata.get('static_schedule_v1') or {}).get(
            'launch_initial_after_recovery'
        )
    )
    if initial and not mixed_initial_recovery:
        return dict(status='FAIL',
                    issues=['Initial-deck and inbound-recovery aircraft cannot share one batch.'],
                    recoveries=[], mode='mixed')
    interval = float(scene.recovery_interval_min)
    if not math.isfinite(interval) or interval < 0:
        return dict(status='FAIL', issues=['Recovery start interval is invalid.'], recoveries=[])
    issues, recoveries = [], []
    ordered = sorted(inbound, key=lambda a: (a.recovery_order, a.id))
    previous = None
    for aircraft in ordered:
        row = plan.schedule.schedules.get(aircraft.id)
        if row is None:
            issues.append(f'{aircraft.id}: no actual recovery schedule')
            continue
        start, end = getattr(row, 'recovery_start_min', None), getattr(row, 'recovery_end_min', None)
        if (start is None or end is None or not all(math.isfinite(float(v)) for v in (start, end))
                or float(end) < float(start) - EPS):
            issues.append(f'{aircraft.id}: missing or invalid actual recovery times')
            continue
        start, end = float(start), float(end)
        if start < aircraft.arrival_time_min - EPS:
            issues.append(f'{aircraft.id}: recovery starts before its arrival release')
        if previous is not None:
            gap = start - previous['startMin']
            if gap < interval - EPS:
                issues.append(f"{previous['aircraftID']} -> {aircraft.id}: actual recovery start gap "
                              f'{gap:.6f} min is below timeIntervalArrival={interval:.6f} min or reverses recovery_order')
        item = dict(aircraftID=aircraft.id, recoveryOrder=aircraft.recovery_order,
                    arrivalReleaseMin=aircraft.arrival_time_min, startMin=start, endMin=end)
        recoveries.append(item)
        previous = item
    return dict(status='FAIL' if issues else 'PASS', issues=issues, recoveries=recoveries,
                mode='mixed_initial_recovery' if initial else 'inbound_recovery',
                initial_slots={aircraft.id: aircraft.initial_slot for aircraft in initial},
                minimum_start_interval_min=interval)


def audit_stage_intervals(plan) -> dict[str, Any]:
    """Check the declared gaps between actual batch transport/departure stages."""
    intervals = plan.scenario.metadata.get('layout_input', {}).get('stage_intervals_min', {})
    transport = float(intervals.get('transport', 0.))
    departure = float(intervals.get('departure', 0.))
    issues, transports, departures = [], [], []
    moves = sorted((move for move in plan.movements.values()
                    if move.kind in {'recovery_tow', 'support_hop'}),
                   key=lambda move: (move.start_min, move.end_min, move.aircraft_id))
    static = bool(plan.batch_context.get('static_schedule_v1'))
    if static:
        moves=sorted((m for m in plan.movements.values() if m.motion_model=='tow_reversible'),
                     key=lambda m:(m.start_min,m.end_min,m.aircraft_id))
    previous = None
    for move in moves:
        item = dict(aircraftID=move.aircraft_id, kind=move.kind,
                    startMin=move.start_min, endMin=move.end_min)
        transports.append(item)
        if previous is not None and move.start_min < previous['endMin'] + transport - EPS:
            issues.append(f"{previous['aircraftID']}/{previous['kind']} -> {move.aircraft_id}/{move.kind}: "
                          f'actual transport gap is below timeIntervalTransport={transport:.6f} min')
        previous = item
    if static:
        profile = plan.scenario.metadata.get('static_schedule_v1') or {}
        self_taxi = profile.get('ground_movement_policy') == 'self_taxi_outside_support'
        if self_taxi:
            ordered = [(aid, event['start_min'], plan.schedule.schedules[aid].launch_end_min)
                       for aid, events in plan.batch_context.get('ground_engine_events', {}).items()
                       for event in events if event['kind'] == 'warmup']
        else:
            ordered = [(m.aircraft_id, m.start_min, plan.schedule.schedules[m.aircraft_id].launch_end_min)
                       for m in plan.movements.values() if m.kind == 'launch_tow']
        ordered.sort(key=lambda item:(item[1],item[0]))
        if {aid for aid, _, _ in ordered} != {a.id for a in plan.scenario.fleet if a.launch_required}:
            issues.append('Static departure audit requires every actual warmup' if self_taxi
                          else 'Static departure audit requires every actual launch_tow')
    else:
        ordered = sorted(((row.aircraft_id, row.relocation_start_min, row.launch_end_min)
                          for row in plan.schedule.schedules.values()
                          if getattr(row, 'relocation_start_min', None) is not None), key=lambda item:(item[1],item[0]))
    previous = None
    for aid, start, end in ordered:
        item = dict(aircraftID=aid, relocationStartMin=start, launchEndMin=end)
        departures.append(item)
        if previous is not None and start < previous['launchEndMin'] + departure - EPS:
            issues.append(f"{previous['aircraftID']} -> {aid}: actual departure gap is below "
                          f'timeIntervalDeparture={departure:.6f} min')
        previous = item
    return dict(status='FAIL' if issues else 'PASS', issues=issues,
                transport_interval_min=transport, departure_interval_min=departure,
                transports=transports, departures=departures)


@timed('audit.business')
def audit_basedata_plan(scenario, plan, mobile_tracks=None, *, _sweep_audit=None) -> dict[str, Any]:
    if getattr(plan, 'diagnostic_only', False):
        return {'status': 'NOT_RUN', 'issues': ['失败诊断轨迹不作为完整执行审计结果']}
    if scenario.metadata.get('motion_backend') == 'document_custom_v1':
        from .custom_audit import audit_custom_business
        return audit_custom_business(plan)
    if scenario.metadata.get('basedata') != plan.scenario.metadata.get('basedata'):
        raise ValueError('Audit scenario and plan do not reference the same BaseData')
    support = audit_support_jobs(plan)
    batch = None
    batch_mode = scenario.metadata.get('layout_input', {}).get('source_payload', {}).get('baseData', {}).get('geometry', {}).get('simulation', {}).get('scheduling_mode') == 'batch'
    from .staged_audit import is_staged
    if plan.batch_context or batch_mode or is_staged(plan):
        if is_staged(plan):
            from .staged_audit import audit_staged_plan
            batch = audit_staged_plan(plan)
        else:
            from .batch_audit import audit_batch_plan
            batch = audit_batch_plan(plan, _sweep_audit=_sweep_audit)
        mobile = batch.get('mobile_execution', {
            'status': 'NOT_IMPLEMENTED', 'issues': ['Batch tractor continuity audit is unavailable.']})
    else:
        mobile = audit_mobile_resources(plan, mobile_tracks)
    sites = audit_site_occupancy(plan)
    declarations = audit_site_interference(plan)
    recoveries = audit_recovery_intervals(plan)
    stages = audit_stage_intervals(plan)
    statuses = (support['status'], mobile['status'], sites['status'], recoveries['status'], stages['status']) + ((batch['status'],) if batch else ())
    static = None
    if scenario.metadata.get('static_schedule_v1') is not None:
        from .static_deck import audit_static_deck
        static = audit_static_deck(plan)
        statuses += (static['status'],)
    status = ('FAIL' if 'FAIL' in statuses else
              'PASS' if all(value == 'PASS' for value in statuses) else 'NOT_IMPLEMENTED')
    return dict(status=status, jobs=support, mobile=mobile, sites=sites,
                site_interference=declarations, recoveries=recoveries, stages=stages, batch=batch,
                static_schedule=static)
