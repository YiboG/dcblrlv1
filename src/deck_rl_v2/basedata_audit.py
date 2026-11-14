"""Audit actual V2 schedules against BaseData business identifiers/resources.

Geometric aircraft feasibility does not prove tractor availability. A separate
mobile audit deliberately reports NOT_IMPLEMENTED until explicit vehicle
tracks have been supplied, rather than interpreting movement concurrency as
three vehicles dispatched from their real initial positions.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from shapely.geometry import Point, Polygon

from deck_rl.domain import Pose

from .geometry import aircraft_polygon, collision_form_for_state
from .simulator import DeckSimulatorV2

EPS = 1e-6


def _base(plan) -> dict:
    base = plan.scenario.metadata.get('basedata')
    if not isinstance(base, dict):
        raise ValueError('BaseData audit requires scenario.metadata.basedata')
    return base


def _overlap(a, b):
    return min(a[1], b[1]) > max(a[0], b[0]) + EPS


def audit_support_jobs(plan) -> dict[str, Any]:
    """Check original job duration, precedence, mutex and physical coverage.

    Selected layout instances retain their original task IDs and concrete
    dependency graph. Legacy scenarios use the complete per-type job recipe.
    All support and launch task instances are emitted, including C05's explicit
    unspecified-resource assumption. Fixed-resource reservations use instance
    IDs, never a global pooled DEV capacity.
    """
    base = _base(plan)
    jobs = {str(job['id']): job for job in base['job']}
    resources = {str(r['id']): r for r in base['fixres']}
    issues, assumptions, instances = [], [], []
    layout = plan.scenario.metadata.get('layout_input', {})
    selected_instances = layout.get('task_instances') if isinstance(layout, dict) else None
    explicit_instances = 'layout_input' in plan.scenario.metadata
    if explicit_instances and not isinstance(selected_instances, dict):
        return dict(status='FAIL', issues=['Selected layout task instances are missing or invalid.'],
                    assumptions=[], task_instances=[], instance_calendar={})
    for aircraft in plan.scenario.fleet:
        row = plan.schedule.schedules.get(aircraft.id)
        if row is None:
            issues.append(f'{aircraft.id}: no actual schedule')
            continue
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
        expected_support = {j['id'] for j in expected if not j['bifOccupy']}
        if set(aircraft.tasks) != expected_support:
            issues.append(f'{aircraft.id}: support task IDs differ from selected BaseData jobs')
        if explicit_instances:
            launches = [job for job in expected if job['bifOccupy']]
            if len(launches) != int(aircraft.launch_required):
                issues.append(f'{aircraft.id}: selected launch jobs differ from launch_required')
        for job in expected:
            jid = str(job['id'])
            source = source_by_job[jid]
            launch = bool(job['bifOccupy'])
            if launch and not aircraft.launch_required:
                continue
            if launch:
                start, end, site = row.launch_start_min, row.launch_end_min, row.runway_id
            else:
                start, end, site = row.task_starts.get(jid), row.task_ends.get(jid), row.slot_id
            if start is None or end is None:
                issues.append(f'{aircraft.id}/{jid}: missing actual times')
                continue
            start, end = float(start), float(end)
            if not all(math.isfinite(v) for v in (start, end)) or end < start:
                issues.append(f'{aircraft.id}/{jid}: invalid actual times')
                continue
            if abs(end - start - float(job['mtime'])) > EPS:
                issues.append(f'{aircraft.id}/{jid}: duration {end-start} differs from mtime={job["mtime"]}')
            if not launch and start < row.recovery_end_min - EPS:
                issues.append(f'{aircraft.id}/{jid}: starts before support-site arrival')
            if not launch:
                departure = getattr(row, 'relocation_start_min', None)
                if departure is None:
                    departure = getattr(row, 'launch_move_start_min', None)
                if departure is not None and end > departure + EPS:
                    issues.append(f'{aircraft.id}/{jid}: support continues after departing its resource site')
            if launch and getattr(row, 'launch_slot_id', None) not in (None, site):
                issues.append(f'{aircraft.id}/{jid}: launch resource site differs from actual launch staging site')
            requirements = [str(v) for v in job['vneedResTypes'] if v]
            if not requirements:
                assumption = f'{jid}: BaseData leaves resource requirements unspecified; reserve no additional resource.'
                if assumption not in assumptions:
                    assumptions.append(assumption)
            candidates = [[rid for rid, r in resources.items()
                           if r['type'] == kind and site in r['zwids']]
                          for kind in requirements]
            if not all(candidates):
                issues.append(f'{aircraft.id}/{jid}: required resource does not cover {site}')
            def related(field, job_field, rule_field):
                declared = [str(value) for value in source.get(field, ()) if value]
                predecessors = set(filter(None, job.get(job_field, ())))
                # The effective rules include the BaseData graph and concrete
                # instance additions compiled from this selected layout.
                predecessors.update(getattr(plan.scenario.task_rules, rule_field, {}).get(jid, ()))
                for predecessor in sorted(predecessors):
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
    if not relocations:
        return dict(status='PASS', issues=[], initial_positions=initial,
                    tracks=[], note='No aircraft relocation requires a tractor in this actual plan.')
    if mobile_tracks is None:
        mobile_tracks = getattr(plan, 'mobile_tracks', None)
    if not mobile_tracks:
        return dict(status='NOT_IMPLEMENTED', initial_positions=initial, tracks=[],
                    issues=['Actual aircraft relocation exists, but no explicit tractor empty/tow trajectories were planned. Initial locations and empty-travel availability are unverified.'])
    issues, coverage = [], {}
    radius = plan.scenario.tow_collision_radius_m
    if radius <= 0:
        return dict(status='NOT_IMPLEMENTED', issues=['No positive tractor footprint radius configured.'], initial_positions=initial, tracks=mobile_tracks)
    deck = Polygon(plan.scenario.deck_polygon)
    island = Polygon(plan.scenario.island_polygon)
    simulator = DeckSimulatorV2(plan)
    for rid, resource in vehicles.items():
        location = initial[rid]['location']
        previous = Pose(location['x'], location['y'], location['angle'])
        free = 0.0
        for track in sorted((t for t in mobile_tracks if str(t['resourceID']) == rid), key=lambda t: t['startMin']):
            poses = [Pose(*p) for p in track.get('poses', ())]
            start, end = float(track['startMin']), float(track['endMin'])
            if not poses or end < start or start < free - EPS:
                issues.append(f'{rid}: invalid or overlapping vehicle track')
                continue
            if math.hypot(poses[0].x - previous.x, poses[0].y - previous.y) > EPS:
                issues.append(f'{rid}: vehicle teleports before track at {start}')
            length = sum(math.hypot(b.x-a.x, b.y-a.y) for a,b in zip(poses,poses[1:]))
            speed = float(resource.get('speed', 0))
            if speed <= 0 or length > speed * (end-start) * 60 + EPS:
                issues.append(f'{rid}: track exceeds declared speed (explicit m/s interpretation)')
            own = track.get('aircraftID') if track['kind'] == 'tow' else None
            if own:
                actual = next((m for m in relocations if m.aircraft_id == own), None)
                if actual is None or abs(actual.start_min-start)>EPS or abs(actual.end_min-end)>EPS:
                    issues.append(f'{rid}/{own}: tow times do not match actual relocation')
                else:
                    definition = plan.scenario.aircraft_types[plan.scenario.aircraft_by_id[own].type_name]
                    offset = .5 * definition.outline_length_m
                    expected = [(p.x+offset*math.cos(math.radians(p.heading_deg)),
                                 p.y+offset*math.sin(math.radians(p.heading_deg))) for p in actual.poses]
                    if len(expected)!=len(poses) or any(math.hypot(x-p.x,y-p.y)>EPS for (x,y),p in zip(expected,poses)):
                        issues.append(f'{rid}/{own}: tow trajectory does not follow the aircraft nose')
                    coverage[own] = coverage.get(own,0)+1
            elif track['kind'] != 'empty':
                issues.append(f'{rid}: unknown vehicle track kind')
            for index, pose in enumerate(poses):
                footprint = (Polygon([(pose.x-radius,pose.y-radius),(pose.x+radius,pose.y-radius),
                                      (pose.x+radius,pose.y+radius),(pose.x-radius,pose.y+radius)])
                             if plan.scenario.tow_collision_shape == 'square'
                             else Point(pose.x,pose.y).buffer(radius))
                if not deck.covers(footprint.buffer(plan.scenario.clearance_m*.5)) or footprint.distance(island)<plan.scenario.clearance_m-EPS:
                    issues.append(f'{rid}: footprint violates deck/island clearance')
                    break
                time = start+(end-start)*index/max(1,len(poses)-1)
                frame = simulator.frame_at(time)
                for aid,item in frame.aircraft.items():
                    if aid==own or item.x is None:
                        continue
                    kind = plan.scenario.type_name_for(aid)
                    shape = aircraft_polygon(plan.scenario.aircraft_types[kind], Pose(item.x,item.y,item.heading_deg or 0),
                                             form=collision_form_for_state(item.state,plan.scenario.collision_wings,wings=item.wings))
                    if footprint.distance(shape)<plan.scenario.clearance_m-EPS:
                        issues.append(f'{rid}: collides with {aid} at {time}')
                        break
            previous, free = poses[-1], end
    unknown = {str(t['resourceID']) for t in mobile_tracks} - set(vehicles)
    if unknown:
        issues.append(f'Unknown mobile resource IDs: {sorted(unknown)}')
    for movement in relocations:
        if coverage.get(movement.aircraft_id,0)!=1:
            issues.append(f'{movement.aircraft_id}: relocation must have exactly one tractor')
    # Discrete tracks alone cannot certify the inter-sample swept footprint or
    # cross-tractor dynamic clearance. Keep this separate from proved failure.
    return dict(status='FAIL' if issues else 'NOT_IMPLEMENTED', issues=issues,
                initial_positions=initial, tracks=mobile_tracks,
                assumptions=['BaseData moveres.speed is interpreted as m/s for this audit.'],
                limitations=['Continuous swept clearance and pairwise tractor-track collision audit are not implemented; sampled-only success is not a full execution PASS.'])


def audit_site_interference(plan) -> dict[str, Any]:
    """Retain BaseData exclusion declarations as reference data only."""
    declared = plan.scenario.metadata.get('layout_input', {}).get('site_interference', {})
    return dict(status='NOT_APPLIED', issues=[], policy='reference_only',
                declarations=copy.deepcopy(declared),
                note='BaseData site-interference declarations are retained for display and do not constrain algorithms or execution acceptance. Actual geometry, paths and same-site occupancy are audited separately.')


def audit_site_occupancy(plan) -> dict[str, Any]:
    """Check actual same-site occupancy, independent of declared exclusions."""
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
        support_end = makespan
        if aircraft.launch_required:
            support_end = getattr(row, 'relocation_start_min', None)
            if support_end is None:
                support_end = getattr(row, 'launch_move_start_min', None)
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
    for index, left in enumerate(occupancy):
        for right in occupancy[index + 1:]:
            if left['aircraftID'] == right['aircraftID']:
                continue
            overlap = (max(left['startMin'], right['startMin']),
                       min(left['endMin'], right['endMin']))
            if overlap[1] <= overlap[0] + EPS:
                continue
            if left['siteID'] == right['siteID']:
                conflicts.append(dict(left=left, right=right,
                                      overlapStartMin=overlap[0], overlapEndMin=overlap[1]))
                issues.append(f"{left['aircraftID']}@{left['siteID']} and "
                              f"{right['aircraftID']}@{right['siteID']}: "
                              f'actual same-site occupancy overlaps at {overlap[0]:.6f}-{overlap[1]:.6f} min')
    return dict(status='FAIL' if issues else 'PASS', issues=issues,
                occupancy=occupancy, conflicts=conflicts,
                assumptions=['Static aircraft occupy their actual site throughout the plan; BaseData cross-site exclusion declarations are not applied.'])


def audit_recovery_intervals(plan) -> dict[str, Any]:
    """Audit actual recovery starts, including delays after arrival releases."""
    scene = plan.scenario
    if not scene.metadata.get('layout_input'):
        return dict(status='PASS', issues=[], recoveries=[],
                    note='Legacy input retains its historical recovery semantics.')
    interval = float(scene.recovery_interval_min)
    if not math.isfinite(interval) or interval < 0:
        return dict(status='FAIL', issues=['Recovery start interval is invalid.'], recoveries=[])
    issues, recoveries = [], []
    ordered = sorted(scene.fleet, key=lambda a: (a.recovery_order, a.id))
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
                minimum_start_interval_min=interval)


def audit_basedata_plan(scenario, plan, mobile_tracks=None) -> dict[str, Any]:
    if scenario.metadata.get('basedata') != plan.scenario.metadata.get('basedata'):
        raise ValueError('Audit scenario and plan do not reference the same BaseData')
    support = audit_support_jobs(plan)
    mobile = audit_mobile_resources(plan, mobile_tracks)
    sites = audit_site_occupancy(plan)
    declarations = audit_site_interference(plan)
    recoveries = audit_recovery_intervals(plan)
    statuses = (support['status'], mobile['status'], sites['status'], recoveries['status'])
    status = ('FAIL' if 'FAIL' in statuses else
              'PASS' if all(value == 'PASS' for value in statuses) else 'NOT_IMPLEMENTED')
    return dict(status=status, jobs=support, mobile=mobile, sites=sites,
                site_interference=declarations, recoveries=recoveries)
