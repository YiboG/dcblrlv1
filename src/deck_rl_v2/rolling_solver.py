"""Serial rolling one-stop recovery, original work, and departure.

Unlike a whole-batch parking barrier, a one-stop site is released after each
departure. Aircraft arrival times are earliest releases, never exact landings.
No site pose or aircraft outline is changed by this solver. Idle tractors are
real obstacles throughout; this mode does not invent a zero-distance tow.
"""
from __future__ import annotations

from .algorithms import algorithm_entry

import time

from deck_rl.domain import Pose

from .allocator import AircraftSchedule, AllocationResult, TravelOption, schedule_support_tasks
from .geometry import aircraft_polygon
from .mission import MissionPlan, PlanBuildFailure, PlannedMovement, SWEEP_MARGIN_M, _deadline_report
from .path_network import build_taxi_network, build_takeoff_track, slot_node, runway_node
from .pipeline import ScenarioReport, audit_plan
from .clearance import build_clearance_report
from .mobile_dispatch import mobile_resource_footprint


def _requested_sites(scene, aircraft):
    """Existing site IDs that can both serve this work and launch this plane."""
    support = set(scene.metadata.get('two_phase_slots', {}).get('recovery', ()))
    runways = {runway.id: runway for runway in scene.runways}
    return tuple((scene.slot_by_id[sid], runways[sid])
                 for sid in sorted(support.intersection(runways))
                 if aircraft.type_name in scene.slot_by_id[sid].supported_types
                 and scene.task_rules.supports(aircraft.tasks, sid)
                 and scene.runway_allowed(aircraft.id, sid))


@algorithm_entry('rolling_serial_policy')
def solve_rolling_scenario(scene, *, scenario_path='<memory>', time_limit_seconds=60.,
                           seed=7, progress=None,
    algorithm: str = 'rolling_serial_policy', **_unused):
    """Solve a full fleet by sequentially reusing existing one-stop launch sites.

    This is a deterministic feasible baseline, not a makespan optimum. All
    original task instances, concrete resource coverage and aircraft remain in
    the final scenario. Parking/arrival releases may be delayed within the
    explicitly configured scene horizon. A site must carry both support and
    launch roles; this never treats an unconfigured coordinate as a runway.
    """
    started = time.perf_counter()
    emit = progress or (lambda _message: None)
    schedules = {}
    movements = {}
    assignments = {}
    launch_assignments = {}
    travel = {}
    takeoffs = {}
    fractions = {}
    resource_intervals = {}
    clock = 0.
    previous_recovery = None
    networks = {}
    path_cache = {}
    # No tractor movement is required for a one-stop aircraft. Keep every
    # actual configured vehicle in place and use its complete physical shape.
    base = scene.metadata.get('basedata', {})
    source_sites = {site['ssitesID']: site for site in base.get('cursite', ())}
    idle_poses = {}
    for resource in base.get('moveres', ()):
        if resource['type'] != 'R015':
            continue
        loc = source_sites[resource['cspos']]['location']
        idle_poses[str(resource['id'])] = Pose(loc['x'], loc['y'], loc['angle'])
    obstacles = tuple(mobile_resource_footprint(scene, pose).buffer(scene.clearance_m + SWEEP_MARGIN_M)
                      for pose in idle_poses.values())
    obstacles += tuple(aircraft_polygon(scene.aircraft_types[a.type_name], scene.slot_by_id[a.slot_id].pose,
                        scene.clearance_m + SWEEP_MARGIN_M, form=a.wings) for a in scene.deck_aircraft)
    entry = next(point.pose for point in scene.keypoints if point.id == 'recovery_entry')

    def allocation(status='feasible'):
        return AllocationResult(status, dict(assignments), dict(schedules),
            max((row.finish_min for row in schedules.values()), default=0.),
            None, None, 'rolling-serial-one-stop', time.perf_counter()-started,
            dict(travel), notes=('Serial rolling one-stop service; sites released after departure; idle tractors included.',),
            launch_assignments=dict(launch_assignments))

    def failed(reason, stage):
        result = allocation('model_infeasible')
        # A late failure must retain earlier packets and their real departures.
        partial = MissionPlan(scene, result, result, dict(movements),
            max((row.finish_min for row in schedules.values()), default=0.),False,(reason,),1,
            time.perf_counter()-started,takeoff_tracks=dict(takeoffs),
            takeoff_roll_fraction=dict(fractions),diagnostic_only=True)
        failure = PlanBuildFailure((), reason, stage, partial)
        return ScenarioReport(str(scenario_path), scene, result, partial, failure, None, None,
                              (), 1, time.perf_counter()-started, notes=(reason,))

    order = sorted(scene.fleet, key=lambda aircraft: (aircraft.recovery_order, aircraft.id))
    for aircraft in order:
        if not aircraft.launch_required:
            return failed(f'{aircraft.id}: rolling one-stop baseline requires departure to release the shared site', 'rolling')
        emit(f'{aircraft.id}: rolling one-stop recovery / original support / departure')
        candidates = _requested_sites(scene, aircraft)
        if not candidates:
            return failed(f'{aircraft.id}: no existing site has both one-stop support coverage and a permitted runway', 'allocation')
        if aircraft.type_name not in networks:
            emit(f'{aircraft.type_name}: building real taxi network with unchanged site geometry')
            networks[aircraft.type_name] = build_taxi_network(scene, aircraft.type_name, wings=scene.collision_wings)
        network = networks[aircraft.type_name]
        options = []
        for slot, runway in candidates:
            key = (aircraft.type_name, slot.id)
            if key not in path_cache:
                recovery = network.plan_recovery(entry, slot.pose,
                    initial_straight_m=scene.recovery_initial_straight_m, obstacles=obstacles,
                    start_id='recovery_entry', goal_id=slot_node(slot.id))
                launch = network.plan_launch(slot.pose, runway.entry_pose, runway.heading_deg,
                    final_straight_m=scene.launch_final_straight_m, obstacles=obstacles,
                    start_id=slot_node(slot.id), goal_id=runway_node(runway.id))
                path_cache[key] = recovery, launch
            recovery, launch = path_cache[key]
            if recovery is not None and launch is not None:
                options.append((recovery.duration_min + launch.duration_min, slot.id, runway, recovery, launch))
        if not options:
            return failed(f'{aircraft.id}: no true recovery/departure path to any permitted unchanged one-stop site with idle vehicles present', 'recovery')
        _, sid, runway, recovery, launch = min(options, key=lambda item: (item[0], item[1]))
        release = max(clock, aircraft.arrival_time_min)
        if previous_recovery is not None:
            release = max(release, previous_recovery + scene.recovery_interval_min)
        recovery_end = release + recovery.duration_min
        starts, ends, support_end = schedule_support_tasks(scene, aircraft, recovery_end,
                                                          resource_intervals, slot_id=sid)
        launch_move_start = max(support_end, aircraft.takeoff_time_min or 0.)
        launch_move_end = launch_move_start + launch.duration_min
        finish = launch_move_end + runway.launch_duration_min
        if finish > scene.max_time_min + 1e-6:
            return failed(f'{aircraft.id}: serial completion {finish:.3f} exceeds explicit horizon {scene.max_time_min:.3f} min', 'horizon')
        if aircraft.launch_deadline_min is not None and finish > aircraft.launch_deadline_min + 1e-6:
            return failed(f'{aircraft.id}: serial completion misses explicit launch deadline', 'deadline')
        row = AircraftSchedule(aircraft.id, sid, runway.id, release, recovery_end, starts, ends, support_end,
            launch_move_start, launch_move_end, launch_move_end, finish, finish,
            launch_slot_id=sid, relocation_start_min=None, relocation_end_min=None)
        schedules[aircraft.id] = row
        assignments[aircraft.id] = sid
        launch_assignments[aircraft.id] = sid
        travel[aircraft.id] = {sid: TravelOption(sid, recovery.duration_min, launch.duration_min, runway.id)}
        movements[f'recovery:{aircraft.id}'] = PlannedMovement(aircraft.id, 'recovery', release, recovery_end,
            tuple(recovery.poses), recovery.length_m, tuple(recovery.node_ids))
        movements[f'launch:{aircraft.id}'] = PlannedMovement(aircraft.id, 'launch', launch_move_start, launch_move_end,
            tuple(launch.poses), launch.length_m, tuple(launch.node_ids), runway.id)
        takeoffs[aircraft.id], fractions[aircraft.id] = build_takeoff_track(runway)
        previous_recovery = release
        clock = finish + .05
        emit(f'{aircraft.id}: {sid} released after departure at {finish:.3f} min')

    result = allocation()
    makespan = max((row.finish_min for row in schedules.values()), default=0.)
    plan = MissionPlan(scene, result, result, movements, makespan, True, (), 1,
                       time.perf_counter()-started, takeoff_tracks=takeoffs,
                       takeoff_roll_fraction=fractions, deadlines=_deadline_report(scene, result))
    emit('Rolling complete fleet: audit all aircraft, actual slot reuse and idle vehicles')
    audit = audit_plan(scene, plan, dt_min=scene.dt_min)
    clearance = build_clearance_report(scene, plan)
    return ScenarioReport(str(scenario_path), scene, result, plan, None, audit, clearance, (), 1,
        time.perf_counter()-started, notes=result.notes, deadlines=plan.deadlines)
