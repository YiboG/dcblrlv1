"""Exercise dynamic SIPP against real curvature-valid PathNetwork edges.

Small two-phase plans deliberately have a newly blocked nominal route.  The
fallback must build an alternate physical curve and pass the occupancy audit,
not merely return a successful graph search.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from deck_rl.domain import Pose
from deck_rl_v2.allocator import AircraftSchedule, AllocationResult
from deck_rl_v2.concurrency import cumulative_distances
from deck_rl_v2.dynamic import DynamicOptions, _Budget, _Occupancy, _Timeline, _try_reroute
from deck_rl_v2.mission import MissionPlan, PlannedMovement
from deck_rl_v2.scenario import (
    AircraftSpecV2, AircraftTypeV2, DeckAircraftV2, KeypointV2, RunwayV2,
    ScenarioV2, SlotRowV2, SlotV2, TaskRulesV2,
)


def _straight(start: Pose, end: Pose, count=41):
    return tuple(Pose(start.x + (end.x - start.x) * i / (count - 1),
                      start.y + (end.y - start.y) * i / (count - 1),
                      start.heading_deg) for i in range(count))


def _blocked_plan(kind="relocate"):
    aircraft_type = AircraftTypeV2("SMALL", 2, 1, (), 2, speed_mps=2 / 3)
    if kind == "relocate":
        recovery_pose, launch_pose = Pose(-20, 0, 0), Pose(20, 0, 0)
        runway_pose = Pose(30, 0, 0)
        recovery = _straight(Pose(-30, 0, 0), recovery_pose)
        relocation = _straight(recovery_pose, launch_pose)
        launch = _straight(launch_pose, runway_pose)
    else:
        recovery_pose, launch_pose = Pose(-20, -10, 0), Pose(-20, 0, 0)
        runway_pose = Pose(20, 0, 0)
        recovery = _straight(Pose(-30, -10, 0), recovery_pose)
        relocation = _straight(recovery_pose, launch_pose)
        launch = _straight(launch_pose, runway_pose)
    slots = (
        SlotV2("REC", "test", "REC", 0, recovery_pose, ("SMALL",)),
        SlotV2("LAUNCH", "test", "LAUNCH", 0, launch_pose, ("SMALL",)),
        SlotV2("BLOCK", "test", "BLOCK", 0, Pose(0, 0, 0), ("SMALL",)),
    )
    scenario = ScenarioV2(
        name="dynamic_reroute_small",
        deck_polygon=((-45, -30), (55, -30), (55, 30), (-45, 30)),
        island_polygon=((40, 20), (45, 20), (45, 25), (40, 25)),
        nominal_dimensions_m=(100, 60), aircraft_types={"SMALL": aircraft_type},
        slots=slots,
        rows=tuple(SlotRowV2(s.row, "test", (s.id,), s.pose) for s in slots),
        keypoints=(KeypointV2("bypass", "junction", Pose(0, 10, 0)),),
        runways=(RunwayV2("CAT", runway_pose, 0, .5, 4, 10, 5),),
        fleet=(AircraftSpecV2("P01", "SMALL", 1, 0, True, ()),),
        task_rules=TaskRulesV2(0, 0, {}, 0, {}, {}, {}),
        clearance_m=1, min_turn_radius_m=2, taxi_speed_mps=2 / 3,
        dt_min=1 / 60, max_time_min=10, recovery_start_min=0,
        recovery_interval_min=.5, launch_final_straight_m=5,
        max_concurrent_movements=3,
        deck_aircraft=(DeckAircraftV2("D01", "SMALL", "BLOCK"),),
    )
    row = AircraftSchedule(
        aircraft_id="P01", slot_id="REC", runway_id="CAT",
        recovery_start_min=0, recovery_end_min=.5,
        task_starts={}, task_ends={}, support_end_min=.5,
        relocation_start_min=1, relocation_end_min=2,
        launch_slot_id="LAUNCH", launch_move_start_min=3,
        launch_move_end_min=4, launch_start_min=4, launch_end_min=4.5,
        finish_min=4.5,
    )
    movements = {}
    for stage, poses, start, end in (
        ("recovery", recovery, 0, .5), ("relocate", relocation, 1, 2),
        ("launch", launch, 3, 4),
    ):
        length = cumulative_distances(poses)[-1]
        movements[f"{stage}:P01"] = PlannedMovement(
            "P01", stage, start, end, poses, length, ("original:start", "original:goal"),
            "CAT" if stage == "launch" else None,
        )
    schedule = AllocationResult("feasible", {"P01": "REC"}, {"P01": row},
                                4.5, 4.5, None, "synthetic", 0, {},
                                launch_assignments={"P01": "LAUNCH"})
    takeoff = _straight(runway_pose, Pose(runway_pose.x + 15, 0, 0))
    return MissionPlan(scenario, copy.deepcopy(schedule), schedule, movements,
                       4.5, True, (), 1, 0, {"P01": takeoff}, {"P01": 2 / 3})


def _options():
    return DynamicOptions(dt_min=1 / 60, reaction_seconds=0, max_delay_min=0,
                          enable_reroute=True, max_wall_seconds=12)


@pytest.mark.parametrize("kind", ["relocate", "launch"])
def test_real_heading_network_reroutes_around_obstacle_and_audits(kind):
    plan = _blocked_plan(kind)
    options = _options()
    timeline = _Timeline(plan)
    before = copy.deepcopy(timeline)
    audit, conflicts = _Occupancy(plan, options).scan(_Budget(options, None))
    assert not audit.feasible and conflicts

    result = _try_reroute(timeline, f"{kind}:P01", .5, options, _Budget(options, None))

    assert result is not None
    repaired, wait = result
    old = plan.movements[f"{kind}:P01"]
    actual = repaired.plan.movements[f"{kind}:P01"]
    assert actual.poses != old.poses
    assert actual.poses[0] == old.poses[0]
    assert (actual.poses[-1].x, actual.poses[-1].y, actual.poses[-1].heading_deg) == pytest.approx(
        (old.poses[-1].x, old.poses[-1].y, old.poses[-1].heading_deg), abs=1e-8)
    assert max(p.y for p in actual.poses) > 3
    assert actual.duration_min == pytest.approx(actual.length_m / (old.length_m / old.duration_min))
    assert wait == pytest.approx(0)
    assert timeline.plan == before.plan
    assert repaired.plan.movements["recovery:P01"] == plan.movements["recovery:P01"]
    final_audit, remaining = _Occupancy(repaired.plan, options).scan(_Budget(options, None))
    assert final_audit.feasible
    assert not remaining
    assert final_audit.min_clearance_m >= plan.scenario.clearance_m
    if kind == "launch":
        # The final five metre alignment is retained; the join may differ by
        # normal floating-point curve endpoint rounding.
        for actual_pose, old_pose in zip(actual.poses[-6:], old.poses[-6:]):
            assert (actual_pose.x, actual_pose.y, actual_pose.heading_deg) == pytest.approx(
                (old_pose.x, old_pose.y, old_pose.heading_deg), abs=1e-8)


def test_reroute_refuses_already_committed_movement():
    timeline = _Timeline(_blocked_plan())
    options = _options()
    assert _try_reroute(timeline, "relocate:P01", 1.01, options, _Budget(options, None)) is None


def test_reroute_preserves_the_effective_speed_after_slowdown():
    timeline = _Timeline(_blocked_plan())
    activity = timeline.activities["relocate:P01"]
    activity.duration *= 2
    assert timeline.propagate(controlled=True)
    options = _options()
    effective_speed = timeline.plan.movements["relocate:P01"].length_m / activity.duration
    result = _try_reroute(timeline, "relocate:P01", .5, options, _Budget(options, None))
    assert result is not None
    repaired, _ = result
    actual = repaired.plan.movements["relocate:P01"]
    assert actual.length_m / actual.duration_min == pytest.approx(effective_speed)


def test_reroute_rejects_permanently_occupied_destination():
    plan = _blocked_plan()
    destination = DeckAircraftV2("D02", "SMALL", "LAUNCH")
    plan.scenario = replace(plan.scenario, deck_aircraft=plan.scenario.deck_aircraft + (destination,))
    options = _options()
    assert _try_reroute(_Timeline(plan), "relocate:P01", .5, options, _Budget(options, None)) is None


def test_final_straight_and_runway_occupancy_are_audited_after_sipp(monkeypatch):
    from deck_rl_v2 import sipp

    plan = _blocked_plan("launch")
    runway_slot = SlotV2("RUNWAY_BLOCK", "test", "BLOCK2", 0,
                         plan.scenario.runways[0].entry_pose, ("SMALL",))
    plan.scenario = replace(
        plan.scenario, slots=plan.scenario.slots + (runway_slot,),
        deck_aircraft=plan.scenario.deck_aircraft + (
            DeckAircraftV2("D02", "SMALL", runway_slot.id),),
    )
    search = sipp.sipp_plan
    found_routes = []

    def record_search(*args, **kwargs):
        route = search(*args, **kwargs)
        if route:
            found_routes.append(route)
        return route

    monkeypatch.setattr(sipp, "sipp_plan", record_search)
    options = _options()
    result = _try_reroute(_Timeline(plan), "launch:P01", .5, options, _Budget(options, None))

    # SIPP can reach the safe reconnect pose five metres before the runway,
    # but the protected suffix/terminal occupancy collides. It must be refused.
    assert found_routes
    assert result is None
