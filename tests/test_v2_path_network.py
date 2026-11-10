from __future__ import annotations

import math
from dataclasses import replace

import pytest
from shapely.geometry import Polygon

from deck_rl.domain import Pose
from deck_rl_v2.path_network import (
    PathNetwork,
    build_network_cached,
    build_taxi_network,
    runway_node,
    slot_node,
)
from deck_rl_v2.scenario import (
    AircraftSpecV2,
    AircraftTypeV2,
    KeypointV2,
    RunwayV2,
    ScenarioV2,
    SlotRowV2,
    SlotV2,
    TaskRulesV2,
)


def _tiny_scenario() -> ScenarioV2:
    aircraft_type = AircraftTypeV2(
        name="T",
        length_m=6.0,
        width_m=2.5,
        outline_points_m=(),
        min_turn_radius_m=3.0,
        speed_mps=2.0,
    )
    slots = (
        SlotV2("S1", "bow", "R1", 0, Pose(20.0, 10.0, 0.0), ("T",), envelope_length_m=8.0, envelope_width_m=4.0),
        SlotV2("S2", "bow", "R1", 1, Pose(35.0, 10.0, 0.0), ("T",), envelope_length_m=8.0, envelope_width_m=4.0),
        SlotV2("S3", "bow", "R2", 0, Pose(35.0, 22.0, 90.0), ("T",), envelope_length_m=8.0, envelope_width_m=4.0),
    )
    rows = (
        SlotRowV2("R1", "bow", ("S1", "S2"), Pose(10.0, 10.0, 0.0)),
        SlotRowV2("R2", "bow", ("S3",), Pose(45.0, 22.0, 0.0)),
    )
    keypoints = (
        KeypointV2("recovery_entry", "recovery_entry", Pose(5.0, 20.0, 0.0)),
        KeypointV2("K1", "corridor_vertex", Pose(25.0, 25.0, 90.0)),
    )
    runways = (RunwayV2("CAT1", Pose(50.0, 5.0, 90.0), 90.0, 1.0, 4.0),)
    task_rules = TaskRulesV2(
        fuel_base_min=3.0,
        fuel_per_ton_min=1.0,
        weapon_by_type_min={"A": 3.0},
        ins_min=8.0,
        capacities={"fuel": 1},
        task_resources={"fuel": "fuel"},
        precedence={},
    )
    fleet = (
        AircraftSpecV2(
            id="P01",
            type_name="T",
            recovery_order=1,
            arrival_time_min=0.0,
            launch_required=False,
            tasks=(),
        ),
    )
    return ScenarioV2(
        name="tiny",
        deck_polygon=((0.0, 0.0), (60.0, 0.0), (60.0, 30.0), (0.0, 30.0)),
        island_polygon=((2.0, 2.0), (6.0, 2.0), (6.0, 6.0), (2.0, 6.0)),
        nominal_dimensions_m=(60.0, 30.0),
        aircraft_types={"T": aircraft_type},
        slots=slots,
        rows=rows,
        keypoints=keypoints,
        runways=runways,
        fleet=fleet,
        task_rules=task_rules,
        clearance_m=1.0,
        min_turn_radius_m=3.0,
        taxi_speed_mps=2.0,
        dt_min=0.05,
        max_time_min=60.0,
        recovery_start_min=0.0,
        recovery_interval_min=1.0,
    )


@pytest.fixture(scope="module")
def tiny_network() -> PathNetwork:
    scenario = _tiny_scenario()
    return build_network_cached(scenario, "T")


def test_network_contains_slots_keypoints_and_runways(tiny_network) -> None:
    assert slot_node("S1") in tiny_network.nodes
    assert "recovery_entry" in tiny_network.nodes
    assert runway_node("CAT1") in tiny_network.nodes
    assert tiny_network.edges


def test_inset_deck_fragments_remain_disconnected() -> None:
    base = _tiny_scenario()
    scenario = replace(
        base,
        # The half-metre neck disappears under the safety inset.
        deck_polygon=(
            (0.0, 0.0), (28.0, 0.0), (28.0, 14.75),
            (32.0, 14.75), (32.0, 0.0), (60.0, 0.0),
            (60.0, 30.0), (32.0, 30.0), (32.0, 15.25),
            (28.0, 15.25), (28.0, 30.0), (0.0, 30.0),
        ),
        slots=tuple(
            replace(slot, pose=Pose(x, 20.0, 0.0))
            for slot, x in zip(base.slots, (20.0, 40.0, 52.0))
        ),
        rows=(),
        keypoints=(KeypointV2("recovery_entry", "recovery_entry", Pose(10.0, 20.0, 0.0)),),
        runways=(),
    )
    assert Polygon(scenario.deck_polygon).buffer(-0.5).geom_type == "MultiPolygon"

    network = PathNetwork(scenario, scenario.aircraft_types["T"])

    assert network.shortest_path("recovery_entry", slot_node("S1")) is not None
    assert network.shortest_path(slot_node("S2"), slot_node("S3")) is not None
    assert network.shortest_path("recovery_entry", slot_node("S2")) is None
    for edges in network.edges.values():
        for edge in edges:
            assert (network.nodes[edge.start].x < 30.0) == (network.nodes[edge.goal].x < 30.0)


def test_path_endpoints_match_node_poses(tiny_network) -> None:
    for target in ("S1", "S2", "S3"):
        path = tiny_network.shortest_path("recovery_entry", slot_node(target))
        if path is None:
            continue
        assert path.poses[0].x == pytest.approx(tiny_network.nodes["recovery_entry"].x)
        assert path.poses[0].y == pytest.approx(tiny_network.nodes["recovery_entry"].y)
        assert path.poses[-1].x == pytest.approx(tiny_network.nodes[slot_node(target)].x)
        assert path.poses[-1].y == pytest.approx(tiny_network.nodes[slot_node(target)].y)
        assert path.length_m > 0.0
        assert path.duration_min == pytest.approx(path.length_m / 2.0 / 60.0)


def test_same_node_path_is_empty(tiny_network) -> None:
    path = tiny_network.shortest_path(slot_node("S1"), slot_node("S1"))
    assert path is not None
    assert path.direct
    assert path.length_m == 0.0
    assert path.duration_min == 0.0


def test_goal_obstacle_blocks_the_path(tiny_network) -> None:
    goal = tiny_network.nodes[slot_node("S3")]
    obstacle = Polygon(
        [
            (goal.x - 8.0, goal.y - 8.0),
            (goal.x + 8.0, goal.y - 8.0),
            (goal.x + 8.0, goal.y + 8.0),
            (goal.x - 8.0, goal.y + 8.0),
        ]
    )

    assert tiny_network.shortest_path(
        "recovery_entry", slot_node("S3"), obstacles=(obstacle,)
    ) is None


def test_network_cache_is_geometry_sensitive() -> None:
    scenario = _tiny_scenario()
    first = build_network_cached(scenario, "T")
    second = build_network_cached(scenario, "T")
    assert first is second

    moved = replace(scenario.slots[2], pose=Pose(45.0, 22.0, 90.0))
    changed = replace(
        scenario,
        slots=tuple(moved if slot.id == "S3" else slot for slot in scenario.slots),
    )
    third = build_network_cached(changed, "T")
    assert third is not first


def test_edge_samples_use_one_metre_steps(tiny_network) -> None:
    edge = next(edge for edges in tiny_network.edges.values() for edge in edges)
    for left, right in zip(edge.poses, edge.poses[1:]):
        distance = math.hypot(right.x - left.x, right.y - left.y)
        assert distance <= 1.0 + 1e-6


def test_edge_time_uses_taxi_speed(tiny_network) -> None:
    edge = next(edge for edges in tiny_network.edges.values() for edge in edges)
    assert tiny_network.edge_time(edge) == pytest.approx(edge.length_m / 2.0 / 60.0)


def test_plan_between_arbitrary_poses(tiny_network) -> None:
    start = Pose(5.0, 20.0, 0.0)
    goal = Pose(35.0, 22.0, 90.0)

    path = tiny_network.plan_between(start, goal)

    assert path is not None
    assert path.poses[0].x == pytest.approx(start.x, abs=1e-6)
    assert path.poses[0].y == pytest.approx(start.y, abs=1e-6)
    assert path.poses[-1].x == pytest.approx(goal.x, abs=1e-6)
    assert path.poses[-1].y == pytest.approx(goal.y, abs=1e-6)
    assert path.length_m > 0.0


def test_plan_between_uses_direct_curve_when_clear(tiny_network) -> None:
    path = tiny_network.plan_between(Pose(20.0, 10.0, 0.0), Pose(30.0, 10.0, 0.0))

    assert path is not None
    assert path.direct
    assert path.node_ids == ("pose:start", "pose:goal")


def test_plan_between_returns_none_when_everything_is_blocked(tiny_network) -> None:
    blocker = Polygon(
        [
            (-10.0, -10.0), (70.0, -10.0), (70.0, 40.0), (-10.0, 40.0),
        ]
    )

    assert tiny_network.plan_between(
        Pose(5.0, 20.0, 0.0),
        Pose(35.0, 22.0, 90.0),
        obstacles=(blocker,),
    ) is None


def test_astar_matches_dijkstra_length(tiny_network) -> None:
    import heapq

    start, goal = "recovery_entry", slot_node("S2")
    distances = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > distances.get(node, math.inf) + 1e-9:
            continue
        for edge in tiny_network.edges.get(node, ()):
            candidate = cost + edge.length_m
            if candidate < distances.get(edge.goal, math.inf):
                distances[edge.goal] = candidate
                heapq.heappush(queue, (candidate, edge.goal))

    path = tiny_network.shortest_path(start, goal)

    assert path is not None
    assert path.length_m == pytest.approx(distances[goal])


@pytest.mark.parametrize("type_name", ["J15", "F35C", "E2C"])
@pytest.mark.parametrize("slot_id", ["SP03", "R105"])
def test_reference_edge_slots_allow_forward_recovery(scenario_4, type_name, slot_id) -> None:
    # These edge poses previously passed static validation but could not be
    # reached while retaining the recovery straight and forward-only turns.
    network = build_taxi_network(scenario_4, type_name)
    entry = next(point.pose for point in scenario_4.keypoints if point.id == "recovery_entry")
    goal = scenario_4.slot_by_id[slot_id].pose
    path = network.plan_recovery(
        entry,
        goal,
        initial_straight_m=scenario_4.recovery_initial_straight_m,
    )

    assert path is not None, f"{slot_id}/{type_name}: no forward recovery route"
    assert path.poses[0] == entry
    assert path.poses[-1].x == pytest.approx(goal.x)
    assert path.poses[-1].y == pytest.approx(goal.y)
    assert path.poses[-1].heading_deg == pytest.approx(goal.heading_deg)
    for left, right in zip(path.poses, path.poses[1:]):
        heading = math.radians(left.heading_deg)
        forward_distance = (
            (right.x - left.x) * math.cos(heading)
            + (right.y - left.y) * math.sin(heading)
        )
        assert forward_distance >= -1e-6, f"{slot_id}/{type_name}: reverse recovery segment"
