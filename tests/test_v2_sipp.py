from __future__ import annotations

import math

import pytest

from deck_rl_v2.sipp import TimedEdge, sipp_plan


def graph(*items):
    result = {}
    for edge in items:
        result.setdefault(edge.start, []).append(edge)
    return result


def test_direct_route_carries_payload():
    edge = TimedEdge("a", "b", 2, {"curve": "dubins"})
    steps = sipp_plan(
        "a", "b", graph(edge), {"a": ((0, 10),), "b": ((0, 10),)}, 1,
        edge_clear=lambda *_: True, wait_allowed={"a", "b"},
    )
    assert steps is not None and len(steps) == 1
    assert steps[0].edge is edge
    assert (steps[0].depart, steps[0].arrive) == (1, 3)


def test_waits_for_edge_reservation_to_clear():
    steps = sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, 10),), "b": ((0, 10),)}, 0,
        edge_clear=lambda edge, depart: depart >= 3,
        wait_allowed={"a", "b"}, time_step=1,
    )
    assert steps is not None
    assert (steps[0].depart, steps[0].arrive) == (3, 4)


def test_selects_alternate_route_instead_of_long_wait():
    steps = sipp_plan(
        "a", "c", graph(TimedEdge("a", "c", 1), TimedEdge("a", "b", 2), TimedEdge("b", "c", 2)),
        {node: ((0, 20),) for node in "abc"}, 0,
        edge_clear=lambda edge, depart: edge.goal != "c" or edge.start != "a" or depart >= 10,
        wait_allowed=set("abc"), time_step=1,
    )
    assert steps is not None
    assert [step.edge.goal for step in steps] == ["b", "c"]
    assert steps[-1].arrive == 4


def test_edge_callback_prevents_head_on_traversal():
    # An opposing aircraft reserves b->a until t=4.  Node availability alone
    # would incorrectly permit this edge immediately.
    probes = []

    def clear(edge, departure):
        probes.append((edge.start, edge.goal, departure))
        return departure >= 4

    steps = sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, 10),), "b": ((0, 10),)}, 0,
        edge_clear=clear, wait_allowed={"a", "b"}, time_step=1,
    )
    assert steps is not None and steps[0].depart == 4
    assert len(probes) == 5


def test_destination_interval_delays_departure():
    steps = sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, 10),), "b": ((5, 8),)}, 0,
        edge_clear=lambda *_: True, wait_allowed={"a", "b"},
    )
    assert steps is not None
    assert (steps[0].depart, steps[0].arrive) == (4, 5)


def test_cannot_wait_through_unsafe_interval_or_appear_later():
    route = graph(TimedEdge("a", "b", 1))
    assert sipp_plan(
        "a", "b", route, {"a": ((0, 1), (4, 10)), "b": ((4, 10),)}, 0,
        edge_clear=lambda *_: True, wait_allowed={"a", "b"},
    ) is None
    assert sipp_plan(
        "a", "b", route, {"a": ((2, 10),), "b": ((0, 10),)}, 0,
        edge_clear=lambda *_: True, wait_allowed={"a", "b"},
    ) is None


def test_later_arrival_at_transit_node_is_not_discarded():
    steps = sipp_plan(
        "a", "c", graph(TimedEdge("a", "b", 1), TimedEdge("b", "c", 1)),
        {node: ((0, 10),) for node in "abc"}, 0,
        edge_clear=lambda edge, depart: edge.start != "b" or depart >= 3,
        wait_allowed={"a", "c"}, time_step=1,
    )
    assert steps is not None
    assert [(step.depart, step.arrive) for step in steps] == [(2, 3), (3, 4)]


def test_transit_only_start_cannot_wait_for_release():
    assert sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, 10),), "b": ((0, 10),)}, 0,
        edge_clear=lambda edge, depart: depart >= 2,
        wait_allowed={"b"}, time_step=1,
    ) is None


def test_final_departure_boundary_is_checked_without_exceeding_interval():
    seen = []
    steps = sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, 0.25),), "b": ((0, 2),)}, 0,
        edge_clear=lambda edge, depart: seen.append(depart) or depart == 0.25,
        wait_allowed={"a", "b"}, time_step=0.2,
    )
    assert steps is not None and steps[0].depart == 0.25
    assert seen == [0, 0.2, 0.25]


def test_dead_end_and_infinite_blocked_interval_are_bounded():
    calls = []
    result = sipp_plan(
        "a", "b", graph(TimedEdge("a", "b", 1)),
        {"a": ((0, math.inf),), "b": ((0, math.inf),)}, 0,
        edge_clear=lambda *args: calls.append(args) or False,
        wait_allowed={"a", "b"}, max_expansions=12,
    )
    assert result is None
    assert len(calls) <= 11


def test_zero_duration_connector_and_touching_intervals():
    steps = sipp_plan(
        "a", "c", graph(TimedEdge("a", "b", 0), TimedEdge("b", "c", 1)),
        {"a": ((0, 1), (1, 5)), "b": ((0, 5),), "c": ((0, 5),)}, 0,
        edge_clear=lambda *_: True, wait_allowed=set("abc"),
    )
    assert steps is not None
    assert steps[0].arrive == 0
    assert steps[-1].arrive == 1


@pytest.mark.parametrize("kwargs", [{"time_step": 0}, {"time_step": math.nan}, {"max_expansions": 0}])
def test_rejects_invalid_search_limits(kwargs):
    with pytest.raises(ValueError):
        sipp_plan(
            "a", "b", {}, {"a": ((0, 1),)}, 0,
            edge_clear=lambda *_: True, wait_allowed={"a"}, **kwargs,
        )


def test_rejects_malformed_graph_and_intervals():
    with pytest.raises(ValueError, match="adjacency"):
        sipp_plan(
            "a", "b", {"a": [TimedEdge("c", "b", 1)]}, {"a": ((0, 10),)}, 0,
            edge_clear=lambda *_: True, wait_allowed={"a"},
        )
    with pytest.raises(ValueError, match="interval"):
        sipp_plan(
            "a", "b", {}, {"a": ((2, 1),)}, 0,
            edge_clear=lambda *_: True, wait_allowed={"a"},
        )


def test_same_start_goal_requires_safe_initial_position():
    assert sipp_plan(
        "a", "a", {}, {"a": ((0, 1),)}, 0,
        edge_clear=lambda *_: True, wait_allowed={"a"},
    ) == ()
    assert sipp_plan(
        "a", "a", {}, {"a": ((2, 3),)}, 0,
        edge_clear=lambda *_: True, wait_allowed={"a"},
    ) is None
