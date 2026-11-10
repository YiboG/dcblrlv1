from __future__ import annotations

import math

import pytest

from deck_rl import load_scenario
from deck_rl.domain import Pose, TimedPose
from deck_rl.layout import LayoutGraph, SiteRole
from deck_rl.planner import MotionPlan, TimedTrajectory
from deck_rl.reachability import (
    FAILURE_BUDGET_EXHAUSTED,
    FAILURE_INVALID_REQUEST,
    FAILURE_NO_PATH,
    ReachabilityIndex,
)


LAYOUT_CONFIG = "configs/integrated_layout_8.yaml"


class _StubPlanner:
    """Deterministic stand-in that records requests and optional failures."""

    def __init__(
        self,
        *,
        failure_reason: str | None = None,
        fail_without_reason: bool = False,
        ignore_obstacles: bool = False,
    ):
        self.last_failure_reason = None
        self.last_expanded_nodes = 0
        self._failure_reason = failure_reason
        self._fail_without_reason = fail_without_reason
        self._ignore_obstacles = ignore_obstacles
        self.calls: list[dict[str, object]] = []

    def plan_motion(
        self,
        start: Pose,
        goal: Pose,
        *,
        clearance_m: float,
        circular_obstacles,
        dynamic_reservations,
        earliest_start_time_min: float,
        speed_mps: float,
        allow_reverse: bool,
        max_turn_deg: float,
        initial_straight_m: float = 0.0,
        final_straight_m: float = 0.0,
        final_heading_deg: float | None = None,
        wheelbase_m: float = 0.0,
    ) -> MotionPlan | None:
        self.calls.append(
            {
                "start": start,
                "goal": goal,
                "clearance_m": clearance_m,
                "speed_mps": speed_mps,
                "allow_reverse": allow_reverse,
                "max_turn_deg": max_turn_deg,
                "final_heading_deg": final_heading_deg,
                "wheelbase_m": wheelbase_m,
                "obstacles": tuple(circular_obstacles),
            }
        )
        if self._fail_without_reason:
            self.last_failure_reason = None
            return None
        if self._failure_reason is not None:
            self.last_failure_reason = self._failure_reason
            return None
        if circular_obstacles and not self._ignore_obstacles:
            self.last_failure_reason = "no_path"
            return None
        length = math.hypot(goal.x - start.x, goal.y - start.y)
        duration = length / (speed_mps * 60.0)
        self.last_failure_reason = None
        return MotionPlan(
            TimedTrajectory(
                (
                    TimedPose(start.x, start.y, start.heading_deg, earliest_start_time_min),
                    TimedPose(goal.x, goal.y, goal.heading_deg, earliest_start_time_min + duration),
                )
            ),
            expanded_nodes=1,
            planner_name="stub",
        )


def _config_and_graph():
    config = load_scenario(LAYOUT_CONFIG)
    return config, LayoutGraph.from_scenario(config)


def _index(planner: _StubPlanner | None = None) -> ReachabilityIndex:
    """Build an index with the real scenario planner unless a stub is supplied."""

    config, graph = _config_and_graph()
    return ReachabilityIndex(config, graph, planner)


def test_reachability_uses_curvature_and_caches_results() -> None:
    """The static matrix must go through the configured curvature planner."""

    index = _index()
    graph = index.layout
    start = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    candidates = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[:8]
    assert candidates
    reached = None
    entry = None
    for node in candidates:
        entry = index.get(start.node_id, node.node_id, "J15", allow_reverse=False)
        if entry.success:
            reached = node
            break
    assert reached is not None, "no sampled recovery site is reachable from the entry"
    assert entry is not None and entry.success
    assert entry.path_length_m is not None and entry.path_length_m > 0
    assert entry.minimum_clearance_m is not None and entry.minimum_clearance_m >= 0
    assert entry.planner_name is not None

    plans = index.plans_computed
    index.get(start.node_id, reached.node_id, "J15", allow_reverse=False)
    assert index.cache_hits >= 1
    assert index.plans_computed == plans


def test_reverse_reachability_uses_reeds_shepp() -> None:
    """Relocation reachability is planned with the reverse-capable curvature model."""

    index = _index()
    graph = index.layout
    origin = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[0]
    target = graph.available_sites("J15", SiteRole.RELOCATION_TARGET)[0]
    entry = index.get(origin.node_id, target.node_id, "J15", allow_reverse=True)
    assert entry.success
    assert entry.planner_name == "sipp_grid_reeds_shepp"
    assert entry.path_length_m is not None and entry.path_length_m > 0


@pytest.mark.parametrize(
    ("planner_reason", "fail_without_reason", "expected"),
    [
        ("search_budget_exhausted", False, FAILURE_BUDGET_EXHAUSTED),
        ("invalid_request", False, FAILURE_INVALID_REQUEST),
        (None, True, FAILURE_NO_PATH),
    ],
)
def test_reachability_preserves_planner_failure_state(
    planner_reason: str | None, fail_without_reason: bool, expected: str
) -> None:
    config, graph = _config_and_graph()
    planner = _StubPlanner(
        failure_reason=planner_reason,
        fail_without_reason=fail_without_reason,
    )
    index = ReachabilityIndex(config, graph, planner)
    start = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    goal = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[0]
    entry = index.get(start.node_id, goal.node_id, "J15")
    assert entry.success is False
    assert entry.failure_reason == expected
    assert entry.path_length_m is None


def test_forward_and_reverse_requests_use_their_configured_motion_limits() -> None:
    config, graph = _config_and_graph()
    planner = _StubPlanner()
    index = ReachabilityIndex(config, graph, planner)
    sites = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[:2]
    runway = next(
        node for node in graph.runway_nodes() if node.node_id == "runway:CAT1"
    )

    index.get(sites[0].node_id, sites[1].node_id, "J15", allow_reverse=True)
    reverse_call = planner.calls[-1]
    assert reverse_call["allow_reverse"] is True
    assert reverse_call["speed_mps"] == pytest.approx(config.tow_speed_mps)
    assert reverse_call["max_turn_deg"] == pytest.approx(config.tow_max_turn_deg)
    assert reverse_call["wheelbase_m"] == pytest.approx(config.tow_wheelbase_m)
    assert reverse_call["clearance_m"] == pytest.approx(
        0.5 * config.aircraft_types["J15"].width_m
        + config.safety_margin_m
        + config.tow_collision_radius_m
    )

    index.get(sites[0].node_id, runway.node_id, "J15", allow_reverse=False)
    launch_call = planner.calls[-1]
    assert launch_call["allow_reverse"] is False
    assert launch_call["max_turn_deg"] == pytest.approx(config.launch_max_turn_deg)
    assert launch_call["final_heading_deg"] == pytest.approx(
        config.runways["CAT1"].pose.heading_deg
    )
    assert launch_call["goal"] == config.runways["CAT1"].pose


def test_blocked_sites_are_only_the_ones_that_were_reachable_before() -> None:
    config, graph = _config_and_graph()
    sites = graph.available_sites("F35C", SiteRole.RECOVERY_SLOT)[:3]
    origin = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    candidates = tuple(node.node_id for node in sites)
    occupied = candidates[0]

    free = ReachabilityIndex(config, graph, _StubPlanner(ignore_obstacles=True))
    assert (
        free.blocked_sites(
            "F35C", occupied, origin_id=origin.node_id, candidates=candidates
        )
        == ()
    )

    blocked = ReachabilityIndex(config, graph, _StubPlanner())
    result = blocked.blocked_sites(
        "F35C", occupied, origin_id=origin.node_id, candidates=candidates
    )
    assert result == tuple(sorted(set(candidates) - {occupied}))


def test_reachability_rejects_unknown_nodes_and_types() -> None:
    config, graph = _config_and_graph()
    index = ReachabilityIndex(config, graph, _StubPlanner())
    start = graph.entry_node(SiteRole.RECOVERY_ENTRY)
    goal = graph.available_sites("J15", SiteRole.RECOVERY_SLOT)[0]
    with pytest.raises(KeyError):
        index.get("missing-node", goal.node_id, "J15")
    with pytest.raises(KeyError):
        index.get(start.node_id, "missing-node", "J15")
    with pytest.raises(KeyError):
        index.get(start.node_id, goal.node_id, "SR71")
