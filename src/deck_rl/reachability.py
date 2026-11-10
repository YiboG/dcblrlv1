"""Static aircraft-type / site / runway reachability matrix.

The matrix answers one question per pair: can the configured deterministic
planner connect two layout nodes for a given aircraft type and travel
direction?  It is deliberately a *static* layer:

* planning runs without dynamic reservations, so a failure is not a proof that
  the move is impossible at some later time (safe waiting may resolve it);
* the environment's full swept-envelope and time-reservation checks remain
  authoritative at execution time;
* a failed plan is preserved with its planner failure state instead of being
  collapsed into a boolean.

Traffic blocking is derived, not assumed: a site is reported as blocked only
when it was reachable in the empty layout and becomes unreachable once another
site is occupied.  The occupant is approximated by a conservative bounding
circle at the planner interface; this is a layout diagnostic, not a collision
proof.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ScenarioConfig
from .domain import Pose
from .geometry import distance, point_to_segment_distance
from .layout import KIND_RUNWAY, LayoutGraph, LayoutNode, SiteRole
from .planner import CircularObstacle, DeterministicMotionPlanner, MotionPlan
from .planner_factory import build_motion_planner

__all__ = [
    "FAILURE_BUDGET_EXHAUSTED",
    "FAILURE_INVALID_REQUEST",
    "FAILURE_NO_PATH",
    "ReachabilityEntry",
    "ReachabilityIndex",
]

FAILURE_NO_PATH = "no_path"
FAILURE_BUDGET_EXHAUSTED = "budget_exhausted"
FAILURE_INVALID_REQUEST = "invalid_request"

_MODERN_PLANNER_MODES = frozenset({"hybrid_astar", "sipp_grid", "curve_rrt"})


@dataclass(frozen=True)
class ReachabilityEntry:
    """One static planning result, including its failure state."""

    success: bool
    path_length_m: float | None = None
    duration_min: float | None = None
    minimum_clearance_m: float | None = None
    planner_name: str | None = None
    failure_reason: str | None = None


class ReachabilityIndex:
    """Cached reachability queries over one :class:`LayoutGraph`."""

    def __init__(
        self,
        config: ScenarioConfig,
        layout: LayoutGraph,
        planner: DeterministicMotionPlanner | None = None,
    ):
        self.config = config
        self.layout = layout
        self.planner = planner if planner is not None else build_motion_planner(config)
        self._cache: dict[tuple[str, str, str, bool], ReachabilityEntry] = {}
        self._blocked_cache: dict[
            tuple[str, str, str, bool], tuple[str, ...]
        ] = {}
        self.plans_computed = 0
        self.cache_hits = 0

    @classmethod
    def from_scenario(
        cls,
        config: ScenarioConfig,
        *,
        layout: LayoutGraph | None = None,
        planner: DeterministicMotionPlanner | None = None,
    ) -> "ReachabilityIndex":
        return cls(
            config,
            layout if layout is not None else LayoutGraph.from_scenario(config),
            planner,
        )

    # ----------------------------------------------------------------- queries

    def get(
        self,
        origin_id: str,
        target_id: str,
        aircraft_type: str,
        *,
        allow_reverse: bool = False,
    ) -> ReachabilityEntry:
        """Plan one static connection, reusing an earlier identical result."""

        key = (origin_id, target_id, aircraft_type, bool(allow_reverse))
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        entry = self._plan(origin_id, target_id, aircraft_type, bool(allow_reverse))
        self._cache[key] = entry
        self.plans_computed += 1
        return entry

    def is_reachable(
        self,
        origin_id: str,
        target_id: str,
        aircraft_type: str,
        *,
        allow_reverse: bool = False,
    ) -> bool:
        return self.get(
            origin_id, target_id, aircraft_type, allow_reverse=allow_reverse
        ).success

    def compute(
        self,
        aircraft_type: str,
        origin_role: SiteRole,
        target_role: SiteRole,
        *,
        allow_reverse: bool = False,
        limit: int | None = None,
    ) -> None:
        """Precompute one role-to-role block of the matrix."""

        origins = self.layout.nodes_with_role(origin_role)
        if not origins:
            raise LookupError(f"layout has no node with role {SiteRole(origin_role).value}")
        targets = self.layout.available_sites(aircraft_type, target_role)
        if limit is not None:
            targets = targets[:limit]
        for origin in origins:
            for target in targets:
                self.get(
                    origin.node_id,
                    target.node_id,
                    aircraft_type,
                    allow_reverse=allow_reverse,
                )

    def blocked_sites(
        self,
        aircraft_type: str,
        occupied_node_id: str,
        *,
        origin_id: str | None = None,
        allow_reverse: bool = False,
        candidates: tuple[str, ...] | None = None,
    ) -> tuple[str, ...]:
        """Return recovery slots that become unreachable once ``occupied`` is parked.

        Candidate sites that are unreachable even on the empty layout are not
        reported as blocked by this occupant; they are simply not reachable.
        """

        key = (aircraft_type, occupied_node_id, allow_reverse, origin_id or "")
        cached = self._blocked_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        if occupied_node_id not in self.layout.nodes:
            raise KeyError(f"unknown layout node: {occupied_node_id}")
        origin = origin_id or self.layout.entry_node(SiteRole.RECOVERY_ENTRY).node_id
        if candidates is None:
            candidates = tuple(
                node.node_id
                for node in self.layout.available_sites(
                    aircraft_type, SiteRole.RECOVERY_SLOT
                )
            )
        occupant = self.config.aircraft_types[aircraft_type]
        obstacle = CircularObstacle(
            center=(
                self.layout.nodes[occupied_node_id].pose.x,
                self.layout.nodes[occupied_node_id].pose.y,
            ),
            radius_m=occupant.clearance_radius_m + self.config.safety_margin_m,
            owner=occupied_node_id,
        )
        blocked: list[str] = []
        for candidate_id in candidates:
            if candidate_id == occupied_node_id:
                continue
            baseline = self.get(
                origin, candidate_id, aircraft_type, allow_reverse=allow_reverse
            )
            if not baseline.success:
                continue
            entry = self._plan(
                origin,
                candidate_id,
                aircraft_type,
                allow_reverse,
                extra_obstacles=(obstacle,),
            )
            self.plans_computed += 1
            if not entry.success:
                blocked.append(candidate_id)
        result = tuple(sorted(blocked))
        self._blocked_cache[key] = result
        return result

    # ----------------------------------------------------------------- planning

    def _plan(
        self,
        origin_id: str,
        target_id: str,
        aircraft_type: str,
        allow_reverse: bool,
        *,
        extra_obstacles: tuple[CircularObstacle, ...] = (),
    ) -> ReachabilityEntry:
        if aircraft_type not in self.config.aircraft_types:
            raise KeyError(f"unknown aircraft type: {aircraft_type}")
        origin = self.layout.nodes.get(origin_id)
        if origin is None:
            raise KeyError(f"unknown layout node: {origin_id}")
        target = self.layout.nodes.get(target_id)
        if target is None:
            raise KeyError(f"unknown layout node: {target_id}")

        aircraft = self.config.aircraft_types[aircraft_type]
        goal, final_heading_deg, max_turn_deg, initial_straight_m, final_straight_m = (
            self._goal_parameters(target)
        )
        if allow_reverse:
            clearance_m = (
                0.5 * aircraft.width_m
                + self.config.safety_margin_m
                + self.config.tow_collision_radius_m
            )
            speed_mps = self.config.tow_speed_mps
            max_turn_deg = self.config.tow_max_turn_deg
            wheelbase_m = (
                self.config.tow_wheelbase_m
                if self.config.tow_wheelbase_m is not None
                else aircraft.wheelbase_m
            )
            initial_straight_m = 0.0
            final_straight_m = 0.0
        else:
            clearance_m = 0.5 * aircraft.width_m + self.config.safety_margin_m
            speed_mps = self.config.taxi_speed_mps
            wheelbase_m = aircraft.wheelbase_m

        plan = self.planner.plan_motion(
            origin.pose,
            goal,
            clearance_m=clearance_m,
            circular_obstacles=extra_obstacles,
            dynamic_reservations=(),
            earliest_start_time_min=0.0,
            speed_mps=speed_mps,
            allow_reverse=allow_reverse,
            max_turn_deg=max_turn_deg,
            initial_straight_m=initial_straight_m,
            final_straight_m=final_straight_m,
            final_heading_deg=final_heading_deg,
            wheelbase_m=wheelbase_m,
        )
        if plan is None:
            return ReachabilityEntry(
                success=False,
                failure_reason=_normalize_failure(
                    getattr(self.planner, "last_failure_reason", None)
                ),
            )
        return ReachabilityEntry(
            success=True,
            path_length_m=_path_length(plan),
            duration_min=plan.duration_min,
            minimum_clearance_m=self._minimum_clearance(plan),
            planner_name=plan.planner_name,
        )

    def _goal_parameters(
        self, target: LayoutNode
    ) -> tuple[Pose, float | None, float, float, float]:
        """Return goal pose, final heading, turn limit and staging distances.

        Forward motion is either a recovery taxi (recovery turn limit) or a
        launch taxi to a runway (launch turn limit and exact runway heading).
        """

        mode = self.config.environment.motion_planner.planner_mode
        if target.kind == KIND_RUNWAY:
            runway_id = target.node_id.split(":", 1)[1]
            runway = self.config.runways[runway_id]
            goal = runway.pose if mode in _MODERN_PLANNER_MODES else runway.entry_pose
            return (
                goal,
                goal.heading_deg,
                self.config.launch_max_turn_deg,
                0.0,
                self.config.launch_final_straight_m,
            )
        return (
            target.pose,
            None,
            self.config.recovery_max_turn_deg,
            self.config.recovery_initial_straight_m,
            0.0,
        )

    def _minimum_clearance(self, plan: MotionPlan) -> float:
        """Sampled centre-line clearance to deck edges and fixed obstacles.

        This is a summarising metric for the layout graph, not a continuous
        swept-envelope proof; the environment re-validates every executed path.
        """

        polygons = (self.config.deck_polygon, *self.config.deck_obstacles.values())
        minimum = float("inf")
        for pose in plan.path:
            point = (pose.x, pose.y)
            for polygon in polygons:
                minimum = min(minimum, _polygon_boundary_distance(point, polygon))
        return 0.0 if minimum == float("inf") else minimum


def _path_length(plan: MotionPlan) -> float:
    path = plan.path
    return sum(
        distance((left.x, left.y), (right.x, right.y))
        for left, right in zip(path, path[1:])
    )


def _polygon_boundary_distance(
    point: tuple[float, float], polygon: tuple[tuple[float, float], ...]
) -> float:
    return min(
        point_to_segment_distance(point, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    )


def _normalize_failure(reason: str | None) -> str:
    if reason in {"search_budget_exhausted", FAILURE_BUDGET_EXHAUSTED}:
        return FAILURE_BUDGET_EXHAUSTED
    if reason in {"invalid_request", "no_safe_start"}:
        return FAILURE_INVALID_REQUEST
    return FAILURE_NO_PATH
