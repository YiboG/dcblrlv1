"""One-shot, input-only single-aircraft routing and JSON output."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from shapely.errors import GEOSException

from .contracts import RouteInputError, RouteRequest, RouteResponse
from .motion import MotionPath, advance, wrap_angle
from .planner import SearchOptions, SearchResult, search_path
from .scene import RouteScene
from .trajectory import TrajectoryLimitError, sample_trajectory


@dataclass(frozen=True)
class RouteOptions:
    clearance_m: float = 1.0
    sample_period_s: float = 0.02
    time_limit_seconds: float = 15.0
    max_frames: int = 1_000_000
    analyze_soft: bool = True
    search: SearchOptions = field(default_factory=SearchOptions)

    def __post_init__(self):
        for key in ("clearance_m", "sample_period_s", "time_limit_seconds"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 or (key != "clearance_m" and value == 0):
                raise ValueError(f"{key}: invalid finite nonnegative/positive option")
        if isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 1:
            raise ValueError("max_frames must be a positive integer")
        if not isinstance(self.analyze_soft, bool):
            raise ValueError("analyze_soft must be boolean")
        if not isinstance(self.search, SearchOptions):
            raise ValueError("search must be SearchOptions")


def _nodes(request: RouteRequest, path: MotionPath) -> list[dict]:
    poses = [path.start]
    current = path.start
    for segment in path.segments:
        current = advance(current, segment)
        poses.append(current)
    if not path.segments and request.goal_id is not None and request.goal_id != request.start_id:
        poses.append(path.end)
    used = {str(item.id) for item in request.anchors}
    serial = 0

    def generated_id():
        nonlocal serial
        while True:
            serial += 1
            value = f"route:generated:{serial}"
            if value not in used:
                used.add(value)
                return value

    result = []
    for i, pose in enumerate(poses):
        key = request.start_id if i == 0 else request.goal_id if i == len(poses) - 1 else None
        if key is None:
            key = generated_id()
        result.append({"id": key, "x": pose.x, "y": pose.y, "theta": wrap_angle(pose.theta)})
    return result


def _run_search(request, scene, options, deadline, *, ignore_soft=False, seconds=None) -> SearchResult:
    checker = scene.checker(options.clearance_m, ignore_soft=ignore_soft)
    checker.deadline = deadline
    try:
        # Only a genuinely optimistic relaxation is used as a no-path proof.
        for name, pose in (("start", request.start), ("goal", request.goal)):
            if not checker.pose_valid(pose):
                return SearchResult(None, "PROVEN_UNREACHABLE", f"{name} footprint violates deck, obstacle or clearance constraints")
        proof = checker.relaxed_disconnection_reason(request.start, request.goal)
        if proof:
            return SearchResult(None, "PROVEN_UNREACHABLE", proof)
    except TimeoutError:
        return SearchResult(None, "SEARCH_LIMIT", "route geometry-check budget exhausted")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return SearchResult(None, "SEARCH_LIMIT", "route time budget exhausted")
    limit = min(remaining, seconds) if seconds is not None else remaining
    if options.search.time_limit_seconds is not None:
        limit = min(limit, options.search.time_limit_seconds)
    return search_path(request.start, request.goal, request.aircraft.min_radius, request.mode == 1, checker, replace(options.search, time_limit_seconds=limit))


def _plan_route(payload: dict[str, Any] | RouteRequest, options: RouteOptions | None = None) -> RouteResponse:
    """Plan without consulting ship IDs, scenario YAMLs, or aircraft catalogues.

    Invalid input returns INVALID_INPUT. Only FOUND carries executable frames.
    NEEDS_CLEARANCE describes a conditional candidate by IDs, never by unsafe
    ordinary `paths`. A bounded planner failure never becomes a no-path proof.
    """
    options = options or RouteOptions()
    started = time.monotonic()
    deadline = started + options.time_limit_seconds
    try:
        request = payload if isinstance(payload, RouteRequest) else RouteRequest.from_dict(payload)
    except (RouteInputError, ValueError, OverflowError) as exc:
        return RouteResponse(status="INVALID_INPUT", reason=str(exc))
    if options.time_limit_seconds < time.get_clock_info("monotonic").resolution:
        return RouteResponse(status="SEARCH_LIMIT", reason="route budget is below the monotonic clock resolution")
    scene = RouteScene.from_request(request)
    soft = tuple(item for item in scene.obstacles if item.soft)
    diagnostics = {
        "clearance_m": options.clearance_m,
        "sample_period_s": options.sample_period_s,
        "wings": request.aircraft.wings,
        "tow_vehicle_included": False,
        "min_radius_m": request.aircraft.min_radius,
        "optimality_proved": False,
    }
    # Reserve some of the single overall budget for a conditional-clearance
    # analysis, instead of silently giving each phase a fresh full budget.
    strict_seconds = max(1e-6, (deadline - time.monotonic()) * (0.65 if soft and options.analyze_soft else 1.0))
    strict = _run_search(request, scene, options, deadline, seconds=strict_seconds)
    diagnostics.update(strict_status=strict.status, expanded=strict.expanded)
    if strict.path is not None:
        path = strict.path
        checker = scene.checker(options.clearance_m)
        checker.deadline = deadline
        try:
            if not checker.path_valid(path):
                return RouteResponse(status="NOT_FOUND", reason="final swept-footprint verification failed", diagnostics=diagnostics)
            if time.monotonic() >= deadline:
                raise TimeoutError
            trajectory = sample_trajectory(path, request.aircraft.max_speed, request.aircraft.acceleration, options.sample_period_s, options.max_frames, deadline=deadline)
            if time.monotonic() >= deadline:
                raise TimeoutError
        except TrajectoryLimitError as exc:
            return RouteResponse(status="OUTPUT_LIMIT", reason=str(exc), diagnostics=diagnostics)
        except TimeoutError:
            return RouteResponse(status="SEARCH_LIMIT", reason="overall route budget exhausted during final verification/trajectory generation", diagnostics=diagnostics)
        diagnostics.update(
            duration_s=trajectory.duration_s,
            frame_count=len(trajectory.points),
            path_length_m=path.length_m,
            motion_segments=[{"length_m": segment.length, "curvature_per_m": segment.curvature} for segment in path.segments],
        )
        return RouteResponse(
            paths=[list(point) for point in trajectory.points], path_nodes=_nodes(request, path),
            cost=path.length_m, is_path_accessible=True, status="FOUND", reason=strict.reason, diagnostics=diagnostics,
        )
    if soft and options.analyze_soft:
        relaxed = _run_search(request, scene, options, deadline, ignore_soft=True)
        diagnostics.update(clearance_search_status=relaxed.status, clearance_expanded=relaxed.expanded)
        if relaxed.path is not None:
            blockers = []
            try:
                for obstacle in soft:
                    checker = scene.checker(options.clearance_m, only_ids={str(obstacle.id)})
                    checker.deadline = deadline
                    if not checker.path_valid(relaxed.path):
                        blockers.append(obstacle.id)
                # A strict-search miss might have been a search limitation;
                # don't call a safe candidate 'needs clearance' with no blockers.
                if not blockers:
                    checker = scene.checker(options.clearance_m)
                    checker.deadline = deadline
                    if checker.path_valid(relaxed.path):
                        trajectory = sample_trajectory(relaxed.path, request.aircraft.max_speed, request.aircraft.acceleration, options.sample_period_s, options.max_frames, deadline=deadline)
                        if time.monotonic() >= deadline:
                            raise TimeoutError
                        diagnostics.update(duration_s=trajectory.duration_s, frame_count=len(trajectory.points), path_length_m=relaxed.path.length_m,
                            motion_segments=[{"length_m": s.length, "curvature_per_m": s.curvature} for s in relaxed.path.segments])
                        return RouteResponse(paths=[list(p) for p in trajectory.points], path_nodes=_nodes(request, relaxed.path), cost=relaxed.path.length_m, is_path_accessible=True, status="FOUND", reason="clearance search produced a path verified against every obstacle", diagnostics=diagnostics)
                if blockers:
                    diagnostics.update(clearance_candidate_cost_m=relaxed.path.length_m, clearance_set_is_minimal=False)
                    return RouteResponse(soft_obstacles=blockers, status="NEEDS_CLEARANCE", reason="a candidate is feasible only after the listed soft obstacles are removed; no relocation schedule is implied", diagnostics=diagnostics)
            except TimeoutError:
                return RouteResponse(status="SEARCH_LIMIT", reason="budget exhausted while verifying soft-obstacle blockers", diagnostics=diagnostics)
            except TrajectoryLimitError as exc:
                return RouteResponse(status="OUTPUT_LIMIT", reason=str(exc), diagnostics=diagnostics)
        # If even deleting all movable obstacles cannot help and that failure
        # has a necessary-condition proof, it proves current unreachability too.
        if relaxed.status == "PROVEN_UNREACHABLE":
            diagnostics["unreachable_even_after_clearing_soft"] = True
            return RouteResponse(status=relaxed.status, reason=relaxed.reason, diagnostics=diagnostics)
        if strict.status == "PROVEN_UNREACHABLE":
            diagnostics["conditional_clearance_unresolved"] = True
            return RouteResponse(status=strict.status, reason=strict.reason, diagnostics=diagnostics)
        if relaxed.status == "SEARCH_LIMIT" or strict.status == "SEARCH_LIMIT":
            return RouteResponse(status="SEARCH_LIMIT", reason="no validated route found within the shared search budget", diagnostics=diagnostics)
    return RouteResponse(status=strict.status, reason=strict.reason, diagnostics=diagnostics)


def plan_route(payload: dict[str, Any] | RouteRequest, options: RouteOptions | None = None) -> RouteResponse:
    """Return a structured outcome, including numerical representation limits.

    The boundary accepts real-valued geometry represented by finite floats;
    a derived curve or GEOS operation can still exceed floating-point limits.
    Such failure is neither a route nor a proof that the route is impossible.
    """
    try:
        return _plan_route(payload, options)
    except (ArithmeticError, ValueError, GEOSException) as exc:
        return RouteResponse(status="NUMERICAL_LIMIT", reason=f"cannot certify geometry/trajectory at these numeric scales: {exc}")


def plan_route_file(input_path: str | Path, output_path: str | Path, options: RouteOptions | None = None) -> RouteResponse:
    import json

    try:
        request = RouteRequest.from_json(input_path)
        result = plan_route(request, options)
    except RouteInputError as exc:
        result = RouteResponse(status="INVALID_INPUT", reason=str(exc))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
