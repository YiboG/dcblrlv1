# Curvature-Constrained Dubins and Reeds–Shepp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add thesis-grounded Dubins and Reeds–Shepp paths with aircraft/towing minimum-turn-radius enforcement to the existing Hybrid A*, SIPP and CBS planning flow.

**Architecture:** A dependency-light `curves.py` owns analytic paths, signed segments, exact arc-length samples and validation. Hybrid A* uses analytic goal connections; towing SIPP uses analytic curve edges while retaining integer-time waits and reservations. A new opt-in YAML enables the behavior without changing legacy profiles.

**Tech Stack:** Python 3.10 via `py`, dataclasses, math, existing Pose/TimedPose/Shapely planners, pytest.

## Global Constraints

- Source thesis: `docs/research/limengzhao_thesis.md:1068-1160`; `R_min = wheelbase_m / tan(max_steer_deg)`, with positive wheelbase and `0 < max_steer_deg < 90`.
- Forward taxi uses Dubins; reverse-capable towing uses Reeds–Shepp. Never silently fall back to straight/polyline motion in curvature mode.
- All returned paths must pass existing static, dynamic-reservation and environment full-envelope checks.
- Legacy YAML behavior and fingerprints remain unchanged. Curvature behavior is enabled only by `configs/carrier_deck_v1_curvature.yaml` or explicit planner arguments.
- No Git commits, no RL training, no unsupported continuous-optimality or measured-tractor-parameter claims.
- Run Python with `py`, never bare `python`.

---

### Task 1: Analytic Curve Engine

**Files:**
- Create: `src/deck_rl/curves.py`
- Create: `tests/test_curves.py`

**Interfaces:**
- `CurveSegment(kind, length, curvature_sign)` and `CurvePath(poses, segments, length_m, word, sample_distances_m)`.
- `minimum_turn_radius_m(wheelbase_m: float, max_steer_deg: float) -> float`.
- `dubins_path(start: Pose, goal: Pose, min_radius_m: float, step_m: float = 0.25) -> CurvePath`.
- `reeds_shepp_path(start: Pose, goal: Pose, min_radius_m: float, step_m: float = 0.25) -> CurvePath`.
- `validate_curvature(path: CurvePath, min_radius_m: float, allow_reverse: bool) -> bool`.

- [ ] Write failing tests for radius validation, forward straight length, reverse straight length, endpoint closure, six Dubins words across representative poses, Reeds–Shepp base-word coverage, signed directions and exact cumulative arc length.

```python
def test_reverse_straight_uses_negative_reeds_shepp_segment():
    path = reeds_shepp_path(Pose(0, 0, 0), Pose(-4, 0, 0), 2.0)
    assert path.length_m == pytest.approx(4.0)
    assert any(segment.kind == "S" and segment.length < 0 for segment in path.segments)
    assert path.sample_distances_m[-1] == pytest.approx(4.0)
    assert validate_curvature(path, 2.0, allow_reverse=True)
```

- [ ] Run `py -m pytest tests/test_curves.py -q`; confirm import failure before implementation.
- [ ] Implement normalized-pose Dubins CSC/CCC formulas and Reeds–Shepp pathwords for CSC, CCC, CCCC, CCSC and CCSCC with left/right, forward/backward and reflected transforms. Reject non-finite candidate parameters and choose minimum total absolute normalized length.
- [ ] Implement exact constant-curvature integration. For segment signed length `s`, curvature `k=curvature_sign/min_radius_m`, use `theta=theta0+k*s`, `x=x0+(sin(theta)-sin(theta0))/k`, `y=y0-(cos(theta)-cos(theta0))/k`; use straight integration when `k=0`. Sample at `ceil(abs(s)/step_m)` subdivisions and store cumulative `abs(s)` distances.
- [ ] Run `py -m pytest tests/test_curves.py -q`; require all curve tests green.

### Task 2: Hybrid A* Analytic Connections and Exact Arc-Length Timing

**Files:**
- Modify: `src/deck_rl/planner.py`
- Modify: `tests/test_hybrid_motion.py`

**Interfaces:**
- Optional constructor arguments `curve_model: str | None = None`, `curve_step_m: float = 0.25`.
- Existing `plan_motion(..., allow_reverse, max_turn_deg, wheelbase_m)` selects Dubins for `allow_reverse=False` and Reeds–Shepp for `allow_reverse=True` when enabled.

- [ ] Add failing tests for exact goal connection, planner name, radius validation and no endpoint snap.

```python
plan = planner_with_dubins.plan_motion(
    Pose(0, 0, 0), Pose(12, 8, 90),
    clearance_m=0.1, circular_obstacles=(), dynamic_reservations=(),
    earliest_start_time_min=0, speed_mps=1.0,
    allow_reverse=False, max_turn_deg=60, wheelbase_m=6.0,
)
assert plan.path[-1].x == pytest.approx(12)
assert plan.path[-1].y == pytest.approx(8)
assert plan.path[-1].heading_deg % 360 == pytest.approx(90)
assert plan.planner_name == "hybrid_astar_dubins"
assert plan.duration_min > math.hypot(12, 8) / 60
```

- [ ] Run the new tests and confirm failure because analytic mode is absent.
- [ ] Add a static-collision-gated analytic connection at the root and during Hybrid expansion. Reconstruct mixed primitive/curve paths without changing legacy mode.
- [ ] Carry cumulative exact arc distances through bicycle primitives and analytic connectors; time samples by those distances rather than chord length.
- [ ] Run `py -m pytest tests/test_hybrid_motion.py tests/test_curves.py -q`.

### Task 3: Reeds–Shepp SIPP Edges, Waiting and CBS

**Files:**
- Modify: `src/deck_rl/planner.py`
- Modify: `src/deck_rl/cbs.py` only if planner metadata requires it
- Modify: `tests/test_sipp.py`
- Modify: `tests/test_cbs.py`

**Interfaces:**
- `SIPPMotionPlanner(..., curve_model: str | None = None, curve_step_m: float = 0.25)`.
- Curvature mode requires `allow_reverse=True`, positive `wheelbase_m`, and valid `max_turn_deg`; edge geometry and duration come from `reeds_shepp_path`.

- [ ] Add failing tests for curved edge radius, exact goal heading without in-place rotation, dynamic wait preservation and a CBS crossing case using curvature-enabled planners.

```python
plan = curvature_planner.plan_motion(
    Pose(0, 0, 0), Pose(4, 0, 90),
    clearance_m=0.1, circular_obstacles=(), dynamic_reservations=(),
    earliest_start_time_min=0, speed_mps=1.0,
    allow_reverse=True, max_turn_deg=60, wheelbase_m=6.0,
)
assert plan is not None
assert plan.path[-1].heading_deg == pytest.approx(90)
assert not any(
    (a.x, a.y) == (b.x, b.y) and a.heading_deg != b.heading_deg
    for a, b in zip(plan.path, plan.path[1:])
)
```

- [ ] Run new tests and confirm failure before modifying production code.
- [ ] Replace curvature-mode grid edges and goal connections with cached Reeds–Shepp connectors. Keep Euclidean heuristic as a lower bound, but compute edge costs from analytic length.
- [ ] Reconstruct each curve edge over its allocated integer-tick interval using exact sample distances. Preserve explicit dwell points and run continuous time-aligned reservation checks on every curve edge.
- [ ] Disable in-place goal rotation and legacy polyline turn checks only for curvature mode; validate returned curve segments instead.
- [ ] Run `py -m pytest tests/test_sipp.py tests/test_cbs.py tests/test_curves.py -q`.

### Task 4: Configuration, Vehicle Parameters and End-to-End Evidence

**Files:**
- Modify: `src/deck_rl/config.py`
- Modify: `src/deck_rl/env.py`
- Modify: `src/deck_rl/visualization.py` only for optional configured-parameter export
- Create: `configs/carrier_deck_v1_curvature.yaml`
- Create: `tests/test_curvature_integration.py`
- Create: `docs/curvature_planning.md`

**Interfaces:**
- `MotionPlannerConfig.curve_model: str | None`, `curve_step_m: float | None`.
- `ScenarioConfig.tow_wheelbase_m: float | None`; tow uses this first and otherwise falls back to the aircraft wheelbase.
- New profile sets `planner_mode: sipp_grid`, `curve_model: reeds_shepp`, `curve_step_m: 0.25`, `sipp_heuristic_weight: 1.0`.

- [ ] Write failing tests for YAML loading, invalid models/radii, taxi aircraft wheelbase, explicit tow wheelbase and thesis fallback. Use a small deck fixture for fast planner-level integration and the existing generated case for a smoke attempt.
- [ ] Run `py -m pytest tests/test_curvature_integration.py -q` and confirm missing-field failures.
- [ ] Add optional fields at dataclass defaults, parse and validate them, and pass them through environment construction. Composite selects Reeds–Shepp towing and Dubins forward motion. Do not add empty optional fields to legacy summaries.
- [ ] Run `py -m pytest tests/test_curvature_integration.py tests/test_config_and_geometry.py tests/test_sipp.py tests/test_cbs.py -q`.
- [ ] Save real forward/towing curve trajectories, effective wheelbases, radii, statuses and timing to `output/baseline/curvature_demo.json`; document any scenario that is geometrically infeasible rather than weakening constraints.
- [ ] Run `py -m compileall -q src/deck_rl`, `py -m pytest -q | tee output/baseline/pytest_after_curvature.txt`, and inspect the exit code and final counts.
- [ ] Update `docs/HANDOFF.md` with actual capabilities, evidence and remaining continuous-collision/tractor-calibration limits.
