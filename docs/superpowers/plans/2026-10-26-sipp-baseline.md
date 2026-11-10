# Fixed-Priority Grid SIPP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a deterministic integer-time Safe Interval Path Planner for reverse-capable towing, including sequential prioritized multi-aircraft planning and environment integration.

**Architecture:** `SIPPMotionPlanner` reuses the existing deck/static-collision checks and reservation trajectories. Search states contain a 2-D grid node and one safe interval; moves can wait within the current interval and arrive within a neighbor interval. Final trajectories are rechecked by `timed_trajectory_conflicts` and the existing environment envelope validator.

**Tech Stack:** Python 3.10 via `py`, dataclasses, heapq, NumPy-free geometry, existing `DeterministicMotionPlanner`, `MotionPlan`, `MovementReservation`, pytest.

## Global Constraints

- Scope is 2-D reverse-capable towing, not bicycle-kinematic recovery/launch and not a global-optimality claim.
- Time is integer ticks; move durations round up conservatively. Reservation unsafe intervals round outward.
- `NO_PATH`/timeout currently maps to `MotionPlan | None` for legacy compatibility; no Euclidean fallback.
- `plan_prioritized` preserves input priority and returns no complete solution if any request fails.
- No commits and no long training.

---

### Task 1: SIPP Search and Prioritized Wrapper

**Files:**
- Modify: `src/deck_rl/planner.py`
- Create: `tests/test_sipp.py`

**Interfaces:**
- `SIPPMotionPlanner(DeterministicMotionPlanner)` with `time_step_min` and `max_time_min`.
- `MotionRequest(aircraft_id, start, goal, clearance_m, speed_mps, earliest_start_time_min, allow_reverse=True, max_turn_deg=180, final_heading_deg=None)`.
- `PrioritizedMotionPlan(plans, reservations)` with `expanded_nodes` and `planner_name`.
- `plan_prioritized(requests, circular_obstacles=(), dynamic_reservations=())`.

- [ ] Write failing tests for static shortest path, dynamic-reservation waiting, no safe start interval, prioritized reservation propagation and expansion budget exhaustion.
- [ ] Verify RED before implementation.
- [ ] Implement segment/circle time intersection, safe-interval construction, SIPP search and the sequential wrapper.
- [ ] Verify targeted tests GREEN, including monotonic timestamps and no authoritative time-space conflicts.

### Task 2: Configuration and Environment Integration

**Files:**
- Modify: `src/deck_rl/config.py`, `src/deck_rl/env.py`
- Test: `tests/test_sipp.py`, `tests/test_config_and_geometry.py`

**Interfaces:**
- `motion_planner.planner_mode='sipp_grid'` with `sipp_time_step_min` and `sipp_max_time_min`.
- SIPP requires full aircraft-envelope validation and reverse-capable towing; recovery/launch semantics remain unchanged.

- [ ] Add failing config/integration tests for invalid time parameters and a small successful SIPP environment episode.
- [ ] Implement validation and planner construction without changing legacy/hybrid profiles.
- [ ] Run all SIPP/config/environment tests and the complete suite.

### Task 3: Review and Baseline Evidence

- [ ] Request read-only review of interval math, search completeness within the discrete model, collision fallback, priority semantics and backward compatibility.
- [ ] Run one generated scenario using SIPP and the same heuristic policy; compare its makespan and status against the legacy planner without claiming superiority.
- [ ] Record parameters, output fingerprints, tests and remaining CBS integration work in the audit.
