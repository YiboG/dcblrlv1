# Small-Scale Discrete CBS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a small-scale Conflict-Based Search layer over SIPP to produce jointly collision-free multi-aircraft plans and explicit optimality/budget outcomes within a stated discrete model.

**Architecture:** Root plans are generated independently. Each high-level iteration detects the first pairwise trajectory conflict and creates two branches by replanning one agent with the other agent's trajectory as a reservation. Best-first ordering uses joint makespan; no conflict means a solution was found.

**Tech Stack:** Python 3.10 via `py`, existing `SIPPMotionPlanner`, `MotionRequest`, `MovementReservation`, `TimedTrajectory`, heapq, pytest.

## Global Constraints

- `heuristic_weight=1.0` for all CBS low-level searches; no weighted-optimality claim.
- Optimality statements are limited to the explicit grid, time tick, motion primitives and collision model; no continuous-deck global-optimal claim.
- Goal and start occupancy are included in joint conflict detection. Every replan returns `None` on failure rather than a fallback trajectory.
- No long training and no commits.

---

### Task 1: Joint Reservation and Conflict Detection

**Files:**
- Create: `src/deck_rl/cbs.py`
- Create: `tests/test_cbs.py`

**Interfaces:**
- `Conflict(agent_a, agent_b, location, start_time, end_time)`.
- `CBSResult(plans, reservations, makespan_min, expanded_nodes, low_level_expanded_nodes, status)`.
- `ConflictBasedSearch.solve(requests, circular_obstacles=(), dynamic_reservations=())`.

- [ ] Write failing tests for independent no-conflict plans, head-on conflict resolution, goal occupancy conflict, no-solution corridor and budget exhaustion.
- [ ] Implement joint reservation construction and first-conflict detection before writing high-level search.
- [ ] Run the conflict-detection tests until correct.

### Task 2: Best-First Replanning

**Files:**
- Modify: `src/deck_rl/cbs.py`, `tests/test_cbs.py`

**Interfaces:**
- Best-first node key `(makespan_min, expanded_nodes)`.
- Status `optimal`, `no_solution`, `budget_exhausted`.
- Result includes high-level and low-level expansion counts.

- [ ] Implement two-way branch generation and joint makespan ordering.
- [ ] Verify independent plans, head-on detour/wait and goal-conflict replanning.
- [ ] Verify no-solution and budget statuses and all returned joint trajectories pass conflict checks.

### Task 3: Evidence and Review

- [ ] Run `py -m pytest tests/test_cbs.py tests/test_sipp.py -q` and the complete suite.
- [ ] Request read-only review of conflict completeness, branch semantics, optimal-status wording and budget behavior.
- [ ] Record what is and is not proved by the discrete CBS baseline, and update the phase audit.
