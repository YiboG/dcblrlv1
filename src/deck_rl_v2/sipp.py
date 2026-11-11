"""Bounded safe-interval search on a directed, time-parameterised graph.

Times are minutes.  The caller provides conservative safe intervals for the
*whole vehicle footprint* at each node, and an ``edge_clear`` callback checking
the complete moving footprint against all reservations during an edge.  Safe
node intervals alone do not detect head-on or crossing-edge collisions.

Only explicitly nominated nodes permit waiting.  At other nodes, different
arrival times are retained: an early arrival cannot dominate a later arrival
when stopping there is forbidden.  Departure alternatives are explored lazily
in ``time_step`` increments, so this implementation is a bounded, sampled
SIPP variant, not an exact continuous-time or globally complete solver.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Callable


_EPS = 1e-9


@dataclass(frozen=True)
class TimedEdge:
    start: str
    goal: str
    duration: float
    payload: object = None


@dataclass(frozen=True)
class TimedStep:
    edge: TimedEdge
    depart: float
    arrive: float


def sipp_plan(
    start: str,
    goal: str,
    edges: dict[str, list[TimedEdge]],
    safe_intervals: dict[str, tuple[tuple[float, float], ...]],
    earliest: float,
    *,
    edge_clear: Callable[[TimedEdge, float], bool],
    wait_allowed: set[str],
    time_step: float = 1 / 60,
    max_expansions: int = 5000,
    heuristic: Callable[[str], float] | None = None,
) -> tuple[TimedStep, ...] | None:
    """Find a safe path, allowing waits only inside safe node intervals.

    Intervals include their endpoints.  They must already incorporate any
    desired safety margin and terminal occupancy; arrival at ``goal`` does not
    by itself reserve a subsequent parking period.  ``earliest`` must be safe
    at ``start``: the aircraft cannot disappear while awaiting a safe interval.

    A supplied heuristic must be an admissible remaining travel-time bound.
    At most ``max_expansions`` queue items (including departure probes) are
    processed.  ``None`` means no path was found within these discretisation
    and search limits, and is not a proof of physical infeasibility.
    """

    if not math.isfinite(earliest):
        raise ValueError("earliest must be finite")
    if not math.isfinite(time_step) or time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if not isinstance(max_expansions, int) or max_expansions < 1:
        raise ValueError("max_expansions must be a positive integer")

    intervals: dict[str, tuple[tuple[float, float], ...]] = {}
    for node, spans in safe_intervals.items():
        checked: list[tuple[float, float]] = []
        for lower, upper in spans:
            lower, upper = float(lower), float(upper)
            if not math.isfinite(lower) or math.isnan(upper) or upper < lower:
                raise ValueError(f"{node}: invalid safe interval")
            checked.append((lower, upper))
        # Merge overlapping and touching intervals so any allowed waiting is
        # actually continuous, even when callers supply fragmented spans.
        merged: list[tuple[float, float]] = []
        for lower, upper in sorted(checked):
            if merged and lower <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
            else:
                merged.append((lower, upper))
        intervals[node] = tuple(merged)

    for node, outgoing in edges.items():
        for edge in outgoing:
            if edge.start != node:
                raise ValueError(f"{node}: edge start does not match adjacency key")
            if not math.isfinite(edge.duration) or edge.duration < 0:
                raise ValueError("edge duration must be finite and nonnegative")

    start_interval = next(
        (
            index
            for index, (lower, upper) in enumerate(intervals.get(start, ()))
            if lower <= earliest <= upper
        ),
        None,
    )
    if start_interval is None:
        return None
    if start == goal:
        return ()

    estimates: dict[str, float] = {}

    def estimate(node: str) -> float:
        if node not in estimates:
            value = 0.0 if heuristic is None else float(heuristic(node))
            if not math.isfinite(value) or value < 0:
                raise ValueError("heuristic values must be finite and nonnegative")
            estimates[node] = value
        return estimates[node]

    # A waiting node has one dominant arrival per interval; a transit-only
    # node has one state per sampled arrival time.
    def state_key(node: str, index: int, arrival: float):
        return (node, index, None if node in wait_allowed else arrival)

    initial = state_key(start, start_interval, earliest)
    best = {initial: earliest}
    previous: dict[tuple, tuple[tuple, TimedStep]] = {}
    serial = itertools.count()
    queue: list[tuple] = []

    def push_state(key: tuple, arrival: float) -> None:
        heapq.heappush(
            queue, (arrival + estimate(key[0]), next(serial), "state", (key, arrival))
        )

    def push_probe(
        key: tuple,
        arrival: float,
        edge: TimedEdge,
        target_index: int,
        departure: float,
        latest: float,
    ) -> None:
        heapq.heappush(
            queue,
            (
                departure + edge.duration + estimate(edge.goal),
                next(serial),
                "probe",
                (key, arrival, edge, target_index, departure, latest),
            ),
        )

    push_state(initial, earliest)
    expanded = 0
    while queue and expanded < max_expansions:
        _, _, kind, data = heapq.heappop(queue)
        expanded += 1
        if kind == "probe":
            key, arrival, edge, target_index, departure, latest = data
            if best.get(key) != arrival:
                continue
            safe = bool(edge_clear(edge, departure))
            if safe:
                at = departure + edge.duration
                target = state_key(edge.goal, target_index, at)
                if at < best.get(target, math.inf) - _EPS:
                    best[target] = at
                    previous[target] = (key, TimedStep(edge, departure, at))
                    push_state(target, at)
            # For a waiting target, the earliest successful arrival dominates
            # all later arrivals in that same safe interval.  A transit-only
            # target cannot use that dominance rule, so continue lazily.
            if (not safe or edge.goal not in wait_allowed) and key[0] in wait_allowed:
                next_departure = min(departure + time_step, latest)
                if next_departure > departure:
                    push_probe(
                        key, arrival, edge, target_index,
                        next_departure, latest,
                    )
            continue

        key, arrival = data
        if best.get(key) != arrival:
            continue
        node, index, _ = key
        if node == goal:
            steps: list[TimedStep] = []
            while key != initial:
                key, step = previous[key]
                steps.append(step)
            return tuple(reversed(steps))

        _, source_end = intervals[node][index]
        for edge in edges.get(node, ()):
            for target_index, (target_start, target_end) in enumerate(
                intervals.get(edge.goal, ())
            ):
                departure = max(arrival, target_start - edge.duration)
                # Round toward the safe side if subtracting and adding the
                # edge duration placed arrival just below the lower bound.
                if departure + edge.duration < target_start:
                    departure = math.nextafter(departure, math.inf)
                latest = min(source_end, target_end - edge.duration)
                if node not in wait_allowed:
                    # A transit-only node must leave immediately.  In
                    # particular, do not jump forward into a later interval.
                    if departure > arrival:
                        continue
                    departure = arrival
                    latest = min(latest, arrival)
                if departure <= latest and target_start <= departure + edge.duration <= target_end:
                    push_probe(key, arrival, edge, target_index, departure, latest)
    return None
