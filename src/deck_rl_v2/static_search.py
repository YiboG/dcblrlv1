"""Multi-start driver for the static-deck heuristic (route D of the agreed plan).

The existing ``solve_static_deck`` is a deterministic forward rollout.  This
module deliberately starts with the smallest useful search: run that rollout
with several parking rankings, keep every complete feasible plan, and return the
one with the smallest ``launch_start`` timeline.  It is the incumbent generator
that later Beam/LNS work can build on; it does not change the solver's hard
constraints or audit chain.

The RL implementation under ``deck_rl_v2.rl`` is a separate workstream and is
not imported or modified here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .static_deck import solve_static_deck


DEFAULT_VARIANTS = (3, 4, 1, 6, 0, 2, 5, 7, 8)


@dataclass(frozen=True)
class StaticAttempt:
    variant: int
    feasible: bool
    cmax_launch_start: float | None
    wall_seconds: float
    notes: tuple[str, ...]


def _cmax(report) -> float | None:
    try:
        starts = [row.launch_start_min for row in report.plan.schedule.schedules.values()
                  if row.launch_start_min is not None]
        arrivals = [row.recovery_start_min for row in report.plan.schedule.schedules.values()]
        if not starts or not arrivals:
            return None
        return max(starts) - min(arrivals)
    except Exception:
        return None


def solve_static_deck_multistart(scene, *, source, budget, seed, emit,
                                 variants=DEFAULT_VARIANTS, stop_on_first_feasible=True):
    """Run the deterministic rollout under several parking rankings.

    Returns ``(best_report, attempts)``.  A failed attempt is never selected;
    if all attempts fail the last failed report is returned so the caller keeps
    its diagnostic notes.
    """
    best_report = None
    best_cmax = float('inf')
    last_report = None
    attempts: list[StaticAttempt] = []
    for variant in variants:
        started = time.perf_counter()
        emit(f'[search] variant {variant}: start')
        try:
            report = solve_static_deck(
                scene, None, source, started, budget, seed,
                lambda message, variant=variant: emit(f'[v{variant}] {message}'),
                parking_variant=variant,
            )
        except Exception as exc:  # a bad candidate must not abort the whole search
            wall = time.perf_counter() - started
            attempts.append(StaticAttempt(variant, False, None, wall, (str(exc),)))
            emit(f'[search] variant {variant}: exception={exc}')
            report = None
            continue
        if report is None:
            continue
        last_report = report
        wall = time.perf_counter() - started
        cmax = _cmax(report) if report.feasible else None
        attempts.append(StaticAttempt(variant, bool(report.feasible), cmax, wall,
                                      tuple(getattr(report, 'notes', ()) or ())))
        if report.feasible and cmax is not None and cmax < best_cmax:
            best_cmax = cmax
            best_report = report
        emit(f'[search] variant {variant}: feasible={report.feasible} '
             f'cmax={cmax if cmax is not None else "-"} wall={wall:.1f}s')
        if stop_on_first_feasible and best_report is not None:
            break
    if best_report is None:
        # Return the last report so the caller can preserve its fail-closed notes.
        best_report = last_report
    return best_report, attempts
