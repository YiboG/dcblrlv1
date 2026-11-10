"""Candidate-only integration of the A-stage slot policy with V2."""

from __future__ import annotations

from dataclasses import replace

from ..clearance import build_clearance_report
from ..mission import PlanBuildFailure
from ..pipeline import ScenarioReport, audit_plan
from ..scenario import ScenarioV2
from ..two_phase import _load_travel, build_two_phase_mission, greedy_two_phase
from .dispatch import build_dispatch_observation
from .env import EpisodeOutcome, SlotAllocationEnv


def rollout_slot_policy(
    scenario: ScenarioV2,
    policy,
    *,
    device: str = "cpu",
    launch_actions: bool = False,
) -> EpisodeOutcome:
    """Run a deterministic policy and return its terminal allocation outcome."""

    env = SlotAllocationEnv(scenario, launch_actions=launch_actions)
    return env.rollout(policy, deterministic=True, device=device)


def report_from_fixed_recovery(
    scenario: ScenarioV2,
    fixed_recovery: dict[str, str],
    *,
    scenario_path: str = "<rl-candidate>",
    notes: tuple[str, ...] = (),
    fixed_launch: dict[str, str] | None = None,
    dispatch_policy=None,
) -> ScenarioReport | None:
    """Build and audit a full plan for one recovery/launch assignment."""

    travel = _load_travel(scenario)
    allocation = greedy_two_phase(
        scenario,
        travel,
        fixed_recovery,
        fixed_launch,
        dispatch_policy=dispatch_policy,
    )
    if not allocation.feasible:
        return None
    plan = build_two_phase_mission(scenario, allocation)
    if isinstance(plan, PlanBuildFailure):
        return None
    audit = audit_plan(scenario, plan, dt_min=scenario.dt_min)
    clearance = build_clearance_report(scenario, plan)
    if not audit.ok or not clearance.ok:
        if scenario.max_concurrent_movements > 1:
            serial_scenario = replace(scenario, max_concurrent_movements=1)
            serial_plan = build_two_phase_mission(serial_scenario, allocation)
            if not isinstance(serial_plan, PlanBuildFailure):
                serial_audit = audit_plan(
                    serial_scenario, serial_plan, dt_min=serial_scenario.dt_min
                )
                serial_clearance = build_clearance_report(
                    serial_scenario, serial_plan
                )
                if serial_audit.ok and serial_clearance.ok:
                    return ScenarioReport(
                        scenario_path=scenario_path,
                        scenario=serial_scenario,
                        allocation=allocation,
                        plan=serial_plan,
                        failure=None,
                        audit=serial_audit,
                        clearance=serial_clearance,
                        forbidden=(),
                        attempts=1,
                        wall_seconds=allocation.wall_seconds + serial_plan.wall_seconds,
                        notes=notes + ("RL candidate: serial lane used",),
                        candidate_source="rl",
                    )
        return None
    return ScenarioReport(
        scenario_path=scenario_path,
        scenario=scenario,
        allocation=allocation,
        plan=plan,
        failure=None,
        audit=audit,
        clearance=clearance,
        forbidden=(),
        attempts=1,
        wall_seconds=allocation.wall_seconds + plan.wall_seconds,
        notes=notes,
        candidate_source="rl",
    )


def solve_with_rl_candidate(
    scenario: ScenarioV2,
    baseline: ScenarioReport,
    policy,
    *,
    scenario_path: str = "<memory>",
    device: str = "cpu",
    launch_actions: bool = False,
) -> ScenarioReport:
    """Add one RL candidate to the deterministic baseline portfolio.

    The baseline is never weakened: the RL candidate is used only when its
    complete mission plan passes replay, clearance and frame audit and has a
    strictly shorter makespan.
    """

    outcome = rollout_slot_policy(
        scenario,
        policy,
        device=device,
        launch_actions=launch_actions,
    )
    candidate_note = (
        f"RL candidate: valid={outcome.valid}, feasible={outcome.feasible}, "
        f"allocation={outcome.makespan_min}"
    )
    if not outcome.valid or not outcome.feasible:
        return replace(
            baseline,
            notes=baseline.notes + (candidate_note + "; baseline kept",),
        )
    rl_report = report_from_fixed_recovery(
        scenario,
        outcome.assignment,
        scenario_path=scenario_path,
        notes=(candidate_note,),
        fixed_launch=outcome.launch_assignment if launch_actions else None,
    )
    if rl_report is None:
        return replace(
            baseline,
            notes=baseline.notes + (candidate_note + "; replay failed; baseline kept",),
        )
    baseline_makespan = (
        baseline.plan.makespan_min if baseline.plan is not None else None
    )
    if (
        baseline_makespan is None
        or (
            rl_report.plan is not None
            and rl_report.plan.makespan_min < baseline_makespan - 1e-6
        )
    ):
        return replace(
            rl_report,
            notes=rl_report.notes
            + (
                f"RL replay {rl_report.plan.makespan_min:.2f} min selected over "
                f"baseline {baseline_makespan}",
            ),
        )
    return replace(
        baseline,
        notes=baseline.notes
        + (
            candidate_note
            + f"; RL replay {rl_report.plan.makespan_min:.2f} min not shorter; "
            "baseline kept",
        ),
    )


def solve_with_dispatch_candidate(
    scenario: ScenarioV2,
    baseline: ScenarioReport,
    policy,
    *,
    scenario_path: str = "<memory>",
    device: str = "cpu",
) -> ScenarioReport:
    """B2 candidate: keep the baseline allocation, learn the dispatch order.

    The policy only selects among candidate events produced by
    ``greedy_two_phase``; timing, path and collision checks remain the same.
    """

    if baseline.plan is None:
        return baseline
    fixed_recovery = dict(baseline.allocation.assignments)
    fixed_launch = dict(baseline.allocation.launch_assignments)

    def choose(snapshot):
        observation = build_dispatch_observation(scenario, snapshot)
        return policy.act(
            observation,
            deterministic=True,
            device=device,
        )[0]

    rl_report = report_from_fixed_recovery(
        scenario,
        fixed_recovery,
        scenario_path=scenario_path,
        notes=("B2 dispatch candidate",),
        fixed_launch=fixed_launch,
        dispatch_policy=choose,
    )
    candidate_note = (
        "B2 dispatch candidate: no replay"
        if rl_report is None
        else f"B2 dispatch replay {rl_report.plan.makespan_min:.2f} min"
    )
    if rl_report is None or not rl_report.feasible:
        return replace(
            baseline,
            notes=baseline.notes + (candidate_note + "; baseline kept",),
        )
    baseline_makespan = baseline.plan.makespan_min
    if rl_report.plan is not None and rl_report.plan.makespan_min < baseline_makespan - 1e-6:
        return replace(
            rl_report,
            notes=rl_report.notes
            + (
                f"B2 replay {rl_report.plan.makespan_min:.2f} min selected over "
                f"baseline {baseline_makespan:.2f} min",
            ),
        )
    return replace(
        baseline,
        notes=baseline.notes
        + (candidate_note + "; baseline kept",),
    )
