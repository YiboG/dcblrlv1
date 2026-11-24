from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl_v2.rl.four_stage_physics import (
    FourStagePhysicalPlanner,
    PlannerStatistics,
    PlanningResult,
    PlanningStatus,
    PhysicalPose,
    ReachabilityStatus,
)

from p2_physics_fixtures import physical_spec


def _generate(planner: FourStagePhysicalPlanner, aircraft_count: int, **kwargs):
    return planner.generate_free_recovery_candidates(
        aircraft_count=aircraft_count,
        aircraft_id="A1",
        start_pose=planner.spec.recovery_entry_pose,
        wing_state="UNFOLDED",
        engine_state="RUNNING",
        state_revision=3,
        state_fingerprint="free-state-v3",
        support_goals=(("R1", planner.spec.location_pose("R1")),),
        **kwargs,
    )


def test_twelve_aircraft_never_expose_free_recovery() -> None:
    batch = _generate(FourStagePhysicalPlanner(physical_spec()), 12)
    assert batch.full_legal_candidates == ()
    assert batch.policy_candidates == ()
    assert batch.statistics.sampled == 0
    assert batch.statistics.full_legal_count == 0


def test_thirteen_aircraft_produce_checked_diverse_free_pose_candidates() -> None:
    spec = physical_spec(
        aircraft_ids=("A1",),
        free_sample_count=16,
        free_heading_count=8,
        free_policy_limit=8,
    )
    batch = _generate(FourStagePhysicalPlanner(spec), 13)

    assert batch.full_legal_candidates
    assert batch.policy_candidates
    assert batch.statistics.sampled == 16
    assert batch.statistics.geometrically_valid >= len(batch.full_legal_candidates)
    assert batch.statistics.recovery_success >= len(batch.full_legal_candidates)
    assert batch.statistics.policy_candidate_count == len(batch.policy_candidates)
    assert batch.statistics.coverage_bounds_xy_m is not None
    assert all(
        item.recovery_result.status is PlanningStatus.SUCCESS
        for item in batch.full_legal_candidates
    )
    assert any(
        item.exit_reachability is ReachabilityStatus.SUCCESS
        for item in batch.full_legal_candidates
    )
    coordinates = {(round(item.pose.x_m, 3), round(item.pose.y_m, 3)) for item in batch.policy_candidates}
    headings = {round(item.pose.heading_rad, 3) for item in batch.policy_candidates}
    assert len(coordinates) >= 3
    assert len(headings) >= 3


def test_free_candidate_sequence_is_deterministic_and_reports_truncation() -> None:
    spec = physical_spec(
        aircraft_ids=("A1",),
        free_sample_count=20,
        free_heading_count=5,
        free_policy_limit=3,
    )
    left = _generate(FourStagePhysicalPlanner(spec), 13)
    right = _generate(FourStagePhysicalPlanner(spec), 13)

    assert [item.location_id for item in left.full_legal_candidates] == [
        item.location_id for item in right.full_legal_candidates
    ]
    assert [item.pose for item in left.policy_candidates] == [
        item.pose for item in right.policy_candidates
    ]
    assert len(left.policy_candidates) <= 3
    assert left.statistics.truncated_count == (
        left.statistics.full_legal_count - left.statistics.policy_candidate_count
    )


@pytest.mark.parametrize("status", [PlanningStatus.NO_PATH, PlanningStatus.TIMEOUT])
def test_free_exit_no_path_and_timeout_remain_unknown(monkeypatch, status) -> None:
    spec = physical_spec(aircraft_ids=("A1",), free_sample_count=6, free_heading_count=3)
    planner = FourStagePhysicalPlanner(spec)
    real_plan = planner.plan

    def bounded_failure(request):
        if request.request_id.startswith("free-exit:"):
            return PlanningResult(
                status,
                request.request_id,
                "bounded search did not establish reachability",
                None,
                request.state_revision,
                request.state_fingerprint,
                statistics=PlannerStatistics(timed_out=status is PlanningStatus.TIMEOUT),
            )
        return real_plan(request)

    monkeypatch.setattr(planner, "plan", bounded_failure)
    batch = _generate(planner, 13)
    assert batch.full_legal_candidates
    assert {item.exit_reachability for item in batch.full_legal_candidates} == {
        ReachabilityStatus.UNKNOWN
    }
    assert all(status.value in item.exit_reason for item in batch.full_legal_candidates)


def test_only_proven_free_exit_infeasibility_is_hard_pruned(monkeypatch) -> None:
    spec = physical_spec(aircraft_ids=("A1",), free_sample_count=6, free_heading_count=3)
    planner = FourStagePhysicalPlanner(spec)
    real_plan = planner.plan

    def proof(request):
        if request.request_id.startswith("free-exit:"):
            return PlanningResult(
                PlanningStatus.PROVEN_INFEASIBLE,
                request.request_id,
                "optimistic point relaxation is disconnected",
                None,
                request.state_revision,
                request.state_fingerprint,
            )
        return real_plan(request)

    monkeypatch.setattr(planner, "plan", proof)
    batch = _generate(planner, 13)
    assert batch.full_legal_candidates == ()
    assert batch.policy_candidates == ()
    assert dict(batch.statistics.rejection_counts)["EXIT_PROVEN_INFEASIBLE"] > 0

