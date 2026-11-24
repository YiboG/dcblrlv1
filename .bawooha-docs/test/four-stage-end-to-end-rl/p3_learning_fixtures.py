"""Deterministic P3 graph/BC fixtures with two genuinely different layouts."""

from __future__ import annotations

from dataclasses import replace
import math

from deck_rl_v2.rl.four_stage_contracts import (
    ActionCandidate,
    ActionType,
    ArrivalConfig,
    ArrivalMode,
    StageRelationMode,
)
from deck_rl_v2.rl.four_stage_physics import LocationPose, PhysicalPose

from p2_physics_fixtures import physical_spec
from scenario_fixtures import single_aircraft_scenario


class SemanticRuleExpert:
    """Stable public-catalogue rule whose tie-breakers are observable features."""

    _priority = {
        ActionType.RECOVER: 0,
        ActionType.LAUNCH: 1,
        ActionType.CHANGE_STATE: 2,
        ActionType.START_TASK: 3,
        ActionType.MOVE: 4,
        ActionType.ADVANCE: 5,
    }

    def choose(self, actions: tuple[ActionCandidate, ...]) -> ActionCandidate:
        if not actions:
            raise ValueError("cannot choose from an empty action catalogue")

        def key(action: ActionCandidate):
            attributes = dict(action.attributes)
            return (
                self._priority[action.action_type],
                float(action.estimated_duration_min),
                float(attributes.get("path_length_m") or 0.0),
                -float(attributes.get("minimum_clearance_m") or 0.0),
                action.action_id,
            )

        return min(actions, key=key)


def physical_learning_scenario(
    *,
    layout: str = "horizontal",
    arrival_mode: ArrivalMode = ArrivalMode.FIXED,
    relation_mode: StageRelationMode = StageRelationMode.BATCH_BARRIER,
):
    """Return a fully audited P2 lifecycle used by P3 expert collection.

    ``horizontal`` and ``vertical`` use different deck geometry and route
    orientation, so they are separate layout families rather than small
    perturbations of one base layout.
    """

    base = single_aircraft_scenario(
        arrival_mode=arrival_mode,
        relation_mode=relation_mode,
    )
    routes = tuple(
        replace(
            item,
            motion_mode=type(item.motion_mode).TAXI_FORWARD,
            vehicle_id=None,
            vehicle_start_location_id=None,
            tow_subphases=(),
        )
        if item.origin_id == "R1" and item.destination_id == "P1"
        else item
        for item in base.routes
    )
    if layout == "horizontal":
        model = physical_spec(
            aircraft_ids=("A1",),
            vehicle_ids=(),
            free_regions=(),
            free_sample_count=4,
            free_policy_limit=2,
        )
        model = replace(model, model_id="p3-horizontal-layout")
    elif layout == "vertical":
        poses = {
            "R1": PhysicalPose(0.0, 0.0, math.pi / 2.0),
            "R2": PhysicalPose(12.0, 0.0, math.pi / 2.0),
            "P1": PhysicalPose(0.0, 30.0, math.pi / 2.0),
            "P2": PhysicalPose(12.0, 30.0, math.pi / 2.0),
            "DEPOT": PhysicalPose(-15.0, -20.0, math.pi / 2.0),
        }
        model = physical_spec(
            aircraft_ids=("A1",),
            vehicle_ids=(),
            deck=((-45.0, -60.0), (45.0, -60.0), (45.0, 85.0), (-45.0, 85.0)),
            free_regions=(),
            free_sample_count=4,
            free_policy_limit=2,
        )
        model = replace(
            model,
            model_id="p3-vertical-layout",
            location_poses=tuple(
                LocationPose(item.location_id, poses[item.location_id])
                for item in model.location_poses
            ),
            recovery_entry_pose=PhysicalPose(0.0, -30.0, math.pi / 2.0),
            launch_exit_pose=PhysicalPose(0.0, 60.0, math.pi / 2.0),
        )
    else:
        raise ValueError(f"unknown P3 layout family {layout!r}")

    aircraft = tuple(
        replace(item, aircraft_type="P3_TEST_FIGHTER") for item in base.aircraft
    )
    operations = tuple(
        replace(
            item,
            operation_type=(
                item.state_change.value
                if item.state_change is not None
                else "SERVICE"
            ),
        )
        for item in base.operations
    )
    sites = tuple(
        replace(item, pose_xyh=model.location_pose(item.site_id).as_xyh_deg())
        for item in base.sites
    )
    arrival = (
        ArrivalConfig(ArrivalMode.FIXED, fixed_times_min=(("A1", 0.0),))
        if arrival_mode is ArrivalMode.FIXED
        else ArrivalConfig(ArrivalMode.MIN_INTERVAL, minimum_intervals_min=())
    )
    config = replace(
        base.config,
        scenario_identity=(
            f"p3-{layout}-{arrival_mode.value.lower()}-"
            f"{relation_mode.value.lower()}"
        ),
        arrival=arrival,
        prelaunch_launch_mode=relation_mode,
    )
    return replace(
        base,
        config=config,
        aircraft=aircraft,
        sites=sites,
        operations=operations,
        routes=routes,
        vehicles=(),
        physical_model=model,
    )


def turning_learning_scenario():
    """Horizontal P2 lifecycle whose recovery has two distinct legal curves."""

    base = physical_learning_scenario(layout="horizontal")
    location_poses = tuple(
        replace(item, pose=PhysicalPose(20.0, 10.0, math.pi / 2.0))
        if item.location_id == "R1"
        else item
        for item in base.physical_model.location_poses
    )
    sites = tuple(
        replace(item, pose_xyh=(20.0, 10.0, 90.0))
        if item.site_id == "R1"
        else item
        for item in base.sites
    )
    return replace(
        base,
        config=replace(
            base.config,
            scenario_identity="p3-turning-two-candidate-train",
        ),
        sites=sites,
        physical_model=replace(
            base.physical_model,
            model_id="p3-turning-two-candidate-model",
            location_poses=location_poses,
        ),
    )


__all__ = [
    "SemanticRuleExpert",
    "physical_learning_scenario",
    "turning_learning_scenario",
]
