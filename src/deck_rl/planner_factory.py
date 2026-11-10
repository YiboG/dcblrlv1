"""Construct the deterministic motion planner selected by a scenario profile.

The environment and the static reachability index must agree on planner
construction; keeping one factory prevents the two call sites from drifting
apart in resolution, budgets or curvature settings.
"""

from __future__ import annotations

from .config import ScenarioConfig
from .planner import (
    CompositeMotionPlanner,
    DeterministicMotionPlanner,
    HybridAStarMotionPlanner,
    SIPPMotionPlanner,
)


def build_motion_planner(
    config: ScenarioConfig, *, seed: int = 0
) -> DeterministicMotionPlanner:
    """Return the planner configured by ``config.environment.motion_planner``."""

    planner_config = config.environment.motion_planner
    planner_args = dict(
        dogleg_offsets_m=planner_config.dogleg_offsets_m,
        final_heading_tolerance_deg=planner_config.final_heading_tolerance_deg,
        tow_grid_resolution_m=planner_config.tow_grid_resolution_m,
        tow_grid_max_expansions=planner_config.tow_grid_max_expansions,
        tow_grid_goal_tolerance_factor=planner_config.tow_grid_goal_tolerance_factor,
    )
    if planner_config.planner_mode == "sipp_grid":
        towing_planner = SIPPMotionPlanner(
            config.deck_polygon,
            tuple(config.deck_obstacles.values()),
            **planner_args,
            time_step_min=(
                planner_config.sipp_time_step_min
                if planner_config.sipp_time_step_min is not None
                else 1.0 / 60.0
            ),
            max_time_min=(
                planner_config.sipp_max_time_min
                if planner_config.sipp_max_time_min is not None
                else config.max_time_min
            ),
            heuristic_weight=(
                planner_config.sipp_heuristic_weight
                if planner_config.sipp_heuristic_weight is not None
                else 1.0
            ),
            rotation_speed_deg_s=(
                planner_config.sipp_rotation_speed_deg_s
                if planner_config.sipp_rotation_speed_deg_s is not None
                else 30.0
            ),
            curve_model=planner_config.curve_model,
            curve_step_m=(
                planner_config.curve_step_m
                if planner_config.curve_step_m is not None
                else 0.25
            ),
        )
        hybrid_values = (
            planner_config.path_grid_resolution_m,
            planner_config.heading_resolution_deg,
            planner_config.motion_primitive_length_m,
            planner_config.hybrid_max_expansions,
            planner_config.goal_position_tolerance_m,
            planner_config.goal_heading_tolerance_deg,
        )
        forward_planner = (
            HybridAStarMotionPlanner(
                config.deck_polygon,
                tuple(config.deck_obstacles.values()),
                **planner_args,
                path_grid_resolution_m=float(planner_config.path_grid_resolution_m),
                heading_resolution_deg=float(planner_config.heading_resolution_deg),
                motion_primitive_length_m=float(planner_config.motion_primitive_length_m),
                steer_angles_deg=planner_config.steer_angles_deg,
                max_expansions=int(planner_config.hybrid_max_expansions),
                goal_position_tolerance_m=float(planner_config.goal_position_tolerance_m),
                goal_heading_tolerance_deg=float(planner_config.goal_heading_tolerance_deg),
                heuristic_weight=(
                    planner_config.sipp_heuristic_weight
                    if planner_config.sipp_heuristic_weight is not None
                    else 1.0
                ),
                curve_model="dubins" if planner_config.curve_model is not None else None,
                curve_step_m=(
                    planner_config.curve_step_m
                    if planner_config.curve_step_m is not None
                    else 0.25
                ),
            )
            if all(value is not None for value in hybrid_values)
            else DeterministicMotionPlanner(
                config.deck_polygon,
                tuple(config.deck_obstacles.values()),
                **planner_args,
            )
        )
        return CompositeMotionPlanner(towing_planner, forward_planner)
    if planner_config.planner_mode == "curve_rrt":
        from .rrt import CurveRRTMotionPlanner

        if (
            planner_config.rrt_max_iterations is None
            or planner_config.rrt_expansion_step_m is None
            or planner_config.rrt_goal_connection_interval is None
            or planner_config.rrt_goal_sample_rate is None
        ):
            raise ValueError("curve_rrt requires all RRT parameters")
        return CurveRRTMotionPlanner(
            config.deck_polygon,
            tuple(config.deck_obstacles.values()),
            **planner_args,
            max_iterations=int(planner_config.rrt_max_iterations),
            expansion_step_m=float(planner_config.rrt_expansion_step_m),
            curve_step_m=(
                planner_config.curve_step_m
                if planner_config.curve_step_m is not None
                else 0.25
            ),
            goal_connection_interval=int(planner_config.rrt_goal_connection_interval),
            goal_sample_rate=float(planner_config.rrt_goal_sample_rate),
            seed=seed,
            time_step_min=(
                planner_config.sipp_time_step_min
                if planner_config.sipp_time_step_min is not None
                else 1.0 / 60.0
            ),
            max_time_min=config.max_time_min,
        )
    if planner_config.planner_mode == "hybrid_astar":
        return HybridAStarMotionPlanner(
            config.deck_polygon,
            tuple(config.deck_obstacles.values()),
            **planner_args,
            path_grid_resolution_m=float(planner_config.path_grid_resolution_m),
            heading_resolution_deg=float(planner_config.heading_resolution_deg),
            motion_primitive_length_m=float(planner_config.motion_primitive_length_m),
            steer_angles_deg=planner_config.steer_angles_deg,
            max_expansions=int(planner_config.hybrid_max_expansions),
            goal_position_tolerance_m=float(planner_config.goal_position_tolerance_m),
            goal_heading_tolerance_deg=float(planner_config.goal_heading_tolerance_deg),
        )
    return DeterministicMotionPlanner(
        config.deck_polygon,
        tuple(config.deck_obstacles.values()),
        **planner_args,
    )
