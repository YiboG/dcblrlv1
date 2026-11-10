from __future__ import annotations

from dataclasses import replace

import pytest

from deck_rl.config import load_scenario
from deck_rl.curves import reeds_shepp_path
from deck_rl.domain import Pose, TimedPose
from deck_rl.env import DeckOperationEnv
from deck_rl.planner import CompositeMotionPlanner


def test_curvature_profile_selects_reeds_shepp_towing_and_dubins_taxi() -> None:
    config = load_scenario("configs/carrier_deck_v1_curvature.yaml")
    environment = DeckOperationEnv(config)

    assert config.environment.motion_planner.curve_model == "reeds_shepp"
    assert config.environment.motion_planner.curve_step_m == pytest.approx(0.25)
    assert isinstance(environment.planner, CompositeMotionPlanner)
    assert environment.planner.towing_planner.curve_model == "reeds_shepp"
    assert environment.planner.forward_planner.curve_model == "dubins"


def test_towing_uses_explicit_wheelbase_and_taxi_uses_aircraft_wheelbase() -> None:
    config = replace(
        load_scenario("configs/carrier_deck_v1_curvature.yaml"),
        tow_wheelbase_m=4.25,
    )
    environment = DeckOperationEnv(config)

    class Recorder:
        def plan_motion(self, *args, **kwargs):
            self.kwargs = kwargs
            return None

    recorder = Recorder()
    environment.planner = recorder
    pose = config.ideal_recovery_pose
    environment._plan_motion(
        "PROFILE_INIT",
        pose,
        pose,
        clearance_m=0.1,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=config.tow_max_turn_deg,
    )
    assert recorder.kwargs["wheelbase_m"] == pytest.approx(4.25)

    environment._plan_motion(
        "PROFILE_INIT",
        pose,
        pose,
        clearance_m=0.1,
        speed_mps=1.0,
        allow_reverse=False,
        max_turn_deg=config.recovery_max_turn_deg,
    )
    assert recorder.kwargs["wheelbase_m"] == pytest.approx(config.aircraft_types["F35C"].wheelbase_m)


def test_towing_without_explicit_wheelbase_uses_thesis_aircraft_approximation() -> None:
    config = load_scenario("configs/carrier_deck_v1_curvature.yaml")
    environment = DeckOperationEnv(config)

    class Recorder:
        def plan_motion(self, *args, **kwargs):
            self.kwargs = kwargs
            return None

    recorder = Recorder()
    environment.planner = recorder
    pose = config.ideal_recovery_pose
    environment._plan_motion(
        "PROFILE_INIT",
        pose,
        pose,
        clearance_m=0.1,
        speed_mps=1.0,
        allow_reverse=True,
        max_turn_deg=config.tow_max_turn_deg,
    )

    assert config.tow_wheelbase_m is None
    assert recorder.kwargs["wheelbase_m"] == pytest.approx(config.aircraft_types["F35C"].wheelbase_m)


def test_curvature_profile_rejects_missing_hybrid_parameters() -> None:
    config = load_scenario("configs/carrier_deck_v1_curvature.yaml")
    invalid = replace(
        config,
        environment=replace(
            config.environment,
            motion_planner=replace(
                config.environment.motion_planner,
                path_grid_resolution_m=None,
            ),
        ),
    )

    with pytest.raises(ValueError, match="curvature.*Hybrid"):
        invalid.validate()


def test_environment_accepts_reeds_shepp_cusp() -> None:
    base = load_scenario("configs/carrier_deck_v1_curvature.yaml")
    config = replace(
        base,
        deck_polygon=((-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)),
        deck_obstacles={},
        sites={},
        aircraft=(replace(base.aircraft[0], initial_pose=Pose(0.0, 0.0, 0.0), initial_site=None),),
    )
    environment = DeckOperationEnv(config)
    path = reeds_shepp_path(Pose(0.0, 0.0, 0.0), Pose(1.0, 0.0, 180.0), 2.0, 0.1)
    trajectory = tuple(
        TimedPose(pose.x, pose.y, pose.heading_deg, distance / 60.0)
        for pose, distance in zip(path.poses, path.sample_distances_m)
    )

    assert environment._path_envelope_clear(
        "PROFILE_INIT",
        path.poses,
        start_time=0.0,
        end_time=path.length_m / 60.0,
        trajectory=trajectory,
        tow_attached=True,
        allow_reverse=True,
    )
