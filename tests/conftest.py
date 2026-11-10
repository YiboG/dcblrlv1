from __future__ import annotations

from pathlib import Path

import pytest

from deck_rl_v2.scenario import load_scenario_v2


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def scenario_4():
    return load_scenario_v2(CONFIGS / "deck_v2_4ac.yaml")


@pytest.fixture(scope="session")
def scenario_10():
    return load_scenario_v2(CONFIGS / "deck_v2_10ac.yaml")


@pytest.fixture(scope="session")
def scenario_15():
    return load_scenario_v2(CONFIGS / "deck_v2_15ac.yaml")


@pytest.fixture(scope="session")
def allocation_4(scenario_4):
    from deck_rl_v2.allocator import allocate_layout

    return allocate_layout(scenario_4, max_time_seconds=10, seed=7)


@pytest.fixture(scope="session")
def plan_4(scenario_4, allocation_4):
    from deck_rl_v2.mission import build_mission_plan

    return build_mission_plan(scenario_4, allocation_4)
