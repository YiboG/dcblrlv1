from __future__ import annotations

from deck_rl.cli import _run_episode
from deck_rl.config import load_scenario
from deck_rl.env import DeckOperationEnv


def test_fixed_towing_scenario_completes_with_reeds_shepp_record() -> None:
    config = load_scenario("configs/ford_towing_curvature.yaml")
    environment = DeckOperationEnv(config, seed=0)

    summary = _run_episode(environment, "heuristic", None, "cpu")

    assert summary["status"] == "complete"
    relocations = [
        record for record in summary["records"] if record["operation"] == "relocate"
    ]
    assert len(relocations) == 1
    relocation = relocations[0]
    assert relocation["aircraft_id"] == "P01"
    assert len(relocation["trajectory"]) > 2
    assert summary["configured_parameters"]["motion_planning"]["motion_plan_failures"] == 0
    assert (
        summary["configured_parameters"]["motion_planning"][
            "sipp_grid_reeds_shepp_expanded_nodes"
        ]
        > 0
    )
