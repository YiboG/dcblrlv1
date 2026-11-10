from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deck_rl import load_scenario
from deck_rl.integrated_training import (
    IntegratedTrainer,
    IntegratedTrainingConfig,
    _gae,
    build_training_scenario,
)
from deck_rl.layout import LayoutGraph
from deck_rl.layout_scenarios import require_capacity


TEMPLATE = "configs/integrated_rl_training.yaml"


def _tiny_config(**overrides) -> IntegratedTrainingConfig:
    values = dict(
        updates=1,
        episodes_per_update=1,
        bc_episodes=1,
        bc_epochs=2,
        bc_max_states=16,
        hidden_dim=16,
        num_layers=1,
        heads=2,
        max_steps=100,
        training_seed=3,
        scenario_seed_base=4100,
        bc_scenario_seed_base=9100,
        curriculum=(4,),
    )
    values.update(overrides)
    return IntegratedTrainingConfig(**values)


def test_training_scenarios_resample_sites_and_keep_the_fleet() -> None:
    template = load_scenario(TEMPLATE)
    first = build_training_scenario(template, 4, 4100)
    second = build_training_scenario(template, 4, 4200)

    assert {aircraft.id for aircraft in first.aircraft} == {
        "P01",
        "P02",
        "P06",
        "FIXED1",
    }
    assert len(first.aircraft) == 4
    assert first.generation_seed == 4100
    assert first.sites["GB001"].pose != second.sites["GB001"].pose
    require_capacity(first, LayoutGraph.from_scenario(first), first.aircraft)


def test_gae_resets_at_a_terminal_transition() -> None:
    transitions = [
        {"reward": -1.0, "value": 0.0, "done": False},
        {"reward": -2.0, "value": 0.0, "done": True},
    ]
    advantages, returns = _gae(
        transitions, gamma=0.9, lam=1.0, reward_scale=1.0
    )
    assert advantages[1] == pytest.approx(-2.0)
    assert advantages[0] == pytest.approx(-1.0 + 0.9 * -2.0)
    assert returns == pytest.approx([advantages[0], advantages[1]])


def test_training_smoke_records_honest_statuses(tmp_path) -> None:
    report = IntegratedTrainer(
        TEMPLATE, _tiny_config(), output_dir=tmp_path
    ).train()

    assert report["episodes_total"] == 1
    episode = report["episodes"][0]
    assert episode["status"] in {"complete", "deadlock"}
    if episode["status"] != "complete":
        assert episode["makespan_min"] is None
        assert episode["deadlock_reason"]
    assert Path(report["checkpoint"]).exists()
    assert report["training_config"]["training_seed"] != report["training_config"][
        "scenario_seed_base"
    ]
    losses = report["behavior_cloning"]["losses"]
    assert all(np.isfinite(losses))
    update = report["updates"][0]
    assert update["transitions"] >= 1
    assert np.isfinite(update["policy_loss"])
    assert np.isfinite(update["value_loss"])
