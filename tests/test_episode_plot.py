from __future__ import annotations

from pathlib import Path

from deck_rl import load_scenario
from deck_rl.episode_plot import write_episode_svg
from deck_rl.integrated_experiments import run_episode
from deck_rl.integrated_training import build_training_scenario


TEMPLATE = "configs/integrated_rl_training.yaml"


def test_episode_svg_shows_paths_positions_and_times(tmp_path) -> None:
    template = load_scenario(TEMPLATE)
    config = build_training_scenario(template, 4, 9000)
    outcome, schedule = run_episode(
        config, "heuristic", fleet_size=4, scenario_seed=9000
    )
    assert outcome.status == "complete"
    path = write_episode_svg(
        config, schedule, tmp_path / "episode.svg", title="episode test"
    )
    content = Path(path).read_text(encoding="utf-8")

    for aircraft_id in ("P01", "P02", "P06", "FIXED1"):
        assert aircraft_id in content
    assert "GB029" in content or "GB" in content
    assert "CAT1" in content
    assert "移动明细" in content
    assert "仿真时间" in content
    assert "最终停放" in content
    assert "已放飞" in content
    # 1 recovery + 4 movements in this four-aircraft case, plus deck edges.
    assert content.count("<polyline") >= 5
    assert content.count("<polygon") >= 5
    assert content.count("<circle") >= 10
    assert content.rstrip().endswith("</svg>")
