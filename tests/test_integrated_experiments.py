from __future__ import annotations

import json
from pathlib import Path

import pytest

from deck_rl import load_scenario
from deck_rl.integrated_experiments import (
    compare_rows,
    generate_cases,
    write_layout_svg,
)


def _row(fleet_size: int, seed: int, heuristic_status: str, hgat_status: str, *, regret=None):
    def outcome(agent, status, makespan):
        return {
            "agent": agent,
            "fleet_size": fleet_size,
            "scenario_seed": seed,
            "status": status,
            "makespan_min": makespan,
            "steps": 40,
            "wall_seconds": 2.0,
            "deadlock_reason": None if status == "complete" else "deadlock",
            "mean_candidate_actions": 6.0,
        }

    heuristic_makespan = 30.0 if heuristic_status == "complete" else None
    hgat_makespan = None
    if hgat_status == "complete":
        hgat_makespan = (
            heuristic_makespan if heuristic_makespan is not None else 40.0
        ) + (regret or 0.0)
    return {
        "fleet_size": fleet_size,
        "scenario_seed": seed,
        "heuristic": outcome("heuristic", heuristic_status, heuristic_makespan),
        "hgat": outcome("hgat", hgat_status, hgat_makespan),
    }


def test_paired_regret_ignores_failed_pairs() -> None:
    rows = [
        _row(4, 5000, "complete", "complete", regret=-2.0),
        _row(5, 5001, "complete", "deadlock"),
        _row(4, 5002, "deadlock", "complete"),
    ]
    summary = compare_rows(rows)
    assert summary["paired_regret"]["count"] == 1
    assert summary["paired_regret"]["mean_min"] == pytest.approx(-2.0)
    assert summary["heuristic"]["successes"] == 2
    assert summary["hgat"]["successes"] == 2
    assert summary["claim"]["statistically_better"] is False


def test_layout_svg_is_written(tmp_path) -> None:
    config = load_scenario("configs/integrated_rl_training.yaml")
    path = write_layout_svg(config, tmp_path / "layout.svg")
    content = Path(path).read_text(encoding="utf-8")
    assert content.startswith("<svg")
    assert "bow_recovery" in content
    assert "图例" in content
    assert "CAT1" in content
    assert content.count("<polygon") >= 1 + len(config.parking_zones) + len(
        config.deck_obstacles
    )
    assert "<polyline" in content
    assert content.rstrip().endswith("</svg>")


def test_case_generation_keeps_failures(tmp_path) -> None:
    report = generate_cases(checkpoint=None, output_dir=tmp_path)
    names = {case["name"] for case in report["cases"]}
    assert names == {
        "heuristic_4ac_seed9000",
        "heuristic_5ac_seed9001",
        "heuristic_8ac_full",
    }
    for case in report["cases"]:
        assert Path(case["schedule"]).exists()
        assert Path(case["scenario"]).exists()
        assert case["status"] in {"complete", "deadlock"}
        if case["status"] != "complete":
            assert case["makespan_min"] is None
            assert case["deadlock_reason"]
    payload = json.loads((tmp_path / "cases.json").read_text(encoding="utf-8"))
    assert len(payload["cases"]) == 3
