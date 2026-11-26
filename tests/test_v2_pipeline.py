from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from deck_rl_v2.cli import main
from deck_rl_v2.figure import aircraft_image_manifest, write_layout_svg
from deck_rl_v2.algorithms import solve_with_algorithm
from deck_rl_v2.layout_input import compile_layout_input
from deck_rl_v2.pipeline import export_report

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def static_report(static_input):
    return solve_with_algorithm(
        compile_layout_input(static_input),
        algorithm="static_deck_v1",
        time_limit_seconds=10,
        seed=7,
    )


def test_static_pipeline_is_feasible(static_report) -> None:
    assert static_report.feasible
    assert static_report.plan is not None
    assert static_report.audit is not None
    assert static_report.audit.ok
    assert static_report.attempts == 1
    assert static_report.makespan_min <= static_report.allocation.makespan_min + 1.0
    assert set(static_report.audit.final_states.values()) == {"launched"}


def test_export_writes_all_artifacts(static_report, tmp_path) -> None:
    paths = export_report(static_report, tmp_path)

    for key in ("allocation", "plan", "frames", "summary"):
        assert paths[key].exists(), key
        assert paths[key].stat().st_size > 0
    allocation = json.loads(paths["allocation"].read_text(encoding="utf-8"))
    plan = json.loads(paths["plan"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert allocation["status"] == "feasible"
    assert allocation["assignments"]
    assert plan["feasible"] is True
    assert plan["movements"]
    assert summary["feasible"] is True
    assert summary["audit"]["ok"] is True


def test_frames_csv_has_one_row_per_aircraft_and_time(static_report, tmp_path) -> None:
    paths = export_report(static_report, tmp_path)
    with paths["frames"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows
    times = {row["time_min"] for row in rows}
    assert len(rows) == len(times) * len(static_report.scenario.fleet)
    states = {row["state"] for row in rows}
    assert "launched" in states
    assert "parked" in states


def test_layout_svg_contains_paths_and_timeline(static_report, tmp_path) -> None:
    target = write_layout_svg(static_report, tmp_path / "layout.svg")
    text = target.read_text(encoding="utf-8")

    assert text.startswith("<svg")
    assert static_report.scenario.name in text
    assert "<polyline" in text
    assert "保障与移动时间线" in text
    assert text.rstrip().endswith("</svg>")


def test_layout_svg_embeds_aircraft_pictures(static_report, tmp_path, monkeypatch) -> None:
    image = aircraft_image_manifest()["J15"]
    type_name = static_report.scenario.fleet[0].type_name
    monkeypatch.setattr("deck_rl_v2.figure.aircraft_image_manifest", lambda: {type_name: image})
    target = write_layout_svg(static_report, tmp_path / "layout.svg")
    text = target.read_text(encoding="utf-8")

    assert text.count("<image") == len(static_report.scenario.fleet)
    assert text.count("data:image/png;base64,") == len(static_report.scenario.fleet)
    assert "间距按折叠轮廓计算" in text
    for aircraft_id in static_report.plan.schedule.schedules:
        assert f'data-aircraft="{aircraft_id}"' in text

    plain = write_layout_svg(
        static_report,
        tmp_path / "layout_plain.svg",
        include_images=False,
    ).read_text(encoding="utf-8")
    assert "<image" not in plain
    assert "间距按折叠轮廓计算" not in plain


def test_validate_cli_reports_a_clean_catalogue(capsys) -> None:
    code = main(["validate", "--scenario", str(CONFIGS / "deck_v2_4ac.yaml")])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["layout_errors"] == []
    assert payload["slots"] == 19
    assert payload["aircraft"] == 4
