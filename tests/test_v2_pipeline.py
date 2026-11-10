from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from deck_rl_v2.cli import main
from deck_rl_v2.figure import write_layout_svg
from deck_rl_v2.pipeline import export_report, solve_scenario_file

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def report_4():
    return solve_scenario_file(
        CONFIGS / "deck_v2_4ac.yaml",
        time_limit_seconds=10,
        seed=7,
    )


def test_four_aircraft_pipeline_is_feasible(report_4) -> None:
    assert report_4.feasible
    assert report_4.plan is not None
    assert report_4.audit is not None
    assert report_4.audit.ok
    assert report_4.attempts == 1
    assert report_4.audit.min_separation_m >= 1.0 - 1e-6
    assert report_4.makespan_min <= report_4.allocation.makespan_min + 1.0
    assert set(report_4.audit.final_states.values()) == {"launched"}


def test_export_writes_all_artifacts(report_4, tmp_path) -> None:
    paths = export_report(report_4, tmp_path)

    for key in ("allocation", "plan", "frames", "summary"):
        assert paths[key].exists(), key
        assert paths[key].stat().st_size > 0
    allocation = json.loads(paths["allocation"].read_text(encoding="utf-8"))
    plan = json.loads(paths["plan"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert allocation["status"] == "optimal"
    assert allocation["assignments"]
    assert plan["feasible"] is True
    assert len(plan["movements"]) == 8
    assert summary["feasible"] is True
    assert summary["audit"]["ok"] is True


def test_frames_csv_has_one_row_per_aircraft_and_time(report_4, tmp_path) -> None:
    paths = export_report(report_4, tmp_path)
    with paths["frames"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows
    times = {row["time_min"] for row in rows}
    assert len(rows) == len(times) * 4
    states = {row["state"] for row in rows}
    assert "launched" in states
    assert "parked" in states


def test_layout_svg_contains_paths_and_timeline(report_4, tmp_path) -> None:
    target = write_layout_svg(report_4, tmp_path / "layout.svg")
    text = target.read_text(encoding="utf-8")

    assert text.startswith("<svg")
    assert "deck_v2_4ac" in text
    assert text.count("<polyline") >= 6
    assert "保障与移动时间线" in text
    assert text.rstrip().endswith("</svg>")


def test_layout_svg_embeds_aircraft_pictures(report_4, tmp_path) -> None:
    target = write_layout_svg(report_4, tmp_path / "layout.svg")
    text = target.read_text(encoding="utf-8")

    assert text.count("<image") == 4
    assert text.count("data:image/png;base64,") == 4
    assert "间距按折叠轮廓计算" in text
    for aircraft_id, schedule in report_4.plan.schedule.schedules.items():
        assert f">{schedule.slot_id} {aircraft_id}</text>" in text

    plain = write_layout_svg(
        report_4,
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
