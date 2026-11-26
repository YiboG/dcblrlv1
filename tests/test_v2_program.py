from __future__ import annotations

import json
from pathlib import Path

import pytest

from deck_rl_v2.program import (
    DeckProgram,
    ProgramOptions,
    ProgramRequest,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def program_run(tmp_path_factory, static_input):
    output_dir = tmp_path_factory.mktemp("program_static")
    request = ProgramRequest(
        layout_input_path=str(static_input),
        options=ProgramOptions(time_limit_seconds=10, write_viewer=True),
        output_dir=str(output_dir),
    )
    program = DeckProgram.from_request(request)
    result = program.run()
    return program, result


def test_program_result_is_feasible_and_writes_artifacts(program_run) -> None:
    program, result = program_run

    assert result.feasible
    assert result.report.plan is not None
    assert result.report.clearance is not None
    assert result.report.clearance.ok
    assert result.artifacts["viewer"].exists()
    assert result.artifacts["result"].exists()
    payload = json.loads(result.artifacts["result"].read_text(encoding="utf-8"))
    assert payload["schema"] == "deck-v2-program-result/1"
    assert payload["feasible"] is True
    assert payload["assignments"]
    assert payload["clearance"]["ok"] is True


def test_program_read_accessors(program_run) -> None:
    program, _ = program_run

    allocation = program.recommend_layout()
    plan = program.plan_paths()
    audit, clearance = program.audit()

    assert allocation.status in {"optimal", "feasible"}
    assert plan is not None and plan.valid
    assert audit is not None and audit.ok
    assert clearance is not None and clearance.ok


def test_program_step_contract(program_run) -> None:
    program, result = program_run
    scenario = result.report.scenario

    first = program.step(scenario.dt_min)
    assert first.time_min == pytest.approx(scenario.dt_min)
    current = program._simulator.time_min
    preview = program.next_poses(scenario.dt_min)
    assert program._simulator.time_min == pytest.approx(current)
    assert preview.time_min == pytest.approx(current + scenario.dt_min)
    assert program.frame_at(0.0).time_min == 0.0


def test_program_request_roundtrip() -> None:
    request = ProgramRequest(
        scenario_path="configs/deck_v2_4ac.yaml",
        options=ProgramOptions(time_limit_seconds=12, seed=3, write_viewer=False),
        output_dir="output/v2/x",
    )

    restored = ProgramRequest.from_dict(request.to_dict())

    assert restored.scenario_path == request.scenario_path
    assert restored.options.time_limit_seconds == 12.0
    assert restored.options.seed == 3
    assert restored.options.write_viewer is False


def test_relocation_requests_are_explicitly_not_implemented() -> None:
    request = ProgramRequest(
        scenario_path=str(CONFIGS / "deck_v2_4ac.yaml"),
        relocations=({"aircraft": "P01", "from_slot": "R202", "to_slot": "R203"},),
    )

    with pytest.raises(NotImplementedError, match="relocation"):
        DeckProgram.from_request(request)


def test_viewer_contains_embedded_svg_and_frames(program_run) -> None:
    _, result = program_run
    text = result.artifacts["viewer"].read_text(encoding="utf-8")

    assert "<svg" in text
    assert "const DATA =" in text
    assert "播放" in text
    assert "id=\"slider\"" in text
    assert result.report.scenario.name in text
    assert "data-aircraft" in text
    assert "id=\"dynamic-layer\"" in text
    assert "actors[id]" in text
    assert "data-aircraft-image" in text
    assert "const actors = {};" in text


def test_example_request_loads() -> None:
    root = Path(__file__).resolve().parents[1]
    request = ProgramRequest.from_json(root / "examples" / "program_request_15ac.json")

    assert request.scenario_path.endswith("deck_v2_15ac.yaml")
    assert request.options.time_limit_seconds == 60.0
    assert request.options.write_viewer is True
    assert request.relocations == ()
