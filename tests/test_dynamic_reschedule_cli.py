from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from deck_rl_v2 import cli
from deck_rl_v2.dynamic_reschedule import (
    FEASIBLE_WITNESS,
    INSUFFICIENT_EVIDENCE,
    INVALID_INPUT,
    PROVEN_INFEASIBLE,
    SEARCH_NOT_FOUND,
    DynamicRescheduleResult,
    _apply_replacements,
    _prepare_residual_input,
    solve_dynamic_reschedule,
)
from deck_rl_v2.layout_input import compile_layout_input
from tests.test_dynamic_reschedule import (
    AIRCRAFT_ID,
    _case,
    _install_snapshot,
    _replacement_event,
)


def test_two_independent_replacement_groups_are_accepted() -> None:
    _, payload, _ = _case()
    old = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    job_id = str(old["tasks"][-1]["jobID"])
    aircraft_type = str(old["stype"])
    layout = {
        "aircrafts": [
            {
                "sid": "P01",
                "stype": aircraft_type,
                "tasks": [
                    {
                        "taskID": "P01:launch",
                        "jobID": job_id,
                        "startMin": 10.0,
                        "endMin": 11.0,
                        "trigger": [],
                        "mutexTaskIDs": [],
                    }
                ],
            },
            {
                "sid": "P02",
                "stype": aircraft_type,
                "tasks": [
                    {
                        "taskID": "P02:launch",
                        "jobID": job_id,
                        "startMin": 12.0,
                        "endMin": 13.0,
                        "trigger": [],
                        "mutexTaskIDs": [],
                    }
                ],
            },
        ]
    }
    payload["snapshot"]["aircraft"] = [
        {
            "sid": aircraft["sid"],
            "activeMovements": [],
            "tasks": deepcopy(aircraft["tasks"]),
        }
        for aircraft in layout["aircrafts"]
    ]
    groups = []
    for old_id, new_id in (("P01", "N01"), ("P02", "N02")):
        old_task_id = f"{old_id}:launch"
        new_task_id = f"{new_id}:launch"
        groups.append(
            {
                "replacementID": f"replace-{old_id.lower()}",
                "affectedWaveLaunchTaskIDs": [old_task_id],
                "replacedAircraft": [
                    {"sid": old_id, "launchTaskID": old_task_id}
                ],
                "newAircraft": [
                    {
                        "sid": new_id,
                        "stype": aircraft_type,
                        "tasks": [{"taskID": new_task_id}],
                    }
                ],
                "taskLinks": [
                    {
                        "originalTaskID": old_task_id,
                        "newTaskID": new_task_id,
                    }
                ],
            }
        )

    old_to_new, task_links, evidence = _apply_replacements(
        payload,
        layout,
        {"newJZJJbos": groups},
        0.0,
        None,
        {"P01": "P01:launch", "P02": "P02:launch"},
        {"P01": 10.0, "P02": 12.0},
        [["P01", "P02"]],
    )

    assert old_to_new == {"P01": "N01", "P02": "N02"}
    assert task_links == {
        "P01:launch": "N01:launch",
        "P02:launch": "N02:launch",
    }
    assert [item["oldToNew"] for item in evidence] == [
        {"P01": "N01"},
        {"P02": "N02"},
    ]


def test_all_launch_resources_unavailable_is_proven_infeasible(
    monkeypatch,
) -> None:
    report, snapshot, _ = _case()
    _install_snapshot(monkeypatch, snapshot)
    launch_resources = [
        str(item["id"])
        for item in snapshot["baseData"]["fixres"]
        if str(item.get("type")) == "R_TO"
    ]
    assert launch_resources

    result = solve_dynamic_reschedule(
        report,
        {"curTimeMin": 0.0, "unAaliResID": launch_resources},
        time_limit_seconds=0.01,
    )

    assert result.status == PROVEN_INFEASIBLE
    assert "R_TO" in result.message


def test_replacement_residual_compiles_through_layout_input(monkeypatch) -> None:
    report, snapshot, _ = _case()
    _install_snapshot(monkeypatch, snapshot)
    payload, evidence = _prepare_residual_input(
        report,
        _replacement_event(snapshot),
        0.0,
        [],
        [],
    )

    scene = compile_layout_input(payload)

    assert [aircraft.id for aircraft in scene.fleet] == ["N09"]
    assert evidence["residualLaunchWaves"] == [["N09"]]
    assert set(evidence["baselineLaunchUpperBoundsMin"]) == {"N09"}


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [
        (FEASIBLE_WITNESS, 0),
        (PROVEN_INFEASIBLE, 1),
        (SEARCH_NOT_FOUND, 1),
        (INVALID_INPUT, 2),
        (INSUFFICIENT_EVIDENCE, 2),
    ],
)
def test_reschedule_cli_exit_codes(
    monkeypatch,
    tmp_path: Path,
    status: str,
    exit_code: int,
) -> None:
    from deck_rl_v2 import dynamic_reschedule

    monkeypatch.setattr(
        dynamic_reschedule,
        "solve_dynamic_reschedule",
        lambda *_args, **_kwargs: DynamicRescheduleResult(
            status,
            5.0,
            "test",
            {},
        ),
    )
    output_dir = tmp_path / status

    actual = cli.main(
        [
            "reschedule",
            "--replay-dir",
            str(tmp_path / "baseline"),
            "--events",
            str(tmp_path / "event.json"),
            "--output-dir",
            str(output_dir),
            "--time-limit",
            "0.01",
        ]
    )

    assert actual == exit_code
    assert (output_dir / "dynamic-result.json").is_file()
