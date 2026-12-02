from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from deck_rl_v2.allocator import AllocationResult
from deck_rl_v2.layout_input import (
    LayoutInputError,
    UnsupportedLayoutFeature,
    compile_layout_input,
)
from deck_rl_v2.mission import MissionPlan
from deck_rl_v2.simulator import DeckSimulatorV2
from deck_rl_v2.static_contract import departure_order, launch_waves, prepare


SOURCE = (
    Path(__file__).resolve().parents[1]
    / ".bawooha-docs"
    / "系统院输入输出"
    / "算例"
    / "13ac_自由回收_无着舰必经点_BaseData资源.json"
)
LAUNCH_ORDER = ("P09", "P07", "P08", "P10")
INITIAL_SLOTS = {
    "P09": "G16",
    "P07": "G03",
    "P08": "G01",
    "P10": "G02",
}


def _case(*, initial_deck: bool, wave_size: int | None = None,
          wave_interval_min: float | None = None) -> dict:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    layout = payload["batches"][0]["layouts"][0]
    by_id = {item["sid"]: item for item in layout["aircrafts"]}
    selected = [deepcopy(by_id[aid]) for aid in LAUNCH_ORDER]
    for order, item in enumerate(selected, 1):
        item["postOrder"] = order
        if initial_deck:
            item["pointType"] = 1
            item["scurSite"] = INITIAL_SLOTS[item["sid"]]
            item["location"] = None
            item["ewingStatus"] = item.get("ewingStatus") or "展开"
            for field in (
                "arrivalTimeMin",
                "landingTime",
                "preOrder",
                "recoveryOrder",
            ):
                item.pop(field, None)
        else:
            item["pointType"] = 0
            item["scurSite"] = ""
            item["location"] = None
            item["preOrder"] = order
            item["recoveryOrder"] = order
            item["arrivalTimeMin"] = 3.0 + 2.0 * (order - 1)
    layout["aircrafts"] = selected
    layout["layoutID"] = "static-wave-test"
    layout["type"] = 1 if initial_deck else 2

    geometry = payload["baseData"]["geometry"]
    geometry["batch"]["launch_order"] = list(LAUNCH_ORDER)
    mutex = {
        tuple(sorted((job["id"], other)))
        for job in payload["baseData"]["job"]
        for other in job.get("vmutexJobs") or ()
        if other
    }
    profile = {
        "schema": "static_schedule_v1",
        "restricted_slot_ids": ["G08", "G09", "G10", "G11", "G12", "A09"],
        "global_mutex": [list(pair) for pair in sorted(mutex)],
        "recovery_rollout_exempt": True,
    }
    if wave_size is not None:
        profile["launch_wave_size"] = wave_size
    if wave_interval_min is not None:
        profile["launch_wave_interval_min"] = wave_interval_min
    geometry["static_schedule_v1"] = profile
    return payload


def test_initial_deck_aircraft_compile_with_wing_and_wave_state() -> None:
    scene = compile_layout_input(
        _case(initial_deck=True, wave_size=2, wave_interval_min=1.5)
    )
    prepared = prepare(scene)

    assert {aircraft.id: aircraft.initial_slot for aircraft in scene.fleet} == (
        INITIAL_SLOTS
    )
    assert {aircraft.initial_wings for aircraft in scene.fleet} == {"unfolded"}
    assert departure_order(scene) == list(LAUNCH_ORDER)
    assert launch_waves(scene) == (LAUNCH_ORDER[:2], LAUNCH_ORDER[2:])
    assert prepared.metadata["static_launch_waves"] == [
        list(LAUNCH_ORDER[:2]),
        list(LAUNCH_ORDER[2:]),
    ]
    assert prepared.metadata["static_launch_wave_interval_min"] == pytest.approx(1.5)


def test_initial_deck_and_inbound_active_aircraft_cannot_be_mixed() -> None:
    payload = _case(initial_deck=True, wave_size=2)
    aircraft = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    aircraft["pointType"] = 0
    aircraft["scurSite"] = ""
    aircraft["location"] = None

    with pytest.raises(UnsupportedLayoutFeature, match="cannot be mixed"):
        compile_layout_input(payload)


def test_static_occupant_with_active_tasks_is_rejected() -> None:
    payload = _case(initial_deck=True, wave_size=2)
    aircraft = payload["batches"][0]["layouts"][0]["aircrafts"][0]
    aircraft["pointType"] = 2
    aircraft["location"] = {"x": 0.0, "y": 0.0, "angle": 0.0}

    with pytest.raises(
        UnsupportedLayoutFeature,
        match="active already-on-deck/free-position aircraft",
    ):
        compile_layout_input(payload)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("launch_wave_size", 0, "launch_wave_size"),
        ("launch_wave_interval_min", -0.1, "launch_wave_interval_min"),
    ),
)
def test_invalid_wave_configuration_is_rejected(
    field: str, value: float, message: str
) -> None:
    payload = _case(initial_deck=True, wave_size=2)
    payload["baseData"]["geometry"]["static_schedule_v1"][field] = value

    with pytest.raises(LayoutInputError, match=message):
        compile_layout_input(payload)


def test_legacy_inbound_static_input_defaults_to_one_wave() -> None:
    scene = compile_layout_input(_case(initial_deck=False))

    assert all(aircraft.initial_slot is None for aircraft in scene.fleet)
    assert launch_waves(scene) == (LAUNCH_ORDER,)
    assert [aircraft.arrival_time_min for aircraft in scene.fleet] == pytest.approx(
        [3.0, 5.0, 7.0, 9.0]
    )


def test_simulator_starts_initial_deck_aircraft_at_declared_slots() -> None:
    scene = compile_layout_input(_case(initial_deck=True, wave_size=2))
    allocation = AllocationResult(
        status="feasible",
        assignments={},
        schedules={},
        makespan_min=0.0,
        objective=0.0,
        best_bound=0.0,
        solver="test",
        wall_seconds=0.0,
        travel={},
    )
    plan = MissionPlan(
        scenario=scene,
        allocation=allocation,
        schedule=allocation,
        movements={},
        makespan_min=0.0,
        valid=True,
        issues=(),
        iterations=0,
        wall_seconds=0.0,
        batch_context={
            "initial_slots": INITIAL_SLOTS,
            "initial_wings": {aid: "unfolded" for aid in INITIAL_SLOTS},
            "static_schedule_v1": {},
        },
    )

    initial = DeckSimulatorV2(plan).frame_at(
        0.0, include_min_separation=False
    )
    for aircraft in scene.fleet:
        item = initial.aircraft[aircraft.id]
        slot = scene.slot_by_id[aircraft.initial_slot]
        assert item.slot_id == slot.id
        assert item.x == pytest.approx(slot.pose.x)
        assert item.y == pytest.approx(slot.pose.y)
