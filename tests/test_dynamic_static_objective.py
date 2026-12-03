from types import SimpleNamespace

import pytest

from deck_rl_v2.layout_input import LayoutInputError, compile_layout_input
from deck_rl_v2.static_contract import (
    candidate_objective_key,
    dynamic_launch_metrics,
    launch_waves,
)
from tests.test_static_wave_rotation import LAUNCH_ORDER, _case


def _scene(order, *, sizes):
    fleet = tuple(
        SimpleNamespace(id=aircraft_id, launch_required=True, launch_order=index)
        for index, aircraft_id in enumerate(order, 1)
    )
    return SimpleNamespace(
        fleet=fleet,
        metadata={"static_schedule_v1": {"launch_wave_sizes": list(sizes)}},
    )


def _plan(bounds, starts):
    rows = {
        aircraft_id: SimpleNamespace(launch_start_min=start)
        for aircraft_id, start in starts.items()
    }
    scene = SimpleNamespace(
        metadata={
            "dynamic_reschedule_v1": {
                "launch_upper_bounds_min": dict(bounds),
            }
        }
    )
    return SimpleNamespace(
        scenario=scene,
        schedule=SimpleNamespace(schedules=rows),
    )


def test_explicit_dynamic_wave_sizes_preserve_partial_first_wave() -> None:
    scene = _scene(("P03", "P04", "P05", "P06", "P07"), sizes=(2, 3))

    assert launch_waves(scene) == (("P03", "P04"), ("P05", "P06", "P07"))


@pytest.mark.parametrize("sizes", [(), (0, 2), (1, 1), (4,)])
def test_explicit_dynamic_wave_sizes_must_cover_departures(sizes) -> None:
    scene = _scene(("P01", "P02", "P03"), sizes=sizes)

    with pytest.raises(ValueError, match="launch_wave_sizes"):
        launch_waves(scene)


def test_dynamic_objective_uses_max_then_total_advance() -> None:
    first = _plan(
        {"A": 10.0, "B": 20.0, "C": 30.0},
        {"A": 8.0, "B": 18.0, "C": 27.0},
    )
    second = _plan(
        {"A": 10.0, "B": 20.0, "C": 30.0},
        {"A": 10.0, "B": 20.0, "C": 24.0},
    )

    assert candidate_objective_key(first) == (3_000_000, 7_000_000)
    assert candidate_objective_key(second) == (6_000_000, 6_000_000)
    assert candidate_objective_key(first) < candidate_objective_key(second)


def test_dynamic_objective_uses_total_advance_after_equal_maximum() -> None:
    first = _plan(
        {"A": 10.0, "B": 20.0, "C": 30.0},
        {"A": 9.0, "B": 19.0, "C": 26.0},
    )
    second = _plan(
        {"A": 10.0, "B": 20.0, "C": 30.0},
        {"A": 10.0, "B": 16.0, "C": 26.0},
    )

    assert candidate_objective_key(first) == (4_000_000, 6_000_000)
    assert candidate_objective_key(second) == (4_000_000, 8_000_000)
    assert candidate_objective_key(first) < candidate_objective_key(second)


def test_dynamic_objective_rejects_one_late_launch() -> None:
    plan = _plan({"A": 10.0, "B": 20.0}, {"A": 10.000002, "B": 18.0})

    metrics = dynamic_launch_metrics(plan)
    assert metrics["status"] == "FAIL"
    assert "A" in metrics["issues"][0]
    assert candidate_objective_key(plan) is None


def test_empty_pending_launch_set_has_zero_objective() -> None:
    plan = _plan({}, {})

    assert candidate_objective_key(plan) == (0, 0)
    assert dynamic_launch_metrics(plan)["max_advance_min"] == 0.0
    assert dynamic_launch_metrics(plan)["total_advance_min"] == 0.0


def test_layout_input_preserves_explicit_dynamic_wave_sizes() -> None:
    payload = _case(initial_deck=True)
    profile = payload["baseData"]["geometry"]["static_schedule_v1"]
    profile["launch_wave_sizes"] = [1, 3]
    profile["launch_wave_interval_min"] = 1.5

    scene = compile_layout_input(payload)

    assert scene.metadata["static_schedule_v1"]["launch_wave_sizes"] == [1, 3]
    assert scene.metadata["static_schedule_v1"]["launch_wave_interval_min"] == 1.5
    assert launch_waves(scene) == (LAUNCH_ORDER[:1], LAUNCH_ORDER[1:])


def test_layout_input_rejects_conflicting_or_incomplete_wave_sizes() -> None:
    conflicting = _case(initial_deck=True, wave_size=2)
    conflicting["baseData"]["geometry"]["static_schedule_v1"][
        "launch_wave_sizes"
    ] = [2, 2]
    with pytest.raises(LayoutInputError, match="mutually exclusive"):
        compile_layout_input(conflicting)

    incomplete = _case(initial_deck=True)
    incomplete["baseData"]["geometry"]["static_schedule_v1"][
        "launch_wave_sizes"
    ] = [1, 2]
    with pytest.raises(LayoutInputError, match="sum must equal"):
        compile_layout_input(incomplete)
