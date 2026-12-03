from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deck_rl_v2.basedata_audit import audit_site_interference
from deck_rl_v2.layout_input import (
    LayoutInputError,
    UnsupportedLayoutFeature,
    compile_layout_input,
)

SOURCE = (
    Path(__file__).resolve().parents[1]
    / ".bawooha-docs"
    / "系统院输入输出"
    / "算例"
    / "13ac_自由回收_无着舰必经点_BaseData资源.json"
)


def _payload(*, enforce=None, site_interval=None) -> dict:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    profile = {
        "schema": "static_schedule_v1",
        "restricted_slot_ids": ["G08", "G09"],
        "launch_wave_size": 1,
        "recovery_rollout_exempt": True,
    }
    if enforce is not None:
        profile["site_interference_enforcement"] = enforce
    payload["baseData"]["geometry"]["static_schedule_v1"] = profile
    if site_interval is not None:
        payload["baseData"]["cursite"][0]["museTimeInterval"] = site_interval
    return payload


def _plan(enforced: bool) -> SimpleNamespace:
    return SimpleNamespace(
        scenario=SimpleNamespace(
            metadata={
                "layout_input": {
                    "site_interference_enforced": enforced,
                    "site_interference": {"folded": {}, "unfolded": {}},
                }
            }
        )
    )


def test_declarations_are_reference_only_by_default():
    """A plan certified before the opt-in existed must keep passing."""
    scene = compile_layout_input(_payload())

    assert scene.metadata["layout_input"]["site_interference_enforced"] is False
    report = audit_site_interference(_plan(False))
    assert report["status"] == "NOT_APPLIED"
    assert report["policy"] == "reference_only"


def test_enforcement_flag_turns_declarations_into_an_audited_policy():
    scene = compile_layout_input(_payload(enforce=True))

    assert scene.metadata["layout_input"]["site_interference_enforced"] is True
    report = audit_site_interference(_plan(True))
    assert report["status"] == "PASS"
    assert report["policy"] == "actual_stationary_occupancy"


def test_enforcement_flag_must_be_a_boolean():
    with pytest.raises(LayoutInputError, match="site_interference_enforcement"):
        compile_layout_input(_payload(enforce="yes"))


def test_nonzero_minimum_reuse_interval_requires_the_opt_in():
    """Default policy rejects unsupported semantics instead of ignoring them."""
    with pytest.raises(UnsupportedLayoutFeature, match="museTimeInterval"):
        compile_layout_input(_payload(site_interval=5))


def test_minimum_reuse_interval_is_recorded_when_enforced():
    scene = compile_layout_input(_payload(enforce=True, site_interval=5))
    site_id = next(iter(scene.metadata["layout_input"]["site_min_use_intervals_min"]))

    assert scene.metadata["layout_input"]["site_min_use_intervals_min"][site_id] == 5


def test_zero_minimum_reuse_interval_stays_accepted_by_default():
    scene = compile_layout_input(_payload(site_interval=0))

    assert scene.metadata["layout_input"]["site_interference_enforced"] is False
    assert set(scene.metadata["layout_input"]["site_min_use_intervals_min"].values()) == {0.0}
