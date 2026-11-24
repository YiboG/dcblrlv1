"""Compile declared physical conventions into one solver-independent contract."""

from __future__ import annotations

import copy
from dataclasses import replace

from .landing_route import route_nodes
from .parking_heading import policy as parking_heading_policy
from .recovery_parking import continuous_free_recovery, has_free_recovery_sites


def compile_physical_constraints(scene) -> dict:
    """Return the physical conventions every selected solver must preserve.

    The input supplies site geometry and declarations. This module only records
    the shared execution contract; algorithms must still construct and audit
    concrete movements against it.
    """
    source = (scene.metadata.get("layout_input", {})
              .get("source_payload", {})
              .get("baseData", {})
              .get("geometry", {}))
    free = source.get("batch", {}).get("free_recovery_parking")
    return {
        "schema": "deck-physical-constraints-v1",
        "mandatory_recovery_nodes": [node_id for node_id, _ in route_nodes(scene)],
        "recovery_parking": {
            "continuous": continuous_free_recovery(scene),
            "has_declared_free_sites": has_free_recovery_sites(scene),
            "declared_region": free if isinstance(free, dict) else None,
        },
        "parking_heading": dict(parking_heading_policy(scene)),
        "allowed_launch_sites": {
            aircraft.id: sorted(
                runway.id for runway in scene.runways
                if scene.runway_allowed(aircraft.id, runway.id)
            )
            for aircraft in scene.fleet
            if aircraft.launch_required
        },
    }


def attach_physical_constraints(scene):
    """Attach a source-derived, immutable-by-convention contract to a run."""
    expected = compile_physical_constraints(scene)
    if scene.metadata.get("physical_constraints") == expected:
        return scene
    metadata = copy.deepcopy(scene.metadata)
    metadata["physical_constraints"] = expected
    return replace(scene, metadata=metadata)


def audit_physical_constraints(plan) -> dict:
    """Confirm that the run retained its declared physical conventions."""
    expected = compile_physical_constraints(plan.scenario)
    actual = plan.scenario.metadata.get("physical_constraints")
    issues = []
    if actual != expected:
        issues.append("执行场景的物理约定快照与输入声明不一致")
    landing = None
    if expected["mandatory_recovery_nodes"]:
        from .landing_route import audit_landing_route
        landing = audit_landing_route(plan)
        if landing["status"] != "PASS":
            issues.extend(landing["issues"])
    return {
        "status": "FAIL" if issues else "PASS",
        "issues": list(dict.fromkeys(issues)),
        "contract": expected,
        "landing_route": landing,
    }
