"""Layout-aware hard action mask for the integrated decision layer.

The environment already exposes only physically legal actions: path planning,
full-envelope sweep, resource capacity, task precedence and time reservations
are checked before an action is offered.  This mask adds the layout layer:

* a parking target must declare the ``recovery_slot`` role and fit the
  airframe's complete envelope;
* a zone's declared simultaneous-parking capacity is a hard resource limit;
* parking is rejected when the aircraft's envelope would cover a declared
  corridor and leave no transit slot, i.e. when it seals a lane.

The seal relation is static geometry computed once by :mod:`deck_rl.layout`
(the envelope crossing a corridor centre line), not a planning call per
action.  That keeps the mask O(actions) instead of O(path planning) and makes
it deterministic.

The mask never mutates aircraft, task or reservation state; it only answers
whether an existing candidate action should be offered.  It is opt-in through
``environment.integrated_action_mask`` so legacy profiles keep their frozen
action catalogues.  If every parking candidate is rejected by the approximate
corridor rule, the mask falls back to the candidates that pass the hard role,
type and zone-capacity checks rather than manufacturing a deadlock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import ScenarioConfig
from .domain import Action, ActionKind, AircraftState, SiteRole
from .layout import KIND_CORRIDOR, KIND_RUNWAY, KIND_SITE, LayoutGraph, LayoutNode

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .env import DeckOperationEnv

__all__ = ["IntegratedActionMask"]


class IntegratedActionMask:
    """Read-only filter over environment action candidates."""

    def __init__(self, config: ScenarioConfig, layout: LayoutGraph):
        self.config = config
        self.layout = layout

    @classmethod
    def from_env(cls, env: "DeckOperationEnv") -> "IntegratedActionMask":
        return cls(env.config, LayoutGraph.from_scenario(env.config))

    # ------------------------------------------------------------------ query

    def filter(
        self,
        env: "DeckOperationEnv",
        actions: tuple[Action, ...] | list[Action] | None = None,
    ) -> tuple[Action, ...]:
        """Return the subset of candidate actions allowed by the layout layer."""

        if not self.config.environment.integrated_action_mask:
            return tuple(actions if actions is not None else env.legal_actions())
        if not self.layout.explicit:
            return tuple(actions if actions is not None else env.legal_actions())
        candidates = tuple(actions if actions is not None else env.legal_actions())
        allowed = tuple(
            action for action in candidates if self.explain(env, action) is None
        )
        if allowed:
            return allowed
        return tuple(
            action
            for action in candidates
            if self.explain(env, action, include_corridor_check=False) is None
        )

    def explain(
        self,
        env: "DeckOperationEnv",
        action: Action,
        *,
        include_corridor_check: bool = True,
    ) -> str | None:
        """Return the rejection reason for one candidate action, if any."""

        if action.kind in {ActionKind.ADVANCE, ActionKind.START_TASK}:
            return None
        if action.kind == ActionKind.PARK:
            return self._explain_parking(env, action, include_corridor_check)
        if action.kind == ActionKind.RELOCATE:
            return self._explain_relocation(env, action, include_corridor_check)
        if action.kind == ActionKind.LAUNCH:
            return self._explain_launch(action)
        return None

    # -------------------------------------------------------------- internals

    def _explain_parking(
        self,
        env: "DeckOperationEnv",
        action: Action,
        include_corridor_check: bool,
    ) -> str | None:
        node = self._target_node(action)
        if node is None:
            return "unknown parking target"
        if node.kind != KIND_SITE:
            return "parking target is not a site"
        if SiteRole.RECOVERY_SLOT not in node.roles:
            return f"site {node.node_id} has no recovery_slot role"
        aircraft_type = self._aircraft_type(env, action.aircraft_id)
        if aircraft_type is None:
            return "unknown aircraft"
        if aircraft_type not in node.supported_types:
            return f"site {node.node_id} does not fit aircraft type {aircraft_type}"
        capacity_reason = self._zone_capacity_reason(env, action, node)
        if capacity_reason is not None:
            return capacity_reason
        if include_corridor_check:
            return self._corridor_reason(env, action, node)
        return None

    def _explain_relocation(
        self,
        env: "DeckOperationEnv",
        action: Action,
        include_corridor_check: bool,
    ) -> str | None:
        node = self._target_node(action)
        if node is None or node.kind != KIND_SITE:
            return "unknown relocation target"
        if SiteRole.RELOCATION_TARGET not in node.roles:
            return f"site {node.node_id} has no relocation_target role"
        aircraft_type = self._aircraft_type(env, action.aircraft_id)
        if aircraft_type is None:
            return "unknown aircraft"
        if aircraft_type not in node.supported_types:
            return f"site {node.node_id} does not fit aircraft type {aircraft_type}"
        capacity_reason = self._zone_capacity_reason(env, action, node)
        if capacity_reason is not None:
            return capacity_reason
        if include_corridor_check:
            return self._corridor_reason(env, action, node)
        return None

    def _explain_launch(self, action: Action) -> str | None:
        if action.target_id is None:
            return "launch target is missing"
        # Environment actions name the runway by its scenario id (``CAT1``);
        # layout nodes are namespaced (``runway:CAT1``).
        node = self.layout.nodes.get(f"{KIND_RUNWAY}:{action.target_id}")
        if node is None or node.kind != KIND_RUNWAY:
            return "launch target is not a declared runway node"
        return None

    def _zone_capacity_reason(
        self, env: "DeckOperationEnv", action: Action, node: LayoutNode
    ) -> str | None:
        zone = node.zone
        if zone is None:
            return None
        capacity = self.layout.zone_capacity(zone)
        occupied = self._zone_occupants(env, zone)
        occupied.discard(action.aircraft_id)
        if len(occupied) >= capacity:
            return f"zone {zone} is at its declared capacity {capacity}"
        return None

    def _corridor_reason(
        self, env: "DeckOperationEnv", action: Action, node: LayoutNode
    ) -> str | None:
        """Reject a parking pose whose envelope would leave no transit slot.

        A corridor with capacity ``c`` may hold at most ``c - 1`` parked
        aircraft: one slot must stay free for transit.  The relation is static
        geometry, so this costs a set lookup per candidate.
        """

        for corridor_id in sorted(node.corridor_conflicts):
            corridor = self.layout.nodes.get(corridor_id)
            if corridor is None or corridor.kind != KIND_CORRIDOR:
                continue
            max_parked = max(0, corridor.capacity - 1)
            parked = {
                aircraft_id
                for site_id, aircraft_id in env.site_occupants.items()
                if site_id in self.layout.nodes
                and corridor_id in self.layout.nodes[site_id].corridor_conflicts
            }
            parked.discard(action.aircraft_id)
            if len(parked) + 1 > max_parked:
                return (
                    f"parking at {node.node_id} would seal corridor "
                    f"{corridor_id} (capacity {corridor.capacity})"
                )
        return None

    def _zone_occupants(self, env: "DeckOperationEnv", zone: str) -> set[str]:
        occupied: set[str] = set()
        for site_id, aircraft_id in env.site_occupants.items():
            node = self.layout.nodes.get(site_id)
            if node is not None and node.zone == zone:
                occupied.add(aircraft_id)
        for site_id, aircraft_id in env.reserved_sites.items():
            node = self.layout.nodes.get(site_id)
            if node is not None and node.zone == zone:
                occupied.add(aircraft_id)
        for aircraft_id, runtime in env.aircraft.items():
            target = runtime.movement_target
            if target is None:
                continue
            node = self.layout.nodes.get(target)
            if node is not None and node.zone == zone and runtime.state == AircraftState.MOVING:
                occupied.add(aircraft_id)
        return occupied

    def _target_node(self, action: Action) -> LayoutNode | None:
        if action.target_id is None:
            return None
        return self.layout.nodes.get(action.target_id)

    def _aircraft_type(
        self, env: "DeckOperationEnv", aircraft_id: str | None
    ) -> str | None:
        if aircraft_id is None:
            return None
        runtime = env.aircraft.get(aircraft_id)
        if runtime is None:
            return None
        return runtime.definition.type_name
