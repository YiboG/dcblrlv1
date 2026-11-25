"""Prepare declared alternative sites for execution, without reading other files."""
from __future__ import annotations

import copy
from dataclasses import replace

from .geometry import aircraft_polygon, deck_polygon, island_polygon, validate_layout
from .physical_constraints import compile_physical_constraints
from .recovery_parking import is_free_recovery_site, recovery_parking_allowed
from .scenario import ScenarioV2


def prepare_execution_scenario(scene: ScenarioV2, selected_algorithm: str | None = None) -> ScenarioV2:
    """Mask individually illegal candidates while retaining source declarations.

    Resource availability and site roles define candidate pools. This does not
    relocate sites, alter outlines or margins, or certify a collision-free plan.
    Actual occupancy and routes remain the scheduler's responsibility.
    """
    # Static search validates actual poses and needs relocation sites outside
    # the generic recovery/support/launch pools at every public entry point.
    if selected_algorithm in {'static_deck_v1', 'static_deck_rl_v1'}:
        return scene
    if not scene.metadata.get('layout_input'):
        return scene
    deck, island = deck_polygon(scene), island_polygon(scene)
    half = scene.clearance_m / 2
    pools = scene.metadata['two_phase_slots']
    configured = set(pools['recovery']) | set(pools['launch']) | set(scene.deck_slot_ids)
    free_recovery = {slot.id for slot in scene.slots if is_free_recovery_site(slot)
                     and recovery_parking_allowed(scene, slot.pose, free=True)}
    configured.update(free_recovery)
    active = []
    restrictions, excluded = [], []
    for slot in scene.slots:
        if slot.id not in configured:
            excluded.append({'slot': slot.id, 'reason': 'no active recovery/support/launch role or static occupant'})
            continue
        types = []
        for name in slot.supported_types:
            craft = scene.aircraft_types[name]
            form = 'unfolded' if slot.id in free_recovery else 'folded'
            shape = aircraft_polygon(craft, slot.pose, half, form=form)
            reason = None
            if not deck.covers(shape):
                reason = 'footprint outside deck'
            elif island.intersects(shape) or island.distance(shape) < half:
                reason = 'island clearance'
            elif not craft.fits_envelope(slot.envelope_length_m, slot.envelope_width_m):
                reason = 'slot envelope'
            if reason:
                restrictions.append({'slot': slot.id, 'aircraft_type': name, 'reason': reason})
            else:
                types.append(name)
        occupant = next((a for a in scene.deck_aircraft if a.slot_id == slot.id), None)
        if occupant and occupant.type_name not in types:
            raise ValueError(f'{occupant.id}: current occupied pose violates deck/island/envelope geometry')
        if not types:
            excluded.append({'slot': slot.id, 'reason': 'no individually legal aircraft type'})
            continue
        active.append(replace(slot, supported_types=tuple(types)))
    active_ids = {slot.id for slot in active}
    if not set(pools['launch']) <= active_ids:
        raise ValueError('A configured launch point has no legal aircraft footprint')
    rows = tuple(replace(row, slot_ids=tuple(s for s in row.slot_ids if s in active_ids))
                 for row in scene.rows if active_ids.intersection(row.slot_ids))
    by_row = {row.id: row for row in rows}
    slots = tuple(replace(slot, index_in_row=by_row[slot.row].slot_ids.index(slot.id)) for slot in active)
    rules = replace(scene.task_rules, fixed_resources=tuple(
        dict(resource, slot_ids=tuple(s for s in resource['slot_ids'] if s in active_ids))
        for resource in scene.task_rules.fixed_resources
    ))
    metadata = copy.deepcopy(scene.metadata)
    metadata['two_phase_slots'] = {key: [s for s in ids if s in active_ids] for key, ids in pools.items()}
    metadata['slot_catalogue_mode'] = 'alternatives'
    metadata['execution_projection'] = {
        'source_catalogue_count': len(scene.slots), 'active_catalogue_count': len(slots),
        'active_slot_ids': sorted(active_ids), 'excluded': excluded,
        'type_restrictions': restrictions, 'coordinates_changed': False, 'clearance_changed': False,
    }
    metadata['physical_constraints'] = compile_physical_constraints(scene)
    result = replace(scene, slots=slots, rows=rows, task_rules=rules, metadata=metadata)
    errors = validate_layout(result)
    if errors:
        raise ValueError('Execution candidate geometry invalid: ' + '; '.join(errors[:20]))
    return result
