"""Feature encoding for the V2 recovery-slot policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..scenario import ScenarioV2

GLOBAL_DIM = 12
AIRCRAFT_DIM = 16
SLOT_DIM = 19

TASKS = ("fuel", "disarm", "arm", "ins")
WEAPONS = ("A", "B", "C")


@dataclass(frozen=True)
class SlotObservation:
    global_features: np.ndarray
    aircraft_features: np.ndarray
    slot_features: np.ndarray
    slot_ids: tuple[str, ...]
    aircraft_id: str

    @property
    def action_count(self) -> int:
        return len(self.slot_ids)


def _one_hot(value: str, values: tuple[str, ...]) -> list[float]:
    return [float(value == item) for item in values]


def _slot_bounds(scenario: ScenarioV2) -> tuple[float, float, float, float]:
    xs = [slot.pose.x for slot in scenario.slots]
    ys = [slot.pose.y for slot in scenario.slots]
    return min(xs), min(ys), max(xs), max(ys)


def build_observation(env) -> SlotObservation:
    scenario = env.scenario
    aircraft = env.aircraft
    if aircraft is None:
        raise RuntimeError("observation requested after the episode finished")
    candidates = env.candidate_slots()
    min_x, min_y, max_x, max_y = _slot_bounds(scenario)
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    max_time = max(
        scenario.max_time_min,
        max(item.arrival_time_min for item in scenario.fleet),
        1.0,
    )
    n_aircraft = max(1, len(scenario.fleet))
    n_slots = max(1, len(scenario.slots))
    rows = tuple(scenario.rows)
    row_ids = tuple(row.id for row in rows)
    zones = ("starboard", "bow", "stern")

    type_names = tuple(sorted(scenario.aircraft_types))
    type_features = _one_hot(aircraft.type_name, type_names)[:3]
    type_features += [0.0] * (3 - len(type_features))
    task_features = [float(task in aircraft.tasks) for task in TASKS]
    weapon_features = _one_hot(aircraft.weapon_type or "", WEAPONS)
    aircraft_features = np.asarray(
        type_features
        + [
            float(aircraft.launch_required),
            aircraft.arrival_time_min / max_time,
            aircraft.recovery_order / n_aircraft,
            *task_features,
            min(aircraft.fuel_tons / 10.0, 1.0),
            *weapon_features,
            env.index / n_aircraft,
            (n_aircraft - env.index) / n_aircraft,
        ],
        dtype=np.float32,
    )
    if aircraft_features.shape[0] < AIRCRAFT_DIM:
        aircraft_features = np.pad(
            aircraft_features, (0, AIRCRAFT_DIM - aircraft_features.shape[0])
        )
    aircraft_features = aircraft_features[:AIRCRAFT_DIM]

    arrivals = [item.arrival_time_min for item in scenario.fleet]
    global_features = np.asarray(
        [
            env.index / n_aircraft,
            (n_aircraft - env.index) / n_aircraft,
            len(env.used_slots) / n_slots,
            n_aircraft / 20.0,
            len(rows) / 5.0,
            len(scenario.deck_aircraft) / 5.0,
            max(arrivals) / max_time,
            float(np.mean(arrivals)) / max_time,
            sum(item.launch_required for item in scenario.fleet) / n_aircraft,
            len(candidates) / n_slots,
            len(scenario.slots) / 20.0,
            float(env.phase == "launch"),
        ],
        dtype=np.float32,
    )

    slot_rows: list[list[float]] = []
    for slot_id in candidates:
        slot = scenario.slot_by_id[slot_id]
        row = scenario.row_by_id[slot.row]
        row_index = row.slot_ids.index(slot_id)
        assigned_in_row = [
            scenario.slot_by_id[other]
            for other in env.assignment.values()
            if scenario.slot_by_id[other].row == slot.row
        ]
        if assigned_in_row:
            min_assigned = min(
                row.slot_ids.index(item.id) for item in assigned_in_row
            )
            row_min_norm = min_assigned / max(1, len(row.slot_ids) - 1)
        else:
            row_min_norm = 1.0
        if env.phase == "launch":
            duration = env.travel.launch[aircraft.id].get(slot_id, (0.0, ""))[0]
        else:
            duration = env.travel.recovery[aircraft.id].get(slot_id, 0.0)
        slot_rows.append(
            [
                (slot.pose.x - min_x) / width,
                (slot.pose.y - min_y) / height,
                float(np.sin(np.deg2rad(slot.pose.heading_deg))),
                float(np.cos(np.deg2rad(slot.pose.heading_deg))),
                *_one_hot(slot.row, row_ids),
                *_one_hot(row.zone, zones),
                row_index / max(1, len(row.slot_ids) - 1),
                min(duration / 5.0, 3.0),
                float(slot.row == "R2"),
                float(slot.row == "BW"),
                float(slot.row == "SP"),
                len(assigned_in_row) / max(1, len(row.slot_ids)),
                row_min_norm,
            ]
        )
    slot_features = np.asarray(slot_rows, dtype=np.float32).reshape(
        -1, SLOT_DIM
    )
    if slot_features.shape[0]:
        slot_features = slot_features[:, :SLOT_DIM]
    return SlotObservation(
        global_features=global_features[:GLOBAL_DIM],
        aircraft_features=aircraft_features,
        slot_features=slot_features,
        slot_ids=tuple(candidates),
        aircraft_id=aircraft.id,
    )
