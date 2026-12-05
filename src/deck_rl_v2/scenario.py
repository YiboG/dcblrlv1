"""V2 scenario contract: explicit finite slots, rows, keypoints and fleets.

The V1 contract is frozen.  V2 deliberately uses a separate, explicit schema so
that introducing finite slots cannot change any V1 fingerprint or checkpoint.
All coordinates are metres; all times are minutes.
"""

from __future__ import annotations

import math
import json
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

import yaml

from deck_rl.domain import Pose

# The requirement calls the task 卸弹.  Older V2 files used ``inspection`` for
# the same task; the loader migrates it so no emitted task key or label can
# drift back to the old word.
_TASK_ALIASES = {"inspection": "disarm"}


def canonical_task(task: str) -> str:
    return _TASK_ALIASES.get(task, task)


def _pose(value: Any, what: str) -> Pose:
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
        raise ValueError(f"{what}: pose must be [x, y] or [x, y, heading]")
    x, y = float(value[0]), float(value[1])
    heading = float(value[2]) if len(value) == 3 else 0.0
    if not all(math.isfinite(item) for item in (x, y, heading)):
        raise ValueError(f"{what}: pose must be finite")
    return Pose(x, y, heading % 360.0)


def _points(value: Any, what: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"{what}: expected at least three [x, y] points")
    result: list[tuple[float, float]] = []
    for index, item in enumerate(value):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"{what}[{index}]: expected [x, y]")
        x, y = float(item[0]), float(item[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{what}[{index}]: non-finite coordinate")
        result.append((x, y))
    return tuple(result)


def _outline(value: Any, what: str) -> tuple[tuple[float, float], ...]:
    if value in (None, ()):
        return ()
    return _points(value, what)


@dataclass(frozen=True)
class AircraftTypeV2:
    name: str
    length_m: float
    width_m: float
    outline_points_m: tuple[tuple[float, float], ...]
    min_turn_radius_m: float
    speed_mps: float = 2.0
    unfolded_outline_points_m: tuple[tuple[float, float], ...] = ()
    unfolded_span_m: float = 0.0

    @property
    def outline_length_m(self) -> float:
        if not self.outline_points_m:
            return self.length_m
        xs = [point[0] for point in self.outline_points_m]
        return max(xs) - min(xs)

    @property
    def outline_width_m(self) -> float:
        if not self.outline_points_m:
            return self.width_m
        ys = [point[1] for point in self.outline_points_m]
        return max(ys) - min(ys)

    @property
    def unfolded_outline_length_m(self) -> float:
        if not self.unfolded_outline_points_m:
            return self.length_m
        xs = [point[0] for point in self.unfolded_outline_points_m]
        return max(xs) - min(xs)

    @property
    def unfolded_outline_width_m(self) -> float:
        if not self.unfolded_outline_points_m:
            return self.unfolded_span_m or self.width_m
        ys = [point[1] for point in self.unfolded_outline_points_m]
        return max(ys) - min(ys)

    def outline_points(self, form: str = "folded") -> tuple[tuple[float, float], ...]:
        if form == "unfolded" and self.unfolded_outline_points_m:
            return self.unfolded_outline_points_m
        return self.outline_points_m

    def outline_length_for(self, form: str = "folded") -> float:
        if form == "unfolded":
            return self.unfolded_outline_length_m
        return self.outline_length_m

    def outline_width_for(self, form: str = "folded") -> float:
        if form == "unfolded":
            return self.unfolded_outline_width_m
        return self.outline_width_m

    def fits_envelope(
        self,
        envelope_length_m: float,
        envelope_width_m: float,
        *,
        form: str = "folded",
    ) -> bool:
        return (
            self.outline_length_for(form) <= envelope_length_m + 1e-9
            and self.outline_width_for(form) <= envelope_width_m + 1e-9
        )


@dataclass(frozen=True)
class SlotV2:
    id: str
    zone: str
    row: str
    index_in_row: int
    pose: Pose
    supported_types: tuple[str, ...]
    roles: tuple[str, ...] = ("recovery_slot", "support_slot")
    envelope_length_m: float = 22.0
    envelope_width_m: float = 12.0

    @property
    def label(self) -> str:
        return self.id


@dataclass(frozen=True)
class SlotRowV2:
    id: str
    zone: str
    slot_ids: tuple[str, ...]
    entrance_pose: Pose

    @property
    def near_id(self) -> str:
        return self.slot_ids[0]

    @property
    def far_id(self) -> str:
        return self.slot_ids[-1]


@dataclass(frozen=True)
class KeypointV2:
    id: str
    kind: str
    pose: Pose
    corridor: str | None = None


@dataclass(frozen=True)
class RunwayV2:
    id: str
    entry_pose: Pose
    heading_deg: float
    launch_duration_min: float
    width_m: float
    takeoff_roll_m: float = 100.0
    climb_out_m: float = 100.0


@dataclass(frozen=True)
class TaskRulesV2:
    fuel_base_min: float
    fuel_per_ton_min: float
    weapon_by_type_min: dict[str, float]
    ins_min: float
    capacities: dict[str, int]
    task_resources: dict[str, str]
    precedence: dict[str, tuple[str, ...]]
    durations_min: dict[str, float] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    required_resource_types: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fixed_resources: tuple[dict[str, Any], ...] = ()
    mutex: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def duration(self, task: str, aircraft: "AircraftSpecV2") -> float:
        task = canonical_task(task)
        if task in self.durations_min:
            return self.durations_min[task]
        if task == "fuel":
            return self.fuel_base_min + self.fuel_per_ton_min * aircraft.fuel_tons
        if task in {"arm", "disarm"}:
            try:
                return float(self.weapon_by_type_min[aircraft.weapon_type])
            except KeyError as exc:
                raise ValueError(
                    f"{aircraft.id}: unknown weapon type {aircraft.weapon_type!r}"
                ) from exc
        if task == "ins":
            return self.ins_min
        raise ValueError(f"{aircraft.id}: unknown task {task!r}")

    def resource(self, task: str) -> str:
        if task in self.required_resource_types:
            requirements = self.required_resource_types[task]
            return requirements[0] if requirements else ""
        return self.task_resources.get(task, task)

    def resources_for(self, task: str, slot_id: str) -> tuple[tuple[str, ...], ...]:
        """Instance alternatives for each required type at one support site.

        Multiple types are simultaneous requirements, not alternatives. Empty
        input means no reservation is specified (e.g. BaseData C05).
        """
        return tuple(
            tuple(str(r['id']) for r in self.fixed_resources
                  if str(r['type']) == kind and slot_id in r['slot_ids'])
            for kind in self.required_resource_types.get(task, ())
        )

    def supports(self, tasks: Iterable[str], slot_id: str) -> bool:
        return all(all(self.resources_for(task, slot_id)) for task in tasks)

    def predecessors(self, task: str, present: Iterable[str]) -> tuple[str, ...]:
        present_set = set(present)
        return tuple(item for item in self.precedence.get(task, ()) if item in present_set)


@dataclass(frozen=True)
class AircraftSpecV2:
    id: str
    type_name: str
    recovery_order: int
    arrival_time_min: float
    launch_required: bool
    tasks: tuple[str, ...]
    fuel_tons: float = 0.0
    weapon_type: str = "A"
    initial_slot: str | None = None
    takeoff_time_min: float | None = None
    #: Latest acceptable launch completion (airborne) time.  ``None`` means no
    #: deadline; a miss is reported as tardiness instead of making the plan
    #: infeasible, so the audit trail keeps its meaning.
    launch_deadline_min: float | None = None
    #: Higher value wins a contested movement lane, recovery slot or catapult.
    #: A deadline in a higher class is never traded for a lower one.
    priority: int = 0
    launch_order: int | None = None
    initial_wings: str = "unfolded"

    @property
    def has_support(self) -> bool:
        return bool(self.tasks)


@dataclass(frozen=True)
class DeckAircraftV2:
    """An aircraft already parked on deck; it is a static obstacle."""

    id: str
    type_name: str
    slot_id: str
    wings: str = "folded"
    movable: bool = False


@dataclass(frozen=True)
class ScenarioV2:
    name: str
    deck_polygon: tuple[tuple[float, float], ...]
    island_polygon: tuple[tuple[float, float], ...]
    nominal_dimensions_m: tuple[float, float]
    aircraft_types: dict[str, AircraftTypeV2]
    slots: tuple[SlotV2, ...]
    rows: tuple[SlotRowV2, ...]
    keypoints: tuple[KeypointV2, ...]
    runways: tuple[RunwayV2, ...]
    fleet: tuple[AircraftSpecV2, ...]
    task_rules: TaskRulesV2
    clearance_m: float
    min_turn_radius_m: float
    taxi_speed_mps: float
    dt_min: float
    max_time_min: float
    recovery_start_min: float
    recovery_interval_min: float
    recovery_initial_straight_m: float = 0.0
    launch_final_straight_m: float = 0.0
    wheelbase_m: float | None = None
    max_steer_deg: float | None = None
    tow_collision_radius_m: float = 0.0
    tow_collision_shape: str = "circle"
    max_concurrent_movements: int = 1
    collision_wings: str = "folded"
    deck_aircraft: tuple[DeckAircraftV2, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    # Each lookup depends only on immutable fields, so one instance builds it once.
    @cached_property
    def slot_by_id(self) -> dict[str, SlotV2]:
        return {slot.id: slot for slot in self.slots}

    @cached_property
    def row_by_id(self) -> dict[str, SlotRowV2]:
        return {row.id: row for row in self.rows}

    @cached_property
    def aircraft_by_id(self) -> dict[str, AircraftSpecV2]:
        return {aircraft.id: aircraft for aircraft in self.fleet}

    @cached_property
    def deck_by_id(self) -> dict[str, DeckAircraftV2]:
        return {item.id: item for item in self.deck_aircraft}

    @cached_property
    def deck_slot_ids(self) -> frozenset[str]:
        return frozenset(item.slot_id for item in self.deck_aircraft)

    def initial_pose(self, aircraft: AircraftSpecV2) -> Pose:
        """Where an aircraft that starts on ``aircraft.initial_slot`` is parked.

        A rescheduling cut point can leave it on its site with another heading;
        the position is always the site's own.
        """
        pose = self.slot_by_id[aircraft.initial_slot].pose
        heading = (self.metadata.get('initial_heading_deg') or {}).get(aircraft.id)
        return pose if heading is None else replace(pose, heading_deg=float(heading))

    def type_name_for(self, aircraft_id: str) -> str:
        definition = self.aircraft_by_id.get(aircraft_id)
        if definition is not None:
            return definition.type_name
        occupant = self.deck_by_id.get(aircraft_id)
        if occupant is not None:
            return occupant.type_name
        raise KeyError(f"unknown aircraft {aircraft_id}")

    def aircraft_type(self, aircraft_id: str) -> AircraftTypeV2:
        return self.aircraft_types[self.type_name_for(aircraft_id)]

    def compatible_slots(self, aircraft_id: str) -> tuple[SlotV2, ...]:
        type_name = self.aircraft_by_id[aircraft_id].type_name
        return tuple(
            slot for slot in self.slots if type_name in slot.supported_types
        )

    def runway_allowed(self, aircraft_id: str, runway_id: str) -> bool:
        """Apply the selected layout's explicit launch-point constraints."""
        layout = self.metadata.get("layout_input", {})
        specified = layout.get("flight_sites", {}).get(aircraft_id)
        if specified and specified != runway_id:
            return False
        eligible = layout.get("eligible_flight_sites", {}).get(aircraft_id)
        return not eligible or runway_id in eligible

    def sites_conflict(self, left: str, right: str) -> bool:
        """Physical site identity; declared BaseData interference is reference only.

        Conflicts between distinct poses are checked with actual footprints and
        paths by the allocator and replay, not by the declared interference map.
        """
        return left == right


def apply_mission_input(
    scenario: ScenarioV2,
    flights: Iterable[dict[str, Any]] = (),
    deck_aircraft: Iterable[dict[str, Any]] = (),
) -> ScenarioV2:
    """Apply an external per-flight mission list to a loaded scenario.

    ``flights`` overrides existing aircraft by id or appends new aircraft when
    ``type`` is supplied.  Times are minutes from the start of the simulation;
    ``takeoff_time_min`` is a not-earlier-than release for the takeoff start,
    not a hard fixed slot.  ``launch_deadline_min`` is the latest acceptable
    launch completion and ``priority`` orders contested resources; neither
    changes the audit, both are reported.  ``deck_aircraft`` replaces the
    scenario's static deck occupants when provided.
    """

    from dataclasses import replace

    fleet = list(scenario.fleet)
    by_id = {aircraft.id: index for index, aircraft in enumerate(fleet)}
    next_order = max((aircraft.recovery_order for aircraft in fleet), default=0) + 1
    for index, raw in enumerate(flights or ()):
        if not isinstance(raw, dict):
            raise ValueError(f"flights[{index}]: expected an object")
        aircraft_id = str(raw.get("aircraft", raw.get("id", ""))).strip()
        if not aircraft_id:
            raise ValueError(f"flights[{index}]: aircraft id is required")
        if aircraft_id in by_id:
            position = by_id[aircraft_id]
            current = fleet[position]
            type_name = str(raw.get("type", current.type_name))
            landing = raw.get("landing_time_min", raw.get("arrival_time_min"))
            tasks_raw = raw.get("tasks", current.tasks)
            tasks = tuple(canonical_task(str(task)) for task in tasks_raw)
            updated = replace(
                current,
                type_name=type_name,
                arrival_time_min=(
                    current.arrival_time_min
                    if landing is None
                    else float(landing)
                ),
                launch_required=bool(
                    raw.get("launch_required", current.launch_required)
                ),
                tasks=tasks,
                fuel_tons=float(raw.get("fuel_tons", current.fuel_tons)),
                weapon_type=str(raw.get("weapon_type", current.weapon_type)),
                takeoff_time_min=(
                    current.takeoff_time_min
                    if raw.get("takeoff_time_min") is None
                    else float(raw["takeoff_time_min"])
                ),
                launch_deadline_min=(
                    current.launch_deadline_min
                    if raw.get("launch_deadline_min") is None
                    else float(raw["launch_deadline_min"])
                ),
                priority=int(raw.get("priority", current.priority)),
            )
            fleet[position] = updated
            continue
        type_name = str(raw.get("type", "")).strip()
        if not type_name:
            raise ValueError(
                f"flights[{index}]: new aircraft {aircraft_id} requires type"
            )
        if type_name not in scenario.aircraft_types:
            raise ValueError(f"{aircraft_id}: unknown type {type_name}")
        order = int(raw.get("recovery_order", next_order))
        landing = raw.get("landing_time_min", raw.get("arrival_time_min"))
        arrival = (
            float(landing)
            if landing is not None
            else scenario.recovery_start_min
            + scenario.recovery_interval_min * (order - 1)
        )
        tasks = tuple(
            canonical_task(str(task)) for task in raw.get("tasks", ())
        )
        spec = AircraftSpecV2(
            id=aircraft_id,
            type_name=type_name,
            recovery_order=order,
            arrival_time_min=arrival,
            launch_required=bool(raw.get("launch_required", True)),
            tasks=tasks,
            fuel_tons=float(raw.get("fuel_tons", 0.0)),
            weapon_type=str(raw.get("weapon_type", "A")),
            takeoff_time_min=(
                None
                if raw.get("takeoff_time_min") is None
                else float(raw["takeoff_time_min"])
            ),
            launch_deadline_min=(
                None
                if raw.get("launch_deadline_min") is None
                else float(raw["launch_deadline_min"])
            ),
            priority=int(raw.get("priority", 0)),
        )
        fleet.append(spec)
        by_id[aircraft_id] = len(fleet) - 1
        next_order = max(next_order, order + 1)

    for aircraft in fleet:
        for task in aircraft.tasks:
            scenario.task_rules.duration(task, aircraft)

    if deck_aircraft:
        parsed: list[DeckAircraftV2] = []
        seen_ids: set[str] = set()
        seen_slots: set[str] = set()
        for index, raw in enumerate(deck_aircraft):
            if not isinstance(raw, dict):
                raise ValueError(f"deck_aircraft[{index}]: expected an object")
            aircraft_id = str(raw.get("id", raw.get("aircraft", ""))).strip()
            type_name = str(raw.get("type", raw.get("type_name", ""))).strip()
            slot_id = str(raw.get("slot", raw.get("slot_id", ""))).strip()
            if not aircraft_id or not type_name or not slot_id:
                raise ValueError(
                    f"deck_aircraft[{index}]: id, type and slot are required"
                )
            if aircraft_id in seen_ids or slot_id in seen_slots:
                raise ValueError(
                    f"deck_aircraft[{index}]: duplicate id or slot"
                )
            if type_name not in scenario.aircraft_types:
                raise ValueError(
                    f"deck_aircraft.{aircraft_id}: unknown type {type_name}"
                )
            if slot_id not in scenario.slot_by_id:
                raise ValueError(
                    f"deck_aircraft.{aircraft_id}: unknown slot {slot_id}"
                )
            if type_name not in scenario.slot_by_id[slot_id].supported_types:
                raise ValueError(
                    f"deck_aircraft.{aircraft_id}: type does not fit {slot_id}"
                )
            wings = str(raw.get("wings", "folded"))
            if wings not in {"folded", "unfolded"}:
                raise ValueError(
                    f"deck_aircraft.{aircraft_id}: bad wings {wings!r}"
                )
            parsed.append(
                DeckAircraftV2(
                    id=aircraft_id,
                    type_name=type_name,
                    slot_id=slot_id,
                    wings=wings,
                    movable=bool(raw.get("movable", False)),
                )
            )
            seen_ids.add(aircraft_id)
            seen_slots.add(slot_id)
        deck = tuple(parsed)
    else:
        deck = scenario.deck_aircraft

    result = replace(
        scenario,
        fleet=tuple(
            sorted(fleet, key=lambda aircraft: (aircraft.recovery_order, aircraft.id))
        ),
        deck_aircraft=deck,
    )
    _validate_scenario(result)
    return result


def _deep_merge(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    merged = dict(parent)
    for key, value in child.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_with_inheritance(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"cyclic extends chain at {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{resolved}: top level must be a mapping")
    parent_ref = raw.pop("extends", None)
    if not parent_ref:
        return raw
    parent_path = (resolved.parent / str(parent_ref)).resolve()
    parent = _load_yaml_with_inheritance(parent_path, seen + (resolved,))
    return _deep_merge(parent, raw)


def _parse_aircraft_types(raw: dict[str, Any], min_radius: float, speed: float) -> dict[str, AircraftTypeV2]:
    types: dict[str, AircraftTypeV2] = {}
    for name, item in raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"aircraft_types.{name}: expected a mapping")
        outline = _outline(item.get("outline_points_m"), f"aircraft_types.{name}.outline_points_m")
        unfolded_outline = _outline(
            item.get("unfolded_outline_points_m"),
            f"aircraft_types.{name}.unfolded_outline_points_m",
        )
        length = float(item["length_m"])
        width = float(item["width_m"])
        unfolded_span = float(item.get("unfolded_span_m", 0.0))
        if length <= 0 or width <= 0:
            raise ValueError(f"aircraft_types.{name}: dimensions must be positive")
        if unfolded_span < 0.0:
            raise ValueError(f"aircraft_types.{name}: unfolded_span_m cannot be negative")
        if outline:
            xs = [point[0] for point in outline]
            ys = [point[1] for point in outline]
            if max(xs) - min(xs) > length + 1e-9 or max(ys) - min(ys) > width + 1e-9:
                raise ValueError(
                    f"aircraft_types.{name}: outline exceeds declared length/width"
                )
        if unfolded_outline:
            xs = [point[0] for point in unfolded_outline]
            ys = [point[1] for point in unfolded_outline]
            if max(xs) - min(xs) > length + 1e-9:
                raise ValueError(
                    f"aircraft_types.{name}: unfolded outline length exceeds length_m"
                )
            if unfolded_span > 0.0 and max(ys) - min(ys) > unfolded_span + 1e-9:
                raise ValueError(
                    f"aircraft_types.{name}: unfolded outline exceeds unfolded_span_m"
                )
        types[name] = AircraftTypeV2(
            name=name,
            length_m=length,
            width_m=width,
            outline_points_m=outline,
            min_turn_radius_m=float(item.get("min_turn_radius_m", min_radius)),
            speed_mps=float(item.get("speed_mps", speed)),
            unfolded_outline_points_m=unfolded_outline,
            unfolded_span_m=unfolded_span,
        )
    if not types:
        raise ValueError("scenario defines no aircraft types")
    return types


def _parse_slots(raw: list[Any], type_names: set[str]) -> tuple[SlotV2, ...]:
    slots: list[SlotV2] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"slots[{index}]: expected a mapping")
        slot_id = str(item["id"])
        if slot_id in seen:
            raise ValueError(f"duplicate slot id {slot_id}")
        seen.add(slot_id)
        supported = tuple(str(name) for name in item.get("supported_types", ()))
        unknown = set(supported) - type_names
        if unknown:
            raise ValueError(f"slot {slot_id}: unknown types {sorted(unknown)}")
        if not supported:
            supported = tuple(sorted(type_names))
        rows = item.get("roles", ("recovery_slot", "support_slot"))
        slots.append(
            SlotV2(
                id=slot_id,
                zone=str(item["zone"]),
                row=str(item["row"]),
                index_in_row=int(item["index"]),
                pose=_pose(item["pose"], f"slots[{index}].pose"),
                supported_types=supported,
                roles=tuple(str(role) for role in rows),
                envelope_length_m=float(item.get("envelope_length_m", 22.0)),
                envelope_width_m=float(item.get("envelope_width_m", 12.0)),
            )
        )
    if not slots:
        raise ValueError("scenario defines no slots")
    return tuple(slots)


def _parse_rows(raw: list[Any], slots: dict[str, SlotV2]) -> tuple[SlotRowV2, ...]:
    rows: list[SlotRowV2] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        row_id = str(item["id"])
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id}")
        seen.add(row_id)
        slot_ids = tuple(str(slot) for slot in item["slot_ids"])
        if not slot_ids:
            raise ValueError(f"row {row_id}: empty slot list")
        missing = [slot for slot in slot_ids if slot not in slots]
        if missing:
            raise ValueError(f"row {row_id}: unknown slots {missing}")
        if len(set(slot_ids)) != len(slot_ids):
            raise ValueError(f"row {row_id}: duplicate slot ids")
        for order, slot_id in enumerate(slot_ids):
            if slots[slot_id].row != row_id:
                raise ValueError(f"slot {slot_id} declares row {slots[slot_id].row}, not {row_id}")
            if slots[slot_id].index_in_row != order:
                raise ValueError(
                    f"slot {slot_id}: index_in_row {slots[slot_id].index_in_row} != row position {order}"
                )
        rows.append(
            SlotRowV2(
                id=row_id,
                zone=str(item.get("zone", slots[slot_ids[0]].zone)),
                slot_ids=slot_ids,
                entrance_pose=_pose(item["entrance_pose"], f"rows[{index}].entrance_pose"),
            )
        )
    return tuple(rows)


def _parse_keypoints(raw: list[Any]) -> tuple[KeypointV2, ...]:
    result: list[KeypointV2] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        keypoint_id = str(item["id"])
        if keypoint_id in seen:
            raise ValueError(f"duplicate keypoint id {keypoint_id}")
        seen.add(keypoint_id)
        result.append(
            KeypointV2(
                id=keypoint_id,
                kind=str(item["kind"]),
                pose=_pose(item["pose"], f"keypoints[{index}].pose"),
                corridor=item.get("corridor"),
            )
        )
    return tuple(result)


def _parse_runways(raw: list[Any]) -> tuple[RunwayV2, ...]:
    result: list[RunwayV2] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        runway_id = str(item["id"])
        if runway_id in seen:
            raise ValueError(f"duplicate runway id {runway_id}")
        seen.add(runway_id)
        entry = _pose(item["entry_pose"], f"runways[{index}].entry_pose")
        result.append(
            RunwayV2(
                id=runway_id,
                entry_pose=entry,
                heading_deg=float(item.get("heading_deg", entry.heading_deg)),
                launch_duration_min=float(item.get("launch_duration_min", 1.0)),
                width_m=float(item.get("width_m", 6.0)),
                takeoff_roll_m=float(item.get("takeoff_roll_m", 100.0)),
                climb_out_m=float(item.get("climb_out_m", 100.0)),
            )
        )
    if not result:
        raise ValueError("scenario defines no runways")
    return tuple(result)


def _parse_task_rules(raw: dict[str, Any]) -> TaskRulesV2:
    return TaskRulesV2(
        fuel_base_min=float(raw.get("fuel_base_min", 3.0)),
        fuel_per_ton_min=float(raw.get("fuel_per_ton_min", 1.0)),
        weapon_by_type_min={
            str(key): float(value)
            for key, value in raw.get("weapon_by_type_min", {"A": 3.0, "B": 4.0, "C": 5.0}).items()
        },
        ins_min=float(raw.get("ins_min", 8.0)),
        capacities={str(key): int(value) for key, value in raw.get("capacities", {}).items()},
        task_resources={
            canonical_task(str(key)): str(value)
            for key, value in raw.get("task_resources", {}).items()
        },
        precedence={
            canonical_task(str(key)): tuple(
                canonical_task(str(item)) for item in value
            )
            for key, value in raw.get("precedence", {}).items()
        },
        durations_min={str(key): float(value) for key, value in raw.get('durations_min', {}).items()},
        names={str(key): str(value) for key, value in raw.get('names', {}).items()},
        required_resource_types={str(key): tuple(str(v) for v in value if v)
                                 for key, value in raw.get('required_resource_types', {}).items()},
        fixed_resources=tuple(dict(id=str(item['id']), type=str(item['type']),
                                   slot_ids=tuple(str(v) for v in item['slot_ids']))
                              for item in raw.get('fixed_resources', ())),
        mutex={str(key): tuple(str(v) for v in value if v)
               for key, value in raw.get('mutex', {}).items()},
    )


def _parse_deck_aircraft(
    raw: list[Any],
    types: dict[str, AircraftTypeV2],
    slots: dict[str, SlotV2],
) -> tuple[DeckAircraftV2, ...]:
    result: list[DeckAircraftV2] = []
    seen_ids: set[str] = set()
    seen_slots: set[str] = set()
    for index, item in enumerate(raw or []):
        if not isinstance(item, dict):
            raise ValueError(f"deck_aircraft[{index}]: expected a mapping")
        aircraft_id = str(item.get("id", "")).strip()
        type_name = str(item.get("type", item.get("type_name", ""))).strip()
        slot_id = str(item.get("slot", item.get("slot_id", ""))).strip()
        if not aircraft_id or not type_name or not slot_id:
            raise ValueError(
                f"deck_aircraft[{index}]: id, type and slot are required"
            )
        if aircraft_id in seen_ids:
            raise ValueError(f"deck_aircraft: duplicate id {aircraft_id}")
        if slot_id in seen_slots:
            raise ValueError(f"deck_aircraft: duplicate slot {slot_id}")
        if type_name not in types:
            raise ValueError(f"deck_aircraft.{aircraft_id}: unknown type {type_name}")
        if slot_id not in slots:
            raise ValueError(f"deck_aircraft.{aircraft_id}: unknown slot {slot_id}")
        if type_name not in slots[slot_id].supported_types:
            raise ValueError(
                f"deck_aircraft.{aircraft_id}: type {type_name} does not fit {slot_id}"
            )
        wings = str(item.get("wings", "folded"))
        if wings not in {"folded", "unfolded"}:
            raise ValueError(
                f"deck_aircraft.{aircraft_id}: wings must be 'folded' or 'unfolded'"
            )
        result.append(
            DeckAircraftV2(
                id=aircraft_id,
                type_name=type_name,
                slot_id=slot_id,
                wings=wings,
                movable=bool(item.get("movable", False)),
            )
        )
        seen_ids.add(aircraft_id)
        seen_slots.add(slot_id)
    return tuple(result)


def _parse_fleet(raw: list[Any], types: dict[str, AircraftTypeV2], start: float, interval: float) -> tuple[AircraftSpecV2, ...]:
    result: list[AircraftSpecV2] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        aircraft_id = str(item["id"])
        if aircraft_id in seen:
            raise ValueError(f"duplicate aircraft id {aircraft_id}")
        seen.add(aircraft_id)
        type_name = str(item["type"])
        if type_name not in types:
            raise ValueError(f"{aircraft_id}: unknown type {type_name}")
        order = int(item.get("recovery_order", index + 1))
        arrival = item.get("arrival_time_min")
        arrival_time = (
            float(arrival) if arrival is not None else start + interval * (order - 1)
        )
        tasks = tuple(
            canonical_task(str(task)) for task in item.get("tasks", ())
        )
        result.append(
            AircraftSpecV2(
                id=aircraft_id,
                type_name=type_name,
                recovery_order=order,
                arrival_time_min=arrival_time,
                launch_required=bool(item.get("launch_required", True)),
                tasks=tasks,
                fuel_tons=float(item.get("fuel_tons", 0.0)),
                weapon_type=str(item.get("weapon_type", "A")),
                initial_slot=item.get("initial_slot"),
                takeoff_time_min=(
                    float(item["takeoff_time_min"])
                    if item.get("takeoff_time_min") is not None
                    else None
                ),
                launch_deadline_min=(
                    float(item["launch_deadline_min"])
                    if item.get("launch_deadline_min") is not None
                    else None
                ),
                priority=int(item.get("priority", 0)),
                launch_order=int(item['launch_order']) if item.get('launch_order') is not None else None,
                initial_wings=str(item.get("initial_wings", "unfolded")),
            )
        )
    if not result:
        raise ValueError("scenario defines no aircraft")
    return tuple(sorted(result, key=lambda aircraft: (aircraft.recovery_order, aircraft.id)))


def load_scenario_v2(path: str | Path) -> ScenarioV2:
    source = Path(path)
    raw = (json.loads(source.read_text(encoding='utf-8-sig'))
           if source.suffix.lower() == '.json' else _load_yaml_with_inheritance(source))
    if isinstance(raw, dict) and "baseData" in raw and "batches" in raw:
        from .layout_input import compile_layout_input

        return compile_layout_input(path)
    return scenario_from_dict(raw, path=path)


def scenario_from_dict(
    raw: dict[str, Any], *, path: str | Path = "<memory>"
) -> ScenarioV2:
    """Build a scenario from complete in-memory data, without file inheritance."""
    if int(raw.get("schema_version", 2)) != 2:
        raise ValueError("V2 loader requires schema_version: 2")

    deck = raw["deck"]
    kinematics = raw.get("kinematics", {}) or {}
    tow = raw.get("tow", {}) or {}
    raw_radius = raw.get("min_turn_radius_m")
    wheelbase = kinematics.get("wheelbase_m")
    max_steer = kinematics.get("max_steer_deg")
    if wheelbase is not None and max_steer is not None:
        wheelbase_value = float(wheelbase)
        max_steer_value = float(max_steer)
        if not (0.0 < max_steer_value < 90.0):
            raise ValueError("kinematics.max_steer_deg must be in (0, 90)")
        if wheelbase_value <= 0.0:
            raise ValueError("kinematics.wheelbase_m must be positive")
        computed_radius = wheelbase_value / math.tan(math.radians(max_steer_value))
        if raw_radius is not None and abs(float(raw_radius) - computed_radius) > 1e-6:
            raise ValueError(
                "min_turn_radius_m is inconsistent with wheelbase_m/max_steer_deg "
                f"({float(raw_radius):.6f} vs {computed_radius:.6f} m)"
            )
        min_radius = computed_radius
    else:
        min_radius = float(raw_radius if raw_radius is not None else 5.0)
    speed = float(raw.get("taxi_speed_mps", 2.0))
    types = _parse_aircraft_types(raw["aircraft_types"], min_radius, speed)
    slots = _parse_slots(raw["slots"], set(types))
    slot_map = {slot.id: slot for slot in slots}
    rows = _parse_rows(raw["rows"], slot_map)
    keypoints = _parse_keypoints(raw.get("keypoints", []))
    runways = _parse_runways(raw["runways"])
    task_rules = _parse_task_rules(raw.get("task_rules", {}))
    simulation = raw.get("simulation", {})
    start = float(simulation.get("recovery_start_min", 3.0))
    interval = float(simulation.get("recovery_interval_min", 2.0))
    fleet = _parse_fleet(raw["fleet"], types, start, interval)
    deck_aircraft = _parse_deck_aircraft(
        raw.get("deck_aircraft", []), types, slot_map
    )

    scenario = ScenarioV2(
        name=str(raw.get("name", Path(path).stem)),
        deck_polygon=_points(deck["polygon_m"], "deck.polygon_m"),
        island_polygon=_points(deck["island_m"], "deck.island_m"),
        nominal_dimensions_m=tuple(float(item) for item in deck.get("nominal_dimensions_m", (0.0, 0.0))),
        aircraft_types=types,
        slots=slots,
        rows=rows,
        keypoints=keypoints,
        runways=runways,
        fleet=fleet,
        task_rules=task_rules,
        clearance_m=float(raw.get("clearance_m", 1.0)),
        min_turn_radius_m=min_radius,
        taxi_speed_mps=speed,
        dt_min=float(simulation.get("dt_min", 0.05)),
        max_time_min=float(simulation.get("max_time_min", 180.0)),
        recovery_start_min=start,
        recovery_interval_min=interval,
        recovery_initial_straight_m=float(
            kinematics.get("recovery_initial_straight_m", 0.0)
        ),
        launch_final_straight_m=float(
            kinematics.get("launch_final_straight_m", 0.0)
        ),
        wheelbase_m=None if wheelbase is None else float(wheelbase),
        max_steer_deg=None if max_steer is None else float(max_steer),
        tow_collision_radius_m=float(tow.get("collision_radius_m", 0.0)),
        tow_collision_shape=str(tow.get("collision_shape", "circle")),
        max_concurrent_movements=int(simulation.get("max_concurrent_movements", 1)),
        collision_wings=str(simulation.get("collision_wings", "folded")),
        deck_aircraft=deck_aircraft,
        metadata=dict(raw.get("metadata", {})),
    )
    _validate_scenario(scenario)
    return scenario


def _validate_scenario(scenario: ScenarioV2) -> None:
    slot_ids = {slot.id for slot in scenario.slots}
    rules = scenario.task_rules
    for task, duration in rules.durations_min.items():
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f'{task}: duration must be finite and nonnegative')
    resource_ids = [str(r['id']) for r in rules.fixed_resources]
    if len(resource_ids) != len(set(resource_ids)):
        raise ValueError('duplicate fixed resource instance ID')
    for resource in rules.fixed_resources:
        if not set(resource['slot_ids']) <= slot_ids:
            raise ValueError(f"{resource['id']}: fixed resource references unknown site")
    for row in scenario.rows:
        for slot_id in row.slot_ids:
            if slot_id not in slot_ids:
                raise ValueError(f"row {row.id}: unknown slot {slot_id}")
    if not scenario.rows:
        raise ValueError("scenario defines no slot rows")
    if not any(point.id == "recovery_entry" for point in scenario.keypoints):
        raise ValueError("scenario keypoints must include recovery_entry")
    task_statuses = (scenario.metadata.get("layout_input", {})
                     .get("task_statuses", {}))
    for aircraft in scenario.fleet:
        if rules.required_resource_types:
            present = set(aircraft.tasks)
            completed = {task for task, state in task_statuses.get(aircraft.id, {}).items()
                         if state == "1"}
            for task in aircraft.tasks:
                if task not in rules.durations_min or task not in rules.required_resource_types:
                    raise ValueError(f'{aircraft.id}: incomplete generic task {task}')
                missing = set(rules.precedence.get(task, ())) - present - completed
                if missing:
                    raise ValueError(f'{aircraft.id}: missing predecessors for {task}: {sorted(missing)}')
            done: set[str] = set(completed)
            while not present <= done:
                ready = {task for task in present - done
                         if set(rules.precedence.get(task, ())) <= done}
                if not ready:
                    raise ValueError(f'{aircraft.id}: cyclic support precedence')
                done.update(ready)
        if aircraft.initial_slot:
            if aircraft.initial_slot not in slot_ids:
                raise ValueError(f"{aircraft.id}: unknown initial slot {aircraft.initial_slot}")
            if aircraft.type_name not in scenario.slot_by_id[aircraft.initial_slot].supported_types:
                raise ValueError(f"{aircraft.id}: type does not fit initial slot")
        if aircraft.initial_wings not in {"folded", "unfolded"}:
            raise ValueError(f"{aircraft.id}: initial_wings must be folded or unfolded")
        for task in aircraft.tasks:
            scenario.task_rules.duration(task, aircraft)
    for slot in scenario.slots:
        if not slot.supported_types:
            raise ValueError(f"slot {slot.id}: no supported types")
    if scenario.clearance_m <= 0.0:
        raise ValueError("clearance_m must be positive")
    if scenario.min_turn_radius_m <= 0.0:
        raise ValueError("min_turn_radius_m must be positive")
    if scenario.dt_min <= 0.0:
        raise ValueError("simulation.dt_min must be positive")
    if scenario.max_concurrent_movements < 1:
        raise ValueError("simulation.max_concurrent_movements must be at least 1")
    fleet_ids = {aircraft.id for aircraft in scenario.fleet}
    deck_ids = {item.id for item in scenario.deck_aircraft}
    if fleet_ids & deck_ids:
        raise ValueError("fleet and deck_aircraft ids must be disjoint")
    for aircraft in scenario.fleet:
        if aircraft.takeoff_time_min is not None and aircraft.takeoff_time_min < 0.0:
            raise ValueError(f"{aircraft.id}: takeoff_time_min cannot be negative")
        if (
            aircraft.launch_deadline_min is not None
            and aircraft.launch_deadline_min < 0.0
        ):
            raise ValueError(
                f"{aircraft.id}: launch_deadline_min cannot be negative"
            )
        if (
            aircraft.takeoff_time_min is not None
            and aircraft.launch_deadline_min is not None
            and aircraft.launch_deadline_min <= aircraft.takeoff_time_min
        ):
            raise ValueError(
                f"{aircraft.id}: launch_deadline_min must be later than "
                "takeoff_time_min"
            )
    if scenario.collision_wings not in {"folded", "unfolded", "stateful"}:
        raise ValueError("simulation.collision_wings must be 'folded', 'unfolded' or 'stateful'")
    for name, value in (
        ("kinematics.recovery_initial_straight_m", scenario.recovery_initial_straight_m),
        ("kinematics.launch_final_straight_m", scenario.launch_final_straight_m),
        ("tow.collision_radius_m", scenario.tow_collision_radius_m),
    ):
        if value < 0.0:
            raise ValueError(f"{name} cannot be negative")
    if scenario.tow_collision_shape not in {"circle", "square"}:
        raise ValueError("tow.collision_shape must be 'circle' or 'square'")
