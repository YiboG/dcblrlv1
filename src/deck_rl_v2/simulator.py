"""Fixed-step replay and single-step API for the V2 plan.

The event plan remains authoritative.  ``advance(dt)`` and ``next_poses(dt)``
sample the same collision-checked trajectories at an arbitrary fixed step; they
do not run a second, independent simulation clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from deck_rl.domain import Pose

from .geometry import aircraft_polygon, collision_form_for_state
from .mission import MissionPlan, PlannedMovement
from .scenario import ScenarioV2

STATE_OFF_DECK = "off_deck"
STATE_RECOVERING = "recovering"
STATE_PARKED = "parked"
STATE_SUPPORT = "support"
STATE_RELOCATING = "relocating"
STATE_LAUNCH_TAXI = "launch_taxi"
STATE_RUNWAY = "runway"
STATE_TAKEOFF_ROLL = "takeoff_roll"
STATE_CLIMB_OUT = "climb_out"
STATE_LAUNCHING = "launching"
STATE_LAUNCHED = "launched"


@dataclass(frozen=True)
class AircraftFrame:
    aircraft_id: str
    state: str
    x: float | None
    y: float | None
    heading_deg: float | None
    slot_id: str | None
    runway_id: str | None
    task: str | None = None
    recovery_slot_id: str | None = None
    launch_slot_id: str | None = None
    wings: str = "folded"


@dataclass(frozen=True)
class Frame:
    time_min: float
    aircraft: dict[str, AircraftFrame]
    events: tuple[str, ...]
    min_separation_m: float | None

    def pose(self, aircraft_id: str) -> Pose | None:
        item = self.aircraft.get(aircraft_id)
        if item is None or item.x is None or item.y is None:
            return None
        return Pose(item.x, item.y, item.heading_deg or 0.0)


@dataclass
class _MovementTrack:
    movement: PlannedMovement
    distances: tuple[float, ...]
    length_m: float

    def pose_at(self, fraction: float) -> Pose:
        fraction = max(0.0, min(1.0, fraction))
        distance = fraction * self.length_m
        distances = self.distances
        poses = self.movement.poses
        if len(poses) == 1:
            return poses[0]
        low, high = 0, len(distances) - 1
        while low < high:
            middle = (low + high) // 2
            if distances[middle] < distance:
                low = middle + 1
            else:
                high = middle
        index = max(1, low)
        left_d = distances[index - 1]
        right_d = distances[index]
        span = right_d - left_d
        ratio = 0.0 if span <= 1e-12 else (distance - left_d) / span
        left = poses[index - 1]
        right = poses[index]
        heading = _interpolate_heading(left.heading_deg, right.heading_deg, ratio)
        return Pose(
            left.x + (right.x - left.x) * ratio,
            left.y + (right.y - left.y) * ratio,
            heading,
        )


@dataclass
class DeckSimulatorV2:
    plan: MissionPlan
    time_min: float = 0.0
    _tracks: dict[str, _MovementTrack] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.plan.scenario.dt_min <= 0.0:
            raise ValueError("scenario dt_min must be positive")
        for movement in self.plan.movements.values():
            self._tracks[f"{movement.kind}:{movement.aircraft_id}"] = _MovementTrack(
                movement=movement,
                distances=_cumulative_distances(movement.poses),
                length_m=movement.length_m,
            )

    @property
    def scenario(self) -> ScenarioV2:
        return self.plan.scenario

    @property
    def makespan_min(self) -> float:
        return self.plan.makespan_min

    def advance(self, dt_min: float | None = None) -> Frame:
        step = self.scenario.dt_min if dt_min is None else float(dt_min)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("dt_min must be positive and finite")
        start = self.time_min
        self.time_min += step
        return self._frame(self.time_min, window=(start, self.time_min))

    def next_poses(self, dt_min: float | None = None) -> Frame:
        step = self.scenario.dt_min if dt_min is None else float(dt_min)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("dt_min must be positive and finite")
        return self._frame(self.time_min + step, window=(self.time_min, self.time_min + step))

    def frame_at(self, time_min: float) -> Frame:
        if not math.isfinite(time_min) or time_min < 0.0:
            raise ValueError("time_min must be non-negative and finite")
        return self._frame(time_min, window=None)

    def _frame(self, time_min: float, window: tuple[float, float] | None) -> Frame:
        aircraft: dict[str, AircraftFrame] = {}
        events: list[str] = []
        for definition in self.scenario.fleet:
            row = self.plan.schedule.schedules[definition.id]
            frame, aircraft_events = self._aircraft_frame(definition.id, row, time_min)
            aircraft[definition.id] = frame
            if window is not None:
                lower, upper = window
                for event_time, label in aircraft_events:
                    if lower + 1e-12 < event_time <= upper + 1e-12:
                        events.append(f"{label}:{definition.id}")
        for occupant in self.scenario.deck_aircraft:
            slot = self.scenario.slot_by_id[occupant.slot_id]
            aircraft[occupant.id] = AircraftFrame(
                aircraft_id=occupant.id,
                state=STATE_PARKED,
                x=slot.pose.x,
                y=slot.pose.y,
                heading_deg=slot.pose.heading_deg,
                slot_id=occupant.slot_id,
                runway_id=None,
                task=None,
                recovery_slot_id=occupant.slot_id,
                launch_slot_id=None,
                wings=occupant.wings,
            )
        return Frame(
            time_min=time_min,
            aircraft=aircraft,
            events=tuple(events),
            min_separation_m=self._min_separation(aircraft),
        )

    def _aircraft_frame(self, aircraft_id: str, row, time_min: float) -> tuple[AircraftFrame, list[tuple[float, str]]]:
        definition = self.scenario.aircraft_by_id[aircraft_id]
        recovery_slot = self.scenario.slot_by_id[row.slot_id]
        launch_slot = (
            self.scenario.slot_by_id[row.launch_slot_id]
            if row.launch_slot_id is not None
            else recovery_slot
        )
        runway = next((item for item in self.scenario.runways if item.id == row.runway_id), None)
        events = [(row.recovery_start_min, "recovery_start"), (row.recovery_end_min, "parked")]
        has_relocation = (
            definition.launch_required
            and row.relocation_start_min is not None
            and row.relocation_end_min is not None
        )
        if has_relocation:
            events.extend(
                [
                    (row.relocation_start_min, "relocation_start"),
                    (row.relocation_end_min, "relocation_end"),
                ]
            )
        if definition.launch_required:
            assert row.launch_move_start_min is not None
            assert row.launch_move_end_min is not None
            assert row.launch_start_min is not None
            assert row.launch_end_min is not None
            events.extend(
                [
                    (row.launch_move_start_min, "launch_taxi"),
                    (row.launch_move_end_min, "runway"),
                    (row.launch_start_min, "launch"),
                    (row.launch_end_min, "launched"),
                ]
            )

        def frame(state: str, pose=None, slot=recovery_slot, task=None) -> AircraftFrame:
            return AircraftFrame(
                aircraft_id=aircraft_id,
                state=state,
                x=None if pose is None else pose.x,
                y=None if pose is None else pose.y,
                heading_deg=None if pose is None else pose.heading_deg,
                slot_id=slot.id,
                runway_id=row.runway_id,
                task=task,
                recovery_slot_id=row.slot_id,
                launch_slot_id=row.launch_slot_id,
            )

        if time_min < row.recovery_start_min:
            return frame(STATE_OFF_DECK), events
        if time_min < row.recovery_end_min:
            track = self._tracks[f"recovery:{aircraft_id}"]
            fraction = _fraction(time_min, row.recovery_start_min, row.recovery_end_min)
            return frame(STATE_RECOVERING, track.pose_at(fraction), recovery_slot), events
        if has_relocation and time_min < row.relocation_start_min:
            state, task = _parked_state(self.scenario, definition, row, time_min)
            return frame(state, recovery_slot.pose, recovery_slot, task), events
        if has_relocation and time_min < row.relocation_end_min:
            track = self._tracks[f"relocate:{aircraft_id}"]
            fraction = _fraction(time_min, row.relocation_start_min, row.relocation_end_min)
            return frame(STATE_RELOCATING, track.pose_at(fraction), recovery_slot), events
        if not definition.launch_required or row.launch_move_start_min is None:
            if has_relocation:
                return frame(STATE_PARKED, launch_slot.pose, launch_slot), events
            state, task = _parked_state(self.scenario, definition, row, time_min)
            return frame(state, recovery_slot.pose, recovery_slot, task), events
        if time_min < row.launch_move_start_min:
            if has_relocation:
                return frame(STATE_PARKED, launch_slot.pose, launch_slot), events
            state, task = _parked_state(self.scenario, definition, row, time_min)
            return frame(state, recovery_slot.pose, recovery_slot, task), events
        if time_min < row.launch_move_end_min:
            track = self._tracks[f"launch:{aircraft_id}"]
            fraction = _fraction(time_min, row.launch_move_start_min, row.launch_move_end_min)
            return frame(STATE_LAUNCH_TAXI, track.pose_at(fraction), launch_slot), events
        if time_min < row.launch_start_min:
            pose = runway.entry_pose if runway is not None else launch_slot.pose
            return frame(STATE_RUNWAY, pose, launch_slot), events
        if time_min < row.launch_end_min:
            track = self.plan.takeoff_tracks.get(aircraft_id)
            if track and runway is not None:
                duration = row.launch_end_min - row.launch_start_min
                roll_fraction = self.plan.takeoff_roll_fraction.get(
                    aircraft_id, 1.0
                )
                roll_end = row.launch_start_min + duration * roll_fraction
                if time_min < roll_end:
                    fraction = (
                        0.0
                        if roll_end - row.launch_start_min <= 1e-12
                        else (time_min - row.launch_start_min)
                        / (roll_end - row.launch_start_min)
                        * roll_fraction
                    )
                    return frame(
                        STATE_TAKEOFF_ROLL, _track_pose(track, fraction), launch_slot
                    ), events
                fraction = (
                    1.0
                    if row.launch_end_min - roll_end <= 1e-12
                    else roll_fraction
                    + (time_min - roll_end)
                    / (row.launch_end_min - roll_end)
                    * (1.0 - roll_fraction)
                )
                return frame(
                    STATE_CLIMB_OUT, _track_pose(track, fraction), launch_slot
                ), events
            return frame(STATE_LAUNCHING, None, launch_slot), events
        return frame(STATE_LAUNCHED, None, launch_slot), events

    def _min_separation(self, aircraft: dict[str, AircraftFrame]) -> float | None:
        """Smallest silhouette-to-silhouette gap in this frame.

        Polylines are checked with the real folded silhouette, so a value below
        ``scenario.clearance_m`` is a violation and 0 means overlap.
        """

        footprints = []
        for aircraft_id, frame in aircraft.items():
            if frame.x is None or frame.y is None:
                continue
            pose = Pose(frame.x, frame.y, frame.heading_deg or 0.0)
            type_name = self.scenario.type_name_for(aircraft_id)
            footprints.append(
                aircraft_polygon(
                    self.scenario.aircraft_types[type_name],
                    pose,
                    form=collision_form_for_state(
                        frame.state,
                        self.scenario.collision_wings,
                        wings=frame.wings,
                    ),
                )
            )
        if len(footprints) < 2:
            return None
        best = math.inf
        for index, left in enumerate(footprints):
            for right in footprints[index + 1 :]:
                best = min(best, left.distance(right))
        return 0.0 if best is math.inf else best


def _parked_state(
    scenario: ScenarioV2,
    definition,
    row,
    time_min: float,
) -> tuple[str, str | None]:
    for task, start in row.task_starts.items():
        end = row.task_ends[task]
        if start - 1e-9 <= time_min < end - 1e-9:
            return STATE_SUPPORT, task
    return STATE_PARKED, None


def _fraction(time_min: float, start: float, end: float) -> float:
    span = end - start
    if span <= 1e-12:
        return 1.0
    return max(0.0, min(1.0, (time_min - start) / span))


def _cumulative_distances(poses: tuple[Pose, ...]) -> tuple[float, ...]:
    distances = [0.0]
    total = 0.0
    for left, right in zip(poses, poses[1:]):
        total += math.hypot(right.x - left.x, right.y - left.y)
        distances.append(total)
    return tuple(distances)


def _track_pose(poses, fraction: float) -> Pose:
    fraction = max(0.0, min(1.0, fraction))
    if len(poses) == 1:
        return poses[0]
    position = fraction * (len(poses) - 1)
    index = min(int(position), len(poses) - 2)
    ratio = position - index
    left = poses[index]
    right = poses[index + 1]
    return Pose(
        left.x + (right.x - left.x) * ratio,
        left.y + (right.y - left.y) * ratio,
        _interpolate_heading(left.heading_deg, right.heading_deg, ratio),
    )


def _interpolate_heading(left: float, right: float, ratio: float) -> float:
    delta = (right - left + 180.0) % 360.0 - 180.0
    return (left + delta * ratio) % 360.0
