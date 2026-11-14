"""Time-parameterised movement scheduling for the V2 launch phase.

The serial replay lane let only one aircraft move at a time.  The requirement
allows two or three aircraft to taxi at the same time, provided every pair is
clear at the same instant.  This module contains the shared machinery:

* ``MoveTrack``: constant-speed interpolation of one planned path;
* ``AircraftState``: the four state intervals of a two-phase aircraft
  (recovery, relocation, taxi, takeoff) and its static waiting poses;
* ``ConcurrencyChecker``: interval sampling of silhouette (and tractor)
  distances, plus a concurrency cap, and an earliest-feasible-start search;
* ``validate_planned_movements``: the final check over a built plan, used by
  the mission validators and by the dense audit.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from deck_rl.domain import Pose
from shapely.geometry import Polygon

from .geometry import (
    aircraft_polygon,
    collision_form_for_movement,
    collision_form_for_state,
    tow_footprint,
)
from .path_network import build_takeoff_track
from .scenario import ScenarioV2

SCHEDULE_STEP_MIN = 0.05
RETRY_GAP_MIN = 0.05


def cumulative_distances(poses: tuple[Pose, ...]) -> tuple[float, ...]:
    distances = [0.0]
    total = 0.0
    for left, right in zip(poses, poses[1:]):
        total += math.hypot(right.x - left.x, right.y - left.y)
        distances.append(total)
    return tuple(distances)


def interpolate_heading(left: float, right: float, ratio: float) -> float:
    delta = (right - left + 180.0) % 360.0 - 180.0
    return (left + delta * ratio) % 360.0


@dataclass(frozen=True)
class MoveTrack:
    aircraft_id: str
    kind: str
    poses: tuple[Pose, ...]
    length_m: float
    start_min: float
    end_min: float
    _distances: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_distances", cumulative_distances(self.poses))

    @property
    def duration_min(self) -> float:
        return max(0.0, self.end_min - self.start_min)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [pose.x for pose in self.poses]
        ys = [pose.y for pose in self.poses]
        return min(xs), min(ys), max(xs), max(ys)

    def pose_at(self, time_min: float) -> Pose:
        if not self.poses:
            raise ValueError(f"{self.aircraft_id}: empty track")
        if len(self.poses) == 1 or self.duration_min <= 1e-12:
            return self.poses[-1] if time_min >= self.end_min else self.poses[0]
        fraction = (time_min - self.start_min) / self.duration_min
        fraction = max(0.0, min(1.0, fraction))
        distance = fraction * self.length_m
        distances = self._distances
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
        left = self.poses[index - 1]
        right = self.poses[index]
        return Pose(
            left.x + (right.x - left.x) * ratio,
            left.y + (right.y - left.y) * ratio,
            interpolate_heading(left.heading_deg, right.heading_deg, ratio),
        )


@dataclass
class AircraftState:
    aircraft_id: str
    recovery_end_min: float
    recovery_pose: Pose
    relocation_start_min: float = math.inf
    relocation_end_min: float = math.inf
    launch_pose: Pose | None = None
    launch_move_start_min: float = math.inf
    launch_move_end_min: float = math.inf
    takeoff_start_min: float = math.inf
    takeoff_end_min: float = math.inf
    runway_pose: Pose | None = None
    #: Roll + climb-out track of the chosen catapult.  The take-off sweeps a
    #: 200 m corridor, so it is a moving obstacle like any taxi move.
    takeoff_track: MoveTrack | None = None

    def at(self, time_min: float) -> tuple[Pose | None, str | None]:
        if time_min < self.recovery_end_min:
            return None, None
        if time_min < self.relocation_start_min:
            return self.recovery_pose, "static"
        if time_min < self.relocation_end_min:
            return None, "relocate"
        if self.launch_pose is None:
            return self.recovery_pose, "static"
        if time_min < self.launch_move_start_min:
            return self.launch_pose, "static"
        if time_min < self.launch_move_end_min:
            return None, "launch"
        if time_min < self.takeoff_start_min:
            return self.runway_pose, "static"
        if time_min < self.takeoff_end_min:
            if self.takeoff_track is None:
                return self.runway_pose, "static"
            return None, "takeoff"
        return None, None

    def static_form(self, time_min: float, collision_wings: str = "folded") -> str:
        """Folded while parked/support, unfolded while waiting at the runway."""

        if self.launch_pose is None or collision_wings != "unfolded":
            return "folded"
        if time_min < self.launch_move_start_min:
            return "folded"
        if time_min >= self.launch_move_end_min:
            return "unfolded"
        return "folded"

    def retry_after(self, time_min: float, kind: str, tracks) -> float:
        """When the blocking interval ends, so the candidate can retry."""

        if kind == "relocate":
            return self.relocation_end_min
        if kind == "launch":
            return self.launch_move_end_min
        if kind == "takeoff":
            return self.takeoff_end_min
        if time_min < self.relocation_start_min:
            return self.relocation_start_min
        if time_min < self.relocation_end_min:
            return self.relocation_end_min
        if time_min < self.launch_move_start_min:
            return self.launch_move_start_min
        if time_min < self.launch_move_end_min:
            return self.launch_move_end_min
        return self.takeoff_end_min


@dataclass(frozen=True)
class Conflict:
    distance_m: float | None
    time_min: float
    other: str | None
    other_kind: str | None
    retry_after_min: float | None
    concurrency: int
    #: True when one instant held more simultaneous moves than the cap.  Such a
    #: conflict has no partner or distance, so it needs its own flag to fail.
    over_limit: bool = False

    @property
    def ok(self) -> bool:
        return (
            self.other is None
            and self.distance_m is None
            and not self.over_limit
        )


class ConcurrencyChecker:
    def __init__(
        self,
        scenario: ScenarioV2,
        tracks: dict[tuple[str, str], MoveTrack],
        states: dict[str, AircraftState],
        *,
        limit: int,
        dt_min: float = SCHEDULE_STEP_MIN,
        clearance_m: float | None = None,
        launch_tracks: dict[str, MoveTrack] | None = None,
        deadline_monotonic: float | None = None,
    ) -> None:
        self.scenario = scenario
        self.tracks = tracks
        self.states = states
        #: Chosen launch taxi track per aircraft.  A launch slot can reach
        #: several catapults with different paths, so the track used by an
        #: aircraft is only fixed once its runway is picked.
        self.launch_tracks = launch_tracks or {
            aircraft_id: track
            for (kind, aircraft_id), track in tracks.items()
            if kind == "launch"
        }
        self.limit = max(1, int(limit))
        self.dt_min = max(1e-4, float(dt_min))
        self.clearance_m = (
            scenario.clearance_m if clearance_m is None else float(clearance_m)
        )
        self.peak = 0
        self.deadline_monotonic = deadline_monotonic

        self.collision_wings = scenario.collision_wings
        self._radius = {
            name: 0.5 * math.hypot(
                item.outline_length_m,
                max(item.outline_width_m, item.unfolded_outline_width_m),
            )
            + scenario.tow_collision_radius_m
            for name, item in scenario.aircraft_types.items()
        }
        self._max_radius = max(self._radius.values(), default=0.0)

    def _budget_expired(self) -> bool:
        return self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic

    def _budget_conflict(self, at: float) -> Conflict:
        # Exhausting a search budget is not a collision-free certificate.
        return Conflict(None, at, '__search_budget__', 'search_budget', math.inf, 0)

    def footprint(
        self,
        aircraft_id: str,
        pose: Pose,
        kind: str,
        *,
        form: str | None = None,
    ) -> Polygon:
        aircraft_type = self.scenario.aircraft_types[
            self.scenario.aircraft_by_id[aircraft_id].type_name
        ]
        if kind == "relocate":
            return tow_footprint(
                aircraft_type,
                pose,
                self.scenario.tow_collision_radius_m,
                self.scenario.tow_collision_shape,
                form="folded",
            )
        if form is None:
            form = collision_form_for_movement(kind, self.collision_wings)
        return aircraft_polygon(aircraft_type, pose, form=form)

    def _track_pose(self, aircraft_id: str, kind: str, time_min: float) -> Pose:
        state = self.states[aircraft_id]
        if kind == "relocate":
            start, end = state.relocation_start_min, state.relocation_end_min
            track = self.tracks[("relocate", aircraft_id)]
        elif kind == "takeoff":
            start, end = state.takeoff_start_min, state.takeoff_end_min
            track = state.takeoff_track
            if track is None:
                raise ValueError(f"{aircraft_id}: no take-off track")
        else:
            start, end = state.launch_move_start_min, state.launch_move_end_min
            track = self.launch_tracks[aircraft_id]
        if end - start <= 1e-12:
            return track.poses[-1]
        fraction = (time_min - start) / (end - start)
        return track.pose_at(track.start_min + fraction * track.duration_min)

    def set_launch_track(self, aircraft_id: str, track: MoveTrack) -> None:
        self.launch_tracks[aircraft_id] = track

    def check_candidate(
        self,
        aircraft_id: str,
        kind: str,
        start_min: float,
        end_min: float,
        *,
        track: MoveTrack | None = None,
    ) -> Conflict:
        if track is None:
            if kind == "takeoff":
                track = self.states[aircraft_id].takeoff_track
            elif kind == "relocate":
                track = self.tracks.get((kind, aircraft_id))
            else:
                track = self.launch_tracks.get(aircraft_id)
            if track is None:
                return Conflict(None, start_min, None, None, None, 0)
        type_name = self.scenario.aircraft_by_id[aircraft_id].type_name
        minx, miny, maxx, maxy = track.bounds
        margin = self._radius[type_name] + self.clearance_m + self._max_radius
        duration = max(1e-9, end_min - start_min)
        steps = max(1, int(math.ceil(duration / self.dt_min)))
        peak = 1
        for index in range(steps + 1):
            if self._budget_expired():
                return self._budget_conflict(start_min)
            time_min = start_min + min(duration, index * self.dt_min)
            fraction = (time_min - start_min) / duration
            pose = track.pose_at(track.start_min + fraction * track.duration_min)
            footprint = self.footprint(
                aircraft_id,
                pose,
                kind,
                form=collision_form_for_movement(kind, self.collision_wings),
            )
            active_moving = 1
            for other_id, state in self.states.items():
                if other_id == aircraft_id:
                    continue
                other_pose, other_kind = state.at(time_min)
                if other_pose is None and other_kind in {
                    "relocate",
                    "launch",
                    "takeoff",
                }:
                    other_pose = self._track_pose(other_id, other_kind, time_min)
                if other_pose is None:
                    continue
                if other_kind in {"relocate", "launch"}:
                    active_moving += 1
                if not (
                    minx - margin <= other_pose.x <= maxx + margin
                    and miny - margin <= other_pose.y <= maxy + margin
                ):
                    continue
                other_form = (
                    collision_form_for_movement(
                        other_kind, self.collision_wings
                    )
                    if other_kind in {"relocate", "launch", "takeoff"}
                    else state.static_form(time_min, self.collision_wings)
                )
                other_footprint = self.footprint(
                    other_id,
                    other_pose,
                    other_kind or "static",
                    form=other_form,
                )
                distance = footprint.distance(other_footprint)
                if distance < self.clearance_m - 1e-6:
                    retry = state.retry_after(
                        time_min, other_kind or "static", self.tracks
                    )
                    return Conflict(
                        distance_m=distance,
                        time_min=time_min,
                        other=other_id,
                        other_kind=other_kind,
                        retry_after_min=retry,
                        concurrency=active_moving,
                    )
            peak = max(peak, active_moving)
            if active_moving > self.limit:
                ends = []
                for other_id, state in self.states.items():
                    if other_id == aircraft_id:
                        continue
                    if state.relocation_start_min <= time_min < state.relocation_end_min:
                        ends.append(state.relocation_end_min)
                    elif state.launch_move_start_min <= time_min < state.launch_move_end_min:
                        ends.append(state.launch_move_end_min)
                return Conflict(
                    distance_m=None,
                    time_min=time_min,
                    other=None,
                    other_kind=None,
                    retry_after_min=min(ends) if ends else None,
                    concurrency=active_moving,
                    over_limit=True,
                )
        self.peak = max(self.peak, peak)
        return Conflict(None, start_min, None, None, None, peak)

    def check_static(
        self,
        aircraft_id: str,
        pose: Pose,
        start_min: float,
        end_min: float,
        *,
        form: str = "folded",
    ) -> Conflict:
        """Check a waiting aircraft against every other aircraft's state."""

        if end_min <= start_min + 1e-9:
            return Conflict(None, start_min, None, None, None, 0)
        footprint = self.footprint(aircraft_id, pose, "static", form=form)
        minx, miny, maxx, maxy = footprint.bounds
        margin = self.clearance_m + self._max_radius
        for time_min in _sample_times(start_min, end_min, self.dt_min):
            if self._budget_expired():
                return self._budget_conflict(time_min)
            for other_id, state in self.states.items():
                if other_id == aircraft_id:
                    continue
                other_pose, other_kind = state.at(time_min)
                if other_pose is None and other_kind in {"relocate", "launch", "takeoff"}:
                    other_pose = self._track_pose(other_id, other_kind, time_min)
                if other_pose is None:
                    continue
                if not (
                    minx - margin <= other_pose.x <= maxx + margin
                    and miny - margin <= other_pose.y <= maxy + margin
                ):
                    continue
                other_form = (
                    collision_form_for_movement(
                        other_kind, self.collision_wings
                    )
                    if other_kind in {"relocate", "launch", "takeoff"}
                    else state.static_form(time_min, self.collision_wings)
                )
                other_footprint = self.footprint(
                    other_id,
                    other_pose,
                    other_kind or "static",
                    form=other_form,
                )
                distance = footprint.distance(other_footprint)
                if distance < self.clearance_m - 1e-6:
                    return Conflict(
                        distance_m=distance,
                        time_min=time_min,
                        other=other_id,
                        other_kind=other_kind,
                        retry_after_min=state.retry_after(
                            time_min, other_kind or "static", self.tracks
                        ),
                        concurrency=0,
                    )
        return Conflict(None, start_min, None, None, None, 0)

    def earliest_start(
        self,
        aircraft_id: str,
        kind: str,
        earliest_min: float,
        *,
        horizon_min: float | None = None,
        track: MoveTrack | None = None,
    ) -> float | None:
        if track is None:
            if kind == "takeoff":
                track = self.states[aircraft_id].takeoff_track
            elif kind == "relocate":
                track = self.tracks.get((kind, aircraft_id))
            else:
                track = self.launch_tracks.get(aircraft_id)
        if track is None:
            return None
        duration = track.duration_min
        horizon = self.scenario.max_time_min if horizon_min is None else horizon_min
        start = max(0.0, earliest_min)
        while start <= horizon:
            if self._budget_expired():
                return None
            conflict = self.check_candidate(
                aircraft_id, kind, start, start + duration, track=track
            )
            if conflict.ok:
                return start
            if conflict.distance_m is not None and conflict.retry_after_min is not None:
                start = max(start + 1e-3, conflict.retry_after_min + RETRY_GAP_MIN)
            elif conflict.retry_after_min is not None and math.isfinite(
                conflict.retry_after_min
            ):
                start = max(start + self.dt_min, conflict.retry_after_min + RETRY_GAP_MIN)
            else:
                start += self.dt_min
        return None


def _sample_times(start_min: float, end_min: float, step: float):
    count = max(1, int(math.ceil((end_min - start_min) / step)))
    for index in range(count + 1):
        yield start_min + min(end_min - start_min, index * step)


@dataclass
class LaunchSchedule:
    relocation_start: dict[str, float]
    relocation_end: dict[str, float]
    launch_move_start: dict[str, float]
    launch_move_end: dict[str, float]
    launch_start: dict[str, float]
    launch_end: dict[str, float]
    concurrency_peak: int
    notes: tuple[str, ...] = ()
    runway_id: dict[str, str] = field(default_factory=dict)


def schedule_launch_phase(
    scenario: ScenarioV2,
    *,
    order: list[str],
    recovery_end: dict[str, float],
    support_end: dict[str, float],
    recovery_slot_id: dict[str, str],
    launch_slot_id: dict[str, str],
    launch_bank: dict[str, dict[str, MoveTrack]],
    runway_poses: dict[str, dict[str, Pose]],
    tracks: dict[tuple[str, str], MoveTrack],
    row_ready: dict[str, float],
    barrier_min: float,
    gate_min: float,
    limit: int,
    runway_free: dict[str, float] | None = None,
    takeoff_release_min: dict[str, float] | None = None,
    wall_time_limit_seconds: float = 10.0,
) -> LaunchSchedule | None:
    """Greedy concurrency-limited schedule for relocation and launch taxi.

    ``order`` is a candidate priority, not a physical-access constraint.
    ``row_ready`` is accepted for older callers but deliberately ignored:
    row names and near/far indexes cannot establish geometric reachability.
    Every candidate start is checked against the current state of every
    aircraft at the same instant, including tractor envelopes and static
    waiting aircraft.  ``launch_bank`` holds the taxi track per reachable
    catapult, so each aircraft is assigned the catapult whose queue lets it
    take off soonest; every catapult is an independent waiting position with
    its own occupancy clock.  If no start is found before the scenario horizon
    the function returns ``None`` and the caller falls back to the serial lane.
    """

    deadline = time.monotonic() + max(0.0, wall_time_limit_seconds)
    runway_takeoff = {
        runway.id: runway.launch_duration_min for runway in scenario.runways
    }
    # The take-off sweep is a moving obstacle: the 200 m roll/climb corridor
    # must clear every parked or taxiing aircraft at the same instant.
    takeoff_tracks: dict[str, dict[str, MoveTrack]] = {}
    for aircraft_id, options in launch_bank.items():
        takeoff_tracks[aircraft_id] = {}
        for runway_id in options:
            runway = next(
                (item for item in scenario.runways if item.id == runway_id), None
            )
            if runway is None:
                continue
            poses, _roll_fraction = build_takeoff_track(runway)
            poses = tuple(poses)
            takeoff_tracks[aircraft_id][runway_id] = MoveTrack(
                aircraft_id,
                "takeoff",
                poses,
                cumulative_distances(poses)[-1],
                0.0,
                runway.launch_duration_min,
            )
    states = {
        aircraft.id: AircraftState(
            aircraft_id=aircraft.id,
            recovery_end_min=recovery_end[aircraft.id],
            recovery_pose=scenario.slot_by_id[
                recovery_slot_id[aircraft.id]
            ].pose,
        )
        for aircraft in scenario.fleet
    }
    for aircraft_id, slot_id in launch_slot_id.items():
        states[aircraft_id].launch_pose = scenario.slot_by_id[slot_id].pose
    primary_tracks = {
        aircraft_id: min(
            options.items(), key=lambda item: (item[1].duration_min, item[0])
        )[1]
        for aircraft_id, options in launch_bank.items()
        if options
    }
    checker = ConcurrencyChecker(
        scenario, tracks, states, limit=limit, launch_tracks=primary_tracks,
        deadline_monotonic=deadline,
    )
    slot_free = {slot.id: 0.0 for slot in scenario.slots}
    runway_free_time = dict(runway_free or {})
    takeoff_release_min = takeoff_release_min or {}
    relocation_start: dict[str, float] = {}
    relocation_end: dict[str, float] = {}
    launch_move_start: dict[str, float] = {}
    launch_move_end: dict[str, float] = {}
    launch_start: dict[str, float] = {}
    launch_end: dict[str, float] = {}
    runway_used: dict[str, str] = {}

    def plan_taxi(
        aircraft_id: str, taxi_earliest: float, relocation_end_min: float
    ) -> tuple[str, object]:
        """Best catapult/taxi window, or a retry instruction for the caller."""

        options = launch_bank[aircraft_id]
        poses = runway_poses[aircraft_id]
        target_slot = launch_slot_id[aircraft_id]
        release = takeoff_release_min.get(aircraft_id, 0.0)

        def estimate(runway_id: str) -> float:
            return (
                max(
                    taxi_earliest + options[runway_id].duration_min,
                    runway_free_time.get(runway_id, 0.0),
                    release,
                )
                + runway_takeoff.get(runway_id, 1.0)
            )

        # Cheap estimate first, then a precise check per catapult so the
        # chosen one is the one that actually completes soonest.
        ranked = sorted(options, key=lambda runway_id: (estimate(runway_id), runway_id))
        evaluated: list[
            tuple[float, float, str, MoveTrack, float, float]
        ] = []
        for index, runway_id in enumerate(ranked):
            track = options[runway_id]
            taxi_start = checker.earliest_start(
                aircraft_id, "launch", taxi_earliest, track=track
            )
            if taxi_start is None:
                continue
            taxi_end = taxi_start + track.duration_min
            takeoff_start = max(
                taxi_end,
                runway_free_time.get(runway_id, 0.0),
                release,
            )
            takeoff_end = takeoff_start + runway_takeoff.get(runway_id, 1.0)
            evaluated.append(
                (takeoff_end, taxi_start, runway_id, track, taxi_end, takeoff_start)
            )
            best_end = min(item[0] for item in evaluated)
            if index + 1 < len(ranked) and best_end <= estimate(ranked[index + 1]):
                break
        evaluated.sort(key=lambda item: (item[0], item[2]))
        next_taxi: float | None = None
        for (
            _takeoff_end,
            taxi_start,
            runway_id,
            track,
            taxi_end,
            takeoff_start,
        ) in evaluated:
            slot_wait = checker.check_static(
                aircraft_id,
                scenario.slot_by_id[target_slot].pose,
                relocation_end_min,
                taxi_start,
                form="folded",
            )
            if not slot_wait.ok:
                retry = slot_wait.retry_after_min
                advance = taxi_start if retry is None else retry
                if not math.isfinite(advance):
                    return "fail", None
                return "relocate", advance
            runway_wait = checker.check_static(
                aircraft_id,
                poses[runway_id],
                taxi_end,
                takeoff_start,
                form=collision_form_for_state(
                    "runway", checker.collision_wings
                ),
            )
            if not runway_wait.ok:
                retry = runway_wait.retry_after_min
                if retry is None or not math.isfinite(retry):
                    continue
                wait_until = retry + RETRY_GAP_MIN
                next_taxi = (
                    wait_until
                    if next_taxi is None
                    else min(next_taxi, wait_until)
                )
                continue
            takeoff_track = takeoff_tracks.get(aircraft_id, {}).get(runway_id)
            takeoff_conflict = (
                checker.check_candidate(
                    aircraft_id,
                    "takeoff",
                    takeoff_start,
                    takeoff_start + runway_takeoff.get(runway_id, 1.0),
                    track=takeoff_track,
                )
                if takeoff_track is not None
                else Conflict(None, takeoff_start, None, None, None, 0)
            )
            if not takeoff_conflict.ok:
                retry = takeoff_conflict.retry_after_min
                if retry is None or not math.isfinite(retry):
                    continue
                wait_until = retry + RETRY_GAP_MIN
                next_taxi = (
                    wait_until
                    if next_taxi is None
                    else min(next_taxi, wait_until)
                )
                continue
            return (
                "ok",
                (
                    runway_id,
                    track,
                    taxi_start,
                    taxi_end,
                    takeoff_start,
                    takeoff_start
                    + runway_takeoff.get(runway_id, 1.0),
                ),
            )
        if next_taxi is not None:
            return "taxi", max(taxi_earliest, next_taxi)
        return "fail", None

    def try_schedule(aircraft_id: str) -> bool:
        """Schedule one aircraft, or report that a retry round is needed."""

        relocate_track = tracks[("relocate", aircraft_id)]
        relocation_earliest = max(
            support_end[aircraft_id],
            gate_min,
            slot_free.get(launch_slot_id[aircraft_id], 0.0),
        )
        for _relocation_attempt in range(200):
            if checker._budget_expired():
                return False
            start = checker.earliest_start(
                aircraft_id, "relocate", relocation_earliest
            )
            if start is None:
                return False
            end = start + relocate_track.duration_min
            taxi_earliest = max(end, barrier_min)
            for _taxi_attempt in range(400):
                status, payload = plan_taxi(aircraft_id, taxi_earliest, end)
                if status == "ok":
                    break
                if status == "fail":
                    return False
                if status == "taxi":
                    taxi_earliest = float(payload)
                    continue
                relocation_earliest = max(
                    relocation_earliest + RETRY_GAP_MIN,
                    float(payload) + RETRY_GAP_MIN,
                )
                break
            else:
                return False
            if status != "ok":
                continue
            (
                runway_id,
                track,
                taxi_start,
                taxi_end,
                takeoff_start,
                takeoff_end,
            ) = payload
            checker.set_launch_track(aircraft_id, track)
            relocation_start[aircraft_id] = start
            relocation_end[aircraft_id] = end
            states[aircraft_id].relocation_start_min = start
            states[aircraft_id].relocation_end_min = end
            launch_move_start[aircraft_id] = taxi_start
            launch_move_end[aircraft_id] = taxi_end
            launch_start[aircraft_id] = takeoff_start
            launch_end[aircraft_id] = takeoff_end
            states[aircraft_id].launch_move_start_min = taxi_start
            states[aircraft_id].launch_move_end_min = taxi_end
            states[aircraft_id].takeoff_start_min = takeoff_start
            states[aircraft_id].takeoff_end_min = takeoff_end
            states[aircraft_id].takeoff_track = takeoff_tracks.get(
                aircraft_id, {}
            ).get(runway_id)
            states[aircraft_id].runway_pose = runway_poses[aircraft_id][runway_id]
            runway_used[aircraft_id] = runway_id
            slot_free[launch_slot_id[aircraft_id]] = taxi_start
            runway_free_time[runway_id] = takeoff_end
            return True
        return False

    # Aircraft that cannot be placed yet (a catapult corridor still crosses a
    # parked aircraft) are retried after the others have moved, so a blocked
    # head no longer aborts the whole concurrent lane.
    queue = list(order)
    for _round in range(len(order) + 2):
        deferred: list[str] = []
        for aircraft_id in queue:
            if not try_schedule(aircraft_id):
                deferred.append(aircraft_id)
        if not deferred:
            break
        if len(deferred) == len(queue):
            return None
        queue = deferred
    else:
        return None
    if len(runway_used) != len(order):
        return None

    return LaunchSchedule(
        relocation_start=relocation_start,
        relocation_end=relocation_end,
        launch_move_start=launch_move_start,
        launch_move_end=launch_move_end,
        launch_start=launch_start,
        launch_end=launch_end,
        concurrency_peak=checker.peak,
        notes=(
            f"concurrent launch phase, limit {limit}",
            f"independent catapult queues, {len(set(runway_used.values()))} used",
        ),
        runway_id=runway_used,
    )


def validate_planned_movements(
    scenario: ScenarioV2,
    movements: dict,
    *,
    dt_min: float = SCHEDULE_STEP_MIN,
) -> tuple[list[str], list[dict]]:
    """Time-parameterised check of all overlapping movement pairs."""

    issues: list[str] = []
    checks: list[dict] = []
    items = list(movements.values())
    for index, left in enumerate(items):
        for right in items[index + 1 :]:
            if left.aircraft_id == right.aircraft_id:
                continue
            start = max(left.start_min, right.start_min)
            end = min(left.end_min, right.end_min)
            if end <= start + 1e-9:
                continue
            left_track = MoveTrack(
                left.aircraft_id,
                left.kind,
                left.poses,
                left.length_m,
                left.start_min,
                left.end_min,
            )
            right_track = MoveTrack(
                right.aircraft_id,
                right.kind,
                right.poses,
                right.length_m,
                right.start_min,
                right.end_min,
            )
            best = (math.inf, start)
            for time_min in _sample_times(start, end, dt_min):
                left_pose = left_track.pose_at(time_min)
                right_pose = right_track.pose_at(time_min)
                left_fp = _footprint(scenario, left.aircraft_id, left.kind, left_pose)
                right_fp = _footprint(
                    scenario, right.aircraft_id, right.kind, right_pose
                )
                distance = left_fp.distance(right_fp)
                if distance < best[0]:
                    best = (distance, time_min)
            checks.append(
                {
                    "left": f"{left.kind}:{left.aircraft_id}",
                    "right": f"{right.kind}:{right.aircraft_id}",
                    "overlap_start_min": round(start, 4),
                    "overlap_end_min": round(end, 4),
                    "min_distance_m": round(best[0], 6),
                    "min_time_min": round(best[1], 4),
                }
            )
            if best[0] < scenario.clearance_m - 1e-6:
                issues.append(
                    f"movement overlap {left.kind}:{left.aircraft_id} vs "
                    f"{right.kind}:{right.aircraft_id}: {best[0]:.3f} m "
                    f"at {best[1]:.2f} min < {scenario.clearance_m:g} m"
                )
    return issues, checks


def _footprint(
    scenario: ScenarioV2,
    aircraft_id: str,
    kind: str,
    pose: Pose,
) -> Polygon:
    aircraft_type = scenario.aircraft_types[
        scenario.aircraft_by_id[aircraft_id].type_name
    ]
    if kind == "relocate":
        return tow_footprint(
            aircraft_type,
            pose,
            scenario.tow_collision_radius_m,
            scenario.tow_collision_shape,
            form="folded",
        )
    return aircraft_polygon(
        aircraft_type,
        pose,
        form=collision_form_for_movement(kind, scenario.collision_wings),
    )
