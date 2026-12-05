"""Fixed-step replay and single-step API for the V2 plan.

The event plan remains authoritative.  ``advance(dt)`` and ``next_poses(dt)``
sample the same collision-checked trajectories at an arbitrary fixed step; they
do not run a second, independent simulation clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import cached_property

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
    wing_progress: float | None = None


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

    @cached_property
    def final_pose(self) -> Pose:
        # Preserve interpolation at repeated terminal distances and zero-length tracks.
        return self.pose_at(1.)

    def pose_at(self, fraction: float) -> Pose:
        fraction = max(0.0, min(1.0, fraction))
        distances = self.distances
        # Interpolate on the sampled polyline itself. Its chord sum may be a
        # little shorter than the analytic curve length used for travel time;
        # using that analytic length here extrapolates past the final pose.
        distance = fraction * (distances[-1] if distances else 0.0)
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
    _batch_tracks: dict[int, _MovementTrack] = field(init=False, default_factory=dict)
    _batch_movements: dict[str, list[PlannedMovement]] = field(init=False, default_factory=dict)
    _document_tracks: dict[int, object] = field(init=False, default_factory=dict)
    _document_mobile_tracks: dict[int, object] = field(init=False, default_factory=dict)
    _document_takeoff_tracks: dict[str, object] = field(init=False, default_factory=dict)
    _landing_times: dict[str, tuple[float,float]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.plan.scenario.dt_min <= 0.0:
            raise ValueError("scenario dt_min must be positive")
        for aid, packet in self.plan.batch_context.get('takeoff_dynamics_traces', {}).items():
            from .custom_replay import DocumentPoseTrack
            self._document_takeoff_tracks[aid] = DocumentPoseTrack.from_packet(packet)
        for item in self.plan.mobile_tracks:
            if item.get('dynamics_trace') is not None:
                from .custom_replay import DocumentPoseTrack
                self._document_mobile_tracks[id(item)] = DocumentPoseTrack.from_packet(item['dynamics_trace'])
        for movement in self.plan.movements.values():
            if movement.dynamics_trace is not None:
                from .custom_replay import DocumentPoseTrack
                self._document_tracks[id(movement)] = DocumentPoseTrack.from_packet(movement.dynamics_trace)
            track = _MovementTrack(
                movement=movement,
                distances=_cumulative_distances(movement.poses),
                length_m=movement.length_m,
            )
            self._tracks[f"{movement.kind}:{movement.aircraft_id}"] = track
            self._batch_tracks[id(movement)] = track
            self._batch_movements.setdefault(movement.aircraft_id, []).append(movement)
            if movement.kind=='recovery':
                from .landing_route import movement_times
                times=movement_times(self.scenario,movement)
                if times is not None:self._landing_times[movement.aircraft_id]=times
        for moves in self._batch_movements.values():
            moves.sort(key=lambda move: move.start_min)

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

    def frame_at(self, time_min: float, *, include_min_separation: bool = True) -> Frame:
        """Replay one time; display-only callers may omit the unused pairwise gap."""
        if not math.isfinite(time_min) or time_min < 0.0:
            raise ValueError("time_min must be non-negative and finite")
        return self._frame(time_min, window=None, include_min_separation=include_min_separation)

    def _frame(self, time_min: float, window: tuple[float, float] | None,
               *, include_min_separation: bool = True) -> Frame:
        aircraft: dict[str, AircraftFrame] = {}
        events: list[str] = []
        for definition in self.scenario.fleet:
            if self.plan.diagnostic_only:
                aircraft[definition.id] = self._diagnostic_frame(definition.id, min(time_min, self.plan.makespan_min))
                continue
            if self.plan.batch_context:
                frame, aircraft_events = self._batch_aircraft_frame(definition.id, time_min)
                aircraft[definition.id] = frame
                if window is not None:
                    lower, upper = window
                    events.extend(f'{label}:{definition.id}' for event_time,label in aircraft_events
                                  if lower + 1e-12 < event_time <= upper + 1e-12)
                continue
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
            min_separation_m=self._min_separation(aircraft) if include_min_separation else None,
        )

    def _batch_aircraft_frame(self, aid, time_min):
        row = self.plan.schedule.schedules.get(aid)
        context = self.plan.batch_context
        initial = context.get('initial_wings', {})
        wings = initial.get(aid, 'unfolded') if isinstance(initial, dict) else initial
        wing_progress = None
        active_wing = None
        events = []
        for task in sorted((w for w in self.plan.wing_tasks if w.aircraft_id == aid), key=lambda w:w.start_min):
            events.extend(((task.start_min, 'wing_'+task.operation+'_start'),(task.end_min,'wing_'+task.operation+'_end')))
            if time_min >= task.end_min:
                wings = task.to_form
            elif time_min >= task.start_min:
                wings = 'transition'
                wing_progress = _fraction(time_min, task.start_min, task.end_min)
                active_wing = task
                break
        moves = self._batch_movements.get(aid, ())
        initial_slots = context.get('initial_slots', {})
        initial_slot_id = (initial_slots.get(aid)
                           if isinstance(initial_slots, dict) else None)
        pose, state, slot_id, job = None, STATE_OFF_DECK, None, None
        parked_slot = None
        if initial_slot_id and not any(move.kind == 'recovery' for move in moves):
            initial_slot = self.scenario.slot_by_id.get(initial_slot_id)
            if initial_slot is not None:
                pose = initial_slot.pose
                heading = (self.scenario.metadata.get('initial_heading_deg') or {}).get(aid)
                if heading is not None:
                    pose = replace(pose, heading_deg=float(heading))
                state = STATE_PARKED
                slot_id = parked_slot = initial_slot_id
        for move in moves:
            events.extend(((move.start_min,move.kind+'_start'),(move.end_min,move.kind+'_end')))
            if time_min < move.start_min:
                break
            track = self._batch_tracks[id(move)]
            if id(move) in self._document_tracks:
                pose = self._document_tracks[id(move)].pose_at_seconds((time_min-move.start_min)*60.)
            elif time_min >= move.end_min:
                pose = track.final_pose
            else:
                pose = track.pose_at(_fraction(time_min,move.start_min,move.end_min))
            if time_min < move.end_min:
                state = STATE_RELOCATING if move.motion_model in {'tow_reversible','document_articulated_tow'} else (
                    STATE_RECOVERING if move.kind in {'arrival','arrival_taxi','recovery'} else STATE_LAUNCH_TAXI)
                if move.kind=='recovery' and aid in self._landing_times:
                    admitted,landed=self._landing_times[aid]
                    if time_min<admitted:state='landing_approach'
                    elif time_min<landed:state='landing_roll'
                wings = move.wing_form or wings
                break
            state = STATE_PARKED
            if move.node_ids and move.node_ids[-1].startswith('slot:'):
                parked_slot = move.node_ids[-1].removeprefix('slot:')
        if row is not None:
            slot_id = row.slot_id
            if context.get('static_schedule_v1'):
                slot_id = parked_slot or slot_id
            if context.get('support_task_sites'):
                from .batch_visits import HOP
                from .path_network import slot_node
                by_node = {slot_node(slot.id): slot.id for slot in self.scenario.slots}
                for move in moves:
                    if move.kind == HOP and move.node_ids and time_min >= move.end_min:
                        slot_id = by_node.get(move.node_ids[-1], slot_id)
            if (row.launch_start_min is not None and row.launch_end_min is not None
                    and time_min >= row.launch_start_min):
                if time_min >= row.launch_end_min:
                    pose, state = None, STATE_LAUNCHED
                else:
                    track = self.plan.takeoff_tracks.get(aid)
                    if track:
                        part = _fraction(time_min,row.launch_start_min,row.launch_end_min)
                        pose = (self._document_takeoff_tracks[aid].pose_at_seconds((time_min-row.launch_start_min)*60.)
                                if aid in self._document_takeoff_tracks else _track_pose(track,part))
                        state = STATE_TAKEOFF_ROLL if part < self.plan.takeoff_roll_fraction.get(aid,.5) else STATE_CLIMB_OUT
                    else:
                        state = STATE_LAUNCHING
                    wings = 'unfolded'
                slot_id = row.launch_slot_id or row.slot_id
            elif state == STATE_PARKED:
                if active_wing is not None:
                    state = 'folding' if active_wing.operation == 'fold' else 'unfolding'
                    job = 'wing_'+active_wing.operation
                else:
                    state, job = _parked_state(self.scenario,self.scenario.aircraft_by_id[aid],row,time_min)
            if row.relocation_end_min is not None and time_min >= row.relocation_end_min:
                slot_id = row.launch_slot_id or row.slot_id
            staged = context.get('staged_flow', {}).get('aircraft', {}).get(aid)
            if staged:
                slot_id = staged['recovery_slot_id']
                if time_min >= staged['support_move_end_min']:
                    slot_id = staged['support_slot_id']
                if time_min >= staged['prelaunch_move_end_min']:
                    slot_id = staged['prelaunch_slot_id']
                if row.launch_move_end_min is not None and time_min >= row.launch_move_end_min:
                    slot_id = row.runway_id
        recovery_slot_id = (initial_slot_id or row.slot_id) if row else initial_slot_id
        staged_recovery = context.get('staged_flow', {}).get('aircraft', {}).get(
            aid, {}).get('recovery_slot_id')
        return AircraftFrame(aid,state,None if pose is None else pose.x,None if pose is None else pose.y,
            None if pose is None else pose.heading_deg,slot_id,None if row is None else row.runway_id,
            task=job,recovery_slot_id=staged_recovery or recovery_slot_id,
            launch_slot_id=None if row is None else row.launch_slot_id,wings=wings,wing_progress=wing_progress),events

    def _diagnostic_frame(self, aid, time_min):
        if self.plan.batch_context:
            return self._batch_aircraft_frame(aid,time_min)[0]
        row = self.plan.schedule.schedules.get(aid)
        if (row is not None and aid in self.plan.takeoff_tracks
                and f'recovery:{aid}' in self._tracks and f'launch:{aid}' in self._tracks
                and (row.relocation_start_min is None or f'relocate:{aid}' in self._tracks)):
            # A fully generated earlier packet can depart in a later-failed
            # rolling attempt; missing later packets still stay unplaced.
            return self._aircraft_frame(aid,row,time_min)[0]
        # Missing paths stay unplaced; a completed prefix holds its last pose.
        tracks = sorted((t for t in self._tracks.values() if t.movement.aircraft_id == aid),
                        key=lambda t: t.movement.start_min)
        pose, state, task, last_kind = None, STATE_OFF_DECK, None, None
        for track in tracks:
            move = track.movement
            if time_min < move.start_min:
                break
            pose = track.pose_at(_fraction(time_min, move.start_min, move.end_min))
            last_kind = move.kind
            state = {'recovery': STATE_RECOVERING, 'relocate': STATE_RELOCATING,
                     'launch': STATE_LAUNCH_TAXI}[move.kind] if time_min < move.end_min else STATE_PARKED
        row = self.plan.schedule.schedules.get(aid)
        if state == STATE_PARKED and last_kind == 'recovery' and row is not None:
            state, task = _parked_state(self.scenario, self.scenario.aircraft_by_id[aid], row, time_min)
        return AircraftFrame(aid, state, None if pose is None else pose.x,
            None if pose is None else pose.y, None if pose is None else pose.heading_deg,
            None, None, task=task)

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
