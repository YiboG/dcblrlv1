from __future__ import annotations

import heapq
import copy
import math
from dataclasses import asdict
from typing import Any

import numpy as np

from .config import ScenarioConfig
from .contracts import SCHEDULE_CONTRACT, SCHEDULE_SCHEMA_VERSION, scenario_fingerprint
from .curves import minimum_turn_radius_m
from .domain import (
    Action,
    ActionKind,
    AircraftRuntime,
    AircraftState,
    Event,
    EventKind,
    MovementReservation,
    Pose,
    ScheduleRecord,
    TimedPose,
    TaskRuntime,
    TaskState,
    TASK_ORDER,
)
from .geometry import (
    aircraft_polygon,
    distance,
    heading_between,
    normalize_angle_deg,
    path_turns_valid,
    polygon_contains_polygon,
    polygons_intersect,
)
from .geometry_shapely import ShapelyObstacleIndex, shapely_contains_polygon, shapely_intersects
from .planner import (
    CircularObstacle,
    MotionPlan,
    ReservationTable,
    _stationary_reservation,
)
from .planner_factory import build_motion_planner
from .rrt import CurveRRTMotionPlanner
from .interface import AircraftView, EnvironmentFrame, EnvState, ResourceView, StepResult, TaskView


class DeckOperationEnv:
    """Unified event-driven recovery/support/launch environment.

    Only valid actions are exposed. Geometry, resource capacity, precedence,
    one-stop support, movement, recovery, and launch barriers therefore act as
    hard masks rather than learned penalties.
    """

    # Match the independent cross-environment audit resolution.  The motion
    # planner still supplies the centre-line search, but an action is exposed
    # only after its complete padded aircraft envelope has passed this check.
    _MOVEMENT_ENVELOPE_SAMPLE_SPACING_M = 0.25

    def __init__(self, config: ScenarioConfig, *, seed: int = 0):
        """Create the deterministic planner and initialize one scenario episode."""

        self.config = config
        self.rng = np.random.default_rng(seed)
        self.planner = build_motion_planner(config, seed=seed)
        self.time_min = 0.0
        self.aircraft: dict[str, AircraftRuntime] = {}
        self.tasks: dict[tuple[str, str], TaskRuntime] = {}
        self.resources_in_use: dict[str, int] = {}
        self.events: list[Event] = []
        self.pending_arrivals: set[str] = set()
        self.site_occupants: dict[str, str] = {}
        self.reserved_sites: dict[str, str] = {}
        self.runway_available_at: dict[str, float] = {}
        self.active_movements: list[MovementReservation] = []
        self.reservation_table = ReservationTable()
        self.motion_planner_metrics: dict[str, int] = {}
        self.invalid_action_attempts = 0
        self.records: list[ScheduleRecord] = []
        self.event_sequence = 0
        self.done = False
        self.deadlocked = False
        self.deadlock_reason: str | None = None
        self.first_recovery_time_min = config.environment.recovery_start_time_min
        self.recovery_completed_at: float | None = None
        self._legal_action_cache: tuple[Action, ...] | None = None
        self._candidate_action_cache: tuple[Action, ...] | None = None
        self._integrated_mask: Any | None = None
        self._parking_viability_cache: dict[tuple[Any, ...], frozenset[str]] = {}
        self._movement_envelope_cache: dict[tuple[Any, ...], bool] = {}
        self._relocation_visited_sites: dict[str, set[str]] = {}
        self.reset()

    def reset(self, *, seed: int | None = None) -> EnvironmentFrame:
        """Restore the configured initial state and return its public frame.

        Reset owns all mutable runtime containers. The returned frame contains
        immutable views and can safely be retained by an agent after later steps.
        The scenario itself is fixed by ``ScenarioConfig``.  The optional seed
        resets any environment-local random stream without regenerating that
        configuration; callers that need a new scenario should use the scenario
        generator before constructing the environment.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            if isinstance(self.planner, CurveRRTMotionPlanner):
                self.planner.seed = seed
        self.time_min = 0.0
        self.aircraft = {}
        self.tasks = {}
        self.resources_in_use = {name: 0 for name in self.config.resources}
        self.events = []
        self.pending_arrivals = set()
        self.site_occupants = {}
        self.reserved_sites = {}
        self.runway_available_at = {name: 0.0 for name in self.config.runways}
        self.active_movements = []
        self.reservation_table = ReservationTable()
        self.motion_planner_metrics = {
            "motion_plan_calls": 0,
            "motion_plan_failures": 0,
            "hybrid_astar_expanded_nodes": 0,
            "swept_envelope_rejections": 0,
        }
        self.invalid_action_attempts = 0
        self.records = []
        self.event_sequence = 0
        self.done = False
        self.deadlocked = False
        self.deadlock_reason = None
        self.recovery_completed_at = None
        self._parking_viability_cache = {}
        self._movement_envelope_cache = {}
        self._relocation_visited_sites = {}
        self._invalidate_action_cache()

        for definition in self.config.aircraft:
            if definition.recovery_order is not None:
                runtime = AircraftRuntime(definition=definition, state=AircraftState.OFF_DECK)
                arrival = self.first_recovery_time_min + (definition.recovery_order - 1) * self.config.recovery_interval_min
                self._push_event(arrival, EventKind.RECOVERY_ARRIVAL, definition.id)
            else:
                if definition.initial_site:
                    site = self.config.sites[definition.initial_site]
                    pose, site_id = site.pose, site.id
                    self.site_occupants[site_id] = definition.id
                else:
                    pose, site_id = definition.initial_pose, None
                runtime = AircraftRuntime(
                    definition=definition,
                    state=AircraftState.PARKED,
                    pose=pose,
                    site_id=site_id,
                    recovered_at=0.0,
                )
            self.aircraft[definition.id] = runtime
            for task_type in definition.tasks:
                predecessors = tuple(
                    predecessor
                    for predecessor in self.config.support_task_precedence.get(task_type, ())
                    if predecessor in definition.tasks
                )
                self.tasks[(definition.id, task_type)] = TaskRuntime(
                    aircraft_id=definition.id,
                    task_type=task_type,
                    duration_min=self.config.task_duration_min(definition, task_type),
                    resource=self.config.task_resources[task_type],
                    predecessors=predecessors,
                )

        self._validate_initial_layout()
        self._process_events_at_current_time()
        self._refresh_terminal_state()
        self._mark_deadlock_if_stuck()
        return self.frame()

    def fork(self) -> "DeckOperationEnv":
        """Return an independent simulator copy for look-ahead search.

        Immutable configuration, planner geometry, action objects and historical
        records are shared. Runtime aircraft/tasks and mutable containers are
        copied. This is substantially cheaper than deep-copying the 194-site
        geometry at every search edge while preserving transition independence.
        """

        clone = copy.copy(self)
        clone.rng = np.random.default_rng()
        clone.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        clone.aircraft = copy.deepcopy(self.aircraft)
        clone.tasks = copy.deepcopy(self.tasks)
        clone.resources_in_use = dict(self.resources_in_use)
        clone.events = list(self.events)
        clone.pending_arrivals = set(self.pending_arrivals)
        clone.site_occupants = dict(self.site_occupants)
        clone.reserved_sites = dict(self.reserved_sites)
        clone.runway_available_at = dict(self.runway_available_at)
        clone.active_movements = list(self.active_movements)
        clone.reservation_table = self.reservation_table.copy()
        clone.motion_planner_metrics = dict(self.motion_planner_metrics)
        clone.invalid_action_attempts = self.invalid_action_attempts
        clone.records = list(self.records)
        clone._parking_viability_cache = dict(self._parking_viability_cache)
        # Values are immutable, and the key includes every movement-relevant
        # runtime fact, so look-ahead forks can safely share this cache.
        clone._movement_envelope_cache = self._movement_envelope_cache
        clone._relocation_visited_sites = {
            aircraft_id: set(site_ids)
            for aircraft_id, site_ids in self._relocation_visited_sites.items()
        }
        return clone

    def state_key(self) -> tuple[Any, ...]:
        """Return a canonical key containing every future-relevant runtime field.

        Schedule records are deliberately excluded: two paths that reach the
        same simulator state have identical legal continuations even if their
        historical records differ. Event payloads and movement paths are kept
        because they affect future completions and collision reservations.
        """

        def number(value: float | None) -> float | None:
            return None if value is None else round(float(value), 8)

        def pose_key(pose: Pose | None) -> tuple[float, float, float] | None:
            if pose is None:
                return None
            return (number(pose.x), number(pose.y), number(pose.heading_deg))  # type: ignore[return-value]

        aircraft = tuple(
            (
                aircraft_id,
                runtime.state.value,
                pose_key(runtime.pose),
                runtime.site_id,
                number(runtime.recovered_at),
                number(runtime.relocated_at),
                number(runtime.launched_at),
                tuple(sorted(runtime.active_tasks)),
                runtime.movement_target,
            )
            for aircraft_id, runtime in sorted(self.aircraft.items())
        )
        tasks = tuple(
            (
                key,
                task.state.value,
                number(task.started_at),
                number(task.finished_at),
            )
            for key, task in sorted(self.tasks.items())
        )
        events = tuple(
            (
                number(event.time),
                event.sequence,
                event.kind.value,
                event.aircraft_id,
                tuple(sorted(event.payload.items())),
            )
            for event in sorted(self.events)
        )
        movements = tuple(
            (
                item.aircraft_id,
                number(item.start_time),
                number(item.end_time),
                tuple(pose_key(pose) for pose in item.path),
                number(item.clearance_m),
                item.purpose,
            )
            for item in sorted(
                self.active_movements,
                key=lambda value: (value.end_time, value.aircraft_id, value.purpose),
            )
        )
        return (
            number(self.time_min),
            aircraft,
            tasks,
            tuple(sorted(self.resources_in_use.items())),
            events,
            tuple(sorted(self.pending_arrivals)),
            tuple(sorted(self.site_occupants.items())),
            tuple(sorted(self.reserved_sites.items())),
            tuple((key, number(value)) for key, value in sorted(self.runway_available_at.items())),
            movements,
            self.reservation_table.state_key(),
            tuple(
                (aircraft_id, tuple(sorted(site_ids)))
                for aircraft_id, site_ids in sorted(self._relocation_visited_sites.items())
            ),
            self.event_sequence,
            self.done,
            self.deadlocked,
            self.deadlock_reason,
            number(self.recovery_completed_at),
        )

    @property
    def launch_aircraft_ids(self) -> tuple[str, ...]:
        """Aircraft that must reach the launched terminal state."""

        return tuple(aid for aid, aircraft in self.aircraft.items() if aircraft.definition.launch_required)

    @property
    def recovery_aircraft_ids(self) -> tuple[str, ...]:
        """Recovery aircraft ordered by the configured fixed arrival sequence."""

        return tuple(
            definition.id
            for definition in sorted(
                (a.definition for a in self.aircraft.values() if a.definition.recovery_order is not None),
                key=lambda x: x.recovery_order or 0,
            )
        )

    @property
    def all_recovery_parked(self) -> bool:
        """Whether every recovery aircraft has completed its recovery taxi."""

        return all(
            self.aircraft[aid].state in {AircraftState.PARKED, AircraftState.MOVING, AircraftState.LAUNCHED}
            and self.aircraft[aid].recovered_at is not None
            for aid in self.recovery_aircraft_ids
        ) and not self.pending_arrivals

    @property
    def launch_barrier_open(self) -> bool:
        """Whether global recovery and support prerequisites permit launch."""

        return (
            self.all_recovery_parked
            and all(self._support_complete(aid) for aid in self.launch_aircraft_ids)
        )

    @property
    def all_launch_ins_complete(self) -> bool:
        """Legacy alias for configured launch-aircraft support completion."""

        return all(self._support_complete(aircraft_id) for aircraft_id in self.launch_aircraft_ids)

    @property
    def makespan_min(self) -> float | None:
        """Successful elapsed time from mission time zero to final launch."""

        if not self.done or self.deadlocked:
            return None
        return self.time_min

    def observe(self) -> EnvState:
        """Return an immutable, policy-neutral snapshot of the current state."""

        aircraft_views = tuple(
            AircraftView(
                id=aircraft_id,
                type_name=runtime.definition.type_name,
                state=runtime.state,
                pose=runtime.pose,
                site_id=runtime.site_id,
                recovery_order=runtime.definition.recovery_order,
                launch_required=runtime.definition.launch_required,
                movable=runtime.definition.movable,
                fixed=runtime.definition.fixed,
                recovered_at=runtime.recovered_at,
                launched_at=runtime.launched_at,
                active_tasks=tuple(sorted(runtime.active_tasks)),
                support_complete=self._support_complete(aircraft_id),
            )
            for aircraft_id, runtime in self.aircraft.items()
        )
        task_views = tuple(
            TaskView(
                aircraft_id=task.aircraft_id,
                task_type=task.task_type,
                duration_min=task.duration_min,
                resource=task.resource,
                predecessors=task.predecessors,
                state=task.state,
                started_at=task.started_at,
                finished_at=task.finished_at,
                ready=self._task_ready(task),
            )
            for task in self.tasks.values()
        )
        resource_views = tuple(
            ResourceView(
                name=name,
                capacity=capacity,
                in_use=self.resources_in_use.get(name, 0),
                pending_tasks=sum(
                    task.resource == name and task.state == TaskState.PENDING
                    for task in self.tasks.values()
                ),
            )
            for name, capacity in self.config.resources.items()
        )
        return EnvState(
            scenario_name=self.config.name,
            time_min=self.time_min,
            makespan_min=self.makespan_min,
            max_time_min=self.config.max_time_min,
            deck_nominal_dimensions_m=self.config.deck_nominal_dimensions_m,
            deck_bounds_m=self.config.deck_bounds_m,
            aircraft_type_names=tuple(self.config.aircraft_types),
            aircraft=aircraft_views,
            tasks=task_views,
            resources=resource_views,
            sites=tuple(self.config.sites.values()),
            runways=tuple(self.config.runways.values()),
            pending_arrivals=tuple(sorted(self.pending_arrivals, key=self._recovery_order)),
            occupied_site_ids=frozenset(self.site_occupants),
            reserved_site_ids=frozenset(self.reserved_sites),
            runway_available_at=tuple(self.runway_available_at.items()),
            recovery_aircraft_ids=self.recovery_aircraft_ids,
            launch_aircraft_ids=self.launch_aircraft_ids,
            active_movement_count=len(self.active_movements),
            pending_event_count=len(self.events),
            all_recovery_parked=self.all_recovery_parked,
            launch_barrier_open=self.launch_barrier_open,
            done=self.done,
            deadlocked=self.deadlocked,
            deadlock_reason=self.deadlock_reason,
        )

    def frame(self) -> EnvironmentFrame:
        """Return state plus the bounded catalog used for agent interaction."""

        return EnvironmentFrame(self.observe(), self.candidate_actions())

    def legal_actions(self) -> tuple[Action, ...]:
        """Return every action satisfying current hard domain constraints.

        This query has no side effects. In particular, observing an empty action
        catalog does not itself terminate or mutate the episode.
        """

        if self._legal_action_cache is None:
            self._legal_action_cache = tuple(self._collect_actions(prune_candidates=False))
        return self._legal_action_cache

    def candidate_actions(self) -> tuple[Action, ...]:
        """Return the bounded action catalog used by the current learning setup.

        Parking look-ahead and nearest relocation target truncation reduce search
        cost but are not definitions of physical legality. If filtering ever
        removes every action, the exhaustive legal catalog is returned instead.
        """

        if self._candidate_action_cache is None:
            candidates = tuple(self._collect_actions(prune_candidates=True))
            self._candidate_action_cache = candidates or self.legal_actions()
        return self._candidate_action_cache

    def _invalidate_action_cache(self) -> None:
        """Discard catalogs whenever a transition may change legality."""

        self._legal_action_cache = None
        self._candidate_action_cache = None

    def valid_actions(self) -> list[Action]:
        """Compatibility alias for the historical bounded candidate catalog."""

        return list(self.candidate_actions())

    def max_recovery_parking_depth(self) -> int:
        """Return reachable recovery depth using a bounded feasibility beam.

        This read-only diagnostic runs the same path, footprint, turn-angle, and
        reservation checks as normal environment interaction.  Scenario
        generation uses it to reject a superficially non-overlapping layout when
        later aircraft could not actually taxi from the ideal recovery point.
        A small beam avoids exponential enumeration over the full sampled pool.
        """

        remaining_count = sum(
            runtime.definition.recovery_order is not None and runtime.recovered_at is None
            for runtime in self.aircraft.values()
        )
        if remaining_count == 0:
            return 0
        frontier = [copy.deepcopy(self)]
        reached = 0
        catalog = self.config.environment.action_catalog
        beam_width = catalog.recovery_feasibility_beam_width
        branch_width = min(
            self.config.max_parking_targets,
            catalog.recovery_feasibility_branch_width,
        )
        for _ in range(remaining_count):
            next_frontier: list[DeckOperationEnv] = []
            seen: set[tuple[Any, ...]] = set()
            for state in frontier:
                while not state.pending_arrivals and state.events:
                    state._advance_to_next_event()
                for aircraft_id in sorted(state.pending_arrivals, key=state._recovery_order):
                    actions = state._parking_actions_for_aircraft(
                        aircraft_id,
                        limit=branch_width,
                        # The source-aligned catalogue has a coordinate ×
                        # heading product. This feasibility pass is already a
                        # bounded sufficient proof, so restrict only its
                        # spatial probe. Omitted choices are never assumed
                        # physically valid.
                        probe_multiplier=(
                            3
                            if state.config.parking_sampling_zone_heading_options_deg
                            else None
                        ),
                    )
                    for action in actions:
                        trial = copy.deepcopy(state)
                        trial._start_parking(action)
                        signature = tuple(
                            (
                                aid,
                                trial.aircraft[aid].site_id,
                                trial.aircraft[aid].movement_target,
                                tuple(
                                    (
                                        round(event.payload["pose"].x, 6),
                                        round(event.payload["pose"].y, 6),
                                        round(event.payload["pose"].heading_deg, 6),
                                    )
                                    for event in trial.events
                                    if event.aircraft_id == aid
                                    and event.kind == EventKind.MOVEMENT_DONE
                                    and isinstance(event.payload.get("pose"), Pose)
                                ),
                            )
                            for aid in trial.recovery_aircraft_ids
                        )
                        if signature not in seen:
                            seen.add(signature)
                            next_frontier.append(trial)
            if not next_frontier:
                break
            next_frontier.sort(
                key=lambda state: tuple(
                    state.aircraft[aid].movement_target or state.aircraft[aid].site_id or ""
                    for aid in state.recovery_aircraft_ids
                )
            )
            frontier = next_frontier[:beam_width]
            reached += 1
        return reached

    def _parking_trial_depth(
        self,
        action: Action,
        depth_remaining: int,
        memo: dict[tuple[Any, ...], int],
    ) -> int:
        """Apply one parking action to a copy for feasibility-only search."""

        trial = copy.deepcopy(self)
        trial._start_parking(action)
        return trial._search_future_parking_depth(depth_remaining, memo)

    def _collect_actions(self, *, prune_candidates: bool) -> list[Action]:
        """Build an action catalog without changing runtime state."""

        if self.done:
            return []
        actions: list[Action] = []

        task_actions: list[Action] = []
        for (aircraft_id, task_type), task in sorted(self.tasks.items()):
            if self._task_ready(task):
                task_actions.append(
                    Action(
                        kind=ActionKind.START_TASK,
                        aircraft_id=aircraft_id,
                        target_id=task.resource,
                        task_type=task_type,
                        duration_min=task.duration_min,
                    )
                )

        if prune_candidates and task_actions:
            # Starting one or more ready tasks consumes zero simulation time.
            # Defer geometry-heavy parking/relocation enumeration until the ready
            # resource choices are resolved. This removes equivalent permutations
            # without changing the event states reachable by the agent. ADVANCE is
            # retained so deliberate resource idling remains expressible.
            actions.extend(task_actions)
            if not self.pending_arrivals and self.events:
                actions.append(Action(ActionKind.ADVANCE))
            return self._filter_integrated_actions(actions)

        parking_actions: list[Action] = []
        for aircraft_id in sorted(self.pending_arrivals, key=self._recovery_order):
            parking_actions.extend(
                self._parking_actions_for_aircraft(
                    aircraft_id,
                    limit=self.config.max_parking_targets if prune_candidates else None,
                )
            )
        actions.extend(self._viability_mask_parking(parking_actions) if prune_candidates else parking_actions)

        actions.extend(task_actions)

        actions.extend(self._relocation_actions(prune_candidates=prune_candidates))

        if self.launch_barrier_open:
            for aircraft_id in self.launch_aircraft_ids:
                aircraft = self.aircraft[aircraft_id]
                if aircraft.state != AircraftState.PARKED or aircraft.active_tasks:
                    continue
                for runway_id in self.config.runways:
                    action = self._launch_action(aircraft_id, runway_id)
                    if action is not None:
                        actions.append(action)

        # An arrived aircraft must receive a legal site before the clock may move.
        if not self.pending_arrivals and self.events:
            actions.append(Action(ActionKind.ADVANCE))

        return self._filter_integrated_actions(actions)

    def _filter_integrated_actions(self, actions: list[Action]) -> list[Action]:
        """Apply the opt-in layout mask without mutating any runtime state."""

        if not self.config.environment.integrated_action_mask:
            return actions
        if self._integrated_mask is None:
            from .integrated_actions import IntegratedActionMask

            self._integrated_mask = IntegratedActionMask.from_env(self)
        return list(self._integrated_mask.filter(self, actions))

    def _parking_actions_for_aircraft(
        self,
        aircraft_id: str,
        *,
        limit: int | None,
        probe_multiplier: int | None = None,
    ) -> list[Action]:
        """Build exhaustive or spatially diverse continuous-sample actions.

        ``legal_actions`` passes ``None`` and therefore exposes every reachable
        sampled coordinate.  The learning catalog uses a deterministic spatial
        subset so path planning and look-ahead remain tractable without
        reverting to the old fixed twenty-site action space.
        """

        recovery_zones = (
            self.config.environment.recovery_parking_zones
            if self.config.environment.recovery_parking_zones
            else (self.config.environment.recovery_parking_zone,)
        )
        sites = [
            site
            for site in self.config.sites.values()
            if site.zone in recovery_zones
            and site.source == "sampled"
            and site.id not in self.site_occupants
            and site.id not in self.reserved_sites
            and (
                self.config.parking_sampling_zone_heading_options_deg
                or self._position_free(aircraft_id, site.pose, site.id)
            )
        ]
        if limit is not None:
            # Inspect more geometric candidates than the requested action limit,
            # because some otherwise valid points have no forward-only path.
            multiplier = (
                self.config.environment.action_catalog.parking_candidate_probe_multiplier
                if probe_multiplier is None
                else probe_multiplier
            )
            sites = self._spatially_diverse_sites(
                sites,
                max(limit * multiplier, limit),
            )
        actions: list[Action] = []
        # Iterate heading-major so a bounded catalogue retains spatial coverage
        # instead of spending all of its slots on orientations of one point.
        for site, target_pose in self._site_target_poses(sites, recovery_arrival=True):
            action = self._parking_action(aircraft_id, site.id, target_pose)
            if action is not None:
                actions.append(action)
                if limit is not None and len(actions) >= limit:
                    break
        return actions

    def _site_target_poses(
        self,
        sites: list[Any],
        *,
        recovery_arrival: bool = False,
    ) -> tuple[tuple[Any, Pose | None], ...]:
        """Expand every sampled coordinate into its allowed body headings.

        ``ParkingSite.id`` remains a physical parking coordinate so it cannot be
        double-booked.  The heading is an action-level decision: a source
        carrier-deck candidate is a coordinate × orientation pose, not merely a
        coordinate whose heading was randomly fixed during scenario generation.
        Legacy profiles have no heading options and therefore preserve their
        original single pose and action labels.
        """

        if not sites:
            return ()
        if not self.config.parking_sampling_zone_heading_options_deg:
            # Keep both the action value and its label byte-for-byte compatible
            # for profiles that predate multi-heading parking candidates.
            return tuple((site, None) for site in sites)
        options_by_site = [
            self.config.parking_sampling_zone_heading_options_deg[site.zone]
            for site in sites
        ]
        expanded: list[tuple[Any, Pose | None]] = []
        heading_tolerance = (
            self.config.parking_sampling_recovery_heading_tolerance_deg
            if recovery_arrival
            else self.config.parking_sampling_launch_heading_tolerance_deg
        )
        for heading_index in range(max(len(options) for options in options_by_site)):
            for site, options in zip(sites, options_by_site):
                if heading_index >= len(options):
                    continue
                heading = float(options[heading_index]) % 360.0
                if heading_tolerance is not None:
                    reference_heading = (
                        heading_between(self.config.ideal_recovery_pose, site.pose)
                        if recovery_arrival
                        else heading_between(
                            site.pose,
                            min(
                                self.config.runways.values(),
                                key=lambda runway: distance(
                                    (site.pose.x, site.pose.y),
                                    (runway.entry_pose.x, runway.entry_pose.y),
                                ),
                            ).entry_pose,
                        )
                    )
                    if abs(normalize_angle_deg(heading - reference_heading)) > heading_tolerance:
                        continue
                expanded.append(
                    (
                        site,
                        Pose(site.pose.x, site.pose.y, heading),
                    )
                )
        return tuple(expanded)

    @staticmethod
    def _spatially_diverse_sites(sites: list[Any], limit: int) -> list[Any]:
        """Select deterministic farthest-point coverage over a parking polygon."""

        if len(sites) <= limit:
            return sorted(sites, key=lambda site: site.id)
        remaining = list(sites)
        chosen: list[Any] = []
        extreme_keys = (
            lambda site: (site.pose.x, -site.pose.y, site.id),
            lambda site: (-site.pose.x, site.pose.y, site.id),
            lambda site: (site.pose.y, site.pose.x, site.id),
            lambda site: (-site.pose.y, -site.pose.x, site.id),
        )
        for key in extreme_keys:
            candidate = max(remaining, key=key)
            if candidate not in chosen:
                chosen.append(candidate)
                remaining.remove(candidate)
            if len(chosen) >= limit:
                return chosen
        while remaining and len(chosen) < limit:
            candidate = max(
                remaining,
                key=lambda site: (
                    min(
                        distance(
                            (site.pose.x, site.pose.y),
                            (selected.pose.x, selected.pose.y),
                        )
                        for selected in chosen
                    ),
                    site.pose.x,
                    -site.pose.y,
                    site.id,
                ),
            )
            chosen.append(candidate)
            remaining.remove(candidate)
        return chosen

    def _viability_mask_parking(self, actions: list[Action]) -> list[Action]:
        """Keep parking actions with the best bounded future feasibility.

        This is a hard deadlock-avoidance mask over the small discrete candidate
        set. It does not optimize makespan; it only removes choices that strand
        more future recovery aircraft than another currently available choice.
        """
        if self.config.environment.parking_reachability_check:
            reachable = self._layout_reachable_parking(actions)
            if reachable:
                actions = reachable
        if len(actions) <= 1:
            return actions
        if self.config.parking_lookahead_depth == 0:
            return actions
        cache_key = self._parking_viability_key(actions)
        cached_labels = self._parking_viability_cache.get(cache_key)
        if cached_labels is not None:
            return [action for action in actions if action.label in cached_labels]
        memo: dict[tuple[Any, ...], int] = {}
        depths = [self._parking_future_depth(action, memo) for action in actions]
        best = max(depths)
        selected = [action for action, depth in zip(actions, depths) if depth == best]
        self._parking_viability_cache[cache_key] = frozenset(action.label for action in selected)
        return selected

    def _layout_reachable_parking(self, actions: list[Action]) -> list[Action]:
        """Discard parking choices that make the next recovery aircraft unreachable.

        This is a layout check, not a time-conflict check: reservations are
        cleared in the trial so safe waiting can still resolve temporal
        conflicts later. Parked footprints, static obstacles, curvature and
        deck geometry remain authoritative.
        """
        if not actions:
            return actions
        current_id = actions[0].aircraft_id
        future = [
            aircraft_id
            for aircraft_id in self.recovery_aircraft_ids
            if aircraft_id != current_id
            and self.aircraft[aircraft_id].recovered_at is None
            and self.aircraft[aircraft_id].state != AircraftState.MOVING
        ]
        if not future:
            return actions
        next_id = min(future, key=self._recovery_order)
        selected: list[Action] = []
        for action in actions:
            if action.target_id is None:
                continue
            trial = self.fork()
            trial.pending_arrivals.discard(current_id)
            runtime = trial.aircraft[current_id]
            runtime.state = AircraftState.PARKED
            runtime.site_id = action.target_id
            runtime.pose = action.target_pose or self.config.sites[action.target_id].pose
            trial.site_occupants[action.target_id] = current_id
            trial.reserved_sites.pop(action.target_id, None)
            trial.reservation_table.movements = []
            trial.active_movements = []
            trial._invalidate_action_cache()
            if trial._parking_actions_for_aircraft(
                next_id,
                limit=1,
                probe_multiplier=max(1, self.config.max_parking_targets),
            ):
                selected.append(action)
        return selected

    def _parking_viability_key(self, actions: list[Action]) -> tuple[Any, ...]:
        """Describe only state capable of changing recovery-parking viability.

        Starting an in-place fuel/weapon/INS task changes the general action
        catalog but not any recovery path or footprint.  Excluding those task
        events lets all support actions started at the same simulation time reuse
        one expensive parking search.  Time, occupancy, reservations, and active
        movements remain in the key, so physical changes never reuse stale masks.
        """

        return (
            self.config.parking_lookahead_depth,
            round(self.time_min, 6),
            tuple(sorted(action.label for action in actions)),
            tuple(sorted(self.site_occupants.items())),
            tuple(sorted(self.reserved_sites.items())),
            tuple(
                sorted(
                    (
                        movement.aircraft_id,
                        round(movement.start_time, 6),
                        round(movement.end_time, 6),
                        movement.purpose,
                    )
                    for movement in self.active_movements
                )
            ),
        )

    def _parking_future_depth(self, action: Action, memo: dict[tuple[Any, ...], int]) -> int:
        """Simulate one parking choice and count its reachable recovery depth."""

        return 1 + self._parking_trial_depth(
            action,
            self.config.parking_lookahead_depth - 1,
            memo,
        )

    def _search_future_parking_depth(
        self,
        depth_remaining: int,
        memo: dict[tuple[Any, ...], int],
    ) -> int:
        """Recursively find the maximum remaining feasible recovery depth."""

        if depth_remaining <= 0:
            return 0
        while not self.pending_arrivals and self.events:
            self._advance_to_next_event()
        key = (
            depth_remaining,
            round(self.time_min, 6),
            tuple(sorted(self.pending_arrivals)),
            tuple(
                (
                    aircraft_id,
                    self.aircraft[aircraft_id].state.value,
                    self.aircraft[aircraft_id].site_id,
                    self.aircraft[aircraft_id].movement_target,
                    self.aircraft[aircraft_id].recovered_at is not None,
                )
                for aircraft_id in self.recovery_aircraft_ids
            ),
        )
        if key in memo:
            return memo[key]
        remaining = [
            aid
            for aid in self.recovery_aircraft_ids
            if self.aircraft[aid].recovered_at is None and self.aircraft[aid].state != AircraftState.MOVING
        ]
        if not remaining:
            memo[key] = 0
            return 0
        raw: list[Action] = []
        for aircraft_id in sorted(self.pending_arrivals, key=self._recovery_order):
            raw.extend(
                self._parking_actions_for_aircraft(
                    aircraft_id,
                    limit=min(
                        self.config.max_parking_targets,
                        self.config.environment.action_catalog.parking_future_branch_width,
                    ),
                )
            )
        if not raw:
            memo[key] = 0
            return 0
        depths = []
        for action in raw:
            trial = copy.deepcopy(self)
            trial._start_parking(action)
            depths.append(1 + trial._search_future_parking_depth(depth_remaining - 1, memo))
        result = max(depths)
        memo[key] = result
        return result

    def step(self, action: Action) -> StepResult:
        """Apply one legal action and return the complete interaction result.

        The environment re-resolves the supplied action label against the current
        exhaustive legal catalog, preventing stale paths or durations from being
        injected by an agent. Reward is negative elapsed simulation time; a newly
        detected deadlock adds the configured terminal penalty.
        """

        if self.done:
            raise RuntimeError("episode is already complete")
        valid = {candidate.label: candidate for candidate in self.candidate_actions()}
        if action.label not in valid:
            valid = {candidate.label: candidate for candidate in self.legal_actions()}
        if action.label not in valid:
            self.invalid_action_attempts += 1
            raise ValueError(f"invalid or stale action: {action.label}")
        action = valid[action.label]
        start_time = self.time_min
        self._invalidate_action_cache()

        if action.kind == ActionKind.PARK:
            self._start_parking(action)
        elif action.kind == ActionKind.START_TASK:
            self._start_task(action)
        elif action.kind == ActionKind.RELOCATE:
            self._start_relocation(action)
        elif action.kind == ActionKind.LAUNCH:
            self._start_launch(action)
        elif action.kind == ActionKind.ADVANCE:
            self._advance_to_next_event()
        else:
            raise ValueError(f"unsupported action kind: {action.kind}")

        self._refresh_terminal_state()
        self._mark_deadlock_if_stuck()
        reward = -(self.time_min - start_time)
        if self.deadlocked:
            reward -= self.config.deadlock_penalty
        info = {
            "time_min": self.time_min,
            "makespan_min": self.makespan_min,
            "deadlocked": self.deadlocked,
            "deadlock_reason": self.deadlock_reason,
            "action": action.label,
        }
        truncated = self.deadlock_reason == "maximum scenario time exceeded"
        return StepResult(
            state=self.observe(),
            candidate_actions=self.candidate_actions(),
            reward=reward,
            terminated=self.done and not truncated,
            truncated=truncated,
            info=info,
        )

    def _plan_motion(
        self,
        aircraft_id: str,
        start: Pose,
        goal: Pose,
        *,
        clearance_m: float,
        speed_mps: float,
        allow_reverse: bool,
        max_turn_deg: float,
        initial_straight_m: float = 0.0,
        final_straight_m: float = 0.0,
        final_heading_deg: float | None = None,
    ) -> MotionPlan | None:
        """Invoke the sole planner entry point used by all aircraft motion."""

        aircraft_type = self.config.aircraft_types[
            self.aircraft[aircraft_id].definition.type_name
        ]
        effective_wheelbase = aircraft_type.wheelbase_m
        if allow_reverse and self.config.tow_wheelbase_m is not None:
            effective_wheelbase = self.config.tow_wheelbase_m
        self.motion_planner_metrics["motion_plan_calls"] += 1
        plan = self.planner.plan_motion(
            start,
            goal,
            clearance_m=clearance_m,
            circular_obstacles=self._circular_obstacles(exclude=aircraft_id),
            dynamic_reservations=tuple(
                reservation
                for reservation in self.reservation_table.active()
                if reservation.aircraft_id != aircraft_id
            ),
            earliest_start_time_min=self.time_min,
            speed_mps=speed_mps,
            allow_reverse=allow_reverse,
            max_turn_deg=max_turn_deg,
            initial_straight_m=initial_straight_m,
            final_straight_m=final_straight_m,
            final_heading_deg=final_heading_deg,
            wheelbase_m=effective_wheelbase,
        )
        if plan is None:
            self.motion_planner_metrics["motion_plan_failures"] += 1
        else:
            metric_name = f"{plan.planner_name}_expanded_nodes"
            self.motion_planner_metrics[metric_name] = (
                self.motion_planner_metrics.get(metric_name, 0)
                + plan.expanded_nodes
            )
        return plan

    def _note_swept_envelope_rejection(self) -> None:
        self.motion_planner_metrics["swept_envelope_rejections"] += 1

    def _parking_action(
        self,
        aircraft_id: str,
        site_id: str,
        target_pose: Pose | None = None,
    ) -> Action | None:
        """Construct a recovery-taxi action after geometry and time checks.

        A ``None`` result means the destination footprint, planned path, turn
        constraint, or movement reservation makes this pairing illegal now.
        """

        aircraft = self.aircraft[aircraft_id]
        site = self.config.sites[site_id]
        destination = target_pose or site.pose
        if not self._position_free(aircraft_id, destination, site_id):
            return None
        own_type = self.config.aircraft_types[aircraft.definition.type_name]
        motion = self._plan_motion(
            aircraft_id,
            self.config.ideal_recovery_pose,
            destination,
            clearance_m=0.5 * own_type.width_m + self.config.safety_margin_m,
            speed_mps=self.config.taxi_speed_mps,
            allow_reverse=False,
            max_turn_deg=self.config.recovery_max_turn_deg,
            initial_straight_m=self.config.recovery_initial_straight_m,
        )
        if motion is None:
            return None
        path = motion.path
        duration = motion.duration_min
        # Hybrid A* terminates inside the configured source tolerance instead
        # of teleporting to the nominal parking pose.  Validate that the actual
        # kinematic endpoint still occupies the requested physical parking
        # area, not just that its nominal grid target did.
        if (
            self.config.environment.motion_planner.planner_mode
            in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            and not self._position_free(aircraft_id, path[-1], site_id)
        ):
            return None
        trajectory = (
            motion.trajectory.points
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else ()
        )
        if self.config.environment.enforce_full_aircraft_envelope and not self._path_envelope_clear(
            aircraft_id,
            path,
            start_time=self.time_min,
            end_time=self.time_min + duration,
            trajectory=trajectory,
        ):
            self._note_swept_envelope_rejection()
            return None
        action_target_pose = (
            path[-1]
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else target_pose
        )
        return Action(
            ActionKind.PARK,
            aircraft_id,
            site_id,
            target_pose=action_target_pose,
            path=path,
            duration_min=duration,
            trajectory=trajectory,
        )

    def _relocation_actions(self, *, prune_candidates: bool) -> list[Action]:
        """Enumerate tow actions in exhaustive or bounded-candidate mode.

        Hard checks always enforce the recovery barrier, tow capacity, aircraft
        mobility, task/movement exclusion, configured pre-transport task
        completion, source-zone ordering, destination occupancy, and path safety.
        Candidate mode additionally bounds the number of reachable target sites.
        """

        if not self.all_recovery_parked or "relocate" not in self.config.support_enabled_operations:
            return []
        actions: list[Action] = []
        relocation_resource = self.config.environment.relocation_resource
        tow_available = (
            self.resources_in_use.get(relocation_resource, 0)
            < self.config.resources.get(relocation_resource, 0)
        )
        if not tow_available:
            return actions

        active_source_zone = self._active_relocation_source_zone()
        for aircraft_id, aircraft in sorted(self.aircraft.items()):
            if (
                aircraft.state != AircraftState.PARKED
                or aircraft.definition.fixed
                or not aircraft.definition.movable
                or aircraft.active_tasks
                or aircraft.pose is None
            ):
                continue
            current_zone = self._aircraft_zone(aircraft_id)
            required_transport = (
                aircraft.definition.relocation_required
                and aircraft.relocated_at is None
            )
            if required_transport:
                if current_zone != active_source_zone:
                    continue
                if not self._tasks_done(
                    aircraft_id,
                    self.config.environment.relocation_prerequisite_tasks,
                ):
                    continue
            needs_prelaunch_move = (
                aircraft.definition.launch_required
                and self._support_complete(aircraft_id)
                and current_zone == self.config.environment.recovery_parking_zone
            )
            launch_path_blocked = (
                self.launch_barrier_open
                and aircraft.definition.launch_required
                and self._support_complete(aircraft_id)
                and not any(
                    self._launch_action(aircraft_id, runway_id) is not None
                    for runway_id in self.config.runways
                )
            )
            blocks_launch = self.launch_barrier_open and not aircraft.definition.launch_required and self._blocks_any_runway(aircraft_id)
            if not (
                required_transport
                or needs_prelaunch_move
                or launch_path_blocked
                or blocks_launch
            ):
                continue
            target_sites = [
                site
                for site in self.config.sites.values()
                if site.zone in self.config.environment.relocation_target_zones
                and site.source == "sampled"
                and site.id != aircraft.site_id
            ]
            if prune_candidates:
                visited = self._relocation_visited_sites.get(aircraft_id, set())
                unvisited = [site for site in target_sites if site.id not in visited]
                if unvisited:
                    target_sites = unvisited
                if aircraft.definition.launch_required and self._support_complete(aircraft_id):
                    target_sites.sort(key=self._launch_staging_score)
                else:
                    target_sites.sort(
                        key=lambda site: distance(
                            (aircraft.pose.x, aircraft.pose.y),
                            (site.pose.x, site.pose.y),
                        )
                    )
            added = 0
            attempted = 0
            for site, target_pose in self._site_target_poses(target_sites):
                if launch_path_blocked and not self._site_has_launch_path(
                    aircraft_id,
                    site,
                    target_pose=target_pose,
                ):
                    continue
                if blocks_launch and self._site_blocks_any_runway(
                    aircraft_id,
                    site,
                    target_pose=target_pose,
                ):
                    continue
                attempted += 1
                action = self._relocation_action(aircraft_id, site.id, target_pose)
                if action is not None:
                    actions.append(action)
                    added += 1
                if prune_candidates and (
                    (
                        self.config.max_relocation_attempts is not None
                        and attempted >= self.config.max_relocation_attempts
                    )
                    or added >= self.config.max_relocation_targets
                ):
                    break
        return actions

    def _aircraft_zone(self, aircraft_id: str) -> str | None:
        """Return the configured zone containing an aircraft's current site."""

        site_id = self.aircraft[aircraft_id].site_id
        return self.config.sites[site_id].zone if site_id in self.config.sites else None

    def _active_relocation_source_zone(self) -> str | None:
        """Select the first configured source area with unfinished transport.

        The order is evaluated from the aircraft's current location.  Once every
        required transfer from a zone has completed, the next configured zone is
        unlocked; this is the legacy "zone-by-zone" dispatch gate.
        """

        for zone in self.config.environment.relocation_zone_sequence:
            if any(
                runtime.definition.relocation_required
                and runtime.relocated_at is None
                and self._aircraft_zone(aircraft_id) == zone
                for aircraft_id, runtime in self.aircraft.items()
            ):
                return zone
        return None

    def _site_has_launch_path(
        self,
        aircraft_id: str,
        site: Any,
        *,
        target_pose: Pose | None = None,
    ) -> bool:
        """Whether parking at ``site`` leaves a direct legal runway approach."""

        destination = target_pose or site.pose
        aircraft_type = self.config.aircraft_types[
            self.aircraft[aircraft_id].definition.type_name
        ]
        footprint = aircraft_polygon(destination, aircraft_type, self.config.safety_margin_m)
        for runway in self.config.runways.values():
            if polygons_intersect(footprint, runway.area_polygon):
                continue
            if self._polygon_occupied(runway.area_polygon, exclude=aircraft_id):
                continue
            motion = self._plan_motion(
                aircraft_id,
                destination,
                runway.entry_pose,
                clearance_m=0.5 * aircraft_type.width_m + self.config.safety_margin_m,
                speed_mps=self.config.taxi_speed_mps,
                allow_reverse=False,
                max_turn_deg=self.config.launch_max_turn_deg,
                final_straight_m=self.config.launch_final_straight_m,
                final_heading_deg=runway.entry_pose.heading_deg,
            )
            if motion is not None:
                return True
        return False

    def _site_blocks_any_runway(
        self,
        aircraft_id: str,
        site: Any,
        *,
        target_pose: Pose | None = None,
    ) -> bool:
        """Whether moving an aircraft to ``site`` would still block a runway."""

        aircraft = self.aircraft[aircraft_id]
        original_pose = aircraft.pose
        original_site_id = aircraft.site_id
        aircraft.pose = target_pose or site.pose
        aircraft.site_id = site.id
        try:
            return self._blocks_any_runway(aircraft_id)
        finally:
            aircraft.pose = original_pose
            aircraft.site_id = original_site_id

    def _launch_staging_score(self, site: Any) -> tuple[float, ...]:
        """Rank transition points behind and aligned with a runway entrance."""

        scores: list[tuple[float, ...]] = []
        for runway in self.config.runways.values():
            radians = math.radians(runway.entry_pose.heading_deg)
            ux, uy = math.cos(radians), math.sin(radians)
            dx = site.pose.x - runway.entry_pose.x
            dy = site.pose.y - runway.entry_pose.y
            longitudinal = dx * ux + dy * uy
            lateral = abs(-dx * uy + dy * ux)
            # A valid staging point should lie at least the configured final
            # straight distance behind the runway entrance.
            deficit = max(0.0, longitudinal + self.config.launch_final_straight_m)
            scores.append(
                (
                    float(deficit > 0.0),
                    deficit,
                    lateral,
                    math.hypot(dx, dy),
                    site.id,
                )
            )
        return min(scores)

    def _relocation_action(
        self,
        aircraft_id: str,
        site_id: str,
        target_pose: Pose | None = None,
    ) -> Action | None:
        """Build one reverse-capable tow path with conservative clearance."""

        aircraft = self.aircraft[aircraft_id]
        destination = target_pose or self.config.sites[site_id].pose
        if aircraft.pose is None or not self._position_free(aircraft_id, destination, site_id):
            return None
        own_type = self.config.aircraft_types[aircraft.definition.type_name]
        clearance = (
            0.5 * own_type.width_m
            + self.config.safety_margin_m
            + self.config.tow_collision_radius_m
        )
        motion = self._plan_motion(
            aircraft_id,
            aircraft.pose,
            destination,
            clearance_m=clearance,
            speed_mps=self.config.tow_speed_mps,
            allow_reverse=True,
            max_turn_deg=self.config.tow_max_turn_deg,
        )
        if motion is None:
            return None
        path = motion.path
        duration = motion.duration_min
        if (
            self.config.environment.motion_planner.planner_mode
            in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            and not self._position_free(aircraft_id, path[-1], site_id)
        ):
            return None
        trajectory = (
            motion.trajectory.points
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else ()
        )
        if self.config.environment.enforce_full_aircraft_envelope and not self._path_envelope_clear(
            aircraft_id,
            path,
            start_time=self.time_min,
            end_time=self.time_min + duration,
            tow_attached=True,
            allow_reverse=True,
            trajectory=trajectory,
        ):
            self._note_swept_envelope_rejection()
            return None
        action_target_pose = (
            path[-1]
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else target_pose
        )
        return Action(
            ActionKind.RELOCATE,
            aircraft_id,
            site_id,
            target_pose=action_target_pose,
            path=path,
            duration_min=duration,
            trajectory=trajectory,
        )

    def _launch_action(self, aircraft_id: str, runway_id: str) -> Action | None:
        """Build a launch-taxi action that satisfies runway and path constraints."""

        aircraft = self.aircraft[aircraft_id]
        runway = self.config.runways[runway_id]
        active_launch_taxi = sum(
            movement.purpose == "launch_taxi" for movement in self.active_movements
        )
        if active_launch_taxi >= self.config.max_concurrent_launch_taxi:
            return None
        if aircraft.pose is None or self.runway_available_at[runway_id] > self.time_min + 1e-9:
            return None
        if self._polygon_occupied(runway.area_polygon, exclude=aircraft_id):
            return None
        own_type = self.config.aircraft_types[aircraft.definition.type_name]
        # Physical-v2 plans through the actual catapult reference point.  The
        # legacy planner retains the historic entry-point + exit segment path.
        motion_goal = (
            runway.pose
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else runway.entry_pose
        )
        motion = self._plan_motion(
            aircraft_id,
            aircraft.pose,
            motion_goal,
            clearance_m=0.5 * own_type.width_m + self.config.safety_margin_m,
            speed_mps=self.config.taxi_speed_mps,
            allow_reverse=False,
            max_turn_deg=self.config.launch_max_turn_deg,
            final_straight_m=self.config.launch_final_straight_m,
            final_heading_deg=motion_goal.heading_deg,
        )
        if motion is None:
            return None
        path = motion.path
        duration = motion.duration_min + runway.launch_duration_min
        clearance = 0.5 * own_type.width_m + self.config.safety_margin_m
        trajectory = (
            motion.trajectory.points
            if self.config.environment.motion_planner.planner_mode in {"hybrid_astar", "sipp_grid", "curve_rrt"}
            else ()
        )
        if trajectory:
            # Catapult time is an explicit stationary/occupied reservation at
            # the reference point, never an unmodelled movement jump.
            trajectory = trajectory + (
                TimedPose(
                    path[-1].x,
                    path[-1].y,
                    path[-1].heading_deg,
                    self.time_min + duration,
                ),
            )
        if self.config.environment.enforce_full_aircraft_envelope and not self._path_envelope_clear(
            aircraft_id,
            path,
            start_time=self.time_min,
            end_time=self.time_min + duration,
            trajectory=trajectory,
        ):
            self._note_swept_envelope_rejection()
            return None
        return Action(
            ActionKind.LAUNCH,
            aircraft_id,
            runway_id,
            path=path,
            duration_min=duration,
            trajectory=trajectory,
        )

    def _clear_motion_reservations(self, aircraft_id: str) -> None:
        """Remove a departing aircraft's previous stationary goal occupancy."""

        self.active_movements = [
            movement for movement in self.active_movements
            if movement.aircraft_id != aircraft_id
        ]
        self.reservation_table.movements = [
            movement for movement in self.reservation_table.movements
            if movement.aircraft_id != aircraft_id
        ]

    def _start_parking(self, action: Action) -> None:
        """Reserve a recovery site and schedule completion of recovery taxiing."""

        assert action.aircraft_id and action.target_id
        aircraft = self.aircraft[action.aircraft_id]
        aircraft.state = AircraftState.MOVING
        aircraft.movement_target = action.target_id
        self.pending_arrivals.remove(action.aircraft_id)
        self.reserved_sites[action.target_id] = action.aircraft_id
        end = self.time_min + action.duration_min
        clearance = 0.5 * self.config.aircraft_types[aircraft.definition.type_name].width_m + self.config.safety_margin_m
        self._clear_motion_reservations(action.aircraft_id)
        self.active_movements.append(
            MovementReservation(
                action.aircraft_id,
                self.time_min,
                end,
                action.path,
                clearance,
                "recovery_taxi",
                trajectory=action.trajectory,
            )
        )
        self.reservation_table.reserve(self.active_movements[-1])
        if self.config.environment.motion_planner.planner_mode in {"sipp_grid", "curve_rrt"}:
            self.reservation_table.reserve(_stationary_reservation(
                action.aircraft_id,
                action.path[-1],
                self.time_min,
                self.config.max_time_min,
                clearance,
                "stationary",
            ))
        self._push_event(
            end,
            EventKind.MOVEMENT_DONE,
            action.aircraft_id,
            purpose="park",
            site_id=action.target_id,
            pose=action.target_pose or self.config.sites[action.target_id].pose,
        )
        self.records.append(
            ScheduleRecord(
                action.aircraft_id,
                "recovery_taxi",
                self.time_min,
                end,
                origin=(action.path[0].x, action.path[0].y),
                destination=(action.path[-1].x, action.path[-1].y),
                target=action.target_id,
                path=action.path,
                trajectory=action.trajectory,
            )
        )

    def _start_task(self, action: Action) -> None:
        """Consume support capacity and schedule task completion in place."""

        assert action.aircraft_id and action.task_type
        task = self.tasks[(action.aircraft_id, action.task_type)]
        aircraft = self.aircraft[action.aircraft_id]
        task.state = TaskState.RUNNING
        task.started_at = self.time_min
        aircraft.active_tasks.add(task.task_type)
        self.resources_in_use[task.resource] += 1
        end = self.time_min + task.duration_min
        self._push_event(end, EventKind.TASK_DONE, action.aircraft_id, task_type=task.task_type)
        self.records.append(
            ScheduleRecord(
                action.aircraft_id,
                task.task_type,
                self.time_min,
                end,
                origin=(aircraft.pose.x, aircraft.pose.y) if aircraft.pose else None,
                destination=(aircraft.pose.x, aircraft.pose.y) if aircraft.pose else None,
                resource=task.resource,
                target=aircraft.site_id,
            )
        )

    def _start_relocation(self, action: Action) -> None:
        """Move one aircraft to a legal sampled destination using a tow resource."""

        assert action.aircraft_id and action.target_id
        aircraft = self.aircraft[action.aircraft_id]
        origin = aircraft.pose
        visited = self._relocation_visited_sites.setdefault(action.aircraft_id, set())
        if aircraft.site_id:
            visited.add(aircraft.site_id)
        visited.add(action.target_id)
        if aircraft.site_id:
            self.site_occupants.pop(aircraft.site_id, None)
        aircraft.site_id = None
        aircraft.state = AircraftState.MOVING
        aircraft.movement_target = action.target_id
        self.reserved_sites[action.target_id] = action.aircraft_id
        relocation_resource = self.config.environment.relocation_resource
        self.resources_in_use[relocation_resource] += 1
        end = self.time_min + action.duration_min
        self._clear_motion_reservations(action.aircraft_id)
        clearance = (
            0.5 * self.config.aircraft_types[aircraft.definition.type_name].width_m
            + self.config.safety_margin_m
            + self.config.tow_collision_radius_m
        )
        self.active_movements.append(
            MovementReservation(
                action.aircraft_id,
                self.time_min,
                end,
                action.path,
                clearance,
                "relocate",
                trajectory=action.trajectory,
            )
        )
        self.reservation_table.reserve(self.active_movements[-1])
        if self.config.environment.motion_planner.planner_mode in {"sipp_grid", "curve_rrt"}:
            self.reservation_table.reserve(_stationary_reservation(
                action.aircraft_id,
                action.path[-1],
                self.time_min,
                self.config.max_time_min,
                clearance,
                "stationary",
            ))
        self._push_event(
            end,
            EventKind.MOVEMENT_DONE,
            action.aircraft_id,
            purpose="relocate",
            site_id=action.target_id,
            pose=action.target_pose or self.config.sites[action.target_id].pose,
        )
        self.records.append(
            ScheduleRecord(
                action.aircraft_id,
                "relocate",
                self.time_min,
                end,
                origin=(origin.x, origin.y) if origin else None,
                destination=(action.path[-1].x, action.path[-1].y),
                resource=relocation_resource,
                target=action.target_id,
                path=action.path,
                trajectory=action.trajectory,
            )
        )

    def _start_launch(self, action: Action) -> None:
        """Reserve a runway and schedule launch-taxi/takeoff completion."""

        assert action.aircraft_id and action.target_id
        aircraft = self.aircraft[action.aircraft_id]
        origin = aircraft.pose
        if aircraft.site_id:
            self.site_occupants.pop(aircraft.site_id, None)
        aircraft.site_id = None
        aircraft.state = AircraftState.MOVING
        aircraft.movement_target = action.target_id
        end = self.time_min + action.duration_min
        runway = self.config.runways[action.target_id]
        self.runway_available_at[action.target_id] = end
        clearance = 0.5 * self.config.aircraft_types[aircraft.definition.type_name].width_m + self.config.safety_margin_m
        self._clear_motion_reservations(action.aircraft_id)
        self.active_movements.append(
            MovementReservation(
                action.aircraft_id,
                self.time_min,
                end,
                action.path,
                clearance,
                "launch_taxi",
                trajectory=action.trajectory,
            )
        )
        self.reservation_table.reserve(self.active_movements[-1])
        self._push_event(end, EventKind.LAUNCH_DONE, action.aircraft_id, runway_id=runway.id)
        self.records.append(
            ScheduleRecord(
                action.aircraft_id,
                "launch_taxi_and_takeoff",
                self.time_min,
                end,
                origin=(origin.x, origin.y) if origin else None,
                destination=(action.path[-1].x, action.path[-1].y),
                target=runway.id,
                path=action.path,
                trajectory=action.trajectory,
            )
        )

    def _advance_to_next_event(self) -> None:
        """Move the event clock to its next timestamp or truncate at max time."""

        if not self.events:
            self.deadlocked = True
            self.done = True
            self.deadlock_reason = "no future event exists"
            return
        next_time = self.events[0].time
        if next_time > self.config.max_time_min:
            self.time_min = self.config.max_time_min
            self.deadlocked = True
            self.done = True
            self.deadlock_reason = "maximum scenario time exceeded"
            return
        self.time_min = next_time
        self._process_events_at_current_time()

    def _process_events_at_current_time(self) -> None:
        """Apply every event scheduled for the current simulation timestamp.

        Events sharing a timestamp are processed as one atomic time advance.
        Resource counters, site reservations, movement reservations, and aircraft
        state transitions must all be consistent when this method returns.
        """

        while self.events and abs(self.events[0].time - self.time_min) <= 1e-9:
            event = heapq.heappop(self.events)
            aircraft = self.aircraft[event.aircraft_id]
            if event.kind == EventKind.RECOVERY_ARRIVAL:
                aircraft.state = AircraftState.WAITING_TO_PARK
                self.pending_arrivals.add(event.aircraft_id)
            elif event.kind == EventKind.TASK_DONE:
                task_type = str(event.payload["task_type"])
                task = self.tasks[(event.aircraft_id, task_type)]
                task.state = TaskState.DONE
                task.finished_at = self.time_min
                aircraft.active_tasks.discard(task_type)
                self.resources_in_use[task.resource] -= 1
            elif event.kind == EventKind.MOVEMENT_DONE:
                site_id = str(event.payload["site_id"])
                purpose = str(event.payload["purpose"])
                destination = event.payload.get("pose")
                if not isinstance(destination, Pose):
                    destination = self.config.sites[site_id].pose
                aircraft.state = AircraftState.PARKED
                aircraft.pose = destination
                aircraft.site_id = site_id
                aircraft.movement_target = None
                self.reserved_sites.pop(site_id, None)
                self.site_occupants[site_id] = event.aircraft_id
                if purpose == "park":
                    aircraft.recovered_at = self.time_min
                elif purpose == "relocate":
                    if aircraft.definition.relocation_required:
                        aircraft.relocated_at = self.time_min
                    relocation_resource = self.config.environment.relocation_resource
                    self.resources_in_use[relocation_resource] -= 1
            elif event.kind == EventKind.LAUNCH_DONE:
                aircraft.state = AircraftState.LAUNCHED
                aircraft.pose = None
                aircraft.movement_target = None
                aircraft.launched_at = self.time_min

        self.active_movements = [m for m in self.active_movements if m.end_time > self.time_min + 1e-9]
        self.reservation_table.release_through(self.time_min)
        if self.all_recovery_parked and self.recovery_completed_at is None:
            self.recovery_completed_at = self.time_min

    def _task_ready(self, task: TaskRuntime) -> bool:
        """Evaluate hard state, capacity, and precedence constraints for a task."""

        if task.state != TaskState.PENDING:
            return False
        aircraft = self.aircraft[task.aircraft_id]
        if aircraft.state != AircraftState.PARKED or aircraft.pose is None:
            return False
        if self.resources_in_use.get(task.resource, 0) >= self.config.resources.get(task.resource, 0):
            return False
        if not self._tasks_done(task.aircraft_id, task.predecessors):
            return False
        if (
            task.task_type in self.config.environment.post_relocation_tasks
            and aircraft.definition.relocation_required
            and aircraft.relocated_at is None
        ):
            return False
        return True

    def _tasks_done(self, aircraft_id: str, task_types: tuple[str, ...]) -> bool:
        """Whether all specified tasks for one aircraft have completed."""

        return all(
            self.tasks[(aircraft_id, task_type)].state == TaskState.DONE
            for task_type in task_types
        )

    def _support_complete(self, aircraft_id: str) -> bool:
        """Whether all support tasks and required aircraft relocation are done."""

        relevant = [task for (aid, _), task in self.tasks.items() if aid == aircraft_id]
        return (
            all(task.state == TaskState.DONE for task in relevant)
            and (
                not self.aircraft[aircraft_id].definition.relocation_required
                or self.aircraft[aircraft_id].relocated_at is not None
            )
        )

    def _position_free(self, aircraft_id: str, pose: Pose, site_id: str | None) -> bool:
        """Check deck, zone, obstacle, reservation, and aircraft footprints."""

        if site_id and (site_id in self.site_occupants or site_id in self.reserved_sites):
            if self.site_occupants.get(site_id) != aircraft_id and self.reserved_sites.get(site_id) != aircraft_id:
                return False
        aircraft = self.aircraft[aircraft_id]
        aircraft_type = self.config.aircraft_types[aircraft.definition.type_name]
        polygon = aircraft_polygon(pose, aircraft_type, self.config.safety_margin_m)
        if not polygon_contains_polygon(self.config.deck_polygon, polygon):
            return False
        if site_id:
            site = self.config.sites[site_id]
            zone = self.config.parking_zones[site.zone]
            # A parking point is valid only when the aircraft's complete
            # half-length/half-width footprint plus safety margin stays inside
            # the configured parking polygon, not merely when its centre does.
            if not polygon_contains_polygon(zone, polygon):
                return False
        for obstacle in self.config.deck_obstacles.values():
            if polygons_intersect(polygon, obstacle):
                return False
        for other_id, other in self.aircraft.items():
            if other_id == aircraft_id or other.pose is None or other.state in {AircraftState.OFF_DECK, AircraftState.LAUNCHED}:
                continue
            other_type = self.config.aircraft_types[other.definition.type_name]
            other_polygon = aircraft_polygon(
                other.pose, other_type, self.config.safety_margin_m
            )
            if polygons_intersect(polygon, other_polygon):
                return False
        return True

    def _path_envelope_clear(
        self,
        aircraft_id: str,
        path: tuple[Pose, ...],
        *,
        start_time: float,
        end_time: float,
        trajectory: tuple[TimedPose, ...] = (),
        tow_attached: bool = False,
        allow_reverse: bool = False,
    ) -> bool:
        """Check a moving aircraft's padded rectangle over its full trajectory.

        ``DeterministicMotionPlanner`` deliberately uses inexpensive circular
        centre-line obstacles to enumerate a small set of candidate paths.
        That approximation is not sufficient as the final physical gate: a
        long folded aircraft can sweep into a parked aircraft, an obstacle, or
        outside a concave deck boundary while its centre line remains clear.
        This method is therefore the authoritative action-mask check.  It uses
        the same 0.25 m envelope sampling convention as the external-adapter
        audit and also compares against concurrently reserved movements.
        """

        cache_key = self._movement_envelope_cache_key(
            aircraft_id,
            path,
            start_time=start_time,
            end_time=end_time,
            trajectory=trajectory,
            tow_attached=tow_attached,
            allow_reverse=allow_reverse,
        )
        cached = self._movement_envelope_cache.get(cache_key)
        if cached is not None:
            return cached

        def reject() -> bool:
            self._movement_envelope_cache[cache_key] = False
            return False

        if len(path) < 2:
            return reject()
        if allow_reverse and self.config.environment.motion_planner.curve_model is None:
            # Legacy polylines need a travel-direction gate.  Reeds-Shepp cusps
            # instead reverse travel while preserving continuous body heading.
            if not path_turns_valid(path, self.config.tow_max_turn_deg):
                return reject()

        samples = self._trajectory_validation_samples(
            path,
            trajectory,
            start_time=start_time,
            end_time=end_time,
            time_boundaries=tuple(
                value
                for reservation in self.reservation_table.active()
                for value in (
                    tuple(point.time_min for point in reservation.trajectory)
                    or (reservation.start_time, reservation.end_time)
                )
            ),
        )
        if len(samples) < 2:
            return reject()

        own_type = self.config.aircraft_types[self.aircraft[aircraft_id].definition.type_name]
        own_margin = self.config.safety_margin_m + (
            self.config.tow_collision_radius_m if tow_attached else 0.0
        )
        parked_footprints = []
        for other_id, other in self.aircraft.items():
            if (
                other_id == aircraft_id
                or other.pose is None
                or other.state != AircraftState.PARKED
            ):
                continue
            other_type = self.config.aircraft_types[other.definition.type_name]
            parked_footprints.append(aircraft_polygon(
                other.pose,
                other_type,
                self.config.safety_margin_m,
            ))
        fixed_obstacle_index = ShapelyObstacleIndex(self.config.deck_obstacles.values())
        parked_index = ShapelyObstacleIndex(parked_footprints)
        reservation_models = []
        for reservation in self.reservation_table.active():
            if reservation.aircraft_id == aircraft_id:
                continue
            other_type = self.config.aircraft_types[
                self.aircraft[reservation.aircraft_id].definition.type_name
            ]
            other_margin = self.config.safety_margin_m + (
                self.config.tow_collision_radius_m
                if reservation.purpose == "relocate"
                else 0.0
            )
            reservation_models.append((reservation, other_type, other_margin))
        for pose, time in samples:
            footprint = aircraft_polygon(pose, own_type, own_margin)
            if not shapely_contains_polygon(self.config.deck_polygon, footprint):
                return reject()
            if fixed_obstacle_index.intersects(footprint):
                return reject()

            # Aircraft that are not in a reservation are stationary obstacles.
            if parked_index.intersects(footprint):
                return reject()

            for reservation, other_type, other_margin in reservation_models:
                if time < reservation.start_time - 1e-9 or time > reservation.end_time + 1e-9:
                    continue
                other_pose = self._reservation_pose_at_time(reservation, time)
                if other_pose is None:
                    return reject()
                other_type = self.config.aircraft_types[
                    self.aircraft[reservation.aircraft_id].definition.type_name
                ]
                other_margin = self.config.safety_margin_m + (
                    self.config.tow_collision_radius_m
                    if reservation.purpose == "relocate"
                    else 0.0
                )
                other_footprint = aircraft_polygon(
                    other_pose,
                    other_type,
                    other_margin,
                )
                if shapely_intersects(footprint, other_footprint):
                    return reject()
        self._movement_envelope_cache[cache_key] = True
        return True

    def _movement_envelope_cache_key(
        self,
        aircraft_id: str,
        path: tuple[Pose, ...],
        *,
        start_time: float,
        end_time: float,
        trajectory: tuple[TimedPose, ...],
        tow_attached: bool,
        allow_reverse: bool,
    ) -> tuple[Any, ...]:
        """Capture all dynamic geometry used by `_path_envelope_clear`."""

        def pose_key(pose: Pose | None) -> tuple[float, float, float] | None:
            if pose is None:
                return None
            return (round(pose.x, 6), round(pose.y, 6), round(pose.heading_deg, 6))

        parked = tuple(
            (other_id, pose_key(other.pose), other.definition.type_name)
            for other_id, other in sorted(self.aircraft.items())
            if other_id != aircraft_id and other.state == AircraftState.PARKED
        )
        reservations = tuple(
            (
                reservation.aircraft_id,
                round(reservation.start_time, 6),
                round(reservation.end_time, 6),
                tuple(pose_key(pose) for pose in reservation.path),
                tuple(
                    (
                        round(pose.x, 6),
                        round(pose.y, 6),
                        round(pose.heading_deg, 6),
                        round(pose.time_min, 6),
                    )
                    for pose in reservation.trajectory
                ),
                reservation.purpose,
            )
            for reservation in self.reservation_table.active()
            if reservation.aircraft_id != aircraft_id
        )
        return (
            aircraft_id,
            tuple(pose_key(pose) for pose in path),
            tuple(
                (
                    round(pose.x, 6),
                    round(pose.y, 6),
                    round(pose.heading_deg, 6),
                    round(pose.time_min, 6),
                )
                for pose in trajectory
            ),
            round(start_time, 6),
            round(end_time, 6),
            tow_attached,
            allow_reverse,
            parked,
            reservations,
        )

    @staticmethod
    def _path_pose_at_fraction(path: tuple[Pose, ...], fraction: float) -> Pose:
        """Interpolate a constant-speed polyline with its travel heading."""

        segments = [
            distance((start.x, start.y), (end.x, end.y))
            for start, end in zip(path, path[1:])
        ]
        total = sum(segments)
        if total <= 1e-9:
            return path[-1]
        target = total * min(1.0, max(0.0, fraction))
        traversed = 0.0
        for start, end, length in zip(path, path[1:], segments):
            if length <= 1e-9:
                continue
            if traversed + length >= target - 1e-12:
                ratio = (target - traversed) / length
                return Pose(
                    start.x + (end.x - start.x) * ratio,
                    start.y + (end.y - start.y) * ratio,
                    heading_between(start, end),
                )
            traversed += length
        return path[-1]

    def _trajectory_validation_samples(
        self,
        path: tuple[Pose, ...],
        trajectory: tuple[TimedPose, ...],
        *,
        start_time: float,
        end_time: float,
        time_boundaries: tuple[float, ...] = (),
    ) -> tuple[tuple[Pose, float], ...]:
        """Densify a timed trajectory for conservative full-body validation."""

        if trajectory:
            if len(trajectory) < 2:
                return ()
            samples: list[tuple[Pose, float]] = []
            for left, right in zip(trajectory, trajectory[1:]):
                delta_time = right.time_min - left.time_min
                if delta_time < -1e-9:
                    return ()
                span = distance((left.x, left.y), (right.x, right.y))
                heading_span = abs(normalize_angle_deg(right.heading_deg - left.heading_deg))
                subdivisions = max(
                    1,
                    int(math.ceil(span / self._MOVEMENT_ENVELOPE_SAMPLE_SPACING_M)),
                    int(math.ceil(heading_span / 2.0)),
                )
                for index in range(subdivisions):
                    fraction = index / subdivisions
                    samples.append(
                        (
                            Pose(
                                left.x + (right.x - left.x) * fraction,
                                left.y + (right.y - left.y) * fraction,
                                (left.heading_deg + normalize_angle_deg(
                                    right.heading_deg - left.heading_deg
                                ) * fraction) % 360.0,
                            ),
                            left.time_min + delta_time * fraction,
                        )
                    )
                for boundary in time_boundaries:
                    if left.time_min - 1e-9 < boundary < right.time_min - 1e-9:
                        fraction = (boundary - left.time_min) / delta_time
                        samples.append((
                            Pose(
                                left.x + (right.x - left.x) * fraction,
                                left.y + (right.y - left.y) * fraction,
                                (left.heading_deg + normalize_angle_deg(
                                    right.heading_deg - left.heading_deg
                                ) * fraction) % 360.0,
                            ),
                            boundary,
                        ))
            samples.sort(key=lambda item: item[1])
            samples.append(
                (Pose(trajectory[-1].x, trajectory[-1].y, trajectory[-1].heading_deg), trajectory[-1].time_min)
            )
            return tuple(samples)

        total_length = sum(
            distance((start.x, start.y), (end.x, end.y))
            for start, end in zip(path, path[1:])
        )
        duration = end_time - start_time
        if total_length <= 1e-9 or duration <= 0:
            return ()
        sample_count = max(
            2,
            int(math.ceil(total_length / self._MOVEMENT_ENVELOPE_SAMPLE_SPACING_M)) + 1,
        )
        return tuple(
            (
                self._path_pose_at_fraction(path, index / (sample_count - 1)),
                start_time + duration * index / (sample_count - 1),
            )
            for index in range(sample_count)
        )

    @staticmethod
    def _reservation_pose_at_time(
        reservation: MovementReservation,
        time_min: float,
    ) -> Pose | None:
        """Interpolate an active reservation at an absolute simulation time."""

        if reservation.trajectory:
            points = reservation.trajectory
            if time_min < points[0].time_min - 1e-9 or time_min > points[-1].time_min + 1e-9:
                return None
            for left, right in zip(points, points[1:]):
                if time_min <= right.time_min + 1e-9:
                    interval = right.time_min - left.time_min
                    fraction = 1.0 if interval <= 1e-12 else (time_min - left.time_min) / interval
                    return Pose(
                        left.x + (right.x - left.x) * fraction,
                        left.y + (right.y - left.y) * fraction,
                        (left.heading_deg + normalize_angle_deg(
                            right.heading_deg - left.heading_deg
                        ) * fraction) % 360.0,
                    )
            last = points[-1]
            return Pose(last.x, last.y, last.heading_deg)
        duration = reservation.end_time - reservation.start_time
        if duration <= 0:
            return None
        return DeckOperationEnv._path_pose_at_fraction(
            reservation.path,
            min(1.0, max(0.0, (time_min - reservation.start_time) / duration)),
        )

    def _circular_obstacles(self, *, exclude: str) -> tuple[CircularObstacle, ...]:
        """Approximate parked aircraft as path-planner obstacles, excluding one."""

        obstacles: list[CircularObstacle] = []
        for aircraft_id, aircraft in self.aircraft.items():
            if aircraft_id == exclude or aircraft.pose is None or aircraft.state != AircraftState.PARKED:
                continue
            aircraft_type = self.config.aircraft_types[aircraft.definition.type_name]
            obstacles.append(
                CircularObstacle(
                    center=(aircraft.pose.x, aircraft.pose.y),
                    # Safety is applied once on the moving body, not again here.
                    radius_m=0.5 * aircraft_type.width_m,
                    owner=aircraft_id,
                )
            )
        return tuple(obstacles)

    def _polygon_occupied(self, polygon: tuple[tuple[float, float], ...], *, exclude: str) -> bool:
        """Whether a parked aircraft footprint intersects the supplied polygon."""

        for aircraft_id, aircraft in self.aircraft.items():
            if aircraft_id == exclude or aircraft.pose is None or aircraft.state != AircraftState.PARKED:
                continue
            aircraft_type = self.config.aircraft_types[aircraft.definition.type_name]
            footprint = aircraft_polygon(aircraft.pose, aircraft_type)
            if polygons_intersect(polygon, footprint):
                return True
        return False

    def _blocks_any_runway(self, aircraft_id: str) -> bool:
        """Whether an aircraft occupies configured or conservative runway clearance."""

        aircraft = self.aircraft[aircraft_id]
        if aircraft.pose is None:
            return False
        for runway in self.config.runways.values():
            aircraft_type = self.config.aircraft_types[aircraft.definition.type_name]
            footprint = aircraft_polygon(
                aircraft.pose,
                aircraft_type,
                self.config.safety_margin_m,
            )
            if polygons_intersect(footprint, runway.area_polygon):
                return True
        return False

    def _push_event(self, time: float, kind: EventKind, aircraft_id: str, **payload: Any) -> None:
        """Push a deterministically ordered event onto the simulation heap."""

        self.event_sequence += 1
        heapq.heappush(self.events, Event(time, self.event_sequence, kind, aircraft_id, payload))

    def _recovery_order(self, aircraft_id: str) -> int:
        """Return recovery order, placing non-recovery aircraft last."""

        return self.aircraft[aircraft_id].definition.recovery_order or 10**9

    def _validate_initial_layout(self) -> None:
        """Reject initial aircraft poses that violate placement constraints."""

        ids = [aid for aid, aircraft in self.aircraft.items() if aircraft.pose is not None]
        for aircraft_id in ids:
            aircraft = self.aircraft[aircraft_id]
            assert aircraft.pose is not None
            original_pose = aircraft.pose
            original_site = aircraft.site_id
            aircraft.pose = None
            aircraft.site_id = None
            try:
                if not self._position_free(aircraft_id, original_pose, original_site):
                    raise ValueError(f"initial placement for {aircraft_id} is outside the deck or collides")
            finally:
                aircraft.pose = original_pose
                aircraft.site_id = original_site

    def _is_success_terminal(self) -> bool:
        """Whether all required support work and launches are complete."""

        return (
            self.all_recovery_parked
            and all(self._support_complete(aid) for aid in self.aircraft)
            and all(
                self.aircraft[aid].state == AircraftState.LAUNCHED
                for aid in self.launch_aircraft_ids
            )
        )

    def _refresh_terminal_state(self) -> None:
        """Synchronize the episode done flag with success or deadlock state."""

        if self.deadlocked:
            self.done = True
        elif self._is_success_terminal():
            self.done = True

    def _mark_deadlock_if_stuck(self) -> None:
        """Transition to deadlock only at reset/step boundaries, never on query.

        ``legal_actions()`` remains a pure observation. This transition hook owns
        the side effect that historically occurred while merely listing actions.
        """

        if self.done:
            return
        if self.pending_arrivals:
            # A large sampled candidate pool makes exhaustive enumeration
            # expensive. A single reachable point is enough to prove this state
            # is not stuck.
            has_action = any(
                self._parking_actions_for_aircraft(
                    aircraft_id,
                    limit=self.config.environment.action_catalog.deadlock_parking_probe_limit,
                )
                for aircraft_id in sorted(self.pending_arrivals, key=self._recovery_order)
            )
        elif self.events:
            # ADVANCE is always legal when no arrived aircraft is waiting.
            has_action = True
        else:
            has_action = bool(self._collect_actions(prune_candidates=True))
        if not has_action:
            self.deadlocked = True
            self.done = True
            self.deadlock_reason = self._diagnose_deadlock()

    def _diagnose_deadlock(self) -> str:
        """Explain which operation phase has no remaining transition."""

        if self.pending_arrivals:
            return "no legal recovery parking site/path for arrived aircraft"
        if not self.events:
            if self.launch_barrier_open:
                return "launch barrier is open but no collision-free launch or relocation action exists"
            waiting = [f"{aid}:{task}" for (aid, task), value in self.tasks.items() if value.state != TaskState.DONE]
            if waiting:
                return "unfinished support tasks have no valid resource/precedence action: " + ", ".join(waiting)
            return "no event or valid action remains before launch completion"
        return "no valid action is available"

    def summary(self) -> dict[str, Any]:
        """Return the complete human- and visualization-oriented episode report."""

        environment_parameters = asdict(self.config.environment)
        if not self.config.environment.recovery_parking_zones:
            environment_parameters.pop("recovery_parking_zones", None)
        if not self.config.environment.parking_reachability_check:
            environment_parameters.pop("parking_reachability_check", None)
        if not self.config.environment.integrated_action_mask:
            environment_parameters.pop("integrated_action_mask", None)
        if not self.config.environment.enforce_full_aircraft_envelope:
            # Preserve the frozen V1 schedule payload for existing profiles.
            environment_parameters.pop("enforce_full_aircraft_envelope", None)
        if self.config.environment.motion_planner.planner_mode is None:
            legacy_motion = environment_parameters["motion_planner"]
            for key in (
                "planner_mode",
                "path_grid_resolution_m",
                "heading_resolution_deg",
                "motion_primitive_length_m",
                "steer_angles_deg",
                "hybrid_max_expansions",
                "goal_position_tolerance_m",
                "goal_heading_tolerance_deg",
                "sipp_time_step_min",
                "sipp_max_time_min",
                "sipp_heuristic_weight",
                "sipp_rotation_speed_deg_s",
                "curve_model",
                "curve_step_m",
                "rrt_max_iterations",
                "rrt_expansion_step_m",
                "rrt_goal_connection_interval",
                "rrt_goal_sample_rate",
            ):
                legacy_motion.pop(key, None)
        if self.config.environment.motion_planner.planner_mode != "curve_rrt":
            non_rrt_motion = environment_parameters["motion_planner"]
            for key in (
                "rrt_max_iterations",
                "rrt_expansion_step_m",
                "rrt_goal_connection_interval",
                "rrt_goal_sample_rate",
            ):
                non_rrt_motion.pop(key, None)

        hard_constraints: dict[str, Any] = {
            "pre_recovery_deck_nonempty": True,
            "relocation_after_all_recovery": True,
            "relocation_requires_configured_tasks": True,
            "relocation_zone_sequence_enforced": True,
            "post_relocation_tasks_enforced": True,
            "support_forbidden_while_moving": True,
            "configured_support_task_precedence_enforced": True,
            "launch_requires_all_launch_aircraft_ins": True,
            "launch_motion_mode": "taxi_only",
            "launch_final_heading_alignment": True,
        }
        configured_parameters: dict[str, Any] = {
            "support_enabled_operations": list(self.config.support_enabled_operations),
            "scenario_generation_seed": self.config.generation_seed,
            "task_resources": dict(self.config.task_resources),
            "task_duration_rules": {
                "fuel": {
                    "base_min": self.config.fuel_base_min,
                    "per_ton_min": self.config.fuel_per_ton_min,
                },
                "weapon_by_type_min": dict(self.config.weapon_duration_by_type_min),
                "ins_fixed_min": self.config.ins_duration_min,
                **(
                    {"fixed_by_task_min": dict(self.config.task_fixed_duration_min)}
                    if self.config.task_fixed_duration_min
                    else {}
                ),
            },
            "environment": environment_parameters,
            "support_task_precedence": {
                task: list(predecessors)
                for task, predecessors in self.config.support_task_precedence.items()
            },
            "recovery_interval_min": self.config.recovery_interval_min,
            "recovery_max_turn_deg": self.config.recovery_max_turn_deg,
            "recovery_initial_straight_m": self.config.recovery_initial_straight_m,
            "launch_max_turn_deg": self.config.launch_max_turn_deg,
            "launch_final_straight_m": self.config.launch_final_straight_m,
            "max_concurrent_launch_taxi": self.config.max_concurrent_launch_taxi,
            "parking_lookahead_depth": self.config.parking_lookahead_depth,
            "parking_sampling_enabled": self.config.parking_sampling_enabled,
            "parking_samples_per_zone": self.config.parking_samples_per_zone,
            "parking_sampling_seed": self.config.parking_sampling_seed,
            "parking_sampling_zone_headings_deg": dict(
                self.config.parking_sampling_zone_headings_deg
            ),
            "parking_sampling_zone_id_prefixes": dict(
                self.config.parking_sampling_zone_id_prefixes
            ),
            "max_parking_targets": self.config.max_parking_targets,
            "tow_speed_mps": self.config.tow_speed_mps,
            "tow_collision_radius_m": self.config.tow_collision_radius_m,
            "tow_max_turn_deg": self.config.tow_max_turn_deg,
            "resource_capacities": dict(self.config.resources),
        }
        if self.config.tow_wheelbase_m is not None:
            configured_parameters["tow_wheelbase_m"] = self.config.tow_wheelbase_m
        if self.config.environment.motion_planner.curve_model is not None:
            hard_constraints["minimum_turn_radius_enforced"] = True
            configured_parameters["minimum_turn_radii_m"] = {
                name: {
                    "recovery": minimum_turn_radius_m(
                        aircraft_type.wheelbase_m, self.config.recovery_max_turn_deg
                    ),
                    "launch": minimum_turn_radius_m(
                        aircraft_type.wheelbase_m, self.config.launch_max_turn_deg
                    ),
                    "tow": minimum_turn_radius_m(
                        self.config.tow_wheelbase_m
                        if self.config.tow_wheelbase_m is not None
                        else aircraft_type.wheelbase_m,
                        self.config.tow_max_turn_deg,
                    ),
                }
                for name, aircraft_type in self.config.aircraft_types.items()
            }
        if self.config.environment.motion_planner.planner_mode == "hybrid_astar":
            hard_constraints.update({
                "all_aircraft_motion_uses_hybrid_astar": True,
                "full_aircraft_swept_envelope_validation": True,
                "time_space_trajectory_reservations": True,
                "invalid_action_attempts_zero": self.invalid_action_attempts == 0,
            })
            configured_parameters.update({
                "parking_sampling_grid_spacing_m": self.config.parking_sampling_grid_spacing_m,
                "aircraft_wheelbases_m": {
                    name: aircraft_type.wheelbase_m
                    for name, aircraft_type in self.config.aircraft_types.items()
                },
                "motion_planning": dict(self.motion_planner_metrics),
                "invalid_action_attempts": self.invalid_action_attempts,
            })
        elif self.config.environment.motion_planner.planner_mode == "sipp_grid":
            hard_constraints.update({
                "towing_uses_sipp_grid": True,
                "full_aircraft_swept_envelope_validation": True,
                "time_space_trajectory_reservations": True,
                "invalid_action_attempts_zero": self.invalid_action_attempts == 0,
            })
            configured_parameters.update({
                "motion_planning": dict(self.motion_planner_metrics),
                "invalid_action_attempts": self.invalid_action_attempts,
            })
        elif self.config.environment.motion_planner.planner_mode == "curve_rrt":
            hard_constraints.update({
                "all_aircraft_motion_uses_curve_rrt": True,
                "dubins_forward_and_reeds_shepp_reverse": True,
                "full_aircraft_swept_envelope_validation": True,
                "time_space_trajectory_reservations": True,
                "invalid_action_attempts_zero": self.invalid_action_attempts == 0,
            })
            configured_parameters.update({
                "motion_planning": dict(self.motion_planner_metrics),
                "rrt_seed": self.planner.seed,
                "invalid_action_attempts": self.invalid_action_attempts,
            })

        return {
            "contract": SCHEDULE_CONTRACT,
            "schema_version": SCHEDULE_SCHEMA_VERSION,
            "scenario_fingerprint": scenario_fingerprint(self.config),
            "scenario": self.config.name,
            "status": "deadlock" if self.deadlocked else ("complete" if self.done else "running"),
            "time_min": round(self.time_min, 4),
            "makespan_min": round(self.makespan_min, 4) if self.makespan_min is not None else None,
            "recovery_completed_at_min": (
                round(self.recovery_completed_at, 4) if self.recovery_completed_at is not None else None
            ),
            "launch_barrier_open": self.launch_barrier_open,
            "deadlock_reason": self.deadlock_reason,
            "hard_constraints": hard_constraints,
            "configured_parameters": configured_parameters,
            "aircraft": {
                aid: {
                    "state": runtime.state.value,
                    "site": runtime.site_id,
                    "recovered_at": runtime.recovered_at,
                    "relocated_at": runtime.relocated_at,
                    "launched_at": runtime.launched_at,
                    "launch_required": runtime.definition.launch_required,
                }
                for aid, runtime in self.aircraft.items()
            },
            "records": [record.as_dict() for record in sorted(self.records, key=lambda x: (x.start_min, x.aircraft_id))],
        }

    def state_snapshot(self) -> dict[str, Any]:
        """Return a detached diagnostic dictionary for logs and ad-hoc tooling.

        Agents should consume :meth:`observe` instead; unlike this human-oriented
        representation, ``EnvState`` has a stable typed contract.
        """

        return {
            "time_min": self.time_min,
            "aircraft": {aid: asdict(value) for aid, value in self.aircraft.items()},
            "tasks": {f"{aid}:{task}": asdict(value) for (aid, task), value in self.tasks.items()},
            "resources_in_use": dict(self.resources_in_use),
            "pending_arrivals": sorted(self.pending_arrivals),
            "runway_available_at": dict(self.runway_available_at),
        }
