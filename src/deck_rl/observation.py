from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .domain import Action, ActionKind, AircraftState, TaskState, TASK_ORDER
from .interface import EnvState


AIRCRAFT_FEATURE_DIM = 16
TASK_FEATURE_DIM = 12
RESOURCE_FEATURE_DIM = 4
SITE_FEATURE_DIM = 8
RUNWAY_FEATURE_DIM = 11
GLOBAL_FEATURE_DIM = 14
ACTION_FEATURE_DIM = 34


def _category_features(value: str, known_values: tuple[str, ...]) -> list[float]:
    """Encode open-ended categories without changing trained model dimensions.

    V1 values keep their original one-hot representation. Configuration-only
    values receive a deterministic, non-zero hash embedding.
    """

    if value in known_values:
        return [float(value == known) for known in known_values]
    digest = sha256(value.encode("utf-8")).digest()
    return [(digest[index] + 1) / 256.0 for index in range(len(known_values))]


def _category_scalar(value: str, known_values: tuple[str, ...]) -> float:
    if value in known_values:
        return known_values.index(value) / max(1, len(known_values) - 1)
    return (sha256(value.encode("utf-8")).digest()[0] + 1) / 256.0


def _legacy_type_slots(type_names: list[str]) -> tuple[str, str, str]:
    slots = tuple(type_names[:3])
    while len(slots) < 3:
        slots += (f"__unused_type_{len(slots)}",)
    return slots


@dataclass(frozen=True)
class GraphObservation:
    aircraft: np.ndarray
    tasks: np.ndarray
    resources: np.ndarray
    sites: np.ndarray
    runways: np.ndarray
    task_owner: np.ndarray
    global_features: np.ndarray
    action_features: np.ndarray
    action_aircraft_index: np.ndarray
    action_task_index: np.ndarray
    action_site_index: np.ndarray
    action_runway_index: np.ndarray


def build_observation(state: EnvState, actions: list[Action] | tuple[Action, ...]) -> GraphObservation:
    """Encode a public environment snapshot and its current action catalog.

    The encoder intentionally depends only on :class:`EnvState`; it cannot read
    or mutate the simulator's runtime containers.
    """

    min_x, min_y, max_x, max_y = state.deck_bounds_m
    width, height = max_x - min_x, max_y - min_y

    def normalize_xy(x: float, y: float) -> tuple[float, float]:
        return (x - min_x) / max(width, 1.0), (y - min_y) / max(height, 1.0)
    aircraft_ids = [item.id for item in state.aircraft]
    aircraft_index = {aid: index for index, aid in enumerate(aircraft_ids)}
    type_names = list(state.aircraft_type_names)

    aircraft_rows: list[list[float]] = []
    for aid in aircraft_ids:
        runtime = state.aircraft_by_id(aid)
        aircraft_state = [float(runtime.state == value) for value in AircraftState]
        type_onehot = _category_features(
            runtime.type_name,
            _legacy_type_slots(type_names),
        )
        task_values = [task for task in state.tasks if task.aircraft_id == aid]
        progress = (
            sum(task.state == TaskState.DONE for task in task_values) / len(task_values) if task_values else 1.0
        )
        x, y = normalize_xy(runtime.pose.x, runtime.pose.y) if runtime.pose else (0.0, 0.0)
        order = (runtime.recovery_order or 0) / max(1, len(state.recovery_aircraft_ids))
        row = aircraft_state + type_onehot + [
            float(runtime.launch_required),
            float(runtime.movable),
            float(runtime.fixed),
            x,
            y,
            progress,
            order,
            min(1.0, len(runtime.active_tasks) / 2.0),
        ]
        aircraft_rows.append(row[:AIRCRAFT_FEATURE_DIM])

    task_rows: list[list[float]] = []
    owners: list[int] = []
    for task in state.tasks:
        aid, task_type = task.aircraft_id, task.task_type
        task_onehot = _category_features(task_type, TASK_ORDER)
        state_onehot = [float(task.state == value) for value in TaskState]
        remaining = 0.0 if task.state == TaskState.DONE else task.duration_min
        task_rows.append(
            task_onehot
            + state_onehot
            + [
                task.duration_min / 30.0,
                remaining / 30.0,
                float(state.aircraft_by_id(aid).launch_required),
                float(task.ready),
                float(task.state == TaskState.RUNNING),
            ]
        )
        owners.append(aircraft_index[aid])

    resource_rows: list[list[float]] = []
    for resource in state.resources:
        capacity = resource.capacity
        in_use = resource.in_use
        resource_rows.append(
            [
                capacity / 8.0,
                in_use / max(1, capacity),
                (capacity - in_use) / max(1, capacity),
                min(1.0, resource.pending_tasks / max(1, len(state.tasks))),
            ]
        )

    zone_names = ("bow_recovery", "stern_transition", "starboard_transition")
    site_rows: list[list[float]] = []
    for site in state.sites:
        site_rows.append(
            [
                *normalize_xy(site.pose.x, site.pose.y),
                *_category_features(site.zone, zone_names),
                float(site.id in state.occupied_site_ids),
                float(site.id in state.reserved_site_ids),
                site.pose.heading_deg / 180.0,
            ]
        )

    runway_rows: list[list[float]] = []
    for runway in state.runways:
        radians = np.deg2rad(runway.pose.heading_deg)
        entry_x, entry_y = normalize_xy(runway.entry_pose.x, runway.entry_pose.y)
        exit_x, exit_y = normalize_xy(runway.pose.x, runway.pose.y)
        runway_length = np.hypot(
            runway.pose.x - runway.entry_pose.x,
            runway.pose.y - runway.entry_pose.y,
        )
        runway_rows.append(
            [
                entry_x,
                entry_y,
                exit_x,
                exit_y,
                float(np.sin(radians)),
                float(np.cos(radians)),
                max(0.0, state.runway_available_time(runway.id) - state.time_min) / 10.0,
                float(runway.kind == "bow"),
                runway.launch_duration_min / 5.0,
                runway_length / max(width, 1.0),
                runway.width_m / max(height, 1.0),
            ]
        )

    total_tasks = max(1, len(state.tasks))
    total_aircraft = max(1, len(state.aircraft))
    recovery_count = len(state.recovery_aircraft_ids)
    initial_count = len(state.aircraft) - recovery_count
    launch_count = len(state.launch_aircraft_ids)
    fixed_count = sum(item.fixed for item in state.aircraft)
    movable_nonlaunch_count = sum(item.movable and not item.launch_required for item in state.aircraft)
    global_features = np.asarray(
        [
            state.time_min / state.max_time_min,
            float(state.all_recovery_parked),
            float(state.launch_barrier_open),
            len(state.pending_arrivals) / max(1, len(state.recovery_aircraft_ids)),
            sum(task.state == TaskState.DONE for task in state.tasks) / total_tasks,
            sum(state.aircraft_by_id(aid).state == AircraftState.LAUNCHED for aid in state.launch_aircraft_ids)
            / max(1, len(state.launch_aircraft_ids)),
            state.active_movement_count / max(1, len(state.aircraft)),
            state.pending_event_count / max(1, len(state.tasks) + len(state.aircraft)),
            len(state.aircraft) / 10.0,
            recovery_count / 10.0,
            initial_count / 10.0,
            launch_count / 10.0,
            fixed_count / total_aircraft,
            movable_nonlaunch_count / total_aircraft,
        ],
        dtype=np.float32,
    )

    action_rows = np.stack([
        _action_features(state, action, state.deck_bounds_m, type_names)
        for action in actions
    ])
    task_index = {
        (task.aircraft_id, task.task_type): index
        for index, task in enumerate(state.tasks)
    }
    site_index = {site.id: index for index, site in enumerate(state.sites)}
    runway_index = {runway.id: index for index, runway in enumerate(state.runways)}
    return GraphObservation(
        aircraft=np.asarray(aircraft_rows, dtype=np.float32),
        tasks=np.asarray(task_rows, dtype=np.float32).reshape(-1, TASK_FEATURE_DIM),
        resources=np.asarray(resource_rows, dtype=np.float32).reshape(-1, RESOURCE_FEATURE_DIM),
        sites=np.asarray(site_rows, dtype=np.float32).reshape(-1, SITE_FEATURE_DIM),
        runways=np.asarray(runway_rows, dtype=np.float32).reshape(-1, RUNWAY_FEATURE_DIM),
        task_owner=np.asarray(owners, dtype=np.int64),
        global_features=global_features,
        action_features=action_rows.astype(np.float32),
        action_aircraft_index=np.asarray(
            [aircraft_index.get(action.aircraft_id, -1) for action in actions],
            dtype=np.int64,
        ),
        action_task_index=np.asarray(
            [task_index.get((action.aircraft_id, action.task_type), -1) for action in actions],
            dtype=np.int64,
        ),
        action_site_index=np.asarray(
            [site_index.get(action.target_id, -1) for action in actions],
            dtype=np.int64,
        ),
        action_runway_index=np.asarray(
            [runway_index.get(action.target_id, -1) for action in actions],
            dtype=np.int64,
        ),
    )


def _action_features(
    state: EnvState,
    action: Action,
    bounds: tuple[float, float, float, float],
    type_names: list[str],
) -> np.ndarray:
    min_x, min_y, max_x, max_y = bounds
    width, height = max_x - min_x, max_y - min_y

    def normalize_xy(x: float, y: float) -> tuple[float, float]:
        return (x - min_x) / max(width, 1.0), (y - min_y) / max(height, 1.0)

    values = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32)
    macro = list(ActionKind).index(action.kind)
    values[macro] = 1.0
    if action.aircraft_id:
        aircraft = state.aircraft_by_id(action.aircraft_id)
        values[5:8] = _category_features(
            aircraft.type_name,
            _legacy_type_slots(type_names),
        )
        values[8] = float(aircraft.launch_required)
        values[9] = float(aircraft.movable)
        values[10] = float(aircraft.support_complete)
        values[11] = float(aircraft.pose is not None)
        if aircraft.pose:
            values[12], values[13] = normalize_xy(aircraft.pose.x, aircraft.pose.y)
    if action.task_type:
        values[14:18] = _category_features(action.task_type, TASK_ORDER)
    site_ids = {site.id for site in state.sites}
    runway_ids = {runway.id for runway in state.runways}
    if action.target_id in site_ids:
        site = state.site_by_id(action.target_id)
        pose = action.target_pose or site.pose
        values[23] = _category_scalar(
            site.zone,
            ("bow_recovery", "stern_transition", "starboard_transition"),
        )
    elif action.target_id in runway_ids:
        runway = state.runway_by_id(action.target_id)
        pose = runway.entry_pose
        values[23] = 1.0 if runway.kind == "bow" else 0.5
    else:
        pose = None
    if pose:
        radians = np.deg2rad(pose.heading_deg)
        values[18], values[19] = normalize_xy(pose.x, pose.y)
        values[20] = np.sin(radians)
        values[21] = np.cos(radians)
    values[22] = action.duration_min / 60.0
    diagonal = max(float(np.hypot(width, height)), 1.0)
    if len(action.path) >= 2:
        values[24] = min(
            2.0,
            sum(
                float(np.hypot(right.x - left.x, right.y - left.y))
                for left, right in zip(action.path, action.path[1:])
            )
            / diagonal,
        )
    if action.aircraft_id:
        aircraft = state.aircraft_by_id(action.aircraft_id)
        values[25] = (aircraft.recovery_order or 0) / max(1, len(state.recovery_aircraft_ids))
        own_tasks = [task for task in state.tasks if task.aircraft_id == action.aircraft_id]
        values[26] = (
            sum(task.state != TaskState.DONE for task in own_tasks) / len(own_tasks)
            if own_tasks
            else 0.0
        )
    if pose:
        distances = [
            float(np.hypot(item.pose.x - pose.x, item.pose.y - pose.y))
            for item in state.aircraft
            if item.pose is not None and item.id != action.aircraft_id
        ]
        values[27] = min(distances, default=diagonal) / diagonal
        values[28] = sum(distance <= 30.0 for distance in distances) / max(1, len(state.aircraft) - 1)
    if action.target_id in site_ids:
        values[29] = float(getattr(state.site_by_id(action.target_id), "source", "anchor") == "sampled")
    if action.aircraft_id:
        aircraft = state.aircraft_by_id(action.aircraft_id)
        own_tasks = [task for task in state.tasks if task.aircraft_id == action.aircraft_id]
        values[30] = min(
            2.0,
            sum(task.duration_min for task in own_tasks if task.state != TaskState.DONE) / 60.0,
        )
        values[33] = (aircraft.recovered_at or 0.0) / max(state.max_time_min, 1.0)
    if pose:
        transition_distances = [
            float(np.hypot(site.pose.x - pose.x, site.pose.y - pose.y))
            for site in state.sites
            if site.zone in {"stern_transition", "starboard_transition"}
        ]
        runway_distances = [
            float(np.hypot(runway.entry_pose.x - pose.x, runway.entry_pose.y - pose.y))
            for runway in state.runways
        ]
        values[31] = min(transition_distances, default=diagonal) / diagonal
        values[32] = min(runway_distances, default=diagonal) / diagonal
    return values
