"""Heterogeneous entity-graph observation for the integrated decision layer.

The legacy :mod:`deck_rl.observation` encoder keeps parallel entity arrays and
was frozen with the V1 checkpoint contract.  This module adds an explicit
entity graph:

* nodes for aircraft, tasks, sites, zones, corridors, runways, resources and a
  global summary;
* typed directed edges for task ownership/precedence, aircraft parking,
  site-zone membership, zone-corridor access, corridor blocking, resource
  demand and global context;
* action features with explicit pointers into the node array.

Only immutable :class:`EnvState` values and the declared layout graph are read.
Features never hash entity names: renaming a site cannot change its encoding.
Dynamic reachability is recorded only when a :class:`ReachabilityIndex` is
supplied; otherwise the action's existence and planned duration are the
authoritative reachability evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .domain import Action, ActionKind, AircraftState, Pose, SiteRole, TaskState, TASK_ORDER
from .interface import EnvState
from .layout import KIND_CORRIDOR, KIND_RUNWAY, KIND_SITE, KIND_ZONE, LayoutGraph, LayoutNode
from .reachability import ReachabilityIndex

__all__ = [
    "EDGE_TYPE_NAMES",
    "NODE_FEATURE_DIMS",
    "NODE_TYPE_NAMES",
    "HeteroGraphObservation",
    "build_graph_observation",
]

GRAPH_SCHEMA_VERSION = 1

NODE_TYPE_NAMES = (
    "aircraft",
    "task",
    "site",
    "zone",
    "corridor",
    "runway",
    "resource",
    "global",
)
NODE_TYPE_INDEX = {name: index for index, name in enumerate(NODE_TYPE_NAMES)}

EDGE_TYPE_NAMES = (
    "task_owns_aircraft",
    "task_precedes",
    "aircraft_at_site",
    "site_in_zone",
    "zone_access_corridor",
    "corridor_blocks_zone",
    "task_requires_resource",
    "entity_global",
    "global_entity",
)
EDGE_TYPE_INDEX = {name: index for index, name in enumerate(EDGE_TYPE_NAMES)}

_NODE_ROLE_ORDER = (
    SiteRole.RECOVERY_SLOT,
    SiteRole.SUPPORT_SLOT,
    SiteRole.RELOCATION_TARGET,
    SiteRole.LAUNCH_STAGING,
    SiteRole.TOW_STAGING,
    SiteRole.CORRIDOR,
    SiteRole.RECOVERY_ENTRY,
    SiteRole.RUNWAY_ENTRY,
)

NODE_FEATURE_DIMS = {
    "aircraft": 18,
    "task": 13,
    "site": 24,
    "zone": 16,
    "corridor": 10,
    "runway": 12,
    "resource": 4,
    "global": 18,
}
MAX_NODE_FEATURE_DIM = max(NODE_FEATURE_DIMS.values())
ACTION_FEATURE_DIM = 29


@dataclass(frozen=True)
class HeteroGraphObservation:
    """One immutable graph-and-action snapshot consumed by :class:`HGATPolicy`."""

    schema_version: int
    node_features: np.ndarray  # [N, MAX_NODE_FEATURE_DIM], zero padded by type
    node_type_ids: np.ndarray  # [N]
    node_names: tuple[str, ...]
    edge_index: np.ndarray  # [2, E]
    edge_type_ids: np.ndarray  # [E]
    action_features: np.ndarray  # [A, ACTION_FEATURE_DIM]
    action_target_index: np.ndarray  # [A]
    action_aircraft_index: np.ndarray  # [A]
    action_task_index: np.ndarray  # [A]
    action_resource_index: np.ndarray  # [A]
    action_labels: tuple[str, ...]
    type_slices: tuple[tuple[str, int, int], ...]

    def slice_for(self, node_type: str) -> tuple[int, int]:
        for name, start, stop in self.type_slices:
            if name == node_type:
                return start, stop
        raise KeyError(node_type)

    @property
    def node_count(self) -> int:
        return int(self.node_type_ids.shape[0])

    @property
    def action_count(self) -> int:
        return int(self.action_features.shape[0])


def build_graph_observation(
    state: EnvState,
    actions: tuple[Action, ...] | list[Action],
    layout: LayoutGraph,
    reachability: ReachabilityIndex | None = None,
    schema_version: int = GRAPH_SCHEMA_VERSION,
) -> HeteroGraphObservation:
    """Encode one public state and its candidate actions as a typed entity graph."""

    if schema_version != GRAPH_SCHEMA_VERSION:
        raise ValueError(f"unsupported graph schema_version {schema_version}")

    bounds = state.deck_bounds_m
    width = max(bounds[2] - bounds[0], 1.0)
    height = max(bounds[3] - bounds[1], 1.0)
    diagonal = max(float(np.hypot(width, height)), 1.0)

    def normalize_xy(x: float, y: float) -> tuple[float, float]:
        return (x - bounds[0]) / width, (y - bounds[1]) / height

    type_names = list(state.aircraft_type_names)
    aircraft_ids = [item.id for item in state.aircraft]
    aircraft_index = {aid: index for index, aid in enumerate(aircraft_ids)}

    node_names: list[str] = []
    node_type_ids: list[int] = []
    rows: list[list[float]] = []
    slices: list[tuple[str, int, int]] = []

    def start_type(name: str) -> int:
        start = len(node_names)
        slices.append((name, start, -1))
        return start

    def add_node(name: str, node_type: str, features: list[float]) -> int:
        index = len(node_names)
        node_names.append(name)
        node_type_ids.append(NODE_TYPE_INDEX[node_type])
        padded = features + [0.0] * (MAX_NODE_FEATURE_DIM - len(features))
        rows.append(padded[:MAX_NODE_FEATURE_DIM])
        return index

    def close_type(name: str, start: int) -> None:
        slices[-1] = (name, start, len(node_names))

    # ------------------------------------------------------------- aircraft
    start = start_type("aircraft")
    aircraft_nodes: dict[str, int] = {}
    for view in state.aircraft:
        task_values = [task for task in state.tasks if task.aircraft_id == view.id]
        progress = (
            sum(task.state == TaskState.DONE for task in task_values) / len(task_values)
            if task_values
            else 1.0
        )
        x, y = normalize_xy(view.pose.x, view.pose.y) if view.pose else (0.0, 0.0)
        order = (view.recovery_order or 0) / max(1, len(state.recovery_aircraft_ids))
        features = (
            [float(view.state == value) for value in AircraftState]
            + [float(view.type_name == name) for name in type_names]
            + [
                float(view.launch_required),
                float(view.movable),
                float(view.fixed),
                x,
                y,
                progress,
                order,
                min(1.0, len(view.active_tasks) / 2.0),
                (view.recovered_at or 0.0) / max(state.max_time_min, 1.0),
                float(view.support_complete),
            ]
        )
        aircraft_nodes[view.id] = add_node(
            f"aircraft:{view.id}", "aircraft", features
        )
    close_type("aircraft", start)

    # ----------------------------------------------------------------- tasks
    start = start_type("task")
    task_nodes: dict[tuple[str, str], int] = {}
    for task in state.tasks:
        remaining = 0.0 if task.state == TaskState.DONE else task.duration_min
        features = (
            [float(task.task_type == name) for name in TASK_ORDER]
            + [float(task.state == value) for value in TaskState]
            + [
                task.duration_min / 30.0,
                remaining / 30.0,
                float(task.ready),
                float(state.aircraft_by_id(task.aircraft_id).launch_required),
                float(task.state == TaskState.RUNNING),
                min(1.0, len(task.predecessors) / 3.0),
            ]
        )
        task_nodes[(task.aircraft_id, task.task_type)] = add_node(
            f"task:{task.aircraft_id}:{task.task_type}", "task", features
        )
    close_type("task", start)

    # ----------------------------------------------------------------- sites
    start = start_type("site")
    zone_occupancy: dict[str, int] = {}
    for site in state.sites:
        zone_occupancy[site.zone] = zone_occupancy.get(site.zone, 0) + int(
            site.id in state.occupied_site_ids
        )
    site_nodes: dict[str, int] = {}
    recovery_entry = layout.entry_node(SiteRole.RECOVERY_ENTRY).pose
    for site in state.sites:
        node = layout.nodes.get(site.id)
        x, y = normalize_xy(site.pose.x, site.pose.y)
        radians = np.deg2rad(site.pose.heading_deg)
        if node is not None:
            roles = node.roles
            supported = node.supported_types
            conflicts = node.corridor_conflicts
            access = node.access_corridors
            capacity = node.capacity
            zone_capacity = layout.zone_capacity(site.zone)
        else:
            roles = frozenset()
            supported = frozenset()
            conflicts = frozenset()
            access = frozenset()
            capacity = 0
            zone_capacity = 0
        occupancy = zone_occupancy.get(site.zone, 0)
        entry_distance = float(
            np.hypot(site.pose.x - recovery_entry.x, site.pose.y - recovery_entry.y)
        ) / diagonal
        features = (
            [x, y, float(np.sin(radians)), float(np.cos(radians))]
            + [float(role in roles) for role in _NODE_ROLE_ORDER]
            + [
                capacity / 4.0,
                *[float(name in supported) for name in type_names],
                float(site.id in state.occupied_site_ids),
                float(site.id in state.reserved_site_ids),
                len(conflicts) / 3.0,
                len(access) / 3.0,
                zone_capacity / 12.0,
                occupancy / max(1, zone_capacity),
                entry_distance,
                len(supported) / max(1, len(type_names)),
            ]
        )
        site_nodes[site.id] = add_node(f"site:{site.id}", "site", features)
    close_type("site", start)

    # ----------------------------------------------------------------- zones
    start = start_type("zone")
    zone_nodes: dict[str, int] = {}
    zone_names = sorted(
        node.zone for node in layout.nodes.values()
        if node.kind == KIND_ZONE and node.zone is not None
    )
    for zone in zone_names:
        node = layout.nodes[f"{KIND_ZONE}:{zone}"]
        x, y = normalize_xy(node.pose.x, node.pose.y)
        site_count = sum(1 for site in state.sites if site.zone == zone)
        occupied = zone_occupancy.get(zone, 0)
        features = (
            [x, y, node.capacity / 12.0, occupied / max(1, node.capacity)]
            + [float(role in node.roles) for role in _NODE_ROLE_ORDER]
            + [
                len(node.access_corridors) / 3.0,
                site_count / 128.0,
                occupied / max(1, node.capacity),
                0.0,
            ]
        )
        zone_nodes[zone] = add_node(f"zone:{zone}", "zone", features)
    close_type("zone", start)

    # ------------------------------------------------------------- corridors
    start = start_type("corridor")
    corridor_nodes: dict[str, int] = {}
    corridor_names = sorted(
        node.node_id for node in layout.nodes.values() if node.kind == KIND_CORRIDOR
    )
    for corridor_id in corridor_names:
        node = layout.nodes[corridor_id]
        x, y = normalize_xy(node.pose.x, node.pose.y)
        radians = np.deg2rad(node.pose.heading_deg)
        blocks = [item for item in node.blocks if layout.nodes[item].kind == KIND_ZONE]
        served = sorted(
            zone for zone, zone_node in zone_nodes.items()
            if corridor_id in layout.nodes[f"{KIND_ZONE}:{zone}"].access_corridors
        )
        features = [
            x,
            y,
            float(np.sin(radians)),
            float(np.cos(radians)),
            node.capacity / 5.0,
            len(blocks) / 3.0,
            len(served) / 3.0,
            0.0,
            0.0,
            0.0,
        ]
        corridor_nodes[corridor_id] = add_node(corridor_id, "corridor", features)
    close_type("corridor", start)

    # --------------------------------------------------------------- runways
    start = start_type("runway")
    runway_nodes: dict[str, int] = {}
    for runway in state.runways:
        entry_x, entry_y = normalize_xy(runway.entry_pose.x, runway.entry_pose.y)
        exit_x, exit_y = normalize_xy(runway.pose.x, runway.pose.y)
        radians = np.deg2rad(runway.pose.heading_deg)
        delay = max(0.0, state.runway_available_time(runway.id) - state.time_min)
        entry_distance = float(
            np.hypot(runway.entry_pose.x - recovery_entry.x, runway.entry_pose.y - recovery_entry.y)
        ) / diagonal
        features = [
            entry_x,
            entry_y,
            exit_x,
            exit_y,
            float(np.sin(radians)),
            float(np.cos(radians)),
            delay / 10.0,
            runway.launch_duration_min / 5.0,
            runway.width_m / max(height, 1.0),
            float(runway.kind == "bow"),
            entry_distance,
            0.0,
        ]
        runway_nodes[runway.id] = add_node(f"runway:{runway.id}", "runway", features)
    close_type("runway", start)

    # ------------------------------------------------------------- resources
    start = start_type("resource")
    resource_nodes: dict[str, int] = {}
    for resource in state.resources:
        capacity = max(1, resource.capacity)
        features = [
            resource.capacity / 8.0,
            resource.in_use / capacity,
            (resource.capacity - resource.in_use) / capacity,
            min(1.0, resource.pending_tasks / max(1, len(state.tasks))),
        ]
        resource_nodes[resource.name] = add_node(
            f"resource:{resource.name}", "resource", features
        )
    close_type("resource", start)

    # ---------------------------------------------------------------- global
    start = start_type("global")
    total_tasks = max(1, len(state.tasks))
    recovery_count = max(1, len(state.recovery_aircraft_ids))
    global_features = [
        state.time_min / max(state.max_time_min, 1.0),
        float(state.all_recovery_parked),
        float(state.launch_barrier_open),
        len(state.pending_arrivals) / recovery_count,
        sum(task.state == TaskState.DONE for task in state.tasks) / total_tasks,
        sum(
            state.aircraft_by_id(aid).state == AircraftState.LAUNCHED
            for aid in state.launch_aircraft_ids
        ) / max(1, len(state.launch_aircraft_ids)),
        state.active_movement_count / max(1, len(state.aircraft)),
        state.pending_event_count / max(1, len(state.tasks) + len(state.aircraft)),
        len(state.aircraft) / 20.0,
        len(state.recovery_aircraft_ids) / 20.0,
        len(state.launch_aircraft_ids) / 20.0,
        sum(item.fixed for item in state.aircraft) / max(1, len(state.aircraft)),
        sum(item.movable and not item.launch_required for item in state.aircraft)
        / max(1, len(state.aircraft)),
        float(layout.explicit),
        len(corridor_nodes) / 5.0,
        len(zone_nodes) / 5.0,
        float(state.done),
        float(state.deadlocked),
    ]
    global_node = add_node("global", "global", global_features)
    close_type("global", start)

    # ----------------------------------------------------------------- edges
    edge_sources: list[int] = []
    edge_targets: list[int] = []
    edge_types: list[int] = []

    def add_edge(source: int, target: int, edge_type: str) -> None:
        edge_sources.append(source)
        edge_targets.append(target)
        edge_types.append(EDGE_TYPE_INDEX[edge_type])

    for task in state.tasks:
        task_node = task_nodes.get((task.aircraft_id, task.task_type))
        if task_node is None:
            continue
        add_edge(task_node, aircraft_nodes[task.aircraft_id], "task_owns_aircraft")
        for predecessor in task.predecessors:
            predecessor_node = task_nodes.get((task.aircraft_id, predecessor))
            if predecessor_node is not None:
                add_edge(task_node, predecessor_node, "task_precedes")
        resource_node = resource_nodes.get(task.resource)
        if resource_node is not None:
            add_edge(task_node, resource_node, "task_requires_resource")

    for view in state.aircraft:
        if view.site_id and view.site_id in site_nodes:
            add_edge(aircraft_nodes[view.id], site_nodes[view.site_id], "aircraft_at_site")

    for site in state.sites:
        if site.id in site_nodes and site.zone in zone_nodes:
            add_edge(site_nodes[site.id], zone_nodes[site.zone], "site_in_zone")

    for zone, zone_node in zone_nodes.items():
        layout_zone = layout.nodes[f"{KIND_ZONE}:{zone}"]
        for corridor_id in layout_zone.access_corridors:
            if corridor_id in corridor_nodes:
                add_edge(zone_node, corridor_nodes[corridor_id], "zone_access_corridor")
    for corridor_id, corridor_node in corridor_nodes.items():
        for blocked in layout.nodes[corridor_id].blocks:
            blocked_node = layout.nodes.get(blocked)
            if blocked_node is None or blocked_node.kind != KIND_ZONE:
                continue
            if blocked_node.zone in zone_nodes:
                add_edge(
                    corridor_node,
                    zone_nodes[blocked_node.zone],
                    "corridor_blocks_zone",
                )

    for node_index in range(len(node_names)):
        if node_index == global_node:
            continue
        add_edge(node_index, global_node, "entity_global")
        add_edge(global_node, node_index, "global_entity")

    edge_index = np.asarray([edge_sources, edge_targets], dtype=np.int64)
    edge_type_ids = np.asarray(edge_types, dtype=np.int64)

    # --------------------------------------------------------------- actions
    action_features = np.stack(
        [
            _action_features(
                state,
                action,
                layout,
                type_names,
                normalize_xy,
                diagonal,
                reachability,
            )
            for action in actions
        ]
    ) if actions else np.zeros((0, ACTION_FEATURE_DIM), dtype=np.float32)

    action_target_index = np.asarray(
        [
            _action_target_index(
                action, layout, site_nodes, runway_nodes, resource_nodes
            )
            for action in actions
        ],
        dtype=np.int64,
    )
    action_aircraft_index = np.asarray(
        [aircraft_nodes.get(action.aircraft_id, -1) for action in actions],
        dtype=np.int64,
    )
    action_task_index = np.asarray(
        [task_nodes.get((action.aircraft_id, action.task_type), -1) for action in actions],
        dtype=np.int64,
    )
    action_resource_index = np.asarray(
        [
            resource_nodes.get(action.target_id, -1)
            if action.kind == ActionKind.START_TASK
            else -1
            for action in actions
        ],
        dtype=np.int64,
    )

    return HeteroGraphObservation(
        schema_version=schema_version,
        node_features=np.asarray(rows, dtype=np.float32),
        node_type_ids=np.asarray(node_type_ids, dtype=np.int64),
        node_names=tuple(node_names),
        edge_index=edge_index,
        edge_type_ids=edge_type_ids,
        action_features=action_features.astype(np.float32),
        action_target_index=action_target_index,
        action_aircraft_index=action_aircraft_index,
        action_task_index=action_task_index,
        action_resource_index=action_resource_index,
        action_labels=tuple(action.label for action in actions),
        type_slices=tuple(slices),
    )


def _action_target_index(
    action: Action,
    layout: LayoutGraph,
    site_nodes: dict[str, int],
    runway_nodes: dict[str, int],
    resource_nodes: dict[str, int],
) -> int:
    if action.target_id is None:
        return -1
    if action.target_id in site_nodes:
        return site_nodes[action.target_id]
    if action.target_id in runway_nodes:
        return runway_nodes[action.target_id]
    if action.target_id in resource_nodes:
        return resource_nodes[action.target_id]
    return -1


def _action_features(
    state: EnvState,
    action: Action,
    layout: LayoutGraph,
    type_names: list[str],
    normalize_xy,
    diagonal: float,
    reachability: ReachabilityIndex | None,
) -> list[float]:
    macro = [float(action.kind == value) for value in ActionKind]
    pose: Pose | None = action.target_pose
    node: LayoutNode | None = None
    if action.target_id is not None:
        node = layout.nodes.get(action.target_id) or layout.nodes.get(
            f"{KIND_RUNWAY}:{action.target_id}"
        )
    if pose is None and action.target_id in state.sites:
        pose = state.site_by_id(action.target_id).pose
    if pose is None and action.target_id in state.runways:
        pose = state.runway_by_id(action.target_id).entry_pose
    pose_features = [0.0, 0.0, 0.0, 0.0, 0.0]
    if pose is not None:
        x, y = normalize_xy(pose.x, pose.y)
        radians = np.deg2rad(pose.heading_deg)
        pose_features = [1.0, x, y, float(np.sin(radians)), float(np.cos(radians))]
    path_length = 0.0
    if len(action.path) >= 2:
        path_length = sum(
            float(np.hypot(right.x - left.x, right.y - left.y))
            for left, right in zip(action.path, action.path[1:])
        )
    view = state.aircraft_by_id(action.aircraft_id) if action.aircraft_id else None
    own_tasks = [task for task in state.tasks if task.aircraft_id == action.aircraft_id]
    remaining_fraction = (
        sum(task.state != TaskState.DONE for task in own_tasks) / len(own_tasks)
        if own_tasks
        else 0.0
    )
    target_roles = node.roles if node is not None else frozenset()
    reachability_value = 0.5
    if (
        reachability is not None
        and view is not None
        and action.target_id is not None
        and action.target_id in layout.nodes
        and action.kind in {ActionKind.PARK, ActionKind.RELOCATE}
    ):
        entry = layout.entry_node(SiteRole.RECOVERY_ENTRY)
        result = reachability.get(
            entry.node_id,
            action.target_id,
            view.type_name,
            allow_reverse=action.kind == ActionKind.RELOCATE,
        )
        reachability_value = 1.0 if result.success else 0.0
    return (
        macro
        + [
            action.duration_min / 60.0,
            min(2.0, path_length / diagonal),
            *pose_features,
            float(view is not None),
            float(view.support_complete) if view is not None else 0.0,
            float(view.launch_required) if view is not None else 0.0,
            (view.recovery_order or 0) / max(1, len(state.recovery_aircraft_ids))
            if view is not None
            else 0.0,
            remaining_fraction,
            *[float(action.task_type == name) for name in TASK_ORDER],
            float(action.kind == ActionKind.PARK),
            float(action.kind == ActionKind.LAUNCH),
            float(action.kind == ActionKind.START_TASK),
            len(node.supported_types) / max(1, len(type_names)) if node is not None else 0.0,
            len(target_roles) / len(_NODE_ROLE_ORDER),
            (node.capacity if node is not None else 0) / 12.0,
            len(node.corridor_conflicts) / 3.0 if node is not None else 0.0,
            reachability_value,
        ]
    )
