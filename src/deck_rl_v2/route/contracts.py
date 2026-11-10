"""External JSON contract, independent of V2 mission/aircraft catalogues.

Units at this boundary and throughout the route package are metres, seconds and
radians.  In particular these poses are not deck_rl.domain.Pose (degrees).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon
from shapely.validation import explain_validity

from .motion import RoutePose

Identifier = str | int
Points = tuple[tuple[float, float], ...]


class RouteInputError(ValueError):
    """A request cannot be interpreted under the route interface contract."""


def number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteInputError(f"{label}: expected a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise RouteInputError(f"{label}: expected a finite number") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise RouteInputError(f"{label}: expected {'a positive' if positive else 'a'} finite number")
    return result


def identifier(value: Any, label: str) -> Identifier:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or value == "":
        raise RouteInputError(f"{label}: expected a nonempty string or integer ID")
    return value


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise RouteInputError(f"{label}: expected an object")
    return value


def _list(value: Any, label: str) -> list | tuple:
    if not isinstance(value, (list, tuple)):
        raise RouteInputError(f"{label}: expected an array")
    return value


def _required(raw: dict, key: str, label: str) -> Any:
    if key not in raw:
        raise RouteInputError(f"{label}.{key}: required field is missing")
    return raw[key]


def polygon_points(value: Any, label: str) -> Points:
    items = _list(value, label)
    if len(items) < 3:
        raise RouteInputError(f"{label}: expected at least three [x,y] points")
    points = []
    for i, item in enumerate(items):
        pair = _list(item, f"{label}[{i}]")
        if len(pair) != 2:
            raise RouteInputError(f"{label}[{i}]: expected [x,y]")
        points.append((number(pair[0], label + '.x'), number(pair[1], label + '.y')))
    polygon = Polygon(points)
    if not polygon.is_valid or not math.isfinite(polygon.area) or polygon.area <= 0:
        raise RouteInputError(f"{label}: invalid polygon ({explain_validity(polygon)})")
    return tuple(points)


def pose(value: Any, label: str) -> RoutePose:
    items = _list(value, label)
    if len(items) != 3:
        raise RouteInputError(f"{label}: expected [x,y,theta] in metres/radians")
    return RoutePose(*(number(item, f"{label}[{i}]") for i, item in enumerate(items)))


@dataclass(frozen=True)
class Anchor:
    id: Identifier
    pose: RoutePose


@dataclass(frozen=True)
class Aircraft:
    folded: Points
    unfolded: Points
    wings: str
    min_radius: float
    max_speed: float
    min_speed: float
    acceleration: float

    @property
    def outline(self) -> Points:
        return self.folded if self.wings == "folded" else self.unfolded


@dataclass(frozen=True)
class Obstacle:
    id: Identifier
    boundary: Points
    soft: bool
    # None means the boundary is already expressed in world coordinates.
    pose: RoutePose | None = None


@dataclass(frozen=True)
class RouteRequest:
    deck: Points
    aircraft: Aircraft
    anchors: tuple[Anchor, ...]
    obstacles: tuple[Obstacle, ...]
    start: RoutePose
    goal: RoutePose
    mode: int
    start_id: Identifier | None = None
    goal_id: Identifier | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RouteRequest":
        raw = _object(payload, "input")
        craft = _object(_required(raw, "aircraft", "input"), "aircraft")
        wings = craft.get("wings", "folded")
        if wings not in ("folded", "unfolded"):
            raise RouteInputError("aircraft.wings: expected folded or unfolded")
        # `angle` is metadata, not an additional rotation of local outlines.
        if "angle" in craft:
            number(craft["angle"], "aircraft.angle")
        aircraft = Aircraft(
            folded=polygon_points(_required(craft, "boundary_1", "aircraft"), "aircraft.boundary_1"),
            unfolded=polygon_points(_required(craft, "boundary_0", "aircraft"), "aircraft.boundary_0"),
            wings=wings,
            min_radius=number(_required(craft, "min_radius", "aircraft"), "aircraft.min_radius", positive=True),
            max_speed=number(_required(craft, "max_speed", "aircraft"), "aircraft.max_speed", positive=True),
            min_speed=number(_required(craft, "min_speed", "aircraft"), "aircraft.min_speed"),
            acceleration=number(_required(craft, "acceleration", "aircraft"), "aircraft.acceleration", positive=True),
        )
        if not 0 <= aircraft.min_speed <= aircraft.max_speed:
            raise RouteInputError("aircraft.min_speed: must be between zero and max_speed")
        if not math.isfinite(1.0 / aircraft.min_radius):
            raise RouteInputError("aircraft.min_radius: curvature cannot be represented as a finite number")
        anchors = []
        by_id = {}
        for i, item in enumerate(_list(_required(raw, "anchors", "input"), "anchors")):
            label = f"anchors[{i}]"
            row = _list(item, label)
            if len(row) not in (4, 5):
                raise RouteInputError(f"{label}: expected [x,y,theta,id,1]")
            if len(row) == 5 and (isinstance(row[4], bool) or row[4] != 1):
                raise RouteInputError(f"{label}: only parking anchors (flag 1) are supported")
            key = identifier(row[3], label + '.id')
            if str(key) in by_id:
                raise RouteInputError(f"{label}: duplicate anchor ID {key!r}")
            anchor = Anchor(key, pose(row[:3], label))
            by_id[str(key)] = anchor
            anchors.append(anchor)

        def endpoint(value, label):
            if isinstance(value, (list, tuple)):
                return pose(value, label), None
            key = identifier(value, label)
            if str(key) not in by_id:
                raise RouteInputError(f"{label}: unknown anchor ID {key!r}")
            anchor = by_id[str(key)]
            return anchor.pose, anchor.id

        start, start_id = endpoint(_required(raw, "start", "input"), "start")
        goal, goal_id = endpoint(_required(raw, "goal", "input"), "goal")
        mode = _required(raw, "mode", "input")
        if isinstance(mode, bool) or not isinstance(mode, int) or mode not in (0, 1):
            raise RouteInputError("mode: expected 0 (forward) or 1 (forward/reverse)")
        obstacles = []
        obstacle_ids = set()
        for collection, local in (("obstacles", False), ("anchors_obstacles", True)):
            for i, item in enumerate(_list(_required(raw, collection, "input"), collection)):
                label = f"{collection}[{i}]"
                item = _object(item, label)
                key = identifier(_required(item, "id", label), label + '.id')
                if str(key) in obstacle_ids:
                    raise RouteInputError(f"{label}: duplicate obstacle ID {key!r}")
                obstacle_ids.add(str(key))
                soft = item.get("soft", False)
                if not isinstance(soft, bool):
                    raise RouteInputError(f"{label}.soft: expected boolean")
                location = None
                if local:
                    ids = _list(_required(item, "ids", label), label + '.ids')
                    if len(ids) != 1:
                        raise RouteInputError(f"{label}.ids: expected exactly one parking anchor ID")
                    anchor_key = identifier(ids[0], label + '.ids[0]')
                    if str(anchor_key) not in by_id:
                        raise RouteInputError(f"{label}.ids: unknown anchor {anchor_key!r}")
                    anchor = by_id[str(anchor_key)]
                    angle = number(_required(item, "angle", label), label + '.angle')
                    location = RoutePose(anchor.pose.x, anchor.pose.y, angle)
                obstacles.append(Obstacle(key, polygon_points(_required(item, "boundary", label), label + '.boundary'), soft, location))
        return cls(
            deck=polygon_points(_required(raw, "deck", "input"), "deck"),
            aircraft=aircraft, anchors=tuple(anchors), obstacles=tuple(obstacles),
            start=start, goal=goal, mode=mode, start_id=start_id, goal_id=goal_id,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "RouteRequest":
        def reject_constant(value):
            raise RouteInputError(f"non-finite JSON constant {value} is not permitted")

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise RouteInputError(f"duplicate JSON field {key!r}")
                result[key] = value
            return result

        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject_constant, object_pairs_hook=unique_object)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RouteInputError(f"cannot read route input: {exc}") from exc
        return cls.from_dict(payload)


@dataclass
class RouteResponse:
    paths: list = field(default_factory=list)
    path_nodes: list = field(default_factory=list)
    soft_obstacles: list[Identifier] = field(default_factory=list)
    cost: float | None = None
    is_path_accessible: bool = False
    status: str = "NOT_FOUND"
    reason: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (
            "paths", "path_nodes", "soft_obstacles", "cost", "is_path_accessible", "status", "reason", "diagnostics"
        )}
