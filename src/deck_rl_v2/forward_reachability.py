"""Bounded outer reachability for forward curves, parameterized from check_prefix.py.

Cells enclose position/heading intervals. Transitions round outwards, curvature
is relaxed, and collision rejection uses shrunken obstacles and pose-error
bounds. Only an empty wavefront before the goal's minimum arclength is a proof.
"""
from __future__ import annotations

import math
import time

import numpy as np
import shapely
from shapely.geometry import box

from deck_rl.domain import Pose
from .geometry import aircraft_polygon
from .ground_actions import rear_clearance


def _advance(cells, step, spacing, angle_width, curvature, heading, deadline, max_cells):
    proposals = []
    proposed = 0
    angular_span = math.ceil(step * curvature / angle_width + 1.000001)
    for delta in range(-angular_span, angular_span + 1):
        if time.perf_counter() >= deadline:
            return None
        if abs(delta) * angle_width > step * curvature + angle_width + 1e-10:
            continue
        start_angles = heading + cells[:, 2] * angle_width
        advance_x = np.zeros(len(cells))
        advance_y = np.zeros(len(cells))
        error_x = np.full(len(cells), 1e-8)
        error_y = np.full(len(cells), 1e-8)
        for index in range(8):
            t0, t1 = step * index / 8, step * (index + 1) / 8
            low = max(-curvature * t1, delta * angle_width - curvature * (step - t0))
            high = min(curvature * t1, delta * angle_width + curvature * (step - t0))
            mid = start_angles + (low + high) / 2
            advance_x += step / 8 * np.cos(mid)
            advance_y += step / 8 * np.sin(mid)
            radius = max(0, (high - low + angle_width) / 2) + 1e-10
            error_x += step / 8 * radius * np.minimum(1, np.abs(np.sin(mid)) + radius)
            error_y += step / 8 * radius * np.minimum(1, np.abs(np.cos(mid)) + radius)
        offsets = np.stack((advance_x, advance_y), axis=1) / spacing
        error = np.stack((error_x, error_y), axis=1) / spacing
        lower = np.ceil(offsets - 1 - error).astype(int)
        upper = np.floor(offsets + 1 + error).astype(int)
        for dx in range(int(np.max(upper[:, 0] - lower[:, 0])) + 1):
            for dy in range(int(np.max(upper[:, 1] - lower[:, 1])) + 1):
                valid = (lower[:, 0] + dx <= upper[:, 0]) & (lower[:, 1] + dy <= upper[:, 1])
                offset = lower[valid] + [dx, dy]
                xy = cells[valid, :2] + offset
                proposal = np.column_stack((xy, cells[valid, 2] + delta))
                proposed += len(proposal)
                if proposed > max_cells * 16 or time.perf_counter() >= deadline:
                    return None
                proposals.append(proposal)
    merged = np.concatenate(proposals)
    minimum = merged.min(axis=0)
    ranges = merged.max(axis=0) - minimum + 1
    packed = np.ravel_multi_index((merged - minimum).T, ranges)
    unique = np.unique(packed)
    if len(unique) > max_cells:
        return None
    return np.column_stack(np.unravel_index(unique, ranges)) + minimum


def _polygons_at(outline, x, y, angle, center=(0., 0.)):
    local = np.asarray(outline.exterior.coords) - center
    cosine, sine = np.cos(angle[:, None]), np.sin(angle[:, None])
    return shapely.polygons(np.stack((
        x[:, None] + center[0] + cosine * local[:, 0] - sine * local[:, 1],
        y[:, None] + center[1] + sine * local[:, 0] + cosine * local[:, 1],
    ), axis=-1))


def forward_prefix_status(definition, start, goal, obstacles, *, form, clearance,
                          rear_protected=False, deadline=None, seconds=.02,
                          spacing=.5, angle_width=.1, step=1., max_cells=2048):
    """Return ``proven_unreachable`` or ``unknown`` for this frozen obstacle set.

    The deck and target heading are deliberately omitted from the relaxation.
    A resource cap never yields an infeasibility result.
    """
    began = time.perf_counter()
    until = min(deadline, began + seconds) if deadline is not None else began + seconds
    distance = math.hypot(goal.x - start.x, goal.y - start.y) - 1e-5
    result = dict(status='unknown', reason='prefix_survived', steps=0, peak_cells=1)
    if distance <= step or definition.min_turn_radius_m <= .02 or form not in {'folded', 'unfolded'}:
        return dict(result, reason='short_or_unbounded_turn', seconds=time.perf_counter()-began)
    outline = aircraft_polygon(definition, Pose(0., 0., 0.), form=form)
    if outline.geom_type != 'Polygon' or outline.interiors or not outline.is_valid:
        return dict(result, reason='unsupported_outline', seconds=time.perf_counter()-began)
    x0, y0, x1, y1 = outline.bounds
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    body_radius = max(math.hypot(x-center[0], y-center[1]) for x, y in outline.exterior.coords)
    error = spacing / math.sqrt(2) + 1e-6
    body_error = error + body_radius * angle_width / 2
    obstacles = tuple(obstacle.buffer(-.001) for obstacle in obstacles)
    rear_core = None
    if rear_protected:
        rear = rear_clearance(definition, Pose(0., 0., 0.), from_center=True)
        rear_radius = max(math.hypot(x, y) for x, y in rear.exterior.coords)
        inset = error + rear_radius * angle_width / 2
        x0, y0, x1, y1 = rear.bounds
        if x0 + inset < x1 - inset and y0 + inset < y1 - inset:
            rear_core = box(x0 + inset, y0 + inset, x1 - inset, y1 - inset)
    cells = np.zeros((1, 3), dtype=int)
    heading = math.radians(start.heading_deg)
    curvature = 1 / (definition.min_turn_radius_m - .02)
    for index in range(1, math.floor(min(23., distance) / step) + 1):
        cells = _advance(cells, step, spacing, angle_width, curvature, heading, until, max_cells)
        if cells is None:
            result['reason'] = 'resource_limit'
            break
        result['peak_cells'] = max(result['peak_cells'], len(cells))
        x = start.x + cells[:, 0] * spacing
        y = start.y + cells[:, 1] * spacing
        angle = heading + cells[:, 2] * angle_width
        bodies = _polygons_at(outline, x, y, angle, center)
        rears = _polygons_at(rear_core, x, y, angle) if rear_core is not None else None
        rejected = np.zeros(len(cells), dtype=bool)
        for obstacle in obstacles:
            if time.perf_counter() >= until:
                return dict(result, reason='resource_limit', seconds=time.perf_counter()-began)
            if clearance > body_error + 1e-8:
                rejected |= shapely.dwithin(bodies, obstacle, clearance - body_error - 1e-8)
            if rears is not None:
                rejected |= shapely.intersects(rears, obstacle)
        cells = cells[~rejected]
        result['steps'] = index
        if not len(cells):
            result.update(status='proven_unreachable', reason='empty_outer_wavefront',
                          prefix_length_m=index * step)
            break
    return dict(result, seconds=time.perf_counter()-began)
